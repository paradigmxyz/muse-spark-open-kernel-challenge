# okc: problem=muse_decode_layer
_STABLE_MERGE_CODE=r"""// Exceptional stable attention merge. The ordinary absolute accumulator is used
// only for local maxima in [-64,64]. At most 2^31 keys and |E4M3 V|<=448
// and active lazy E4M3 P<=256 bound D below 2^103 and |N| below 2^112.
// An exceptional segment retains its max-first (N,D,m) without absolute exp.
// The existing completion protocol publishes all writers before this reader.
// Positive normal D has frexp exponent e in [-63,104]; local D is no larger.
// Thus 2^-e is a normal exact power of two. Exponent extraction plus mul.rn
// is exactly the shared frexp/scalbn rebasing, without generic special cases.
template<int L>
__device__ __forceinline__ int stable_records(const Params& p) {
  return p.flat ? int(gridDim.x)+p.B : p.B*int(gridDim.x);
}
template<int L>
__device__ __forceinline__ int stable_row_count(const Params& p) {
  return p.B*(p.Hkv/2)*L*16;
}
template<int L>
__device__ __forceinline__ void stable_merge_slow(const Params& p,int bp,int j,int hh,
                                             int part,float (&y)[8],float& den) {
  const int pairs=p.Hkv/2,b=bp/pairs,pair=bp%pairs;
  const int row=j*16+hh, nrec=stable_records<L>(p);
  const int groupmask=int(0xffu<<(int(threadIdx.x)&24));
  float common=-INFINITY;
  if (den>0.f) {
    const int e=int((__float_as_uint(den)>>23)&255u)-126;
    const float power=__uint_as_float(unsigned(127-e)<<23);
    den=__fmul_rn(den,power);
    #pragma unroll
    for(int k=0;k<8;++k) y[k]=__fmul_rn(y[k],power);
    common=float(e);
  }
  const int begin=p.flat ? b : b*int(gridDim.x);
  const int end=begin+int(gridDim.x);
  for(int s=begin;s<end;++s) {
    const int ri=(pair*nrec+s)*(L*16)+row;
    int mark=0;
    if(part==0) mark=atomicAdd(p.bar+stable_row_count<L>(p)+ri,0);
    mark=__shfl_sync(unsigned(groupmask),mark,0,8);
    if(mark==b+1) {
      const float* src=p.scratch+(long long)ri*68;
      const float m=__ldcg(src+64),d=__ldcg(src+65);
      const int e=int((__float_as_uint(d)>>23)&255u)-126;
      const float power=__uint_as_float(unsigned(127-e)<<23);
      const float dn=__fmul_rn(d,power), sm=m+float(e);
      const float next=fmaxf(common,sm);
      const float old_scale=common==-INFINITY ? 0.f : ex2(common-next);
      const float new_scale=ex2(sm-next);
      const float4 a=__ldcg(reinterpret_cast<const float4*>(src+part*8));
      const float4 z=__ldcg(reinterpret_cast<const float4*>(src+part*8+4));
      const float v[8]={a.x,a.y,a.z,a.w,z.x,z.y,z.z,z.w};
      #pragma unroll
      for(int k=0;k<8;++k) y[k]=y[k]*old_scale+__fmul_rn(v[k],power)*new_scale;
      den=den*old_scale+dn*new_scale;
      common=next;
      // All eight readers finish before the sole reset writer. Other request
      // finalizers inspect these tags atomically, so their scans cannot race.
      __syncwarp(unsigned(groupmask));
      if(part==0) atomicExch(p.bar+stable_row_count<L>(p)+ri,0);
    }
  }
}
template<int L>
__device__ __forceinline__ void stable_merge(const Params& p,int bp,int j,int hh,
                                            int part,bool act,float (&y)[8],float& den) {
  const unsigned mask=__activemask();
  int marked=0;
  if(act&&part==0) marked=atomicExch(p.bar+(bp*L+j)*16+hh,0);
  marked=__shfl_sync(mask,marked,0,8);
  if(act&&marked) stable_merge_slow<L>(p,bp,j,hh,part,y,den);
}
"""
def _stable_attention_source(s,length):
 helper=_STABLE_MERGE_CODE
 original=s
 if length==8:
  s=s.replace('int cs,ncl;','int cs,ncl;\nfloat*scratch;\nint*bar;',1)
  s=s.replace('p.cs=(int)cs; p.ncl=(int)ncl;','p.cs=(int)cs; p.ncl=(int)ncl;\np.scratch=scratch.data_ptr<float>();\np.bar=bar.data_ptr<int>();',1)
 anchor='template<int L>\n__device__ __forceinline__ void sum_copies' if length==1 else 'template<int L,bool PW>\n__device__ __forceinline__ void sum_copies'
 assert anchor in s
 s=s.replace(anchor,helper+'\n'+anchor,1)
 import re
 pat=r'(sum_copies<L(?:,PADWS|,false|,PW)?>(p,bp,j,hh,part,(act|true),y,lsum);)'
 pat=r'(sum_copies<L(?:,PADWS|,false|,PW)?>\(p,bp,j,hh,part,(act|true),y,lsum\);)'
 s,n=re.subn(pat,lambda m:m.group(1)+'\nstable_merge<L>(p,bp,j,hh,part,'+m.group(2)+',y,lsum);',s)
 assert n>=3,n
 start='const float inv=lc[u]>0.f ? __fdividef(vscale,lc[u]) : 0.f;\nfloat y[8]={pr8(xa[u].x*inv),pr8(xa[u].y*inv),pr8(xa[u].z*inv),pr8(xa[u].w*inv),\npr8(xb[u].x*inv),pr8(xb[u].y*inv),pr8(xb[u].z*inv),pr8(xb[u].w*inv)};'
 assert s.count(start)==1
 repl='float y[8]={xa[u].x,xa[u].y,xa[u].z,xa[u].w,xb[u].x,xb[u].y,xb[u].z,xb[u].w};\nfloat den=lc[u];\nif(!dry) stable_merge<L>(p,bp,j,hh,part,true,y,den);\nconst float inv=den>0.f ? __fdividef(vscale,den) : 0.f;\n#pragma unroll\nfor(int k=0;k<8;++k) y[k]=pr8(y[k]*inv);'
 s=s.replace(start,repl)
 old='const bool skip_init_=false) {'
 assert s.count(old)==1
 s=s.replace(old,'const bool skip_init_=false,const int rec_=-1) {',1)
 if length==1:
  old='OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR&&k==0);'
  new='OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR&&k==0,\n((w0on||w0g) ? vc : cpart)+b);'
 else:
  old='L==1&&Cfg<L,FLAT>::WS&&k==0);'
  new='L==1&&Cfg<L,FLAT>::WS&&k==0,cpart+b);'
 assert s.count(old)==1
 s=s.replace(old,new)
 begin=s.index('if (do_red) {',s.index('cluster_finish<L>(p,S,b,pair,n_keys,chunk);'))
 anchor='const float f=(m_r[r]==-INFINITY) ? 0.f : ex2(fminf(m_r[r],126.f));'
 pos=s.index(anchor,begin)
 extra='''// Keep out-of-range local softmax state before any absolute exponent.
const bool exceptional=(m_r[r]!=-INFINITY)&&!(m_r[r]>=-64.f&&m_r[r]<=64.f);
if (exceptional) {
  const int record=FLAT ? rec_ : b*int(gridDim.x)+int(blockIdx.x);
  const int ri=(pair*stable_records<L>(p)+record)*(L*16)+j*16+hh;
  float* dst=p.scratch+(long long)ri*68;
  if constexpr(L==1) {
    #pragma unroll
    for(int c=0;c<2;++c)
      #pragma unroll
      for(int t4=0;t4<8;t4+=4)
        *reinterpret_cast<float4*>(dst+16*tig+8*c+t4)=
          make_float4(o[mt][t4][2*hf+c],o[mt][t4+1][2*hf+c],
                      o[mt][t4+2][2*hf+c],o[mt][t4+3][2*hf+c]);
  } else {
    #pragma unroll
    for(int t=0;t<8;++t)
      *reinterpret_cast<float2*>(dst+8*t+2*tig)=
        make_float2(o[mt][t][2*hf],o[mt][t][2*hf+1]);
  }
  if(tig==0) {
    dst[64]=m_r[r]; dst[65]=lsum;
    atomicExch(p.bar+stable_row_count<L>(p)+ri,b+1);
    atomicOr(p.bar+(bp*L+j)*16+hh,1);
  }
}
const float f=exceptional||m_r[r]==-INFINITY ? 0.f : ex2(m_r[r]);'''
 s=s[:pos]+s[pos:].replace(anchor,extra,1)
 host='p.cs=(int)cs; p.ncl=(int)ncl;'
 assert host in s
 s=s.replace(host,'p.cs=0; p.ncl=1; cs=0; ncl=1; // stable global fallback for clustered plans',1)
 if length==1:
  pass 
 anchor='cudaStream_t stream=at::cuda::getCurrentCUDAStream();'
 assert s.count(anchor)==1
 check='''const int64_t stable_nrec=(flat ? n_splits+B : B*n_splits)*(Hkv/2)*L*16;
TORCH_CHECK(scratch.numel()>=stable_nrec*68,"stable attention scratch capacity");
TORCH_CHECK(bar.numel()>=B*(Hkv/2)*L*16+stable_nrec,"stable attention metadata capacity");
'''
 s=s.replace(anchor,check+anchor)
 return s
_STABLE_ATTENTION_WS={}
def _stable_attention_workspace(B,L,pairs,nsplit,flat,device):
 key=(B,L,pairs,nsplit,bool(flat),str(device))
 if key not in _STABLE_ATTENTION_WS:
  records=(nsplit+B if flat else B*nsplit)*pairs*L*16
  _STABLE_ATTENTION_WS[key]=(torch.empty(records*68,dtype=torch.float32,device=device),torch.zeros(B*pairs*L*16+records,dtype=torch.int32,device=device))
 return _STABLE_ATTENTION_WS[key]
CUDA_TPL_01=r"""a[1]=bf16x2_mul(p1,sg8);
a[2]=bf16x2_mul(p2,sg);
a[3]=bf16x2_mul(p3,sg8);
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
constexpr int kPrefetchSteps=4;
struct XStep {
uint4 x[2];
};
template<bool kCoh=false>
__device__ __forceinline__ void load_x(XStep&xs,const uint16_t*__restrict__ xg,int t) {
if constexpr (kCoh) {
const uint16_t*p=xg+16*t;
asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xs.x[0].x),"=r"(xs.x[0].y),"=r"(xs.x[0].z),"=r"(xs.x[0].w) : "l"(p));
asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xs.x[1].x),"=r"(xs.x[1].y),"=r"(xs.x[1].z),"=r"(xs.x[1].w) : "l"(p+8));
} else {
xs.x[0]=__ldg(reinterpret_cast<const uint4*>(xg+16*t));
xs.x[1]=__ldg(reinterpret_cast<const uint4*>(xg+16*t+8));
}
}
__device__ __forceinline__ unsigned ld_acquire_gpu(const int*p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
"""
CUDA_TPL_02=r"""asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar),"r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar,uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),"r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar,uint32_t parity) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
::"r"(bar),"r"(parity) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t policy) {
"""
CUDA_TPL_03=r"""}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc) {
"""
CUDA_TPL_04=r"""static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc) {
"""
CUDA_TPL_05=r"""#pragma unroll
for (int q=0; q<NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
"""
CUDA_TPL_06=r"""enum ScalarCode : int { kByte=0,kChar=1,kShort=2,kInt32=3,kInt64=4,kHalf=5,kFloat32=6,kDouble=7,kBFloat16=15 };
struct Tensor {
void*ptr; int64_t numel_; int64_t size_[2]; int scalar_;
template<class T>T*data_ptr() const { return reinterpret_cast<T*>(ptr); }
void*data_ptr() const { return ptr; }
int64_t numel() const { return numel_; }
int64_t size(int d) const { return size_[d]; }
int scalar_type() const { return scalar_; }
"""
CUDA_TPL_07=r"""const int i=tid+j*T;
e[j]=-1;
if (i<numel) {
const int v=__ldg(ids+i)-local_start;
if ((unsigned)v<(unsigned)local_count) e[j]=v;
}
const unsigned m=__match_any_sync(0xffffffffu,e[j]);
rw[j]=__popc(m&((1u<<lane)-1u));
"""
CUDA_TPL_08=r"""#pragma unroll
for (int i=0; i<NACC; ++i) { asm volatile("" : "+f"(acc0[i]) :: "memory"); asm volatile("" : "+f"(acc1[i]) :: "memory"); }
"""
CUDA_TPL_09=r"""const uint16_t*__restrict__ xin,void*__restrict__ out,
const int*__restrict__ grp_expert,const int*__restrict__ grp_count,
const int*__restrict__ grp_pairs,const int*__restrict__ n_groups_ptr,
"""
CUDA_TPL_10=r"""const uint32_t a=slab+tok*128+((ch ^ rr)<<4);
const uint32_t r0=rq_pk(D[4*i0],D[4*i0+1]),r1=rq_pk(D[4*i0+2],D[4*i0+3]);
const uint32_t r2=rq_pk(D[4*i0+4],D[4*i0+5]),r3=rq_pk(D[4*i0+6],D[4*i0+7]);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3) : "memory");
"""
CUDA_TPL_11=r"""}
static void launch(const torch::Tensor&x,const torch::Tensor&wp,const torch::Tensor&meta,torch::Tensor&out) {
const int m=(int)x.size(0),k=(int)x.size(1),n=(int)out.size(1);
"""
CUDA_TPL_12=r"""asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
asm volatile("bar.sync %0, 128;\n" :: "r"(2+g) : "memory");
"""
CUDA_TPL_13=r"""static_assert(kR*kPS<=kSteps,"the ring must not reach past the next unit");
static_assert(kSteps % kPS==0,"whole pieces per unit");
constexpr int kPieces=kSteps / kPS;
"""
CUDA_TPL_14=r"""ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
"""
CUDA_TPL_15=r"""uint4 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e=0; e<4; ++e) {
const float2 gt=__bfloat1622float2(g2[e]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);
ow[e]=*reinterpret_cast<uint32_t*>(&r2);
"""
CUDA_TPL_16=r"""if (tk<cnt) {
st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);
st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);
}
sq+=__shfl_xor_sync(0xffffffffu,sq,4);
sq+=__shfl_xor_sync(0xffffffffu,sq,8);
sq+=__shfl_xor_sync(0xffffffffu,sq,16);
if (gg==0&&tk<cnt) atomicAdd(&ss_cur()[st+tk],sq);
"""
CUDA_TPL_17=r""": "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"""
CUDA_TPL_18=r"""#pragma unroll
for (int c=0; c<NCH; ++c) {
const uint4 w=*reinterpret_cast<const uint4*>(slot+(warp*NCH+c)*512+lane*16);
#if OKC_PRMTSC
const uint32_t swd=c<4 ? (c<2 ? sc.x : sc.y) : (c<6 ? sc.z : sc.w);
const uint32_t sg=SCDK(swd,(c&1)*2,k16),sg8=SCDK(swd,(c&1)*2+1,k16);
"""
CUDA_TPL_19=r"""xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
"""
CUDA_TPL_20=r"""if constexpr (NOMMA) acc[r][j][0]+=__uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1)&0x3FFFFFFFu);
else if constexpr (ACC2) { if (s&1) mma_bf16_16816(acc2[r][j],a,b0,b1); else mma_bf16_16816(acc[r][j],a,b0,b1); }
else mma_bf16_16816(acc[r][j],a,b0,b1);
}
}
}
"""
CUDA_TPL_21=r"""uint4 a;
a.x=prmt_b32(lo0,hlo,0x5140u);
a.y=prmt_b32(lo0,hlo,0x7362u);
a.z=prmt_b32(lo1,hhi,0x5140u);
a.w=prmt_b32(lo1,hhi,0x7362u);
return a;
"""
CUDA_TPL_22=r"""const int r=(int)((nx>>8)&15);
const uint32_t xr=(nx&0x7fu)<<(8+((nx>>7)&1)*16);
#pragma unroll
for (int i=0; i<16; i++) if (i==r) A[i] ^= xr;
"""
CUDA_TPL_23=r"""const int c=(tid<local_count) ? acc : 0;
const unsigned bal=__ballot_sync(0xffffffffu,c>0);
const int gi=__popc(bal&((1u<<tid)-1u));
"""
CUDA_TPL_24=r""": "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),
"""
CUDA_TPL_25=r"""::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(policy) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
"""
CUDA_TPL_26=r"""const int nbw=p.walias ? nb % p.walias : nb;
const int group=NT==128 ? 8 : p.NB;
const size_t step=ORDER ? (size_t)group*12288 : 12288;
const size_t tile=ORDER ? ((size_t)(nbw/group)*p.KC+s0)*group+nbw%group : (size_t)nbw*p.KC+s0;
"""
CUDA_TPL_27=r"""asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");

asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");

"""
CUDA_TPL_29=r"""      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"""
CUDA_TPL_30=r"""reinterpret_cast<const uint4*>(wp.data_ptr()),reinterpret_cast<const int*>(meta.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),m,n,k);
"""
CUDA_TPL_31=r"""struct WRing {
uint32_t base;
uint32_t bar;
uint32_t stage;
uint32_t par;
uint64_t pol;
static constexpr uint32_t kSlabBytesS=kPS*kStepBytes;
static constexpr uint32_t kStageBytes=kNS*kSlabBytesS;
"""
CUDA_TPL_32=r"""__syncwarp();
if constexpr (CL>1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
return;
}
"""
CUDA_TPL_33=r"""if (hi) { acc[r][j][2]=fmaf(delta,x0,acc[r][j][2]); acc[r][j][3]=fmaf(delta,x1,acc[r][j][3]); }
else    { acc[r][j][0]=fmaf(delta,x0,acc[r][j][0]); acc[r][j][1]=fmaf(delta,x1,acc[r][j][1]); }
}
}
"""
CUDA_TPL_34=r"""#pragma unroll
for(int r=0;r<repeats;r++) {
int col=logical*V+r*logical_threads*V;
"""
CUDA_TPL_35=r"""const int se=EARLY ? (KCS<MS*ST ? KCS : MS*ST) : 0;
int slot=0,r=EARLY ? 1 : 0;
for (int s=se; s<KCS; s+=MS) {
const int n=(KCS-s<MS) ? KCS-s : MS;
if (s>=MS*ST) {
const unsigned long long t0=0;
"""
CUDA_TPL_36=r"""const unsigned long long ce0=0;
unsigned long long ce[5]={0,0,0,0,0};
asm volatile("bar.sync 1, %0;\n" :: "r"(NW*32) : "memory");

const uint32_t slab=xring+g*XB;
const int j=lane>>3,rr=lane&7;
"""
CUDA_TPL_37=r"""for (int t=0; t<8; ++t) { o[0][t][0]*=alo; o[0][t][1]*=alo; o[0][t][2]*=ahi; o[0][t][3]*=ahi; }
lacc[0]*=alo; lacc[1]*=alo; lacc[2]*=ahi; lacc[3]*=ahi;
cr[0]=nlo; cr[1]=nhi;
dlo=nlo; dhi=nhi;
"""
CUDA_TPL_38=r"""__device__ __forceinline__ uint32_t smem_u32(const void*p) { return (uint32_t)__cvta_generic_to_shared(p); }
"""
CUDA_TPL_39=r""": "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
"""
CUDA_TPL_40=r"""#pragma unroll
for (int j=0; j<G; ++j) {
acc[r][j][0]=0.f; acc[r][j][1]=0.f; acc[r][j][2]=0.f; acc[r][j][3]=0.f;
acc2[r][j][0]=0.f; acc2[r][j][1]=0.f; acc2[r][j][2]=0.f; acc2[r][j][3]=0.f;
"""
CUDA_TPL_42=r"""xbase=reinterpret_cast<const uint8_t*>(xb+2*q16);
#pragma unroll
for (int q=0; q<2; ++q) {
const int n=nb0+2*q+tok_lo;
xoff[q]=xs_base+n*128+((xr ^ (2*q))<<4)+4*tb;
const int p=s_pairs[n];
"""
CUDA_TPL_43=r"""__device__ __forceinline__ uint4 lds128(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
return v;
"""
CUDA_TPL_44=r"""uint32_t peer_r,qbar_r;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
"""
CUDA_TPL_46=r"""asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
"""
CUDA_TPL_47=r"""__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr,int rank) {
uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(saddr),"r"(rank)); return d;
}
"""
CUDA_TPL_48=r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
"""
CUDA_TPL_49=r"""}
}
__nv_bfloat162 o0=__floats2bfloat162_rn(acc.x,acc.y),o1=__floats2bfloat162_rn(acc.z,acc.w);
uint2 o;
o.x=*reinterpret_cast<uint32_t*>(&o0);
o.y=*reinterpret_cast<uint32_t*>(&o1);
"""
CUDA_TPL_50=r"""if (ZI) {
uint32_t f=0;
for (int it=0; it<(1<<24)&&!f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
if (!f) asm volatile("trap;");
"""
CUDA_TPL_52=r"""const int j=rem>>7,ln=(rem>>2)&31,c=rem&3;
const int row=16*(rb0+r)+(ln>>2)+8*(c>>1);
const int tok=8*j+2*(ln&3)+(c&1);
if (tok<m) out[(size_t)tok*n+row]=__float2bfloat16_rn(v);
"""
CUDA_TPL_53=r"""const int r=c % kWideN;
const bool mine=(lane<n_groups)&&(r>0&&r<=kSmallMaxN);
const unsigned bal=__ballot_sync(0xffffffffu,mine);
const int before=__popc(bal&((1u<<lane)-1u));
"""
CUDA_TPL_54=r"""cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;
"""
CUDA_TPL_55=r""": "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
"""
CUDA_TPL_56=r"""void okc_gate_fb_impl(int64_t*dst,int64_t reset);
std::vector<int64_t>okc_gate_fb(int64_t reset) { std::vector<int64_t>v(4,0); okc_gate_fb_impl(v.data(),reset); return v; }
"""
CUDA_TPL_57=r"""  asm volatile("{\n.reg .pred p;\nTSRWAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra TSRWAIT;\n}" :: "r"(a), "r"(parity) : "memory");
"""
CUDA_TPL_58=r"""cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=(unsigned)CL; attr[0].val.clusterDim.y=1; attr[0].val.clusterDim.z=1;
"""
CUDA_TPL_59=r"""#pragma unroll
for (int j=0; j<R; ++j) {
if (e[j]>=0) {
const int r=rt.pref[j*W+warp][e[j]]+rw[j];
"""
CUDA_TPL_61=r"""__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a),"r"(b),"r"(sel));
return d;
"""
CUDA_TPL_62=r"""const int seq=p.seq_lens[b];
const int nb=seq+L;
const int wlo=window ? max(0,nb-L-window+1) : 0;
"""
CUDA_TPL_63=r"""}
__device__ __forceinline__ void mbar_init(uint32_t a,uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a),"r"(count) : "memory");
}
"""
CUDA_TPL_64=r"""auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
"""
CUDA_TPL_65=r"""asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
mbar_wait_cluster(qbar,0);
"""
CUDA_TPL_67=r"""        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
"""
CUDA_TPL_68=r"""}
};
#pragma unroll 1
for (int oo=0; oo<kHS / 8-1; ++oo) body(W2Last<false>{});
body(W2Last<true>{});
cp_async_wait<0>();
wgmma_wait<0>();
fence_acc<kNB>(acc);
"""
CUDA_TPL_69=r"""#endif
const uint32_t ww[4]={w.x,w.y,w.z,w.w};
const uint32_t b[8]={x0[2*c].x,x0[2*c].y,x0[2*c].z,x0[2*c].w,
x0[2*c+1].x,x0[2*c+1].y,x0[2*c+1].z,x0[2*c+1].w};
"""
CUDA_TPL_71=r"""template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE>
"""
CUDA_TPL_72=r"""for (int base=i0; base<i1; base+=32) {
const int i=base+lane;
const int e=(i<i1) ? (int)S.eid[i] :-1;
const unsigned peers=__match_any_sync(0xffffffffu,e);
"""
CUDA_TPL_73=r"""#pragma unroll
for (int st=0; st<4; ++st) {
uint32_t r0,r1,r2,r3;
dq4(ww[st],r0,r1,r2,r3);
"""
CUDA_TPL_76=r"""const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem_raw);
const uint32_t sbase=(sraw+1023u)&~1023u;
unsigned char*gbase=smem_raw+(sbase-sraw);
"""
CUDA_TPL_77=r"""#pragma unroll
for (int k=0; k<kBatch; ++k) {
const int r=rel+k;
if (valid) {
if (xcopy) {
const uint32_t st=(uint32_t)(r&(kW2XStages-1))*kXStepBytes;
"""
CUDA_TPL_78=r"""const float inv=lsum>0.f ? __fdividef(vscale,lsum) : 0.f;
float ss=0.f;
#pragma unroll
for (int e=0; e<8; ++e) { y[e]=pr8(y[e]*inv); ss+=y[e]*y[e]; }
"""
CUDA_TPL_81=r"""if (i+STAGES-1<ntiles) issue_kv(i+STAGES-1,true);
issue_idx(i+2*STAGES-2);
cp_commit();
"""
CUDA_TPL_82=r"""#pragma unroll
for (int mt=0; mt<MT; ++mt)
#pragma unroll
for (int nt=0; nt<NT; ++nt) {
"""
CUDA_TPL_83=r"""if (n<N) {
gate=__bfloat162float(__float2bfloat16_rn(gate*gse)); up=__bfloat162float(__float2bfloat16_rn(up*gse));
const float v=silu_f32(gate)*up;
"""
CUDA_TPL_84=r"""reinterpret_cast<OutT*>(out.data_ptr()),ws.data_ptr<float>(),counters.data_ptr<int>(),
"""
CUDA_TPL_85=r"""constexpr bool NODEC=(DIAG==1||DIAG==6),NOMMA=(DIAG==2||DIAG==6),NOESC=(DIAG==4||DIAG==6);
constexpr int NOUT=R*MT*16;
constexpr int NT=32*NWARP;
"""
CUDA_TPL_87=r"""#else
const uint32_t sw=(c<4 ? (c<2 ? sc.x : sc.y) : (c<6 ? sc.z : sc.w))>>((c&1)*16);
const uint32_t sg=S.lut[sw&0xff],sg8=S.lut[(sw>>8)&0xff];
"""
CUDA_TPL_88=r"""cp_async16(smem_u32(dk),p.k_cache+off,16);
cp_async16(smem_u32(dv),p.v_cache+off,16);
"""
CUDA_TPL_89=r"""__device__ __forceinline__ void st_dsm_f32(uint32_t a,float v) {
asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a),"f"(v) : "memory");
"""
CUDA_TPL_90=r"""float v[4];
#pragma unroll
for (int e=0; e<4; ++e) {
v[e]=acc[0][mt][nt][e];
#pragma unroll
for (int c=1; c<NACC; ++c) v[e]+=acc[c][mt][nt][e];
"""
CUDA_TPL_91=r"""asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
"""
CUDA_TPL_92=r"""asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
"""
CUDA_TPL_93=r"""unit(u,std::integral_constant<int,0>{},std::false_type{});
if constexpr (SL==2) unit(u+1,std::integral_constant<int,1>{},std::false_type{});
}
"""
CUDA_TPL_95=r"""const float rG=__fdividef(1.f,(float)gridDim.x);
const int v0=muldiv_g(nS,blockIdx.x,gridDim.x,rG),v1=muldiv_g(nS,blockIdx.x+1,gridDim.x,rG);
"""
CUDA_TPL_96=r"""#pragma unroll
for (int nb=0; nb<kNB; ++nb)
#pragma unroll
for (int r=0; r<4; ++r) {
const int n=nb*8+2*t+(r&1);
const int row=g+((r>>1)<<3);
"""
CUDA_TPL_97=r"""for (int s=0; s<8; ++s) {
const int q=S.pos[tk*8+s];
if (q>=0) {
const float r=p.topk_w[tk*8+s]*rsqrtf(__ldcg(ss_cur()+q)*(1.f / HD)+1e-8f);
"""
CUDA_TPL_98=r"""const int sr=(int)self_route,lc=(int)local_count;
const okc::Tensor&ls=local_start;
"""
CUDA_TPL_99=r"""#pragma unroll 1
for (int pb=0; pb<2; ++pb) {
const int g0=S.wgr[2*pb],g1=S.wgr[2*pb+1],sp=wgs_split(pb,g0,g1);
const int ubl=pb ? 4 : 5;
"""
CUDA_TPL_100=r"""wg_commit();
wg_wait<1>();
#pragma unroll
for (int q=0; q<4; ++q) asm volatile("" : "+r"(afrag[0][q]),"+r"(afrag[1][q]) :: "memory");
}
}
"""
CUDA_TPL_101=r"""#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
"""
CUDA_TPL_103=r"""#pragma unroll
for (int c=0; c<2; ++c)
#pragma unroll
for (int t4=0; t4<8; t4+=4)
"""
CUDA_TPL_104=r"""#pragma unroll
for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
"""
CUDA_TPL_105=r"""#pragma unroll
for (int o=16; o>0; o >>= 1) v+=__shfl_xor_sync(0xffffffffu,v,o);
"""
CUDA_TPL_106=r"""uint4 x0[2*NCH];
int curj=-1;
bool two=false;
__nv_bfloat16*x1s=x1base+warp*8*X1P;
float nwc0=0.f,nwc1=0.f;
const int egg=(tid&31)>>2;
"""
CUDA_TPL_107=r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
"""
CUDA_TPL_109=r"""const int local_start=__ldg(local_start_p);   // c14: the layer's local_start is a graph-input device scalar (read before the wait)
"""
CUDA_TPL_110=r"""constexpr int SST=((XBY+WBY)+1023)&~1023;
constexpr int TOKS=16*MT;
constexpr int RP=R+((40-(R % 32)) % 32);
constexpr int CP=R+1;
"""
CUDA_TPL_111=r""": "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3])
"""
CUDA_common1=(
r"""__device__ __forceinline__ void stsm_x4(uint32_t addr,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3)
: "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template<int N>
__device__ __forceinline__ void wgmma_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float&r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint64_t desc,int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
""" +
CUDA_TPL_29 +
r""""{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
"""
)
CUDA_common0=(
r"""template<int kNB>
__device__ __forceinline__ void wgmma_rs(float (&acc)[kNB][4],const uint32_t (&a)[4],uint64_t db);
template<>
__device__ __forceinline__ void wgmma_rs<1>(float (&acc)[1][4],const uint32_t (&a)[4],uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));
}
template<>
__device__ __forceinline__ void wgmma_rs<2>(float (&acc)[2][4],const uint32_t (&a)[4],uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
""" +
CUDA_TPL_111 +
r""": "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));
}
template<>
__device__ __forceinline__ void wgmma_rs<3>(float (&acc)[3][4],const uint32_t (&a)[4],uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}"
""" +
CUDA_TPL_24 +
r""""+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));
}
template<>
__device__ __forceinline__ void wgmma_rs<4>(float (&acc)[4][4],const uint32_t (&a)[4],uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
""" +
CUDA_TPL_24 +
r""""+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));
}
"""
)
CUDA_shared0=r"""
__device__ __forceinline__ void dq_x18(const uint4& w, int j, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M=0x81C081C0u;
  if (j==0) {r0=w.x&M;r1=w.y&M;r2=w.z&M;r3=w.w&M;}
  else if(j==1) {r0=__funnelshift_r(w.x,w.y,20)&M;r1=__funnelshift_r(w.y,w.x,20)&M;r2=__funnelshift_r(w.z,w.w,22)&M;r3=__funnelshift_r(w.w,w.z,22)&M;}
  else if(j==2) {r0=(w.x<<6)&M;r1=(w.y<<6)&M;r2=(w.z<<4)&M;r3=(w.w<<4)&M;}
  else {const uint32_t f=__funnelshift_r(w.z,w.w,18),g=__funnelshift_r(w.w,w.z,18);
    r0=(f^(w.x<<2))&M;r1=(f^__byte_perm(w.x,w.w,0x6143))&M;
    r2=(g^(w.y<<2))&M;r3=(g^__byte_perm(w.y,w.z,0x6341))&M;}
}
"""
CUDA_shared1=r"""#include<cudaTypedefs.h>
#include<cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
:: "r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1) {
tma_load_2d_pol(dst,map,bar,c0,c1,l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1) {
tma_load_2d_pol(dst,map,bar,c0,c1,l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,int c2) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
:: "r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"r"(c2),"l"(l2_pol_el()) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
void*p=nullptr;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
TORCH_CHECK(p!=nullptr,"cuTensorMapEncodeTiled not found");
fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}
return fn;
}
static CUtensorMap make_map_x3d(const void*ptr,uint64_t m,uint64_t k,uint32_t box_rows,uint32_t units) {
CUtensorMap mp;
cuuint64_t dims[3]={64,m,k / 64};
cuuint64_t strides[2]={k*2,128};
cuuint32_t box[3]={64,box_rows,units};
cuuint32_t estr[3]={1,1,1};
CUresult r=get_encode()(&mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,estr,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled (3d) failed: ",(int)r);
return mp;
}
static CUtensorMap make_map_2d(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows) {
CUtensorMap m;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={cols*2};
cuuint32_t box[2]={64,box_rows};
cuuint32_t estr[2]={1,1};
CUresult r=get_encode()(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,estr,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);
return m;
}
"""
CUDA_shared2=(
CUDA_TPL_78 +
CUDA_TPL_14 +
r"""const float rn=rsqrtf(ss*(1.f / 64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
""" +
CUDA_TPL_15 +
r"""}
if (act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}
"""
)
CUDA_shared3=r"""        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
"""
CUDA_shared4=(
CUDA_TPL_71 +
r"""__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
"""
)
CUDA_shared5=r"""cudaDeviceGetAttribute(&optin,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa,kern);
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,optin-(int)fa.sharedSizeBytes);
attr_done=true;
}
"""
CUDA_shared6=r"""}
}
if constexpr (!ESCF&&!ESCM) escape_correction();
if constexpr (ACC2) {
#pragma unroll
for (int r=0; r<RW; ++r)
#pragma unroll
for (int j=0; j<G; ++j)
#pragma unroll
for (int c=0; c<4; ++c) acc[r][j][c]+=acc2[r][j][c];
}
"""
CUDA_shared7=r""": "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc),"r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float*d,uint64_t da,uint64_t db,int scale_d) {
"""
CUDA_shared8=(
r"""for (int i=0; i<ntiles; ++i) {
if constexpr (WS) {
if (ws_acquire(i,(tb+i) % STAGES)) csync<WS,NT>();
} else {
cp_wait<STAGES-2>();
__syncthreads();
""" +
CUDA_TPL_81
)
CUDA_shared9=r"""};
if constexpr (UNROLL) {
#pragma unroll
for (int ub=0; ub<U; ub+=PER) round_body(ub);
} else {
#pragma unroll 2
for (int ub=0; ub<U; ub+=PER) round_body(ub);
}
} else {
#pragma unroll 1
for (int ub=0; ub<U; ub+=PER) {
"""
WGS_part0=r"""#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG,"l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16*a,__nv_bfloat16 v) {
asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),"h"(*reinterpret_cast<unsigned short*>(&v)),"l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float*a,float v) {
asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a),"f"(v),"l"(0x14F0000000000000ull) : "memory");
}
"""
WGS_part1=r"""constexpr int HD=4096,ID=4096;
constexpr int NW=OKC_NW,NT=NW*32;
constexpr int NTL=NT+(OKC_WGS ? 64 : OKC_WS ? 32 : 0);
"""
WGS_part2=r"""#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
"""
WGS_part3=r"""constexpr int NCH=64 / NW;
#define OKC_SKT 8
constexpr int SK_T=OKC_SKT;
constexpr int RED_W=OKC_SKT>8 ? 8 : 4;
static_assert(!OKC_WS||OKC_SKT==8,"OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T=OKC_FT_T;
constexpr int RB_A=2*ID / 16,RB_B=HD / 16;
constexpr int UB_A=RB_A / 16,UB_B=RB_B / 16;
constexpr int RB_A_LOG=9,RB_B_LOG=8;
static_assert((1<<RB_B_LOG)==RB_B,"RB_B must be 256");
constexpr int BFLAG=1<<30;
"""
WGS_part4=r"""static_assert((1<<RB_A_LOG)==RB_A,"RB_A must be 512");
static_assert(OKC_NSF<=7&&OKC_NS<=5,"barrier slots");
constexpr int MMAX=384,EMAX=MMAX*8,JMAX=32+EMAX / FT_T+8;
constexpr int XP_SK=HD+8;
constexpr int KS=256;
constexpr int XP_FT=KS+8;
constexpr int NST=3;
constexpr float TWO62=4.611686018427388e18f;
struct Params {
const uint4*wA; const uint4*sA; const float*gsA;
const uint4*wB; const uint4*sB; const float*gsB;
const uint32_t*lut; const __nv_bfloat16*normw;
const unsigned char*wAf; const unsigned char*wBf;
const unsigned char*wAu; const unsigned char*wBu;
const unsigned char*wAn; const unsigned char*wBn;
const unsigned char*wAs; const unsigned char*wBs;
__nv_bfloat16*xA; __nv_bfloat16*xB;
int*xready;
int*doneAs;
"""
WGS_part5=r"""uint32_t zero;
const __nv_bfloat16*x; const int*topk_ids; const float*topk_w;
int M,lo,nloc;
int*ctr;
int*doneA;
__nv_bfloat16*inter;
float*ybuf;
float*ss;
float*ss1;
__nv_bfloat16*out;
unsigned long long*dbg;
"""
WGS_part6=r"""uint64_t bars[24];
int wglast[4];
int wcp[JMAX+1];
int wcpB[JMAX+1];
int jrow[JMAX+1];
uint32_t wtot;
uint32_t wtotB;
"""
WGS_part7=r"""int seq,fseq,preissued,preissuedB;
int fcnt[32];
void*xbuf_ptr;
int cnt[64],off[64];
int wc[NW][32];
int jE[JMAX],jS[JMAX],jC[JMAX],forder[JMAX];
int njF,njS,unit;
int gen;
float*ssp;
int uslot[8];
int dync[JMAX];
int unit_next,unit_next2;
signed char eid[EMAX];
short ent[EMAX];
short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a,int c,int G,float rG) {
const int p=a*c;
int q=__float2int_rz((float)p*rG);
if (q*G>p) --q;
else if ((q+1)*G<=p) ++q;
return q;
}
"""
WGS_part8=r"""__device__ __forceinline__ uint32_t bmul2l(uint32_t a,uint32_t b) {
__nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return*reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a,uint32_t b) {
__nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return*reinterpret_cast<uint32_t*>(&r);
}
"""
WGS_part9=r"""__device__ __forceinline__ int ld_acquire(const int*p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
"""
WGS_part10=r"""const int E=p.M*8;
const int CH=((E+NW*32-1) / (NW*32))*32;
const int i0=warp*CH,i1=min(E,i0+CH);
if (tid<NW*32) S.wc[tid>>5][tid&31]=0;
"""
WGS_part11=r"""{
constexpr int LPT=(EMAX / 4+NT-1) / NT;
int4 ev[LPT];
const int E4=E>>2;
#pragma unroll
for (int k=0; k<LPT; ++k) {
const int i4=tid+k*NT;
ev[k]=i4<E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids)+i4) : make_int4(0,0,0,0);
}
#pragma unroll
for (int k=0; k<LPT; ++k) {
const int i4=tid+k*NT;
if (i4<E4) {
const int v[4]={ev[k].x-p.lo,ev[k].y-p.lo,ev[k].z-p.lo,ev[k].w-p.lo};
char4 c;
c.x=(signed char)((v[0]>=0&&v[0]<p.nloc) ? v[0] :-1);
c.y=(signed char)((v[1]>=0&&v[1]<p.nloc) ? v[1] :-1);
c.z=(signed char)((v[2]>=0&&v[2]<p.nloc) ? v[2] :-1);
c.w=(signed char)((v[3]>=0&&v[3]<p.nloc) ? v[3] :-1);
*reinterpret_cast<char4*>(&S.eid[i4*4])=c;
}
}
}
"""
WGS_part12=(
r"""CTA_SYNC();
""" +
CUDA_TPL_72 +
r"""if (e>=0&&lane==__ffs(peers)-1) S.wc[warp][e]+=__popc(peers);
}
CTA_SYNC();
if (warp==0) {
int c[NW];
int tot=0;
#pragma unroll
for (int w=0; w<NW; ++w) { c[w]=(lane<p.nloc) ? S.wc[w][lane] : 0; tot+=c[w]; }
int incl=tot;
#pragma unroll
for (int d=1; d<32; d <<= 1) { int v=__shfl_up_sync(0xffffffffu,incl,d); if (lane>=d) incl+=v; }
int off=incl-tot;
S.cnt[lane]=tot;
S.off[lane]=off;
int o2=off;
#pragma unroll
for (int w=0; w<NW; ++w) { S.wc[w][lane]=o2; o2+=c[w]; }
"""
)
WGS_part13=r"""int fi=nfj,si=nsj;
#pragma unroll
for (int d=1; d<32; d <<= 1) {
int v1=__shfl_up_sync(0xffffffffu,fi,d),v2=__shfl_up_sync(0xffffffffu,si,d);
if (lane>=d) { fi+=v1; si+=v2; }
}
const int nfTot=__shfl_sync(0xffffffffu,fi,31),nsTot=__shfl_sync(0xffffffffu,si,31);
int fj=fi-nfj,sj=nfTot+si-nsj;
for (int q=0; q<nfj; ++q) {
S.jE[fj+q]=lane; S.jS[fj+q]=off+q*FT_T; S.jC[fj+q]=min(FT_T,tot-q*FT_T);
}
"""
WGS_part14=(
CUDA_TPL_72 +
r"""if (e>=0) {
const int q=S.wc[warp][e]+__popc(peers&((1u<<lane)-1u));
S.ent[q]=(short)i;
S.pos[i]=(short)q;
} else if (i<i1) {
S.pos[i]=-1;
}
__syncwarp();
if (e>=0&&lane==__ffs(peers)-1) S.wc[warp][e]+=__popc(peers);
__syncwarp();
}
CTA_SYNC();
}
__device__ __forceinline__ float codex_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float codex_effective(float w) { return codex_bf16(1.f+w); }
__device__ __forceinline__ float probe_q(float v) {
return v;
}
"""
)
WGS_part15=r"""__device__ __forceinline__ uint32_t smem_u32(const void*p) { return (uint32_t)__cvta_generic_to_shared(p); }
"""
WGS_part16=r"""__device__ __forceinline__ void mbar_init(uint64_t*bar,int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t*bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t*bar,uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)),"r"(parity) : "memory");
}
"""
WGS_part17=r"""}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr,uint32_t lbo,uint32_t sbo) {
return (uint64_t)((saddr>>4)&0x3FFF)|((uint64_t)((lbo>>4)&0x3FFF)<<16)|((uint64_t)((sbo>>4)&0x3FFF)<<32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template<int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
"""
WGS_part18=r"""#define OKC_WGSNX 3
constexpr int WGS_NS=3;
constexpr int WGS_NX=OKC_WGSNX;
constexpr int WGS_NT=FT_T / 8;
"""
WGS_part19=r"""constexpr int WGS_PIECE=OKC_SC6W ? 8960 : 9216;
constexpr int WGS_STG=OKC_SC6W ? 35840 : 36864;
"""
WGS_part20=r"""constexpr int WGS_XS=WGS_NT*4096;
constexpr int BW_F=0,BW_E=3,BX_F=6,BX_E=6+WGS_NX;
static_assert(BX_E+WGS_NX<=24,"WGS barriers");
constexpr int WGS_SLOTS=160;
constexpr int WGS_FIXW=WGS_NT*512;
constexpr size_t WGS_FIXF=(size_t)2*WGS_SLOTS*4*WGS_FIXW+2*WGS_SLOTS*4+136*16;
__device__ __forceinline__ float*wgs_fix(const Params&p,int pb) {
return p.ybuf+(size_t)EMAX*HD+(size_t)pb*WGS_SLOTS*4*WGS_FIXW;
}
__device__ __forceinline__ int*wgs_cnt(const Params&p,int pb) {
return reinterpret_cast<int*>(p.ybuf+(size_t)EMAX*HD+(size_t)2*WGS_SLOTS*4*WGS_FIXW)+pb*WGS_SLOTS*4;
}
"""
WGS_part21=r"""constexpr int MF_CE=0,MF_EXIT=64,MF_XR=128,MF_XRS=96,MF_DA=384,MF_INTS=4096;
static_assert(JMAX<=MF_XRS&&MF_DA+2*JMAX*16<=MF_INTS,"MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem&S) {
"""
WGS_part22=r"""int v;
asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
return v;
"""
WGS_part23=r"""}
__device__ __forceinline__ int*mf_xr(const Params&p,const Smem&S) { return p.xready+((OKC_MFIN&&(OKC_MFQ&2)) ? mf_gen(S)*MF_XRS : 0); }
__device__ __forceinline__ int*mf_da(const Params&p,const Smem&S) { return p.doneAs+((OKC_MFIN&&(OKC_MFQ&1)) ? mf_gen(S)*(JMAX*16) : 0); }
"""
WGS_part24=r"""#define OKC_WGSA 112,135,140,158,173,185,200,207
#define OKC_WGSB 100,104,115,123,132,144,156,174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
unsigned long long r=0;
for (int i=0; i<8; ++i) r |= (unsigned long long)(c[i]&255)<<(8*i);
return r;
}
constexpr int WGS_CA[8]={OKC_WGSA};
constexpr int WGS_CB[8]={OKC_WGSB};
constexpr unsigned long long WGS_PA=wgs_pack8(WGS_CA),WGS_PB=wgs_pack8(WGS_CB);
static_assert(WGS_CA[0]>0&&WGS_CA[7]<256&&WGS_CB[0]>0&&WGS_CB[7]<256,"WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb,int cnt) {
return (int)(((pb ? WGS_PB : WGS_PA)>>(8*(((cnt+7)>>3)-1)))&255ull);
}
#define OKC_WGSREORD 1
#define OKC_GATHB 8
"""
WGS_part25=(
r"""#define OKC_WGSGS 2
__device__ __forceinline__ void wgs_wait(uint64_t*bar,uint32_t parity,int tag) {
(void)tag;
mbar_wait(bar,parity);
}
template<int NTT>struct WGSMMA;
template<>struct WGSMMA<1>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<2>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<3>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<4>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<5>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<6>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<7>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]),"=f"(d[6][0]),"=f"(d[6][1]),"=f"(d[6][2]),"=f"(d[6][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]),"+f"(d[6][0]),"+f"(d[6][1]),"+f"(d[6][2]),"+f"(d[6][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
template<>struct WGSMMA<8>{
""" +
CUDA_TPL_04 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
: "=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]),"=f"(d[6][0]),"=f"(d[6][1]),"=f"(d[6][2]),"=f"(d[6][3]),"=f"(d[7][0]),"=f"(d[7][1]),"=f"(d[7][2]),"=f"(d[7][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
""" +
CUDA_TPL_03 +
r"""asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
: "+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]),"+f"(d[6][0]),"+f"(d[6][1]),"+f"(d[6][2]),"+f"(d[6][3]),"+f"(d[7][0]),"+f"(d[7][1]),"+f"(d[7][2]),"+f"(d[7][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
};
__device__ __forceinline__ int wgs_split(int pb,int g0,int g1) {
const int ue=((g1-1)>>4)<<4;
return (OKC_WGSREORD&&pb==0&&(g1&15)!=0&&ue>g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params&p,Smem&S);
__device__ void wgs_wproducer(const Params&p,Smem&S,unsigned char*ring) {
WS_JOIN();
"""
)
WGS_part26=(
r"""int ws=0,n=0;
uint32_t wph=0;
""" +
CUDA_TPL_99 +
r"""const unsigned char*base=pb ? p.wBs : p.wAs;
#pragma unroll 1
for (int i=0,gs=sp; i<g1-g0; ++i,++gs,++n) {
if (gs==g1) gs=g0;
const int u=gs>>4,st=gs&15;
const int j=u>>ubl,ub=u&((1<<ubl)-1);
if (n>=WGS_NS) wgs_wait(S.bars+BW_E+ws,wph ^ 1,1000+gs);
"""
)
WGS_part27=r"""if (n>=2&&p.M<=64) { const int pn=n-2; wgs_wait(S.bars+BW_F+pn % WGS_NS,(uint32_t)(pn / WGS_NS)&1u,5000+gs); }
uint64_t*bar=S.bars+BW_F+ws;
const unsigned char*src=base+((size_t)(((S.jE[j]<<ubl)+ub)*16+st))*(size_t)WGS_STG;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(WGS_STG) : "memory");
"""
WGS_part28=r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
"""
WGS_part29=r"""::"r"(smem_u32(ring+ws*UNIT_BYTES)),"l"(src),"r"(WGS_STG),"r"(smem_u32(bar)) L2H_ARG : "memory");
"""
WGS_part30=r"""if (++ws==WGS_NS) { ws=0; wph ^= 1; }
}
}
}
constexpr int WGS_XROWS=EMAX+8*JMAX;
__device__ void wgs_xproducer(const Params&p,Smem&S,unsigned char*ring) {
asm volatile("bar.sync 7, %0;\n" ::"n"(NT+32) : "memory");
"""
WGS_part31=(
r"""unsigned char*xring=ring+WGS_NS*UNIT_BYTES;
int xs=0,n=0;
uint32_t xph=0;
""" +
CUDA_TPL_99 +
r"""const __nv_bfloat16*xsrc=pb ? p.xB : p.xA;
int curj=-1,npad=8;
const __nv_bfloat16*jb=xsrc;
#pragma unroll 1
for (int i=0,gs=sp; i<g1-g0; ++i,++gs,++n) {
if (gs==g1) gs=g0;
const int u=gs>>4,st=gs&15;
const int j=u>>ubl;
if (n>=WGS_NX) wgs_wait(S.bars+BX_E+xs,xph ^ 1,2000000+gs);
if (j!=curj) {
curj=j;
npad=((S.jC[j]+7)>>3)<<3;
jb=xsrc+(size_t)S.jrow[j]*HD;
"""
)
WGS_part32=r"""if (!pb&&!(OKC_WGSX&8)) { while (ld_acquire(mf_xr(p,S)+j)<npad) __nanosleep(32); }
}
if (pb&&!(OKC_WGSX&8)) { while (ld_acquire(mf_da(p,S)+j*16+st)<8) __nanosleep(32); }
"""
WGS_part33=(
r"""uint64_t*bar=S.bars+BX_F+xs;
const uint32_t bytes=(uint32_t)npad*512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(bytes) : "memory");
""" +
CUDA_TPL_48 +
r"""::"r"(smem_u32(xring+xs*WGS_XS)),"l"(jb+(size_t)st*npad*256),"r"(bytes),"r"(smem_u32(bar)) : "memory");
if (++xs==WGS_NX) { xs=0; xph ^= 1; }
}
}
}
"""
)
WGS_part34=r"""const int R=S.jrow[nj];
const float rG=__fdividef(1.f,(float)gridDim.x);
const int q0=muldiv_g(R,blockIdx.x,gridDim.x,rG),q1=muldiv_g(R,blockIdx.x+1,gridDim.x,rG);
int j=0;
static_assert(NT*8==HD,"one 16 B chunk per thread per row");
constexpr int GB=OKC_GATHB;
for (int qb=q0; qb<q1; qb+=GB) {
uint4 v[GB];
uint4*d[GB];
#pragma unroll
for (int k=0; k<GB; ++k) {
const int q=qb+k;
d[k]=nullptr;
if (q<q1) {
while (S.jrow[j+1]<=q) ++j;
const int r=q-S.jrow[j],cnt=S.jC[j];
if (r<cnt) {
const int ntt=(cnt+7)>>3;
"""
WGS_part35=r"""{
const int G=tid&31;
const unsigned*xs32=reinterpret_cast<const unsigned*>(p.x+(size_t)(S.ent[S.jS[j]+r]>>3)*HD+(tid>>5)*256)
+(8*((G>>1)&3)+2*(G>>3)+(G&1));
v[k]=make_uint4(__ldg(xs32),__ldg(xs32+32),__ldg(xs32+64),__ldg(xs32+96));
}
"""
WGS_part36=r"""}
}
}
#pragma unroll
for (int k=0; k<GB; ++k)
if (d[k])*d[k]=v[k];
}
CTA_SYNC();
if (tid==0) {
int jj=0;
for (int q=q0; q<q1;) {
while (S.jrow[jj+1]<=q) ++jj;
const int e=min(q1,S.jrow[jj+1]);
"""
WGS_part37=r"""asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p,S)+jj),"r"(e-q) : "memory");
q=e;
}
}
}
struct WgsPend { int kind,u,slot,nst; };
"""
WGS_part38=r"""__device__ __forceinline__ void wgs_epi_tile(const Params&p,const Smem&S,int j,int r16,int nt,const float*d4) {
const int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
"""
WGS_part39=r"""const int cnt=S.jC[j],jst=S.jS[j],e=S.jE[j];
if (!PB) {
const int col=r16*8+g,ntt=(cnt+7)>>3;
const float gsc=p.gsA[e]*TWO62;
"""
WGS_part40=r"""#pragma unroll
for (int h=0; h<2; ++h) {
const int tk=nt*8+2*t+h;
if (tk<cnt) {
const float gt=codex_bf16(d4[h]*gsc),up=codex_bf16(d4[2+h]*gsc);
const float v=SILU_DIV(gt,1.f+__expf(-gt))*up;
"""
WGS_part41=r"""__float2bfloat16(probe_q(v)));
}
}
} else {
const int n0=r16*16+g,tok0=nt*8+2*t;
const float gsc=p.gsB[e]*TWO62;
float wy[4];
#pragma unroll
for (int k=0; k<4; ++k) wy[k]=codex_bf16(d4[k]*gsc);
const float w0=(codex_effective(__bfloat162float(__ldg(p.normw+n0)))),w1=(codex_effective(__bfloat162float(__ldg(p.normw+n0+8))));
#pragma unroll
for (int h=0; h<2; ++h) {
const int tk=tok0+h;
if (tk<cnt) {
"""
WGS_part42=r"""st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf)+((size_t)(jst+tk)*HD+n0),__float2bfloat16(wy[h]));
st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf)+((size_t)(jst+tk)*HD+n0+8),__float2bfloat16(wy[2+h]));
"""
WGS_part43=r"""__device__ __forceinline__ void wgs_flush(const Params&p,Smem&S,WgsPend&pd) {
if (pd.kind==0) return;
"""
WGS_part44=r"""constexpr int UBL=PB ? 4 : 5;
const int j=pd.u>>UBL,ub=pd.u&((1<<UBL)-1);
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
"""
WGS_part45=r"""if (pd.kind==4) {
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl+MF_CE+((OKC_MFP&8) ? pd.slot : (int)(mf_gen(S)*32+S.jE[j]))),"r"(1) : "memory");
pd.kind=0;
return;
}
"""
WGS_part46=r"""if (pd.kind==1) {
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p,S)+j*16+(ub>>1)),"r"(1) : "memory");
"""
WGS_part47=r"""pd.kind=0;
return;
}
int*fc=wgs_cnt(p,PB)+pd.slot*4+wg;
constexpr bool DF=(OKC_WGSDFIN>>(PB ? 1 : 0))&1;
if constexpr (DF) {
if (pd.kind==2) {
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc),"r"(pd.nst) : "memory");
pd.kind=0;
return;
}
if (wt==0) { while (ld_acquire(fc)<16-pd.nst) __nanosleep(32); }
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
pd.kind=0;
} else {
if (wt==0) {
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc),"r"(pd.nst) : "memory");
S.wglast[wg]=old+pd.nst==16;
}
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
const bool last=S.wglast[wg];
pd.kind=0;
if (!last) return;
}
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
float*fb=wgs_fix(p,PB)+(size_t)(pd.slot*4+wg)*WGS_FIXW+wt*4;
const int ntt=(S.jC[j]+7)>>3,r16=ub*16+wg*4+wp;
for (int nt0=0; nt0<ntt; nt0+=2) {
float4 v[2];
#pragma unroll
for (int k=0; k<2; ++k)
if (nt0+k<ntt) v[k]=__ldcg(reinterpret_cast<const float4*>(fb+(nt0+k)*512));
#pragma unroll
for (int k=0; k<2; ++k)
if (nt0+k<ntt) {
*reinterpret_cast<float4*>(fb+(nt0+k)*512)=make_float4(0.f,0.f,0.f,0.f);
const float d4[4]={v[k].x,v[k].y,v[k].z,v[k].w};
"""
WGS_part48=r"""if (PB) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl+MF_CE+mf_gen(S)*32+S.jE[j]),"r"(1) : "memory");
}
"""
WGS_part49=r"""if (!PB) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p,S)+j*16+(ub>>1)),"r"(1) : "memory");
"""
WGS_part50=CUDA_shared0
WGS_part51=r"""__device__ __forceinline__ void wgs_seg(const Params&p,Smem&S,unsigned char*ring,int u,int s0,int s1,int slot,
int&seq,WgsPend&pd) {
"""
WGS_part52=r"""const int tid=threadIdx.x,lane=tid&31;
const int warp=WARP_IDX(tid);
const int wg=warp>>2,wp=warp&3,g=lane>>2,wt=tid&127;
constexpr int UBL=PB ? 4 : 5;
const uint32_t k16c=(OKC_SC6W ? 4u : 16u)+p.zero;
"""
WGS_part53=r"""const uint32_t xring_s=smem_u32(ring+WGS_NS*UNIT_BYTES);
float d[WGS_NT][4];
constexpr int GS=OKC_WGSGS;
uint32_t af[2][GS][4];
int prev=-1;
"""
WGS_part54=r"""const unsigned char*pc0=ring+wg*WGS_PIECE;
auto stage=[&](auto first) {
constexpr bool FIRST=decltype(first)::value;
const int ws=seq % WGS_NS,xs=seq % WGS_NX;
wgs_wait(S.bars+BW_F+ws,(uint32_t)(seq / WGS_NS)&1u,3000000+seq);
const unsigned char*pc=pc0+ws*UNIT_BYTES;
wgs_wait(S.bars+BX_F+xs,(uint32_t)(seq / WGS_NX)&1u,4000000+seq);
const uint64_t xd=xd0+(uint64_t)(uint32_t)(xs*(WGS_XS>>4));
uint4 cwn=*reinterpret_cast<const uint4*>(pc+(wp*32+lane)*16);
"""
WGS_part55=r"""// (bytes of 4 v, see harness/make_sc6.py) are built here once and stay in registers for the 4 load groups
uint32_t sgs[4];
{
const int tt=wp*32+lane;
const uint32_t W=*reinterpret_cast<const uint32_t*>(pc+8192+tt*4);
const uint32_t H=static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc+8192+512+tt*2));
const uint32_t X=W&0xFCFCFCFCu,Hm=H&0xFCFCu;
const uint32_t p6=(W&0x00030303u)*0x04104000u;
const uint32_t p7=((H&0x0303u)|(W&0x03000000u))*0x10400004u;
sgs[0]=__byte_perm(X,0u,0x4140u)*k16c+0x60006000u;
sgs[1]=__byte_perm(X,0u,0x4342u)*k16c+0x60006000u;
sgs[2]=__byte_perm(Hm,0u,0x4140u)*k16c+0x60006000u;
sgs[3]=__byte_perm(p6,p7,0x0703u)*k16c+0x60006000u;
}
"""
WGS_part56=r"""} else if (lane==0) {
mbar_arrive1(S.bars+BW_E+ws);
}
#pragma unroll
for (int h=0; h<4 / GS; ++h) {
const int ci=lg*(4 / GS)+h;
#pragma unroll
for (int jj=0; jj<GS; ++jj) {
const int js=h*GS+jj;
const uint32_t q=js==0 ? cwg.x : js==1 ? cwg.y : js==2 ? cwg.z : cwg.w;
uint32_t r0,r1,r2,r3;
"""
WGS_part57=r"""af[ci&1][jj][0]=bmul2l(r0,sgp); af[ci&1][jj][1]=bmul2h(r1,sgp);
af[ci&1][jj][2]=bmul2l(r2,sgp); af[ci&1][jj][3]=bmul2h(r3,sgp);
}
wg_fence();
#pragma unroll
for (int jj=0; jj<GS; ++jj) {
if (FIRST&&ci==0&&jj==0)
WGSMMA<NTT>::mma0(d,af[0][0][0],af[0][0][1],af[0][0][2],af[0][0][3],xd);
else
WGSMMA<NTT>::mma(d,af[ci&1][jj][0],af[ci&1][jj][1],af[ci&1][jj][2],af[ci&1][jj][3],
"""
WGS_part58=r"""}
wg_commit();
wg_wait<1>();
if (ci==0) {
if (prev>=0) {
if (lane==0) mbar_arrive1(S.bars+BX_E+prev);
prev=-1;
}
}
"""
WGS_part59=r"""}
}
prev=xs;
++seq;
};
stage(std::true_type{});
#pragma unroll 1
for (int st=s0+1; st<s1; ++st) stage(std::false_type{});
wg_wait<0>();
if (lane==0) mbar_arrive1(S.bars+BX_E+prev);
if (OKC_WGSX&8) { if (d[0][0]==1234.5f) S.wglast[0]=7; return; }
if (slot>=0) {
float*fb=wgs_fix(p,PB)+(size_t)(slot*4+wg)*WGS_FIXW+wt*4;
#pragma unroll
for (int nt=0; nt<NTT; ++nt)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb+nt*512),"f"(d[nt][0]),"f"(d[nt][1]),
"f"(d[nt][2]),"f"(d[nt][3]) : "memory");
pd=WgsPend{(((OKC_WGSDFIN>>(PB ? 1 : 0))&1)&&(PB ? s0==0 : s1==16)) ? 3 : 2,u,slot,s1-s0};
return;
}
const int j=u>>UBL,r16=(u&((1<<UBL)-1))*16+wg*4+wp;
#pragma unroll
"""
WGS_part60=r"""__device__ __forceinline__ void wgs_phase(const Params&p,Smem&S,unsigned char*ring,int g0,int g1,int&seq) {
constexpr int UBL=PB ? 4 : 5;
WgsPend pd{0,0,0,0};
#pragma unroll 1
for (int gs=wgs_split(PB,g0,g1),ge=g1;;) {
if (gs>=ge) {
const int a0=S.wgr[2*PB],a1=S.wgr[2*PB+1],sp=wgs_split(PB,a0,a1);
if (ge==a1&&sp>a0) { gs=a0; ge=sp; } else break;
}
const int u=gs>>4,s0=gs&15,s1=min(16,s0+(ge-gs));
const int slot=(s1-s0==16) ?-1 : (s0==0 ? (int)blockIdx.x : wgs_cta_of(S,PB,u<<4,gridDim.x));
const int ntt=(S.jC[u>>UBL]+7)>>3;
switch (ntt) {
"""
WGS_part61=r"""#define OKC_WGSU 160
#define OKC_WGSUB 140
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
"""
WGS_part62=r"""__device__ __forceinline__ int wgs_stage_at(const Smem&S,int nj,int pb,uint32_t x) {
const int*pre=pb ? S.wcpB : S.wcp;
int lo=0,hi=nj;
while (hi-lo>1) { const int mid=(lo+hi)>>1; if ((uint32_t)pre[mid]<=x) lo=mid; else hi=mid; }
"""
WGS_part63=r"""const uint32_t cs=(uint32_t)wgs_cost(pb,S.jC[lo]),U=(uint32_t)wgs_unitc(pb),cu=16u*cs+U;
const uint32_t r=x-(uint32_t)pre[lo],un=r / cu,rem=r-un*cu;
const uint32_t st=rem<U ? 0u : min(15u,(rem-U) / cs);
return (lo<<(9-pb))+(int)(un*16u+st);
"""
WGS_part64=r"""const int lane=threadIdx.x&31;
const int nj=S.njF+S.njS;
const int G=gridDim.x,c=blockIdx.x;
uint32_t carryA=0,carryB=0;
for (int j0=0; j0<nj; j0+=32) {
const int j=j0+lane;
uint32_t ia=0,ib=0;
if (j<nj) {
ia=((uint32_t)wgs_cost(0,S.jC[j])*16u+OKC_WGSU)<<5;
ib=((uint32_t)wgs_cost(1,S.jC[j])*16u+OKC_WGSUB)<<4;
}
uint32_t sa=ia,sb=ib;
#pragma unroll
for (int d=1; d<32; d <<= 1) {
const uint32_t va=__shfl_up_sync(0xffffffffu,sa,d),vb=__shfl_up_sync(0xffffffffu,sb,d);
if (lane>=d) { sa+=va; sb+=vb; }
}
if (j<nj) { S.wcp[j]=(int)(carryA+sa-ia); S.wcpB[j]=(int)(carryB+sb-ib); }
carryA+=__shfl_sync(0xffffffffu,sa,31);
carryB+=__shfl_sync(0xffffffffu,sb,31);
}
if (lane==0) { S.wcp[nj]=(int)carryA; S.wcpB[nj]=(int)carryB; S.wtot=carryA; S.wtotB=carryB; }
__syncwarp();
const int l4=lane&3,pbl=l4>>1,kk=l4&1;
const uint32_t tot=pbl ? carryB : carryA;
int res;
if (kk==1&&c==G-1) res=nj<<(9-pbl);
else res=wgs_stage_at(S,nj,pbl,tot*(uint32_t)(c+kk) / (uint32_t)G);
if (lane<4) S.wgr[lane]=res;
__syncwarp();
"""
WGS_part65=r"""}
__device__ __forceinline__ int wgs_cta_of(const Smem&S,int pb,int s,int G) {
const uint32_t tot=pb ? S.wtotB : S.wtot;
const int j=s>>(9-pb);
"""
WGS_part66=r"""const uint32_t sj=(uint32_t)(s&((1<<(9-pb))-1)),cs=(uint32_t)wgs_cost(pb,S.jC[j]),U=(uint32_t)wgs_unitc(pb);
const uint32_t xe=(uint32_t)(pb ? S.wcpB : S.wcp)[j]+(sj>>4)*(16u*cs+U)+U+((sj&15u)+1u)*cs;
"""
WGS_part67=r"""int c=(int)(((xe-1)*(unsigned long long)G) / tot);
if (c>G-1) c=G-1;
while (c+1<G&&tot*(uint32_t)(c+1) / (uint32_t)G<xe) ++c;
while (c>0&&tot*(uint32_t)c / (uint32_t)G>=xe) --c;
return c;
}
"""
WGS_part68=r"""template<bool BIG>
__global__ void __launch_bounds__(NTL,1) moe_fused(Params p) {
Smem&S=*reinterpret_cast<Smem*>(smem_raw);
"""
WGS_part69=r"""if (tid>=NT) {
if (tid<NT+32) wgs_wproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
return;
}
"""
WGS_part70=r"""for (int li=blockIdx.x*NT+tid; li<p.M*(HD*2 / 128); li+=gridDim.x*NT)
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x)+(size_t)li*128));
for (int i=tid; i<(OKC_PRMTSC ? 0 : 256); i+=NT) {
const int sgn=i>>7,ex=(i>>3)&15,mt=i&7;
uint32_t b;
if (ex==15&&mt==7) {
b=0xFFFFu;
} else {
float v=ex==0 ? (float)mt*0x1p-9f : (1.f+(float)mt*0.125f)*__int_as_float((ex-7+127)<<23);
v*=0x1p64f;
b=__float_as_uint(sgn ?-v : v)>>16;
}
S.lut[i]=b|(b<<16);
}
if (tid==0) {
"""
WGS_part71=r"""for (int k=0; k<BX_E+WGS_NX; ++k) mbar_init(S.bars+k,k<BW_E ? 1 : k<BX_F ? NW : k<BX_E ? 1 : NW);
"""
WGS_part72=r"""const int gen=atomicInc(reinterpret_cast<unsigned*>(p.mfl+MF_EXIT),2u*gridDim.x-1u)>=gridDim.x ? 1 : 0;
"""
WGS_part73=r"""{
const int o=1-S.gen;
for (int i=blockIdx.x*NT+tid; i<32+MF_XRS+JMAX*16; i+=gridDim.x*NT) {
if (i<32) p.mfl[MF_CE+o*32+i]=0;
else if (i<32+MF_XRS) p.mfl[MF_XR+o*MF_XRS+(i-32)]=0;
else p.mfl[MF_DA+o*(JMAX*16)+(i-32-MF_XRS)]=0;
}
}
"""
WGS_part74=r"""if (tid<32) {
const int nj=S.njF+S.njS;
int carry=0;
for (int j0=0; j0<nj; j0+=32) {
const int j=j0+tid;
const int v=j<nj ? (((S.jC[j]+7)>>3)<<3) : 0;
int incl=v;
#pragma unroll
for (int d=1; d<32; d <<= 1) { const int t=__shfl_up_sync(0xffffffffu,incl,d); if (tid>=d) incl+=t; }
if (j<nj) S.jrow[j]=carry+incl-v;
carry+=__shfl_sync(0xffffffffu,incl,31);
}
if (tid==0) S.jrow[nj]=carry;
}
CTA_SYNC();
"""
WGS_part75=r"""{
static_assert(HD==NT*8,"8 columns per thread");
float4*held=reinterpret_cast<float4*>(xbuf);
float*red=reinterpret_cast<float*>(xbuf)+NT*64;
const int lane=tid&31,warp=WARP_IDX(tid);
for(int tk=blockIdx.x;tk<p.M;tk+=gridDim.x){
"""
WGS_part76=r"""if(tid<8&&S.pos[tk*8+tid]>=0){
const int e=S.eid[tk*8+tid],tot=S.cnt[e];
const int target=64*(tot>SK_T?(tot+FT_T-1)/FT_T:1);
const int*cp=p.mfl+MF_CE+S.gen*32+e;
for(int n=0;ld_acquire(cp)<target&&n<4000000;++n){if(OKC_MFS)__nanosleep(OKC_MFS);}
}
CTA_SYNC();
"""
WGS_part77=r"""#pragma unroll
for(int sl=0;sl<8;++sl){
const int q=S.pos[tk*8+sl];
float ps=0.f;
if(q>=0){
const uint4 yr=__ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf)+(size_t)q*HD)+tid);
"""
WGS_part78=r"""const float2 y0=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)),y1=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
const float2 y2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)),y3=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
const __nv_bfloat16*nw=p.normw+tid*8;
const float4 a=make_float4(y0.x*codex_effective(__bfloat162float(__ldg(nw+0))),y0.y*codex_effective(__bfloat162float(__ldg(nw+1))),y1.x*codex_effective(__bfloat162float(__ldg(nw+2))),y1.y*codex_effective(__bfloat162float(__ldg(nw+3))));
const float4 b=make_float4(y2.x*codex_effective(__bfloat162float(__ldg(nw+4))),y2.y*codex_effective(__bfloat162float(__ldg(nw+5))),y3.x*codex_effective(__bfloat162float(__ldg(nw+6))),y3.y*codex_effective(__bfloat162float(__ldg(nw+7))));
"""
WGS_part79=r"""held[(sl*2)*NT+tid]=a;held[(sl*2+1)*NT+tid]=b;
ps=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w+b.x*b.x+b.y*b.y+b.z*b.z+b.w*b.w;
#pragma unroll
for(int o=16;o>0;o>>=1)ps+=__shfl_xor_sync(0xffffffffu,ps,o);
}
if(lane==0)red[warp*8+sl]=ps;
}
CTA_SYNC();
if(tid<8){float tsum=0.f;for(int w=0;w<NW;++w)tsum+=red[w*8+tid];red[NW*8+tid]=tsum;}
CTA_SYNC();
float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
for(int sl=0;sl<8;++sl){
if(S.pos[tk*8+sl]>=0){
const float r=p.topk_w[tk*8+sl]*rsqrtf(red[NW*8+sl]*(1.f/HD)+1e-8f);
const float4 a=held[(sl*2)*NT+tid],b=held[(sl*2+1)*NT+tid];
acc[0]+=r*a.x;acc[1]+=r*a.y;acc[2]+=r*a.z;acc[3]+=r*a.w;acc[4]+=r*b.x;acc[5]+=r*b.y;acc[6]+=r*b.z;acc[7]+=r*b.w;
}
}
uint4 out;uint32_t*ow=reinterpret_cast<uint32_t*>(&out);
#pragma unroll
for(int i=0;i<4;++i){__nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);ow[i]=*reinterpret_cast<uint32_t*>(&v);}
*reinterpret_cast<uint4*>(p.out+(size_t)tk*HD+tid*8)=out;
"""
WGS_part80=r"""const size_t final_bytes=((size_t)okc::NT*64+(size_t)okc::NW*8+8)*sizeof(float);
return base+(ring>final_bytes?ring:final_bytes);
"""
WGS_part81=r"""}
static int g_okc_pdl=0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
void okc_set_pdl(int64_t on) { g_okc_pdl=on ? 1 : 0; }
"""
WGS_part82=r"""std::vector<int64_t>okc_attrs() {
cudaFuncAttributes a0,a1;
cudaFuncGetAttributes(&a0,okc::moe_fused<false>);
cudaFuncGetAttributes(&a1,okc::moe_fused<true>);
return {a0.numRegs,(int64_t)a0.localSizeBytes,(int64_t)a0.sharedSizeBytes,a1.numRegs,(int64_t)a1.localSizeBytes,(int64_t)a1.sharedSizeBytes};
}
"""
WGS_part83=r"""void okc_run(std::vector<torch::Tensor>w,std::vector<torch::Tensor>scratch,torch::Tensor x,torch::Tensor ids,
torch::Tensor tw,torch::Tensor out,int64_t lo,int64_t nloc,int64_t grid) {
okc::Params p;
p.wA=(const uint4*)w[0].data_ptr(); p.sA=(const uint4*)w[1].data_ptr(); p.gsA=(const float*)w[2].data_ptr();
p.wB=(const uint4*)w[3].data_ptr(); p.sB=(const uint4*)w[4].data_ptr(); p.gsB=(const float*)w[5].data_ptr();
p.lut=(const uint32_t*)w[6].data_ptr(); p.normw=(const __nv_bfloat16*)w[7].data_ptr();
p.wAf=(const unsigned char*)w[8].data_ptr(); p.wBf=(const unsigned char*)w[9].data_ptr();
p.wAu=(const unsigned char*)w[10].data_ptr(); p.wBu=(const unsigned char*)w[11].data_ptr();
if (w.size()>13) { p.wAn=(const unsigned char*)w[12].data_ptr(); p.wBn=(const unsigned char*)w[13].data_ptr(); }
else { p.wAn=p.wAf; p.wBn=p.wBf; }
"""
WGS_part84=r"""TORCH_CHECK(w.size()>13,"OKC_WGS needs the WGS weight copies (w[12], w[13])");
TORCH_CHECK((size_t)scratch[1].numel()>=(size_t)okc::EMAX+(size_t)okc::EMAX*okc::HD+okc::WGS_FIXF,
"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
p.wAs=(const unsigned char*)w[12].data_ptr(); p.wBs=(const unsigned char*)w[13].data_ptr();
"""
WGS_part85=r"""p.zero=0;
p.x=(const __nv_bfloat16*)x.data_ptr(); p.topk_ids=(const int*)ids.data_ptr(); p.topk_w=(const float*)tw.data_ptr();
p.M=(int)x.size(0); p.lo=(int)lo; p.nloc=(int)nloc;
"""
WGS_part86=r"""TORCH_CHECK(((uintptr_t)ids.data_ptr()&15)==0&&ids.is_contiguous(),"topk_ids must be 16 B aligned and contiguous");
"""
WGS_part87=r"""int*ib=(int*)scratch[0].data_ptr();
p.ctr=ib; p.doneA=ib+8;
p.ss=(float*)scratch[1].data_ptr();
TORCH_CHECK(scratch[0].numel()>=8+1024+okc::EMAX,"scratch[0] needs the second ss copy");
p.ss1=reinterpret_cast<float*>(ib+8+1024);
"""
WGS_part88=r"""TORCH_CHECK((size_t)scratch[2].numel()>=((size_t)okc::EMAX+2*(size_t)okc::WGS_XROWS)*okc::HD,
"OKC_WGS needs xA / xB after inter (scratch[2])");
p.xA=p.inter+(size_t)okc::EMAX*okc::HD;
p.xB=p.xA+(size_t)okc::WGS_XROWS*okc::HD;
p.xready=ib+8+512;
"""
WGS_part89=r"""p.doneAs=reinterpret_cast<int*>(p.ybuf+(size_t)okc::EMAX*okc::HD+(size_t)2*okc::WGS_SLOTS*4*okc::WGS_FIXW)+2*okc::WGS_SLOTS*4;
"""
WGS_part90=r"""TORCH_CHECK((size_t)scratch[0].numel()>=(size_t)(8+1024+okc::EMAX+okc::MF_INTS),"MFIN needs the flag region in scratch[0]");
"""
WGS_part91=r"""p.out=(__nv_bfloat16*)out.data_ptr();
p.dbg=scratch.size()>3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
static bool attr=false;
"""
WGS_part92=r"""(void)e0; (void)e1;
attr=true;
}
cudaStream_t st=at::cuda::getCurrentCUDAStream();
// leaves the skinny loop's code and registers as tuned
if (g_okc_pdl) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)grid);
cfg.blockDim=dim3(okc::NTL);
cfg.dynamicSmemBytes=sm;
cfg.stream=st;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;
cfg.numAttrs=1;
"""
_CX18_INDEXED_CUDA=(r"""// Fixed retained WGS configuration; original Python shape/weight fallback is external.
#ifndef OKC_MFIN
#define OKC_MFIN 1
#endif
#ifndef OKC_MFP
#define OKC_MFP 15
#endif
#ifndef OKC_MFQ
#define OKC_MFQ 47
#endif
#ifndef OKC_MFS
#define OKC_MFS 0
#endif
#ifndef OKC_NW
#define OKC_NW 16
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 1
#endif
#ifndef OKC_SC6S
#define OKC_SC6S 0
#endif
#ifndef OKC_SC6W
#define OKC_SC6W 1
#endif
#ifndef OKC_WGS
#define OKC_WGS 1
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#include<cuda_bf16.h>
#include<type_traits>
#include<cuda_runtime.h>
#include<stdint.h>
#define OKC_FT_T 64
#define OKC_BIGM 64
#define OKC_WGSX 0
#define SILU_DIV(a,b) __fdividef((a),(b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu,(t)>>5,0)
#define OKC_WSNR 4
namespace okc {
""" + WGS_part0 + WGS_part1 + r"""constexpr int NRB=OKC_WS ? OKC_WSNR : 2;
""" + WGS_part2 + WGS_part3 + r"""
""" + WGS_part4 + r"""int*mfl;
""" + WGS_part5 + r"""float*sspart;
};
struct Smem {
uint32_t lut[256];
float red[1][1][1][RED_W];
""" + WGS_part6 + r"""int wgr[4];
""" + WGS_part7 + r"""
""" + WGS_part8 + r"""extern __shared__ __align__(1024) unsigned char smem_raw[];
""" + WGS_part9 + r"""// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void route(const Params&p,Smem&S) {
const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
""" + WGS_part10 + WGS_part11 + WGS_part12 + r"""const int nfj=tot>SK_T ? (tot+FT_T-1) / FT_T : 0;
const int nsj=(tot>0&&tot<=SK_T) ? 1 : 0;
""" + WGS_part13 + r"""if (nsj) { S.jE[sj]=lane; S.jS[sj]=off; S.jC[sj]=tot; }
if (lane==0) { S.njF=nfTot; S.njS=nsTot; }
__syncwarp();
}
CTA_SYNC();
""" + WGS_part14 + r"""constexpr int UNIT_CODES=32768,UNIT_SC=OKC_SC6S ? 3072 : 4096,UNIT_BYTES=UNIT_CODES+UNIT_SC;
""" + WGS_part15 + r"""
""" + WGS_part16 + r"""// Exact K-major SW128 activation layout, used only for M256.
__device__ __forceinline__ uint32_t wgs_xoff(int n,int k) {
const uint32_t q=(k>>6)*1024u+n*128u+(k&63)*2u;
return (q^((q>>3)&0x70u))>>1;
""" + WGS_part17 + WGS_part18 + WGS_part19 + WGS_part20 + WGS_part21 + WGS_part22 + WGS_part23 + WGS_part24 + r"""#define OKC_WGSDFIN 2
#define OKC_WGSFCI 4
""" + WGS_part25 + r"""if ((threadIdx.x&31)!=0) return;
""" + WGS_part26 + WGS_part27 + WGS_part28 + WGS_part29 + WGS_part30 + r"""wgs_ranges(p,S);
__syncwarp();
WS_JOIN();
if ((threadIdx.x&31)!=0) return;
""" + WGS_part31 + WGS_part32 + WGS_part33 + r"""template<bool SW>
__device__ void wgs_gather(const Params&p,Smem&S) {
const int tid=threadIdx.x,nj=S.njF+S.njS;
""" + WGS_part34 + r"""if constexpr(SW) d[k]=reinterpret_cast<uint4*>(p.xA+(size_t)S.jrow[j]*HD+(size_t)((tid>>5)*ntt+(r>>3))*2048+wgs_xoff(r&7,(tid&31)*8));
else d[k]=reinterpret_cast<uint4*>(p.xA+(size_t)S.jrow[j]*HD)+((((tid>>5)*ntt+(r>>3))*32+(tid&31))*8+(r&7));
""" + WGS_part35 + WGS_part36 + WGS_part37 + r"""template<bool PB,bool SW>
""" + WGS_part38 + WGS_part39 + r"""__nv_bfloat16*xb=p.xB+(size_t)S.jrow[j]*HD+(SW ? 0 : col&7);
""" + WGS_part40 + r"""st_keep_bf16(xb+(SW ? (size_t)((col>>8)*ntt+nt)*2048+wgs_xoff(2*t+h,col&255) : (size_t)((((col>>8)*ntt+(tk>>3))*32+((col&255)>>3))*64+(tk&7)*8)),
""" + WGS_part41 + WGS_part42 + r"""}
}
}
}
template<bool PB,bool SW>
""" + WGS_part43 + r"""const int tid=threadIdx.x,warp=WARP_IDX(tid),wg=warp>>2,wp=warp&3,wt=tid&127;
""" + WGS_part44 + WGS_part45 + WGS_part46 + WGS_part47 + r"""wgs_epi_tile<PB,SW>(p,S,j,r16,nt0+k,d4);
}
}
if (wt==0)*fc=0;
""" + WGS_part48 + WGS_part49 + r"""}
}
""" + WGS_part50 + r"""template<bool PB,int NTT,bool SW>
""" + WGS_part51 + WGS_part52 + WGS_part53 + r"""const uint64_t xd0=SW ? (wg_desc(xring_s,16,4096)|(1ull<<62)) : wg_desc(xring_s,128,4096);
""" + WGS_part54 + WGS_part55 + r"""#pragma unroll
for (int lg=0; lg<4; ++lg) {
const uint4 cwg=cwn;
if (lg<3) {
cwn=*reinterpret_cast<const uint4*>(pc+(((lg+1)*4+wp)*32+lane)*16);
""" + WGS_part56 + r"""dq_x18(cwg, js, r0, r1, r2, r3);
const uint32_t sgp=sgs[js];
""" + WGS_part57 + r"""xd+(uint64_t)(SW ? (lg*64+(h*GS+jj)*2) : ((lg*4+h*GS+jj)*16)));
""" + WGS_part58 + r"""if (FIRST&&ci==OKC_WGSFCI&&pd.kind) wgs_flush<PB,SW>(p,S,pd);
""" + WGS_part59 + r"""for (int nt=0; nt<NTT; ++nt) wgs_epi_tile<PB,SW>(p,S,j,r16,nt,d[nt]);
if (!PB) pd=WgsPend{1,u,-1,0};
else pd=WgsPend{4,u,(OKC_MFP&8) ? (int)(mf_gen(S)*32+S.jE[j]) :-1,0};
}
template<bool PB,bool SW>
""" + WGS_part60 + r"""case 1: wgs_seg<PB,1,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 2: wgs_seg<PB,2,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 3: wgs_seg<PB,3,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 4: wgs_seg<PB,4,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 5: wgs_seg<PB,5,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 6: wgs_seg<PB,6,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 7: wgs_seg<PB,7,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
default: wgs_seg<PB,8,SW>(p,S,ring,u,s0,s1,slot,seq,pd); break;
}
gs+=s1-s0;
}
wgs_flush<PB,SW>(p,S,pd);
}
""" + WGS_part61 + r"""
""" + WGS_part62 + WGS_part63 + r"""}

__device__ __noinline__ void wgs_ranges(const Params&p,Smem&S) {
""" + WGS_part64 + WGS_part65 + WGS_part66 + WGS_part67 + WGS_part68 + r"""constexpr int XA=BIG ? 1024 : 128;
__nv_bfloat16*xbuf=reinterpret_cast<__nv_bfloat16*>(smem_raw+((sizeof(Smem)+XA-1) / XA)*XA);
const int tid=threadIdx.x;
{}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
""" + WGS_part69 + WGS_part70 + WGS_part71 + r"""asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");





""" + WGS_part72 + r"""S.gen=gen;

}

route(p,S);
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT+32) : "memory");
{}
""" + WGS_part73 + WGS_part74 + r"""wgs_gather<BIG>(p,S);
{}
WS_JOIN();
{}
{
unsigned char*ring=reinterpret_cast<unsigned char*>(xbuf);
int seq=0;
wgs_phase<false,BIG>(p,S,ring,S.wgr[0],S.wgr[1],seq);
{}
wgs_phase<true,BIG>(p,S,ring,S.wgr[2],S.wgr[3],seq);
{}
}
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
""" + WGS_part75 + WGS_part76 + r"""if(tk==blockIdx.x){}
""" + WGS_part77 + WGS_part78 + WGS_part79 + r"""}
}
{}
}
}
#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes(bool sw) {
const size_t a=sw ? 1024 : 128;
size_t base=((sizeof(okc::Smem)+a-1) / a)*a;
const size_t ring=(size_t)okc::WGS_NS*okc::UNIT_BYTES+(size_t)okc::WGS_NX*okc::WGS_XS;
""" + WGS_part80 + r"""
""" + WGS_part81 + WGS_part82 + WGS_part83 + WGS_part84 + WGS_part85 + WGS_part86 + WGS_part87 + r"""p.mfl=ib+8+1024+okc::EMAX;
p.ybuf=p.ss+okc::EMAX;
p.sspart=nullptr;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
""" + WGS_part88 + r"""p.xready=p.mfl+okc::MF_XR;
""" + WGS_part89 + r"""p.doneAs=p.mfl+okc::MF_DA;
""" + WGS_part90 + WGS_part91 + r"""const bool use_sw=p.M==256;
size_t sm=okc_smem_bytes(use_sw);
const size_t max_sm=okc_smem_bytes(true);
if (!attr) {
cudaError_t e0=cudaFuncSetAttribute(okc::moe_fused<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)max_sm);
cudaError_t e1=cudaFuncSetAttribute(okc::moe_fused<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)max_sm);
""" + WGS_part92 + r"""if (use_sw) cudaLaunchKernelEx(&cfg,okc::moe_fused<true>,p);
else cudaLaunchKernelEx(&cfg,okc::moe_fused<false>,p);
return;
}
if (use_sw) okc::moe_fused<true><<<(int)grid,okc::NTL,sm,st>>>(p);
else okc::moe_fused<false><<<(int)grid,okc::NTL,sm,st>>>(p);
}
""")
CU_reuse_tma_load_2d_pol_0=CUDA_shared1
CU_reuse_mbar_init_1=r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v86y = v86r + bf16_proj v131's hints): weight streams are read once per call -> evict_first; x tiles
// are re-read by every CTA -> evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
"""
CU_reuse_ldsm_x4_2=(
r"""#include<ATen/core/Tensor.h>
#include<ATen/cuda/CUDAContext.h>
#include<c10/cuda/CUDAException.h>
#include<cuda_bf16.h>
#include<stdint.h>
__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
""" +
CUDA_TPL_55 +
CUDA_TPL_61 +
r"""}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a,uint32_t b,uint32_t c) {
uint32_t d;
asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a),"r"(b),"r"(c));
return d;
}
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0,uint32_t lw1,uint32_t nw,uint32_t base4,uint32_t*r) {
uint32_t ha=lop3_sel(nw&0x07070707u,nw<<4,0x80808080u)+base4;
uint32_t hb=lop3_sel((nw>>4)&0x07070707u,nw,0x80808080u)+base4;
r[0]=prmt(lw0,ha,0x5140);
r[1]=prmt(lw0,ha,0x7362);
r[2]=prmt(lw1,hb,0x5140);
r[3]=prmt(lw1,hb,0x7362);
}
template<typename T>__device__ __forceinline__ T cvt_out(float v);
template<>__device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template<>__device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
"""
)
CU_reuse_route_cta2_3=(
r"""}
template<int T>
__device__ __forceinline__ void route_cta2(const int*__restrict__ ids,int numel,int local_start,int local_count,
RoutingB&rt) {
constexpr int W=T / 32,R=kRoute2MaxIds / T;
static_assert(R*W==kRoute2Slots,"route_cta2: (round, warp) slots");
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
for (int i=tid; i<kRoute2Slots*32; i+=T) (&rt.pref[0][0])[i]=0;
__syncthreads();
int e[R],rw[R];
#pragma unroll
for (int j=0; j<R; ++j) {
""" +
CUDA_TPL_07 +
r"""if (e[j]>=0&&rw[j]==0) rt.pref[j*W+warp][e[j]]=(uint16_t)__popc(m);
}
__syncthreads();
if (tid<32) {
int acc=0;
for (int jw=0; jw<kRoute2Slots; ++jw) { const int c=rt.pref[jw][tid]; rt.pref[jw][tid]=(uint16_t)acc; acc+=c; }
""" +
CUDA_TPL_23 +
r"""int incl=c;
#pragma unroll
for (int o=1; o<32; o <<= 1) { const int nb=__shfl_up_sync(0xffffffffu,incl,o); if (tid>=o) incl+=nb; }
rt.gidx[tid]=(c>0) ? gi :-1;
if (c>0) { rt.gexp[gi]=tid; rt.gcnt[gi]=c; rt.gstart[gi]=incl-c; }
if (tid==0) rt.ng=__popc(bal);
if (tid==31) rt.gstart[__popc(bal)]=incl;
}
__syncthreads();
""" +
CUDA_TPL_59 +
r"""rt.pairs[rt.gstart[rt.gidx[e[j]]]+r]=(uint16_t)(tid+j*T);
}
}
__syncthreads();
}
"""
)
CU_reuse_shared_4=(
r"""}
if (tid<(two ? 128 : 64)) {
const int nt=tid>>6,h=(tid>>5)&1,ln=tid&31;
const int gg=ln>>2,tt=ln&3;
float s0=0.f,s1=0.f;
#pragma unroll
for (int ww=0; ww<NW; ++ww) {
const float*q=&S.red[i&1][ww][ln][nt*4];
s0+=q[h];
s1+=q[2+h];
}
const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];
const int tk=nt*8+2*tt+h;
if (!PB) {
if (tk<cnt) {
const float gsc=p.gsA[ce]*TWO62;
const float gt=codex_bf16(s0*gsc),up=codex_bf16(s1*gsc);
st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));
}
} else {
const float gsc=p.gsB[ce]*TWO62;
const int n0=rb*16+gg;
const float v0f=codex_bf16(s0*gsc)*nwc0,v1f=codex_bf16(s1*gsc)*nwc1;
float sq=v0f*v0f+v1f*v1f;
""" +
CUDA_TPL_16 +
r"""}
}
nwc0=nwn0; nwc1=nwn1;
"""
)
CU_reuse_shared_5=(
r"""const __nv_bfloat16*x1r=x1s+(lane>>2)*X1P+16*(lane&3);
""" +
CUDA_TPL_18 +
r"""#define MULG(r) bmul2((r),sg)
#define MULG8(r) bmul2((r),sg8)
""" +
CUDA_TPL_87 +
r"""#define MULG(r) bmul2((r),sg)
#define MULG8(r) bmul2((r),sg8)
""" +
CUDA_TPL_69 +
r"""if (!two) {
""" +
CUDA_TPL_73
)
CU_reuse_shared_6=(WGS_part78)
CU_reuse_shared_7=CUDA_shared2
CU_reuse_scalar_type_8=(
r"""#include<ATen/cuda/CUDAContext.h>
namespace okc {
""" +
CUDA_TPL_06 +
r"""};
}
void okc_set_stream(cudaStream_t s);
static inline okc::Tensor okc_ref(const torch::Tensor&t) {
okc::Tensor r; r.ptr=t.data_ptr(); r.numel_=t.numel();
r.size_[0]=t.dim()>0 ? t.size(0) : 0; r.size_[1]=t.dim()>1 ? t.size(1) : 0; r.scalar_=(int)t.scalar_type(); return r;
}
"""
)
CU_reuse_ga_9=r"""__device__ __forceinline__ float ga(float x,float y) {
float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gm(float x,float y) {
float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gf(float x,float y,float a) {
float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float gb(float x) {
BF z=__float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x,float eps) {
float z=gf(x,0.0001220703125f,eps);
asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
"""
CU_reuse_dq_x18_10=CUDA_shared0
CU_reuse_shared_11=(
r"""nwn0=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg))); nwn1=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg+8)));
}
if (j!=curj) {
curj=j;
two=(OKC_SKT>8)&&S.jC[j]>8;
      if (PB) {
""" +
CUDA_TPL_67 +
r"""if (two) load_x1_smem<PB>(p,S,j,lane,warp,x1s);
}
const int sl=(seq0+i) % OKC_NS;
const uint32_t par=(uint32_t)(((seq0+i) / OKC_NS)&1);
mbar_wait(bars+sl,par);
const unsigned char*slot=ring+sl*UNIT_BYTES;
"""
)
CU_reuse_mbar_wait_cluster_12=r"""               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""
CU_reuse_shared_13=r"""#pragma unroll
for (int r=0; r<RW; ++r) mh0[r]=__ldg(meta+((size_t)(rbw+r)*nch+slab0)*16+(lane&15));
}
auto issue_x=[&](const int dx,const int u) {
const int xoff=u*(P*64);
#pragma unroll
for (int j=0; j<G; ++j)
#pragma unroll
for (int pp=0; pp<2*P; ++pp) {
if constexpr (CLAMP&&DIAG!=3) xv[dx][j][pp]=__ldg(reinterpret_cast<const uint4*>(xp[j]+xoff+32*pp));
else {
xv[dx][j][pp]=make_uint4(0u,0u,0u,0u);
if (xok[j]) xv[dx][j][pp]=__ldg(reinterpret_cast<const uint4*>(xp[j]+xoff+32*pp));
}
}
};
"""
CU_reuse_shared_14=(
r"""#pragma unroll
for (int h=0; h<2; ++h) {
const int tk=2*tt+h;
const float v0f=codex_bf16((h ? sm.y : sm.x)*gsc)*nw0,v1f=codex_bf16((h ? sm.w : sm.z)*gsc)*nw1;
float sq=v0f*v0f+v1f*v1f;
""" +
CUDA_TPL_16 +
r"""}
}
"""
)
CU_reuse_shared_15=(
r"""}
} else {
const uint4 c0=*reinterpret_cast<const uint4*>(x1r+c*64);
const uint4 c1=*reinterpret_cast<const uint4*>(x1r+c*64+8);
const uint32_t bb[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w};
""" +
CUDA_TPL_73 +
r"""const uint32_t a0=MULG(r0),a1=MULG8(r1),a2=MULG(r2),a3=MULG8(r3);
mma_bf16(acc,a0,a1,a2,a3,b[2*st],b[2*st+1]);
mma_bf16(acc2,a0,a1,a2,a3,bb[2*st],bb[2*st+1]);
}
}
}
#undef MULG
#undef MULG8
"""
)
CU_reuse_setup_16=r"""static void setup(const char*name) {
auto kfn=kernel();
cudaFuncAttributes a;
int regs=-1; size_t local=0;
if (cudaFuncGetAttributes(&a,(const void*)kfn)==cudaSuccess) { regs=a.numRegs; local=(size_t)a.localSizeBytes; }
else cudaGetLastError();
int nb=0;
if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,kfn,NT,0)!=cudaSuccess) { cudaGetLastError(); nb=-1; }
int dev=0,sms=132;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
"""
CU_reuse_shared_17=r"""csync<WS,NT>();
const int pairs=p.Hkv>>1;
const int rows=p.B*pairs*L*16;
const int R=fdiv_i(rows+G-1,G);
const int r_lo=c*R,r_hi=min(rows,r_lo+R);
const float vscale=__ldg(p.v_scale);
const int part=tid&7;
for (int rbase=r_lo; rbase<r_hi; rbase+=NT / 8) {
const int r=rbase+(tid>>3);
const bool act=r<r_hi;
const int bp=act ? r / (L*16) : 0,rr=act ? r % (L*16) : 0;
const int j=rr>>4,hh=rr&15;
const int b=(pairs==1) ? bp : fdiv_i(bp,pairs),pair=bp-b*pairs;
"""
CU_reuse_shared_18=(
CUDA_TPL_23 +
r"""rt.gidx[tid]=(c>0) ? gi :-1;
if (c>0) { rt.gexp[gi]=tid; rt.gcnt[gi]=c; }
if (tid==0) rt.ng=__popc(bal);
}
__syncthreads();
""" +
CUDA_TPL_59 +
r"""rt.pairs[rt.gidx[e[j]]*kRoutePairs+r]=(uint16_t)(tid+j*T);
}
"""
)
CU_reuse_shared_19=(
r"""__syncthreads();
int e[R],rw[R];
#pragma unroll
for (int j=0; j<R; ++j) {
""" +
CUDA_TPL_07 +
r"""if (e[j]>=0&&rw[j]==0) rt.pref[j*W+warp][e[j]]=__popc(m);
}
__syncthreads();
if (tid<32) {
int acc=0;
"""
)
CU_reuse_shared_23=(
r"""asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(UNIT_BYTES) : "memory");
""" +
CUDA_TPL_107 +
r"""::"r"(smem_u32(slot)),"l"(src),"r"(UNIT_BYTES),"r"(smem_u32(bar)) L2H_ARG : "memory");
}
"""
)
CU_reuse_shared_24=(
CUDA_TPL_09 +
r"""int*__restrict__ unit_ctr,int self_route,const int*__restrict__ topk_ids,int numel,
const int*__restrict__ local_start_p,int local_count) {
"""
)
CU_reuse_shared_26=(
r"""auto kfn=kernel();
kfn<<<grid,NT,0,at::cuda::getCurrentCUDAStream().stream()>>>(
""" +
CUDA_TPL_30 +
r"""const cudaError_t e=cudaGetLastError();
"""
)
CU_reuse_shared_27=r"""const unsigned mask=0xffu<<((threadIdx.x&31)&~7);
float ss=0.f;
#pragma unroll
for (int i=0; i<8; ++i) ss+=x[i]*x[i];
ss+=__shfl_xor_sync(mask,ss,1);
ss+=__shfl_xor_sync(mask,ss,2);
ss+=__shfl_xor_sync(mask,ss,4);
const float rstd=rsqrtf(ss*(1.0f / 64.0f)+eps);
#pragma unroll
for (int i=0; i<8; ++i) x[i]*=rstd;
"""
CU_reuse_shared_29=r"""const int t0=start+i*TILE;
const int lo=max(t0,seq),hi=min(t0+TILE,end);
if (lo<hi) {
for (int e=tid; e<(hi-lo)*8; e+=NT) {
const int pos=lo+(e>>3),c=e&7,r=pos-t0;
const int sw=((c ^ (r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);
"""
CU_reuse_shared_30=(
r"""asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
""" +
CUDA_TPL_29 +
r""""%32, %33, p, 1, 1;\n}\n"
"""
)
CU_reuse_shared_31=(
CUDA_TPL_20 +
r"""}
};
#pragma unroll
for (int d=0; d<D; ++d)
"""
)
CU_reuse_shared_32=r"""if constexpr (!NOESC) {
#pragma unroll
for (int r=0; r<RW; ++r) {
#pragma unroll
for (int s=0; s<NSLAB_W; ++s) {
const int slab_c=slab0+s;
const int mhs=MH_RING ? __ldg(meta+((size_t)(rbw+r)*nch+slab_c)*16+(lane&15)) : mh0[r];
const int m0=__shfl_sync(0xffffffffu,mhs,0);
const int nesc=(m0>>8)&0xFF;
"""
CU_reuse_shared_33=(
CUDA_TPL_15 +
r"""}
"""
)
CU_reuse_okc_spin_trap_34=r"""__device__ __noinline__ void okc_spin_trap() { asm volatile("trap;"); }
__device__ __forceinline__ void okc_spin_ge(const int*p,int target,int ns) {
for (unsigned it=0;; ++it) {
if (*((volatile const int*)p)-target>=0) return;
if (ns>0) __nanosleep(ns);
if (it>=(1u<<24)) okc_spin_trap();
}
}
"""
CU_reuse_shared_35=CUDA_shared3
CU_reuse_shared_36=r"""  g_gle = GleEpi{s.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a2.data_ptr<float>(),
                 reinterpret_cast<const __nv_bfloat16*>(p.data_ptr()), reinterpret_cast<__nv_bfloat16*>(uv.data_ptr()),
                 part.data_ptr<float>(), uvf.data_ptr<float>()};
"""
CU_reuse_shared_37=r"""grp_pairs.data_ptr<int>(),n_groups.data_ptr<int>(),ctr.data_ptr<int>()+(kK1 ? 2 : 3),self_route,
topk_ids.data_ptr<int>(),(int)topk_ids.numel(),local_start.data_ptr<int>(),local_count);
TORCH_CHECK(err==cudaSuccess,"okc_moe_wide2 launch failed: ",cudaGetErrorString(err));
"""
CU_reuse_shared_38=r"""for (int k=0; k<12; ++k) mbar_init(S.bars+k,1);
for (int k=0; k<OKC_NS; ++k) mbar_init(S.wse+k,NW);
for (int k=0; k<NRB; ++k) { mbar_init(S.wsrf+k,OKC_WSB ? 1 : NW); mbar_init(S.wsre+k,1); }
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
"""
CU_reuse___launch_bounds___39=CUDA_shared4
CU_reuse_shared_40=(
r"""const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
#pragma unroll
""" +
CUDA_TPL_37
)
CU_reuse_shared_41=CUDA_shared5
CU_reuse_shared_43=r"""const unsigned nib=(q==0) ? nw.x : (q==1) ? nw.y : (q==2) ? nw.z : nw.w;
uint4 a;
if constexpr (NODEC) a=make_uint4(lo0,lo1,nib,base4);
else a=dec8_13(lo0,lo1,nib,base4);
const int s=4*p+q,pp=s>>1;
#pragma unroll
for (int j=0; j<G; ++j) {
"""
CU_reuse_shared_46=r"""for (int e=1; e<=nesc; ++e) {
const int ent=__shfl_sync(0xffffffffu,mhs,e);
const int su=(int)((unsigned)ent>>24);
if constexpr (L<16) {
const int qs=su>>2;
if (qs<q0||qs>=q0+L) continue;
}
const int le=(ent>>19)&31,slot=(ent>>16)&7;
"""
CU_reuse_shared_47=r"""okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,
okc::Tensor n_groups,okc::Tensor ctr,int64_t grid,bool is_k1,
int64_t self_route,okc::Tensor topk_ids,okc::Tensor local_start,int64_t local_count,int64_t xperm) {
"""
CU_reuse_shared_49=r"""if (tid<MT*8) {
const int tok=8*(warp>>1)+2*(warp&1)+(lane>>4)+4*((lane>>3)&1),q=lane&7;
float v0=0.f,v1=0.f;
#pragma unroll
for (int w=0; w<NWARP; ++w) {
const float2 pr=*reinterpret_cast<const float2*>(&part[w][tok*XP+2*q]);
"""
CU_reuse_shared_50=r"""#pragma unroll
for (int j=0; j<4; ++j)
#pragma unroll
for (int mt=0; mt<MT; ++mt)
ldsm_x4((PK&&trow[mt]>=M) ? zrow
: xt+trow[mt]*128+(((2*j+chi) ^ ((ui*Mb+trow[mt])&7))<<4),
a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3]);
"""
CU_reuse_shared_51=CUDA_shared6
CU_reuse_shared_53=r"""const int r_lo=split_idx*R,r_hi=min(L*16,r_lo+R);
const int part=tid&7;
for (int rbase=r_lo; rbase<r_hi; rbase+=NT / 8) {
const int rr=rbase+(tid>>3);
const bool act=rr<r_hi;
const int j=act ? rr>>4 : 0,hh=act ? rr&15 : 0;
"""
CU_reuse_shared_55=r"""Routing&rt) {
constexpr int W=T / 32,R=kRouteMaxIds / T;
static_assert(R*W==32,"route_cta: (round, warp) slots");
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
for (int i=tid; i<32*32; i+=T) (&rt.pref[0][0])[i]=0;
"""
CU_reuse_shared_56=r"""const int seq0=seq;
if (tid==0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
int preB=0;
const bool cpf=OKC_CPF&&!PB&&cpf_ok;
const int v0B=cB0,nB=cBn;
const int pre=PB ? S.preissuedB : S.preissued;
"""
CU_reuse_shared_57=r"""const unsigned bal=__ballot_sync(0xffffffffu,c>0);
const int gi=__popc(bal&((1u<<lane)-1u));
rt.gidx[lane]=(c>0) ? gi :-1;
if (c>0) { rt.gexp[gi]=lane; rt.gcnt[gi]=c; }
if (lane==0) rt.ng=__popc(bal);
__syncwarp();
"""
CU_reuse_shared_58=r"""}
} else {
int ln=lane;
asm volatile("" : "+r"(ln));
const int n=nb0+(ln>>3),c=ln&7;
xbase=reinterpret_cast<const uint8_t*>(xb)+16*c;
xoff[0]=xs_base+n*128+((c ^ (n&7))<<4);
xoff[1]=xoff[0];
const int p=s_pairs[n];
"""
CU_reuse_shared_59=r"""const uint4 graw=act ?*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8)
: make_uint4(0,0,0,0);
float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float lsum=0.f;
"""
CU_reuse_cp_commit_60=r"""}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
"""
CU_reuse_shared_61=r"""xso[1]=xso[0];
}
const uint8_t*xs_cur[2]={xbase+xso[0],xbase+xso[1]};
const uint8_t*sp_cur=sp;
const uint64_t wpol=policy_evict_first();
auto issue=[&](int rel,bool valid) {
uint32_t xo[2]={xoff[0],xoff[1]};
"""
CU_reuse_shared_63=(
CUDA_TPL_33 +
r"""}
}
}
}
};
"""
)
CU_reuse_shared_65=r"""const float gse=__ldg(gs_eff+e);
float*red=reinterpret_cast<float*>(ringp);
// block and A sets each (v5d: 221 registers for four variants), and the padded columns are discarded in the epilogue anyway
"""
CU_reuse_shared_66=r"""float4 sm=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int w=0; w<NW; ++w) {
const float4 t=*reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
sm.x+=t.x; sm.y+=t.y; sm.z+=t.z; sm.w+=t.w;
}
"""
CU_reuse_skinny_ring_67=r"""template<bool PB>
__device__ void skinny_ring(const Params&p,Smem&S,int v0,int v1,unsigned char*ring,uint64_t*bars,int&seq,
__nv_bfloat16*x1base,bool cpf_ok,int cB0,int cBn,int nSall,int poolBase) {
"""
CU_reuse_shared_68=r"""cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
"""
CU_reuse_shared_70=r"""const int s=st*KS+j2;
uint32_t b[MT][4];
#pragma unroll
for (int j=0; j<MT; ++j)
ldsm_x4(xs_row[j]+xs_adv[j]*(uint32_t)s,b[j][0],b[j][1],b[j][2],b[j][3]);
#pragma unroll
for (int j=0; j<MT; ++j) {
"""
CU_reuse_shared_71=r"""const int tok_lo=lane>>4,q16=lane&15,tb=(lane>>3)&1;
const int nb0=4*warp;
const int xr=(lane&7) ^ ((nb0+tok_lo)&7);
const bool xcopy=nb0<((N+7)&~7);
uint32_t xoff[2],xso[2];
const uint8_t*xbase;
"""
CU_reuse_st_dsm_f32x4_72=r"""}
__device__ __forceinline__ void st_dsm_f32x4(uint32_t a,float4 v) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" :: "r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w) : "memory");
}
"""
CU_reuse_shared_73=r"""__device__ __forceinline__ uint2 pack_e4m3x8(const float*x) {
uint2 r;
r.x=pack_e4m3x2(x[0],x[1])|(pack_e4m3x2(x[2],x[3])<<16);
r.y=pack_e4m3x2(x[4],x[5])|(pack_e4m3x2(x[6],x[7])<<16);
return r;
"""
CU_reuse_shared_74=r"""for (int idx=threadIdx.x; idx<rows*M; idx+=NC) {
int t=idx / rows,rr=idx-t*rows;
int grp=rr>>4,r16=rr&15;
float v=0.f;
#pragma unroll
for (int w=0; w<WS; ++w) v+=red[((w*RG+grp)*16+r16)*TOKP+t];
"""
CU_reuse_shared_75=r"""#pragma unroll
for (int e=0; e<4; ++e) {
const float2 f=__bfloat1622float2(h2[e]);
x[2*e]=f.x;
x[2*e+1]=f.y;
}
float ss=0.f;
#pragma unroll
for (int e=0; e<8; ++e) ss+=x[e]*x[e];
ss=oct_sum(ss);
"""
CU_reuse_mma_76=r"""static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"""
CU_wg_fence_0=(
CU_reuse_shared_23
 + (r"""}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr>>4)&0x3FFF)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|(1ull<<62);
""" + WGS_part17 + r"""template<int NTT>struct WG;
template<>struct WG<1>{
""")
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<2>{
"""
 + CU_reuse_mma_76
 + (
r""""wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
""" +
CUDA_TPL_111 +
r""","+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<3>{
"""
)
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<4>{
"""
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<5>{
"""
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<6>{
"""
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<7>{
"""
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<>struct WG<8>{
"""
 + CU_reuse_mma_76
 + r""""wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]),"+f"(acc[7][0]),"+f"(acc[7][1]),"+f"(acc[7][2]),"+f"(acc[7][3])
,"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3)
: "l"(desc));
}
};
template<int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem&S,const unsigned char*slot,const __nv_bfloat16*xs,int warp,
int lane,float (&acc0)[FT_T / 8][4],float (&acc1)[FT_T / 8][4],uint32_t zero) {
const int g=lane>>2;
const uint32_t xb=smem_u32(xs);
uint32_t A[2][8][4];
uint32_t keep=0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
for (int cc=0; cc<4; ++cc) {
const int sb=cc&1;
const uint4 w0=*reinterpret_cast<const uint4*>(slot+((warp*4+cc)*32+lane)*16);
const uint4 w1=*reinterpret_cast<const uint4*>(slot+(((warp+8)*4+cc)*32+lane)*16);
const uint2 sc0=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+((warp*4+cc)*8+g)*8);
const uint2 sc1=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(((warp+8)*4+cc)*8+g)*8);
#pragma unroll
for (int st=0; st<4; ++st) {
const uint32_t K92=0x6D806D80u;
const uint32_t p0=bmul2(bmul2((__byte_perm(sc0.x,sc0.y,0x0400u|st|((st+4)<<8))&0x00FF00FFu)<<4,K92),K92);
const uint32_t p1=bmul2(bmul2((__byte_perm(sc1.x,sc1.y,0x0400u|st|((st+4)<<8))&0x00FF00FFu)<<4,K92),K92);
const uint32_t sg0=__byte_perm(p0,p0,0x1010u),sg80=__byte_perm(p0,p0,0x3232u);
const uint32_t sg1=__byte_perm(p1,p1,0x1010u),sg81=__byte_perm(p1,p1,0x3232u);
#define FMG0(r) bmul2((r),sg0)
#define FMG80(r) bmul2((r),sg80)
#define FMG1(r) bmul2((r),sg1)
#define FMG81(r) bmul2((r),sg81)
uint32_t r0,r1,r2,r3,q0,q1,q2,q3;
dq4((&w0.x)[st],r0,r1,r2,r3);
dq4((&w1.x)[st],q0,q1,q2,q3);
A[sb][2*st][0]=FMG0(r0); A[sb][2*st][1]=FMG80(r1);
A[sb][2*st][2]=FMG0(r2); A[sb][2*st][3]=FMG80(r3);
A[sb][2*st+1][0]=FMG1(q0); A[sb][2*st+1][1]=FMG81(q1);
A[sb][2*st+1][2]=FMG1(q2); A[sb][2*st+1][3]=FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
}
wg_fence();
#pragma unroll
for (int st=0; st<4; ++st) {
const uint64_t dk=wg_desc_sw128(xb+cc*8192+st*32);
WG<NTT>::mma(acc0,A[sb][2*st][0],A[sb][2*st][1],A[sb][2*st][2],A[sb][2*st][3],dk);
WG<NTT>::mma(acc1,A[sb][2*st+1][0],A[sb][2*st+1][1],A[sb][2*st+1][2],A[sb][2*st+1][3],dk);
}
wg_commit();
if (cc>=1) {
wg_wait<1>();
#pragma unroll
for (int k=0; k<8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
}
}
wg_wait<0>();
#pragma unroll
for (int k=0; k<8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
acc0[0][0]+=__uint_as_float(keep&zero);
}
template<int NTT>
__device__ __forceinline__ void fat_compute(const Smem&S,const unsigned char*slot,const __nv_bfloat16*xs,int warp,
int lane,float (&acc0)[FT_T / 8][4],float (&acc1)[FT_T / 8][4]) {
const int g=lane>>2,t=lane&3;
const uint2 sc0=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(warp*32+lane)*8);
#if OKC_NW==8
const uint2 sc1=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+((warp+8)*32+lane)*8);
#endif
#pragma unroll
for (int cc=0; cc<4; ++cc) {
const uint4 w0=*reinterpret_cast<const uint4*>(slot+((warp*4+cc)*32+lane)*16);
#if OKC_NW==8
const uint4 w1=*reinterpret_cast<const uint4*>(slot+(((warp+8)*4+cc)*32+lane)*16);
#endif
#if OKC_PRMTSC
const uint32_t sg0=SCD(cc<2 ? sc0.x : sc0.y,(cc&1)*2),sg80=SCD(cc<2 ? sc0.x : sc0.y,(cc&1)*2+1);
#if OKC_NW==8
const uint32_t sg1=SCD(cc<2 ? sc1.x : sc1.y,(cc&1)*2),sg81=SCD(cc<2 ? sc1.x : sc1.y,(cc&1)*2+1);
#endif
#else
const int sh=(cc&1)*16;
const uint32_t sw0=(cc<2 ? sc0.x : sc0.y)>>sh;
const uint32_t sw1=(cc<2 ? sc1.x : sc1.y)>>sh;
const uint32_t sg0=S.lut[sw0&0xff],sg80=S.lut[(sw0>>8)&0xff];
const uint32_t sg1=S.lut[sw1&0xff],sg81=S.lut[(sw1>>8)&0xff];
#endif
const __nv_bfloat16*xr=xs+g*XP_FT+cc*64+16*t;
#pragma unroll
for (int sp=0; sp<2; ++sp) {
uint32_t a0[2][4],a1[2][4];
(void)a1;
#pragma unroll
for (int h=0; h<2; ++h) {
const int s2=2*sp+h;
uint32_t r0,r1,r2,r3;
dq4((&w0.x)[s2],r0,r1,r2,r3);
a0[h][0]=bmul2(r0,sg0); a0[h][1]=bmul2(r1,sg80); a0[h][2]=bmul2(r2,sg0); a0[h][3]=bmul2(r3,sg80);
#if OKC_NW==8
dq4((&w1.x)[s2],r0,r1,r2,r3);
a1[h][0]=bmul2(r0,sg1); a1[h][1]=bmul2(r1,sg81); a1[h][2]=bmul2(r2,sg1); a1[h][3]=bmul2(r3,sg81);
#endif
}
#pragma unroll
for (int nt=0; nt<NTT; ++nt) {
const uint4 bv=*reinterpret_cast<const uint4*>(xr+nt*8*XP_FT+8*sp);
mma_bf16(acc0[nt],a0[0][0],a0[0][1],a0[0][2],a0[0][3],bv.x,bv.y);
#if OKC_NW==8
mma_bf16(acc1[nt],a1[0][0],a1[0][1],a1[0][2],a1[0][3],bv.x,bv.y);
#endif
mma_bf16(acc0[nt],a0[1][0],a0[1][1],a0[1][2],a0[1][3],bv.z,bv.w);
#if OKC_NW==8
mma_bf16(acc1[nt],a1[1][0],a1[1][1],a1[1][2],a1[1][3],bv.z,bv.w);
#endif
}
}
}
}
template<bool PB,bool BIG>
__device__ __forceinline__ void fat_stream(const Params&p,Smem&S,__nv_bfloat16*xbuf,int nF,int ubs) {
"""
)
CU_wgs_wait_1=(WGS_part25)
CU_fat_stream_ni_2=r"""const int g=lane>>2,t=lane&3;
int*ctr=p.ctr+(PB ? 1 : 0);
unsigned char*ring=reinterpret_cast<unsigned char*>(xbuf);
uint64_t*fb=S.bars+5;
__nv_bfloat16*xs0=reinterpret_cast<__nv_bfloat16*>(ring+NSF*UNIT_BYTES);
constexpr int NKS=HD / KS;
int u=blockIdx.x;
(void)ctr;
if (u>=nF) return;
constexpr int UBS=PB ? UB_B : UB_A;
(void)ubs;
auto job_of=[&](int uu,int&j,int&ub) { const int jq=uu / UBS; ub=uu-jq*UBS; j=S.forder[jq]; };
auto wait_A=[&](int j) {
if (PB) {
if (tid==0) { while (ld_acquire(p.doneA+j)<UB_A) __nanosleep(64); }
CTA_SYNC();
}
};
auto is_nat=[&](int j) { return BIG&&OKC_WGMIN<=8&&((S.jC[j]+7)>>3)>=OKC_WGMIN; };
auto stage_x=[&](int j,int ks,int xsl) {
const int cnt=S.jC[j],st=S.jS[j];
const int ntl=(cnt+7)>>3;
const int nrow=ntl*8;
__nv_bfloat16*xs=xs0+xsl*(FT_T*XP_FT);
const int per=nrow*(KS / 8);
if (is_nat(j)) {
unsigned char*xsb=reinterpret_cast<unsigned char*>(xs);
for (int i=tid; i<per; i+=NT) {
const int r=i>>5,ch=i&31;
const bool v=r<cnt;
const __nv_bfloat16*src;
if (PB) src=p.inter+(size_t)(st+(v ? r : 0))*ID+ks*KS+ch*8;
else src=p.x+(size_t)(v ? (S.ent[st+r]>>3) : 0)*HD+ks*KS+ch*8;
cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb+(ch>>3)*8192+r*128+(((ch&7) ^ (r&7))<<4)),src,v);
}
} else {
for (int i=tid; i<per; i+=NT) {
int r=i / (KS / 8),c=i-r*(KS / 8);
bool v=r<cnt;
const __nv_bfloat16*src;
if (PB) src=p.inter+(size_t)(st+(v ? r : 0))*ID+ks*KS+c*8;
else src=p.x+(size_t)(v ? (S.ent[st+r]>>3) : 0)*HD+ks*KS+c*8;
cp_async16(xs+r*XP_FT+c*8,src,v);
}
}
cp_commit();
};
const __nv_bfloat16*xsrc[8];
uint32_t xdst[8];
uint32_t xval=0;
int xn=0;
auto prep_x=[&](int j) {
const int cnt=S.jC[j],st=S.jS[j];
const int per=((cnt+7)>>3)*8*(KS / 8);
xval=0;
xn=per>tid ? min(8,(per-tid+NT-1) / NT) : 0;
#pragma unroll
for (int k=0; k<8; ++k) {
const int i=tid+k*NT;
const int r=i>>5,c=i&31;
const bool v=i<per&&r<cnt;
if (PB) xsrc[k]=p.inter+(size_t)(st+(v ? r : 0))*ID+c*8;
else xsrc[k]=p.x+(size_t)(v ? (S.ent[st+r]>>3) : 0)*HD+c*8;
xdst[k]=r*XP_FT+c*8;
if (v) xval |= 1u<<k;
}
};
auto stage_xp=[&](int ks,int xsl) {
__nv_bfloat16*xs=xs0+xsl*(FT_T*XP_FT);
#pragma unroll
for (int k=0; k<8; ++k)
if (k<xn) cp_async16(xs+xdst[k],xsrc[k]+ks*KS,(xval>>k)&1u);
cp_commit();
};
if (tid==0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
int f=S.fseq;
int xq=0;
int j,ub;
job_of(u,j,ub);
#pragma unroll
for (int k=0; k<NSF; ++k) fat_issue<PB>(p,S.jE[j],ub,k,ring+((f+k) % NSF)*UNIT_BYTES,fb+(f+k) % NSF,is_nat(j));
wait_A(j);
if (OKC_XPRE) { prep_x(j); stage_xp(0,0); } else stage_x(j,0,0);
while (true) {
const int un=u+gridDim.x;
int jn=0,ubn=0;
if (un<nF) job_of(un,jn,ubn);
const int e=S.jE[j],cnt=S.jC[j],st=S.jS[j];
const int ntile=(cnt+7)>>3;
const int ntc=ntile;
const bool nat=is_nat(j);
const int rb0=ub*16+warp,rb1=rb0+8;
float acc0[FT_T / 8][4],acc1[FT_T / 8][4];
#pragma unroll
for (int i=0; i<FT_T / 8; ++i)
#pragma unroll
for (int k=0; k<4; ++k) { acc0[i][k]=0.f; acc1[i][k]=0.f; }
for (int ks=0; ks<NKS; ++ks) {
if (OKC_XPRE) {
if (ks+1<NKS) stage_xp(ks+1,(xq+1)&1);
else if (un<nF) { wait_A(jn); prep_x(jn); stage_xp(0,(xq+1)&1); }
else cp_commit();
} else {
if (ks+1<NKS) stage_x(j,ks+1,(xq+1)&1);
else if (un<nF) { wait_A(jn); stage_x(jn,0,(xq+1)&1); }
else cp_commit();
}
cp_wait<1>();
const int q=f+ks,sl=q % NSF;
mbar_wait(fb+sl,(uint32_t)((q / NSF)&1));
if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
CTA_SYNC();
const unsigned char*slot=ring+sl*UNIT_BYTES;
const __nv_bfloat16*xs=xs0+(xq&1)*(FT_T*XP_FT);
if (nat) {
switch (ntc) {
case 1: fat_compute_wg<1>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 2: fat_compute_wg<2>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 3: fat_compute_wg<3>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 4: fat_compute_wg<4>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 5: fat_compute_wg<5>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 6: fat_compute_wg<6>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
case 7: fat_compute_wg<7>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
default: fat_compute_wg<8>(S,slot,xs,warp,lane,acc0,acc1,p.zero); break;
}
} else {
switch (ntc) {
case 1: fat_compute<1>(S,slot,xs,warp,lane,acc0,acc1); break;
case 2: fat_compute<2>(S,slot,xs,warp,lane,acc0,acc1); break;
case 3: fat_compute<3>(S,slot,xs,warp,lane,acc0,acc1); break;
case 4: fat_compute<4>(S,slot,xs,warp,lane,acc0,acc1); break;
case 5: fat_compute<5>(S,slot,xs,warp,lane,acc0,acc1); break;
case 6: fat_compute<6>(S,slot,xs,warp,lane,acc0,acc1); break;
case 7: fat_compute<7>(S,slot,xs,warp,lane,acc0,acc1); break;
default: fat_compute<8>(S,slot,xs,warp,lane,acc0,acc1); break;
}
}
CTA_SYNC();
++xq;
const int kn=ks+NSF;
if (kn<NKS) fat_issue<PB>(p,e,ub,kn,ring+sl*UNIT_BYTES,fb+sl,nat);
else if (un<nF) fat_issue<PB>(p,S.jE[jn],ubn,kn-NKS,ring+sl*UNIT_BYTES,fb+sl,is_nat(jn));
}
// epilogue of unit u (registers -> global)
const float gsc=(PB ? p.gsB[e] : p.gsA[e])*TWO62;
if (!PB) {
#pragma unroll
for (int nt=0; nt<FT_T / 8; ++nt)
if (nt<ntile) {
epi_A(p,st,cnt,nt*8+2*t,rb0*8+g,gsc,acc0[nt]);
#if OKC_NW==8
epi_A(p,st,cnt,nt*8+2*t,rb1*8+g,gsc,acc1[nt]);
#endif
}
__threadfence();
CTA_SYNC();
if (tid==0) atomicAdd(p.doneA+j,1);
} else {
#pragma unroll
for (int nt=0; nt<FT_T / 8; ++nt)
if (nt<ntile) {
float sq0[2],sq1[2];
epi_B(p,st,cnt,nt*8+2*t,rb0*16+g,gsc,acc0[nt],sq0);
#if OKC_NW==8
epi_B(p,st,cnt,nt*8+2*t,rb1*16+g,gsc,acc1[nt],sq1);
sq0[0]+=sq1[0]; sq0[1]+=sq1[1];
#else
(void)sq1;
#endif
ss_reduce_add(p,st,cnt,nt*8+2*t,sq0,g);
}
}
f+=NKS;
if (un>=nF) break;
u=un; j=jn; ub=ubn;
}
cp_wait<0>();
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
if (tid==0) S.fseq=f;
CTA_SYNC();
}
template<bool PB>
__device__ __noinline__ void fat_stream_ni(const Params&p,Smem&S,__nv_bfloat16*xbuf,int nF,int ubs) {
fat_stream<PB,false>(p,S,xbuf,nF,ubs);
}
// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params&p,Smem&S) {
#if FAST1_ON||OKC_WGS
return;
#endif
if (OKC_FATSTATIC&&S.njF>0) {
"""
CU_codex_bf16_3=(WGS_part10 + r"""#if OKC_RLOAD&&OKC_WGS
""" + WGS_part11 + r"""#else
#pragma unroll 8
for (int i=tid; i<E; i+=NT) {
int e=__ldg(p.topk_ids+i)-p.lo;
S.eid[i]=(signed char)((e>=0&&e<p.nloc) ? e :-1);
}
#endif
""" + WGS_part12 + r"""#if OKC_SPLIT
static_assert(OKC_TINY,"OKC_SPLIT: skinny-only (tiny-style) build");
const int nfj=0;
const int nsj=(tot+SK_T-1) / SK_T;
#else
const int nfj=tot>SK_T ? (tot+FT_T-1) / FT_T : 0;
const int nsj=(tot>0&&tot<=SK_T) ? 1 : 0;
#endif
""" + WGS_part13 + r"""#if OKC_SPLIT
for (int q=0; q<nsj; ++q) { S.jE[sj+q]=lane; S.jS[sj+q]=off+q*SK_T; S.jC[sj+q]=min(SK_T,tot-q*SK_T); }
#else
if (nsj) { S.jE[sj]=lane; S.jS[sj]=off; S.jC[sj]=tot; }
#endif
if (lane==0) { S.njF=nfTot; S.njS=nsTot; }
__syncwarp();
#if !OKC_WGS
int pos=0;
for (int key=FT_T / 8; key>=1; --key) {
for (int f0=0; f0<nfTot; f0+=32) {
const int f=f0+lane;
const bool m=f<nfTot&&((S.jC[f]+7)>>3)==key;
const unsigned bal=__ballot_sync(0xffffffffu,m);
if (m) S.forder[pos+__popc(bal&((1u<<lane)-1u))]=f;
pos+=__popc(bal);
}
}
#endif
}
CTA_SYNC();
early_issue(p,S);
""" + WGS_part14 + r"""__device__ __forceinline__ void epi_A(const Params&p,int pstart,int ntok,int tok0,int col,float gsc,const float*r) {
#pragma unroll
for (int h=0; h<2; ++h) {
int tk=tok0+h;
if (tk<ntok) {
float gt=codex_bf16(r[h]*gsc),up=codex_bf16(r[2+h]*gsc);
float v=SILU_DIV(gt,1.f+__expf(-gt))*up;
st_keep_bf16(p.inter+((size_t)(pstart+tk)*ID+col),__float2bfloat16(probe_q(v)));
}
}
}
__device__ __forceinline__ void epi_B(const Params&p,int pstart,int ntok,int tok0,int n0,float gsc,const float*r,
float*sq) {
const float w0=codex_effective(__bfloat162float(p.normw[n0])),w1=codex_effective(__bfloat162float(p.normw[n0+8]));
#pragma unroll
for (int h=0; h<2; ++h) {
int tk=tok0+h;
float v0=codex_bf16(r[h]*gsc)*w0,v1=codex_bf16(r[2+h]*gsc)*w1;
sq[h]=v0*v0+v1*v1;
if (tk<ntok) {
st_keep_f32(p.ybuf+((size_t)(pstart+tk)*HD+n0),v0);
st_keep_f32(p.ybuf+((size_t)(pstart+tk)*HD+n0+8),v1);
}
}
}
__device__ __forceinline__ void ss_reduce_add(const Params&p,int pstart,int ntok,int tok0,float*sq,int g) {
#pragma unroll
for (int h=0; h<2; ++h) {
sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],4);
sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],8);
sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],16);
}
if (g==0) {
#pragma unroll
for (int h=0; h<2; ++h)
if (tok0+h<ntok) atomicAdd(&ss_cur()[pstart+tok0+h],sq[h]);
}
}
""")
CU_shared_4=(
(r"""DBG(0);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
if (tid>=NT) { ws_helper(p,S,reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
""" + WGS_part69 + r"""#endif
#if FAST1_ON
if (tid>=NT-32) {
const int ln=tid&31;
#if OKC_SPLIT
S.fcnt[ln]=0;
__syncwarp();
for (int i0=0; i0<p.M*8; i0+=32) {
const int i=i0+ln;
int e=-1;
if (i<p.M*8) { e=__ldg(p.topk_ids+i)-p.lo; if (e<0||e>=p.nloc) e=-1; }
const unsigned peers=__match_any_sync(0xffffffffu,e);
if (e>=0&&ln==__ffs(peers)-1) atomicAdd(&S.fcnt[e],__popc(peers));
}
__syncwarp();
int jincl=(S.fcnt[ln]+SK_T-1) / SK_T;
#pragma unroll
for (int d=1; d<32; d <<= 1) { const int v=__shfl_up_sync(0xffffffffu,jincl,d); if (ln>=d) jincl+=v; }
const int njob=__shfl_sync(0xffffffffu,jincl,31);
const int nS1=njob*RB_A-dyn_pool(njob*RB_A,gridDim.x);
const float rG1=__fdividef(1.f,(float)gridDim.x);
const int v01=muldiv_g(nS1,blockIdx.x,gridDim.x,rG1),v11=muldiv_g(nS1,blockIdx.x+1,gridDim.x,rG1);
const int n1=min(OKC_FAST1,v11-v01);
int fex[OKC_FAST1>0 ? OKC_FAST1 : 1];
#pragma unroll
for (int i=0; i<OKC_FAST1; ++i) {
const int jj=(v01+i)>>RB_A_LOG;
fex[i]=i<n1 ? __ffs(__ballot_sync(0xffffffffu,jincl>jj))-1 : 0;
}
#elif OKC_F1EARLY
uint32_t m=0;
const int E8=p.M*8;
const int ev0=ln<E8 ? __ldg(p.topk_ids+ln) : 0,ev1=ln+32<E8 ? __ldg(p.topk_ids+ln+32) : 0;
if (ln==0) {
""")
 + CU_reuse_shared_38
 + r"""}
if (ln<E8) { const int e=ev0-p.lo; if (e>=0&&e<p.nloc) m |= 1u<<e; }
if (ln+32<E8) { const int e=ev1-p.lo; if (e>=0&&e<p.nloc) m |= 1u<<e; }
for (int i=ln+64; i<E8; i+=32) {
const int e=__ldg(p.topk_ids+i)-p.lo;
if (e>=0&&e<p.nloc) m |= 1u<<e;
}
m=__reduce_or_sync(0xffffffffu,m);
#endif
if (ln==0) {
#if OKC_SPLIT||!OKC_F1EARLY
"""
 + CU_reuse_shared_38
 + ((
r"""#endif
#if OKC_SPLIT
const int v0=v01,n=n1;
#else
const int nS=__popc(m)*RB_A-dyn_pool(__popc(m)*RB_A,gridDim.x);
""" +
CUDA_TPL_95 +
r"""const int n=min(OKC_FAST1,v1-v0);
#endif
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
for (int i=0; i<OKC_FAST1; ++i) {
if (i>=n) break;
const int v=v0+i;
const int e=fex[i];
#else
for (int i=0; i<n; ++i) {
const int v=v0+i;
const int e=(int)__fns(m,0,(v>>RB_A_LOG)+1);
#endif
const unsigned char*src=p.wAu+((size_t)e*RB_A+(v&(RB_A-1)))*(size_t)UNIT_BYTES;
unsigned char*slot=reinterpret_cast<unsigned char*>(xbuf)+i*UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars+i)),"r"(UNIT_BYTES) : "memory");
""" +
CUDA_TPL_107 +
r"""::"r"(smem_u32(slot)),"l"(src),"r"(UNIT_BYTES),"r"(smem_u32(S.bars+i)) L2H_ARG : "memory");
}
S.preissued=n>0 ? n : 0;
}
}
#endif
"""
) + WGS_part70 + r"""#if !FAST1_ON
#if OKC_WGS
""" + WGS_part71 + r"""#else
for (int k=0; k<12; ++k) mbar_init(S.bars+k,1);
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
S.preissued=0;
#endif
S.seq=0;
S.fseq=0;
S.preissuedB=0;
S.xbuf_ptr=xbuf;
""")
)
CU_cp_async16_zero_6=(
r"""}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst,const void*any_src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst),"l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id,int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id),"r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id,int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id),"r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
}
template<bool WS,int NT>
__device__ __forceinline__ void csync() {
if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
else __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
""" +
CUDA_TPL_61 +
r"""}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi) {
__half2 h=__floats2half2_rn(lo,hi);
return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo,float hi) {
return pack_h2(ex2(lo),ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
""" +
CUDA_TPL_55 +
r"""__device__ __forceinline__ uint4 lds128(const uint8_t*p) { return*reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t*p) { return*reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t*V,int kb,int hk,int g,int tig,uint32_t*b0,
uint32_t*b1) {
const int ch=hk*4+(g>>1),off=(g&1)*8;
const int k0=kb+2*tig;
const uint2 v0=lds64(V+k0*ROWB+((ch ^ (k0&7))<<4)+off);
const uint2 v1=lds64(V+(k0+1)*ROWB+((ch ^ ((k0+1)&7))<<4)+off);
const uint2 v2=lds64(V+(k0+8)*ROWB+((ch ^ ((k0+8)&7))<<4)+off);
const uint2 v3=lds64(V+(k0+9)*ROWB+((ch ^ ((k0+9)&7))<<4)+off);
uint32_t x;
x=prmt(v0.x,v1.x,0x5140); b0[0]=cvt2(x); b0[1]=cvt2h(x);
x=prmt(v0.x,v1.x,0x7362); b0[2]=cvt2(x); b0[3]=cvt2h(x);
x=prmt(v0.y,v1.y,0x5140); b0[4]=cvt2(x); b0[5]=cvt2h(x);
x=prmt(v0.y,v1.y,0x7362); b0[6]=cvt2(x); b0[7]=cvt2h(x);
x=prmt(v2.x,v3.x,0x5140); b1[0]=cvt2(x); b1[1]=cvt2h(x);
x=prmt(v2.x,v3.x,0x7362); b1[2]=cvt2(x); b1[3]=cvt2h(x);
x=prmt(v2.y,v3.y,0x5140); b1[4]=cvt2(x); b1[5]=cvt2h(x);
x=prmt(v2.y,v3.y,0x7362); b1[6]=cvt2(x); b1[7]=cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
__threadfence();
}
__device__ __forceinline__ void red_f32(float*a,float x) {
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a),"f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float*a,float x,float y,float z,float w) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a),"f"(x),"f"(y),"f"(z),"f"(w) : "memory");
}
"""
)
CU_fat_issue_7=(
r"""float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
float acc3[4]={0.f,0.f,0.f,0.f},acc4[4]={0.f,0.f,0.f,0.f};
"""
 + CU_reuse_shared_5
 + r"""mma_bf16(st==0 ? acc : st==1 ? acc2 : st==2 ? acc3 : acc4,MULG(r0),MULG8(r1),MULG(r2),MULG8(r3),b[2*st],b[2*st+1]);
"""
 + CU_reuse_shared_15
 + r"""if (!two) {
#pragma unroll
for (int k=0; k<4; ++k) acc[k]+=acc2[k]+acc3[k]+acc4[k];
}
float*rd=&S.red[i&1][warp][lane][0];
*reinterpret_cast<float4*>(rd)=make_float4(acc[0],acc[1],acc[2],acc[3]);
CTA_SYNC();
if (i+OKC_NS<nU) ring_issue_all<PB>(p,S,v+OKC_NS,ring+sl*UNIT_BYTES,bars+sl);
else if (cpf&&i+OKC_NS-nU<nB) {
ring_issue_all<true>(p,S,v0B+(i+OKC_NS-nU),ring+sl*UNIT_BYTES,bars+sl);
++preB;
"""
 + CU_reuse_shared_4
 + r"""}
seq=seq0+nU;
if (!PB) {
__threadfence();
CTA_SYNC();
if (tid==0) {
const int jf=njF+v0 / rbs,jl=njF+(v1-1) / rbs;
for (int jj=jf; jj<=jl; ++jj) {
const int a=max(v0,(jj-njF)*rbs),b=min(v1,(jj-njF+1)*rbs);
atomicAdd(p.doneA+jj,b-a);
}
}
}
if (!PB&&tid==0) S.preissuedB=preB;
if (PB&&tid==0) S.preissuedB=0;
CTA_SYNC();
}
#endif
constexpr int NSF=OKC_NSF;
template<bool PB>
__device__ __forceinline__ void fat_issue(const Params&p,int e,int ub,int ks,unsigned char*slot,uint64_t*bar,bool nat=false) {
const int nub=PB ? UB_B : UB_A;
const unsigned char*src=(nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf))+(((size_t)e*nub+ub)*16+ks)*(size_t)UNIT_BYTES;
"""
)
CU_skinny_ring_8=(
r"""#endif
float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
"""
 + CU_reuse_shared_5
 + r"""mma_bf16((st&1) ? acc2 : acc,MULG(r0),MULG8(r1),MULG(r2),MULG8(r3),b[2*st],b[2*st+1]);
"""
 + CU_reuse_shared_15
 + r"""if (!two) { acc[0]+=acc2[0]; acc[1]+=acc2[1]; acc[2]+=acc2[2]; acc[3]+=acc2[3]; }
float*rd=&S.red[i&1][warp][lane][0];
*reinterpret_cast<float4*>(rd)=make_float4(acc[0],acc[1],acc[2],acc[3]);
CTA_SYNC();
if (tid==0) {
if (i+OKC_NS<nU) { ring_issue<PB>(p,S,v+OKC_NS,ring+sl*UNIT_BYTES,bars+sl); ++snext; }
else refill(sl);
"""
 + CU_reuse_shared_4
 + r"""++nproc;
}
seq=seq0+nproc;
if (!PB) {
__threadfence();
CTA_SYNC();
if (tid==0) {
if (nU>0) {
const int jf=njF+(v0>>rsh),jl=njF+((v1-1)>>rsh);
for (int jj=jf; jj<=jl; ++jj) {
const int a=max(v0,(jj-njF)*rbs),b=min(v1,(jj-njF+1)*rbs);
atomicAdd(p.doneA+jj,b-a);
}
}
for (int jj=jdmin; jj<=jdmax; ++jj) {
const int k=S.dync[jj];
if (k) { atomicAdd(p.doneA+jj,k); S.dync[jj]=0; }
}
}
}
if (!PB&&tid==0) S.preissuedB=preB;
if (PB&&tid==0) S.preissuedB=0;
CTA_SYNC();
}
#else
"""
 + CU_reuse_skinny_ring_67
)
CU_skinny_split_9=(
r"""WS_JOIN();
const int a0=S.wsr[0],a1=S.wsr[1],b0=S.wsr[2],b1=S.wsr[3];
const int nA=a1-a0,N=nA+(b1-b0);
const int njF=S.njF;
if (lane==0)
for (int q=S.preissued; q<OKC_NS&&q<N; ++q) ws_issue(p,S,q,nA,a0,b0,ring);
const int gg=lane>>2,tt=lane&3;
const int Nh=(OKC_WSB&&OKC_WSBL) ? N-min(OKC_WSBLK,b1-b0) : N;
for (int q=0; q<Nh; ++q) {
if (!OKC_WSRF&&!OKC_WSB&&lane==0&&q+OKC_NS<N) {
mbar_wait(S.wse+q % OKC_NS,(uint32_t)((q / OKC_NS)&1));
ws_issue(p,S,q+OKC_NS,nA,a0,b0,ring);
}
const bool PB=q>=nA;
const int v=PB ? b0+(q-nA) : a0+q;
const int rbs=PB ? RB_B : RB_A;
const int j=njF+v / rbs,rb=v-(v / rbs)*rbs;
const int bb=q % NRB;
mbar_wait(S.wsrf+bb,(uint32_t)((q / NRB)&1));
"""
 + CU_reuse_shared_66
 + r"""__syncwarp();
if (lane==0) mbar_arrive1(S.wsre+bb);
const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];
if (!PB) {
const float gsc=p.gsA[ce]*TWO62;
#pragma unroll
for (int h=0; h<2; ++h) {
const int tk=2*tt+h;
if (tk<cnt) {
const float gt=codex_bf16((h ? sm.y : sm.x)*gsc),up=codex_bf16((h ? sm.w : sm.z)*gsc);
st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));
}
}
if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
__threadfence();
__syncwarp();
if (lane==0) {
const int jf=njF+a0 / RB_A,jl=njF+(a1-1) / RB_A;
for (int jj=jf; jj<=jl; ++jj) {
const int a=max(a0,(jj-njF)*RB_A),b=min(a1,(jj-njF+1)*RB_A);
atomicAdd(p.doneA+jj,b-a);
}
}
}
} else {
const float gsc=p.gsB[ce]*TWO62;
const int n0=rb*16+gg;
const float nw0=codex_effective(__bfloat162float(p.normw[n0])),nw1=codex_effective(__bfloat162float(p.normw[n0+8]));
"""
 + CU_reuse_shared_14
 + (r"""}
__threadfence();
WS_JOIN();
}
#endif
template<bool BIG,bool PB>
__device__ __forceinline__ void skinny_split(int nS,int nF,int G,int c,int&v0,int&v1) {
const float rG=__fdividef(1.f,(float)G);
const int q=muldiv_g(nF,1,G,rG),r=nF-q*G;
auto fcost=[](long long k) -> long long {
const int fc=BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
return k>0 ? (long long)fc*k : 0;
};
const long long T=(long long)nS+(long long)r*fcost(q+1)+(long long)(G-r)*fcost(q);
long long wA=T-(long long)G*fcost(q+1); if (wA<0) wA=0;
long long wB=T-(long long)G*fcost(q); if (wB<0) wB=0;
auto W=[&](int cc) -> long long { return cc<=r ? (long long)cc*wA : (long long)r*wA+(long long)(cc-r)*wB; };
const long long WG=W(G);
if (nF>0&&WG>0) {
const float sc=__fdividef((float)nS,(float)WG);
auto split=[&](int x) -> int {
if (x>=G) return nS;
const int v=__float2int_rz((float)W(x)*sc);
return v<nS ? v : nS;
};
v0=split(c); v1=split(c+1);
} else {
v0=muldiv_g(nS,c,G,rG); v1=muldiv_g(nS,c+1,G,rG);
}
}
#if OKC_WGS
""" + WGS_part18)
)
CU_shared_10=(
r"""if (trace&&lane==0) tr[1+warp]=gtime();
if (dgv&1) {
if (acc[0][0][0][0]==1.2345e-30f) out[tid]=cvt_out<OutT>(acc[NACC-1][0][0][1]);
return;
}
if constexpr (COMP) mbar_wait(cbar,0);
if (CL>1&&crank>0) {
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
const uint32_t peer_l=(uint32_t)__cvta_generic_to_shared(peer+(crank-1)*WSK*TOKS*RP);
""" +
CUDA_TPL_44 +
CUDA_TPL_82 +
r"""const int row=(wr*NT+nt)*8+2*t4;
const int tok=mt*16+g;
""" +
CUDA_TPL_90 +
r"""}
if (COMP&&wk==0) {
v[0]+=corr[tok*CP+row];
v[1]+=corr[tok*CP+row+1];
if (tok+8<32) {
v[2]+=corr[(tok+8)*CP+row];
v[3]+=corr[(tok+8)*CP+row+1];
}
}
const uint32_t a0=peer_r+(uint32_t)(((wk*TOKS+tok)*RP+row)*4);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
:: "r"(a0),"r"(__float_as_uint(v[0])),"r"(__float_as_uint(v[1])),"r"(qbar_r) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
:: "r"(a0+8*RP*4),"r"(__float_as_uint(v[2])),"r"(__float_as_uint(v[3])),"r"(qbar_r) : "memory");
}
if (trace&&tid==0) tr[15]=gtime();
return;
}
named_bar(1,NC);
if (trace&&tid==0) tr[9]=gtime();
""" +
CUDA_TPL_82 +
r"""const int row=(wr*NT+nt)*8+2*t4;
const int tok=mt*16+g;
float*r0=red+(wk*TOKS+tok)*RP+row;
""" +
CUDA_TPL_90 +
r"""}
if (trace&&mt==0&&nt==0) {
asm volatile("" :: "f"(v[0]),"f"(v[1]),"f"(v[2]),"f"(v[3]));
if (tid==0) tr[12]=gtime();
}
*reinterpret_cast<float2*>(r0)=make_float2(v[0],v[1]);
*reinterpret_cast<float2*>(r0+8*RP)=make_float2(v[2],v[3]);
}
if (trace&&tid==0) tr[11]=gtime();
named_bar(1,NC);
if (trace&&tid==0) tr[10]=gtime();
if (trace&&tid==0) tr[13]=gtime();
if constexpr (CL>1) {
""" +
CUDA_TPL_65 +
r"""}
if (trace&&tid==0) tr[14]=gtime();
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
const int tt=idx / R4,row=(idx-tt*R4)*4;
float4 v=make_float4(0.f,0.f,0.f,0.f);
if constexpr (COMP) {
#pragma unroll
for (int c=0; c<NESC; ++c) {
v.x+=corr[c*CSZ+tt*CP+row];
v.y+=corr[c*CSZ+tt*CP+row+1];
v.z+=corr[c*CSZ+tt*CP+row+2];
v.w+=corr[c*CSZ+tt*CP+row+3];
}
}
#pragma unroll
for (int w=0; w<WSK; ++w) {
const float4 p=*reinterpret_cast<const float4*>(red+(w*TOKS+tt)*RP+row);
v.x+=p.x; v.y+=p.y; v.z+=p.z; v.w+=p.w;
#pragma unroll
for (int c=0; c<CL-1; ++c) {
const float4 q=*reinterpret_cast<const float4*>(peer+((c*WSK+w)*TOKS+tt)*RP+row);
v.x+=q.x; v.y+=q.y; v.z+=q.z; v.w+=q.w;
}
}
OutT*o=out+(size_t)tt*N+cta*R+row;
if constexpr (sizeof(OutT)==4) {
*reinterpret_cast<float4*>(o)=v;
} else {
__nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y),hi=__floats2bfloat162_rn(v.z,v.w);
uint2 pk;
pk.x=*reinterpret_cast<uint32_t*>(&lo);
pk.y=*reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(o)=pk;
}
}
"""
)
CU_smem_u32_11=(
r"""mma_bf16_16816(acc,a,xw[2*j],xw[2*j+1]);
}
}
""" +
CUDA_TPL_38 +
r"""__device__ __forceinline__ void mbar_init(uint32_t bar,uint32_t count) {
""" +
CUDA_TPL_02 +
r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
""" +
CUDA_TPL_25 +
r"""}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst,const void*src,uint64_t policy) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst),"l"(src),"l"(policy) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst,const void*src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst),"l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
template<int kNS,int kR,int kPS>
""" +
CUDA_TPL_31 +
r"""__device__ __forceinline__ void advance() { if (++stage==kR) { stage=0; par ^= 1u; } }
__device__ __forceinline__ void issue(uint32_t s,const uint8_t*p0,const uint8_t*p1) const {
const uint32_t b=bar+s*8;
if (true) fence_proxy_async();
mbar_expect_tx(b,kStageBytes);
const uint32_t d=base+s*kStageBytes;
bulk_g2s(d,p0,kSlabBytesS,b,pol);
if constexpr (kNS==2) bulk_g2s(d+kSlabBytesS,p1,kSlabBytesS,b,pol);
}
__device__ __forceinline__ void issue_cp(uint32_t s,const uint8_t*p0,const uint8_t*p1,int lane) const {
const uint32_t b=bar+s*8;
const uint32_t d=base+s*kStageBytes;
const int g=lane>>2,t=lane&3;
#pragma unroll
for (int k=0; k<kPS; ++k) {
cp_async16_hint(d+k*kStepBytes+lane*16,p0+k*kStepBytes+lane*16,pol);
if (t==0) cp_async8(d+k*kStepBytes+512+g*8,p0+k*kStepBytes+512+g*8);
if constexpr (kNS==2) {
cp_async16_hint(d+kSlabBytesS+k*kStepBytes+lane*16,p1+k*kStepBytes+lane*16,pol);
if (t==0) cp_async8(d+kSlabBytesS+k*kStepBytes+512+g*8,p1+k*kStepBytes+512+g*8);
}
}
cp_async_mbar_arrive_noinc(b);
}
};
"""
)
CU_ga_12=(
r"""};
"""
 + CU_reuse_ga_9
 + r"""template<int V>__device__ __forceinline__ void glf(const float*p,float*x) {
if constexpr (V==4) {
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
:"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
} else {
asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
:"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
}
}
template<int V>__device__ __forceinline__ void glb(const BF*p,float*x) {
unsigned u[V/2];
if constexpr (V==4) {
asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
} else {
asm volatile("ld.global.b32 %0,[%1];":"=r"(u[0]):"l"(p):"memory");
}
#pragma unroll
for (int j=0;j<V/2;j++) {
x[2*j]=__uint_as_float(u[j]<<16);
x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
}
}
template<int V>__device__ __forceinline__ void gsf(float*p,const float*x) {
if constexpr (V==4) {
asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
} else {
asm volatile("st.global.v2.f32 [%0],{%1,%2};"
::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
}
}
template<int V>__device__ __forceinline__ void gsb(BF*p,const float*x) {
unsigned u[V/2];
#pragma unroll
for(int j=0;j<V/2;j++) {
asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
}
if constexpr(V==4) {
asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
} else {
asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u[0]):"memory");
}
}
template<int N>__device__ __forceinline__ float local_squares(const float (&x)[N]) {
float q[N/2];
#pragma unroll
for(int j=0;j<N/2;j++) q[j]=gf(x[2*j],x[2*j],gm(x[2*j+1],x[2*j+1]));
#pragma unroll
for(int width=N/2;width>1;width/=2) {
#pragma unroll
for(int j=0;j<width/2;j++) q[j]=ga(q[2*j],q[2*j+1]);
}
return q[0];
}
__device__ __forceinline__ float butterfly(float x,int first) {
#pragma unroll
for(int d=first;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares(const float (&x)[N],float*sm,
cg::cluster_group cluster,int rank) {
constexpr int warps_per_cta=NW/8;
int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
float sum=butterfly(local_squares(x),16);
if(lane==0&&warp<warps_per_cta) {
#pragma unroll
for(int dst=0;dst<8;dst++) {
volatile float*p=cluster.map_shared_rank(sm,dst);
p[rank*warps_per_cta+warp]=sum;
}
}
cluster.sync();
float all=sm[lane&(NW-1)];
return butterfly(all,NW/2);
}
"""
)
CU_ws_issue_13=(
(
r"""float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
float acc3[4]={0.f,0.f,0.f,0.f},acc4[4]={0.f,0.f,0.f,0.f};
""" +
CUDA_TPL_18 +
CUDA_TPL_87 +
CUDA_TPL_69 +
CUDA_TPL_73 +
r"""mma_bf16(st==0 ? acc : st==1 ? acc2 : st==2 ? acc3 : acc4,bmul2(r0,sg),bmul2(r1,sg8),bmul2(r2,sg),bmul2(r3,sg8),b[2*st],b[2*st+1]);
}
}
#pragma unroll
for (int k=0; k<4; ++k) acc[k]+=acc2[k]+acc3[k]+acc4[k];
const int bb=q % NRB;
mbar_wait(S.wsre+bb,(uint32_t)(((q / NRB)&1) ^ 1));
*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0])=make_float4(acc[0],acc[1],acc[2],acc[3]);
CTA_SYNC();
if (tid==0) {
const int nA=S.wsr[1]-S.wsr[0],N=nA+(S.wsr[3]-S.wsr[2]);
if (q+OKC_NS<N) ws_issue(p,S,q+OKC_NS,nA,S.wsr[0],S.wsr[2],ring);
if (!(OKC_WSBL&&PB&&i>=nU-OKC_WSBLK)) mbar_arrive1(S.wsrf+bb);
}
}
if (PB&&warp<OKC_WSBLK&&warp<nU) {
const int ul=nU-1-warp;
const int q=seq0+ul,bb=q % NRB;
const int v=v0+ul,j=njF+v / RB_B,rb=v-(v / RB_B)*RB_B;
const int gg=lane>>2,tt=lane&3;
"""
)
 + CU_reuse_shared_66
 + r"""const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];
const int n0=rb*16+gg;
const float gsc=lgs*TWO62;
const float nw0=codex_effective(__uint_as_float(lnw0<<16)),nw1=codex_effective(__uint_as_float(lnw1<<16));
"""
 + CU_reuse_shared_14
 + r"""seq=seq0+nU;
}
__device__ __forceinline__ void ws_issue(const Params&p,Smem&S,int q,int nA,int a0,int b0,unsigned char*ring) {
const int sl=q % OKC_NS;
if (q<nA) ring_issue<false>(p,S,a0+q,ring+sl*UNIT_BYTES,S.bars+sl);
else ring_issue<true>(p,S,b0+(q-nA),ring+sl*UNIT_BYTES,S.bars+sl);
}
__device__ void ws_helper(const Params&p,Smem&S,unsigned char*ring) {
"""
)
CU_shared_15=(
r"""(void)k16;
const int rbs=PB ? RB_B : RB_A;
const int njF=S.njF;
const int nU=v1-v0;
const int rsh=PB ? RB_B_LOG : RB_A_LOG;
"""
 + CU_reuse_shared_56
 + (
r"""int snext=v0+pre,pend=-2,jdmin=1<<30,jdmax=-1;
bool exh=poolBase>=nSall;
int*pctr=p.ctr+(PB ? 1 : 0);
auto take=[&]() -> int {
if (snext<v1) return snext++;
if (exh) return-1;
const int cl=pend>=0 ? pend : atomicAdd(pctr,1);
const int v=poolBase+cl;
if (v>=nSall) { exh=true; pend=-2; return-1; }
pend=atomicAdd(pctr,1);
if (!PB) {
const int jj=njF+(v>>rsh);
S.dync[jj]+=1;
jdmin=min(jdmin,jj); jdmax=max(jdmax,jj);
}
return v;
};
auto refill=[&](int sl) {
const int v=take();
if (v>=0) { ring_issue<PB>(p,S,v,ring+sl*UNIT_BYTES,bars+sl); S.uslot[sl]=v; }
else if (cpf&&preB<nB) {
ring_issue<true>(p,S,v0B+preB,ring+sl*UNIT_BYTES,bars+sl);
S.uslot[sl]=BFLAG|(v0B+preB);
++preB;
} else {
S.uslot[sl]=-1;
}
};
if (tid==0)
for (int i=pre; i<OKC_NS; ++i) {
const int sl=(seq0+i) % OKC_NS;
if (i<nU) { ring_issue<PB>(p,S,v0+i,ring+sl*UNIT_BYTES,bars+sl); ++snext; }
else refill(sl);
}
if (nU<OKC_NS) CTA_SYNC();
""" +
CUDA_TPL_106 +
r"""if (PB&&tid<128) {
const int u0=nU>0 ? v0 : (S.uslot[seq0 % OKC_NS]&~BFLAG);
const int rbq=(u0<0 ? 0 : u0)&(rbs-1);
nwc0=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg))); nwc1=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg+8)));
}
int nproc=0;
for (int i=0;; ++i) {
int v;
if (i<nU) {
v=v0+i;
} else {
v=S.uslot[(seq0+i) % OKC_NS];
if (v<0||(!PB&&(v&BFLAG))) break;
v &= ~BFLAG;
}
const int j=njF+(v>>rsh),rb=v&(rbs-1);
float nwn0=0.f,nwn1=0.f;
int vn=-1;
if (PB) vn=i+1<nU ? v+1 : S.uslot[(seq0+i+1) % OKC_NS];
if (PB&&tid<128&&vn>=0) {
const int rbq=(vn&~BFLAG)&(rbs-1);
"""
)
 + CU_reuse_shared_11
 + r"""#if OKC_NW==16
const uint2 sc2=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(warp>>1)*512+lane*16+(warp&1)*8);
const uint4 sc=make_uint4(sc2.x,sc2.y,0u,0u);
#else
"""
)
CU_shared_16=(
r"""#elif OKC_FINCOL
constexpr int FSEG=HD / (NT*4);
int it0=blockIdx.x;
#if OKC_FINPF
if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
const int col=(itp % FSEG)*(NT*4)+tid*4;
float ssv[8];
float4 yv[8];
#pragma unroll
for (int s=0; s<8; ++s) {
ssv[s]=qvp[s]>=0 ? __ldcg(ss_cur()+qvp[s]) : 0.f;
yv[s]=qvp[s]>=0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)qvp[s]*HD+col)) : make_float4(0.f,0.f,0.f,0.f);
}
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int s=0; s<8; ++s) {
if (qvp[s]>=0) {
const float r=wvp[s]*rsqrtf(ssv[s]*(1.f / HD)+1e-8f);
acc.x+=r*yv[s].x; acc.y+=r*yv[s].y; acc.z+=r*yv[s].z; acc.w+=r*yv[s].w;
""" +
CUDA_TPL_49 +
r"""*reinterpret_cast<uint2*>(p.out+(size_t)tkp*HD+col)=o;
}
it0+=gridDim.x;
#endif
for (int it=it0; it<p.M*FSEG; it+=gridDim.x) {
const int tk=it / FSEG,col=(it % FSEG)*(NT*4)+tid*4;
float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
""" +
CUDA_TPL_97 +
r"""const float4 v=__ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD+col));
acc.x+=r*v.x; acc.y+=r*v.y; acc.z+=r*v.z; acc.w+=r*v.w;
""" +
CUDA_TPL_49 +
r"""*reinterpret_cast<uint2*>(p.out+(size_t)tk*HD+col)=o;
}
#else
for (int tk=blockIdx.x; tk<p.M; tk+=gridDim.x) {
float acc[16];
#pragma unroll
for (int i=0; i<16; ++i) acc[i]=0.f;
#pragma unroll
""" +
CUDA_TPL_97 +
r"""const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD)+tid*4;
#pragma unroll
for (int i=0; i<4; ++i) {
float4 v=__ldcg(src+i);
acc[4*i]+=r*v.x; acc[4*i+1]+=r*v.y; acc[4*i+2]+=r*v.z; acc[4*i+3]+=r*v.w;
}
}
}
uint4 o[2];
uint32_t*ow=reinterpret_cast<uint32_t*>(o);
#pragma unroll
for (int i=0; i<8; ++i) {
__nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);
ow[i]=*reinterpret_cast<uint32_t*>(&v);
}
uint4*dst=reinterpret_cast<uint4*>(p.out+(size_t)tk*HD+tid*16);
dst[0]=o[0]; dst[1]=o[1];
}
#endif
DBG(5);
}
}
#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
size_t base=((sizeof(okc::Smem)+127) / 128)*128;
#if OKC_WGS
"""
)
CU_shared_17=(
(
r"""if constexpr (MH_RING) {
const int slab=(pos0+u*P)>>4;
#pragma unroll
for (int r=0; r<RW; ++r) mh[d][r]=__ldg(meta+((size_t)(rbw+r)*nch+slab)*16+(lane&15));
}
};
float acc[RW][G][4],acc2[RW][G][4];
#pragma unroll
for (int r=0; r<RW; ++r)
""" +
CUDA_TPL_40 +
r"""}
auto escape_correction=[&]() {
"""
)
 + CU_reuse_shared_32
 + r"""const float wdec=__uint_as_float(((unsigned)m0&0xFFu)<<24);
"""
 + CU_reuse_shared_46
 + r"""const float delta=__uint_as_float(((unsigned)ent&0xFFFFu)<<16)-wdec;
const int kabs=slab_c*1024+32*(su>>1)+8*(le&3)+4*(su&1)+((slot&1)|((slot>>2)<<1));
const bool hi=((slot>>1)&1)!=0;
if ((le>>2)==g) {
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok0=8*j+2*t4;
const float x0=(tok0<m) ? __bfloat162float(x[(size_t)tok0*k+kabs]) : 0.f;
const float x1=(tok0+1<m) ? __bfloat162float(x[(size_t)(tok0+1)*k+kabs]) : 0.f;
"""
 + CU_reuse_shared_63
 + r"""auto escape_prefetch=[&]() {
"""
 + CU_reuse_shared_32
 + CU_reuse_shared_46
 + r"""const int kabs=slab_c*1024+32*(su>>1)+8*(le&3)+4*(su&1)+((slot&1)|((slot>>2)<<1));
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok0=8*j+2*t4;
if (tok0<m) asm volatile("prefetch.global.L2 [%0];" :: "l"(x+(size_t)tok0*k+kabs));
if (tok0+1<m) asm volatile("prefetch.global.L2 [%0];" :: "l"(x+(size_t)(tok0+1)*k+kabs));
}
}
}
}
}
};
"""
)
CU_muldiv_g_18=(
(r"""};
struct Smem {
uint32_t lut[256];
#if !OKC_WGS
float red[NRB][NW][32][RED_W];
#else
float red[1][1][1][RED_W];
#endif
#if OKC_WS
uint64_t wse[8],wsrf[8],wsre[8];
int wsr[4];
#endif
#if OKC_WGS
""" + WGS_part6 + r"""#else
uint64_t bars[12];
#endif
#if OKC_WGS
int wgr[4];
#endif
""" + WGS_part7 + r"""__device__ __forceinline__ uint32_t bmul2(uint32_t a,uint32_t b) {
__nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),*reinterpret_cast<__nv_bfloat162*>(&b));
return*reinterpret_cast<uint32_t*>(&r);
}
""" + WGS_part8 + (
r"""__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,
uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
""" +
CUDA_TPL_55 +
r"""__device__ __forceinline__ void cp_async16(void*smem,const void*gmem,bool valid) {
uint32_t s=(uint32_t)__cvta_generic_to_shared(smem);
int sz=valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),"l"(gmem),"r"(sz));
"""
))
 + CU_reuse_cp_commit_60
 + r"""__device__ __forceinline__ unsigned long long gtimer() { return 0ull; }
"""
)
CU_shared_19=r"""const int nstt=nst+NSTR;
  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;
if (tid==0) {
asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
mbar_init(full0,1);
if constexpr (CL==1)
for (int i=1; i<P; ++i) mbar_init(full0+8*i,1);
if constexpr (CL>1) {
mbar_init(empty0,NW + (COMP ? NESC : 0));
for (int i=1; i<NSTAGE; ++i) { mbar_init(full0+8*i,1); mbar_init(empty0+8*i,NW + (COMP ? NESC : 0)); }
mbar_init(pbar,1);
mbar_init(cbar,32*NESC);
mbar_init(qbar,1);
if (crank==0) mbar_expect_tx(qbar,(CL-1)*NC*MT*NT*16);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
for (int st=0; st<P; ++st) {
mbar_expect_tx(full0+8*st,((dgv&4) ? 0 : XBYr)+WBY);
bulk_g2s(sbase+st*SST+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*st);
}
if constexpr (CL==1) {
if (COMP) {
mbar_init(pbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(pbar,pmax*8);
bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s),ptab+(size_t)cta*pmax,pmax*8,pbar);
}
mbar_init(empty0,NW + (COMP ? NESC : 0));
for (int i=1; i<NSTAGE; ++i) {
if (i>=P) mbar_init(full0+8*i,1);
mbar_init(empty0+8*i,NW + (COMP ? NESC : 0));
}
if (!COMP) mbar_init(pbar,1);
mbar_init(cbar,32*NESC);
mbar_init(qbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
} else {
if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
if (!(dgv&4))
for (int st=0; st<P; ++st) tma_load_3d(sbase+st*SST,&xmap,full0+8*st,0,0,(gs0+st)*UPS);
if (COMP) {
mbar_expect_tx(pbar,pmax*8);
bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s),ptab+(size_t)cta*pmax,pmax*8,pbar);
}
}
}
if (tid>=32&&tid<64) reinterpret_cast<uint32_t*>(ptab_s+pmax)[tid-32]=0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
if constexpr (CL==1) {
if (tid==0&&!(dgv&4))
for (int st=0; st<P; ++st) tma_load_3d(sbase+st*SST,&xmap,full0+8*st,0,0,(gs0+st)*UPS);
}
if constexpr (CL>1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (warp==NW) {
if (lane==0) {
for (int st=P; st<nstt; ++st) {
const int slot=st % NSTAGE;
if (st>=NSTAGE) SK2_WAIT(empty0+8*slot,((st / NSTAGE)-1)&1);
if (trace) tr[16+3*st]=gtime();
const uint32_t s0=sbase+slot*SST;
"""
CU_st_keep_bf16_20=(r"""#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1>0&&OKC_TINY&&FAST1_ARCH&&OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN&&(!OKC_TINY||OKC_TDYN)&&FAST1_ARCH&&OKC_USE_TMA&&OKC_SKT==8&&!OKC_XPF&&!OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#define OKC_WGSX 0
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#define SILU_DIV(a,b) __fdividef((a),(b))
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu,(t)>>5,0)
#else
#define WARP_IDX(t) ((t)>>5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#define OKC_WSNR 4
#define OKC_NOLOAD 0
namespace okc {
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
""" + WGS_part0 + r"""#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16*a,__nv_bfloat16 v) {*a=v; }
__device__ __forceinline__ void st_keep_f32(float*a,float v) {*a=v; }
#endif
""" + WGS_part1)
CU_shared_21=(
r"""constexpr int RP4=NT / 4;
constexpr int QP4=L*16 / RP4;
const int q4=tidL&3;
#pragma unroll
for (int ps=0; ps<QP4; ++ps) {
const int rr=ps*RP4+(tidL>>2);
const int j=rr>>4,hh=rr&15;
const uint4 qa=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16]);
const uint4 qb=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16+8]);
const __nv_bfloat162*ha=reinterpret_cast<const __nv_bfloat162*>(&qa);
const __nv_bfloat162*hb=reinterpret_cast<const __nv_bfloat162*>(&qb);
float x[16];
#pragma unroll
for (int e=0; e<4; ++e) {
const float2 fa=__bfloat1622float2(ha[e]);
const float2 fb=__bfloat1622float2(hb[e]);
x[2*e]=fa.x; x[2*e+1]=fa.y;
x[8+2*e]=fb.x; x[8+2*e+1]=fb.y;
}
float ss=0.f;
#pragma unroll
for (int e=0; e<16; ++e) ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
const float r=rsqrtf(ss*(1.f / 64.f)+1e-5f);
#pragma unroll
for (int e=0; e<16; ++e) x[e]*=r;
if (p.rope) {
#pragma unroll
for (int e=0; e<8; ++e) {
const int i=q4*8+e;
const float c=S.cs[j*32+i],sn=S.sn[j*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}
const int hk4=hh>>3,gg4=hh&7;
const int r4=j*8+gg4,kb=q4*16;
*reinterpret_cast<uint4*>(S.q8s+hk4*4096+r4*64+(((kb>>4) ^ ((r4>>1)&3))<<4))=
make_uint4(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]),
e4m3x4f(x[8],x[9],x[10],x[11]),e4m3x4f(x[12],x[13],x[14],x[15]));
}
} else
#pragma unroll
for (int ps=0; ps<QPASS; ++ps) {
const int rr=ps*RPP+(tidL>>3);
const int j=rr>>4,hh=rr&15;
const uint4 qv=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+partL*8]);
const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&qv);
float x[8];
"""
 + CU_reuse_shared_75
 + r"""const float r=rsqrtf(ss*(1.f / 64.f)+1e-5f);
#pragma unroll
for (int e=0; e<8; ++e) x[e]*=r;
if (p.rope) {
#pragma unroll
for (int e=0; e<4; ++e) {
const int i=partL*4+e;
const float c=S.cs[j*32+i],sn=S.sn[j*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}
uint4 qw;
uint32_t*qwp=reinterpret_cast<uint32_t*>(&qw);
"""
)
CU_shared_22=(
r"""constexpr int kSlabsPerExpert=kK1 ? 512 : 256;
extern __shared__ __align__(128) uint8_t xs[];
__shared__ int s_pairs[kWideN];
__shared__ int s_ustart[OKC_MAX_GROUPS+1];
__shared__ int s_nng[OKC_MAX_GROUPS];
__shared__ int s_unit;
const uint32_t xs_u32=(uint32_t)__cvta_generic_to_shared(&xs[0]);
const uint32_t ring_u32=(xs_u32+1023u)&~1023u;
uint8_t*const ringp=xs+(ring_u32-xs_u32);
using RT=typename std::conditional<kR2,RoutingB,Routing>::type;
RT&rt=*reinterpret_cast<RT*>(ringp+kW2Ring+kW2WRing);
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t=lane&3;
const int wg=warp>>2,cw=warp&3;
""" +
CUDA_TPL_109 +
r"""if constexpr (!kK1) pdl_trigger();
if constexpr (kK1) {
pdl_wait();
pdl_trigger();
}
if constexpr (kK1||!kR2) {
if constexpr (kR2) {
if (self_route) route_cta2<kW2Threads>(topk_ids,numel,local_start,local_count,rt);
} else {
if (self_route) route_cta<kW2Threads>(topk_ids,numel,local_start,local_count,rt);
}
if constexpr (kK1&&kR2) { if (self_route&&blockIdx.x==0) rt_publish<kW2Threads>(rt,g_rt_tables[kR2 ? 1 : 0]); }
}
if constexpr (!kK1) {
if (tid==0) { gate_wait_bounded(unit_ctr+1,(unsigned)gridDim.x,0); }
__syncthreads();
if constexpr (kR2) {
if (self_route) {
rt_fetch<kW2Threads>(rt,g_rt_tables[kR2 ? 1 : 0]);
__syncthreads();
}
}
}
const int n_groups=self_route ? rt.ng : __ldg(n_groups_ptr);
if (warp==0) {
const int c=(lane<n_groups) ? (self_route ? rt.gcnt[lane] : __ldg(grp_count+lane)) : 0;
const int nng=(lane<n_groups) ? c / kWideN+((c % kWideN)>kSmallMaxN ? 1 : 0) : 0;
int incl=nng*kUnitsPerGroup;
#pragma unroll
for (int o=1; o<32; o <<= 1) { const int nb=__shfl_up_sync(0xffffffffu,incl,o); if (lane>=o) incl+=nb; }
if (lane<n_groups) { s_nng[lane]=nng; s_ustart[lane]=incl-nng*kUnitsPerGroup; }
if (lane==31) s_ustart[n_groups]=incl;
}
__syncthreads();
const int n_units=s_ustart[n_groups];
"""
)
CU_shared_23=(
r"""  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
if (trace&&warp==0&&lane==0) tr[16+3*st+1]=gtime();
const uint32_t s0=sbase+slot*SST;
if (dgv&2) { __syncwarp(); if (lane==0) mbar_arrive(empty0+8*slot); continue; }
#pragma unroll
for (int uu=0; uu<UPW; ++uu) {
const int ui=wk*UPW+uu;
const uint32_t xt=s0+ui*XU;
const uint32_t wb=s0+XBY+(warp*UPW+uu)*NT*TU;
uint4 lw[NT];
uint2 cw[NT];
uint32_t b[NT][8];
uint32_t bl[HL ? NT : 1][8];
#pragma unroll
for (int nt=0; nt<NT; ++nt) {
if constexpr (COMP) {
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x),"=r"(lw[nt].y),"=r"(lw[nt].z),"=r"(lw[nt].w) : "r"(wb+nt*TU+lane*16));
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x),"=r"(cw[nt].y) : "r"(wb+nt*TU+512+lane*8));
} else {
const uint32_t a0=wb+nt*TU+lane*32;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]),"=r"(b[nt][1]),"=r"(b[nt][2]),"=r"(b[nt][3]) : "r"(a0));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]),"=r"(b[nt][5]),"=r"(b[nt][6]),"=r"(b[nt][7]) : "r"(a0+16));
if constexpr (HL) {
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]),"=r"(bl[nt][1]),"=r"(bl[nt][2]),"=r"(bl[nt][3]) : "r"(a0+1024));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]),"=r"(bl[nt][5]),"=r"(bl[nt][6]),"=r"(bl[nt][7]) : "r"(a0+1040));
}
}
}
uint32_t a[4][MT][4];
if (dgv&16) {
#pragma unroll
for (int j=0; j<4; ++j)
#pragma unroll
for (int mt=0; mt<MT; ++mt) a[j][mt][0]=a[j][mt][1]=a[j][mt][2]=a[j][mt][3]=0x3f803f80u;
} else {
"""
 + CU_reuse_shared_50
 + r"""}
"""
)
CU_run_phase_24=(WGS_part67 + r"""#endif
template<bool PB,bool BIG>
__device__ __forceinline__ void run_phase(const Params&p,Smem&S,__nv_bfloat16*xbuf) {
const int njF=S.njF,njS=S.njS;
const int ubs=PB ? UB_B : UB_A,rbs=PB ? RB_B : RB_A;
const int nS=njS*rbs,nF=njF*ubs;
#if OKC_TINY
if (nF>0) __trap();
#else
if (nF>0) { if (BIG) fat_stream<PB,true>(p,S,xbuf,nF,ubs); else fat_stream_ni<PB>(p,S,xbuf,nF,ubs); }
#endif
const int G=gridDim.x,c=blockIdx.x;
int v0,v1;
const int nSs=nS-dyn_pool(nS,G);
skinny_split<BIG,PB>(nSs,nF,G,c,v0,v1);
int cB0=0,cBn=0;
bool cpf=false;
if (!PB) {
const int nFB=njF*UB_B;
if (c>=nFB) {
int b1;
skinny_split<BIG,true>(njS*RB_B-dyn_pool(njS*RB_B,G),nFB,G,c,cB0,b1);
cBn=b1-cB0;
cpf=OKC_CPFF||njF==0;
}
}
#if OKC_WS
(void)cpf; (void)cBn;
skinny_ring_ws<PB>(p,S,v0,v1,reinterpret_cast<unsigned char*>(xbuf),S.bars,S.seq);
#else
skinny_ring<PB>(p,S,v0,v1,reinterpret_cast<unsigned char*>(xbuf),S.bars,S.seq,
reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf)+OKC_NS*UNIT_BYTES),cpf,cB0,cBn,nS,nSs);
#endif
}
__device__ __forceinline__ float*ss_cur() {
#if OKC_WGS
unsigned long long v;
asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
return reinterpret_cast<float*>(v);
#else
return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
""" + WGS_part68 + r"""__nv_bfloat16*xbuf=reinterpret_cast<__nv_bfloat16*>(smem_raw+((sizeof(Smem)+127) / 128)*128);
""")
CU_okc_run_25=(WGS_part83 + r"""#if OKC_WGS
""" + WGS_part84 + r"""#else
p.wAs=nullptr; p.wBs=nullptr;
#endif
""" + WGS_part85 + r"""#if OKC_WGS&&OKC_RLOAD
""" + WGS_part86 + r"""#endif
""" + WGS_part87)
CU_shared_26=(
r"""static bool attr_done=false;
if (!attr_done) {
int dev=0,optin=0;
cudaGetDevice(&dev);
"""
 + CU_reuse_shared_41
 + r"""CUtensorMap xm=make_map_x3d(x.data_ptr(),(uint64_t)M,(uint64_t)K,PK ? (uint32_t)M : (uint32_t)TOKR,UPS);
const uint8_t*wsp=reinterpret_cast<const uint8_t*>(Ws.data_ptr());
const __nv_bfloat16*xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
OutT*op=reinterpret_cast<OutT*>(out.data_ptr());
const int2*tp=reinterpret_cast<const int2*>(ptab.data_ptr());
const int pdl=g_sk2_pdl;
if (CL>1||pdl>0) {
cudaLaunchConfig_t lc={};
lc.gridDim=dim3(N / R*CL);
lc.blockDim=dim3((NW+1+NESC)*32);
lc.dynamicSmemBytes=smem;
lc.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at_[2];
int na=0;
if (CL>1) {
at_[na].id=cudaLaunchAttributeClusterDimension;
at_[na].val.clusterDim.x=CL;
at_[na].val.clusterDim.y=1;
at_[na].val.clusterDim.z=1;
++na;
}
if (pdl>0) {
at_[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at_[na].val.programmaticStreamSerializationAllowed=1;
++na;
}
lc.attrs=at_;
lc.numAttrs=na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc,kern,xm,wsp,xp,op,tp,(int)pmax,(uint32_t)base4,M,N,K,(int)dg,dbg,
wsr, outr, part, rcnt, pdl));
} else {
kern<<<N / R,(NW+1+NESC)*32,smem,at::cuda::getCurrentCUDAStream()>>>(xm,wsp,xp,op,tp,(int)pmax,
(uint32_t)base4,M,N,K,(int)dg,dbg,
wsr, outr, part, rcnt, 0);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
};
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}
"""
)
CU_shared_27=(
r"""(void)k16;
const int rbs=PB ? RB_B : RB_A;
const int njF=S.njF;
const int nU=v1-v0;
if (nU<=0) return;
"""
 + CU_reuse_shared_56
 + (
r"""for (int i=pre; i<OKC_NS; ++i) {
const int sl=(seq0+i) % OKC_NS;
if (i<nU) ring_issue_all<PB>(p,S,v0+i,ring+sl*UNIT_BYTES,bars+sl);
else if (cpf&&i-nU<nB) { ring_issue_all<true>(p,S,v0B+(i-nU),ring+sl*UNIT_BYTES,bars+sl); ++preB; }
}
""" +
CUDA_TPL_106 +
r"""if (PB&&tid<128) { const int rbq=v0 % rbs; nwc0=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg))); nwc1=codex_effective(__bfloat162float(__ldg(p.normw+rbq*16+egg+8))); }
for (int i=0; i<nU; ++i) {
const int v=v0+i;
const int j=njF+v / rbs,rb=v-(v / rbs)*rbs;
float nwn0=0.f,nwn1=0.f;
if (PB&&tid<128&&i+1<nU) {
const int rbq=(v+1) % rbs;
"""
)
 + CU_reuse_shared_11
)
CU_shared_28=r"""torch::Tensor v_cache,torch::Tensor page_table,torch::Tensor k_scale,torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor ws_acc,torch::Tensor ws_l,
torch::Tensor ws_cnt,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t P,int64_t window,
int64_t rope,int64_t n_splits,int64_t flat,int64_t nc,double scale_log2,
std::optional<torch::Tensor>dbg,int64_t cs,int64_t ncl,torch::Tensor scratch,torch::Tensor bar,
int64_t tma,int64_t pf_ptr,int64_t pf_bytes) {
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens=seq_lens.data_ptr<int>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.k_cache=reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache=reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.page_table=page_table.data_ptr<int>();
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_acc=ws_acc.data_ptr<float>();
p.ws_l=ws_l.data_ptr<float>();
p.ws_cnt=ws_cnt.data_ptr<int>();
p.B=(int)B; p.Hq=(int)Hq; p.Hkv=(int)Hkv; p.P=(int)P;
TORCH_CHECK(P>0&&(P&(P-1))==0,"page size must be a power of two");
TORCH_CHECK(k_cache.numel() / (Hkv*64)<(1LL<<31),"cache rows must fit in 31 bits");
p.lp=0;
while ((1<<p.lp)<P) ++p.lp;
p.max_pages=(int)page_table.size(1);
p.window=(int)window; p.rope=(int)rope; p.n_splits=(int)n_splits; p.flat=(int)flat; p.nc=(int)nc;
p.ns_magic=(n_splits>=2&&n_splits<=1024) ? (unsigned)(((1ull<<32)+(uint64_t)n_splits-1) / (uint64_t)n_splits) : 0u;
"""
CU_route_cta2_29=(
r"""}
__syncthreads();
"""
 + CU_reuse_route_cta2_3
)
CU_dyn_pool_30=(r"""constexpr int NRB=OKC_WS ? OKC_WSNR : 2;
#if OKC_WS||OKC_WGS
""" + WGS_part2 + r"""#else
#define CTA_SYNC() __syncthreads()
#endif
""" + WGS_part3 + r"""__device__ __forceinline__ int dyn_pool(int nS,int G) { const int d=G*OKC_DYNK; return SKDYN ? (d<nS ? d : nS) : 0; }
""" + WGS_part4)
CU_shared_31=(
r"""if (has_new) {
#pragma unroll
for (int ps=0; ps<KPASS; ++ps) {
const int rr=ps*RPP+(tidL>>3);
const bool live=rr<L*4;
const int kind=rr / (2*L);
const int jj=(rr % (2*L))>>1,hh=rr&1;
float x[8];
const uint4 kvv=live ?*reinterpret_cast<const uint4*>(&S.kvst[rr*64+partL*8]) : make_uint4(0,0,0,0);
const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&kvv);
"""
 + CU_reuse_shared_75
 + r"""float sc;
if (kind==0) {
const float r=rsqrtf(ss*(1.f / 64.f)+1e-5f);
#pragma unroll
for (int e=0; e<8; ++e) x[e]*=r;
if (p.rope&&live) {
#pragma unroll
for (int e=0; e<4; ++e) {
const int i=partL*4+e;
const float c=S.cs[jj*32+i],sn=S.sn[jj*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}
sc=__fdividef(1.f,kscale);
} else {
sc=__fdividef(1.f,vscale);
}
if (live) {
uint32_t w0=0,w1=0;
#pragma unroll
for (int e=0; e<4; ++e) {
w0 |= (uint32_t)to_e4m3(x[e]*sc)<<(8*e);
w1 |= (uint32_t)to_e4m3(x[4+e]*sc)<<(8*e);
}
uint8_t*dst=(kind==0 ? S.kn : S.vn)+jj*ROWB+hh*64+partL*8;
*reinterpret_cast<uint2*>(dst)=make_uint2(w0,w1);
const int pos=seq+jj;
if (pos>=start&&pos<end) {
const int64_t row=S.cloc[jj];
uint8_t*g8=const_cast<uint8_t*>(cache_row(kind==0 ? p.k_cache : p.v_cache,p,row,(2*pair+hh)*64+partL*8));
*reinterpret_cast<uint2*>(g8)=make_uint2(w0,w1);
}
}
}
}
csync<WS,NT>();
"""
)
CU_shared_32=(r"""#if OKC_WS
if (tid==0) {
const int G=gridDim.x,c=blockIdx.x;
const float rG=__fdividef(1.f,(float)G);
const int nA=S.njS*RB_A,nB=S.njS*RB_B;
S.wsr[0]=muldiv_g(nA,c,G,rG); S.wsr[1]=muldiv_g(nA,c+1,G,rG);
S.wsr[2]=muldiv_g(nB,c,G,rG); S.wsr[3]=muldiv_g(nB,c+1,G,rG);
}
WS_JOIN();
#endif
#if OKC_WGS
""" + WGS_part74 + r"""wgs_gather(p,S);
DBG(7);
WS_JOIN();
DBG(6);
{
unsigned char*ring=reinterpret_cast<unsigned char*>(xbuf);
int seq=0;
wgs_phase<false>(p,S,ring,S.wgr[0],S.wgr[1],seq);
DBG(2);
wgs_phase<true>(p,S,ring,S.wgr[2],S.wgr[3],seq);
DBG(3);
}
#else
run_phase<false,BIG>(p,S,xbuf);
DBG(2);
run_phase<true,BIG>(p,S,xbuf);
DBG(3);
#endif
#if OKC_WS
WS_JOIN();
#endif
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF&&OKC_FINCOL&&!OKC_WGS
constexpr int FSEGP=HD / (NT*4);
const int itp=blockIdx.x;
const bool hasp=itp<p.M*FSEGP;
const int tkp=hasp ? itp / FSEGP : 0;
int qvp[8];
float wvp[8];
#pragma unroll
for (int s=0; s<8; ++s) {
qvp[s]=hasp ? (int)S.pos[tkp*8+s] :-1;
wvp[s]=(qvp[s]>=0) ? __ldg(p.topk_w+tkp*8+s) : 0.f;
}
#endif
""")
CU_load_x_regs_34=(
r"""}
template<bool PB>
__device__ __forceinline__ void load_x_regs(const Params&p,const Smem&S,int j,int lane,int warp,
uint4 (&x)[2*NCH]) {
const int g=lane>>2,t=lane&3;
const int cnt=S.jC[j],st=S.jS[j];
{
const int r=g;
if (r<cnt) {
const __nv_bfloat16*row;
if (PB) row=p.inter+(size_t)(st+r)*ID;
else row=p.x+(size_t)(S.ent[st+r]>>3)*HD;
const uint4*src=reinterpret_cast<const uint4*>(row+warp*(64*NCH)+16*t);
#pragma unroll
for (int c=0; c<NCH; ++c) {
x[2*c]=PB ? __ldcg(src+c*8) : __ldg(src+c*8);
x[2*c+1]=PB ? __ldcg(src+c*8+1) : __ldg(src+c*8+1);
}
} else {
#pragma unroll
for (int c=0; c<2*NCH; ++c) x[c]=make_uint4(0,0,0,0);
}
}
}
constexpr int X1P = 512 + 8;
template<bool PB>
__device__ __forceinline__ void load_x1_smem(const Params&p,const Smem&S,int j,int lane,int warp,
__nv_bfloat16*x1s) {
const int cnt=S.jC[j],st=S.jS[j];
for (int i=lane; i<8*64; i+=32) {
const int r=i>>6,c=i&63;
uint4 v=make_uint4(0,0,0,0);
if (8+r<cnt) {
const __nv_bfloat16*row=PB ? p.inter+(size_t)(st+8+r)*ID : p.x+(size_t)(S.ent[st+8+r]>>3)*HD;
const uint4*src=reinterpret_cast<const uint4*>(row+warp*512)+c;
v=PB ? __ldcg(src) : __ldg(src);
}
*reinterpret_cast<uint4*>(x1s+r*X1P+c*8)=v;
}
__syncwarp();
}
#if SKDYN
"""
 + CU_reuse_skinny_ring_67
)
CU_mbar_init_35=(
(WGS_part16 + r"""template<bool PB>
__device__ __forceinline__ void ring_issue(const Params&p,const Smem&S,int v,unsigned char*slot,uint64_t*bar) {
const int rbs=PB ? RB_B : RB_A;
const int njF=S.njF;
const int j=njF+v / rbs,rb=v-(v / rbs)*rbs;
const size_t blk=(size_t)S.jE[j]*rbs+rb;
const unsigned char*src=(PB ? p.wBu : p.wAu)+blk*(size_t)UNIT_BYTES;
""")
 + CU_reuse_shared_23
 + r"""template<bool PB>
__device__ __forceinline__ void ring_issue_all(const Params&p,const Smem&S,int v,unsigned char*slot,uint64_t*bar) {
"""
)
CU_shared_36=(WGS_part57 + r"""xd+(uint64_t)((lg*4+h*GS+jj)*16));
""" + WGS_part58 + r"""if (FIRST&&ci==OKC_WGSFCI&&pd.kind) wgs_flush<PB>(p,S,pd);
""" + WGS_part59 + r"""for (int nt=0; nt<NTT; ++nt) wgs_epi_tile<PB>(p,S,j,r16,nt,d[nt]);
if (!PB) pd=WgsPend{1,u,-1,0};
""")
CU_mbar_fence_init_37=(
r"""__device__ __forceinline__ void mbar_fence_init() {
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t*bar,int bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t*bar,int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t*bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t*bar,int parity) {
asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)),"r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t*bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void*dst,const void*src,int bytes,uint64_t*bar) {
""" +
CUDA_TPL_48 +
r"""::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)) : "memory");
"""
)
CU_shared_38=(
r"""        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
SK2_WAIT(full0+8*slot,(st / NSTAGE)&1);
        if ((st % NESC) != ew) {
while (pe<=cnt&&(ptab_s[pe].x&0xFFFF)<kend) ++pe;
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
continue;
}
const unsigned char*xs=gbase+slot*SST;
while (pe<=cnt) {
const int2 e=ptab_s[pe];
const int kk=e.x&0xFFFF;
if (kk>=kend) break;
if (lane<M&&kk>=kbeg) {
const int kl=kk-kbeg,u=kl>>6,kc=kl&63;
const __nv_bfloat16 v=*reinterpret_cast<const __nv_bfloat16*>(
xs+u*XU+lane*128+(((kc>>3) ^ ((u*Mb+lane)&7))<<4)+(kc&7)*2);
cr[lane*CP+(e.x>>16)]+=__int_as_float(e.y)*__bfloat162float(v);
}
++pe;
}
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
}
    }
    mbar_arrive(cbar);
""" +
CUDA_TPL_32 +
r"""const int wr=warp / WSK,wk=warp % WSK;
const int g=lane>>2,t4=lane&3;
const int q=lane>>3;
const int chi=q>>1;
int trow[MT];
#pragma unroll
for (int mt=0; mt<MT; ++mt) trow[mt]=TOKR>=16 ? mt*16+(lane&7)+8*(q&1) : (lane&7);
float acc[NACC][MT][NT][4];
#pragma unroll
for (int c=0; c<NACC; ++c)
#pragma unroll
for (int mt=0; mt<MT; ++mt)
#pragma unroll
for (int nt=0; nt<NT; ++nt) acc[c][mt][nt][0]=acc[c][mt][nt][1]=acc[c][mt][nt][2]=acc[c][mt][nt][3]=0.f;
"""
)
CU_ws_patch_ni_39=(
r"""}
const float inv=lc[u]>0.f ? __fdividef(vscale,lc[u]) : 0.f;
float y[8]={pr8(xa[u].x*inv),pr8(xa[u].y*inv),pr8(xa[u].z*inv),pr8(xa[u].w*inv),
pr8(xb[u].x*inv),pr8(xb[u].y*inv),pr8(xb[u].z*inv),pr8(xb[u].w*inv)};
float ss=0.f;
#pragma unroll
for (int e=0; e<8; ++e) ss+=y[e]*y[e];
ss=oct_sum(ss);
const float rn=rsqrtf(ss*(1.f / 64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
"""
 + CU_reuse_shared_33
 + r"""if (!dry)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}
}
}
template<int L,int NT,bool PTR,class SM>
__device__ __noinline__ bool ws_patch_ni(SM*Sp,int i,int st,int start,int seq,int end,int tid) {
SM&S=*Sp;
"""
 + CU_reuse_shared_29
)
CU_shared_40=r"""static_assert(MT % 8==0&&MT<=32,"MT: whole token tiles");
static_assert(P==1||P==2||P==4,"P positions per unit");
static_assert(R>=1&&R<=2,"R row-blocks per CTA");
static_assert(D>=2&&D<=6,"D register sets of W pieces (units in flight)");
constexpr int DXE=(DX==0) ? D : DX;
static_assert(DXE>=1&&DXE<=D,"x sets within the W sets");
constexpr int PER=(D*DXE) / ((D % DXE==0) ? DXE : (DXE % D==0) ? D : 1);
static_assert(PER % D==0&&PER % DXE==0,"the unrolled body covers whole W and x periods");
constexpr bool WRS=(OPT&128)!=0;
static_assert(!WRS||(R==2&&NWARP % R==0),"WRS: two row blocks per CTA, the warps split evenly");
constexpr int NWR=WRS ? (NWARP / R) : NWARP;
constexpr int RW=WRS ? 1 : R;
static_assert(KPOS % NWR==0,"positions per row-block split over the warps");
constexpr int L=KPOS / NWR;
static_assert(L % P==0,"whole units per warp");
static_assert((L<=16) ? (16 % L==0) : (L % 16==0),"a warp's range is inside one slab or covers whole slabs");
constexpr int U=L / P;
constexpr int NSLAB_W=(L+15) / 16;
constexpr bool MH_RING=(L>16);
constexpr int G=MT / 8;
constexpr bool ACC2=(OPT&1)!=0,ESCF=(OPT&4)!=0,ESCM=(OPT&8)!=0,CLAMP=(OPT&64)!=0;
constexpr bool UNROLL=(OPT&256)!=0,UNROLL2=(OPT&512)!=0;
static_assert(!(UNROLL&&UNROLL2),"one unroll form");
"""
CU_shared_41=(WGS_part47 + r"""wgs_epi_tile<PB>(p,S,j,r16,nt0+k,d4);
}
}
if (wt==0)*fc=0;
""")
CU_shared_42=(
r"""const float vscale=S.scl[1];
for (int eb=tid-(tid&31); eb<RPC*16; eb+=NT) {
const int e=eb+(tid&31);
const bool act=e<RPC*16;
const int rl=act ? (e>>4) : 0,c4=e&15;
const int row=row0+rl;
const int j=row>>4,hh=row&15;
const float lsum=act ? RL[rl] : 0.f;
const float inv=lsum>0.f ? __fdividef(vscale,lsum) : 0.f;
const float4 a=act ?*reinterpret_cast<const float4*>(&RB[e*4]) : make_float4(0.f,0.f,0.f,0.f);
float y[4]={pr8(a.x*inv),pr8(a.y*inv),pr8(a.z*inv),pr8(a.w*inv)};
float ss=y[0]*y[0]+y[1]*y[1]+y[2]*y[2]+y[3]*y[3];
""" +
CUDA_TPL_14 +
r"""ss+=__shfl_xor_sync(0xffffffffu,ss,8);
const float rn=rsqrtf(ss*(1.f / 64.f)+1e-5f);
const uint2 graw=*reinterpret_cast<const uint2*>(&S.gst[rl*64+c4*4]);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int k=0; k<2; ++k) {
const float2 gt=__bfloat1622float2(g2[k]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*k]*rn*s0,y[2*k+1]*rn*s1);
ow[k]=*reinterpret_cast<uint32_t*>(&r2);
}
if (act)*reinterpret_cast<uint2*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+c4*4)=ov;
}
"""
)
CU_route_cta_43=(
r"""}
template<int T>
__device__ __forceinline__ void route_cta(const int*__restrict__ ids,int numel,int local_start,int local_count,
"""
 + CU_reuse_shared_55
 + CU_reuse_shared_19
 + r"""for (int jw=0; jw<32; ++jw) { const int c=rt.pref[jw][tid]; rt.pref[jw][tid]=acc; acc+=c; }
"""
 + CU_reuse_shared_18
)
CU_wgmma_m64n72k32_e4m3_44=(
r"""__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
return (uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float*d,float*e,const uint32_t*a,uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
""" +
CUDA_TPL_17 +
r""""+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
"+f"(e[0]),"+f"(e[1]),"+f"(e[2]),"+f"(e[3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
__device__ __forceinline__ int fdiv_i(int x,int d) {
const float rd=__fdividef(1.f,__int2float_rn(d));
int q=__float2int_rz(__int2float_rn(x)*rd);
const int r=x-q*d;
q+=(r>=d)-(r<0);
return q;
}
"""
)
CU_shared_45=(r"""#else
p.xA=p.xB=nullptr;
p.xready=nullptr;
p.doneAs=nullptr;
#endif
""" + WGS_part91 + r"""size_t sm=okc_smem_bytes();
if (!attr) {
cudaError_t e0=cudaFuncSetAttribute(okc::moe_fused<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)sm);
cudaError_t e1=cudaFuncSetAttribute(okc::moe_fused<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)sm);
""" + WGS_part92 + r"""if (p.M>=OKC_BIGM) cudaLaunchKernelEx(&cfg,okc::moe_fused<true>,p);
else cudaLaunchKernelEx(&cfg,okc::moe_fused<false>,p);
return;
}
if (p.M>=OKC_BIGM) okc::moe_fused<true><<<(int)grid,okc::NTL,sm,st>>>(p);
else okc::moe_fused<false><<<(int)grid,okc::NTL,sm,st>>>(p);
}
""")
CU_shared_46=r"""else asm volatile("" : "+l"(xs_cur[0]),"+l"(sp_cur));
#pragma unroll
for (int bb=0; bb<4; ++bb) {
cp_async_wait<kW2Look-1>();
fence_proxy_async();
__syncthreads();
issue(2*bb+2*kW2Look,!kLast||bb<2);
uint4 wpf[kBatch];
uint32_t spf[kBatch],spf8[kBatch];
#pragma unroll
for (int k=0; k<kBatch; ++k) {
const uint32_t wsl=ws_base+(uint32_t)(2*bb+k)*kW2WSlot+warp*kStepBytes;
wpf[k]=lds128(wsl+lane*16);
spf[k]=lds8(wsl+512+2*lane);
spf8[k]=lds8(wsl+512+2*lane+1);
}
#pragma unroll
for (int k=0; k<kBatch; ++k) {
const int r8=2*bb+k;
uint64_t db=dbase;
asm volatile("" : "+l"(db));
const uint4 wcur=wpf[k];
const uint32_t sg=spf[k]*0x00100010u+0x70007000u,sg8=spf8[k]*0x00100010u+0x70007000u;
const uint64_t dstep=db+(uint64_t)(r8*(kXStepBytes>>4));
#pragma unroll
for (int jp=0; jp<2; ++jp) {
uint32_t a2[2][4];
dequant_word((jp==0) ? wcur.x : wcur.z,(jp==0) ? wcur.y : wcur.w,sg,sg8,a2[0]);
dequant_word((jp==0) ? wcur.y : wcur.w,(jp==0) ? wcur.z : wcur.x,sg,sg8,a2[1]);
wgmma_fence();
wgmma_rs<kNB>(acc,a2[0],dstep+(uint64_t)(4*jp));
wgmma_rs<kNB>(acc,a2[1],dstep+(uint64_t)(4*jp+2));
wgmma_commit();
wgmma_wait<1>();
}
}
if (bb==3) {
xs_cur[0]+=8*128;
"""
CU_tfor_47=r"""typedef int ix_t;
__device__ __forceinline__ const uint8_t*cache_row(const uint8_t*base,const Params&p,int64_t row,int col_bytes) {
if (p.off32) return base+(((uint32_t)row<<p.lrb)+(uint32_t)col_bytes);
return base+row*p.row_bytes+col_bytes;
}
template<int N,int NTH,class F>
__device__ __forceinline__ void tfor(int tid,F&&f) {
#pragma unroll
for (int e0=0; e0<N; e0+=NTH) {
const int e=e0+tid;
if ((N % NTH)==0||e<N) f(e);
}
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0,float x1,float x2,float x3) {
uint16_t lo,hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0),"f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2),"f"(x3));
return (uint32_t)lo|((uint32_t)hi<<16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01,uint32_t h23) {
__half2_raw a,b;
a.x=(unsigned short)(h01&0xffffu); a.y=(unsigned short)(h01>>16);
b.x=(unsigned short)(h23&0xffffu); b.y=(unsigned short)(h23>>16);
const uint32_t lo=__nv_cvt_halfraw2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3);
const uint32_t hi=__nv_cvt_halfraw2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3);
return (lo&0xffffu)|(hi<<16);
}
"""
CU_shared_48=(
r"""#if OKC_YBF
const uint4 yr=__ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf)+(size_t)qv[sl]*HD)+tid);
"""
 + CU_reuse_shared_6
 + r"""#else
const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)qv[sl]*HD)+tid*2;
const float4 a=__ldcg(src),b=__ldcg(src+1);
#endif
"""
)
CU_wgs_phase_49=(r"""}
template<bool PB>
""" + WGS_part60 + r"""case 1: wgs_seg<PB,1>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 2: wgs_seg<PB,2>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 3: wgs_seg<PB,3>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 4: wgs_seg<PB,4>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 5: wgs_seg<PB,5>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 6: wgs_seg<PB,6>(p,S,ring,u,s0,s1,slot,seq,pd); break;
case 7: wgs_seg<PB,7>(p,S,ring,u,s0,s1,slot,seq,pd); break;
default: wgs_seg<PB,8>(p,S,ring,u,s0,s1,slot,seq,pd); break;
}
gs+=s1-s0;
}
wgs_flush<PB>(p,S,pd);
}
""")
CU_shared_50=(
r"""}
}
}
cluster.sync();
""" +
CUDA_TPL_91 +
CUDA_TPL_34 +
r"""if constexpr(SLICED) {
#pragma unroll
for(int j=0;j<V;j++) b[r*V+j]=0.f;
if(col<1024) {
#pragma unroll
for(int sk=0;sk<8;sk++) {
float part[V];glf<V>(a.part+(sk*a.rows+row)*1024+col,part);
#pragma unroll
for(int j=0;j<V;j++) b[r*V+j]=ga(b[r*V+j],part[j]);
}
}
#pragma unroll
for(int j=0;j<V;j++) b[r*V+j]=gb(b[r*V+j]);
} else {
glb<V>(a.branch+row*8192+col,b+r*V);
}
if constexpr(POST) {
#pragma unroll
for(int j=0;j<V;j++) b[r*V+j]=gb(gm(b[r*V+j],post[r*V+j]));
}
}
float r1=gr(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);
""" +
CUDA_TPL_34 +
r"""if(!SLICED||col<1024) {
#pragma unroll
for(int j=0;j<V;j++) {
int k=r*V+j;
        float bn=gb(gm(b[k],r1));
if(SLICED||(PRELOADED_BASE&&col<4096))
ns[k]=gf(alpha[k],s[k],gm(beta[k],bn));
else
ns[k]=gf(beta[k],bn,gm(alpha[k],s[k]));
}
"""
)
CU_shared_51=(
CU_reuse_shared_59
 + r"""sum_copies<L>(p,bp,j,hh,part,act,y,lsum);
"""
 + CU_reuse_shared_7
 + r"""{}
"""
)
CU_shared_53=(
r"""const uint32_t ov=((pa[0][0]+PB)|(pa[0][1]+PB)|(pa[0][2]+PB)|(pa[0][3]+PB)|
(pa[1][0]+PB)|(pa[1][1]+PB)|(pa[1][2]+PB)|(pa[1][3]+PB))&0x80808080u;
if (__any_sync(0xffffffffu,ov!=0u)) {
float hlo=-INFINITY,hhi=-INFINITY;
#pragma unroll
for (int nt=0; nt<8; ++nt) {
hlo=fmaxf(hlo,fmaxf(s[4*nt],s[4*nt+1]));
hhi=fmaxf(hhi,fmaxf(s[4*nt+2],s[4*nt+3]));
}
hlo=quad_max(hlo)*ssc;
hhi=quad_max(hhi)*ssc;
const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);
"""
 + CU_reuse_shared_40
 + (
r"""pack2();
}
}
float*odk=&o[0][0][0];
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(odk[e]);
""" +
CUDA_TPL_101 +
r"""if constexpr (LSYNC) {
fence_proxy_async();
wgsync(wgi);
}
wgmma_fence();
"""
)
)
CU_shared_54=(
r"""}
if constexpr (COMP) {
#pragma unroll
for (int nt=0; nt<NT; ++nt) {
decode8(lw[nt].x,lw[nt].y,cw[nt].x,base4,&b[nt][0]);
decode8(lw[nt].z,lw[nt].w,cw[nt].y,base4,&b[nt][4]);
}
}
if (dgv&8) {
const int nh=0;
#pragma unroll
for (int j=0; j<4; ++j)
#pragma unroll
for (int nt=0; nt<NT; ++nt) {
if (j<nh) mma_bf16(acc[j % NACC][0][nt],a[j][0][0],a[j][0][1],a[j][0][2],a[j][0][3],b[nt][2*j],b[nt][2*j+1]);
else acc[j % NACC][0][nt][0]+=__uint_as_float((b[nt][2*j] ^ b[nt][2*j+1])&a[j][0][0]&0x007fffffu);
}
continue;
}
#pragma unroll
for (int j=0; j<4; ++j)
""" +
CUDA_TPL_82 +
r"""constexpr int HM=HL ? 2 : 1;
mma_bf16(acc[((uu*4+j)*HM) % NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],b[nt][2*j],b[nt][2*j+1]);
if constexpr (HL)
mma_bf16(acc[((uu*4+j)*HM+1) % NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bl[nt][2*j],bl[nt][2*j+1]);
}
}
if (UPW>1) {
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
}
"""
)
CU_shared_55=r"""const __nv_bfloat16*__restrict__ x,OutT*__restrict__ out,
const int2*__restrict__ ptab,int pmax,uint32_t base4,int M,int N,int K,int dg,
unsigned long long*__restrict__ dbg,const uint8_t*__restrict__ Wsr,float*__restrict__ outr,
           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
auto gtime=[]() { return 0ull; };
const unsigned other_cta=CL>1 ? 1u : gridDim.x / 2;
const bool trace=(dgv&32)&&dbg!=nullptr&&(blockIdx.x==0||blockIdx.x==other_cta);
unsigned long long*tr=trace ? dbg+(blockIdx.x==0 ? 0 : 4096) : nullptr;
const unsigned long long t_start=(dgv&32) ? gtime() : 0ull;
if (trace&&threadIdx.x==0) tr[0]=t_start;
constexpr int NW=NWR*WSK;
constexpr int NC=NW*32;
constexpr int R=NWR*NT*8;
constexpr int UPS=WSK*UPW;
constexpr int TU=COMP ? 768 : (HL ? 2048 : 1024);
"""
CU_ld_acquire_56=(r"""extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float*ss_cur();
""" + WGS_part9 + r"""// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
__device__ __forceinline__ void dq4(uint32_t q,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3) {
constexpr uint32_t M=0x81C081C0u;
r0=q&M;
r1=__funnelshift_r(q,q,6)&M;
r2=__funnelshift_r(q,q,10)&M;
r1=(q*16u)&M;
r2=__funnelshift_l(q,q,10)&M;
r3=((q*64u)&0x80C080C0u)|(__funnelshift_l(q,q,14)&0x01000100u);
return;
r3=((q*16u)&0x81808180u)|(__funnelshift_r(q,q,4)&0x00400040u);
}
// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params&p,Smem&S);
__device__ void route(const Params&p,Smem&S) {
""")
CU_scalar_type_57=(
r"""#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<cstdint>
#include<type_traits>
#include<stdexcept>
#include<sstream>
#include<string>
namespace okc {
""" +
CUDA_TPL_06 +
r"""};
}
namespace okc {
inline cudaStream_t&current_stream() { static thread_local cudaStream_t s=nullptr; return s; }
inline void append(std::ostringstream&) {}
template<class T,class... R>inline void append(std::ostringstream&os,const T&v,const R&... r) { os<<v; append(os,r...); }
}
void okc_set_stream(cudaStream_t s) { okc::current_stream()=s; }
"""
)
CU_smem_u32_58=(
r"""};
__device__ __forceinline__ uint32_t smem_u32(const void*p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src,int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),"l"(src),"r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst,const void*src,int src_bytes,bool pred) {
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
::"r"(dst),"l"(src),"r"(src_bytes),"r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst,const void*src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst),"l"(src));
"""
 + CU_reuse_cp_commit_60
)
CU_shared_59=(
r"""constexpr int XT=TOKR*128;
constexpr int XBY=UPS*XT;
""" +
CUDA_TPL_110 +
r"""extern __shared__ __align__(1024) unsigned char smem_raw[];
""" +
CUDA_TPL_76 +
r"""const uint32_t bars=sbase+NSTAGE*SST;
const uint32_t full0=bars,empty0=bars+8*NSTAGE,pbar=bars+16*NSTAGE,cbar=pbar+8,qbar=pbar+16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
float*corr=reinterpret_cast<float*>(gbase+NSTAGE*SST+16*NSTAGE+32);
constexpr int CSZ=(TOKS*CP+3)&~3;
float*peer=corr+NESC*CSZ;
int2*ptab_s=reinterpret_cast<int2*>(peer+(CL>1 ? (CL-1)*WSK*TOKS*RP : 0));
const uint32_t zrow=(uint32_t)__cvta_generic_to_shared(ptab_s+pmax);
"""
)
CU_mma_bf16_16816_61=(
r"""__device__ __forceinline__ void mma_bf16_16816(float*c,const uint4 a,const unsigned b0,const unsigned b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ unsigned prmt_b32(const unsigned a,const unsigned b,const unsigned sel) {
unsigned r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a),"r"(b),"r"(sel));
return r;
}
__device__ __forceinline__ uint4 dec8_13(const unsigned lo0,const unsigned lo1,const unsigned w,const unsigned base4) {
const unsigned hlo=(w&0x87878787u)+base4;
const unsigned hhi=(((w>>4)&0x07070707u)+base4)|((w<<4)&0x80808080u);
""" +
CUDA_TPL_21 +
r"""}
"""
)
CU_shared_62=r"""const int excl=incl_l-n_l;
const int64_t Tf=(int64_t)__shfl_sync(FULL,incl_l,31)+(SEGKF>0 ? (int64_t)(p.B-1)*SEGKF : 0);
const int cf=blockIdx.x,Gf=gridDim.x;
int csf=(int)((int64_t)cf*Tf / Gf),cef=(int)((int64_t)(cf+1)*Tf / Gf);
if (SEGKF>0) {
const int vstart=excl+lane_f*SEGKF;
const unsigned ms=__ballot_sync(FULL,lane_f<p.B&&vstart<=csf);
const unsigned me=__ballot_sync(FULL,lane_f<p.B&&vstart<=cef);
const int bs=31-__clz(ms),be=31-__clz(me);
const int is=__shfl_sync(FULL,incl_l,bs),ie=__shfl_sync(FULL,incl_l,be);
csf=min(csf-bs*SEGKF,is);
cef=min(cef-be*SEGKF,ie);
}
const bool in=lane_f<p.B&&incl_l>csf&&excl<cef;
const unsigned mi=__ballot_sync(FULL,in);
const int rank=__popc(mi&((1u<<lane_f)-1u));
if (in&&rank<MAXSEG) {
S.seg[rank][0]=lane_f;
S.seg[rank][1]=max(csf,excl)-excl;
S.seg[rank][2]=min(cef,incl_l)-excl;
}
if (lane_f==0) {
S.nseg=min(__popc(mi),MAXSEG);
S.fcs=csf;
S.fce=cef;
}
"""
CU_shared_63=(
r"""#pragma unroll
for (int r=0; r<NROW; ++r) {
const int mt=r>>1,hf=r&1;
const int j=(L==1) ? 0 : 2*(wsub+mt)+hf;
const int row=j*16+hk*8+g;
const float lsum=quad_sum(l_r[r]);
if (do_red&&mine) {
const float f=(m_r[r]==-INFINITY) ? 0.f : ex2(fminf(m_r[r],126.f));
if constexpr (L==1) {
""" +
CUDA_TPL_103 +
r"""*reinterpret_cast<float4*>(&PB[row*64+16*tig+8*c+t4])=
make_float4(o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,
o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
} else {
#pragma unroll
for (int t=0; t<8; ++t) {
float2*d2=reinterpret_cast<float2*>(&PB[row*64+8*t+2*tig]);
const float2 pv=ph ?*d2 : make_float2(0.f,0.f);
*d2=make_float2(pv.x+o[mt][t][2*hf]*f,pv.y+o[mt][t][2*hf+1]*f);
}
}
if (tig==0) PL[row]=(ph ? PL[row] : 0.f)+lsum*f;
}
}
}
csync<WS,NT>();
cluster_finish<L>(p,S,b,pair,n_keys,chunk);
return true;
}
"""
)
CU_shared_64=(
r"""(void)k16;
const int rbs=PB ? RB_B : RB_A;
const int njF=S.njF;
const int nU=v1-v0;
const int seq0=seq;
uint4 x0[2*NCH];
int curj=-1;
float lgs=0.f;
uint32_t lnw0=0u,lnw1=0u;
for (int i=0; i<nU; ++i) {
const int v=v0+i;
const int j=njF+v / rbs;
if (PB&&warp<OKC_WSBLK&&i==nU-1-warp) {
const int rbl=v-(v / RB_B)*RB_B,n0l=rbl*16+(lane>>2);
lgs=__ldg(p.gsB+S.jE[j]); lnw0=(uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw)+n0l);
lnw1=(uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw)+n0l+8);
}
if (j!=curj) {
curj=j;
      if (PB) {
""" +
CUDA_TPL_67 +
r"""}
const int q=seq0+i;
const int sl=q % OKC_NS;
mbar_wait(bars+sl,(uint32_t)((q / OKC_NS)&1));
const unsigned char*slot=ring+sl*UNIT_BYTES;
"""
)
CU_shared_65=(WGS_part39 + r"""__nv_bfloat16*xb=p.xB+(size_t)S.jrow[j]*HD+(col&7);
""" + WGS_part40 + r"""st_keep_bf16(xb+(size_t)((((col>>8)*ntt+(tk>>3))*32+((col&255)>>3))*64+(tk&7)*8),
""" + WGS_part41)
CU_shared_66=r"""}
const uint8_t*K=S.k+((tb+i) % STAGES)*STAGE_BYTES;
const uint8_t*V=S.v+((tb+i) % STAGES)*STAGE_BYTES;
const int t0=start+i*TILE;
const bool interior=(t0>=lo_all)&&(t0+TILE-1<=hi_all);
float s[4][4];
uint32_t kw[4][4];
#pragma unroll
for (int nt=0; nt<4; ++nt) {
const int key=32*wsub+8*nt+g;
const uint4 kb=lds128(K+key*ROWB+(((hk*4+tig) ^ (key&7))<<4));
kw[nt][0]=kb.x; kw[nt][1]=kb.y; kw[nt][2]=kb.z; kw[nt][3]=kb.w;
}
#pragma unroll
for (int nt=0; nt<4; ++nt) {
float se[4]={0.f,0.f,0.f,0.f},so[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for (int h=0; h<2; ++h) {
mma_f16(se,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h]),cvt2h(kw[nt][2*h]));
mma_f16(so,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h+1]),cvt2h(kw[nt][2*h+1]));
}
s[nt][0]=se[0]+so[2]; s[nt][1]=se[1]+so[3]; s[nt][2]=0.f; s[nt][3]=0.f;
}
"""
CU_shared_67=r"""const int st=x % STAGES;
const int*idxs=&S.idx[(x % IDX_SLOTS)*TILE];
bool generic=false;
if (with_new&&p.off32&&p.lp==0&&start+x*TILE+TILE<=min(end,seq)) {
const uint32_t kst=smem_u32(S.k+st*STAGE_BYTES),vst=smem_u32(S.v+st*STAGE_BYTES);
const uint32_t col=(uint32_t)(pair*128+cchunk*16);
#pragma unroll
for (int k=0; k<TILE / RPP; ++k) {
const int r=crow0+RPP*k;
const uint32_t so=r*ROWB+((cchunk ^ (r&7))<<4);
const uint32_t off=((uint32_t)idxs[r]<<p.lrb)+col;
cp_async16(kst+so,p.k_cache+off,16);
cp_async16(vst+so,p.v_cache+off,16);
}
return;
}
#pragma unroll
for (int k=0; k<TILE / RPP; ++k) {
const int r=crow0+RPP*k;
const int pos=start+x*TILE+r;
const int sw=((cchunk ^ (r&7))<<4);
uint8_t*dk=S.k+st*STAGE_BYTES+r*ROWB+sw;
uint8_t*dv=S.v+st*STAGE_BYTES+r*ROWB+sw;
if (pos<end&&pos<seq) {
if (p.off32) {
"""
CU_shared_68=r"""float4 v[2];
#pragma unroll
for (int u=0; u<2; ++u) {
const int k=k0+u*NT+tid;
const int item=k>>lcs,q=k&(CS-1);
const int rl=item / 17,slot=item-rl*17;
v[u]=make_float4(0.f,0.f,0.f,0.f);
if (k<TOT) {
if (slot<16) v[u]=cl_ld4(p,PB,q,(row0+rl)*64+slot*4,REGION);
else v[u].x=cl_ld1(p,PL,q,row0+rl,REGION);
}
}
#pragma unroll
for (int u=0; u<2; ++u) {
for (int off=1; off<CS; off <<= 1) {
v[u].x+=__shfl_xor_sync(0xffffffffu,v[u].x,off);
v[u].y+=__shfl_xor_sync(0xffffffffu,v[u].y,off);
v[u].z+=__shfl_xor_sync(0xffffffffu,v[u].z,off);
v[u].w+=__shfl_xor_sync(0xffffffffu,v[u].w,off);
}
const int k=k0+u*NT+tid;
const int item=k>>lcs,q=k&(CS-1);
const int rl=item / 17,slot=item-rl*17;
if (k<TOT&&q==0) {
if (slot<16)*reinterpret_cast<float4*>(&RB[(rl*16+slot)*4])=v[u];
else RL[rl]=v[u].x;
}
}
}
"""
CU_shared_69=r"""constexpr int kRouteMaxIds=1024;
constexpr int kRoutePairs=128;
struct Routing {
int pref[32][32];
uint16_t pairs[32*kRoutePairs];
int gidx[32],gexp[32],gcnt[32];
int ng;
};
// kR2 instantiations of okc_moe_small_kernel / okc_moe_wide2_kernel; every <= 1024-id kernel keeps struct Routing + route_cta untouched.
constexpr int kRoute2MaxIds=2048;
constexpr int kRoute2Slots=kRoute2MaxIds / 32;
struct RoutingB {
int gidx[32],gexp[32],gcnt[32],gstart[33];
int ng;
uint16_t pref[kRoute2Slots][32];
uint16_t pairs[kRoute2MaxIds];
};
static_assert(sizeof(Routing) % 4==0&&sizeof(RoutingB) % 4==0,"routing structs are whole words");
constexpr int kRtWords=(int)((sizeof(Routing)>sizeof(RoutingB) ? sizeof(Routing) : sizeof(RoutingB)) / 4);
__device__ __align__(16) uint32_t g_rt_tables[4][kRtWords];
"""
CU_shared_70=CUDA_shared2
CU_shared_71=r"""wgmma_commit();
}
#pragma unroll
for (int kk=0; kk<(PK2 ? 0 : 2); ++kk) {
const float*sv=s+16*kk;
#define EXQ(x,q) ex2(x)
bool rchk=chk;
#pragma unroll 1
for (;;) {
pa[kk][0]=e4m3x4f(EXQ(fmaf(sv[0],ssc,-dlo),0),EXQ(fmaf(sv[1],ssc,-dlo),1),EXQ(fmaf(sv[4],ssc,-dlo),2),EXQ(fmaf(sv[5],ssc,-dlo),3));
pa[kk][1]=e4m3x4f(EXQ(fmaf(sv[2],ssc,-dhi),0),EXQ(fmaf(sv[3],ssc,-dhi),1),EXQ(fmaf(sv[6],ssc,-dhi),2),EXQ(fmaf(sv[7],ssc,-dhi),3));
pa[kk][2]=e4m3x4f(EXQ(fmaf(sv[8],ssc,-dlo),0),EXQ(fmaf(sv[9],ssc,-dlo),1),EXQ(fmaf(sv[12],ssc,-dlo),2),EXQ(fmaf(sv[13],ssc,-dlo),3));
pa[kk][3]=e4m3x4f(EXQ(fmaf(sv[10],ssc,-dhi),0),EXQ(fmaf(sv[11],ssc,-dhi),1),EXQ(fmaf(sv[14],ssc,-dhi),2),EXQ(fmaf(sv[15],ssc,-dhi),3));
if constexpr (!PCHK) break;
else {
if (!rchk) break;
{
"""
CU_shared_72=r"""const int64_t Tg=(int64_t)S.cum[p.B]+(SEGKF>0 ? (int64_t)(p.B-1)*SEGKF : 0);
int csg=(int)((int64_t)blockIdx.x*Tg / gridDim.x),ceg=(int)((int64_t)(blockIdx.x+1)*Tg / gridDim.x);
if (SEGKF>0) {
auto vmapg=[&](int v) -> int {
int lo_b=0,hi_b=p.B-1;
while (lo_b<hi_b) {
const int mid=(lo_b+hi_b+1)>>1;
if (S.cum[mid]+mid*SEGKF<=v) lo_b=mid; else hi_b=mid-1;
}
return min(v-lo_b*SEGKF,S.cum[lo_b+1]);
};
csg=vmapg(csg);
ceg=vmapg(ceg);
}
int b=0,n=0;
while (S.cum[b+1]<=csg) ++b;
for (; b<p.B&&S.cum[b]<ceg&&n<MAXSEG; ++b) {
S.seg[n][0]=b;
S.seg[n][1]=max(csg,S.cum[b])-S.cum[b];
S.seg[n][2]=min(ceg,S.cum[b+1])-S.cum[b];
++n;
}
S.nseg=n;
S.fcs=csg;
S.fce=ceg;
}
} else if (fpart) {
const unsigned FULL=0xffffffffu;
const int lane_f=(int)threadIdx.x;
"""
CU_shared_73=(
r"""const int64_t off=row*p.row_bytes+pair*128+cchunk*16;
""" +
CUDA_TPL_88 +
r"""}
} else if (pos<end) {
if (with_new) {
*reinterpret_cast<uint4*>(dk)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);
*reinterpret_cast<uint4*>(dv)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);
generic=true;
}
} else {
*reinterpret_cast<uint4*>(dk)=make_uint4(0,0,0,0);
*reinterpret_cast<uint4*>(dv)=make_uint4(0,0,0,0);
}
}
if (L==8&&generic) fence_proxy_async();
};
auto issue_idx=[&](int y) {
if (phalf==0&&prow<TILE&&y<ntiles) {
const int pos=start+y*TILE+prow;
if (pos<end&&pos<seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS)*TILE+prow]),pt_row+(pos>>p.lp));
}
};
"""
)
CU_shared_74=r"""cp_wait<0>();
csync<WS,NT>();
float*xs=reinterpret_cast<float*>(S.k)+((warp&1)*32+lane)*18;
if (wsub==1) {
xs[0]=m_r[0];
xs[1]=l_r[0];
#pragma unroll
for (int t=0; t<8; ++t) { xs[2+2*t]=o[0][t][0]; xs[3+2*t]=o[0][t][1]; }
}
csync<WS,NT>();
if (wsub==0) {
const float m1=xs[0],l1=xs[1];
const float mm=fmaxf(m_r[0],m1);
const float f0=(m_r[0]==-INFINITY) ? 0.f : ex2(m_r[0]-mm);
const float f1=(m1==-INFINITY) ? 0.f : ex2(m1-mm);
m_r[0]=mm;
l_r[0]=l_r[0]*f0+l1*f1;
#pragma unroll
for (int t=0; t<8; ++t) {
o[0][t][0]=o[0][t][0]*f0+xs[2+2*t]*f1;
o[0][t][1]=o[0][t][1]*f0+xs[3+2*t]*f1;
}
} else {
do_red=false;
}
}
if (M_CL) {
cp_wait<0>();
csync<WS,NT>();
float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;
#pragma unroll 1
"""
CU_wgs_cost_75=(WGS_part24 + r"""#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
""")
CU_shared_76=r"""if (!interior) {
#pragma unroll
for (int nt=0; nt<4; ++nt)
#pragma unroll
for (int e=0; e<2; ++e) {
const int pos=t0+32*wsub+8*nt+2*tig+e;
if (pos>=end) s[nt][e]=-INFINITY;
}
}
float mx=-INFINITY;
#pragma unroll
for (int nt=0; nt<4; ++nt) mx=fmaxf(mx,fmaxf(s[nt][0],s[nt][1]));
mx=quad_max(mx);
const float m_new=fmaxf(m_r[0],mx);
if (m_new!=-INFINITY) {
const float alpha=ex2(m_r[0]-m_new);
m_r[0]=m_new;
float ls=0.f;
#pragma unroll
for (int nt=0; nt<4; ++nt)
#pragma unroll
for (int e=0; e<2; ++e) {
const float pv=ex2(s[nt][e]-m_new);
s[nt][e]=pv;
ls+=pv;
}
if constexpr (ONE) {
l_r[0]=ls;
} else {
l_r[0]=l_r[0]*alpha+ls;
#pragma unroll
for (int t=0; t<8; ++t) { o[0][t][0]*=alpha; o[0][t][1]*=alpha; }
}
#pragma unroll
"""
CU_cl_ld1_77=r"""}
__device__ __forceinline__ float4 cl_ld4(const Params&p,const float*local,int rank,int off_floats,int region_floats) {
uint32_t a=smem_u32(local+off_floats),r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a),"r"(rank));
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(r));
return v;
}
__device__ __forceinline__ float cl_ld1(const Params&p,const float*local,int rank,int off_floats,int region_floats) {
uint32_t a=smem_u32(local+off_floats),r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a),"r"(rank));
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
return v;
}
"""
CU_shared_78=r"""tfor<L*16*8,NT>(tidL,[&](int e) {
const int rr=e>>3,ch=e&7;
const int j=rr>>4,hh=rr&15;
cp_async16(smem_u32(&S.qst()[rr*64+ch*8]),p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(16*pair+hh)*64+ch*8,16);
});
if (has_new) {
tfor<L*4*8,NT>(tidL,[&](int e) {
const int rr=e>>3,ch=e&7;
const int kind=rr / (2*L),jj=(rr % (2*L))>>1,hh=rr&1;
const int col=(kind==0 ? p.Hq : p.Hq+p.Hkv)*64+(2*pair+hh)*64+ch*8;
cp_async16(smem_u32(&S.kvst[rr*64+ch*8]),p.qkv+(ix_t)(b*L+jj)*p.ld_qkv+col,16);
});
}
if (M_CL) cluster_stage_gate<L>(p,S,b,pair);
if (tidL<8) cp_async16(smem_u32(&S.ifreq[tidL*4]),p.inv_freq+tidL*4,16);
else if (tidL==8) cp_async4(smem_u32(&S.scl[0]),p.k_scale);
else if (tidL==9) cp_async4(smem_u32(&S.scl[1]),p.v_scale);
"""
CU_shared_79=(
(
CUDA_TPL_78 +
r"""ss=oct_sum(ss);
const float rn=rsqrtf(ss*(1.f / 64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
"""
)
 + CU_reuse_shared_33
 + r"""*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}
}
if (tid==0) p.ws_cnt[bp]=0;
"""
)
CU_shared_80=(
r"""}
} else if (tid<128) {
const int n=tid>>4,r=tid&15;
const int ln=(r&7)*4+(n>>1),rg_=(r>>3)*2+(n&1);
float gate=0.f,up=0.f;
#pragma unroll
for (int w=0; w<8; ++w) { gate+=red[w][ln][rg_]; up+=red[8+w][ln][rg_]; }
""" +
CUDA_TPL_83 +
r"""reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(gi,N,n)*kKDim+j*16+r]=__float2bfloat16(v);
}
}
} else {
if constexpr (kPairs==1) {
const int n=tid>>5,c=tid&31,r=c&15,h=c>>4;
const int ln=(r&7)*4+(n>>1),rg_=(r>>3)*2+(n&1);
const float y=red[4*h][ln][rg_]+red[4*h+1][ln][rg_]+red[4*h+2][ln][rg_]+red[4*h+3][ln][rg_];
"""
)
CU_shared_81=r"""if constexpr (ESCM) { if (ub==UMID) { if constexpr (!E3) escape_correction(); } }
#pragma unroll
for (int i=0; i<PER; ++i) {
const int u=ub+i;
const int d=i % D,dx=i % DXE;
if ((U % PER==0)||u<U) {
const int rk=pos0*64+u*64+2*lane;
const float2 rw=__ldg(reinterpret_cast<const float2*>(router_w+(size_t)rb0*k+rk));
#pragma unroll
for(int em=0;em<EM;++em) {
const float2 rx=__ldg(reinterpret_cast<const float2*>(router_x+(size_t)em*k+rk));
router_acc[em]=fmaf(rw.x,rx.x,router_acc[em]);
router_acc[em]=fmaf(rw.y,rx.y,router_acc[em]);
}
compute(d,dx,u);
if (u+D<U) issue(d,u+D);
if constexpr (DXE<D) { if (u+DXE<U) issue_x(dx,u+DXE); }
if constexpr (E3) esc_step(u);

}
}
"""
CU_shared_82=r"""static_assert(!WS||(NP % 8==0&&NP>=8&&64 % (NP>=8 ? NP / 8 : 1)==0),
"producer threads must cover a tile in whole passes");
};
constexpr int TILE=64;
constexpr int STAGES=4;
constexpr int ROWB=128;
constexpr int STAGE_BYTES=TILE*ROWB;
constexpr int IDX_SLOTS=2*STAGES;
constexpr int MAXB=512;
constexpr int MAXSEG=64;
struct Params {
const __nv_bfloat16*qkv;
const int*seq_lens;
const int64_t*cache_loc;
uint8_t*k_cache;
uint8_t*v_cache;
const int*page_table;
const float*k_scale;
const float*v_scale;
const float*inv_freq;
__nv_bfloat16*out;
float*ws_acc;
float*ws_l;
int*ws_cnt;
int B,Hq,Hkv,P,max_pages,window,rope,n_splits,flat,nc;
long long*dbg;
int cs,ncl;
"""
CU_shared_83=r"""cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c,kn[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1,kn1[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp,ksp[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1,ksp1[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f,attn_kernel<L,true>,Cfg<L,true>::NTX,sm_f);
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);
init=true;
}
Params q=p;
if (q.coop&&(long long)grid.x*grid.y*grid.z>(long long)(p.flat ? occ_f : occ_c)*nsm) q.coop=0;
"""
CU_shared_84=(
CU_reuse_shared_13
 + r"""auto issue=[&](const int d,const int u) {
const int off=u*(P*96);
#pragma unroll
for (int r=0; r<RW; ++r)
#pragma unroll
for (int p=0; p<P; ++p)
#pragma unroll
"""
)
CU_shared_85=(WGS_part53 + r"""const uint64_t xd0=wg_desc(xring_s,128,4096);
""" + WGS_part54)
CU_shared_86=r"""#pragma unroll
for (int q=0; q<2; ++q)
#pragma unroll
for (int hh=0; hh<2; ++hh) cp_async4(xo[q]+st+8*hh,xs_cur[q]+r*128+64*hh);
} else {
cp_async16_ca(xo[0]+st,xs_cur[0]+r*128);
}
}
const uint32_t wd=ws_base+(uint32_t)(r&7)*kW2WSlot+warp*kStepBytes;
const uint8_t*wsrc=sp_cur+r*kStepBytes;
cp_async16_hint(wd+lane*16,wsrc+lane*16,wpol);
if (lane<4) cp_async16_hint(wd+512+lane*16,wsrc+512+lane*16,wpol);
}
}
cp_async_commit();
};
float acc[kNB][4]={};
#pragma unroll
for (int b=0; b<kW2Look; ++b) issue(2*b,true);
const uint64_t dbase=make_desc_sw128(xs_base);
auto body=[&](auto last_tag) {
constexpr bool kLast=decltype(last_tag)::value;
"""
CU_shared_87=r"""const int hk=hh>>3,gg=hh&7;
if constexpr (QDIR) {
const int r=j*8+gg,kb=partL*8;
*reinterpret_cast<uint2*>(S.q8s+hk*4096+r*64+(((kb>>4) ^ ((r>>1)&3))<<4)+(kb&15))=
make_uint2(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]));
continue;
}
#pragma unroll
for (int e=0; e<4; ++e) qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);
if constexpr (L==1) { const uint32_t t1=qwp[1]; qwp[1]=qwp[2]; qwp[2]=t1; }
if constexpr (WS) {
*reinterpret_cast<uint4*>(S.kvq+rr*128+partL*16)=qw;
} else {
uint8_t*qs=(hk ? S.v : S.k)+(STAGES-1)*STAGE_BYTES;
*reinterpret_cast<uint4*>(qs+(j*8+gg)*128+partL*16)=qw;
}
}
if constexpr (QDIR) fence_proxy_async();
"""
CU_shared_88=r"""if constexpr (PK2) {
auto pack2=[&]() {
#pragma unroll
for (int kk=0; kk<2; ++kk) {
const float*sv=s+16*kk;
pa[kk][0]=e4m3x4f(ex2(fmaf(sv[0],ssc,-dlo)),ex2(fmaf(sv[1],ssc,-dlo)),ex2(fmaf(sv[4],ssc,-dlo)),ex2(fmaf(sv[5],ssc,-dlo)));
pa[kk][1]=e4m3x4f(ex2(fmaf(sv[2],ssc,-dhi)),ex2(fmaf(sv[3],ssc,-dhi)),ex2(fmaf(sv[6],ssc,-dhi)),ex2(fmaf(sv[7],ssc,-dhi)));
pa[kk][2]=e4m3x4f(ex2(fmaf(sv[8],ssc,-dlo)),ex2(fmaf(sv[9],ssc,-dlo)),ex2(fmaf(sv[12],ssc,-dlo)),ex2(fmaf(sv[13],ssc,-dlo)));
pa[kk][3]=e4m3x4f(ex2(fmaf(sv[10],ssc,-dhi)),ex2(fmaf(sv[11],ssc,-dhi)),ex2(fmaf(sv[14],ssc,-dhi)),ex2(fmaf(sv[15],ssc,-dhi)));
}
};
pack2();
if (chk) {
"""
CU_shared_89=r"""if (start>=end) {
if (SPEC&&seq!=seq_ld) { seq=seq_ld; continue; }
if ((MODE&3)==0 ? p.cs>1 : (MODE&3)==2) {
pdl_wait();
cluster_stage_gate<L>(p,S,b,pair);
if (threadIdx.x==0) cp_async4(smem_u32(&S.scl[1]),p.v_scale);
cp_commit();
float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;
for (int e=threadIdx.x; e<L*16*64; e+=NT) PB[e]=0.f;
for (int e=threadIdx.x; e<L*16; e+=NT) PL[e]=0.f;
cp_wait<0>();
__syncthreads();
cluster_finish<L>(p,S,b,pair,n_keys,chunk);
}
return;
}
if (segment<L,FLAT,0,MODE>(p,S,b,pair,split==0,start,end,seq,n_keys,split-fdiv_i(split,p.nc)*p.nc,
chunk,0,SPEC ? seq_ld : seq))
return;
seq=seq_ld;
}
}
"""
CU_shared_90=r"""ps[sl]=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w+b.x*b.x+b.y*b.y+b.z*b.z+b.w*b.w;
}
}
#pragma unroll
for (int sl=0; sl<8; ++sl)
if (qv[sl]>=0) {
#pragma unroll
for (int o=16; o>0; o >>= 1) ps[sl]+=__shfl_xor_sync(0xffffffffu,ps[sl],o);
}
if (lane==0) {
#pragma unroll
for (int sl=0; sl<8; ++sl) red[warp*8+sl]=ps[sl];
}
CTA_SYNC();
if (tid<8) {
float tsum=0.f;
for (int w=0; w<NW; ++w) tsum+=red[w*8+tid];
red[NW*8+tid]=tsum;
}
CTA_SYNC();
float acc[8];
#pragma unroll
for (int i=0; i<8; ++i) acc[i]=0.f;
#pragma unroll
for (int sl=0; sl<8; ++sl)
if (qv[sl]>=0) {
const float r=p.topk_w[tk*8+sl]*rsqrtf(red[NW*8+sl]*(1.f / HD)+1e-8f);
"""
CU_shared_91=(
CUDA_TPL_103 +
r"""red_v4(acc+16*tig+8*c+t4,o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,
o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
} else {
const bool odd=tig&1;
#pragma unroll
for (int t=0; t<8; t+=2) {
const float a0=o[mt][t][2*hf]*f,a1=o[mt][t][2*hf+1]*f;
const float b0=o[mt][t+1][2*hf]*f,b1=o[mt][t+1][2*hf+1]*f;
const float s0=odd ? a0 : b0,s1=odd ? a1 : b1;
const float r0=__shfl_xor_sync(0xffffffffu,s0,1),r1=__shfl_xor_sync(0xffffffffu,s1,1);
red_v4(acc+8*(t+(odd ? 1 : 0))+4*(tig>>1),odd ? r0 : a0,odd ? r1 : a1,odd ? b0 : r0,odd ? b1 : r1);
}
}
"""
)
CU_shared_92=(WGS_part34 + r"""d[k]=reinterpret_cast<uint4*>(p.xA+(size_t)S.jrow[j]*HD)+((((tid>>5)*ntt+(r>>3))*32+(tid&31))*8+(r&7));
""")
CU_quad_max_93=r"""__device__ __forceinline__ float quad_max(float v) {
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
return v;
}
__device__ __forceinline__ float quad_sum(float v) {
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
return v;
}
__device__ __forceinline__ float oct_sum(float v) {
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
v+=__shfl_xor_sync(0xffffffffu,v,4);
return v;
}
__device__ __forceinline__ int cl_rank(const Params&p) {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return (int)r;
}
"""
CU_glue_launch_94=r"""      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);
}
}
}
template<typename F>void glue_launch(GlueArgs a,F fn,cudaStream_t stream) {
cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
cudaLaunchAttribute attrs[2]{};
attrs[0].id=cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim={8,1,1};
attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attrs;cfg.numAttrs=2;
auto e=cudaLaunchKernelEx(&cfg,fn,a);
if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
"""
CU_shared_95=r"""}
mbar_fence_init();
}
}
if (threadIdx.x<32) {
int run=0;
int incl_l=0,n_l=0,seq_l=0;
for (int b0=0; b0<p.B; b0+=32) {
const int b=b0+(int)threadIdx.x;
int n=0;
if (b<p.B) {
const int seq=__ldg(p.seq_lens+b);
const int lo=p.window ? max(0,seq+1-p.window) : 0;
n=seq+L-lo;
seq_l=seq;
}
int incl=n;
#pragma unroll
for (int o=1; o<32; o <<= 1) {
const int t=__shfl_up_sync(0xffffffffu,incl,o);
if ((int)threadIdx.x>=o) incl+=t;
}
if (b<p.B) S.cum[b+1]=run+incl;
run+=__shfl_sync(0xffffffffu,incl,31);
incl_l=incl;
n_l=n;
}
if (threadIdx.x==0) S.cum[0]=0;
if (fpart&&p.B>32) {
__syncwarp();
if (threadIdx.x==0) {
"""
CU_shared_96=r"""const int b0=__ffs(mi)-1;
const int seqb=__shfl_sync(FULL,seq_l,b0),exb=__shfl_sync(FULL,excl,b0),inb=__shfl_sync(FULL,incl_l,b0);
const int lob=p.window ? max(0,seqb+1-p.window) : 0;
const int s0=max(csf,exb)-exb+lob,s1=min(cef,inb)-exb+lob;
const int cend=min(min(s1,seqb),s0+Cfg<L,FLAT>::STAGES*TILE);
if (cend>s0) {
const long long e0=(long long)b0*p.max_pages+(s0>>p.lp);
const long long e1=(long long)b0*p.max_pages+((cend-1)>>p.lp);
const long long l0=e0>>5,l1=e1>>5;
if (l0+lane_f<=l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table+((l0+lane_f)<<5)));
}
}
}
}
__syncthreads();
"""
CU_shared_97=r"""uint32_t qa8[2][4];
if constexpr (!QDIR) {
const uint8_t*qs=(hk ? S.v : S.k)+(STAGES-1)*STAGE_BYTES;
const int r0=16*wsub+g,r1=r0+8;
const uint8_t*q0=WS ? S.kvq+((r0>>3)*16+hk*8+(r0&7))*128 : qs+r0*128;
const uint8_t*q1=WS ? S.kvq+((r1>>3)*16+hk*8+(r1&7))*128 : qs+r1*128;
#pragma unroll
for (int ks=0; ks<2; ++ks) {
#pragma unroll
for (int hf=0; hf<2; ++hf) {
const int dofs=(32*ks+16*hf+4*tig)*2;
const uint2 lo=*reinterpret_cast<const uint2*>(q0+dofs);
const uint2 hi=*reinterpret_cast<const uint2*>(q1+dofs);
qa8[ks][2*hf]=pack_e4m3x4(lo.x,lo.y);
qa8[ks][2*hf+1]=pack_e4m3x4(hi.x,hi.y);
}
}
"""
CU_mma_bf16_16816_98=(
r"""__device__ __forceinline__ void mma_bf16_16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
""" +
CUDA_TPL_39 +
r"""__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a,uint32_t b) {
__nv_bfloat162 x=*reinterpret_cast<__nv_bfloat162*>(&a);
__nv_bfloat162 y=*reinterpret_cast<__nv_bfloat162*>(&b);
__nv_bfloat162 z=__hmul2(x,y);
return*reinterpret_cast<uint32_t*>(&z);
}
"""
)
CU_shared_99=r"""const uint32_t s=rg.stage;
if (i % kPS==0) mbar_wait(rg.bar+s*8,rg.par);
const uint32_t a=rg.base+s*WRing<kNS,kR,kPS>::kStageBytes+(i % kPS)*kStepBytes;
const uint4 w0=lds128(a+lane*16);
const uint32_t s0=lds8(a+512+2*lane),s08=lds8(a+512+2*lane+1);
compute_step_b(w0,s0,s08,xb[i&1],acc0);
if constexpr (kNS==2) {
const uint4 w1=lds128(a+WRing<kNS,kR,kPS>::kSlabBytesS+lane*16);
const uint32_t s1=lds8(a+WRing<kNS,kR,kPS>::kSlabBytesS+512+2*lane),s18=lds8(a+WRing<kNS,kR,kPS>::kSlabBytesS+512+2*lane+1);
compute_step_b(w1,s1,s18,xb[i&1],acc1);
}
if (i % kPS==kPS-1) {
const int p=i / kPS+kR;
"""
CU_shared_100=r"""const int pos=start+x*TILE+r;
const uint32_t so=r*ROWB+((ch ^ (r&7))<<4);
if (pos<cache_end) {
if (p.off32) {
const uint32_t off=((((uint32_t)pg[k]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+ch*16);
cp_async16(kb+so,p.k_cache+off,16);
cp_async16(vb+so,p.v_cache+off,16);
} else
{
const int64_t off=(((int64_t)pg[k]<<p.lp)+(pos&(p.P-1)))*p.row_bytes+pair*128+ch*16;
cp_async16(kb+so,p.k_cache+off,16);
cp_async16(vb+so,p.v_cache+off,16);
}
} else if (pos>=end) {
cp_async16_zero(kb+so,p.k_cache);
cp_async16_zero(vb+so,p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);
"""
CU_shared_101=(WGS_part20)
CU_shared_102=(WGS_part31)
CU_ws_issue_103=r"""asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
for (int i=0; i<n; ++i) { ring_issue<false>(p,S,v0+i,ring+i*UNIT_BYTES,S.bars+i); S.uslot[i]=v0+i; }
S.preissued=n>0 ? n : 0;
}
}
#if OKC_WS
static_assert(!OKC_WS||!OKC_WSBL||OKC_WSBLK<=OKC_WSNR,"OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params&p,Smem&S,int q,int nA,int a0,int b0,unsigned char*ring);
template<bool PB>
__device__ void skinny_ring_ws(const Params& p,Smem&S,int v0,int v1,unsigned char*ring,uint64_t*bars,int&seq) {
"""
CU_shared_104=r"""const int bytes=(int)(w1-w0)*4;
mbar_expect_tx(&S.pbar[slot],bytes);
bulk_load(&S.pidx[slot][0],p.page_table+w0,bytes,&S.pbar[slot]);
}
};
if constexpr (TMAPG_ON) {
for (int x=0; x<PD; ++x) fetch_pages(x);
}
auto load_pages_t=[&](int x,int*dst) {
const int slot=(pgb+x) % PS;
mbar_wait_full(&S.pbar[slot],((pgb+x) / PS)&1);
const int fp=(start+x*TILE)>>p.lp;
const int dl=(int)(((long long)b*p.max_pages+fp)&3);
#pragma unroll
for (int k=0; k<PK; ++k) {
const int pos=start+x*TILE+r0+PR*k;
dst[k]=(pos<cache_end) ? S.pidx[slot][(pos>>p.lp)-fp+dl] : 0;
}
};
"""
CU_cluster_finish_105=r"""template<int L,typename SM>
__device__ __forceinline__ void cluster_finish(const Params&p,SM&S,const int b,const int pair,
const int n_keys,const int chunk) {
constexpr int NT=Cfg<L,false>::NT;
constexpr int STAGES=Cfg<L,false>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
const int tid=threadIdx.x;
const int CS=p.cs,rank=cl_rank(p);
const int RPC=fdiv_i(L*16,CS);
const int pairs=p.Hkv>>1;
const int bp=b*pairs+pair;
float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;
float*RB=PL+1024;
float*RL=RB+RPC*64;
constexpr int REGION=L*16*64+1024;
"""
CU_shared_107=r"""for (int e=tid; e<RPC*16; e+=NT) {
const int off=(row0+(e>>4))*64+(e&15)*4;
const bool lrow=(e&15)==0;
float4 a=make_float4(0.f,0.f,0.f,0.f);
float la=0.f;
#pragma unroll 1
for (int q0=0; q0<CS; q0+=4) {
float4 v[4];
float lv[4];
#pragma unroll
for (int u=0; u<4; ++u) {
v[u]=cl_ld4(p,PB,q0+u,off,REGION);
lv[u]=lrow ? cl_ld1(p,PL,q0+u,row0+(e>>4),REGION) : 0.f;
}
#pragma unroll
for (int u=0; u<4; ++u) { a.x+=v[u].x; a.y+=v[u].y; a.z+=v[u].z; a.w+=v[u].w; la+=lv[u]; }
}
*reinterpret_cast<float4*>(&RB[e*4])=a;
if (lrow) RL[e>>4]=la;
}
"""
CU_cluster_stage_gate_108=r"""}
}
template<int L,typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params&p,SM&S,const int b,const int pair) {
constexpr int NT=Cfg<L,false>::NT;
constexpr int STAGES=Cfg<L,false>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
const int RPC=fdiv_i(L*16,p.cs),row0=cl_rank(p)*RPC;
for (int e=threadIdx.x; e<RPC*8; e+=NT) {
const int rl=e>>3,ch=e&7;
const int row=row0+rl,j=row>>4,hh=row&15;
cp_async16(smem_u32(&S.gst[rl*64+ch*8]),
p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+ch*8,16);
}
}
"""
CU_shared_109=(
r"""if(a.rows<1||a.rows>16) throw std::runtime_error("graft b1: rows must be 1..16");
""" +
CUDA_TPL_64 +
r"""if(write_router) {
if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,true,true>,s);
else glue_launch(a,glue_cluster_boundary<4,32,false,false,true,false>,s);
} else {
if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,false,true>,s);
else glue_launch(a,glue_cluster_boundary<4,32,false,false,false,false>,s);
}
}
"""
)
CU_bf16x8_to_f32_110=r"""}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v,float*f) {
f[0]=__uint_as_float(v.x<<16); f[1]=__uint_as_float(v.x&0xffff0000u);
f[2]=__uint_as_float(v.y<<16); f[3]=__uint_as_float(v.y&0xffff0000u);
f[4]=__uint_as_float(v.z<<16); f[5]=__uint_as_float(v.z&0xffff0000u);
f[6]=__uint_as_float(v.w<<16); f[7]=__uint_as_float(v.w&0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo,float hi) {
__nv_bfloat162 b=__floats2bfloat162_rn(lo,hi);
return*reinterpret_cast<uint32_t*>(&b);
}
"""
CU_shared_111=r"""const uint32_t ov=((pa[kk][0]+PB)|(pa[kk][1]+PB)|(pa[kk][2]+PB)|(pa[kk][3]+PB))&0x80808080u;
if (!__any_sync(0xffffffffu,ov!=0u)) break;
{
float hlo=fmaxf(fmaxf(fmaxf(sv[0],sv[1]),fmaxf(sv[4],sv[5])),fmaxf(fmaxf(sv[8],sv[9]),fmaxf(sv[12],sv[13])));
float hhi=fmaxf(fmaxf(fmaxf(sv[2],sv[3]),fmaxf(sv[6],sv[7])),fmaxf(fmaxf(sv[10],sv[11]),fmaxf(sv[14],sv[15])));
hlo=quad_max(hlo)*ssc;
hhi=quad_max(hhi)*ssc;
const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);
const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
"""
CU_shared_112=r"""cfg.stream=stream;
cudaLaunchAttribute attr[2];
int na=0;
if (cl) {
attr[na].id=cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=cs;
attr[na].val.clusterDim.y=1;
attr[na].val.clusterDim.z=1;
++na;
}
if (pdl) {
attr[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed=1;
++na;
}
cfg.attrs=attr;
cfg.numAttrs=na;
cudaLaunchKernelEx(&cfg,kern,q);
} else {
kern<<<grid,p.flat ? Cfg<L,true>::NTX : Cfg<L,false>::NTX,sm,stream>>>(q);
}
"""
CU_shared_113=r"""const int e=self_route ? rt.gexp[gi] : __ldg(grp_expert+gi);
const int N=min(kWideN,(self_route ? rt.gcnt[gi] : __ldg(grp_count+gi))-ng*kWideN);
if constexpr (kR2) {
if (tid<kWideN) s_pairs[tid]=self_route ? (int)rt.pairs[rt.gstart[gi]+ng*kWideN+min(tid,N-1)]
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+ng*kWideN+min(tid,N-1));
} else {
if (tid<kWideN) s_pairs[tid]=self_route ? (int)rt.pairs[gi*kRoutePairs+ng*kWideN+min(tid,N-1)]
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+ng*kWideN+min(tid,N-1));
}
__syncthreads();
"""
CU_rt_publish_114=r"""template<int T,typename RT>
__device__ __forceinline__ void rt_publish(const RT&rt,uint32_t*__restrict__ dst) {
const uint32_t*s=reinterpret_cast<const uint32_t*>(&rt);
constexpr int W=(int)(sizeof(RT) / 4);
for (int i=threadIdx.x; i<W; i+=T) dst[i]=s[i];
}
template<int T,typename RT>
__device__ __forceinline__ void rt_fetch(RT&rt,const uint32_t*__restrict__ src) {
uint32_t*d=reinterpret_cast<uint32_t*>(&rt);
constexpr int W=(int)(sizeof(RT) / 4);
for (int i=threadIdx.x; i<W; i+=T) d[i]=src[i];
"""
CU_shared_115=r"""__device__ __forceinline__ __nv_bfloat16*qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
__nv_bfloat16 kvst[L*4*64];
__nv_bfloat16 gst[L*4*64];
uint8_t kn[L*ROWB];
uint8_t vn[L*ROWB];
float cs[L*32];
float sn[L*32];
float ifreq[32];
float scl[4];
long long cloc[L];
int flag;
int sense;
int cum[F ? MAXB+1 : 1];
int seg[F ? MAXSEG : 1][3];
int nseg;
int fcs,fce;
int pseg[F ? MAXSEG : 1][3];
int pnseg,pchunk;
int dq[F ? 16 : 1][4];
uint64_t dqf[F ? 16 : 1];
uint64_t dqe[F ? 16 : 1];
};
"""
CU_shared_116=r"""for (;;) {
if (tid==0) s_unit=(first_unit&&(int)blockIdx.x<n_units) ? (int)blockIdx.x : (int)gridDim.x+atomicAdd(unit_ctr,1);
__syncthreads();
const int u=s_unit;
first_unit=false;
if (u>=n_units) {
if (u==max(n_units,(int)gridDim.x)+(int)gridDim.x-1) {
*unit_ctr=0;
if constexpr (!kK1) unit_ctr[1]=0;
}
break;
}
const int gi=__popc(__ballot_sync(0xffffffffu,(lane+1<n_groups)&&(s_ustart[lane+1]<=u)));
const int rem=u-s_ustart[gi];
const int nng=s_nng[gi];
const int j=rem / nng,ng=rem-j*nng;
"""
CU_wgs_gather_117=(WGS_part33 + r"""__device__ void wgs_gather(const Params&p,Smem&S) {
""")
CU_shared_118=r"""if (old+mine==n_keys) {
p.ws_cnt[((ep&1) ? 8192 : 12288)+bp]=0;
p.ws_cnt[24576+bp]=ep+1;
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
if (v>=n_keys) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid==0) {
atomicAdd(p.ws_cnt+bp,end-start);
int v;
SPIN_T0;
for (int spin=0;; ++spin) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt+bp) : "memory");
if (v>=n_keys) break;
SPIN_CHECK;
"""
CU_shared_119=(
r"""}
}
if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
""" +
CUDA_TPL_32 +
r"""if (warp>=NW+1) {
const int ew=warp-(NW+1);
if (COMP) {
float*cr=corr+ew*CSZ;
for (int i=lane; i<TOKS*CP; i+=32) cr[i]=0.f;
mbar_wait_sleep(pbar,0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      int pe = 1;
for (int st=0; st<nstt; ++st) {
const int slot=st % NSTAGE;
"""
)
CU_setup_120=(
CU_reuse_setup_16
 + r"""s_slots=nb*sms;
"""
)
CU_shared_121=(
CU_reuse_shared_29
 + r"""{*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16); }
}
if (L==8) fence_proxy_async();
}
return lo<hi;
};
"""
)
CU_shared_122=(
CU_reuse_shared_29
 + r"""*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);
}
if (L==8) fence_proxy_async();
}
return lo<hi;
};
"""
)
CU_glue_cluster_boundar_123=r"""template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
__global__ __launch_bounds__(128) void glue_cluster_boundary(GlueArgs a) {
constexpr int logical_threads=NW*32;
constexpr int per_cta=logical_threads/8;
constexpr int N=8192/logical_threads;
constexpr int repeats=N/V;
cg::cluster_group cluster=cg::this_cluster();
int rank=cluster.block_rank(),tid=threadIdx.x;
int logical=rank*per_cta+(tid%per_cta);
int row=blockIdx.x/8;
bool active=tid<per_cta;
"""
CU_shared_124=r"""cp_async4(smem_u32(&S.sense),p.ws_cnt+24576+bp);
else if (tidL>=16&&tidL<16+L) {
const int jj=tidL-16;
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])),"l"(p.cache_loc+b*L+jj));
}
cp_commit();
if (split==0&&(FLAT||!M_CL)) {
tfor<L*16,NT>(tidL,[&](int e) {
const __nv_bfloat16*gp=p.qkv+(ix_t)(b*L+(e>>4))*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+(e&15))*64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
});
}
cp_wait<IDXF ? 1 : 0>();
"""
CU_shared_125=r"""const int st=x % STAGES;
#pragma unroll
for (int k=0; k<TILE / RPP; ++k) {
const int r=crow0+RPP*k;
const int pos=start+x*TILE+r;
if (pos>=seq&&pos<end) {
const int sw=((cchunk ^ (r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);
*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);
}
}
}
if (L==8) fence_proxy_async();
}
"""
CU_fin_nc1_126=r"""__device__ __forceinline__ void fin_nc1(const Params&p,const int b,const int pair,const int bp,const float vscale,
const int dry) {
const int tid=threadIdx.x;
constexpr int PASSES=L*16 / (NT / 8);
constexpr int GP=PASSES>=2 ? 2 : 1;
const int part=tid&7;
#pragma unroll 1
for (int p0=0; p0<PASSES; p0+=GP) {
float4 xa[GP],xb[GP];
float lc[GP];
uint4 graw[GP];
#pragma unroll
for (int u=0; u<GP; ++u) {
const int rr=(p0+u)*(NT / 8)+(tid>>3);
const int j=rr>>4,hh=rr&15;
"""
CU_shared_127=r"""const okc::Tensor&grp_expert,const okc::Tensor&grp_count,const okc::Tensor&grp_pairs,
const okc::Tensor&n_groups,const okc::Tensor&ctr,int grid,int self_route,
const okc::Tensor&topk_ids,const okc::Tensor&local_start,int local_count) {
auto stream=okc::current_stream();
constexpr int kSmem=kW2Ring+kW2WRing+kW2Pad;
constexpr int kSmemRoute=kSmem+(int)sizeof(typename std::conditional<kR2,RoutingB,Routing>::type);
static bool attr_set=false;
if (!attr_set) {
"""
CU_shared_128=r"""CTA_SYNC();
if (tid==0) {
int*bc=p.ctr+4+(S.gen&1);
__threadfence();
const int old=atomicAdd(bc,1);
if (old==(int)gridDim.x-1) atomicAdd(p.ctr+3,1);
while (ld_acquire(bc)<(int)gridDim.x) __nanosleep(64);
}
CTA_SYNC();
DBG(4);
{
const int G=gridDim.x,i0=blockIdx.x*NT+tid;
if (i0<2) p.ctr[i0]=0;
for (int i=i0; i<JMAX; i+=G*NT) p.doneA[i]=0;
#if OKC_WGS
for (int i=i0; i<JMAX; i+=G*NT) p.xready[i]=0;
for (int i=i0; i<JMAX*16; i+=G*NT) p.doneAs[i]=0;
#endif
}
"""
CU___launch_bounds___129=r"""}
template<int L,bool FLAT,int MODE=0>
__global__ void __launch_bounds__(Cfg<L,FLAT>::NTX,Cfg<L,FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
constexpr int NT=Cfg<L,FLAT>::NT;
constexpr int STAGES=Cfg<L,FLAT>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
extern __shared__ __align__(1024) uint8_t smem_raw[];
Smem<L,FLAT>&S=*reinterpret_cast<Smem<L,FLAT>*>(smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u));
const int pair=blockIdx.z;
"""
CU_shared_130=r"""const int Mb=PK ? M : TOKR;
const uint32_t XU=(uint32_t)Mb*128u;
const uint32_t XBYr=UPS*XU;
float*red=reinterpret_cast<float*>(gbase);
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int cta=blockIdx.x / CL,crank=CL>1 ? (int)(blockIdx.x % CL) : 0;
const int tst=K / (UPS*64);
const int gs0=(crank*tst) / CL;
const int nst=((crank+1)*tst) / CL-gs0;
const uint8_t*wsrc=Ws+(size_t)cta*WBY;
const size_t wstride=(size_t)(gridDim.x / CL)*WBY;
"""
CU_shared_131=(
r"""TORCH_CHECK(e==cudaSuccess,"okc_moe_wide2 carveout attribute: ",cudaGetErrorString(e));
attr_set=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);
cfg.blockDim=dim3(kW2Threads);
cfg.dynamicSmemBytes=self_route ? kSmemRoute : kSmem;
"""
 + CU_reuse_shared_68
)
CU_shared_132=(
CUDA_TPL_09 +
r"""int*__restrict__ unit_ctr,int wait_entry,int self_route,
const int*__restrict__ topk_ids,int numel,const int*__restrict__ local_start_p,int local_count,
const uint8_t*__restrict__ wbase2,const float*__restrict__ gs_eff2,void*__restrict__ out2,
"""
)
CU_shared_133=(
r"""for (int i=tid; i<NOUT; i+=NT) {
float v=0.f;
const int r=i / (G*128),rem=i-r*(G*128);
if constexpr (WRS) {
#pragma unroll
for (int w=0; w<NWR; ++w) v+=part[r*NWR+w][rem];
} else {
#pragma unroll
for (int w=0; w<NWARP; ++w) v+=part[w][i];
}
""" +
CUDA_TPL_52 +
r"""}
}
"""
)
CU_shared_134=r"""if constexpr (STSM_ON) {
stsm_x4(smem_u32(vtb)+vst_off+2048*u,prmt(r0,r1,vsel0),prmt(r0,r1,vsel1),prmt(r2,r3,vsel0),
prmt(r2,r3,vsel1));
} else {
#pragma unroll
for (int g2=0; g2<2; ++g2) {
const uint32_t R0=g2 ? r2 : r0,R1=g2 ? r3 : r1;
const uint32_t w0=prmt(R0,R1,vsel0),w1=prmt(R0,R1,vsel1);
*reinterpret_cast<uint32_t*>(vtb+vt_off0+1024*(2*u+g2))=w0;
*reinterpret_cast<uint32_t*>(vtb+vt_off1+1024*(2*u+g2))=w1;
}
}
}
"""
CU_shared_135=(WGS_part26)
CU_shared_136=r"""}
if constexpr (IDXF) {
cp_wait<STAGES-1>();
csync<WS,NT>();
}
if (p.rope) {
tfor<L*32,NT>(tidL,[&](int e) {
const int j=e>>5,i=e&31;
const float ang=(float)(seq+j)*S.ifreq[i];
float sv,cv;
const float kq=rintf(ang*0.15915493667125702f);
float rr=fmaf(-kq,6.25f,ang);
rr=fmaf(-kq,0.03318530693650246f,rr);
rr=fmaf(-kq,2.430837753308879e-10f,rr);
__sincosf(rr,&sv,&cv);
S.cs[e]=cv;
S.sn[e]=sv;
});
}
csync<WS,NT>();
"""
CU_shared_137=(
CU_reuse_shared_31
 + r"""if (d<U) issue(d,d);
if constexpr (DXE<D) {
#pragma unroll
for (int d=0; d<DXE; ++d)
if (d<U) issue_x(d,d);
}
"""
)
CU_shared_138=r"""#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<cooperative_groups.h>
#include<tvm/ffi/container/tensor.h>
#include<tvm/ffi/extra/c_env_api.h>
#include<stdexcept>
#include<stdint.h>
namespace cg=cooperative_groups;
using BF=__nv_bfloat16;
using TV=tvm::ffi::TensorView;
struct GlueArgs {
const BF*branch,*post,*pre;
const float*part,*stream,*alpha,*beta;
BF*out;
float*next,*router;
int rows;
"""
CU_cluster_multi_139=r"""template<int L,typename SM>
__device__ __noinline__ bool cluster_multi(const Params&p,SM&S,const int CS,const int rank,const int RPC,
const int row0,const int bp,float*RB,float*RL) {
constexpr int NT=Cfg<L,false>::NT;
const int tid=threadIdx.x;
bool fin=true;
const int clu=fdiv_i(blockIdx.x,CS);
const int copy=clu-fdiv_i(clu,p.nc)*p.nc;
for (int e=tid; e<RPC*16; e+=NT) {
const int row=row0+(e>>4);
"""
CU_shared_140=(
r"""wgmma_wait<0>();
float*odw=&o[0][0][0];
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(odw[e]);
#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
""" +
CUDA_TPL_37 +
r"""rchk=false;
}
}
}
}
#undef EXQ
"""
)
CU___launch_bounds___142=(
r"""#define SK2_DIAG 0
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
"""
 + CU_reuse___launch_bounds___39
)
CU_shared_143=r"""acc[0]+=r*a.x; acc[1]+=r*a.y; acc[2]+=r*a.z; acc[3]+=r*a.w;
acc[4]+=r*b.x; acc[5]+=r*b.y; acc[6]+=r*b.z; acc[7]+=r*b.w;
}
uint4 o;
uint32_t*ow=reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int i=0; i<4; ++i) {
__nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);
ow[i]=*reinterpret_cast<uint32_t*>(&v);
}
*reinterpret_cast<uint4*>(p.out+(size_t)tk*HD+tid*8)=o;
CTA_SYNC();
}
}
"""
CU_segment_144=r"""}
if (L==8) fence_proxy_async();
}
return lo<hi;
}
template<int L,bool FLAT,int ROLE,int MODE=0>
__device__ __forceinline__ bool segment(const Params&p,Smem<L,FLAT>&S,const int b_,const int pair_,const bool first,
const int start_,const int end_,const int seq_,const int n_keys_,
const int copy_,const int chunk_,const int tb_=0,const int seq_real_=0,
const bool skip_init_=false) {
"""
CU_shared_145=(
CUDA_TPL_17 +
r""""+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
"""
)
CU_shared_146=r"""if constexpr (L==1) {
uint32_t qa[4][2];
{
const uint8_t*qs=WS ? S.kvq+hk*8*128 : (hk ? S.v : S.k)+(STAGES-1)*STAGE_BYTES;
const uint4 l0=*reinterpret_cast<const uint4*>(qs+g*128+32*tig);
const uint4 l1=*reinterpret_cast<const uint4*>(qs+g*128+32*tig+16);
qa[0][0]=l0.x; qa[0][1]=l0.y; qa[1][0]=l0.z; qa[1][1]=l0.w;
qa[2][0]=l1.x; qa[2][1]=l1.y; qa[3][0]=l1.z; qa[3][1]=l1.w;
}
"""
CU_shared_147=r"""if (p.pf_chunk&&threadIdx.x==0) {
const uint8_t*src=p.pf+(size_t)(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*p.pf_chunk;
for (unsigned o=0; o<p.pf_chunk; o+=32768u) {
const unsigned n=min(32768u,p.pf_chunk-o);
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src+o),"r"(n) : "memory");
}
}
if (!FLAT) {
const int split=blockIdx.x,b=blockIdx.y;
"""
CU_rms8_148=(
r"""__device__ __forceinline__ void rms8(float*x,float eps) {
"""
 + CU_reuse_shared_27
 + r"""}
"""
)
CU_okc_set_pdl_149=(r"""#endif
size_t xa=(size_t)OKC_NS*okc::UNIT_BYTES+(OKC_SKT>8 ? (size_t)okc::NW*8*okc::X1P*2 : 0);
size_t xb=(size_t)okc::NSF*okc::UNIT_BYTES+2*(size_t)okc::FT_T*okc::XP_FT*2;
return base+(xa>xb ? xa : xb);
""" + WGS_part81)
CU_shared_150=(
r"""if constexpr (kPairs==1) {
const int n=tid>>5,c=tid&31,r=c&15,h=c>>4;
const int ln=(r&7)*4+(n>>1),rg_=(r>>3)*2+(n&1);
float gate=red[2*h][ln][rg_]+red[2*h+1][ln][rg_];
float up=red[4+2*h][ln][rg_]+red[5+2*h][ln][rg_];
""" +
CUDA_TPL_83
)
CU_shared_151=r"""template<int L,bool F>
struct Smem {
uint8_t k[Cfg<L,F>::STAGES*STAGE_BYTES];
uint8_t v[Cfg<L,F>::STAGES*STAGE_BYTES];
uint64_t mbar[8];
uint64_t pbar[4];
int pgc;
int dbgn;
int vidx;
alignas(128) int pidx[4][80];
uint64_t full[8];
uint64_t empty[8];
uint64_t vtf[2];
uint64_t vte[2];
uint64_t qdone;
int claim[2];
int nxt[4][2];
int idx[2*Cfg<L,F>::STAGES*TILE];
"""
CU_shared_152=r"""#pragma unroll
for (int r=0; r<RW; ++r) {
const int mhr=MH_RING ? mh[d][r] : mh0[r];
const unsigned base4=((unsigned)__shfl_sync(0xffffffffu,mhr,0)&0xFFu)*0x01010101u;
#pragma unroll
for (int p=0; p<P; ++p) {
#pragma unroll
for (int q=0; q<4; ++q) {
const uint4 lw=pc[d][r][p][q>>1];
const unsigned lo0=(q&1) ? lw.z : lw.x;
const unsigned lo1=(q&1) ? lw.w : lw.y;
"""
CU_shared_153=r"""#pragma unroll
for (int ks=0; ks<2; ++ks)
#pragma unroll
for (int hf=0; hf<2; ++hf) {
const int kb=32*ks+16*hf+4*tig;
*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r0*64+(((kb>>4) ^ ((r0>>1)&3))<<4)+(kb&15))=
qa8[ks][2*hf];
*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r1*64+(((kb>>4) ^ ((r1>>1)&3))<<4)+(kb&15))=
qa8[ks][2*hf+1];
}
fence_proxy_async();
}
"""
CU_wgs_range_154=r"""}
__device__ __forceinline__ void wgs_range(const Smem&S,int nj,int pb,int c,int G,int&g0,int&g1) {
const uint32_t tot=pb ? S.wtotB : S.wtot;
g0=wgs_stage_at(S,nj,pb,tot*(uint32_t)c / (uint32_t)G);
g1=c==G-1 ? (nj<<(9-pb)) : wgs_stage_at(S,nj,pb,tot*(uint32_t)(c+1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params&p,Smem&S) {
"""
CU_shared_156=r"""cudaFuncSetAttribute(kn1[1],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(kn1[3],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
for (int m=1; m<4; m+=2) {
cudaFuncSetAttribute(ksp[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(ksp1[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
}
"""
CU_shared_158=r"""if (!interior) {
#pragma unroll
for (int hf=0; hf<2; ++hf) {
const int pj=seq+2*wsub+hf;
const int vlo=p.window ? max(start,pj-p.window+1) : start;
const int vhi=min(end-1,pj);
#pragma unroll
for (int nt=0; nt<8; ++nt)
#pragma unroll
for (int e=0; e<2; ++e) {
const int pos=t0+8*nt+2*tig+e;
if (pos<vlo||pos>vhi) s[4*nt+2*hf+e]=-INFINITY;
}
}
}
"""
CU_e4m3x2_to_f16x2_159=r"""}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
unsigned short s=(unsigned short)v; uint32_t d;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s)); return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo,float hi) {
uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi),"f"(lo)); return d;
}
"""
CU_shared_160=r"""float o[MT][8][4];
#pragma unroll
for (int mt=0; mt<MT; ++mt)
#pragma unroll
for (int t=0; t<8; ++t)
#pragma unroll
for (int e=0; e<4; ++e) o[mt][t][e]=0.f;
float m_r[NROW],l_r[NROW];
#pragma unroll
for (int r=0; r<NROW; ++r) { m_r[r]=-INFINITY; l_r[r]=0.f; }
const int lo_all=(L==1||!p.window) ? start : max(start,seq+(L-1)-p.window+1);
"""
CU_shared_161=r"""const int nseg=S.nseg;
auto run_segments=[&](auto role) {
constexpr int R=decltype(role)::value;
int tb=0;
#pragma unroll 1
for (int k=0; k<nseg; ++k) {
const int b=S.seg[k][0];
const int seq=__ldg(p.seq_lens+b);
const int lo=p.window ? max(0,seq+1-p.window) : 0;
const int n_keys=seq+L-lo;
const int s0=S.seg[k][1]+lo,s1=S.seg[k][2]+lo;
"""
CU_shared_162=r"""if (trace&&tid==0) tr[15]=gtime();
if ((dgv&32)&&dbg!=nullptr&&tid==0) {
unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
dbg[8192+3*cta]=smid; dbg[8192+3*cta+1]=t_start; dbg[8192+3*cta+2]=gtime();
}
}
template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,bool COMP,bool HL,int NACC,int CL,typename OutT,
"""
CU_shared_164=r"""float*od=&o[0][0][0];
if constexpr (LSYNCN) {
if (kk==0) {
fence_proxy_async();
wgsync(wgi);
}
}
if (kk==0) {
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int e=0; e<4; ++e) asm volatile("" : "+r"(pa[kk][e]));
wgmma_fence();
"""
CU_smem_u32_165=(
r"""float scale_base,eps;
};
""" +
CUDA_TPL_38 +
r"""__device__ __forceinline__ void cp_async_16(uint32_t dst,const void*src,int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst),"l"(src),"r"(bytes));
}
"""
)
CU_shared_166=r"""__threadfence();
__syncthreads();
if (tid==0) {
const int old=atomicAdd(p.ws_cnt+bp*CS+rank,1);
S.flag=(old==p.ncl-1);
}
__syncthreads();
fin=S.flag;
if (fin) {
__threadfence();
for (int e=tid; e<RPC*16; e+=NT) {
const int row=row0+(e>>4);
constexpr int NCM=4;
float4 v[NCM];
#pragma unroll
for (int c=0; c<NCM; ++c)
"""
CU_shared_167=(
r"""constexpr int XBY=UPS*TOKR*128;
""" +
CUDA_TPL_110 +
r"""  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024+(size_t)NSTAGE*SST+16*NSTAGE+32+(size_t)NESC*((TOKS*CP+3)&~3)*4+
"""
)
CU_shared_168=r"""const uint16_t*__restrict__ qkv;
const int*__restrict__ seq_lens;
const int64_t*__restrict__ cache_loc;
const int*__restrict__ table;
uint8_t*__restrict__ kc;
uint8_t*__restrict__ vc;
const float*__restrict__ k_scale;
const float*__restrict__ v_scale;
const float*__restrict__ inv_freq;
uint16_t*__restrict__ out;
"""
CU_shared_169=(
r"""const float nlo=fmaxf(mlo,cr[0]),nhi=fmaxf(mhi,cr[1]);
"""
 + CU_reuse_shared_40
)
CU_shared_170=r"""// okc_gate_fb at prepare and by the proof; expected 0 in every normal call) and the bound: 2^20 polls.
__device__ int g_okc_gate_fb[4]={0,0,0,0};
constexpr unsigned kGateMaxPolls=1u<<20;
namespace {
constexpr int kStepBytes=576;
constexpr int kStepsPerSlab=64;
constexpr int kSlabBytes=kStepsPerSlab*kStepBytes;
"""
CU_shared_171=r"""#if OKC_MFIN&&(OKC_MFP&4)
if (tid<8) {
if (S.pos[tk*8+tid]>=0) {
const int e=S.eid[tk*8+tid],tot=S.cnt[e];
const int target=64*(tot>SK_T ? (tot+FT_T-1) / FT_T : 1);
const int*cp=p.mfl+MF_CE+S.gen*32+e;
for (int n=0; ld_acquire(cp)<target&&n<4000000; ++n) { if (OKC_MFS) __nanosleep(OKC_MFS); }
}
}
CTA_SYNC();
"""
CU_shared_172=(WGS_part56 + r"""dq4(q,r0,r1,r2,r3);
""")
CU_shared_173=(r"""  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
""" + WGS_part88)
CU_shared_174=(
r"""return;
}
const int nS=S.njS*RB_A-dyn_pool(S.njS*RB_A,gridDim.x);
""" +
CUDA_TPL_95 +
r"""unsigned char*ring=reinterpret_cast<unsigned char*>(S.xbuf_ptr);
const int n=min(OKC_EARLYN,v1-v0);
"""
)
CU_shared_175=(
CUDA_TPL_05 +
r"""wg_fence();
wgmma_bn<TOK>(acc,af[0],af[1],af[2],af[3],make_desc_sw128(st+j*32));
""" +
CUDA_TPL_100
)
CU_wgs_stage_at_176=(r"""}
S.wcp[nj]=(int)acc; S.wcpB[nj]=(int)accB;
S.wtot=acc; S.wtotB=accB;
}
""" + WGS_part62)
CU_smem_u32_177=(WGS_part15 + r"""#if OKC_PRMTSC
#define SCD(word,b) (__byte_perm((word),0u,0x4040u|((b)*0x0101u))*16u+0x5C005C00u)
#define SCDK(word,b,k16) (__byte_perm((word),0u,0x4040u|((b)*0x0101u))*(k16)+0x5C005C00u)
""")
CU_shared_178=r"""p.scale_log2=(float)scale_log2;
dim3 grid((unsigned)n_splits,flat ? 1u : (unsigned)B,(unsigned)(Hkv / 2));
p.pf=reinterpret_cast<const uint8_t*>(pf_ptr);
p.pf_chunk=pf_ptr ? (unsigned)((pf_bytes / ((int64_t)grid.x*grid.y*grid.z))&~15ll) : 0u;
cudaStream_t stream=at::cuda::getCurrentCUDAStream();
"""
CU_shared_179=r"""int64_t pmax,int64_t base4,int M,int N,int K,int64_t dg,unsigned long long*dbg,
const uint8_t*wsr=nullptr,float*outr=nullptr,float*part=nullptr,int*rcnt=nullptr) {
constexpr int NW=NWR*WSK;
constexpr int R=NWR*NT*8;
constexpr int UPS=WSK*UPW;
constexpr int TU=COMP ? 768 : (HL ? 2048 : 1024);
"""
CU_cp_async_commit_180=r"""__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N>__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cp_async_wait_dyn(int n) {
switch (n) {
"""
CU_shared_181=r"""p.table=table.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<uint16_t*>(out.data_ptr());
"""
CU_shared_182=r"""uint32_t b0[8],b1[8];
load_v_frags(V,32*wsub+16*ks,hk,g,tig,b0,b1);
const uint32_t a0=pack_h2(s[2*ks][0],s[2*ks][1]);
const uint32_t a2=pack_h2(s[2*ks+1][0],s[2*ks+1][1]);
#pragma unroll
for (int t=0; t<8; ++t) mma_f16(o[0][t],a0,0u,a2,0u,b0[t],b1[t]);
}
}
if constexpr (WS) {
__syncwarp();
"""
CU_flat_finalize_183=r"""template<int L,bool WS,int NT>
__device__ __forceinline__ void flat_finalize(const Params&p,const int*sense_s) {
const int tid=threadIdx.x;
pdl_wait();
const int G=gridDim.x*gridDim.y*gridDim.z;
const int c=blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z);
int*cnt=p.ws_cnt+30000;
"""
CU_shared_185=r"""} else
{
const int part=tid&7;
for (int rr=tid>>3; rr<L*16; rr+=NT / 8) {
const int j=rr>>4,hh=rr&15;
float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float lsum=0.f;
const uint4 graw=*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);
"""
CU_shared_186=r"""const int g=lane>>2,tig=lane&3;
const int split=first ? 0 : 1;
const int pairs=p.Hkv>>1;
const int bp=b*pairs+pair;
const int ntiles=ONE ? 1 : (end-start+TILE-1) / TILE;
if constexpr (WS) {
constexpr int NP=Cfg<L,FLAT>::NP;
constexpr int PR=NP / 8;
constexpr int PK=TILE / PR;
"""
CU_shared_187=r"""int occ_k=occ_c;
KernFn plain=kn[1];
if (kern==kn1[3]) { occ_k=occ_c1; plain=kn1[1]; }
if (kern==ksp[3]) { occ_k=occ_sp; plain=ksp[1]; }
if (kern==ksp1[3]) { occ_k=occ_sp1; plain=ksp1[1]; }
if ((long long)grid.x*grid.y*grid.z>(long long)occ_k*nsm) {
q.coop=0;
kern=plain;
}
}
"""
CU_shared_188=r"""if constexpr (ESCM) { if (ub==UMID) escape_correction(); }
#pragma unroll
for (int i=0; i<PER; ++i) {
const int u=ub+i;
const int d=i % D,dx=i % DXE;
if ((U % PER==0)||u<U) {
compute(d,dx);
if (u+D<U) issue(d,u+D);
if constexpr (DXE<D) { if (u+DXE<U) issue_x(dx,u+DXE); }
}
}
"""
CU_shared_190=r"""const int hi2=min(end-1,seq-1);
const int a=(lo_all-start+TILE-1) / TILE;
const int z=hi2-(TILE-1)-start;
const int bz=z>=0 ? z / TILE :-1;
r_lo=__shfl_sync(0xffffffffu,bz>=a ? (uint32_t)a : 0x7fffffffu,0);
r_span=__shfl_sync(0xffffffffu,bz>=a ? (uint32_t)(bz-a) : 0u,0);
}
"""
CU_shared_191=r"""constexpr int kPS=(kPairs==1) ? 4 : 2;
constexpr int kNS=kPairs;
constexpr uint32_t kRingWarpBytes=kR*kNS*kPS*kStepBytes;
extern __shared__ __align__(128) uint8_t ring_smem[];
__shared__ __align__(8) uint64_t s_bar[kThreads / 32][kR];
__shared__ float red[8*kPairs][32][4];
"""
CU_shared_192=(
CUDA_TPL_96 +
r"""if (n<N) reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n]*kKDim+128*j+32*cw+16*wg+row]=__float2bfloat16(acc[nb][r]*gse);
}
"""
)
CU_shared_193=r"""one=true;
const uint32_t kst=smem_u32(S.k),vst=smem_u32(S.v);
const uint32_t col=(uint32_t)(pair*128+cchunk*16);
const int cend=min(end,seq);
#pragma unroll
for (int k=0; k<TILE / RPP; ++k) {
const int r=crow0+RPP*k;
const uint32_t so=r*ROWB+((cchunk ^ (r&7))<<4);
"""
CU_shared_194=r"""v0+=pr.x;
v1+=pr.y;
}
if (tok<m) {
const unsigned lo=(unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(v0));
const unsigned hi=(unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(v1));
*reinterpret_cast<unsigned*>(out+(size_t)tok*n+16*rb0+2*q)=lo|(hi<<16);
}
}
"""
CU_shared_196=r"""const uint32_t vt_off0=128*vw+((vwq ^ (vw&3))<<4)+4*vq+64*vr0;
const uint32_t vt_off1=128*vw+((vwq ^ (vw&3))<<4)+4*vq+64*(1-vr0);
const int vkey_t=16*vwq+8*((lane>>3)&1)+(lane&7);
const uint32_t vld_off0=vkey_t*ROWB+(((4*hk+0+((lane>>3)>>1)) ^ (lane&7))<<4);
"""
CU_shared_197=r"""}
}
return;
}
#pragma unroll 1
for (int c0=0; c0<p.nc; c0+=4) {
float4 xa[4],xb[4];
float lc[4];
#pragma unroll
for (int u=0; u<4; ++u) {
const int c=c0+u;
xa[u]=make_float4(0.f,0.f,0.f,0.f);
xb[u]=make_float4(0.f,0.f,0.f,0.f);
lc[u]=0.f;
if (act&&c<p.nc) {
"""
CU_shared_198=r"""if (threadIdx.x==0&&!fpart) {
int b=0,n=0;
while (S.cum[b+1]<=cs) ++b;
for (; b<p.B&&S.cum[b]<ce&&n<MAXSEG; ++b) {
S.seg[n][0]=b;
S.seg[n][1]=max(cs,S.cum[b])-S.cum[b];
S.seg[n][2]=min(ce,S.cum[b+1])-S.cum[b];
++n;
}
S.nseg=n;
}
if (!fpart) __syncthreads();
"""
CU_shared_199=r"""p.ld_qkv=(int)qkv.size(-1);
p.row_bytes=(int)(Hkv*64);
TORCH_CHECK((p.row_bytes&(p.row_bytes-1))==0,"Hkv * 64 must be a power of two");
p.lrb=0;
while ((1<<p.lrb)<p.row_bytes) ++p.lrb;
p.off32=(k_cache.numel()<(1LL<<32)&&v_cache.numel()<(1LL<<32)) ? 1 : 0;
"""
CU_shared_200=r"""#define UNI(x) __shfl_sync(0xffffffffu,(x),0)
const int b=UNI(b_),pair=UNI(pair_),start=UNI(start_),end=UNI(end_),seq=UNI(seq_);
const int n_keys=UNI(n_keys_),copy=UNI(copy_),chunk=UNI(chunk_),tb=UNI(tb_);
#undef UNI
constexpr bool ONE=!FLAT&&(MODE&4)!=0;
"""
CU_shared_201=r"""const uint32_t qlo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.q8s)+hk*4096)>>4)|0x10000u,0);
const uint32_t klo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.k)+hk*64)>>4)|0x10000u,0);
const uint64_t qdesc0=((uint64_t)((512>>4)|(2u<<30))<<32)|qlo0;
"""
CU_shared_202=r"""static bool init=false;
const int sm_f=(int)sizeof(Smem<L,true>)+1024,sm_n=(int)sizeof(Smem<L,false>)+1024;
const int sm=p.flat ? sm_f : sm_n;
static int occ_c=0,occ_f=0,nsm=0;
static int occ_c1=0,occ_sp=0,occ_sp1=0;
typedef void (*KernFn)(const Params);
"""
CU_shared_203=(
r"""static_assert(!(ESCF&&ESCM),"one escape placement");
""" +
CUDA_TPL_85 +
r"""__shared__ __align__(16) float part[NWARP][RW*MT*16];
"""
)
CU_shared_204=CUDA_shared5
CU_shared_205=r"""const uint32_t xw[8]={xs.x[0].x,xs.x[0].y,xs.x[0].z,xs.x[0].w,xs.x[1].x,xs.x[1].y,xs.x[1].z,xs.x[1].w};
const uint32_t sg=b*0x00100010u+0x70007000u;
const uint32_t sg8=b8*0x00100010u+0x70007000u;
#pragma unroll
for (int j=0; j<4; ++j) {
uint32_t a[4];
"""
CU_shared_206=r"""if constexpr (kPairs==1) {
red[warp][lane][0]=acc0[0];
red[warp][lane][1]=acc0[1];
red[warp][lane][2]=acc0[2];
red[warp][lane][3]=acc0[3];
} else {
#pragma unroll
for (int r=0; r<4; ++r) { red[warp][lane][r]=acc0[r]; red[8+warp][lane][r]=acc1[r]; }
}
"""
CU_okc_gate_fb_impl_207=r"""}
}
void okc_gate_fb_impl(int64_t*dst,int64_t reset) {
int h[4]={0,0,0,0};
cudaMemcpyFromSymbol(h,g_okc_gate_fb,sizeof(h));
for (int i=0; i<4; ++i) dst[i]=h[i];
if (reset) { const int z[4]={0,0,0,0}; cudaMemcpyToSymbol(g_okc_gate_fb,z,sizeof(z)); }
}
"""
CU_shared_208=r"""rank=(other>0&&other-1<c) ? 1 : 0;
}
S.vidx=v ?-1 : (int)(smid*2+rank);
}
__syncthreads();
if (S.vidx>=0) {
vc=S.vidx;
const int64_t sp=vc>>1,r=vc&1;
cs=(int)(T*(2048*sp+r*p.w0) / (1024LL*G));
ce=(int)(T*(2048*sp+(r ? 2048 : p.w0)) / (1024LL*G));
}
}
"""
CU_shared_209=r"""}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,
const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,
CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
"""
CU_shared_210=r"""if (do_red) {
#pragma unroll
for (int r=0; r<NROW; ++r) {
const int mt=r>>1,hf=r&1;
const int j=(L==1) ? 0 : 2*(wsub+mt)+hf;
const int hh=hk*8+g;
const float lsum=quad_sum(l_r[r]);
const float f=(m_r[r]==-INFINITY) ? 0.f : ex2(fminf(m_r[r],126.f));
"""
CU_shared_211=r"""const int seq_ld=__ldg(p.seq_lens+b);
constexpr bool SPEC=(MODE&8)!=0;
int seq=SPEC ? p.max_pages-L : seq_ld;
for (;;) {
const int lo=p.window ? max(0,seq+1-p.window) : 0;
const int n_keys=seq+L-lo;
int chunk=fdiv_i(n_keys+p.n_splits-1,p.n_splits);
"""
CU_ldsm_x4_t_213=(
r"""__device__ __forceinline__ void ldsm_x4_t(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3) {
""" +
CUDA_TPL_92 +
r""": "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
}
"""
)
CU_shared_214=r"""const uint32_t kl=klo0+(uint32_t)(st*(STAGE_BYTES>>4));
const uint64_t kd=((uint64_t)((1024>>4)|(1u<<30))<<32)|kl;
const uint64_t kd2=((uint64_t)((1024>>4)|(1u<<30))<<32)|(kl+2u);
const uint64_t qd2=((uint64_t)((512>>4)|(2u<<30))<<32)|(qlo0+2u);
"""
CU_shared_215=r"""wgmma_wait<1>();
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
float*od0=&o[0][0][0];
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(od0[e]);
#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
}
"""
CU_shared_216=r"""if (lane==0) {
if (p<kPieces) rg.issue(s,cur.sp0+p*(kPS*kStepBytes),cur.sp1+p*(kPS*kStepBytes));
else {
const uint8_t*q0; const uint8_t*q1;
if (nxt_w(q0,q1)) rg.issue(s,q0+(p-kPieces)*(kPS*kStepBytes),q1+(p-kPieces)*(kPS*kStepBytes));
}
}
"""
CU_shared_217=r"""S.gen=gen;
S.ssp=(gen&1) ? p.ss1 : p.ss;
}
#if SKDYN
for (int i=tid; i<JMAX; i+=NT) S.dync[i]=0;
#endif
route(p,S);
#if OKC_WGS&&OKC_WGSPR
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT+32) : "memory");
#endif
DBG(1);
"""
CU_shared_218=r"""y[0]+=xa.x; y[1]+=xa.y; y[2]+=xa.z; y[3]+=xa.w;
y[4]+=xb.x; y[5]+=xb.y; y[6]+=xb.z; y[7]+=xb.w;
lsum+=lc;
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
"""
CU_shared_219=r"""auto vmap=[&](int v) -> int {
int lo_b=0,hi_b=p.B-1;
while (lo_b<hi_b) {
const int mid=(lo_b+hi_b+1)>>1;
if (S.cum[mid]+mid*SEGK<=v) lo_b=mid; else hi_b=mid-1;
}
return min(v-lo_b*SEGK,S.cum[lo_b+1]);
};
cs=vmap(cs);
ce=vmap(ce);
}
"""
CU_shared_220=r"""mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,1));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,2));
mx0*=scale2; mx1*=scale2;
"""
CU_shared_221=(
r"""cfg.dynamicSmemBytes=kSmem;
"""
 + CU_reuse_shared_68
)
CU_shared_222=r"""glb<V>(a.pre+col,pre+r*V);
    if constexpr(POST) glb<V>(a.post+col,post+r*V);
if constexpr(SLICED) {
if(col>=1024) {
#pragma unroll
for(int j=0;j<V;j++) {
int k=r*V+j;
ns[k]=gf(alpha[k],s[k],gm(beta[k],gm(0.f,post[k])));
}
"""
CU_shared_223=r"""graw[u]=*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);
}
#pragma unroll
for (int u=0; u<GP; ++u) {
const int rr=(p0+u)*(NT / 8)+(tid>>3);
const int j=rr>>4,hh=rr&15;
"""
CU_pdl_wait_224=r"""__device__ __forceinline__ void pdl_wait() {
asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
"""
CU_shared_225=r"""}
}
#pragma unroll
for (int u=0; u<4; ++u) {
const int c=c0+u;
if (act&&c<p.nc) {
y[0]+=xa[u].x; y[1]+=xa[u].y; y[2]+=xa[u].z; y[3]+=xa[u].w;
y[4]+=xb[u].x; y[5]+=xb[u].y; y[6]+=xb[u].z; y[7]+=xb[u].w;
lsum+=lc[u];
"""
CU_shared_226=r"""const uint32_t kb=smem_u32(S.k+st*STAGE_BYTES),vb=smem_u32(S.v+st*STAGE_BYTES);
if (pfast&&start+x*TILE+TILE<=cache_end) {
#pragma unroll
for (int k=0; k<PK; ++k) {
const uint32_t off=((uint32_t)pg[k]<<p.lrb)+pcol;
"""
CU_shared_227=r"""const int nch=k>>10;
const int rb0=(int)blockIdx.x*R;
const int rbw=rb0+(WRS ? (warp / NWR) : 0);
const int pos0=(WRS ? (warp % NWR) : warp)*L;
const int slab0=pos0>>4,q0=pos0&15;
const uint4*gp[RW];
#pragma unroll
"""
CU_wgs_xproducer_228=(WGS_part30)
CU_shared_229=r"""return true;
}
}
if constexpr (ROLE!=1) {
const int prow=tid>>1,phalf=tid&1;
const int*pt_row=p.page_table+(ix_t)b*p.max_pages;
const int part=tid&7;
const int cchunk=tid&7,crow0=tid>>3;
constexpr int RPP=NT / 8;
"""
CU_shared_230=(
r"""wgmma_wait<0>();
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(od[e]);
""" +
CUDA_TPL_101
)
CU_shared_231=(
CUDA_TPL_34 +
r"""float h[V];
#pragma unroll
for(int j=0;j<V;j++) h[j]=gm(gm(ns[r*V+j],r2),pre[r*V+j]);
if(active) {
gsb<V>(a.out+row*8192+col,h);
"""
)
CU_shared_232=r"""const __nv_bfloat16*xp[G];
bool xok[G];
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok=8*j+g;
xok[j]=(DIAG!=3)&&(CLAMP||(tok<m));
xp[j]=x+(size_t)(CLAMP ? ((tok<m) ? tok : (m-1)) : tok)*k+pos0*64+8*t4;
}
"""
CU_shared_233=(WGS_part5)
CU_shared_234=r"""#define TORCH_CHECK(cond,...) do { if (!(cond)) { std::ostringstream _okc_os; _okc_os<<"okc check failed (" #cond "): "; okc::append(_okc_os,__VA_ARGS__); throw std::runtime_error(_okc_os.str()); } } while (0)
"""
CU_shared_235=r"""if (p.coop) {
if constexpr (Cfg<L,FLAT>::WS) {
if (threadIdx.x<Cfg<L,FLAT>::NT) flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);
} else {
flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);
}
}
}
return;
}
"""
CU_shared_236=r"""const bool chk=PCHK&&!first;
float mlo=-INFINITY,mhi=-INFINITY;
if (!chk) {
#pragma unroll
for (int nt=0; nt<8; ++nt) {
mlo=fmaxf(mlo,fmaxf(s[4*nt],s[4*nt+1]));
mhi=fmaxf(mhi,fmaxf(s[4*nt+2],s[4*nt+3]));
}
}
"""
CU_shared_237=r"""#pragma unroll
for (int r=0; r<RW; ++r)
#pragma unroll
for (int j=0; j<G; ++j)
*reinterpret_cast<float4*>(&part[warp][((r*G+j)*32+lane)*4])=
make_float4(acc[r][j][0],acc[r][j][1],acc[r][j][2],acc[r][j][3]);
"""
CU_shared_239=r"""uint64_t vdesc_c=desc_sw64(smem_u32(S.kvq+hk*4608));
const uint64_t vdesc_x=vdesc_c ^ desc_sw64(smem_u32(S.kvq+(2+hk)*4608));
const int i_new=seq>start ? (seq-start) / TILE : 0;
uint32_t i_lo=0,i_span=0;
"""
CU_shared_240=(
r"""float*acc0,float*acc1,int lane) {
""" +
CUDA_TPL_13
)
CU_shared_241=r"""#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<type_traits>
#include<cuda_fp16.h>
#include<cuda_bf16.h>
#include<cuda_fp8.h>
#include<cuda.h>
#include<stdint.h>
namespace {
"""
CU_shared_242=r"""#include<cuda_bf16.h>
#include<type_traits>
#include<cuda_runtime.h>
#include<stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
"""
CU_shared_243=r"""const bool M_CL=!FLAT&&((MODE&3)==0 ? p.cs>1 : (MODE&3)==2);
const bool M_COOP=(MODE&3)==0 ? p.coop!=0 : (MODE&3)==3;
constexpr int NT=Cfg<L,FLAT>::NT;
constexpr int STAGES=Cfg<L,FLAT>::STAGES;
"""
CU_shared_244=(WGS_part36)
CU_shared_245=r"""#define SK2_WAIT(bar,par) mbar_wait_sleep((bar),(par))
// stream serialization and issue the first N weight stages before griddepcontrol.wait (set by sk2_set_pdl)
static int g_sk2_pdl=0;
"""
CU_shared_246=r"""const int*ptr=p.page_table+(ix_t)b*p.max_pages;
const int cache_end=min(end,seq);
int pg[PK];
static_assert(PR % 8==0,"PFAST: the swizzle chunk is the same for all of a thread's rows");
"""
CU_shared_247=r"""constexpr int kKSplit=4;
constexpr int kStepsPerWarp=kStepsPerSlab / kKSplit;
constexpr int kThreads=256;
constexpr int kKDim=4096;
constexpr int kWideN=32;
constexpr int kSmallMaxN=8;
"""
CU_shared_248=r"""{
static_assert(HD==NT*8,"8 columns per thread");
float*red=reinterpret_cast<float*>(xbuf);
const int lane=tid&31,warp=WARP_IDX(tid);
for (int tk=blockIdx.x; tk<p.M; tk+=gridDim.x) {
"""
CU_shared_249=r"""#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<cuda_fp16.h>
#include<cstdint>
#include<cmath>
#include<vector>
"""
CU_shared_250=r"""return {(int64_t)a.numRegs,(int64_t)a.localSizeBytes,(int64_t)a.sharedSizeBytes,(int64_t)a.maxThreadsPerBlock,
(int64_t)smem,(int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
"""
CU_shared_251=r"""} else {
const int n=tid>>5,r=tid&31,hs=r>>4,rr=r&15;
const int ln=(rr&7)*4+(n>>1),rg_=(rr>>3)*2+(n&1);
float y=0.f;
#pragma unroll
for (int w=0; w<8; ++w) y+=red[hs*8+w][ln][rg_];
"""
CU_shared_252=r"""#pragma unroll
for(int r=0;r<repeats;r++) {
int col=logical*V+r*logical_threads*V;
glf<V>(a.stream+row*8192+col,s+r*V);
glf<V>(a.alpha+col,alpha+r*V);
glf<V>(a.beta+col,beta+r*V);
"""
CU_shared_253=r"""atomicAdd(cnt,1);
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
if (v>=G) break;
SPIN_CHECK;
__nanosleep(64);
}
"""
CU_cl_sync_254=r"""__device__ __forceinline__ void cl_sync(const Params&p,int phase) {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
"""
CU_shared_255=r"""// the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
if (UPW==1&&uu==0) {
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
"""
CU_shared_256=r"""}
#pragma unroll
for (int c=0; c<8; ++c) {
y[0]+=xa[c].x; y[1]+=xa[c].y; y[2]+=xa[c].z; y[3]+=xa[c].w;
y[4]+=xb[c].x; y[5]+=xb[c].y; y[6]+=xb[c].z; y[7]+=xb[c].w;
lsum+=lc[c];
"""
CU_shared_257=r"""#pragma unroll
for (int j=0; j<NACC / 4; ++j)
__stcg(wsp+j*NT+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
}
__threadfence();
named_bar(1,NT);
if (tid==0) {
"""
CU_shared_258=r"""} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
if (v>=G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
"""
CU_shared_259=r"""extern __shared__ __align__(1024) unsigned char smem_raw[];
const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem_raw);
const uint32_t sbase=(sraw+1023u)&~1023u;
"""
CU_shared_260=r"""p.qkv_stride=(int)qkv.stride(0);
p.table_stride=(int)table.stride(0);
p.row_bytes=(int)(Hkv*64);
p.page_shift=(int)page_shift;
p.window=(int)window;
p.rope=(int)rope;
"""
CU_shared_263=r"""{
float*other=(S.gen&1) ? p.ss : p.ss1;
for (int i=blockIdx.x*NT+tid; i<EMAX; i+=gridDim.x*NT) other[i]=0.f;
if (blockIdx.x==0&&tid==0) p.ctr[4+((S.gen+1)&1)]=0;
}
"""
CU_shared_264=r"""rg.base=smem_u32(ring_smem)+warp*kRingWarpBytes;
rg.bar=smem_u32(&s_bar[warp][0]);
rg.stage=0;
rg.par=0;
rg.pol=policy_evict_first();
if (lane==0) {
#pragma unroll
"""
CU_wgs_seg_265=(r"""}
}
template<bool PB,int NTT>
""" + WGS_part51)
CU_shared_266=r"""(const uint8_t*)w.data_ptr(),gs_eff.data_ptr<float>(),(const uint16_t*)xin.data_ptr(),
(void*)out.data_ptr(),grp_expert.data_ptr<int>(),grp_count.data_ptr<int>(),
"""
CU_shared_267=r"""int qv[8];
#pragma unroll
for (int sl=0; sl<8; ++sl) qv[sl]=S.pos[tk*8+sl];
float ps[8];
#pragma unroll
for (int sl=0; sl<8; ++sl) {
ps[sl]=0.f;
if (qv[sl]>=0) {
"""
CU_shared_268=r"""const okc::Tensor&grp_expert,const okc::Tensor&grp_count,const okc::Tensor&grp_pairs,
const okc::Tensor&n_groups,const okc::Tensor&ctr,int grid,int wait_entry,
"""
CU_shared_269=r"""const int vwq=warp&3,vq=lane&3,vw=lane>>2;
const uint32_t vsel0=(vw>=4) ? 0x7531u : 0x6420u,vsel1=(vw>=4) ? 0x6420u : 0x7531u;
const int vr0=(vw>=4) ? 1 : 0;
"""
CU_sum_copies_272=r"""__device__ __forceinline__ void sum_copies(const Params&p,const int bp,const int j,const int hh,const int part,
const bool act,float (&y)[8],float&lsum) {
"""
CU___launch_bounds___273=r"""__global__ void __launch_bounds__(32*NWARP,MINB)
rsp_kernel(const uint4*__restrict__ wp,const int*__restrict__ meta,const __nv_bfloat16*__restrict__ x,
"""
CU_wgs_prefix_274=r"""__device__ __forceinline__ void wgs_prefix(Smem&S,int nj) {
uint32_t acc=0,accB=0;
for (int j=0; j<nj; ++j) {
S.wcp[j]=(int)acc; S.wcpB[j]=(int)accB;
"""
CU_shared_275=r"""attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr; cfg.numAttrs=2;
"""
CU_shared_276=r"""auto fetch_pages=[&](int x) {
if (q==0&&x<ntiles) {
const int slot=(pgb+x) % PS;
const long long e0=(long long)b*p.max_pages+((start+x*TILE)>>p.lp);
"""
CU_shared_277=r"""float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int c=0; c<NCM; ++c) {
if (c<p.nc) {
a.x+=v[c].x; a.y+=v[c].y; a.z+=v[c].z; a.w+=v[c].w;
"""
CU_shared_278=r"""static bool attr_done=false;
if (!attr_done) {
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);
attr_done=true;
}
"""
CU_shared_279=r"""if (q==0) {
for (int st=0; st<PS; ++st) mbar_init_n(&S.pbar[st],1);
mbar_fence_init();
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
"""
CU_wgs_cta_of_280=(WGS_part65)
CU_shared_281=r"""bf16x8_to_f32(vraw,x);
#pragma unroll
for (int i=0; i<8; ++i) x[i]*=rv;
const uint2 vq=pack_e4m3x8(x);
*reinterpret_cast<uint2*>(p.vc+goff)=vq;
"""
CU_shared_282=r"""if (++st_c==STAGES) { st_c=0; ph_c ^= 1u; }
vtb_c=reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
vdesc_c ^= vdesc_x;
}
"""
CU_shared_283=r"""const uint32_t sw=js<2 ? scg.x : scg.y,sb=(uint32_t)(js&1)*2u;
const uint32_t sgp=__byte_perm(sw,0u,0x4040u|sb|((sb+1u)<<8))*k16c+0x5C005C00u;
"""
CU_shared_284=r"""#pragma unroll
for (int k=0; k<PK; ++k) {
const int pos=start+x*TILE+r0+PR*k;
dst[k]=(x<ntiles&&pos<cache_end) ? __ldg(ptr+(pos>>p.lp)) : 0;
}
"""
CU_shared_285=r"""{
float*od=&o[0][0][0];
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
}
"""
CU_shared_286=r"""static constexpr int CREGS=((BASEREGS*NTX-PREGS*NP) / (NT>0 ? NT : 1)) / 8*8>248
? 248 : ((BASEREGS*NTX-PREGS*NP) / (NT>0 ? NT : 1)) / 8*8;
"""
CU_shared_287=r"""if (!dry) {
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
"""
CU_shared_288=r"""float*oz=&o[0][0][0];
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(oz[e]);
#pragma unroll
for (int e=0; e<4; ++e) reg_fence(lacc[e]);
"""
CU_shared_289=(WGS_part28)
CU_shared_290=(WGS_part44)
CU_shared_291=r"""#pragma unroll
for (int i=0; i<4; ++i) {
const float x0=x[2*i],x1=x[2*i+1];
x[2*i]=x0*cn[i]-x1*sn[i];
x[2*i+1]=x0*sn[i]+x1*cn[i];
}
}
"""
CU_shared_292=r"""const long long kmax=p.window ? std::min<long long>((long long)p.window+L-1,(long long)p.max_pages*p.P)
: (long long)p.max_pages*p.P;
"""
CU_shared_293=r"""int cs,ce;
if constexpr (fpart) {
cs=S.fcs;
ce=S.fce;
} else {
cs=(int)((int64_t)cpart*T / G);
ce=(int)((int64_t)(cpart+1)*T / G);
}
"""
CU_shared_294=r"""const int*tab=p.table+(size_t)b*p.table_stride;
const int e0=klo>>ps;
const int nent=ncached>0 ? (((klo+ncached-1)>>ps)-e0+1) : 0;
"""
CU_shared_295=r"""if (cl||pdl) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=grid;
cfg.blockDim=dim3(p.flat ? Cfg<L,true>::NTX : Cfg<L,false>::NTX,1,1);
"""
CU_shared_296=r"""const int klo=wlo+r*per;
const int khi=min(klo+per,nb);
const int cnt=max(khi-klo,0);
const int ncached=max(min(khi,seq)-klo,0);
"""
CU_shared_297=r"""*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
"""
CU_shared_298=(WGS_part89)
CU_shared_299=r"""(const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
"""
CU_shared_300=r"""if (trace&&warp==0&&lane==0) tr[16+3*st+2]=gtime();
}
if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""
CU_shared_301=r"""const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)qv[sl]*HD)+tid*2;
const float4 a=__ldcg(src),b=__ldcg(src+1);
"""
CU_shared_302=r"""const float4 xa=__ldcg(reinterpret_cast<const float4*>(acc));
const float4 xb=__ldcg(reinterpret_cast<const float4*>(acc)+1);
"""
CU_shared_303=r"""attr[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed=1;
++na;
"""
CU_shared_304=r"""const int stj=lane&7,stm=lane>>3;
const uint32_t vst_off=1024*(stm>>1)+128*stj+64*((stm&1) ^ (stj>>2))+((vwq ^ (stj&3))<<4);
"""
CU_wgs_flush_305=(r"""}
}
template<bool PB>
""" + WGS_part43)
CU_shared_306=r"""int tidL=tid,partL=part;
constexpr int QPASS=L*16 / RPP;
const bool has_new=end>seq;
constexpr int KPASS=(L*4+RPP-1) / RPP;
"""
CU_shared_307=r"""}
#pragma unroll
for (int k=0; k<STAGES-1; ++k) cp_commit();
}
if (!one) {
#pragma unroll
for (int k=0; k<STAGES-1; ++k) {
"""
CU_shared_308=r"""if (p.coop) flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);
}
}
} else {
run_segments(std::integral_constant<int,0>());
"""
CU_shared_309=r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
"""
CU_shared_310=r"""XStep xb[2];
load_x<kCoh>(xb[0],cur.xg,t);
load_x<kCoh>(xb[1],cur.xg+64,t);
#pragma unroll
for (int i=0; i<kSteps; ++i) {
"""
CU_shared_311=r"""}
}
*reinterpret_cast<float4*>(&RB[e*4])=a;
}
for (int e=tid; e<RPC; e+=NT) {
float a=0.f;
for (int c=0; c<p.nc; ++c) {
"""
CU_shared_312=r"""cp_async16_pred(kst+so,p.k_cache+off,cached ? 16 : 0,doit);
cp_async16_pred(vst+so,p.v_cache+off,cached ? 16 : 0,doit);
"""
CU_shared_313=r"""p.dbg=dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
p.cs=(int)cs; p.ncl=(int)ncl;
"""
CU_shared_314=r"""__shared__ int s_ustart2[OKC_MAX_GROUPS+1];
__shared__ int s_off[OKC_MAX_GROUPS];
__shared__ int s_cnt[OKC_MAX_GROUPS];
"""
r"""Muse Spark decode layer: one CUDA-graph-capturable kernel_fn.

Pipeline (one decode step, T = batch * q_len tokens)
-----------------------------------------------------
1.  qkv projection (cuBLAS, the bf16_proj kernel, or a Triton split-K GEMM --
    prepare() times the three and pins the winner per (T, matrix)).
2.  Attention: the muse_attention_decode entry's fused kernel (QK-norm,
    RoPE, FP8 cache write, split-KV FP8 attention, merge, per-head
    RMSNorm * sigmoid(gate)) for the shapes it supports; otherwise the glue's
    own QK-prep Triton kernel plus SGLang's FA3 (or a Triton split-KV
    attention fallback when SGLang is unavailable).
3.  o projection, then the first residual boundary (residual add, residual
    gate, pre-FFN norm) -- one-program-per-token kernels or parallel
    atomic-sum kernels, per T, timed in prepare().
4.  Pooler + router (bf16_proj's fused launch, its two separate launches, or
    the Triton split-K GEMM), routing (top-8 of biased sigmoid scores), and
    the pre-expert norm.
5.  Experts: the muse_moe_w4a16 entry's NVFP4 kernel (three compile-time
    builds by token count), or SGLang's Marlin NVFP4 path, whichever
    prepare() timed faster per T.
6.  Unpooler, then the second residual boundary (post-FFN norm, next layer's
    pre-attention norm).

Provenance: the attention, MoE and dense kernels are our own team's entries
on this challenge's component boards, copied (not imported). The CUDA sources
(ATT7_CUDA_SRC, MOE_CUDA_SRC, the bfp_* template strings) and the bfp_*
generators are kept verbatim -- they are the tuned, proven kernels. The glue
(boundaries, routing, tuning, launchers) is this file's own code.

Precision: BF16 weights stay BF16 (or bf16_proj's lossless 12-bit encoding
with exact escape correction); NVFP4 experts stay NVFP4; norms apply
(1 + w) formed in FP32 at use; FP8 queries / FP8 KV cache as SGLang;
softmax P in f16, or e4m3 where SGLang's FA3 rounds it to e4m3 too;
FP32 accumulation throughout; activations BF16 wherever SGLang keeps BF16.

Selection: prepare() times each backend per (token count, matrix) and the
expert kernels per token count, on the judge's own GPU with synthetic
activations (it reads only weights, never data), then fixes the choices;
untuned token counts take the next tuned bucket's.

OKC rules: one Python file; native CUDA only via
torch.utils.cpp_extension.load_inline; CUDA-graph capturable (no host syncs
in timed paths -- prepare() and the tuners sync, kernel_fn does not); fresh
inputs each call, no caching across calls (module-level caches hold only
compiled extensions and per-device scratch, never activations).
Safety: every scratch/workspace buffer is followed by sentinel words;
prepare() checks them after the tuner and the attention self-test.
"""
import os
import threading
import types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
HIDDEN=8192
D_EXPERT=4096
LOCAL_EXPERTS=32
N_EXPERTS=256
TOP_K=8
QKV_ROWS=2304
NUM_Q_HEADS=16
NUM_KV_HEADS=2
HEAD_DIM=64
Q_DIM=NUM_Q_HEADS*HEAD_DIM
ROPE_THETA=500000.0
ROUTER_MULT=0.1767766952966369
LOG2E=1.4426950408889634
_TUNE_LOG=False
FORCE_PBMAX=None
PDL=True
PDL_MAX_T=128
def _pdl(T):
 return PDL and T<=PDL_MAX_T
DEFAULT_MOE='agent'
TUNE_MARGIN=0.95
PIN_PICK={(1,'un'):'bfp',(8,'un'):'bfp',(8,'o'):'bfp',(32,'o'):'bfp',(32,'pr'):'bfp',(128,'qkv'):True,(256,'qkv'):True}
FORCE_GLUEV2=None
ATT7_CUDA_SRC=CU_shared_241 + r"""#define OKC_NP 128
#define OKC_WS 1
#define OKC_WS8 1
#define OKC_NP8 128
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1
#define OKC_XHALFPV 0
#define OKC_XNOWAIT 0
#define OKC_MRGDBG 0
#define OKC_MERGE2 1
#define OKC_MERGE3 1
#define OKC_IDXFIRST 1
#define OKC_MAGICDIV 1
#define OKC_SC1 1
#define OKC_QP16 1
#define OKC_ONENEW 1
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#define OKC_PINDIV 1
#define OKC_ONEPRED 1
#define OKC_LATETID 1
#define OKC_PGCONT 0
#define OKC_TMAPG8 0
#define OKC_ST8F 4
#define OKC_COOP 1
#define OKC_PVW 0
#define OKC_WGDEC 1
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1
#define OKC_PROF 0
#define OKC_PROFPV8 0
#define PV8ON (OKC_PV8&&(!OKC_PROF||OKC_PROFPV8)&&!OKC_PVW)
#define OKC_PV8FLAT 1
#define OKC_QSS 1
#define OKC_PV8SYNC 0
#define OKC_Q8RAW 1
#define OKC_FLATCOOP1C 0
#define OKC_RAWTHR 0
#define OKC_PCHK 1
#define OKC_TURN 0
#define OKC_CLSM 0
#define OKC_PDLKV 0
#define OKC_RARE 1
#define OKC_PCHKTEST 0
#define OKC_UNEV 0
#define OKC_W0L1 0
#define OKC_SEGK8 600
#define OKC_SEGK1 400
#define OKC_W0SPREAD 0
#define OKC_W0EARLY 1
#define OKC_W0FORCEBAD 0
#define OKC_W0BID 1
#define OKC_DBGON 0
#define OKC_BALPART 0
#define OKC_CONT 0
#define OKC_DYN 0
#define OKC_FINWARM 0
#define OKC_PVW1 1
#define OKC_NOXCH1 0    // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#define OKC_PVSPLIT 1
#define OKC_QKZ 0
#define OKC_INV2 1
#define OKC_OZF 1
#define OKC_XP_ARRALL 1
#define OKC_XP_NOMASK 0
#define OKC_IRANGE 0
#define OKC_PATCHNI 1
#define OKC_PARITY 1
#define OKC_SENSE2 0
#define OKC_UNRN 1
#define OKC_ADDRN 1
#define OKC_OFF32 1     // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#define OKC_UNR8 2
#define OKC_RED4 1      // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1
#define OKC_LATESYNCN 1
#define OKC_QKFIRST 1
#define OKC_FPART 1
#define OKC_EARLYBAR 1
#define OKC_PTPF 1
#define OKC_FPRO 0
#define OKC_COOPGUARD 1
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n=0
#define SPIN_CHECK do { if (OKC_COOPGUARD&&++_spin_n>(1u<<24)) spin_fail(); } while (0)
#define OKC_ST1F 3
#define OKC_STN 3
#define OKC_UWARP 1
#define OKC_INEW 0
#define OKC_ADDR 1
#define OKC_STSM 0
#define OKC_STSMPR 1
#define OKC_TCHUNK 1
#define OKC_EXPPOLY 0
#define OKC_EXH8 0
#define OKC_NOSYNC0 1
#define OKC_LAZYMAX 1
#define OKC_SENSE 0
#define OKC_WSPLIT 500
#define OKC_F2 0
#define OKC_S2 0
#define OKC_PTR 0
#define OKC_PTRD 2
#define OKC_XP_NOTR 0
#define OKC_XP_NOFENCE 0
#define OKC_XP_NOEXP 0
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template<int L,bool F>
struct Cfg {
static constexpr bool S2=(L==8)&&!F&&OKC_S2&&OKC_SM90&&PV8ON;
static constexpr bool F2=(L==8)&&F&&OKC_F2&&OKC_SM90&&PV8ON&&OKC_PV8FLAT&&OKC_QSS&&!OKC_CONT&&!OKC_PTR;
static constexpr int NT=(L==1) ? 128 : ((S2||F2) ? 512 : 256);
static constexpr bool WS=F&&OKC_SM90&&OKC_WS&&(L==1||OKC_WS8);
static constexpr int NP=WS ? ((L==1) ? OKC_NP : OKC_NP8) : 0;
static constexpr int NTX=NT+NP;
static constexpr int MINB=WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);   // CTAs per SM the registers must allow
// setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
static constexpr int BASEREGS=(65536 / (MINB*NTX)) / 8*8>255 ? 248 : (65536 / (MINB*NTX)) / 8*8;
static constexpr int PREGS=OKC_PREGS>0 ? OKC_PREGS : ((L==1&&NP<=128) ? 56 : 32);
""" + CU_shared_286 + r"""static constexpr int STAGES=F ? ((L==1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
""" + CU_shared_82 + r"""float*scratch;
int*bar;
int ld_qkv,row_bytes;
float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
int tma;
int coop;
int lp;
int lrb;
int off32;
int w0;
int resident;
unsigned ns_magic;
int unev;
int pdlf;
CUtensorMap tk,tv;
CUtensorMap tpt;
const uint8_t*pf;
unsigned pf_chunk;
""" + CU_smem_u32_58 + r"""#define OKC_TMA 0
""" + CU_mbar_fence_init_37 + CU_cp_async16_zero_6 + CU_ldsm_x4_t_213 + (r"""// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
""" + CUDA_common1) + CU_shared_145 + CUDA_shared7 + CU_reuse_shared_30 + CU_shared_145 + r""": "l"(da),"l"(db),"r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float*d,uint64_t da,uint64_t db) {
""" + CU_reuse_shared_30 + r""": "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
: "l"(da),"l"(db),"r"(0));
}
""" + CU_wgmma_m64n72k32_e4m3_44 + r"""__device__ __forceinline__ float sigm(float x) {
return __fdividef(1.f,1.f+__expf(-x));
}
""" + CU_pdl_wait_224 + r"""// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
""" + CU_tfor_47 + r"""__device__ __forceinline__ void red_v2(float*a,float x,float y) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a),"f"(x),"f"(y) : "memory");
}
""" + CU_quad_max_93 + CU_cl_sync_254 + r"""}
__device__ __forceinline__ void cl_done(const Params&p) {
""" + CU_cl_ld1_77 + CU_shared_151 + r"""alignas(1024) uint8_t kvq[(L==1) ? L*16*64*2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L,F>::S2||Cfg<L,F>::F2) ? 36864 : 18432) : 16384))];
alignas(1024) uint8_t q8s[(L==8&&PV8ON&&OKC_QSS&&(!F||OKC_PV8FLAT)) ? 8192 : 16];
""" + CU_shared_115 + r"""// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
""" + CU_cluster_multi_139 + r"""float*acc=p.ws_acc+((ix_t)(bp*p.nc+copy)*L*16+row)*64+(e&15)*4;
const float4 a=*reinterpret_cast<const float4*>(&RB[e*4]);
red_v4(acc,a.x,a.y,a.z,a.w);
}
for (int e=tid; e<RPC; e+=NT) red_f32(p.ws_l+(bp*p.nc+copy)*L*16+row0+e,RL[e]);
""" + CU_shared_166 + r"""if (c<p.nc) v[c]=__ldcg(reinterpret_cast<const float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4));
""" + CU_shared_277 + r"""*reinterpret_cast<float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4)=make_float4(0.f,0.f,0.f,0.f);
""" + CU_shared_311 + r"""float*lw=p.ws_l+(bp*p.nc+c)*L*16+row0+e;
a+=__ldcg(lw);
*lw=0.f;
}
RL[e]=a;
}
if (tid==0) p.ws_cnt[bp*CS+rank]=0;
__syncthreads();
}
return fin;
}
// global workspace, where the last cluster to arrive for this slice finalizes.
""" + CU_cluster_finish_105 + r"""{}
cl_sync(p,1);
{}
const int row0=rank*RPC;
if constexpr (L==1) {
const int TOT0=RPC*17*CS;
const int lcs=31-__clz(CS);
#pragma unroll 1
for (int rep2=(OKC_CLDBG==2 ? 0 : 1); rep2<2; ++rep2) {
int TOT=TOT0;
if (rep2==0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
{}
for (int k0=0; k0<(rep2==0 ? 2*NT : TOT); k0+=2*NT) {
""" + CU_shared_68 + r"""}
} else
{
constexpr int CSMAX=16;
""" + CU_shared_107 + r"""{}
}
{}
{}
cl_sync(p,2);
cl_done(p);
bool fin=true;
{}
if (p.ncl>1) {
fin=cluster_multi<L>(p,S,CS,rank,RPC,row0,bp,RB,RL);
}
if (fin) {
{}
{}
""" + CU_shared_42 + r"""{}
""" + CU_cluster_stage_gate_108 + r"""// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
template<int L>
""" + CU_sum_copies_272 + r"""if (OKC_SC1&&p.nc==1) {
if (act) {
float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
""" + CU_shared_302 + r"""const float lc=__ldcg(p.ws_l+(bp*L+j)*16+hh);
""" + CU_shared_218 + r"""if (part==0) p.ws_l[(bp*L+j)*16+hh]=0.f;
}
return;
}
if (OKC_SC8&&p.nc==8) {
if (act) {
float4 xa[8],xb[8];
float lc[8];
#pragma unroll
for (int c=0; c<8; ++c) {
const float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;
xa[c]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[c]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
lc[c]=__ldcg(p.ws_l+((bp*8+c)*L+j)*16+hh);
""" + CU_shared_256 + r"""float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;
""" + CU_shared_297 + r"""if (part==0) p.ws_l[((bp*8+c)*L+j)*16+hh]=0.f;
""" + CU_shared_197 + (
r"""const float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;
""" +
CUDA_TPL_19 +
r"""lc[u]=__ldcg(p.ws_l+((bp*p.nc+c)*L+j)*16+hh);
"""
) + CU_shared_225 + r"""float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;
""" + CU_shared_297 + r"""if (part==0) p.ws_l[((bp*p.nc+c)*L+j)*16+hh]=0.f;
}
}
}
}
// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
template<int L,int NT>
""" + CU_fin_nc1_126 + (
r"""const float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
""" +
CUDA_TPL_19 +
r"""lc[u]=__ldcg(p.ws_l+(bp*L+j)*16+hh);
"""
) + CU_shared_223 + r"""float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
""" + CU_shared_287 + r"""if (part==0) p.ws_l[(bp*L+j)*16+hh]=0.f;
""" + CU_ws_patch_ni_39 + r"""{*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16); }
""" + CU_segment_144 + r"""// derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
""" + CU_shared_200 + CU_shared_243 + r"""constexpr bool CONT=FLAT&&Cfg<L,FLAT>::WS&&OKC_CONT;
constexpr bool PTR=(L==8)&&FLAT&&Cfg<L,FLAT>::WS&&OKC_PTR&&PV8ON&&OKC_PV8FLAT&&OKC_QSS&&!OKC_CONT;
constexpr int IDX_SLOTS=2*STAGES;
constexpr bool WS=Cfg<L,FLAT>::WS;
const int tid=threadIdx.x,lane=tid&31,warp=OKC_UWARP ? __shfl_sync(0xffffffffu,tid>>5,0) : tid>>5;
""" + CU_shared_186 + r"""if (!CONT&&!skip_init_) {
if (ROLE==2&&tid==0) {
for (int st=0; st<STAGES; ++st) {
mbar_init_n(&S.full[st],NP);
mbar_init_n(&S.empty[st],Cfg<L,FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
}
{}
mbar_fence_init();
}
__syncthreads();
}
if constexpr (ROLE==1) {
const int q=tid-NT;
const int ch=q&7,r0=q>>3;
""" + CU_shared_246 + r"""const bool pfast=OKC_OFF32&&p.off32&&p.lp==0;
const uint32_t pcol=(uint32_t)(pair*128+ch*16);
const uint32_t pso=r0*ROWB+((ch ^ (r0&7))<<4);
constexpr bool TMAPG_ON=OKC_TMAPG&&(L==1||OKC_TMAPG8);
constexpr int PS=4,PD=3;
int pgb=0;
if constexpr (TMAPG_ON) {
{
""" + CU_shared_279 + r"""}
const long long pt_total=(long long)p.B*p.max_pages;
const long long pt_lim=(pt_total+3)&~3LL;
""" + CU_shared_276 + r"""const long long w0=e0&~3LL;
const long long w1=min(pt_lim,(e0+64+3)&~3LL);
""" + CU_shared_104 + r"""auto load_pages=[&](int x,int*dst) {
""" + CU_shared_284 + r"""};
if constexpr (!TMAPG_ON) load_pages(0,pg);
{}
auto ptr_transpose=[&](int y) {
{}
};
for (int x=0; x<ntiles; ++x) {
const int st=(tb+x) % STAGES;
int pgn[PK];
if constexpr (TMAPG_ON) {
fetch_pages(x+PD);
load_pages_t(x,pg);
} else {
load_pages(x+1,pgn);
}
if (tb+x>=STAGES) mbar_wait_full(&S.empty[st],(((tb+x) / STAGES)-1)&1);
""" + CU_shared_226 + r"""cp_async16(kb+pso+k*(PR*ROWB),p.k_cache+off,16);
cp_async16(vb+pso+k*(PR*ROWB),p.v_cache+off,16);
}
} else
#pragma unroll
for (int k=0; k<PK; ++k) {
const int r=r0+PR*k;
""" + CU_shared_100 + r"""{}
if constexpr (TMAPG_ON) {
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
} else {
#pragma unroll
for (int k=0; k<PK; ++k) pg[k]=pgn[k];
}
}
{}
{}
{
cp_wait<0>();
__syncthreads();
}
""" + CU_shared_229 + r"""auto issue_kv=[&](int x,bool with_new) {
""" + CU_shared_67 + (
r"""const uint32_t off=((((uint32_t)idxs[r]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+cchunk*16);
""" +
CUDA_TPL_88 +
r"""} else
{
const int64_t row=((int64_t)idxs[r]<<p.lp)+(pos&(p.P-1));
"""
) + CU_shared_73 + r"""auto ws_patch=[&](int i,int st) {   // the block's own new rows (positions >= seq) into tile i's stage
""" + CU_shared_121 + r"""auto ws_acquire=[&](int i,int st) {
mbar_wait_full(&S.full[st],((tb+i) / STAGES)&1);
""" + CU_shared_121 + r"""// ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
""" + CU_shared_306 + r"""constexpr bool QDIR=OKC_QDIRECT&&L==8&&!WS&&!Cfg<L,FLAT>::S2&&PV8ON&&OKC_QSS&&OKC_SM90&&OKC_Q8RAW&&
(!FLAT||OKC_PV8FLAT);
constexpr bool IDXF=OKC_IDXFIRST&&!WS&&!Cfg<L,FLAT>::S2&&!OKC_PDLKV;
{
if constexpr (!WS) {
#pragma unroll
for (int y=0; y<STAGES-1; ++y) issue_idx(y);
}
cp_commit();
if (OKC_LATETID&&!WS&&(MODE&8)) {
asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL=tidL&7;
}
pdl_wait();
pdl_launch_dependents();
""" + CU_shared_78 + r"""else if ((OKC_SENSE2||OKC_PARITY)&&!FLAT&&M_COOP&&tidL==10)
""" + CU_shared_124 + r"""csync<WS,NT>();
if constexpr (!FLAT&&(MODE&8)!=0) {
// cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
if (seq_real_!=seq) {
cp_wait<0>();
__syncthreads();
return false;
}
}
if constexpr (!WS) {
constexpr int PRE=Cfg<L,FLAT>::S2 ? STAGES-2 : STAGES-1;
bool one=false;
if (ONE&&!Cfg<L,FLAT>::S2&&p.off32&&p.lp==0&&(OKC_ONENEW||start+TILE<=min(end,seq))) {
""" + CU_shared_193 + r"""{
const int pr=start+r;
const bool cached=!OKC_ONENEW||pr<cend;
const bool doit=cached||pr>=end;
const uint32_t off=((uint32_t)S.idx[r]<<p.lrb)+col;
""" + CU_shared_312 + r"""}
""" + CU_shared_307 + r"""if (k<PRE&&k<ntiles) issue_kv(k,false);
issue_idx(k+STAGES-1);
if (k<PRE-1||k==STAGES-2) cp_commit();
}
}
}
""" + CU_shared_136 + r"""const float kscale=S.scl[0],vscale=S.scl[1];
const float sl2=p.scale_log2*kscale;
if constexpr (QDIR&&OKC_QP16) {
""" + CU_shared_21 + r"""const float qsc=(L==8&&OKC_SM90&&OKC_Q8RAW) ? 1.f : sl2;
""" + CU_shared_87 + CU_shared_31 + r"""if (!WS&&has_new) {
for (int x=0; x<(Cfg<L,FLAT>::S2 ? STAGES-2 : STAGES-1)&&x<ntiles; ++x) {
""" + CU_shared_125 + r"""{}
constexpr int MT=1;
constexpr int NROW=(L==1) ? 1 : 2;
constexpr bool S2=Cfg<L,FLAT>::S2;
constexpr bool F2=Cfg<L,FLAT>::F2;
const int sid=(S2||F2) ? (warp>>3) : 0;
// (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
const int hk=OKC_INV2 ? __shfl_sync(0xffffffffu,(L==1) ? (warp&1) : ((warp&7)>>2),0)
: ((L==1) ? (warp&1) : ((warp&7)>>2));
const int wsub=OKC_INV2 ? __shfl_sync(0xffffffffu,(L==1) ? (warp>>1) : (warp&3),0)
: ((L==1) ? (warp>>1) : (warp&3));
const int wgi=(S2||F2) ? 2*sid+hk : hk;
""" + CU_shared_160 + r"""const int hi_all=OKC_INV2 ? __shfl_sync(0xffffffffu,min(end-1,seq),0) : min(end-1,seq);
""" + CU_shared_146 + CUDA_shared8 + CU_shared_66 + CU_shared_76 + r"""for (int ks=0; ks<(OKC_XHALFPV ? 1 : 2); ++ks) {
""" + CU_shared_182 + r"""{ mbar_arrive(&S.empty[(tb+i) % STAGES]); }
}
}
} else {
uint8_t*V16=S.kvq;
const uint32_t v16_base=smem_u32(V16)+hk*8192;
""" + CU_shared_97 + r"""{
""" + CU_shared_153 + r"""{}
}
float cr[2]={0.f,0.f};
const float ssc=OKC_Q8RAW ? sl2 : 1.f;
const float rssc=OKC_RAWTHR ? __fdividef(1.f,ssc) : 1.f;
float thr[2]={0.f,0.f};
float lacc[4]={0.f,0.f,0.f,0.f};
bool first=true;
{
""" + CU_shared_288 + r"""}
const uint32_t ONES=0x3C003C00u;
const int ckey=tid>>2,cq=tid&3;
constexpr bool PV8=PV8ON&&(!FLAT||OKC_PV8FLAT);
""" + CU_shared_269 + r"""// hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
""" + CU_shared_196 + r"""const uint32_t vld_off1=vkey_t*ROWB+(((4*hk+2+((lane>>3)>>1)) ^ (lane&7))<<4);
""" + CU_shared_304 + r"""constexpr bool STSM_ON=OKC_STSM||(OKC_STSMPR&&!FLAT);
// hand their registers to anything the next tile writes before that
uint32_t pa[2][4]={{0u,0u,0u,0u},{0u,0u,0u,0u}};
constexpr bool ADDR=OKC_ADDR&&!S2&&!F2&&(WS||OKC_ADDRN);
constexpr bool PVSPLIT=OKC_PVSPLIT&&!S2&&!F2&&PV8&&!PTR&&!OKC_PROF;
constexpr bool LSYNCN=OKC_LATESYNCN&&!WS&&!FLAT&&PV8&&!PTR&&PVSPLIT&&!OKC_XP_NOFENCE&&!S2&&!F2;
constexpr bool LSYNC=OKC_LATESYNC&&OKC_PK2&&(OKC_PCHK&&OKC_LAZYMAX&&!OKC_RAWTHR&&PV8&&!OKC_EXH8&&!OKC_PROF&&
!PTR&&WS)&&PVSPLIT&&OKC_PVSPLIT==1&&!OKC_XP_NOEXP&&OKC_EXPPOLY==0&&
!(OKC_TURN&&WS&&PV8&&!S2&&!F2&&!OKC_PROF)&&!OKC_XP_NOFENCE;
int st_c=tb % STAGES;
uint32_t ph_c=(uint32_t)(tb / STAGES)&1u;
// bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
""" + CU_shared_201 + r"""const uint64_t kdesc0=((uint64_t)((1024>>4)|(1u<<30))<<32)|klo0;
const uint32_t vsrc0=smem_u32(S.v);
uint8_t*vtb_c=S.kvq+hk*4608;
const uintptr_t vtb_x=(uintptr_t)(S.kvq+hk*4608) ^ (uintptr_t)(S.kvq+(2+hk)*4608);
""" + CU_shared_239 + r"""{}
uint32_t r_lo=0x7fffffffu,r_span=0u;
if constexpr (OKC_RARE&&WS&&ADDR) {
""" + CU_shared_190 + r"""constexpr bool TURN=OKC_TURN&&WS&&PV8&&!S2&&!F2&&!OKC_PROF;
{}
int i_cur=0,cnt2=0;
{}
const int nit=S2 ? ((ntiles+1)>>1) : (F2 ? 0x7fffffff : ntiles);
constexpr int UNR8=WS ? OKC_UNR8 : ((MODE&3)==1 ? OKC_UNRN : 1);
// plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
for (int jj=0; jj<nit; ++jj) {
const int i=S2 ? 2*jj+sid : (F2 ? i_cur : jj);
{}
{ if constexpr (WS) {
bool patched;
{
mbar_wait_full(&S.full[st_c],ph_c);
{ patched=((uint32_t)i-r_lo>r_span)&&(i>=i_new)&&ws_patch_ni<L,NT,PTR>(&S,i,st_c,start,seq,end,tid); }
}
if (patched||i==0||!OKC_WGDEC) csync<WS,NT>();
else {}
} else {
{ cp_wait<STAGES-2>(); }
__syncthreads();
{}
} }
const int st=ADDR ? st_c : (tb+i) % STAGES;
const uint32_t kaddr=smem_u32(S.k+st*STAGE_BYTES)+hk*64;
{}
float s[32];
wgmma_fence();
{
""" + CU_shared_214 + (
r"""{ wgmma_m64n64k32_e4m3_ss(s,qdesc0,kd,0); }
wgmma_m64n64k32_e4m3_ss(s,qd2,kd2,1);
}
wgmma_commit();
if constexpr (OKC_QKFIRST&&!WS&&!Cfg<L,FLAT>::S2) {
""" +
CUDA_TPL_81 +
r"""}
if constexpr (PV8&&FLAT&&OKC_PVW1) {
// the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
"""
) + CU_shared_215 + r"""uint8_t*V16t=V16+(OKC_PVW ? (i&1)*16384 : 0);
const uint32_t v16b=smem_u32(V16t)+hk*8192;
uint8_t*vtb=ADDR ? vtb_c : S.kvq+((S2 ? 2*sid+(jj&1) : (F2 ? 2*sid+(cnt2&1) : (i&1)))*2+hk)*4608;
{
if (F2 ? cnt2==0 : jj==0) {
const int wt=tid&127;
*reinterpret_cast<uint2*>(S.kvq+((((S2||F2) ? 2*sid : 0)+(wt>>6))*2+hk)*4608+4096+(wt&63)*8)=
make_uint2(0x38383838u,0x38383838u);
}
}
{ {
const uint32_t vsrc=ADDR ? vsrc0+st*STAGE_BYTES : smem_u32(S.v+st*STAGE_BYTES);
#pragma unroll
for (int u=0; u<(OKC_XP_NOTR ? 0 : 2); ++u) {
uint32_t r0,r1,r2,r3;
ldsm_x4_t(vsrc+(u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0),r0,r1,r2,r3);
""" + CU_shared_134 + r"""if (!OKC_XP_NOFENCE&&!LSYNC&&!LSYNCN) fence_proxy_async();
} }
{ if (LSYNC||LSYNCN) {
} else { wgsync(wgi); } }
wgmma_wait<0>();
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(s[e]);
{
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
}
if constexpr (WS) {
{ mbar_arrive(&S.empty[st]); }
}
{}
const bool common_t=OKC_RARE&&WS&&ADDR&&((uint32_t)i-r_lo<=r_span);
const int t0=start+i*TILE;
const bool interior=OKC_XP_NOMASK||common_t||
(OKC_IRANGE ? ((uint32_t)i-i_lo<=i_span) : ((t0>=lo_all)&&(t0+TILE-1<=hi_all)));
""" + CU_shared_158 + r"""constexpr bool PCHK=OKC_PCHK&&OKC_LAZYMAX&&!OKC_RAWTHR&&PV8&&!OKC_EXH8&&!OKC_PROF&&!PTR&&WS;
""" + CU_shared_236 + r"""if (!OKC_RAWTHR&&!chk) {
mlo*=ssc;
mhi*=ssc;
}
float dlo,dhi;
if (first) {
{ mlo=quad_max(mlo); mhi=quad_max(mhi); }
{}
dlo=(mlo==-INFINITY) ? 0.f : mlo;
dhi=(mhi==-INFINITY) ? 0.f : mhi;
cr[0]=dlo; cr[1]=dhi;
{}
first=false;
} else {
dlo=cr[0]; dhi=cr[1];
if (!PCHK&&__any_sync(0xffffffffu,(OKC_LAZYMAX&&OKC_RAWTHR) ? (mlo>thr[0]||mhi>thr[1])
: (mlo>cr[0]+8.f||mhi>cr[1]+8.f))) {
{ mlo=quad_max(mlo); mhi=quad_max(mhi); }
{}
""" + CU_shared_169 + r"""{}
}
}
{}
{}
{
constexpr bool PK2=OKC_PK2&&PCHK&&PVSPLIT&&OKC_PVSPLIT==1&&!OKC_EXH8&&!OKC_XP_NOEXP&&OKC_EXPPOLY==0&&
!TURN&&!PTR;
""" + CU_shared_88 + r"""constexpr uint32_t PB=OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
""" + CU_shared_53 + r"""{
wgmma_m64n72k32_e4m3(odk,lacc,pa[0],vdesc_c);
wgmma_m64n72k32_e4m3(odk,lacc,pa[1],vdesc_c+2);
}
""" + CU_shared_71 + r"""constexpr uint32_t PB=OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
""" + CU_shared_111 + r"""if (PVSPLIT&&(kk==1||OKC_PVSPLIT==2)) {
""" + CU_shared_140 + r"""{
""" + CU_shared_164 + r"""{ wgmma_m64n72k32_e4m3(od,lacc,pa[kk],vdesc_c+2*kk); }
wgmma_commit();
}
}
{}
{}
float*od=&o[0][0][0];
{
{
""" + CU_shared_230 + r"""}
}
}
{}
{
""" + CU_shared_282 + r"""}
{
wgmma_wait<0>();
{
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
}
""" + CU_shared_285 + r"""}
m_r[0]=first ?-INFINITY : cr[0];
m_r[1]=first ?-INFINITY : cr[1];
l_r[0]=0.25f*lacc[0];
l_r[1]=0.25f*lacc[2];
{}
}
bool do_red=true;
{}
if (L==1&&!CONT&&!(OKC_NOXCH1&&!M_CL)) {
// (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
""" + CU_shared_74 + r"""for (int ph=0; ph<(Cfg<L,FLAT>::S2 ? 2 : 1); ++ph) {
if (ph==1) csync<WS,NT>();
const bool mine=!Cfg<L,FLAT>::S2||(warp>>3)==ph;
""" + CU_shared_63 + CU_shared_210 + r"""float*acc=p.ws_acc+((ix_t)((bp*p.nc+copy)*L+j)*16+hh)*64;
if constexpr (L==1) {
""" + CU_shared_91 + r"""if (tig==0) red_f32(p.ws_l+((bp*p.nc+copy)*L+j)*16+hh,lsum*f);
}
}
if constexpr ((MODE&16)!=0) return true;
{}
constexpr bool MRG2=OKC_MERGE2;
const bool mode1=!((FLAT&&(L==8||OKC_FLATCOOP1C))&&M_COOP)&&!(!FLAT&&M_COOP);
if (!((MRG2&&mode1)||(OKC_MERGE3&&!mode1))) gpu_fence();
csync<WS,NT>();
{}
if ((FLAT&&(L==8||OKC_FLATCOOP1C))&&M_COOP) {
} else if (!FLAT&&M_COOP) {
const int split_idx=(int)blockIdx.x;
int nact=(OKC_UNEV&&(MODE&3)==3&&p.unev>0&&((n_keys+63)>>6)>=2*p.n_splits)
? p.n_splits : fdiv_i(n_keys+chunk-1,chunk);
int R=fdiv_i(L*16+nact-1,nact);
{ asm volatile("" : "+r"(nact),"+r"(R)); }
{ if (tid==0&&OKC_PARITY) {
const int ep=S.sense;
int*c=p.ws_cnt+((ep&1) ? 12288 : 8192)+bp;
const int mine=end-start;
int old;
{ asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c),"r"(mine) : "memory"); }
""" + CU_shared_118 + r"""{}
__nanosleep(64);
}
} }
csync<WS,NT>();
""" + CU_reuse_shared_53 + CU_shared_51 + r"""} else {
if (tid==0) {
const int mine=end-start;
int old;
{ asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt+bp),"r"(mine) : "memory"); }
S.flag=(old+mine==n_keys);
}
csync<WS,NT>();
if (S.flag) {
{}
// ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
if (p.nc==1) {
fin_nc1<L,NT>(p,b,pair,bp,vscale,0);
""" + CU_shared_185 + r"""sum_copies<L>(p,bp,j,hh,part,true,y,lsum);
""" + CU_shared_79 + r"""if (p.dbg&&tid==0) p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+6]=1;
}
}
{ __syncthreads(); }
}
return true;
}
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
""" + CU_flat_finalize_183 + r"""{}
csync<WS,NT>();
constexpr bool PAR=OKC_PARITY;
if (tid==0&&PAR) {
cp_wait<0>();
const int ep=*reinterpret_cast<const volatile int*>(sense_s);
int*ac=p.ws_cnt+30020+(ep&1);
int old;
{ asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory"); }
if (old+1==G) {
p.ws_cnt[30020+((ep&1) ^ 1)]=0;
p.ws_cnt[30022]=ep+1;
{}
""" + CU_shared_258 + r"""} else { if (tid==0) {
""" + CU_shared_253 + r"""} }
""" + CU_reuse_shared_17 + CU_shared_51 + CU___launch_bounds___129 + CU_shared_147 + r"""// page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
// issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
""" + CU_shared_211 + r"""chunk=(chunk+15)&~15;
// they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
if ((MODE&3)==0 ? p.cs<=1 : (MODE&3)!=2) {
const int ntl=((n_keys+63)>>6)+p.n_splits-1;
{ chunk=(p.ns_magic ? (int)__umulhi((unsigned)ntl,p.ns_magic) : ntl)<<6; }
}
int start=lo+split*chunk;
int end=min(seq+L,start+chunk);
const int unev_tiles=(n_keys+63)>>6;
const bool unev=OKC_UNEV&&(MODE&3)==3&&p.unev>0&&unev_tiles>=2*p.n_splits;
if (unev) {
const int H=p.unev;
const long long wn=(long long)p.w0*min(p.n_splits,H)+1024LL*max(0,p.n_splits-H);
const long long w_s=(long long)p.w0*min(split,H)+1024LL*max(0,split-H);
const long long w_e=(long long)p.w0*min(split+1,H)+1024LL*max(0,split+1-H);
start=lo+(int)(unev_tiles*w_s / wn)*64;
end=min(seq+L,lo+(int)(unev_tiles*w_e / wn)*64);
}
""" + CU_shared_89 + r"""if constexpr (FLAT&&(L==8||OKC_FLATCOOP1C)&&OKC_PARITY) {
if (p.coop&&threadIdx.x==0) {
cp_async4(smem_u32(&S.sense),p.ws_cnt+30022);
cp_commit();
}
}
const bool w0on=OKC_W0ENABLE&&p.coop&&p.resident&&p.w0!=1024&&gridDim.y*gridDim.z==1&&(gridDim.x&1)==0;
const bool w0g=OKC_W0L1&&OKC_W0ENABLE&&!p.coop&&p.resident&&p.w0!=1024;
int w0g_rank=2,w0g_par=0,w0g_gen=0;
unsigned w0_smid=0;
int w0_rank=0;
if (OKC_W0EARLY&&w0on&&threadIdx.x==32) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
const int Gx=gridDim.x;
w0_rank=((int)w0_smid<Gx / 2) ? atomicAdd(p.ws_cnt+31000+w0_smid,1) : 2;
if (w0_rank>=2||OKC_W0FORCEBAD) atomicExch(p.ws_cnt+30003,1);
if (OKC_W0BID&&w0_rank<2) p.ws_cnt[31200+2*w0_smid+w0_rank]=(int)blockIdx.x+1;
gpu_fence();
atomicAdd(p.ws_cnt+(OKC_W0SPREAD ? 30030+(blockIdx.x&7) : 30002),1);
}
if (w0g&&threadIdx.x==32) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
const int Gx=gridDim.x;
const unsigned og=(unsigned)atomicAdd(p.ws_cnt+32000,1);
w0g_gen=(int)(og / (unsigned)Gx);
w0g_par=w0g_gen&1;
if (og % (unsigned)Gx==(unsigned)Gx-1) {
for (int i=0; i<Gx / 2; ++i) p.ws_cnt[32010+(w0g_par ^ 1)*136+i]=0;
p.ws_cnt[32002+(w0g_par ^ 1)]=0;
}
w0g_rank=((int)smid<Gx / 2) ? atomicAdd(p.ws_cnt+32010+w0g_par*136+smid,1) : 2;
if (w0g_rank>=2||OKC_W0FORCEBAD) atomicExch(p.ws_cnt+32002+w0g_par,1);
if (w0g_rank<2) p.ws_cnt[32300+2*smid+w0g_rank]=(int)blockIdx.x+1;
__threadfence();
atomicAdd(p.ws_cnt+32001,1);
w0g_rank=(w0g_rank&3)|((int)smid<<2);
}
constexpr bool fpart=OKC_FPART&&L==1&&!OKC_W0ENABLE&&!OKC_W0L1&&OKC_WSPLIT==500&&!OKC_BALPART&&
!OKC_SWAPHALF&&!OKC_DYN;
if constexpr (OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR) {
if (threadIdx.x==32) {
for (int st=0; st<Cfg<L,FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st],Cfg<L,FLAT>::NP);
mbar_init_n(&S.empty[st],Cfg<L,FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L,FLAT>::NT : Cfg<L,FLAT>::NT / 32));
""" + CU_shared_95 + r"""constexpr int SEGKF=(L==8) ? OKC_SEGK8 : OKC_SEGK1;
""" + CU_shared_72 + r"""constexpr int SEGKF=(L==8) ? OKC_SEGK8 : OKC_SEGK1;
""" + CU_shared_62 + r"""if (OKC_PTPF&&mi!=0u&&csf<cef) {
""" + CU_shared_96 + r"""const int64_t T0=S.cum[p.B];
constexpr int SEGK=(L==8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t T=T0+(SEGK>0 ? (int64_t)(p.B-1)*SEGK : 0);
const int c=blockIdx.x,G=gridDim.x;
const int cpart=(OKC_SWAPHALF&&(G&1)==0) ? (c+(G>>1)) % G : c;
""" + CU_shared_293 + r"""{}
int vc=c;
if (w0on) {
if (threadIdx.x==(OKC_W0EARLY ? 32 : 0)) {
unsigned smid=w0_smid;
int*reg=p.ws_cnt+31000;
int*arrive=p.ws_cnt+30002;
int*bad=p.ws_cnt+30003;
int rank=w0_rank;
{}
int v;
SPIN_T0;
{
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
if (v>=G) break;
SPIN_CHECK;
}
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
if (OKC_W0BID&&!v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt+31200+2*smid+(rank ^ 1)) : "memory");
""" + CU_shared_208 + r"""if (w0g) {
if (threadIdx.x==32) {
const unsigned smid=(unsigned)w0g_rank>>2;
int rank=w0g_rank&3;
int v;
const unsigned need=((unsigned)w0g_gen+1u)*(unsigned)G;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt+32001) : "memory");
if ((int)((unsigned)v-need)>=0) break;
SPIN_CHECK;
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt+32002+w0g_par) : "memory");
if (!v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt+32300+2*smid+(rank ^ 1)) : "memory");
""" + CU_shared_208 + r"""if (SEGK>0&&!fpart) {   // virtual -> real key positions
""" + CU_shared_219 + r"""if (!(OKC_DYN&&Cfg<L,FLAT>::WS)&&cs>=ce) {
if constexpr (L==8||OKC_FLATCOOP1C) {
""" + CU_shared_235 + r"""{}
{}
""" + CU_shared_198 + CU_shared_161 + r"""if (s0<s1) {
segment<L,FLAT,R>(p,S,b,pair,s0==lo,s0,s1,seq,n_keys,vc-fdiv_i(vc,p.nc)*p.nc,0,
OKC_CONT ? tb : 0,0,
OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR&&k==0);
tb+=(s1-s0+TILE-1) / TILE;
}
}
{}
};
if constexpr (Cfg<L,FLAT>::WS) {
// separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
if (threadIdx.x>=Cfg<L,FLAT>::NT) {
{ asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::PREGS)); }
run_segments(std::integral_constant<int,1>());
} else {
{ asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::CREGS)); }
run_segments(std::integral_constant<int,2>());
if constexpr (L==8||OKC_FLATCOOP1C) {
""" + CU_shared_308 + r"""if constexpr (FLAT&&(L==8||OKC_FLATCOOP1C)) {
if (p.coop) flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);
}
}
}
}
template<int L>
int launch(const Params&p0,dim3 grid,cudaStream_t stream,int cs,bool clusters,bool pdl,bool ffin) {
Params p=p0;
p.pdlf=pdl ? 1 : 0;
""" + CU_shared_202 + r"""static const KernFn kn[4]={attn_kernel<L,false,OKC_SM90 ? 2 : 0>,attn_kernel<L,false,1>,
attn_kernel<L,false,2>,attn_kernel<L,false,3>};
static const KernFn kn1[4]={nullptr,attn_kernel<L,false,5>,nullptr,attn_kernel<L,false,7>};
static const KernFn ksp[4]={nullptr,attn_kernel<L,false,9>,nullptr,attn_kernel<L,false,11>};
static const KernFn ksp1[4]={nullptr,attn_kernel<L,false,13>,nullptr,attn_kernel<L,false,15>};
KernFn kff[2]={nullptr,nullptr};
if constexpr (L==1) { kff[0]=attn_kernel<1,false,25>; kff[1]=attn_kernel<1,false,29>; }
if (!init) {
for (int m=1; m<4; ++m)
cudaFuncSetAttribute(kn[m],cudaFuncAttributeMaxDynamicSharedMemorySize,(m==2&&OKC_CLSM>sm_n) ? OKC_CLSM : sm_n);
""" + CU_shared_156 + r"""if constexpr (L==1)
for (int m=0; m<2; ++m) cudaFuncSetAttribute(kff[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(attn_kernel<L,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm_f);
if (clusters) cudaFuncSetAttribute(kn[2],cudaFuncAttributeNonPortableClusterSizeAllowed,1);
""" + CU_shared_83 + r"""q.resident=(p.flat&&grid.y*grid.z==1&&(int)grid.x==2*nsm&&occ_f>=2) ? 1 : 0;
q.unev=(OKC_UNEV&&!p.flat&&q.coop&&p.w0!=1024&&grid.y*grid.z==1&&(int)grid.x>nsm&&
(int)grid.x<=2*nsm) ? nsm : 0;
const bool cl=cs>1&&clusters;
KernFn kern=p.flat ? (KernFn)attn_kernel<L,true>: kn[cl ? 2 : (q.coop ? 3 : 1)];
if (!p.flat&&!cl&&!(OKC_UNEV&&q.unev)) {
""" + CU_shared_292 + r"""if (OKC_TCHUNK&&(long long)p.n_splits*64>=kmax) kern=kn1[q.coop ? 3 : 1];
}
if (!p.flat&&!cl&&!(OKC_UNEV&&q.unev)&&p.B==1&&p.P==1&&p.max_pages>=L&&(int)grid.y==1) {
const bool one=kern!=kn[q.coop ? 3 : 1];
kern=one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
}
if (OKC_COOPGUARD&&q.coop&&!p.flat&&!cl) {
""" + CU_shared_187 + r"""int used=0;
if constexpr (L==1) {
if (ffin&&!p.flat&&!cl&&(kern==ksp[1]||kern==ksp[3]||kern==ksp1[1]||kern==ksp1[3])) {
kern=(kern==ksp1[1]||kern==ksp1[3]) ? kff[1] : kff[0];
q.coop=0;
used=1;
}
}
if (!p.flat&&cs>1&&!clusters) kern=kn[0];
""" + CU_shared_295 + r"""cfg.dynamicSmemBytes=(cl&&OKC_CLSM>sm) ? OKC_CLSM : sm;
""" + CU_shared_112 + r"""return used;
""" + CU_shared_209 + r"""static CUtensorMap row_map(void*base,long long rows,long long row_bytes) {
static EncodeTiledFn encode=nullptr;
if (!encode) {
void*fn=nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&fn,cudaEnableDefault,&q);
TORCH_CHECK(fn!=nullptr,"cuTensorMapEncodeTiled unavailable");
encode=reinterpret_cast<EncodeTiledFn>(fn);
}
CUtensorMap m;
cuuint64_t dims[2]={(cuuint64_t)row_bytes,(cuuint64_t)rows};
cuuint64_t strides[1]={(cuuint64_t)row_bytes};
cuuint32_t box[2]={128,1};
cuuint32_t es[2]={1,1};
const CUresult r=encode(&m,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,base,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);
return m;
}
int64_t run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
""" + CU_shared_28 + r"""TORCH_CHECK(n_splits<=1024||!OKC_MAGICDIV,"OKC_MAGICDIV: n_splits <= 1024");
""" + CU_shared_313 + r"""p.scratch=scratch.data_ptr<float>();
p.bar=bar.data_ptr<int>();
""" + CU_shared_199 + r"""TORCH_CHECK(!OKC_OFF32||ws_acc.numel()<(1LL<<31),"OKC_OFF32: workspace too large");
TORCH_CHECK(B*(Hkv / 2)<=4096,"at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(!OKC_OFF32||qkv.numel()<(1LL<<31),"OKC_OFF32: qkv too large");
TORCH_CHECK(!OKC_OFF32||(out.numel()<(1LL<<31)&&page_table.numel()<(1LL<<31)),"OKC_OFF32: out / page table too large");
""" + CU_shared_178 + r"""static int major=-1;
if (major<0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);
}
p.tma=(OKC_TMA&&(tma&1)&&major>=9) ? 1 : 0;
p.coop=OKC_COOP ? (int)((tma>>1)&1) : 0;
p.w0=(int)((tma>>2)&4095);
if (p.w0==0) p.w0=1024;
if (p.tma) {
const long long rows=k_cache.numel() / (Hkv*64);
p.tk=row_map(k_cache.data_ptr(),rows,Hkv*64);
p.tv=row_map(v_cache.data_ptr(),rows,Hkv*64);
} else {
memset(&p.tk,0,sizeof(p.tk));
memset(&p.tv,0,sizeof(p.tv));
}
memset(&p.tpt,0,sizeof(p.tpt));
const bool pdl=((tma>>16)&1)&&major>=9;
const bool ffin=((tma>>17)&1)&&major>=9&&L==1;
if (L==1) return (int64_t)launch<1>(p,grid,stream,(int)cs,major>=9,pdl,ffin);
return (int64_t)launch<8>(p,grid,stream,(int)cs,major>=9,pdl,false);
}
"""
ATT7_CUDA_SRC=ATT7_CUDA_SRC.replace(r"""#pragma unroll
for (int e=0; e<4; ++e) qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);""",r"""if constexpr (L==1) {
// The permitted query representation is E4M3, rounded directly after FP32
// normalization and RoPE. FP16 is only a lossless tensor operand carrier.
const uint32_t q0=e4m3x4f(x[0],x[1],x[2],x[3]);
const uint32_t q1=e4m3x4f(x[4],x[5],x[6],x[7]);
qwp[0]=cvt2(q0); qwp[1]=cvt2h(q0);
qwp[2]=cvt2(q1); qwp[3]=cvt2h(q1);
} else {
#pragma unroll
for (int e=0; e<4; ++e) qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);
}""")
ATT7_CUDA_SRC=ATT7_CUDA_SRC.replace('s[nt][0]=se[0]+so[2]; s[nt][1]=se[1]+so[3]; s[nt][2]=0.f; s[nt][3]=0.f;','s[nt][0]=(se[0]+so[2])*sl2; s[nt][1]=(se[1]+so[3])*sl2; s[nt][2]=0.f; s[nt][3]=0.f;')
assert __import__("hashlib").sha256(ATT7_CUDA_SRC.encode()).hexdigest()=='ff41792246b4ef9b1251d2a0d710f973b5359d94d59cded6f859239a6471e8e8'
ATT7_CUDA_SRC=_stable_attention_source(ATT7_CUDA_SRC,1)
assert __import__("hashlib").sha256(ATT7_CUDA_SRC.encode()).hexdigest()=='6457fc299e9d5359a6009767f7d10c68ca1a662f03aa0177934184cbdd12e4a4'
ATT7_CPP_SRC='\nint64_t run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,\n         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,\n         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,\n         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,\n         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,\n         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,\n         int64_t tma, int64_t pf_ptr, int64_t pf_bytes);\n'
_ATT7=None
def _att7():
 global _ATT7
 if _ATT7 is None:
  import os
  from torch.utils.cpp_extension import load_inline
  major,minor=torch.cuda.get_device_capability()
  arch= f'{major}{minor}'+('a' if major>=9 else '')
  os.environ['TORCH_CUDA_ARCH_LIST']= f'{major}.{minor}'+('a' if major==9 else '')
  _ATT7=load_inline(name='codex_att_qround_'+__import__('hashlib').sha256(ATT7_CUDA_SRC.encode()).hexdigest()[:12]+'_'+str(arch),cpp_sources=ATT7_CPP_SRC,cuda_sources=ATT7_CUDA_SRC,functions=['run'],extra_cuda_cflags=['-DOKC_QDIRECT=1','-DOKC_PK2=1','-DOKC_W0ENABLE=0','-O3', f'-DOKC_SM90={(1 if major >= 9 else 0)}','--expt-relaxed-constexpr'],verbose=False)
 return _ATT7
_WS7={}
_PF7=None
_NUM_SMS7={}
def _workspace7(n_rows,device):
 key=str(device)
 ws=_WS7.get(key)
 if ws is None or ws[0].numel()<n_rows*64:
  n=max(n_rows,1<<15)
  ws=tuple((_guarded(t)for t in(torch.zeros(n*64,dtype=torch.float32,device=device),torch.zeros(n,dtype=torch.float32,device=device),torch.zeros(n,dtype=torch.int32,device=device))))
  _WS7[key]=ws
 return ws
def _num_sms7(device):
 key=str(device)
 if key not in _NUM_SMS7:
  _NUM_SMS7[key]=torch.cuda.get_device_properties(device).multi_processor_count
 return _NUM_SMS7[key]
_TUNED7={(32,8,True,1):dict(n_splits=4,nc=1,coop=1),(1,1,False,1):dict(nc=8,coop=1,n_splits=252)}
OKC_FLATCOOP=1
OKC_PDL=0
OKC_FLAT1B=0
OKC_PLAIN8=1
OKC_F2=0
OKC_S2=0
OKC_W0_L1=1024
OKC_W0_PR=1024
OKC_W0_L8=1135
def _plan7(B,pairs,L,window,max_pages,P,device):
 sms=_num_sms7(device)
 target=2*sms
 if not window and 1<B<=512:
  ft=sms if L==8 and OKC_F2 and(torch.cuda.get_device_capability(device)[0]>=9)else target
  return dict(n_splits=max(1,ft//pairs),flat=1,cs=0,ncl=1,nc=1)
 keys_max=min(window+L-1,max_pages*P)if window else max_pages*P
 tiles=max(1,(keys_max+63)//64)
 reqs=B*pairs
 if L==8 and OKC_S2 and(torch.cuda.get_device_capability(device)[0]>=9):
  target=sms
 if not window:
  if L==1 and B==1 and OKC_FLAT1B:
   return dict(n_splits=max(1,target*21//22//pairs),flat=1,cs=0,ncl=1,nc=4)
  if L==8:
   n=max(1,min(tiles,target*21//22//reqs))
   return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,8)))
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,4)),coop=0)
 if L==1 and reqs<24:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1)
 if L==8 and reqs<16 and OKC_PLAIN8:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1,coop=1)
 if L==8 and reqs>=16 and OKC_PLAIN8:
  n=max(1,min(tiles,(target if reqs>=24 else sms)//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1,coop=1)
 if reqs>=24:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1)
 cs=16
 limit=2*sms if L==1 else sms
 if L==8 and target==sms:
  limit=sms*15//16
 while cs>4 and reqs*cs>limit:
  cs//=2
 ncl=1
 while cs*ncl>tiles and ncl>1:
  ncl-=1
 while cs*ncl>tiles and cs>4:
  cs//=2
 if cs*ncl>tiles or cs<4:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,4)))
 return dict(n_splits=cs*ncl,flat=0,cs=cs,ncl=ncl,nc=max(1,min(ncl,4)))
_CL7={}
def _cluster_bufs7(n_ctas,L,device):
 key=str(device)
 need=n_ctas*(L*16*64+1024)
 cur=_CL7.get(key)
 if cur is None or cur[0].numel()<need or cur[1].numel()<n_ctas:
  cur=tuple((_guarded(t)for t in(torch.zeros(max(need,1<<20),dtype=torch.float32,device=device),torch.zeros(max(n_ctas,1<<12),dtype=torch.int32,device=device))))
  _CL7[key]=cur
 return cur
MOE_CUDA_SRC=(
CU_shared_242
 + r"""#ifndef OKC_MFIN
#define OKC_MFIN 1
#endif
#ifndef OKC_B4L
#define OKC_B4L 0
#endif
#ifndef OKC_MFP
#define OKC_MFP 15
#endif
#ifndef OKC_MFS
#define OKC_MFS 0
#endif
#ifndef OKC_MFQ
#define OKC_MFQ 47
#endif
#if !OKC_WGS
#undef OKC_MFIN
#define OKC_MFIN 0
#undef OKC_B4L
#define OKC_B4L 0
#endif
#ifndef OKC_B4FIN
#define OKC_B4FIN 0
#endif
#ifndef B4_EARLY_Y
#define B4_EARLY_Y 1
#endif
"""
 + CU_st_keep_bf16_20
 + CU_dyn_pool_30
 + r"""int*mfl;
"""
 + CU_shared_233
 + r"""float*sspart;
"""
 + CU_muldiv_g_18
 + r"""#define DBG(k) do { if (OKC_DEBUG&&threadIdx.x==0&&p.dbg) p.dbg[blockIdx.x*8+(k)]=gtimer(); } while (0)
"""
 + CU_ld_acquire_56
 + r"""const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
"""
 + CU_codex_bf16_3
 + r"""#ifndef OKC_SC6S
#define OKC_SC6S 0
#endif
#ifndef OKC_SC6W
#define OKC_SC6W 0
#endif
constexpr int UNIT_CODES=32768,UNIT_SC=OKC_SC6S ? 3072 : 4096,UNIT_BYTES=UNIT_CODES+UNIT_SC;
"""
 + CU_smem_u32_177
 + r"""#if OKC_SC6S
#undef SCDK
#define SCDK(word,b,k4) (__byte_perm((word),0u,0x4040u|((b)*0x0101u))*(k4)+0x60006000u)
#endif
#endif
#define SCK ((OKC_SC6S ? 4u : 16u))
__device__ __forceinline__ uint4 sc_load(const unsigned char*slot,int warp,int lane) {
#if OKC_SC6S
const unsigned char*b=slot+UNIT_CODES+warp*128+lane*4;
const uint32_t w0=*reinterpret_cast<const uint32_t*>(b),w1=*reinterpret_cast<const uint32_t*>(b+1024),
w2=*reinterpret_cast<const uint32_t*>(b+2048);
uint4 r;
r.x=w0&0xFCFCFCFCu; r.y=w1&0xFCFCFCFCu; r.z=w2&0xFCFCFCFCu;
r.w=((w0<<2)&0x0C0C0C0Cu)|((w1<<4)&0x30303030u)|((w2<<6)&0xC0C0C0C0u);
return r;
#else
return*reinterpret_cast<const uint4*>(slot+UNIT_CODES+warp*512+lane*16);
#endif
}
"""
 + CU_mbar_init_35
 + r"""if (threadIdx.x==0) ring_issue<PB>(p,S,v,slot,bar);
"""
 + CU_load_x_regs_34
 + r"""const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=SCK+p.zero;
"""
 + CU_shared_15
 + r"""const uint4 sc=sc_load(slot,warp,lane);
"""
 + CU_skinny_ring_8
 + r"""const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=SCK+p.zero;
"""
 + CU_shared_27
 + r"""const uint4 sc=sc_load(slot,warp,lane);
"""
 + CU_fat_issue_7
 + r"""if (threadIdx.x==0) {
"""
 + CU_wg_fence_0
 + r"""const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
"""
 + CU_fat_stream_ni_2
 + r"""if (threadIdx.x==0) S.preissued=0;
"""
 + CU_shared_174
 + r"""if (threadIdx.x==NT-32) {
"""
 + CU_ws_issue_103
 + r"""const int tid=threadIdx.x,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=SCK+p.zero;
"""
 + CU_shared_64
 + r"""const uint4 sc=sc_load(slot,warp,lane);
"""
 + CU_ws_issue_13
 + r"""const int lane=threadIdx.x&31;
"""
 + CU_skinny_split_9
 + (WGS_part19)
 + CU_shared_101
 + (WGS_part21 + r"""#if OKC_MFQ&32
""" + WGS_part22 + r"""#else
return S.gen;
#endif
""" + WGS_part23)
 + CU_wgs_cost_75
 + r"""#define OKC_WGSFCI 4
"""
 + CU_wgs_wait_1
 + r"""if ((threadIdx.x&31)!=0) return;
"""
 + CU_shared_135
 + (WGS_part27)
 + CU_shared_289
 + (WGS_part29)
 + CU_wgs_xproducer_228
 + r"""wgs_ranges(p,S);
__syncwarp();
WS_JOIN();
if ((threadIdx.x&31)!=0) return;
"""
 + CU_shared_102
 + (WGS_part32)
 + CU_wgs_gather_117
 + r"""const int tid=threadIdx.x,nj=S.njF+S.njS;
"""
 + CU_shared_92
 + (WGS_part35)
 + CU_shared_244
 + (WGS_part37 + r"""template<bool PB>
#if !OKC_B4FIN
#define OKC_YBF 1
#else
#define OKC_YBF 0
#endif
""" + WGS_part38)
 + CU_shared_65
 + (r"""#if OKC_YBF
""" + WGS_part42 + r"""#else
st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0),wy[h]*w0);
st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0+8),wy[2+h]*w1);
#endif
}
}
#if OKC_B4FIN
{
float q0=0.f,q1=0.f;
if (tok0<cnt) { const float a=wy[0]*w0,b=wy[2]*w1; q0=a*a+b*b; }
if (tok0+1<cnt) { const float a=wy[1]*w0,b=wy[3]*w1; q1=a*a+b*b; }
#pragma unroll
for (int o=4; o<32; o <<= 1) {
q0+=__shfl_xor_sync(0xffffffffu,q0,o);
q1+=__shfl_xor_sync(0xffffffffu,q1,o);
}
if (g==0) {
if (tok0<cnt) p.sspart[(size_t)(jst+tok0)*256+r16]=q0;
if (tok0+1<cnt) p.sspart[(size_t)(jst+tok0+1)*256+r16]=q1;
}
}
#endif
""")
 + CU_wgs_flush_305
 + r"""const int tid=threadIdx.x,warp=WARP_IDX(tid),wg=warp>>2,wp=warp&3,wt=tid&127;
"""
 + CU_shared_290
 + (r"""#if OKC_MFIN&&(OKC_MFP&1)
""" + WGS_part45 + r"""#endif
""" + WGS_part46)
 + CU_shared_41
 + (r"""#if OKC_MFIN&&(OKC_MFP&2)
""" + WGS_part48 + r"""#endif
""" + WGS_part49)
 + CU_wgs_seg_265
 + (WGS_part52)
 + CU_shared_85
 + (r"""#if OKC_SC6W
""" + WGS_part55 + r"""#else
const uint2 scs=*reinterpret_cast<const uint2*>(pc+8192+(wp*32+lane)*8);
#endif
#pragma unroll
for (int lg=0; lg<4; ++lg) {
const uint4 cwg=cwn;
#if !OKC_SC6W
const uint2 scg=scs;
#endif
if (lg<3) {
cwn=*reinterpret_cast<const uint4*>(pc+(((lg+1)*4+wp)*32+lane)*16);
""")
 + CU_shared_172
 + r"""#if OKC_SC6W
const uint32_t sgp=sgs[js];
#else
"""
 + CU_shared_283
 + r"""#endif
"""
 + CU_shared_36
 + r"""#if OKC_MFIN&&(OKC_MFP&1)
else pd=WgsPend{4,u,(OKC_MFP&8) ? (int)(mf_gen(S)*32+S.jE[j]) :-1,0};
#endif
"""
 + CU_wgs_phase_49
 + (WGS_part61)
 + CU_wgs_prefix_274
 + r"""acc+=((uint32_t)wgs_cost(0,S.jC[j])*16u+OKC_WGSU)<<5;
accB+=((uint32_t)wgs_cost(1,S.jC[j])*16u+OKC_WGSUB)<<4;
"""
 + CU_wgs_stage_at_176
 + (WGS_part63)
 + CU_wgs_range_154
 + (WGS_part64)
 + CU_wgs_cta_of_280
 + (WGS_part66)
 + CU_run_phase_24
 + r"""const int tid=threadIdx.x;
"""
 + CU_shared_4
 + (r"""#if OKC_MFIN&&(OKC_MFQ&8)
""" + WGS_part72 + r"""#else
const int gen=*reinterpret_cast<volatile const int*>(p.ctr+3);
#endif
""")
 + CU_shared_217
 + (r"""#if OKC_MFIN&&OKC_WGS&&(OKC_MFQ&8)
""" + WGS_part73 + r"""#else
""")
 + CU_shared_263
 + r"""#endif
"""
 + CU_shared_32
 + r"""#if !(OKC_MFIN&&OKC_WGS&&(OKC_MFQ&4))
"""
 + CU_shared_128
 + r"""#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS&&OKC_B4FIN
{
static_assert(NT==512&&NW==16,"B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
float*red=reinterpret_cast<float*>(xbuf);
const int lane=tid&31,warp=WARP_IDX(tid);
constexpr int SEG=1024,NSEG=HD / SEG;
for (int it=blockIdx.x; it<p.M*NSEG; it+=gridDim.x) {
const int tk=it / NSEG,col=(it % NSEG)*SEG+tid*2;
"""
 + CU_shared_171
 + (
((
r"""#endif
#if B4_EARLY_Y
float2 yv[8];
#pragma unroll
for (int sl=0; sl<8; ++sl) {
const int q=S.pos[tk*8+sl];
yv[sl]=q>=0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf+(size_t)q*HD+col)) : make_float2(0.f,0.f);
}
#endif
{
const int sl=warp>>1,hh=warp&1;
const int q=S.pos[tk*8+sl];
float v=0.f;
if (q>=0) {
const float4 a=__ldcg(reinterpret_cast<const float4*>(p.sspart+(size_t)q*256+hh*128+lane*4));
v=(a.x+a.y)+(a.z+a.w);
}
""" +
CUDA_TPL_105 +
r"""if (lane==0) red[warp]=v;
}
CTA_SYNC();
float2 acc=make_float2(0.f,0.f);
#pragma unroll
for (int sl=0; sl<8; ++sl) {
const int q=S.pos[tk*8+sl];
if (q>=0) {
const float r=p.topk_w[tk*8+sl]*rsqrtf((red[2*sl]+red[2*sl+1])*(1.f / HD)+1e-8f);
#if B4_EARLY_Y
const float2 v=yv[sl];
#else
const float2 v=__ldcg(reinterpret_cast<const float2*>(p.ybuf+(size_t)q*HD+col));
#endif
acc.x+=r*v.x; acc.y+=r*v.y;
}
}
*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)tk*HD+col)=__floats2bfloat162_rn(acc.x,acc.y);
CTA_SYNC();
}
}
#elif OKC_WGS&&OKC_WGSFINSS
#if OKC_YBF
"""
) + WGS_part75 + r"""#if OKC_MFIN&&(OKC_MFP&4)
""" + WGS_part76 + r"""if(tk==blockIdx.x)DBG(4);
#endif
""" + WGS_part77)
 + CU_reuse_shared_6
 + (WGS_part79 + r"""#if !(OKC_MFIN&&(OKC_MFP&4))
CTA_SYNC();
#endif
}
}
#else
""")
)
 + CU_shared_248
 + CU_shared_171
 + r"""if (tk==blockIdx.x) DBG(4);
#endif
"""
 + CU_shared_267
 + CU_shared_48
 + CU_shared_90
 + CU_shared_48
 + CU_shared_143
 + r"""#endif
"""
 + CU_shared_16
 + (r"""const size_t ring=(size_t)okc::WGS_NS*okc::UNIT_BYTES+(size_t)okc::WGS_NX*okc::WGS_XS;
#if OKC_WGSFINSS&&OKC_YBF&&!OKC_B4FIN
""" + WGS_part80 + r"""#else
return base+ring;
#endif
""")
 + CU_okc_set_pdl_149
 + (WGS_part82)
 + CU_okc_run_25
 + r"""#if OKC_WGS
p.mfl=ib+8+1024+okc::EMAX;
#else
p.mfl=nullptr;
#endif
p.ybuf=p.ss+okc::EMAX;
#if OKC_WGS&&OKC_B4FIN
TORCH_CHECK(x.size(0)<=32&&x.size(0)*8<=okc::EMAX-64,"B4FIN build is for M <= 32");
p.sspart=p.ybuf+(size_t)(okc::EMAX-64)*okc::HD;
#else
p.sspart=nullptr;
#endif
"""
 + CU_shared_173
 + r"""#if OKC_MFIN
p.xready=p.mfl+okc::MF_XR;
#endif
"""
 + CU_shared_298
 + (r"""#if OKC_MFIN
p.doneAs=p.mfl+okc::MF_DA;
#endif
""" + WGS_part90)
 + CU_shared_45
)
MOE_CPP_SRC='\n#include <torch/extension.h>\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\nvoid okc_set_pdl(int64_t on);\nstd::vector<int64_t> okc_attrs();\n'
_MOE=None
_MOE_B4=None
_MOE_TINY=None
_MOE_TINY2=None
_MOE_MID=None
MOE_DEFINES=('-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1')
MOE_TINY_DEFINES=('-DOKC_NW=8','-DOKC_TINY=1','-DOKC_EPI4=0','-DOKC_FAST1=2','-DOKC_L2H=0','-DOKC_NACC=4','-DOKC_UWARP=0','-DOKC_WS=1','-DOKC_WSB=1','-DOKC_WSBL=2','-DOKC_WSBLK=2')
MOE_TINY_MAX_M=4
MOE_TINY2_DEFINES=('-DOKC_NW=8','-DOKC_TINY=1','-DOKC_CPF=0','-DOKC_EPI4=0','-DOKC_FAST1=2','-DOKC_NACC=4','-DOKC_UWARP=0','-DOKC_WS=1','-DOKC_WSB=1','-DOKC_WSBL=2','-DOKC_WSBLK=1','-DOKC_FINPF=1')
MOE_TINY2_MAX_M=8
MOE_MID_DEFINES=('-DOKC_NW=8','-DOKC_TINY=1','-DOKC_SPLIT=1','-DOKC_CPF=0','-DOKC_EPI4=0','-DOKC_FAST1=2','-DOKC_NACC=4','-DOKC_UWARP=0','-DOKC_WS=1','-DOKC_WSB=1','-DOKC_WSBL=2','-DOKC_WSBLK=2','-DOKC_FINPF=1')
MOE_MID_MAX_M=16
_MA_PRMT_SCALES=True
_MA_SFX_IF_PRMT=('-DOKC_PRMTSC=1',)
def _ma_scales_prmt_exact(*sfs):
 for sf in sfs:
  b=sf.contiguous().view(torch.uint8)
  if bool(((b<8)|(b>126)).any()):
   return False
 return True
MOE_HAS_PDL=True
SC6_WGS=True
_MA_SC6W=False
_MA_SFX=()
_MA_EXTS={}
_MA_ALT_SRCS={}
_MA_MAIN_NS=3
_MA_PDL=False
def _ma_ext(defines=None):
 defines=tuple(MOE_DEFINES if defines is None else defines)
 if _MA_SC6W and '-DOKC_WGS=1' in defines and('-DOKC_SC6W=1' not in defines)and('-DOKC_SC6OFF=1' not in defines):
  defines=defines+('-DOKC_SC6W=1',)
 if DQ7 and '-DOKC_DQ7=1' not in defines:
  defines=defines+('-DOKC_DQ7=1',)
 if defines not in _MA_EXTS:
  src=MOE_CUDA_SRC
  defs=[d for d in defines if not d.startswith('@')]
  for d in defines:
   if d.startswith('@'):
    src=_MA_ALT_SRCS[d[1:]]
  major,minor=torch.cuda.get_device_capability()
  arch= f'{major}{minor}'+('a' if major==9 else '')
  tag='_'.join((d.replace('=','').replace('-D','').replace('@','src').lower()for d in defines))or 'main'
  import hashlib as _native_build_hash
  source_tag=_native_build_hash.md5((MOE_CPP_SRC+src+repr((defines,_MA_MAIN_NS))).encode()).hexdigest()[:16]
  _MA_EXTS[defines]=load_inline(name=f'glue_moe_{source_tag}_sm{arch}',cpp_sources=MOE_CPP_SRC,cuda_sources=src,functions=['okc_run','okc_set_pdl']+(['okc_attrs']if 'okc_attrs' in src else[]),extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}','-lineinfo',*([]if any((d.startswith('-DOKC_NS=')for d in defs))else[f'-DOKC_NS={(_MA_MAIN_NS if major >= 9 else 1)}']), f'-DOKC_FNST={(4 if major >= 9 else 3)}',*([]if any((d.startswith('-DOKC_NSF=')for d in defs))else[f'-DOKC_NSF={(3 if major >= 9 else 1)}']),*defs],verbose=False)
  _MA_EXTS[defines].okc_set_pdl(1 if _MA_PDL else 0)
 return _MA_EXTS[defines]
def _moe_build(defines):
 ext=_ma_ext(tuple(defines)+tuple(_MA_SFX))
 if MOE_HAS_PDL:
  ext.okc_set_pdl(0)
 return ext
def _moe(M=None):
 global _MOE,_MOE_TINY,_MOE_TINY2,_MOE_MID,_MOE_B4
 if M is not None and MOE_TINY_DEFINES and(M<=MOE_TINY_MAX_M):
  if _MOE_TINY is None:
   _MOE_TINY=_moe_build(MOE_TINY_DEFINES)
  return _MOE_TINY
 if M is not None and _moe_tiny2_ok()and(M<=MOE_TINY2_MAX_M):
  if _MOE_TINY2 is None:
   _MOE_TINY2=_moe_build(MOE_TINY2_DEFINES)
  return _MOE_TINY2
 if M is not None and MOE_MID_DEFINES and(M<=MOE_MID_MAX_M):
  if _MOE_MID is None:
   _MOE_MID=_moe_build(MOE_MID_DEFINES)
  return _MOE_MID
 if M is not None and 16<M<=32 and('_main_defines' in globals())and(tuple(_main_defines(_MA_SFX))==tuple(MOE_DEFINES)):
  if _MOE_B4 is None:
   _MOE_B4=_moe_build(tuple(MOE_DEFINES)+('-DOKC_B4FIN=1',))
  return _MOE_B4
 if _MOE is None:
  _MOE=_moe_build(_main_defines(_MA_SFX)if '_main_defines' in globals()else MOE_DEFINES)
 return _MOE
def _moe_mid():
 global _MOE_MID
 if MOE_MID_DEFINES and _MOE_MID is None:
  _MOE_MID=_moe_build(MOE_MID_DEFINES)
 return _MOE_MID
def _moe_tiny2_ok():
 return bool(MOE_TINY2_DEFINES)and(bool(_MA_SFX)or '-DOKC_WGS=1' not in tuple(MOE_TINY2_DEFINES))
def _moe_tiny2():
 global _MOE_TINY2
 if _moe_tiny2_ok()and _MOE_TINY2 is None:
  _MOE_TINY2=_moe_build(MOE_TINY2_DEFINES)
 return _MOE_TINY2
def _moe_tiny():
 global _MOE_TINY
 if MOE_TINY_DEFINES and _MOE_TINY is None:
  _MOE_TINY=_moe_build(MOE_TINY_DEFINES)
 return _MOE_TINY
_REG_HJ=[(0,0),(1,0),(0,2),(1,2)]
DQ7=True
def _stored_pos():
 pos={}
 for R in range(4):
  for up in range(2):
   outb={0:6+16*up,1:7+16*up,2:8+16*up,3:15+16*up}
   for b,o in outb.items():
    if DQ7:
     d=(0,28,22,18 if b==2 else 26)[R]
    elif R==0:
     d=0
    elif R==1:
     d=6
    elif R==2:
     d=10
    else:
     d=4 if b==0 else 28
    pos[R,up,b]=(o+d)%32
 assert sorted(pos.values())==list(range(32))
 return pos
_POS=_stored_pos()
def _pack_codes(codes,rows):
 c=codes.index_select(0,rows)
 R=c.shape[0]
 nib=torch.stack((c&15,c>>4),-1).reshape(R,-1)
 nb=R//16
 n=nib.view(nb,2,8,8,8,4,4,4)
 n=n.permute(0,3,4,2,5,6,1,7).to(torch.int64)
 word=torch.zeros(n.shape[:-2],dtype=torch.int64,device=codes.device)
 for Rg,(h,j0)in enumerate(_REG_HJ):
  for up in range(2):
   code=n[...,h,j0+up]
   for b in range(4):
    word|=(code>>b&1)<<_POS[Rg,up,b]
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 return word.contiguous().view(-1)
def _pack_scales(sf,rows):
 s=sf.view(torch.uint8).index_select(0,rows)
 R=s.shape[0]
 nb=R//16
 s=s.view(nb,2,8,8,8,4)
 s=s.permute(0,3,2,5,4,1)
 return s.contiguous().view(-1)
def _sc6_ok(*sfs):
 for sf in sfs:
  b=sf.contiguous().view(torch.uint8)
  if bool(((b<64)|(b>127)).any()):
   return False
 return True
def _sc6_wgs(s):
 lead=s.shape[:-1]
 v=s.view(*lead,128,8).to(torch.int32)-64
 assert int(v.min())>=0 and int(v.max())<=63
 v6,v7=(v[...,6],v[...,7])
 piece=[v6>>0&3,v6>>2&3,v6>>4&3,v7&3,v7>>2&3,v7>>4&3]
 wb=torch.stack([v[...,n]<<2|piece[n]for n in range(4)],-1).to(torch.uint8)
 hb=torch.stack([v[...,4+n]<<2|piece[4+n]for n in range(2)],-1).to(torch.uint8)
 return torch.cat([wb.reshape(*lead,512),hb.reshape(*lead,256)],-1).contiguous()
def _fat_order(codes,scales):
 nub=codes.numel()//(16*8*8*32*4)
 c=codes.view(nub,16,8,2,4,32,4).permute(0,2,3,1,4,5,6).contiguous()
 c=c.view(torch.uint8).view(nub,16,32768)
 s=scales.view(nub,16,8,32,2,4,2).permute(0,2,4,1,3,5,6).contiguous().view(nub,16,4096)
 return torch.cat([c,s],dim=2).contiguous().view(-1)
def _unit_order(codes,scales):
 nblk=codes.numel()//(8*8*32*4)
 c=codes.contiguous().view(torch.uint8).view(nblk,32768)
 s=scales.contiguous().view(nblk,4096)
 return torch.cat([c,s],dim=1).contiguous().view(-1)
def _pack_codes_nat(codes,rows):
 c=codes.index_select(0,rows)
 R=c.shape[0]
 nib=torch.stack((c&15,c>>4),-1).reshape(R,-1)
 nb=R//16
 n=nib.view(nb,2,8,8,8,4,2,4,2)
 n=n.permute(0,3,4,2,7,5,1,6,8).to(torch.int64)
 word=torch.zeros(n.shape[:-3],dtype=torch.int64,device=codes.device)
 for Rg,(h,q)in enumerate(((0,0),(1,0),(0,1),(1,1))):
  for up in range(2):
   code=n[...,h,q,up]
   for b in range(4):
    word|=(code>>b&1)<<_POS[Rg,up,b]
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 return word.contiguous().view(-1)
def _kperm_src():
 p=torch.arange(256)
 s,c=(p>>4,p&15)
 lg,j,t,i=(s>>2,s&3,c>>1&3,c&1|c>>3<<1)
 k=16*(4*t+j)+4*lg+i
 assert sorted(k.tolist())==list(range(256))
 return k
def _kperm_codes(codes):
 R,K=(codes.shape[0],codes.shape[1]*2)
 nib=torch.stack((codes&15,codes>>4),-1).reshape(R,K//256,256)
 nib=nib.index_select(2,_kperm_src().to(codes.device)).reshape(R,K//2,2)
 return(nib[...,0]|nib[...,1]<<4).contiguous()
def _kperm_rows(rowsA):
 r=rowsA.view(-1,2,8)
 gate,up=(r[:,0,:].reshape(-1),r[:,1,:].reshape(-1))
 P=torch.arange(gate.numel(),device=rowsA.device)
 cm=(P>>8)*256+_kperm_src().to(rowsA.device)[P&255]
 return torch.stack((gate.index_select(0,cm).view(-1,8),up.index_select(0,cm).view(-1,8)),1).reshape(-1)
def _wgs_copy(codes,sf,rows,sc6=False):
 wn=_pack_codes_nat(_kperm_codes(codes),rows)
 R=rows.numel()
 nb,nub=(R//16,R//256)
 w=wn.view(nb,8,8,8,4,4)
 w=w.permute(0,1,2,5,3,4).contiguous().view(nb,256,32)
 w=w.view(nub,4,4,16,4,4,32)
 w=w.permute(0,3,1,4,2,6,5).contiguous()
 cb=w.view(torch.uint8).view(nub,16,4,8192)
 s=sf.view(torch.uint8).index_select(0,rows)
 s=s.view(nub,4,4,2,8,16,4,4)
 s=s.permute(0,5,1,2,4,6,7,3).contiguous().view(nub,16,4,1024)
 if sc6:
  s=_sc6_wgs(s)
 return torch.cat([cb,s],dim=3).contiguous().view(-1)
MAIN_FALLBACK_DEFINES=('-DOKC_CPF=0','-DOKC_CPFF=0','-DOKC_DYNK=7','-DOKC_EARLYN=2','-DOKC_EPI4=0','-DOKC_FCOSTB=35','-DOKC_FCOSTBB=36','-DOKC_FINCOL=0','-DOKC_FPF=5')
def _main_defines(sfx):
 if not sfx and '-DOKC_WGS=1' in tuple(MOE_DEFINES):
  return MAIN_FALLBACK_DEFINES
 return MOE_DEFINES
def _wgs_on():
 return any(('-DOKC_WGS=1' in tuple(d)for d in(MOE_DEFINES,MOE_TINY_DEFINES,MOE_TINY2_DEFINES,MOE_MID_DEFINES)))
bfp__SK2_DELAY=int(os.environ.get('SK2_DELAY_ESC','0'))
bfp_CUDA_SRC=(
CU_reuse_ldsm_x4_2
 + r"""@@MBAR@@
"""
 + CU_reuse_okc_spin_trap_34
 + r"""@@BODY@@
"""
)
bfp_MBAR_HELPERS=(
CU_reuse_mbar_init_1
 + r"""  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
"""
 + CU_reuse_mbar_wait_cluster_12
)
bfp_WG_HELPERS='\n// ---------------------------------------------------------------- wgmma helpers (sm_90a)\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\n// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)\n__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32;       // SBO\n  d |= (uint64_t)1 << 62;                 // 128B swizzle\n  return d;\n}\n\n\n'
def bfp_wgmma_defs(bns):
 out=[]
 for bn in bns:
  nacc=bn//2
  regs=', '.join((f'%{i}'for i in range(nacc)))
  a0=nacc
  cons=', '.join((f'"+f"(d[{i}])'for i in range(nacc)))
  pi=a0+5
  out.append(f'\ntemplate <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\nwgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n  asm volatile("{{\\n"\n      ".reg .pred p;\\n"\n      "setp.ne.b32 p, %{pi}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n      "{{{regs}}}, {{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n"\n      "}}\\n"\n      : {cons}\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n}}')
 return '\n'.join(out)
bfp_TMA_SRC=(
(
r"""template<int MT,int RG,int WS,int KS,int NSTAGE,bool COMP,bool HL,bool WGM,typename OutT>
__global__ void __launch_bounds__((RG*WS+1)*32,1)
skinny_tma_kernel(const uint4*__restrict__ Wp,const __nv_bfloat16*__restrict__ x,
OutT*__restrict__ out,float*__restrict__ ws,int*__restrict__ counters,
const int2*__restrict__ ptab,int pmax,uint32_t base4,
int M,int N,int Kp,int Kx,int splits,int nrg,int dist,int dg) {
constexpr int NW=RG*WS;
constexpr int NC=NW*32;
constexpr int TOK=MT*8;
constexpr int TOKP=TOK+1;
constexpr int CHUNK=COMP ? (KS / 4)*1536 : KS*512*(HL ? 2 : 1);
constexpr int SLOT=NW*CHUNK;
extern __shared__ __align__(128) unsigned char smem_raw[];
constexpr int XP=4;
const uint32_t sb=(uint32_t)__cvta_generic_to_shared(smem_raw);
const uint32_t full0=sb,empty0=sb+NSTAGE*8,xbar0=sb+2*NSTAGE*8;
const uint32_t ring=sb+256;
const int Kc=Kp / splits;
const int XS=Kc+8;
const size_t x_off=WGM ? (size_t)((((sb+256u+(uint32_t)(NSTAGE*SLOT))+1023u)&~1023u)-sb)
: (size_t)256+NSTAGE*SLOT;
const size_t x_bytes=WGM ? (size_t)Kc*TOK*2 : (((size_t)M*XS*2+16+15)&~(size_t)15);
__nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(smem_raw+x_off);
float*red=reinterpret_cast<float*>(smem_raw+x_off+x_bytes);
int2*ptab_s=reinterpret_cast<int2*>(red+NW*16*TOKP+((NW*16*TOKP)&1));
const int lane=threadIdx.x&31;
const int warp=threadIdx.x>>5;
const int rb=blockIdx.x;
const int sp=blockIdx.y;
const int k0=sp*Kc;
const int S=Kp>>4;
const int NS=Kc / (16*WS);
const int nst=NS / KS;
const char*wsrc=reinterpret_cast<const char*>(Wp)+
(WS==1 ? ((size_t)blockIdx.x*(S / KS)+(size_t)blockIdx.y*nst) : (size_t)(blockIdx.y*gridDim.x+blockIdx.x)*nst)*SLOT;
if (threadIdx.x==0) {
for (int i=0; i<NSTAGE; ++i) {
mbar_init(full0+8*i,1);
mbar_init(empty0+8*i,NW);
}
for (int i=0; i<XP; ++i) mbar_init(xbar0+8*i,NC);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
for (int st=0; st<NSTAGE&&st<nst; ++st) {
mbar_expect_tx(full0+8*st,SLOT);
bulk_g2s(ring+st*SLOT,wsrc+(size_t)st*SLOT,SLOT,full0+8*st);
}
}
if (!WGM&&threadIdx.x<4) reinterpret_cast<uint32_t*>(xs+M*XS)[threadIdx.x]=0u;
__syncthreads();
if (warp==NW) {
const int st0=NSTAGE<nst ? NSTAGE : nst;
for (int st=st0; st<nst; ++st) {
const int slot=st % NSTAGE;
if (st>=NSTAGE) mbar_wait(empty0+8*slot,((st / NSTAGE)-1)&1);
const uint32_t dst=ring+slot*SLOT;
const char*src=wsrc+(size_t)st*SLOT;
if (lane==0) {
mbar_expect_tx(full0+8*slot,SLOT);
bulk_g2s(dst,src,SLOT,full0+8*slot);
}
}
return;
}
const int rg=rb*RG+warp % RG;
const int wsub=warp / RG;
if (threadIdx.x==0&&splits>1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters+rb));
if (COMP&&dg<2) {
const int cta=blockIdx.y*gridDim.x+blockIdx.x;
const char*src=reinterpret_cast<const char*>(ptab+(size_t)cta*pmax);
const uint32_t dst=(uint32_t)__cvta_generic_to_shared(ptab_s);
for (int i=threadIdx.x; i<pmax / 2; i+=NC)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst+i*16),"l"(src+i*16) : "memory");
}
if (dg<2) {
const int kx0=k0 % Kx;
const int pch=Kc / 8 / XP;
const uint32_t xs_s=(uint32_t)__cvta_generic_to_shared(xs);
for (int p=0; p<XP; ++p) {
if constexpr (WGM) {
for (int idx=threadIdx.x; idx<TOK*pch; idx+=NC) {
int t=idx / pch,c=p*pch+(idx-t*pch);
const uint32_t dst=xs_s+(uint32_t)((((c>>3)*TOK+t)<<7)+((((c&7) ^ (t&7)))<<4));
const __nv_bfloat16*src=x+(size_t)(t<M ? t : 0)*Kx+kx0+c*8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst),"l"(src),"r"(t<M ? 16 : 0) : "memory");
}
} else {
for (int idx=threadIdx.x; idx<M*pch; idx+=NC) {
int t=idx / pch,c=p*pch+(idx-t*pch);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
"r"(xs_s+(uint32_t)((t*XS+c*8)*2)),"l"(x+(size_t)t*Kx+kx0+c*8) : "memory");
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0+8*p) : "memory");
}
}
int xp_ready=-1;
const int kpart=Kc / XP;
float acc[MT][4];
#pragma unroll
for (int j=0; j<MT; ++j) acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.f;
float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
for (int q=0; q<(WGM ? TOK / 2 : 1); ++q) wacc[q]=0.f;
uint32_t afrag[2][4];
const uint32_t xs_base=(uint32_t)__cvta_generic_to_shared(xs);
const int lrow=lane&7,lmat=lane>>3;
const int kw0=wsub*NS*16;
const uint32_t zero_row=xs_base+(uint32_t)(M*XS*2);
uint32_t xs_row[MT];
uint32_t xs_adv[MT];
#pragma unroll
for (int j=0; j<MT; ++j) {
const int t=j*8+lrow;
xs_row[j]=t<M ? xs_base+(uint32_t)((t*XS+kw0+lmat*8)*2) : zero_row;
xs_adv[j]=t<M ? 32u : 0u;
}
for (int st=0; st<nst; ++st) {
const int slot=st % NSTAGE;
{
const int need=(kw0+(st+1)*KS*16-1) / kpart;
if (need>xp_ready&&dg<2) {
mbar_wait(xbar0+8*need,0);
xp_ready=need;
if constexpr (WGM) fence_async_smem();
}
}
mbar_wait(full0+8*slot,(st / NSTAGE)&1);
constexpr int NL=CHUNK / 512;
uint4 wr[NL];
{
const uint32_t src=ring+slot*SLOT+warp*CHUNK+lane*16;
#pragma unroll
for (int q=0; q<NL; ++q)
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x),"=r"(wr[q].y),"=r"(wr[q].z),"=r"(wr[q].w) : "r"(src+q*512));
}
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
if (dg==3) {
if (wr[0].x==0x9e3779b9u&&wr[NL-1].w==0x7f4a7c15u) acc[0][0]+=1.f;
continue;
}
if constexpr (!COMP&&HL) {
#pragma unroll
for (int j2=0; j2<KS; j2+=2) {
const uint4 h0=wr[2*j2],l0=wr[2*j2+1],h1=wr[2*j2+2],l1=wr[2*j2+3];
"""
 + CU_reuse_shared_70
 + r"""mma_bf16(acc[j],h0.x,h0.y,h0.z,h0.w,b[j][0],b[j][1]);
mma_bf16(acc[j],l0.x,l0.y,l0.z,l0.w,b[j][0],b[j][1]);
mma_bf16(acc[j],h1.x,h1.y,h1.z,h1.w,b[j][2],b[j][3]);
mma_bf16(acc[j],l1.x,l1.y,l1.z,l1.w,b[j][2],b[j][3]);
}
}
} else if constexpr (!COMP) {
#pragma unroll
for (int j2=0; j2<KS; j2+=2) {
const uint4 a0=wr[j2],a1=wr[j2+1];
"""
 + CU_reuse_shared_70
 + (
r"""mma_bf16(acc[j],a0.x,a0.y,a0.z,a0.w,b[j][0],b[j][1]);
mma_bf16(acc[j],a1.x,a1.y,a1.z,a1.w,b[j][2],b[j][3]);
}
}
} else if constexpr (WGM) {
#pragma unroll
for (int u=0; u<KS / 4; ++u) {
const uint4 L0=wr[3*u],L1=wr[3*u+1],C=wr[3*u+2];
const int kl=kw0+(st*KS+u*4)*16;
const uint32_t xt=xs_base+(uint32_t)((kl>>6)*TOK*128);
#pragma unroll
for (int j=0; j<4; ++j) {
uint32_t*af=afrag[j&1];
decode8(j<2 ? (j==0 ? L0.x : L0.z) : (j==2 ? L1.x : L1.z),
j<2 ? (j==0 ? L0.y : L0.w) : (j==2 ? L1.y : L1.w),
j==0 ? C.x : j==1 ? C.y : j==2 ? C.z : C.w,base4,af);
#pragma unroll
for (int q=0; q<TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
wg_fence();
wgmma_bn<TOK>(wacc,af[0],af[1],af[2],af[3],make_desc_sw128(xt+j*32));
""" +
CUDA_TPL_100 +
r"""} else {
#pragma unroll
for (int u=0; u<KS / 4; ++u) {
const uint4 L0=wr[3*u],L1=wr[3*u+1],C=wr[3*u+2];
uint32_t a[16];
decode8(L0.x,L0.y,C.x,base4,a+0);
decode8(L0.z,L0.w,C.y,base4,a+4);
decode8(L1.x,L1.y,C.z,base4,a+8);
decode8(L1.z,L1.w,C.w,base4,a+12);
const int s=st*KS+u*4;
#pragma unroll
for (int h=0; h<2; ++h) {
uint32_t b[MT][4];
#pragma unroll
for (int j=0; j<MT; ++j)
ldsm_x4(xs_row[j]+xs_adv[j]*(uint32_t)(s+2*h),b[j][0],b[j][1],b[j][2],b[j][3]);
#pragma unroll
for (int j=0; j<MT; ++j) {
const uint32_t*a0=a+8*h;
mma_bf16(acc[j],a0[0],a0[1],a0[2],a0[3],b[j][0],b[j][1]);
mma_bf16(acc[j],a0[4],a0[5],a0[6],a0[7],b[j][2],b[j][3]);
}
}
}
}
}
if constexpr (WGM) {
wg_wait<0>();
#pragma unroll
for (int q=0; q<TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
}
if constexpr (WGM) {
#pragma unroll
for (int j=0; j<MT; ++j) { acc[j][0]=wacc[4*j]; acc[j][1]=wacc[4*j+1]; acc[j][2]=wacc[4*j+2]; acc[j][3]=wacc[4*j+3]; }
}
if (dg>=1) {
if (acc[0][0]==1.2345e-30f) out[threadIdx.x]=cvt_out<OutT>(acc[0][1]);
return;
}
{
const int g=lane>>2,t=lane&3;
float*r=red+warp*16*TOKP;
#pragma unroll
for (int j=0; j<MT; ++j) {
r[g*TOKP+j*8+2*t]=acc[j][0];
r[g*TOKP+j*8+2*t+1]=acc[j][1];
r[(g+8)*TOKP+j*8+2*t]=acc[j][2];
r[(g+8)*TOKP+j*8+2*t+1]=acc[j][3];
}
}
if constexpr (COMP) {
mbar_wait(xbar0+8*(XP-1),0);
named_bar(1,NC);
const int cnt=ptab_s[0].x;
for (int p=1+warp; p<=cnt; p+=NW) {
const int2 e=ptab_s[p];
const int rl=e.x>>16,kl=e.x&0xFFFF;
const float d=__int_as_float(e.y);
float*r=red+((rl>>4)*16+(rl&15))*TOKP;
for (int t=lane; t<M; t+=32) {
float xv;
if constexpr (WGM) {
const int c=kl>>3;
xv=__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
reinterpret_cast<const unsigned char*>(xs)+(((c>>3)*TOK+t)<<7)+(((c&7) ^ (t&7))<<4)+(kl&7)*2));
} else {
xv=__bfloat162float(xs[t*XS+kl]);
}
atomicAdd(r+t,xv*d);
}
}
}
named_bar(1,NC);
const int rows=RG*16;
const int row0=rb*rows;
if (splits==1) {
"""
)
 + CU_reuse_shared_74
 + r"""out[(size_t)t*N+row0+rr]=cvt_out<OutT>(v);
}
return;
}
"""
 + CU_reuse_shared_74
 + r"""__stcg(ws+((size_t)sp*M+t)*N+row0+rr,v);
}
__threadfence();
named_bar(1,NC);
__shared__ int s_last;
if (threadIdx.x==0) {
const int old=atomicAdd(counters+rb,1);
s_last=(old % splits)==splits-1;
if (dist) {
const int target=(old / splits+1)*splits;
okc_spin_ge(counters+rb,target,20);
}
}
named_bar(1,NC);
if (dist||s_last) {
__threadfence();
{
const int r4n=rows / 4;
const int nch=M*r4n;
const int c_lo=dist ? (int)(((long long)sp*nch) / splits) : 0;
const int c_hi=dist ? (int)(((long long)(sp+1)*nch) / splits) : nch;
for (int c0=c_lo+threadIdx.x; c0<c_hi; c0+=2*NC) {
float4 acc4[2];
int tt[2],rr[2];
#pragma unroll
for (int u=0; u<2; ++u) {
const int c=c0+u*NC;
tt[u]=c / r4n; rr[u]=(c-tt[u]*r4n)*4;
acc4[u]=make_float4(0.f,0.f,0.f,0.f);
}
for (int q=0; q<splits; q+=4) {
float4 v[2][4];
#pragma unroll
for (int u=0; u<2; ++u)
#pragma unroll
for (int qq=0; qq<4; ++qq) {
v[u][qq]=make_float4(0.f,0.f,0.f,0.f);
if (c0+u*NC<c_hi&&q+qq<splits)
v[u][qq]=__ldcg(reinterpret_cast<const float4*>(ws+((size_t)(q+qq)*M+tt[u])*N+row0+rr[u]));
}
#pragma unroll
for (int u=0; u<2; ++u)
#pragma unroll
for (int qq=0; qq<4; ++qq) {
acc4[u].x+=v[u][qq].x; acc4[u].y+=v[u][qq].y; acc4[u].z+=v[u][qq].z; acc4[u].w+=v[u][qq].w;
}
}
#pragma unroll
for (int u=0; u<2; ++u) {
if (c0+u*NC<c_hi) {
OutT*o=out+(size_t)tt[u]*N+row0+rr[u];
o[0]=cvt_out<OutT>(acc4[u].x); o[1]=cvt_out<OutT>(acc4[u].y);
o[2]=cvt_out<OutT>(acc4[u].z); o[3]=cvt_out<OutT>(acc4[u].w);
}
}
}
}
}
}
template<int MT,int RG,int WS,int KS,int NSTAGE,bool COMP,bool HL,bool WGM,typename OutT>
static void launch_tma(const at::Tensor&Wp,const at::Tensor&x,at::Tensor&out,
at::Tensor&ws,at::Tensor&counters,const at::Tensor&ptab,int64_t pmax,
int64_t base4,int M,int N,int Kp,int Kx,int splits,int nrg,int dg) {
constexpr int NW=RG*WS;
constexpr int CHUNK=COMP ? (KS / 4)*1536 : KS*512*(HL ? 2 : 1);
int Kc=Kp / splits;
size_t x_bytes=WGM ? (size_t)Kc*MT*8*2+1024 : (((size_t)M*(Kc+8)*2+16+15)&~(size_t)15);
size_t smem=256+(size_t)NSTAGE*NW*CHUNK+x_bytes+(size_t)NW*16*(MT*8+1)*4+8+(size_t)pmax*8;
auto kern=skinny_tma_kernel<MT,RG,WS,KS,NSTAGE,COMP,HL,WGM,OutT>;
static bool attr_done=false;
if (!attr_done) {
int dev=0,optin=0;
cudaGetDevice(&dev);
"""
)
 + CU_shared_204
 + (
r"""dim3 grid(N / (RG*16),splits);
int dev=0,nsm=0,per_sm=0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kern,(NW+1)*32,smem);
const int dist=(int)(grid.x*grid.y)<=per_sm*nsm ? 1 : 0;
kern<<<grid,(NW+1)*32,smem,at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint4*>(Wp.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
""" +
CUDA_TPL_84 +
r"""reinterpret_cast<const int2*>(ptab.data_ptr()),(int)pmax,(uint32_t)base4,
M,N,Kp,Kx,splits,nrg,dist,dg);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void @@TMA_NAME@@(at::Tensor Wp,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor counters,
at::Tensor ptab,int64_t pmax,int64_t base4,
int64_t M,int64_t N,int64_t Kp,int64_t Kx,int64_t splits,int64_t mt,int64_t rg,int64_t wsn,
int64_t comp,int64_t nrg,int64_t ks,int64_t dg) {
bool out_f32=out.scalar_type()==at::kFloat;
@@TMA_DISPATCH@@
TORCH_CHECK(false,"skinny_tma: no config");
}
"""
)
)
bfp_MAP_SRC=CUDA_shared1
bfp_GEMM_SRC=(
r"""@@WGMMA_SS_DEFS@@
template<int NWG,int BN,int STAGES,bool AS,typename OutT>
__global__ void __launch_bounds__(NWG*128+128,1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA,const __grid_constant__ CUtensorMap mapB,
const uint8_t*__restrict__ Wst,
OutT*__restrict__ out,float*__restrict__ ws,int*__restrict__ counters,
int M,int N,int Kp,int Kx,int splits) {
constexpr int BM=NWG*64;
constexpr int A_BYTES=BM*128;
constexpr int B_BYTES=BN*128;
constexpr int ST_BYTES=A_BYTES+B_BYTES;
constexpr int NACC=BN / 2;
constexpr int NT=NWG*128;
"""
 + CU_shared_259
 + (
r"""const uint32_t bars=sbase+STAGES*ST_BYTES;
const uint32_t full0=bars,empty0=bars+8*STAGES;
const int tid=threadIdx.x;
const int warp=tid>>5,lane=tid&31;
const int rb=blockIdx.x,sp=blockIdx.y;
const int nkb_all=Kp>>6;
const int kb0=(int)(((long long)sp*nkb_all) / splits);
const int kb1=(int)(((long long)(sp+1)*nkb_all) / splits);
const int nkb=kb1-kb0;
if (tid==0) {
for (int i=0; i<STAGES; ++i) { mbar_init(full0+8*i,1); mbar_init(empty0+8*i,NWG); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (splits>1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters+rb));
}
__syncthreads();
if (warp>=NWG*4) {
if (warp==NWG*4&&lane==0) {
asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
for (int i=0; i<nkb; ++i) {
const int slot=i % STAGES;
if (i>=STAGES) mbar_wait(empty0+8*slot,((i / STAGES)-1)&1);
mbar_expect_tx(full0+8*slot,ST_BYTES);
const int kg=(kb0+i)*64;
if constexpr (AS)
bulk_g2s(sbase+slot*ST_BYTES,Wst+((size_t)rb*nkb_all+kb0+i)*A_BYTES,A_BYTES,full0+8*slot);
else
tma_load_2d_ef(sbase+slot*ST_BYTES,&mapA,full0+8*slot,kg,rb*BM);
tma_load_2d_el(sbase+slot*ST_BYTES+A_BYTES,&mapB,full0+8*slot,kg % Kx,0);
}
}
return;
}
const int wg=warp>>2;
float acc[NACC];
#pragma unroll
for (int i=0; i<NACC; ++i) acc[i]=0.f;
for (int i=0; i<nkb; ++i) {
const int slot=i % STAGES;
mbar_wait(full0+8*slot,(i / STAGES)&1);
const uint32_t a_st=sbase+slot*ST_BYTES+wg*(64*128);
const uint32_t b_st=sbase+slot*ST_BYTES+A_BYTES;
""" +
CUDA_TPL_05 +
r"""wg_fence();
#pragma unroll
for (int j=0; j<4; ++j)
wgmma_ss<BN>(acc,make_desc_sw128(a_st+j*32),make_desc_sw128(b_st+j*32));
wg_commit();
wg_wait<1>();
""" +
CUDA_TPL_05 +
r"""if (i>0&&(tid&127)==0) mbar_arrive(empty0+8*((i-1) % STAGES));
}
wg_wait<0>();
""" +
CUDA_TPL_05 +
r"""const int g=lane>>2,t4=lane&3;
const int row_w=rb*BM+(warp&3)*16+wg*64;
if (splits==1) {
#pragma unroll
for (int j=0; j<BN / 8; ++j) {
const int t0=8*j+2*t4;
if (t0<M) {
out[(size_t)t0*N+row_w+g]=cvt_out<OutT>(acc[4*j]);
out[(size_t)t0*N+row_w+g+8]=cvt_out<OutT>(acc[4*j+2]);
}
if (t0+1<M) {
out[(size_t)(t0+1)*N+row_w+g]=cvt_out<OutT>(acc[4*j+1]);
out[(size_t)(t0+1)*N+row_w+g+8]=cvt_out<OutT>(acc[4*j+3]);
}
}
return;
}
{
float4*wsp=reinterpret_cast<float4*>(ws)+(size_t)(rb*splits+sp)*(NACC / 4)*NT;
"""
)
 + CU_shared_257
 + r"""int old=atomicAdd(counters+rb,1);
int target=(old / splits+1)*splits;
okc_spin_ge(counters+rb,target,32);
}
named_bar(1,NT);
__threadfence();
const int j0=(int)(((long long)sp*(NACC / 4)) / splits);
const int j1=(int)(((long long)(sp+1)*(NACC / 4)) / splits);
const float4*base=reinterpret_cast<const float4*>(ws)+(size_t)rb*splits*(NACC / 4)*NT;
for (int j=j0; j<j1; ++j) {
float4 s=make_float4(0.f,0.f,0.f,0.f);
int q=0;
for (; q+4<=splits; q+=4) {
float4 v0=__ldcg(base+((size_t)(q+0)*(NACC / 4)+j)*NT+tid);
float4 v1=__ldcg(base+((size_t)(q+1)*(NACC / 4)+j)*NT+tid);
float4 v2=__ldcg(base+((size_t)(q+2)*(NACC / 4)+j)*NT+tid);
float4 v3=__ldcg(base+((size_t)(q+3)*(NACC / 4)+j)*NT+tid);
s.x+=v0.x+v1.x+v2.x+v3.x; s.y+=v0.y+v1.y+v2.y+v3.y;
s.z+=v0.z+v1.z+v2.z+v3.z; s.w+=v0.w+v1.w+v2.w+v3.w;
}
for (; q<splits; ++q) {
float4 v=__ldcg(base+((size_t)q*(NACC / 4)+j)*NT+tid);
s.x+=v.x; s.y+=v.y; s.z+=v.z; s.w+=v.w;
}
const int t0=8*j+2*t4;
if (t0<M) {
out[(size_t)t0*N+row_w+g]=cvt_out<OutT>(s.x);
out[(size_t)t0*N+row_w+g+8]=cvt_out<OutT>(s.z);
}
if (t0+1<M) {
out[(size_t)(t0+1)*N+row_w+g]=cvt_out<OutT>(s.y);
out[(size_t)(t0+1)*N+row_w+g+8]=cvt_out<OutT>(s.w);
}
}
}
template<int NWG,int BN,int STAGES,bool AS,typename OutT>
static void launch_gemm90(const at::Tensor&W,const at::Tensor&Wst,const at::Tensor&x,at::Tensor&out,at::Tensor&ws,
at::Tensor&counters,int M,int N,int Kp,int Kx,int splits) {
constexpr int BM=NWG*64;
size_t smem=1024+(size_t)STAGES*(BM*128+BN*128)+16*STAGES+64;
auto kern=gemm90_kernel<NWG,BN,STAGES,AS,OutT>;
"""
 + CU_shared_278
 + (
r"""CUtensorMap mA=make_map_2d(W.data_ptr(),(uint64_t)W.size(0),(uint64_t)W.size(1),BM);
CUtensorMap mB=make_map_2d(x.data_ptr(),(uint64_t)M,(uint64_t)Kx,BN);
dim3 grid(N / BM,splits);
kern<<<grid,NWG*128+128,smem,at::cuda::getCurrentCUDAStream()>>>(
mA,mB,reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
""" +
CUDA_TPL_84 +
r"""M,N,Kp,Kx,splits);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gemm90(at::Tensor W,at::Tensor Wst,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor counters,
int64_t M,int64_t N,int64_t Kp,int64_t Kx,int64_t splits,int64_t nwg,int64_t bn,int64_t as) {
bool out_f32=out.scalar_type()==at::kFloat;
@@GEMM_DISPATCH@@
TORCH_CHECK(false,"gemm90: no config");
}
"""
)
)
bfp_SK2_SRC=(
CU_shared_245
 + r"""void sk2_set_pdl(int64_t n) { g_sk2_pdl=(int)n; }
"""
 + CU___launch_bounds___142
 + r"""sk2_kernel(const __grid_constant__ CUtensorMap xmap,const uint8_t*__restrict__ Ws,
"""
 + CU_shared_55
 + r"""constexpr int WBY=NW*UPW*NT*TU;
"""
 + CU_shared_59
 + CU_shared_130
 + r"""constexpr int NSTR=FUSE ? 4 : 0;
constexpr int WBYR=NW*2048;
static_assert(!FUSE||(COMP&&CL==1&&UPW==1&&UPS==8&&WBYR<=WBY),"sk2 fused: pooler-like config only");
const int rt=cta>>2,rq=cta&3;
const uint8_t*wsr=FUSE ? Wsr+(size_t)rt*WBYR : nullptr;
"""
 + CU_shared_19
 + (
CU_reuse_shared_35
 + r"""        } else {   // router piece: global router stage rq * 4 + j of tile rt
const int gsr=rq*NSTR+(st-nst);
mbar_expect_tx(full0+8*slot,XBYr+WBYR);
bulk_g2s(s0+XBY,wsr+(size_t)gsr*(32*WBYR),WBYR,full0+8*slot);
tma_load_3d(s0,&xmap,full0+8*slot,0,0,gsr*UPS);
"""
)
 + CU_shared_119
 + r"""        if (FUSE && st >= nst) {   // router stages: nothing to correct, only the slot hand-back (in order, as below)
SK2_WAIT(full0+8*slot,(st / NSTAGE)&1);
__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
continue;
}
"""
 + CU_shared_38
 + CU_shared_23
 + CU_shared_255
 + CU_shared_54
 + CU_shared_300
 + (
r"""  if constexpr (FUSE) {
    // router piece: 8 rows (one tile) over 4 stages of 8 units; hi and lo BF16 tiles into two FP32 accumulators
float accr[2][MT][4];
#pragma unroll
for (int h=0; h<2; ++h)
#pragma unroll
for (int mt=0; mt<MT; ++mt) accr[h][mt][0]=accr[h][mt][1]=accr[h][mt][2]=accr[h][mt][3]=0.f;
for (int st=nst; st<nstt; ++st) {
const int slot=st % NSTAGE;
mbar_wait(full0+8*slot,(st / NSTAGE)&1);
const uint32_t s0=sbase+slot*SST;
const int ui=wk;
const uint32_t xt=s0+ui*XU;
const uint32_t a0=s0+XBY+warp*2048+lane*32;
uint32_t bh[8],bo[8];
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]),"=r"(bh[1]),"=r"(bh[2]),"=r"(bh[3]) : "r"(a0));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]),"=r"(bh[5]),"=r"(bh[6]),"=r"(bh[7]) : "r"(a0+16));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]),"=r"(bo[1]),"=r"(bo[2]),"=r"(bo[3]) : "r"(a0+1024));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]),"=r"(bo[5]),"=r"(bo[6]),"=r"(bo[7]) : "r"(a0+1040));
uint32_t a[4][MT][4];
"""
 + CU_reuse_shared_50
 + r"""__syncwarp();
if (lane==0) mbar_arrive(empty0+8*slot);
#pragma unroll
for (int j=0; j<4; ++j)
#pragma unroll
for (int mt=0; mt<MT; ++mt) {
mma_bf16(accr[0][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bh[2*j],bh[2*j+1]);
mma_bf16(accr[1][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bo[2*j],bo[2*j+1]);
}
}
if constexpr (COMP) mbar_wait(cbar,0);
named_bar(1,NC);
float*redr=reinterpret_cast<float*>(gbase);
#pragma unroll
for (int mt=0; mt<MT; ++mt) {
const int row=2*t4,tok=mt*16+g;
redr[(wk*TOKS+tok)*8+row]=accr[0][mt][0]+accr[1][mt][0];
redr[(wk*TOKS+tok)*8+row+1]=accr[0][mt][1]+accr[1][mt][1];
redr[(wk*TOKS+tok+8)*8+row]=accr[0][mt][2]+accr[1][mt][2];
redr[(wk*TOKS+tok+8)*8+row+1]=accr[0][mt][3]+accr[1][mt][3];
}
named_bar(1,NC);
float*pp=part+((size_t)rt*4+rq)*32*8;
for (int i=tid; i<TOKS*8; i+=NC) {
float v=0.f;
#pragma unroll
for (int w=0; w<WSK; ++w) v+=redr[(w*TOKS+(i>>3))*8+(i&7)];
__stcg(pp+i,v);
}
    named_bar(1, NC);
    __shared__ int s_rlast;
if (tid==0) {
int old;
asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt+rt) : "memory");
s_rlast=(old&3)==3;
if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
named_bar(1,NC);
if (s_rlast) {
const float*pr=part+(size_t)rt*4*32*8;
for (int i=tid; i<M*8; i+=NC) {
const float v=__ldcg(pr+i)+__ldcg(pr+256+i)+__ldcg(pr+512+i)+__ldcg(pr+768+i);
outr[(size_t)(i>>3)*256+rt*8+(i&7)]=v;
}
}
named_bar(1,NC);
}
"""
)
 + CU_shared_10
 + CU_shared_162
 + r"""          bool FUSE = false>
static void launch_sk2(const at::Tensor&Ws,const at::Tensor&x,at::Tensor&out,const at::Tensor&ptab,
"""
 + CU_shared_179
 + r"""constexpr int WBY=NW*UPW*NT*TU;
"""
 + CU_shared_167
 + r"""(CL>1 ? (size_t)(CL-1)*WSK*TOKS*RP*4 : 0)+(size_t)pmax*8+128;
auto go=[&](auto pkc) {
constexpr bool PK=decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;
"""
 + CU_shared_26
 + r"""void sk2f(at::Tensor Ws,at::Tensor Wsr,at::Tensor x,at::Tensor out,at::Tensor outr,at::Tensor ptab,int64_t pmax,
int64_t base4,at::Tensor part,at::Tensor rcnt,int64_t M,int64_t tokr) {
@@SK2F_DISPATCH@@
TORCH_CHECK(false,"sk2f: no config");
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
unsigned long long*dbg=dbgt.numel()>=8192+3*1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
@@SK2_DISPATCH@@
TORCH_CHECK(false,"sk2: no config");
}
"""
)
bfp_WIDE_SRC=(
(
r"""// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check
template<int NWG,int TOK,int STAGES,bool HLW,typename OutT>
__global__ void __launch_bounds__(NWG*128,1)
wide_kernel(const __grid_constant__ CUtensorMap mapB,const uint8_t*__restrict__ Wst,
const __nv_bfloat16*__restrict__ x,OutT*__restrict__ out,float*__restrict__ ws,
int*__restrict__ counters,const int2*__restrict__ ptab,int pmax,uint32_t base4,
int M,int N,int K,int splits,int dist) {
// No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):
constexpr int NWARP=NWG*4;
constexpr int NT=NWG*128;
constexpr int WB=HLW ? 4096 : 1536;
constexpr int A_BYTES=NWARP*WB;
constexpr int B_BYTES=TOK*128;
constexpr int ST_BYTES=A_BYTES+B_BYTES;
constexpr int NACC=TOK / 2;
static_assert(ST_BYTES % 1024==0,"stage alignment");
extern __shared__ __align__(1024) unsigned char smem_raw[];
__shared__ int s_last;
""" +
CUDA_TPL_76 +
r"""const uint32_t full0=sbase+STAGES*ST_BYTES,empty0=full0+8*STAGES;
int2*ptab_s=reinterpret_cast<int2*>(gbase+STAGES*ST_BYTES+16*STAGES);
__nv_bfloat16*xpatch=reinterpret_cast<__nv_bfloat16*>(ptab_s+pmax);
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int rb=blockIdx.x,sp=blockIdx.y,nrb=gridDim.x;
const int zh=blockIdx.z;
const int t0z=zh*TOK;
const int Mz=min(TOK,M-t0z);
const int U=K>>6;
const int u0=(int)(((long long)sp*U) / splits);
const int u1=(int)(((long long)(sp+1)*U) / splits);
const int nst=u1-u0;
const int cta=sp*nrb+rb;
const uint8_t*wsrc=Wst+((size_t)rb*U+u0)*A_BYTES;
if (tid==0) {
for (int i=0; i<STAGES; ++i) {
mbar_init(full0+8*i,1);
mbar_init(empty0+8*i,NWG);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (splits>1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters+zh*nrb+rb));
}
auto issue=[&](int i) {
const int slot=i % STAGES;
const uint32_t st=sbase+slot*ST_BYTES;
mbar_expect_tx(full0+8*slot,ST_BYTES);
tma_load_2d_el(st,&mapB,full0+8*slot,(u0+i)*64,t0z);
bulk_g2s(st+B_BYTES,wsrc+(size_t)i*A_BYTES,A_BYTES,full0+8*slot);
};
const bool producer=tid==0;
if (producer) {
asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
for (int i=0; i<STAGES&&i<nst; ++i) issue(i);
}
__syncthreads();
{
const int2*tab=ptab+(size_t)cta*pmax;
const int cnt=pmax ? tab[0].x : 0;
if (pmax) for (int p=tid; p<=cnt; p+=NT) ptab_s[p]=tab[p];
for (int idx=tid; idx<cnt*TOK; idx+=NT) {
const int p=idx / TOK+1,t=idx-(p-1)*TOK;
const int kl=tab[p].x&0xFFFF;
xpatch[p*TOK+t]=t<Mz ? x[(size_t)(t0z+t)*K+u0*64+kl] : __float2bfloat16(0.f);
}
}
const int g=lane>>2,t4=lane&3;
float acc[NACC];
#pragma unroll
for (int q=0; q<NACC; ++q) acc[q]=0.f;
uint32_t afrag[2][4];
for (int i=0; i<nst; ++i) {
const int slot=i % STAGES;
mbar_wait(full0+8*slot,(i / STAGES)&1);
const uint32_t st=sbase+slot*ST_BYTES;
const uint32_t wa=st+B_BYTES+warp*WB+lane*16;
if constexpr (HLW) {
#pragma unroll
for (int j=0; j<4; ++j) {
#pragma unroll
for (int h=0; h<2; ++h) {
uint32_t*af=afrag[h];
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(af[0]),"=r"(af[1]),"=r"(af[2]),"=r"(af[3])
: "r"(wa+h*2048+j*512));
"""
)
 + CU_shared_175
 + r"""} else {
#pragma unroll
for (int j=0; j<4; ++j) {
uint32_t lw0,lw1,cw;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0),"=r"(lw1) : "r"(wa+(j>>1)*512+(j&1)*8));
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa+1024+4*j));
uint32_t*af=afrag[j&1];
decode8(lw0,lw1,cw,base4,af);
"""
 + CU_shared_175
 + (
r"""if (i>0) {
if ((tid&127)==0) mbar_arrive(empty0+8*((i-1) % STAGES));
if (producer&&i-1+STAGES<nst) {
mbar_wait(empty0+8*((i-1) % STAGES),((i-1) / STAGES)&1);
issue(i-1+STAGES);
}
}
}
wg_wait<0>();
""" +
CUDA_TPL_05 +
r"""named_bar(1,NT);
{
const int cnt=pmax ? ptab_s[0].x : 0;
for (int p=1; p<=cnt; ++p) {
const int2 e=ptab_s[p];
const int rl=e.x>>16;
if ((rl>>4)!=warp) continue;
const int r16=rl&15;
if (g!=(r16&7)) continue;
const float d=__int_as_float(e.y);
const __nv_bfloat16*xv=xpatch+p*TOK;
const bool hi=r16>=8;
#pragma unroll
for (int jj=0; jj<TOK / 8; ++jj) {
const float v0=d*__bfloat162float(xv[8*jj+2*t4]);
const float v1=d*__bfloat162float(xv[8*jj+2*t4+1]);
if (hi) { acc[4*jj+2]+=v0; acc[4*jj+3]+=v1; }
else { acc[4*jj]+=v0; acc[4*jj+1]+=v1; }
}
}
}
const int row_w=rb*(NWARP*16)+warp*16;
if (splits==1) {
#pragma unroll
for (int j=0; j<TOK / 8; ++j) {
const int t0=8*j+2*t4;
if (t0<Mz) {
out[(size_t)(t0z+t0)*N+row_w+g]=cvt_out<OutT>(acc[4*j]);
out[(size_t)(t0z+t0)*N+row_w+g+8]=cvt_out<OutT>(acc[4*j+2]);
}
if (t0+1<Mz) {
out[(size_t)(t0z+t0+1)*N+row_w+g]=cvt_out<OutT>(acc[4*j+1]);
out[(size_t)(t0z+t0+1)*N+row_w+g+8]=cvt_out<OutT>(acc[4*j+3]);
}
}
return;
}
{
float4*wsp=reinterpret_cast<float4*>(ws)+((size_t)(zh*nrb+rb)*splits+sp)*(NACC / 4)*NT;
"""
)
 + CU_shared_257
 + r"""const int old=atomicAdd(counters+zh*nrb+rb,1);
s_last=(old % splits)==splits-1;
if (dist) {
const int target=(old / splits+1)*splits;
okc_spin_ge(counters+zh*nrb+rb,target,32);
}
}
named_bar(1,NT);
if (!dist&&!s_last) return;
__threadfence();
const int j0=dist ? (int)(((long long)sp*(NACC / 4)) / splits) : 0;
const int j1=dist ? (int)(((long long)(sp+1)*(NACC / 4)) / splits) : NACC / 4;
const float4*base=reinterpret_cast<const float4*>(ws)+(size_t)(zh*nrb+rb)*splits*(NACC / 4)*NT;
for (int j=j0; j<j1; ++j) {
float4 s4=make_float4(0.f,0.f,0.f,0.f);
int q=0;
for (; q+4<=splits; q+=4) {
const float4 v0=__ldcg(base+((size_t)(q+0)*(NACC / 4)+j)*NT+tid);
const float4 v1=__ldcg(base+((size_t)(q+1)*(NACC / 4)+j)*NT+tid);
const float4 v2=__ldcg(base+((size_t)(q+2)*(NACC / 4)+j)*NT+tid);
const float4 v3=__ldcg(base+((size_t)(q+3)*(NACC / 4)+j)*NT+tid);
s4.x+=v0.x+v1.x+v2.x+v3.x; s4.y+=v0.y+v1.y+v2.y+v3.y;
s4.z+=v0.z+v1.z+v2.z+v3.z; s4.w+=v0.w+v1.w+v2.w+v3.w;
}
for (; q<splits; ++q) {
const float4 v=__ldcg(base+((size_t)q*(NACC / 4)+j)*NT+tid);
s4.x+=v.x; s4.y+=v.y; s4.z+=v.z; s4.w+=v.w;
}
const int t0=8*j+2*t4;
if (t0<Mz) {
out[(size_t)(t0z+t0)*N+row_w+g]=cvt_out<OutT>(s4.x);
out[(size_t)(t0z+t0)*N+row_w+g+8]=cvt_out<OutT>(s4.z);
}
if (t0+1<Mz) {
out[(size_t)(t0z+t0+1)*N+row_w+g]=cvt_out<OutT>(s4.y);
out[(size_t)(t0z+t0+1)*N+row_w+g+8]=cvt_out<OutT>(s4.w);
}
}
}
template<int NWG,int TOK,int STAGES,bool HLW,typename OutT>
static void launch_wide(const at::Tensor&Wst,const at::Tensor&x,at::Tensor&out,at::Tensor&ws,
at::Tensor&counters,const at::Tensor&ptab,int64_t pmax,int64_t base4,
int M,int N,int K,int splits) {
constexpr int ST_BYTES=NWG*4*(HLW ? 4096 : 1536)+TOK*128;
const int nz=(M+TOK-1) / TOK;
const size_t smem=1024+(size_t)STAGES*ST_BYTES+16*STAGES+(size_t)pmax*8+(size_t)pmax*TOK*2+64;
auto kern=wide_kernel<NWG,TOK,STAGES,HLW,OutT>;
int dev=0;
cudaGetDevice(&dev);
static bool attr_done=false;
if (!attr_done) {
int optin=0;
"""
 + CU_shared_204
 + (
r"""int major=0;
cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);
CUtensorMap mB;
memset(&mB,0,sizeof(mB));
if (major>=9) mB=make_map_2d(x.data_ptr(),(uint64_t)M,(uint64_t)K,TOK);
dim3 grid(N / (NWG*64),splits,nz);
int nsm=0,per_sm=0;
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kern,NWG*128,smem);
const int dist=(int)(grid.x*grid.y*grid.z)<=per_sm*nsm ? 1 : 0;
kern<<<grid,NWG*128,smem,at::cuda::getCurrentCUDAStream()>>>(
mB,reinterpret_cast<const uint8_t*>(Wst.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
""" +
CUDA_TPL_84 +
r"""reinterpret_cast<const int2*>(ptab.data_ptr()),(int)pmax,(uint32_t)base4,M,N,K,splits,dist);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void wide(at::Tensor Wst,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor counters,at::Tensor ptab,
int64_t pmax,int64_t base4,int64_t M,int64_t N,int64_t K,int64_t splits,int64_t nwg,int64_t tok) {
const int hl=out.scalar_type()==at::kFloat ? 1 : 0;
@@WIDE_DISPATCH@@
TORCH_CHECK(false,"wide: no config");
}
"""
)
)
def bfp_wgmma_ss_defs(bns):
 out=[]
 for bn in bns:
  nacc=bn//2
  regs=', '.join((f'%{i}'for i in range(nacc)))
  cons=', '.join((f'"+f"(d[{i}])'for i in range(nacc)))
  a,b,p=(nacc,nacc+1,nacc+2)
  out.append(f'\ntemplate <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\nwgmma_ss(float* d, uint64_t da, uint64_t db) {{\n  asm volatile("{{\\n"\n      ".reg .pred p;\\n"\n      "setp.ne.b32 p, %{p}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"\n      "}}\\n"\n      : {cons}\n      : "l"(da), "l"(db), "r"(1));\n}}')
 return '\n'.join(out)
bfp_CPP_SRC=r"""
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,
          int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);
void sk2_set_pdl(int64_t n);
"""
bfp_w_rows={'qkv_gate':2304,'o':8192,'pooler':4096,'unpooler':8192,'router':256}
bfp_COMPRESS={'qkv_gate','o','pooler','unpooler'}
bfp__ext=None
bfp_TMA_CONFIGS={('pooler',0):(1,2,8,4),('pooler',1):(2,4,4,4),('pooler',2):(4,8,2,4),('pooler',4):(8,16,1,4),('unpooler',0):(2,1,8,4),('unpooler',1):(2,1,8,4),('unpooler',2):(2,8,2,4),('unpooler',4):(4,16,1,4),('qkv_gate',0):(8,9,2,4),('qkv_gate',1):(8,9,2,4),('qkv_gate',2):(8,9,2,4),('qkv_gate',4):(8,9,1,8),('o',0):(1,4,4,4),('o',1):(1,4,4,4),('o',2):(1,4,4,4),('o',4):(1,4,4,4),('router',0):(8,1,8,4),('router',1):(8,1,8,4),('router',2):(8,1,8,4),('router',4):(8,1,8,4)}
bfp_USE_WGM=True
bfp_WGM_SM80_TEST=False
def bfp__tma_nstage(nw,comp,sm90,ks,hl=False):
 chunk=ks//4*1536 if comp else ks*512*(2 if hl else 1)
 budget=(112 if sm90 else 40)*1024
 return max(2,min(8,budget//(nw*chunk)))
bfp_TMA_TU={}
bfp_TMA_ALT={('pooler',8):(8,16,1,4),('pooler',16):(8,16,1,4),('unpooler',1):(8,4,1,4),('unpooler',8):(8,4,1,4),('unpooler',16):(4,16,1,4),('o',16):(4,16,1,4),('o',32):(4,16,1,4)}
def bfp__tma_cfg_items():
 items=[((layer,mtk),cfg)for(layer,mtk),cfg in sorted(bfp_TMA_CONFIGS.items())]
 items+=[(('alt',layer,m),cfg)for(layer,m),cfg in sorted(bfp_TMA_ALT.items())]
 return items
def bfp__tma_srcs(sm90):
 lines={}
 for key,(splits,rg,wsn,ks)in bfp__tma_cfg_items():
  if key[0]=='alt':
   layer,mtk=(key[1],bfp__mt_key(key[2]))
  else:
   layer,mtk=key
  mt=max(mtk,1)
  f32=layer=='router'
  ot='float' if f32 else '__nv_bfloat16'
  comp=0 if f32 else 1
  hl=f32
  ns=bfp__tma_nstage(rg*wsn,comp,sm90,ks,hl)
  if f32 and mt>=4:
   ns=min(ns,3)
  n_cfg=1024 if layer=='unpooler' and mtk<=1 else bfp_w_rows[layer]
  wgm=bool((sm90 or bfp_WGM_SM80_TEST)and comp and bfp_USE_WGM and(rg%4==0)and(mtk>=2))
  line= f'if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) {{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}'
  lines.setdefault(line,[]).append(key)
 keys=list(lines)
 for ln in keys:
  for cfg in lines[ln]:
   bfp_TMA_TU[cfg]=0
 return bfp_TMA_SRC.replace('@@TMA_DISPATCH@@','\n  '.join(keys)).replace('@@TMA_NAME@@','skinny_tma_a')
bfp_GEMM_CONFIGS={('pooler',64):(2,4,8),('unpooler',64):(2,2,8),('qkv_gate',64):(2,7,8),('o',64):(2,2,8),('router',64):(2,32,8),('pooler',128):(2,4,6),('unpooler',128):(2,2,6),('qkv_gate',128):(2,7,6),('o',128):(2,2,6),('router',128):(2,32,6),('pooler',256):(2,4,4),('unpooler',256):(2,2,4),('qkv_gate',256):(2,7,4),('o',256):(2,2,4),('router',256):(2,32,4)}
bfp_DIAG_LAYERS=()
bfp_GEMM_DIAG=False
def bfp_swizzle_tiles(w,bm):
 n,k=w.shape
 t=w.view(n//bm,bm,k//64,8,8).permute(0,2,1,3,4)
 r=torch.arange(bm,device=w.device).view(bm,1)
 p=torch.arange(8,device=w.device).view(1,8)
 src_c=(p^r%8).view(1,1,bm,8,1).expand(t.shape[0],t.shape[1],bm,8,8)
 return torch.gather(t,3,src_c).contiguous()
def bfp__gemm_src(sm90):
 lines=[]
 for(layer,bn),(nwg,splits,stages)in sorted(bfp_GEMM_CONFIGS.items()):
  f32=layer=='router'
  ot='float' if f32 else '__nv_bfloat16'
  for a_s in(0,1)if not f32 and bfp_GEMM_DIAG else(0,):
   lines.append(f'if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) {{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}')
 bns=sorted({bn for _,bn in bfp_GEMM_CONFIGS})
 return bfp_GEMM_SRC.replace('@@WGMMA_SS_DEFS@@',bfp_wgmma_ss_defs(bns)).replace('@@GEMM_DISPATCH@@','\n  '.join(dict.fromkeys(lines)))
bfp_GQ_SRC=(
r"""template<int BN,int NWG,int NSTAGE,int CL>
__global__ void __launch_bounds__(NWG*128+32,1)
gq_kernel(const __grid_constant__ CUtensorMap mapW,const __grid_constant__ CUtensorMap mapX,
__nv_bfloat16*__restrict__ out,int M,int N,int K) {
constexpr int BM=NWG*64;
constexpr int A_BYTES=BM*128;
constexpr int B_BYTES=BN*128;
constexpr int ST=A_BYTES+B_BYTES;
constexpr int NACC=BN / 2;
"""
 + CU_shared_259
 + (
r"""unsigned char*gbase=smem_raw+(sbase-sraw);
const uint32_t bars=sbase+NSTAGE*ST;
const uint32_t full0=bars,empty0=bars+8*NSTAGE,qbar=bars+16*NSTAGE;
float*peer=reinterpret_cast<float*>(gbase+NSTAGE*ST+16*NSTAGE+16);
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int rb=blockIdx.x / CL,crank=CL>1 ? (int)(blockIdx.x % CL) : 0;
const int U=K>>6;
const int u0=(crank*U) / CL,u1=((crank+1)*U) / CL;
const int nkb=u1-u0;
const int xrows=min(M,BN);
if (tid==0) {
for (int i=0; i<NSTAGE; ++i) { mbar_init(full0+8*i,1); mbar_init(empty0+8*i,NWG); }
mbar_init(qbar,1);
if (CL==2) mbar_expect_tx(qbar,NWG*64*NACC*4);
else if (CL>1&&crank==0) mbar_expect_tx(qbar,(CL-1)*NWG*NACC*128*4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
for (int i=0; i<NSTAGE&&i<nkb; ++i) {
mbar_expect_tx(full0+8*i,A_BYTES+xrows*128);
const int kg=(u0+i)*64;
tma_load_2d_ef(sbase+i*ST,&mapW,full0+8*i,kg,rb*BM);
tma_load_2d_el(sbase+i*ST+A_BYTES,&mapX,full0+8*i,kg,0);
}
}
__syncthreads();
if constexpr (CL>1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (warp==NWG*4) {
if (lane==0) {
for (int i=NSTAGE; i<nkb; ++i) {
const int slot=i % NSTAGE;
if (i>=NSTAGE) mbar_wait_sleep(empty0+8*slot,((i / NSTAGE)-1)&1);
mbar_expect_tx(full0+8*slot,A_BYTES+xrows*128);
const int kg=(u0+i)*64;
tma_load_2d_ef(sbase+slot*ST,&mapW,full0+8*slot,kg,rb*BM);
tma_load_2d_el(sbase+slot*ST+A_BYTES,&mapX,full0+8*slot,kg,0);
}
}
""" +
CUDA_TPL_32 +
r"""const int wg=warp>>2,t=tid&127;
float acc[NACC];
#pragma unroll
for (int q=0; q<NACC; ++q) acc[q]=0.f;
for (int i=0; i<nkb; ++i) {
const int slot=i % NSTAGE;
mbar_wait_sleep(full0+8*slot,(i / NSTAGE)&1);
const uint32_t a_st=sbase+slot*ST+wg*(64*128);
const uint32_t b_st=sbase+slot*ST+A_BYTES;
""" +
CUDA_TPL_05 +
r"""wg_fence();
#pragma unroll
for (int j=0; j<4; ++j) wgmma_ss<BN>(acc,make_desc_sw128(a_st+j*32),make_desc_sw128(b_st+j*32));
wg_commit();
wg_wait<1>();
""" +
CUDA_TPL_05 +
r"""if (i>0&&t==0) mbar_arrive(empty0+8*((i-1) % NSTAGE));
}
wg_wait<0>();
""" +
CUDA_TPL_05 +
r"""if constexpr (CL<=2) {
constexpr int RS=NACC+4;
constexpr int KR=CL==2 ? 32 : 64;
const int q=warp&3;
const int keep_lo=CL==2 ? 2*crank : 0;
const bool keep=CL==1||(q>>1)==crank;
if (CL==2&&!keep) {
const int ql=q&1;
const uint32_t rl=(uint32_t)__cvta_generic_to_shared(peer+((wg*2+ql)*32+lane)*RS);
uint32_t rr,qb;
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl),"r"(crank ^ 1));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar),"r"(crank ^ 1));
#pragma unroll
for (int i=0; i<NACC; i+=4)
""" +
CUDA_TPL_46 +
r""":: "r"(rr+i*4),"r"(__float_as_uint(acc[i])),"r"(__float_as_uint(acc[i+1])),
"r"(__float_as_uint(acc[i+2])),"r"(__float_as_uint(acc[i+3])),"r"(qb) : "memory");
return;
}
if constexpr (CL==2) {
""" +
CUDA_TPL_65 +
r"""const float*rv=peer+((wg*2+(q&1))*32+lane)*RS;
#pragma unroll
for (int i=0; i<NACC; i+=4) {
const float4 p4=*reinterpret_cast<const float4*>(rv+i);
acc[i]+=p4.x; acc[i+1]+=p4.y; acc[i+2]+=p4.z; acc[i+3]+=p4.w;
}
}
if constexpr (NWG>1) named_bar(1,NWG*(CL==2 ? 64 : 128));
__nv_bfloat16*stg=reinterpret_cast<__nv_bfloat16*>(gbase);
{
const int g=lane>>2,t4=lane&3;
const int rk=(q-keep_lo)*16;
#pragma unroll
for (int j=0; j<BN / 8; ++j) {
const int t0=8*j+2*t4;
__nv_bfloat16*s0=stg+((size_t)wg*BN+t0)*KR+rk+g;
s0[0]=__float2bfloat16_rn(acc[4*j]);
s0[8]=__float2bfloat16_rn(acc[4*j+2]);
s0[KR]=__float2bfloat16_rn(acc[4*j+1]);
s0[KR+8]=__float2bfloat16_rn(acc[4*j+3]);
}
}
named_bar(2,NWG*(CL==2 ? 64 : 128));
{
constexpr int CH=KR / 8;
const int nkt=NWG*(CL==2 ? 64 : 128);
const int kt=(q-keep_lo)*32+lane+wg*(CL==2 ? 64 : 128);
for (int idx=kt; idx<NWG*BN*CH; idx+=nkt) {
const int c=idx % CH,tt=(idx / CH) % BN,w2=idx / (CH*BN);
if (tt<M) {
const uint4 v=*reinterpret_cast<const uint4*>(stg+((size_t)w2*BN+tt)*KR+c*8);
*reinterpret_cast<uint4*>(out+(size_t)tt*N+rb*BM+w2*64+(CL==2 ? crank*32 : 0)+c*8)=v;
}
}
}
return;
}
if (CL>1&&crank>0) {
float*mine=reinterpret_cast<float*>(gbase);
if constexpr (NWG>1) named_bar(1,NWG*128);
#pragma unroll
for (int q=0; q<NACC; ++q) mine[(wg*NACC+q)*128+t]=acc[q];
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
named_bar(1,NWG*128);
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
if (tid==0) {
const uint32_t peer_l=(uint32_t)__cvta_generic_to_shared(peer+(crank-1)*NWG*NACC*128);
""" +
CUDA_TPL_44 +
r"""asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(peer_r),"r"((uint32_t)__cvta_generic_to_shared(mine)),"r"(NWG*NACC*128*4),"r"(qbar_r)
: "memory");
asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
}
return;
}
if constexpr (CL>1) {
""" +
CUDA_TPL_65 +
r"""#pragma unroll
for (int r=0; r<CL-1; ++r)
#pragma unroll
for (int q=0; q<NACC; ++q) acc[q]+=peer[((r*NWG+wg)*NACC+q)*128+t];
}
const int g=lane>>2,t4=lane&3;
const int row_w=rb*BM+wg*64+(warp&3)*16;
#pragma unroll
for (int j=0; j<BN / 8; ++j) {
const int t0=8*j+2*t4;
if (t0<M) {
out[(size_t)t0*N+row_w+g]=__float2bfloat16_rn(acc[4*j]);
out[(size_t)t0*N+row_w+g+8]=__float2bfloat16_rn(acc[4*j+2]);
}
if (t0+1<M) {
out[(size_t)(t0+1)*N+row_w+g]=__float2bfloat16_rn(acc[4*j+1]);
out[(size_t)(t0+1)*N+row_w+g+8]=__float2bfloat16_rn(acc[4*j+3]);
}
}
}
template<int BN,int NWG,int NSTAGE,int CL>
static void launch_gq(const at::Tensor&W,const at::Tensor&x,at::Tensor&out,int M,int N,int K) {
constexpr int BM=NWG*64;
constexpr int ST=BM*128+BN*128;
const size_t smem=1024+(size_t)NSTAGE*ST+16*NSTAGE+16+
(CL==2 ? (size_t)NWG*64*(BN / 2+4)*4 : (size_t)(CL-1)*NWG*(BN / 2)*128*4);
auto kern=gq_kernel<BN,NWG,NSTAGE,CL>;
"""
)
 + CU_shared_278
 + r"""CUtensorMap mW=make_map_2d(W.data_ptr(),(uint64_t)W.size(0),(uint64_t)W.size(1),BM);
CUtensorMap mX=make_map_2d(x.data_ptr(),(uint64_t)M,(uint64_t)K,(uint32_t)(M<BN ? M : BN));
__nv_bfloat16*op=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if constexpr (CL>1) {
cudaLaunchConfig_t lc={};
lc.gridDim=dim3(N / BM*CL);
lc.blockDim=dim3(NWG*128+32);
lc.dynamicSmemBytes=smem;
lc.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at_[1];
at_[0].id=cudaLaunchAttributeClusterDimension;
at_[0].val.clusterDim.x=CL;
at_[0].val.clusterDim.y=1;
at_[0].val.clusterDim.z=1;
lc.attrs=at_;
lc.numAttrs=1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc,kern,mW,mX,op,M,N,K));
} else {
kern<<<N / BM,NWG*128+32,smem,at::cuda::getCurrentCUDAStream()>>>(mW,mX,op,M,N,K);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
void gq(at::Tensor W,at::Tensor x,at::Tensor out,int64_t M,int64_t N,int64_t K,int64_t bn,int64_t nwg,
int64_t cl,int64_t nstage) {
@@GQ_DISPATCH@@
TORCH_CHECK(false,"gq: no config");
}
"""
)
bfp_GQ_CONFIGS={('pooler',64):(1,2,10),('pooler',128):(1,2,7)}
bfp_USE_GQ=True
def bfp__gq_src(sm90):
 lines=[]
 for(layer,bn),(nwg,cl,ns)in sorted(bfp_GQ_CONFIGS.items()):
  lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
 return bfp_GQ_SRC.replace('@@GQ_DISPATCH@@','\n  '.join(dict.fromkeys(lines)))
def bfp__gq_bn(m):
 return 64 if m<=64 else 128 if m<=128 else 256
def bfp__run_gq(x,layer,m,n,k,state):
 nwg,cl,ns=bfp_GQ_CONFIGS[layer,bfp__gq_bn(m)]
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 bfp__get_ext().gq(state['raw'][layer],x,out,m,n,k,bfp__gq_bn(m),nwg,cl,ns)
 return out
bfp_WIDE_CONFIGS={('pooler',64,1):(1,2,8),('unpooler',64,1):(1,1,8),('qkv_gate',64,1):(1,3,8),('o',64,1):(1,1,8),('pooler',128,1):(1,2,7),('unpooler',128,1):(1,1,7),('qkv_gate',128,1):(1,3,7),('o',128,1):(1,1,7),('pooler',128,2):(2,1,5),('unpooler',128,2):(4,1,4),('qkv_gate',128,2):(1,1,7),('o',128,2):(4,1,4),('router',64,1):(1,32,4),('router',128,1):(1,32,4),('router',128,2):(1,16,4)}
def bfp__wide_key(m):
 return(64,1)if m<=64 else(128,1)if m<=128 else(128,2)
def bfp__wide_src(sm90):
 lines=[]
 for(layer,tok,nz),(nwg,splits,stages)in sorted(bfp_WIDE_CONFIGS.items()):
  hl=layer=='router'
  ot='float' if hl else '__nv_bfloat16'
  lines.append(f'if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) {{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, M, N, K, splits); return; }}')
 return bfp_WIDE_SRC.replace('@@WIDE_DISPATCH@@','\n  '.join(dict.fromkeys(lines)))
def bfp__get_ext():
 global bfp__ext
 if bfp__ext is None:
  major,minor=torch.cuda.get_device_capability()
  sm90=major>=9
  arch= f'{major}{minor}a'if sm90 else f'{major}{minor}'
  common=bfp_CUDA_SRC.replace('@@MBAR@@',bfp_MBAR_HELPERS).replace('@@BODY@@',bfp_WG_HELPERS if sm90 else '')
  defs=bfp_wgmma_defs([8,16,32,64,128])if sm90 else ''
  cuda_src=common+defs+bfp__tma_srcs(sm90)+bfp_MAP_SRC+bfp__gemm_src(sm90)+bfp__wide_src(sm90)+bfp__sk2_src(sm90)+bfp__gq_src(sm90)
  bfp__ext=load_inline(name=f'dl_okc_bf16proj_u32b_{arch}_'+__import__('hashlib').sha256((bfp_CUDA_SRC+bfp_SK2_SRC).encode()).hexdigest()[:12]+(f'_dly{bfp__SK2_DELAY}'if bfp__SK2_DELAY else ''),cpp_sources='#include <torch/extension.h>\n'+bfp_CPP_SRC,cuda_sources=cuda_src,functions=['skinny_tma_a','gemm90','wide','sk2','gq','sk2f','sk2_set_pdl'],extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}']+([f'-DSK2_DELAY_ESC={bfp__SK2_DELAY}']if bfp__SK2_DELAY else[]),no_implicit_headers=True,verbose=False)
 return bfp__ext
def bfp_pack_fragments(w:torch.Tensor)->torch.Tensor:
 n,k=w.shape
 t=w.view(n//16,2,8,k//16,2,4,2)
 t=t.permute(0,3,2,5,4,1,6)
 return t.contiguous().view(n//16,k//16,32,8)
def bfp_pack_compressed(w:torch.Tensor):
 n,k=w.shape
 if n%16 or k%64:
  return None
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 hi=bits>>8
 e71=hi&127
 hist=torch.bincount(e71.flatten(),minlength=128)
 win=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(win.argmax())
 o=(e71-base).clamp(0,7)
 code=hi>>7<<3|o
 dec_hi=hi>>7<<7|base+o
 dec=(dec_hi<<8|bits&255).to(torch.int16).view(torch.bfloat16)
 esc=(e71<base)|(e71>base+7)
 n_esc=int(esc.sum())
 if n_esc>n*k//200:
  return None
 rows,cols=esc.nonzero(as_tuple=True)
 wtrue=w[rows,cols].float()
 wdec=dec[rows,cols].float()
 delta=wtrue-wdec
 if not bool((wdec+delta==wtrue).all()):
  return None
 lo_f=bfp_pack_fragments((bits&255).to(torch.int16).view(torch.bfloat16)).view(torch.int16)&255
 cd_f=bfp_pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16)&15
 nrg,S=(n//16,k//16)
 lo_f=lo_f.view(nrg,S//4,4,32,8).to(torch.uint8)
 cd_f=cd_f.view(nrg,S//4,4,32,8).to(torch.uint8)
 lo_p=lo_f.view(nrg,S//4,2,2,32,8).permute(0,1,2,4,3,5).reshape(nrg,S//4,2,32,16)
 cw=cd_f[...,0:4]|cd_f[...,4:8]<<4
 cw=cw.permute(0,1,3,2,4).reshape(nrg,S//4,1,32,16)
 packed=torch.cat([lo_p,cw],dim=2).transpose(0,1).contiguous()
 order=torch.argsort(rows*k+cols)
 rows,cols,delta=(rows[order],cols[order],delta[order])
 rg_idx=rows//16
 poff=torch.zeros(nrg+1,dtype=torch.int32,device=w.device)
 poff[1:]=torch.cumsum(torch.bincount(rg_idx,minlength=nrg),0).to(torch.int32)
 return{'packed':packed,'base4':base*16843009,'poff':poff,'pk':cols.to(torch.int32).contiguous(),'pr':(rows%16).to(torch.int32).contiguous(),'pd':delta.to(torch.float32).contiguous(),'n_esc':n_esc}
def bfp_build_patch_table(c,n_cfg,k,splits,rg):
 dev=c['pk'].device
 rows_cta=rg*16
 nrb=n_cfg//rows_cta
 nunits=k//64
 poff=c['poff'].long()
 nrg_all=poff.numel()-1
 rgi=torch.repeat_interleave(torch.arange(nrg_all,device=dev),poff[1:]-poff[:-1])
 rows=rgi*16+c['pr'].long()
 cols=c['pk'].long()
 keep=rows<n_cfg
 rows,cols,delta=(rows[keep],cols[keep],c['pd'][keep])
 unit=cols//64
 spl=((unit+1)*splits+nunits-1)//nunits-1
 k_start=spl*nunits//splits*64
 cta=spl*nrb+rows//rows_cta
 ncta=nrb*splits
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max().item())+1 if rows.numel()else 1
 pmax+=pmax%2
 order=torch.argsort(cta,stable=True)
 cta,rows,cols,delta,k_start=(cta[order],rows[order],cols[order],delta[order],k_start[order])
 start=torch.zeros(ncta+1,dtype=torch.long,device=dev)
 start[1:]=torch.cumsum(counts,0)
 slot=torch.arange(cta.numel(),device=dev)-start[cta]+1
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=dev)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,slot,0]=(rows%rows_cta<<16|cols-k_start).to(torch.int32)
 tab[cta,slot,1]=delta.contiguous().view(torch.int32)
 return(tab.contiguous(),pmax)
def bfp_build_stream(src,comp,n_cfg,k,splits,rg,wsn,ks):
 dev=src.device
 nw=rg*wsn
 nrb=n_cfg//16//rg
 ar=lambda n:torch.arange(n,device=dev)
 if wsn==1:
  s_all=k//16//ks
  rb=ar(nrb).view(-1,1,1,1)
  st=ar(s_all).view(1,-1,1,1)
  w=ar(nw).view(1,1,-1,1)
  rg_idx=rb*rg+w
  if comp:
   u_idx=st*(ks//4)+ar(ks//4).view(1,1,1,-1)
   return src[rg_idx,u_idx].contiguous()
  s_idx=st*ks+ar(ks).view(1,1,1,-1)
  return src[rg_idx,s_idx].contiguous()
 kc=k//splits
 ns=kc//(16*wsn)
 nst=ns//ks
 sp=ar(splits).view(-1,1,1,1,1)
 rb=ar(nrb).view(1,-1,1,1,1)
 st=ar(nst).view(1,1,-1,1,1)
 w=ar(nw).view(1,1,1,-1,1)
 rg_idx=rb*rg+w%rg
 if comp:
  ku=ar(ks//4).view(1,1,1,1,-1)
  u_idx=sp*(kc//64)+w//rg*(ns//4)+st*(ks//4)+ku
  out=src[rg_idx,u_idx]
 else:
  j=ar(ks).view(1,1,1,1,-1)
  s_idx=sp*(kc//16)+w//rg*ns+st*ks+j
  out=src[rg_idx,s_idx]
 return out.contiguous()
bfp_SK2_CONFIGS=[('o32h_r100','o',8192,32,2,2,2,2,1,1),('o8h_r88','o',8192,32,4,1,4,1,2,1),('pooler','pooler',4096,32,4,1,8,1,2,1),('pooler32_r144','pooler',4096,32,2,2,2,2,1,1),('pooler8h_r72','pooler',4096,16,1,2,2,4,1,1),('qkv16_r176','qkv_gate',2304,24,3,1,4,2,1,1),('qkv32_r208','qkv_gate',2304,24,3,1,4,2,1,1),('qkv8_r176','qkv_gate',2304,24,3,1,4,2,1,1),('router','router',256,8,1,1,8,1,4,3),('slice8_r192','unpooler',1024,8,1,1,8,2,2,1),('unpooler16h_r100','unpooler',8192,32,4,1,4,1,2,1),('unpooler32_r200','unpooler',8192,64,4,2,2,2,1,1)]
bfp_SK2_PICK={('o',8):'o8h_r88',('o',16):'o8h_r88',('o',32):'o32h_r100',('pooler',8):'pooler8h_r72',('pooler',16):'pooler',('pooler',32):'pooler32_r144',('qkv_gate',8):'qkv8_r176',('qkv_gate',16):'qkv16_r176',('qkv_gate',32):'qkv32_r208',('router',8):'router',('router',16):'router',('router',32):'router',('unpooler',8):'slice8_r192',('unpooler',16):'unpooler16h_r100',('unpooler',32):'unpooler32_r200'}
bfp_SK2_K={'pooler':8192,'unpooler':4096,'o':1024,'qkv_gate':8192,'router':8192}
bfp_USE_SK2=True
bfp_WIDE_BF16=False
def bfp__sk2_name(layer,m):
 return bfp_SK2_PICK[layer,bfp__sk2_tokr(m)]
def bfp__sk2_tokr(m):
 return 8 if m<=8 else 16 if m<=16 else 32
bfp_SK2_NESC={'unpooler32_r200':2}
bfp_SK2_U32_EDITS=((CUDA_shared4,(
r"""template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE>
struct Sk2Nesc {
  static constexpr int v = (MT == 2 && TOKR == 32 && NT == 4 && NWR == 2 && WSK == 2 && UPW == 2 && NSTAGE == 5) ? 2 : (NSTAGE >= 4 ? 4 : NSTAGE);
};
""" +
CUDA_TPL_71 +
r"""__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? Sk2Nesc<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE>::v : 1)) * 32, 1)
"""
)),('  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  static_assert(NESC <= NSTAGE,','  constexpr int NESC = COMP ? Sk2Nesc<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE>::v : 1;\n  static_assert(NESC <= NSTAGE,'),('  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  const size_t smem = ','  constexpr int NESC = COMP ? Sk2Nesc<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE>::v : 1;\n  const size_t smem = '))
def bfp__sk2_src_u32():
 s=bfp_SK2_SRC
 for a,b in bfp_SK2_U32_EDITS:
  assert s.count(a)==1,a[:60]
  s=s.replace(a,b,1)
 return s
def bfp__sk2_geom(cfg,tokr):
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 hl=layer=='router'
 tu=2048 if hl else 768
 ups=WSK*UPW
 wby=NWR*WSK*UPW*NT*tu
 xby=ups*tokr*128
 sst=(xby+wby+1023)//1024*1024
 nst=-(-(bfp_SK2_K[layer]//(ups*64))//CL)
 mt=2 if tokr==32 else 1
 toks=16*mt
 cp=R+1
 nesc=bfp_SK2_NESC.get(name,4)if not hl else 1
 rp=R+(40-R%32)%32
 extra=1024+16*16+32+nesc*((toks*cp+3)//4*4)*4+((CL-1)*WSK*toks*rp*4 if CL>1 else 0)+64*8+128
 cap=200
 tail=name.rsplit('_r',1)
 if len(tail)==2 and tail[1].isdigit():
  cap=int(tail[1])
 ring=min(cap*1024,232448-extra)
 nstage=max(2,min(16,nst,ring//sst))
 return(hl,nstage)
def bfp__sk2_src(sm90):
 lines=[]
 for ci,cfg in enumerate(bfp_SK2_CONFIGS):
  name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  for tokr in(8,16,32):
   if bfp_SK2_PICK.get((layer,tokr))!=name:
    continue
   hl,nstage=bfp__sk2_geom(cfg,tokr)
   mt=2 if tokr==32 else 1
   ot='float' if hl else '__nv_bfloat16'
   lines.append(f'if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, {(1 if mt == 2 and (not hl) and (nstage >= 4) and (NT == 4) else NACC)}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}')
 flines=[]
 for ci,cfg in enumerate(bfp_SK2_CONFIGS):
  name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  if name!='pooler':
   continue
  for tokr in(8,16,32):
   hl,nstage=bfp__sk2_geom(cfg,tokr)
   mt=2 if tokr==32 else 1
   nacc=1 if mt==2 and nstage>=4 and(NT==4)else NACC
   flines.append(f'if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}')
 return bfp__sk2_src_u32().replace('@@SK2_DISPATCH@@','\n  '.join(lines)).replace('@@SK2F_DISPATCH@@','\n  '.join(flines))
def bfp_sk2_tileunits(w):
 n,k=w.shape
 t=w.view(n//8,8,k//64,4,2,4,2)
 return t.permute(0,2,1,5,3,4,6).reshape(n//8,k//64,32,16)
def bfp_sk2_compress(w):
 n,k=w.shape
 tu=bfp_sk2_tileunits(w)
 bits=tu.contiguous().view(torch.int16).to(torch.int32)&65535
 hi=bits>>8
 low=bits&255
 e71=hi&127
 sign=hi>>7
 hist=torch.bincount(e71.flatten(),minlength=128)
 win=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(win.argmax())
 o=(e71-base).clamp(0,7)
 code=sign<<3|o
 esc=(e71<base)|(e71>base+7)
 if int(esc.sum())>n*k//200:
  return None
 T,U=(n//8,k//64)
 c8=code.to(torch.uint8)
 w0=c8[...,0:4]|c8[...,4:8]<<4
 w1=c8[...,8:12]|c8[...,12:16]<<4
 codes=torch.cat([w0,w1],dim=-1)
 packed=torch.cat([low.to(torch.uint8).reshape(T,U,512),codes.reshape(T,U,256)],dim=-1).contiguous()
 idx=esc.nonzero()
 dec_bits=((sign<<7|base+o)<<8|low)[esc]
 wdec=dec_bits.to(torch.int16).view(torch.bfloat16).float()
 wtrue=tu[esc].float()
 delta=wtrue-wdec
 if not bool((wdec+delta==wtrue).all()):
  return None
 lane,v=(idx[:,2],idx[:,3])
 rows=idx[:,0]*8+(lane>>2)
 cols=idx[:,1]*64+16*(v>>2)+8*(v>>1&1)+2*(lane&3)+(v&1)
 return{'packed':packed,'base4':base*16843009,'rows':rows,'cols':cols,'delta':delta.contiguous()}
def bfp_sk2_stream(tub,n_cfg,R,NT,NWR,WSK,UPW):
 dev=tub.device
 U=tub.shape[1]
 ups=WSK*UPW
 ar=lambda v:torch.arange(v,device=dev)
 s=ar(U//ups).view(-1,1,1,1,1)
 c=ar(n_cfg//R).view(1,-1,1,1,1)
 w=ar(NWR*WSK).view(1,1,-1,1,1)
 uu=ar(UPW).view(1,1,1,-1,1)
 nt=ar(NT).view(1,1,1,1,-1)
 tile=c*(R//8)+w//WSK*NT+nt
 unit=s*ups+w%WSK*UPW+uu
 return tub[tile,unit].contiguous()
def bfp_sk2_table(comp,n_cfg,R):
 dev=comp['rows'].device
 rows,cols,delta=(comp['rows'],comp['cols'],comp['delta'])
 keep=rows<n_cfg
 rows,cols,delta=(rows[keep],cols[keep],delta[keep])
 ncta=n_cfg//R
 cta=rows//R
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max().item())+1 if rows.numel()else 1
 pmax+=pmax%2
 order=torch.argsort(cta.long()*65536+cols.long())
 cta,rows,cols,delta=(cta[order],rows[order],cols[order],delta[order])
 start=torch.zeros(ncta+1,dtype=torch.long,device=dev)
 start[1:]=torch.cumsum(counts,0)
 slot=torch.arange(cta.numel(),device=dev)-start[cta]+1
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=dev)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,slot,0]=(rows%R<<16|cols).to(torch.int32)
 tab[cta,slot,1]=delta.view(torch.int32)
 return(tab.contiguous(),pmax)
def bfp_sk2_prepare(weights,state):
 state['sk2']={}
 if not(bfp_USE_SK2 and state['sm90']):
  return
 dev=weights['o'].device
 shared={}
 for ci,cfg in enumerate(bfp_SK2_CONFIGS):
  name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  w=weights[layer]
  if layer=='router':
   hi=w.to(torch.bfloat16)
   lo=(w-hi.float()).to(torch.bfloat16)
   T,U=(w.shape[0]//8,w.shape[1]//64)
   tub=torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T,U,1024),bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T,U,1024)],dim=-1)
   stream=bfp_sk2_stream(tub,n_rows,R,NT,NWR,WSK,UPW)
   tab,pmax,b4=(state['dummy'],0,0)
  else:
   comp=state.setdefault('sk2_comp',{}).get(layer)
   if comp is None:
    comp=bfp_sk2_compress(w.contiguous())
    state['sk2_comp'][layer]=comp
   if comp is None:
    continue
   lkey=(layer,n_rows,R,NT,NWR,WSK,UPW)
   if lkey not in shared:
    shared[lkey]=(bfp_sk2_stream(comp['packed'],n_rows,R,NT,NWR,WSK,UPW),)+tuple(bfp_sk2_table(comp,n_rows,R))
   stream,tab,pmax=shared[lkey]
   b4=comp['base4']
  state['sk2'][name]=(ci,stream,tab,pmax,b4,n_rows)
 state.pop('sk2_comp',None)
def bfp__run_sk2(x,layer,m,n,k,state,dg=0,dbg=None):
 name=bfp__sk2_name(layer,m)
 ci,stream,tab,pmax,b4,n_rows=state['sk2'][name]
 out=torch.empty((m,n),dtype=torch.float32 if layer=='router' else torch.bfloat16,device=x.device)
 ext=bfp__get_ext()
 ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.sk2(stream,x,out,tab,pmax,b4,m,n,k,ci,bfp__sk2_tokr(m),dg,state['dummy']if dbg is None else dbg)
 return out
def bfp_fused_pooler_router(x,state):
 m=x.shape[0]
 assert m<=32 and state.get('sm90')and('pooler' in state['sk2'])and('router' in state['sk2'])
 ci,stream,tab,pmax,b4,n_rows=state['sk2']['pooler']
 rstream=state['sk2']['router'][1]
 if 'fused_part' not in state:
  state['fused_part']=torch.empty(32*4*32*8,dtype=torch.float32,device=x.device)
  state['fused_cnt']=torch.zeros(32,dtype=torch.int32,device=x.device)
 out=torch.empty((m,4096),dtype=torch.bfloat16,device=x.device)
 outr=torch.empty((m,256),dtype=torch.float32,device=x.device)
 ext=bfp__get_ext()
 ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.sk2f(stream,rstream,x,out,outr,tab,pmax,b4,state['fused_part'],state['fused_cnt'],m,bfp__sk2_tokr(m))
 return(out,outr)
bfp_SK2_PDL=0
def bfp__mt_key(m):
 return 0 if m==1 else 1 if m<=8 else 2 if m<=16 else 4 if m<=32 else 8
def bfp_prepare(weights):
 ext=bfp__get_ext()
 dev=weights['qkv_gate'].device
 sm90_=torch.cuda.get_device_capability()[0]>=9
 old_paths=not(sm90_ and bfp_USE_SK2)
 state={'raw':{},'cnt':{},'comp':{},'mid_cnt':{},'streams':{},'tabs':{},'base4':{}}
 state['dummy']=torch.zeros(2,dtype=torch.int32,device=dev)
 ws_floats=0
 for(lname,mtk),(splits,rgc,wsn,ks)in bfp_TMA_CONFIGS.items():
  mmax={0:1,1:8,2:16,4:32,8:64}[mtk]
  ws_floats=max(ws_floats,splits*mmax*bfp_w_rows[lname])
 for(lname,mm),(splits,rgc,wsn,ks)in bfp_TMA_ALT.items():
  ws_floats=max(ws_floats,splits*mm*bfp_w_rows[lname])
 state['ws_shared']=torch.empty(ws_floats,dtype=torch.float32,device=dev)
 gemm_floats=0
 for(lname,bn),(nwg,splits,stages)in bfp_GEMM_CONFIGS.items():
  gemm_floats=max(gemm_floats,bfp_w_rows[lname]//(64*nwg)*splits*(nwg*128)*(bn//2))
 for(lname,tok,nz),(nwg,splits,stages)in bfp_WIDE_CONFIGS.items():
  gemm_floats=max(gemm_floats,nz*(bfp_w_rows[lname]//(64*nwg))*splits*(nwg*64)*tok)
 state['mid_ws_shared']=torch.empty(gemm_floats,dtype=torch.float32,device=dev)
 if bfp_GEMM_DIAG:
  state['ws_shared_diag']=torch.empty(4*1024*1024,dtype=torch.float32,device=dev)
 for name,w in weights.items():
  if name=='router':
   hi=w.to(torch.bfloat16)
   lo=(w-hi.float()).to(torch.bfloat16)
   state['router_hi_t']=hi.t().contiguous()
   state['router_lo_t']=lo.t().contiguous()
   state['router_cat']=torch.cat([hi,lo],dim=1).contiguous()
   src=torch.stack([bfp_pack_fragments(hi),bfp_pack_fragments(lo)],dim=2).contiguous()
   comp,kk=(False,w.shape[1])
   c=None
   nrg_r=w.shape[0]//16
   u_all=w.shape[1]//64
   t=src.view(nrg_r,u_all,4,2,32,8).permute(0,1,3,2,4,5).contiguous()
   nwg_r=bfp_WIDE_CONFIGS['router',128,1][0]
   t=t.view(nrg_r//(4*nwg_r),4*nwg_r,u_all,2*4*32*8).permute(0,2,1,3).contiguous()
   state['streams']['router',0,4*nwg_r,1,4,w.shape[0]]=t
   for(lname,tok,nz),(nwg,splits,stages)in bfp_WIDE_CONFIGS.items():
    if lname=='router':
     state['cnt']['router','wide',tok,nz]=torch.zeros(w.shape[0]//16,dtype=torch.int32,device=dev)
  else:
   w=w.contiguous()
   state['raw'][name]=w
   c=bfp_pack_compressed(w)if name in bfp_COMPRESS else None
   if c is not None:
    src,comp=(c['packed'].transpose(0,1).contiguous(),True)
    state['base4'][name]=c['base4']
    del c['packed']
   else:
    src,comp=(bfp_pack_fragments(w),False)
   kk=w.shape[1]
  n=w.shape[0]
  state['comp'][name]=comp
  for(lname,mtk),(splits,rgc,wsn,ks)in bfp_TMA_CONFIGS.items():
   if lname!=name or not old_paths:
    continue
   n_cfg=1024 if name=='unpooler' and mtk<=1 else n
   key=(name,0 if wsn==1 else splits,rgc,wsn,ks,n_cfg)
   if key not in state['streams']:
    state['streams'][key]=bfp_build_stream(src,comp,n_cfg,kk,splits,rgc,wsn,ks)
   ckey=(name,splits,rgc,wsn,ks,n_cfg)
   if ckey not in state['cnt']:
    state['cnt'][ckey]=torch.zeros(n//16,dtype=torch.int32,device=dev)
   if comp and(name,splits,rgc,n_cfg)not in state['tabs']:
    state['tabs'][name,splits,rgc,n_cfg]=bfp_build_patch_table(c,n_cfg,kk,splits,rgc)
  if comp and old_paths:
   for(lname,mm),(splits,rgc,wsn,ks)in bfp_TMA_ALT.items():
    if lname!=name:
     continue
    n_cfg=1024 if name=='unpooler' and mm<=8 else n
    key=(name,0 if wsn==1 else splits,rgc,wsn,ks,n_cfg)
    if key not in state['streams']:
     state['streams'][key]=bfp_build_stream(src,comp,n_cfg,kk,splits,rgc,wsn,ks)
    ckey=(name,splits,rgc,wsn,ks,n_cfg)
    if ckey not in state['cnt']:
     state['cnt'][ckey]=torch.zeros(n//16,dtype=torch.int32,device=dev)
    if(name,splits,rgc,n_cfg)not in state['tabs']:
     state['tabs'][name,splits,rgc,n_cfg]=bfp_build_patch_table(c,n_cfg,kk,splits,rgc)
  for(lname,tok,nz),(nwg,splits,stages)in bfp_WIDE_CONFIGS.items():
   if lname!=name or not comp:
    continue
   rgc=4*nwg
   key=(name,0,rgc,1,4,n)
   if key not in state['streams']:
    state['streams'][key]=bfp_build_stream(src,comp,n,kk,splits,rgc,1,4)
   if(name,splits,rgc,n)not in state['tabs']:
    state['tabs'][name,splits,rgc,n]=bfp_build_patch_table(c,n,kk,splits,rgc)
   state['cnt'][name,'wide',tok,nz]=torch.zeros(n//16,dtype=torch.int32,device=dev)
  del src
  state['mid_cnt'][name]=torch.zeros(n//16,dtype=torch.int32,device=dev)
 state['sm90']=sm90_
 state['old_paths']=old_paths
 bfp_sk2_prepare(weights,state)
 if bfp_GEMM_DIAG and state['sm90']:
  state['wtile'],state['diag_cnt']=({},{})
  for layer in bfp_DIAG_LAYERS:
   state['wtile'][layer]=bfp_swizzle_tiles(state['raw'][layer],128)
   for a_s in(0,1):
    for sp_ in sorted({bfp_GEMM_CONFIGS[layer,128][1],bfp_GEMM_CONFIGS[layer,256][1],1}):
     state['diag_cnt'][layer,a_s,sp_]=torch.zeros(bfp_w_rows[layer]//16,dtype=torch.int32,device=dev)
 bfp__selftest(weights,state)
 bfp__autotune(weights,state)
 torch.cuda.empty_cache()
 return state
bfp_ROUTE_BF16=[(32,'skinny'),(256,'wide')]
bfp_WIDE_SM80_TEST=False
bfp_ROUTE_ROUTER=[(32,'skinny'),(256,'wide')]
def bfp__route(layer,m,sm90):
 for mmax,r in bfp_ROUTE_ROUTER if layer=='router' else bfp_ROUTE_BF16:
  if m<=mmax:
   if r=='gemm' and(not sm90):
    return 'torch'
   if r=='wide' and(not(sm90 or bfp_WIDE_SM80_TEST)):
    return 'torch'
   return r
 return 'torch'
def bfp__route_key(layer,m,route):
 if route=='sk2':
  return(layer,route,bfp__sk2_name(layer,m),bfp__sk2_tokr(m))
 if route=='skinny':
  return(layer,route,bfp__mt_key(m))
 if route=='wide':
  return(layer,route)+bfp__wide_key(m)
 return(layer,route,64 if m<=64 else 128 if m<=128 else 256)
bfp_SELFTEST_M=(1,8,16,32,33,128,200,256)
def bfp__selftest(weights,state):
 state['disabled']=set()
 g=torch.Generator(device=weights['o'].device)
 g.manual_seed(1234)
 for layer,w in weights.items():
  n,k=w.shape
  for m in bfp_SELFTEST_M:
   nn=1024 if layer=='unpooler' and m<=8 else n
   x=torch.randn(m,k,device=w.device,generator=g).to(torch.bfloat16)
   ref=x.double()@w[:nn].double().T
   if layer!='router':
    ref=ref.to(torch.bfloat16).double()
   tol=2e-05 if layer=='router' else 0.005
   for ch in bfp__candidates(layer,m,state):
    if ch[0]=='torch':
     continue
    key=('skinny_alt',layer,m)if ch[0]=='skinny' and ch[2][0]=='alt' else bfp__route_key(layer,m,ch[0])
    try:
     out=bfp__run(ch,x,layer,m,nn,k,state).double()
     torch.cuda.synchronize()
     err=((out-ref).norm()/ref.norm()).item()
    except RuntimeError:
     err=float('inf')
    if not err<tol:
     state['disabled'].add(key)
def bfp__run_skinny(x,layer,m,n,k,state,cfg,tu_key,dg=0):
 splits,rg,wsn,ks=cfg
 mtk=bfp__mt_key(m)
 out=torch.empty((m,n),dtype=torch.float32 if layer=='router' else torch.bfloat16,device=x.device)
 stream=state['streams'][layer,0 if wsn==1 else splits,rg,wsn,ks,n]
 cnt=state['cnt'][layer,splits,rg,wsn,ks,n]
 fn=bfp__get_ext().skinny_tma_a
 if state['comp'][layer]:
  tab,pmax=state['tabs'][layer,splits,rg,n]
  fn(stream,x,out,state['ws_shared'],cnt,tab,pmax,state['base4'][layer],m,n,k,k,splits,max(mtk,1),rg,wsn,1,bfp_w_rows[layer]//16,ks,dg)
 else:
  fn(stream,x,out,state['ws_shared'],cnt,state['dummy'],2,0,m,n,k,k,splits,max(mtk,1),rg,wsn,0,bfp_w_rows[layer]//16,ks,dg)
 return out
def bfp__run_wide(x,layer,m,n,k,state):
 tok,nz=bfp__wide_key(m)
 nwg,splits,_=bfp_WIDE_CONFIGS[layer,tok,nz]
 rgc=4*nwg
 if layer=='router':
  out=torch.empty((m,n),dtype=torch.float32,device=x.device)
  tab,pmax,b4=(state['dummy'],0,0)
 else:
  out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  (tab,pmax),b4=(state['tabs'][layer,splits,rgc,n],state['base4'][layer])
 bfp__get_ext().wide(state['streams'][layer,0,rgc,1,4,n],x,out,state['mid_ws_shared'],state['cnt'][layer,'wide',tok,nz],tab,pmax,b4,m,n,k,splits,nwg,tok)
 return out
def bfp__run_gemm(x,layer,m,n,k,state):
 bn=64 if m<=64 else 128 if m<=128 else 256
 nwg,splits,_=bfp_GEMM_CONFIGS[layer,bn]
 out=torch.empty((m,n),dtype=torch.float32 if layer=='router' else torch.bfloat16,device=x.device)
 w=state['router_cat']if layer=='router' else state['raw'][layer]
 bfp__get_ext().gemm90(w,state['dummy'],x,out,state['mid_ws_shared'],state['mid_cnt'][layer],m,n,w.shape[1],k,splits,nwg,bn,0)
 return out
def bfp__run_torch(x,layer,m,n,k,state):
 if layer=='router':
  acc=torch.mm(x,state['router_hi_t'],out_dtype=torch.float32)
  acc+=torch.mm(x,state['router_lo_t'],out_dtype=torch.float32)
  return acc
 return F.linear(x,state['raw'][layer][:n])
def bfp__run(choice,x,layer,m,n,k,state):
 kind=choice[0]
 if kind=='skinny':
  return bfp__run_skinny(x,layer,m,n,k,state,choice[1],choice[2])
 if kind=='wide':
  return bfp__run_wide(x,layer,m,n,k,state)
 if kind=='sk2':
  return bfp__run_sk2(x,layer,m,n,k,state)
 if kind=='gemm':
  return bfp__run_gemm(x,layer,m,n,k,state)
 if kind=='gq':
  return bfp__run_gq(x,layer,m,n,k,state)
 return bfp__run_torch(x,layer,m,n,k,state)
def bfp__static_choice(layer,m,state):
 route=bfp__route(layer,m,state['sm90'])
 if not state.get('old_paths',True):
  if route=='skinny':
   route='sk2' if bfp__sk2_name(layer,m)in state.get('sk2',{})and bfp__route_key(layer,m,'sk2')not in state.get('disabled',())else 'torch'
  elif route=='wide' and layer!='router' and(not bfp_WIDE_BF16):
   route='torch'
 if route!='torch' and bfp__route_key(layer,m,route)in state.get('disabled',()):
  route='gemm' if layer=='router' and route=='wide' and state['sm90']and(bfp__route_key(layer,m,'gemm')not in state['disabled'])else 'torch'
 if route=='skinny':
  mtk=bfp__mt_key(m)
  return('skinny',bfp_TMA_CONFIGS[layer,mtk],(layer,mtk))
 return(route,)
def bfp__candidates(layer,m,state):
 c=[bfp__static_choice(layer,m,state)]
 if c[0][0]=='skinny' and(layer,m)in bfp_TMA_ALT and(('skinny_alt',layer,m)not in state['disabled']):
  c.append(('skinny',bfp_TMA_ALT[layer,m],('alt',layer,m)))
 if c[0][0]=='wide' and layer=='router' and state['sm90']and(bfp__route_key(layer,m,'gemm')not in state['disabled']):
  c.append(('gemm',))
 if m<=32 and c[0][0]!='sk2' and(bfp__sk2_name(layer,m)in state.get('sk2',{}))and(bfp__route_key(layer,m,'sk2')not in state['disabled']):
  c.insert(0,('sk2',))
 if bfp_USE_GQ and state['sm90']and(32<m<=256)and(layer!='router')and((layer,bfp__gq_bn(m))in bfp_GQ_CONFIGS)and(bfp__route_key(layer,m,'gq')not in state['disabled']):
  c.insert(0,('gq',))
 if c[-1][0]!='torch' and all((ch[0]!='torch' for ch in c)):
  c.append(('torch',))
 return c
bfp_AUTOTUNE=True
bfp_TUNE_M=(1,16,32,8,128,256)
def bfp__autotune(weights,state):
 state['choice']={}
 if not bfp_AUTOTUNE:
  return
 dev=weights['o'].device
 flush=torch.ones(64*1024*1024//1024,1024,dtype=torch.float32,device=dev)
 sink=torch.empty(1024,dtype=torch.float32,device=dev)
 g=torch.Generator(device=dev)
 g.manual_seed(4321)
 reps=24
 for m in bfp_TUNE_M:
  for layer,w in weights.items():
   n=1024 if layer=='unpooler' and m<=8 else w.shape[0]
   k=w.shape[1]
   cands=bfp__candidates(layer,m,state)
   if len(cands)<2:
    continue
   x=torch.randn(m,k,device=dev,generator=g).to(torch.bfloat16)
   graphs=[]
   for ch in cands:
    bfp__run(ch,x,layer,m,n,k,state)
    torch.cuda.synchronize()
    gr=torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
     bfp__run(ch,x,layer,m,n,k,state)
    graphs.append(gr)
   evs=[]
   for r in range(reps):
    order=range(len(cands))if r%2==0 else reversed(range(len(cands)))
    for i in order:
     torch.sum(flush,dim=0,out=sink)
     e0=torch.cuda.Event(enable_timing=True)
     e1=torch.cuda.Event(enable_timing=True)
     e0.record()
     graphs[i].replay()
     e1.record()
     evs.append((i,e0,e1))
   torch.cuda.synchronize()
   per=[[]for _ in cands]
   for i,e0,e1 in evs:
    per[i].append(e0.elapsed_time(e1))
   med=[sorted(v)[len(v)//2]for v in per]
   best=min(range(len(cands)),key=lambda i:med[i])
   state['choice'][layer,m]=cands[best]
   state.setdefault('tune_log',[]).append((layer,m,[(c[0],round(1000*v,2))for c,v in zip(cands,med)]))
   del graphs
 del flush
 torch.cuda.synchronize()
def bfp__nearby_choice(layer,m,state):
 tm=1 if m<=1 else 8 if m<=8 else 16 if m<=16 else 32 if m<=32 else 128 if m<=128 else 256 if m<=256 else 0
 if not tm:
  return None
 ch=state.get('choice',{}).get((layer,tm))
 if ch is None:
  return None
 if ch[0]=='gq' and(layer,bfp__gq_bn(m))not in bfp_GQ_CONFIGS:
  return None
 return ch
def bfp_kernel_fn(data,state):
 x=data['x']
 cfg=data['config']
 layer,m,n,k=(cfg['layer'],cfg['m'],cfg['n'],cfg['k'])
 choice=state.get('choice',{}).get((layer,m))or bfp__nearby_choice(layer,m,state)or bfp__static_choice(layer,m,state)
 out=bfp__run(choice,x,layer,m,n,k,state)
 if bfp_GEMM_DIAG:
  bfp__diag(x,layer,m,n,k,state,choice)
 return out
def bfp__diag(x,layer,m,n,k,state,choice):
 if choice[0]=='skinny' and m==1 and(layer in('o','unpooler'))and state['comp'][layer]:
  for dg in(1,2,3):
   bfp__run_skinny(x,layer,m,n,k,state,choice[1],choice[2],dg)
def _bfp_prepare(weights,st):
 st['bfp']=None
 try:
  w5={k:weights[k].contiguous()for k in('qkv_gate','o','pooler','unpooler','router')}
  st['bfp']=bfp_prepare(w5)
 except Exception as ex:
  print('bfp disabled:',repr(ex)[:160],flush=True)
_BFP_LAYER={'qkv':'qkv_gate','o':'o','un':'unpooler','pool':'pooler','router':'router'}
BFP_PDL_N=2
PCX_CFG={('un',16):(5,0,0)}
def _pcx_val(role,T):
 P,d0,g,e=(tuple(PCX_CFG.get((role,T),PCX_CFG.get((role,0),(BFP_PDL_N,0,0,0))))+(0,))[:4]
 return 1<<30|P|d0<<4|g<<9|e<<14
def _bfp_pdl(T,role=None):
 global bfp_SK2_PDL
 bfp_SK2_PDL=_pcx_val(role,T)if _pdl(T)else 0
def _bfp_gemm(st,name,x,m,n,k):
 _bfp_pdl(m,name)
 return bfp_kernel_fn({'x':x,'config':{'layer':_BFP_LAYER[name],'m':m,'n':n,'k':k}},st['bfp'])
_MA_MMAX=384
_MA_EMAX=_MA_MMAX*8
WGS_FIXF=2*160*4*4096+2*160*4+136*16
WGS_XROWS=_MA_EMAX+8*(32+_MA_EMAX//32+8)
def _df_inter(inter):
 inter[128*4096:256*4096].view(torch.int16).fill_(-1)
 return inter
def _ma_make_scratch(dev):
 return[torch.zeros(8+1024+_MA_EMAX+4096,dtype=torch.int32,device=dev),torch.zeros(_MA_EMAX+_MA_EMAX*4096+WGS_FIXF,dtype=torch.float32,device=dev),_df_inter(torch.zeros((_MA_EMAX+2*WGS_XROWS)*4096,dtype=torch.bfloat16,device=dev))]
SCRATCH_GUARD=1<<16
SCRATCH_SENTINEL=1588444911
def _ma_prepare(weights,st):
 dev=weights['w13'].device
 I=H=4096
 rb=torch.arange(I//8,device=dev)
 g=torch.arange(8,device=dev)
 rowsA=torch.stack((8*rb[:,None]+g[None,:],I+8*rb[:,None]+g[None,:]),1).reshape(-1)
 rowsB=torch.arange(H,device=dev)
 wA,sA,wB,sB=([],[],[],[])
 for e in range(32):
  wA.append(_pack_codes(weights['w13'][e].view(torch.uint8),rowsA))
  sA.append(_pack_scales(weights['w13_sf'][e],rowsA))
  wB.append(_pack_codes(weights['w2'][e].view(torch.uint8),rowsB))
  sB.append(_pack_scales(weights['w2_sf'][e],rowsB))
 lut=(torch.arange(256,dtype=torch.int32,device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()*2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32)&65535
 lut=(lut|lut<<16).to(torch.int32)
 st['ma_w']=[torch.cat(wA),torch.cat(sA),weights['w13_gs'].float().contiguous(),torch.cat(wB),torch.cat(sB),weights['w2_gs'].float().contiguous(),lut.contiguous(),weights['post_expert_norm'].contiguous(),torch.cat([_fat_order(x,y)for x,y in zip(wA,sA)]),torch.cat([_fat_order(x,y)for x,y in zip(wB,sB)]),torch.cat([_unit_order(x,y)for x,y in zip(wA,sA)]),torch.cat([_unit_order(x,y)for x,y in zip(wB,sB)])]
 if '_wgs_on' in globals()and _wgs_on():
  st['ma_w'].append(torch.cat([_wgs_copy(weights['w13'][e].view(torch.uint8),weights['w13_sf'][e],_kperm_rows(rowsA),_MA_SC6W)for e in range(32)]))
  st['ma_w'].append(torch.cat([_wgs_copy(weights['w2'][e].view(torch.uint8),weights['w2_sf'][e],rowsB,_MA_SC6W)for e in range(32)]))
 st['ma_scratch']=[_guarded(t)for t in _ma_make_scratch(dev)]
def _to_i32(x64):
 x64=x64&4294967295
 return(x64-(x64>=2**31).to(torch.int64)*2**32).to(torch.int32)
def _repack_q(wp,interleave):
 E,R,_=wp.shape
 if interleave:
  wp=wp.view(E,2,R//32,16,2048).transpose(1,2).reshape(E,R,2048)
 x=wp.view(E,R//16,16,256,8).permute(0,1,3,2,4).to(torch.int64)
 B3=x[...,:8,:4]
 B2=x[...,8:,:4]
 B1=x[...,:8,4:]
 B0=x[...,8:,4:]
 w=B0&15|(B1&15)<<4|(B2&15)<<8|(B3&15)<<12|B0>>4<<16|B1>>4<<20|B2>>4<<24|B3>>4<<28
 w=_to_i32(w).reshape(E,R//16,64,4,32).permute(0,1,2,4,3).contiguous()
 return w
def _repack_s(sf,interleave):
 E,R,_=sf.shape
 if interleave:
  sf=sf.view(E,2,R//32,16,256).transpose(1,2).reshape(E,R,256)
 x=sf.view(E,R//16,16,64,4).permute(0,1,3,2,4)
 return torch.cat([x[:,:,:,:8,:],x[:,:,:,8:,:]],dim=-1).contiguous()
@triton.jit
def _gemm_splitk(X,W,P,T,N,K,KSPLIT:tl.constexpr,BN:tl.constexpr,BT:tl.constexpr,BK:tl.constexpr,USE_PDL:tl.constexpr=False):
 pn=tl.program_id(0)
 ps=tl.program_id(1)
 pt=tl.program_id(2)
 rn=pn*BN+tl.arange(0,BN)
 rt=pt*BT+tl.arange(0,BT)
 rk=tl.arange(0,BK)
 kbase=ps*KSPLIT
 w_ptr=W+rn[:,None].to(tl.int64)*K+(kbase+rk)[None,:]
 x_ptr=X+rt[None,:]*K+(kbase+rk)[:,None]
 tmask=rt[None,:]<T
 acc=tl.zeros([BN,BT],dtype=tl.float32)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 for _k in range(0,KSPLIT,BK):
  w=tl.load(w_ptr)
  x=tl.load(x_ptr,mask=tmask,other=0.0)
  acc=tl.dot(w,x,acc)
  w_ptr+=BK
  x_ptr+=BK
 tl.store(P+ps*T*N+rt[None,:]*N+rn[:,None],acc,mask=tmask)
@triton.jit
def _gemm_splitk_ng(X,G,W,P,T,N,K,KSPLIT:tl.constexpr,BN:tl.constexpr,BT:tl.constexpr,BK:tl.constexpr,USE_PDL:tl.constexpr=False):
 pn=tl.program_id(0)
 ps=tl.program_id(1)
 pt=tl.program_id(2)
 rn=pn*BN+tl.arange(0,BN)
 rt=pt*BT+tl.arange(0,BT)
 rk=tl.arange(0,BK)
 kbase=ps*KSPLIT
 w_ptr=W+rn[:,None].to(tl.int64)*K+(kbase+rk)[None,:]
 x_ptr=X+rt[None,:]*K+(kbase+rk)[:,None]
 g_ptr=G+rt[None,:]*K+(kbase+rk)[:,None]
 tmask=rt[None,:]<T
 acc=tl.zeros([BN,BT],dtype=tl.float32)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 for _k in range(0,KSPLIT,BK):
  w=tl.load(w_ptr)
  x=tl.load(x_ptr,mask=tmask,other=0.0).to(tl.float32)
  gt=tl.load(g_ptr,mask=tmask,other=0.0)
  x3=tl.reshape(x,[BK//64,64,BT])
  r=tl.rsqrt(tl.sum(x3*x3,1)/64.0+1e-05)
  xn=tl.reshape(x3*r[:,None,:],[BK,BT])*tl.sigmoid(gt)
  acc=tl.dot(w,xn.to(tl.bfloat16),acc)
  w_ptr+=BK
  x_ptr+=BK
  g_ptr+=BK
 tl.store(P+ps*T*N+rt[None,:]*N+rn[:,None],acc,mask=tmask)
@triton.jit
def _normgate(X,G,OUT,USE_PDL:tl.constexpr=False):
 t=tl.program_id(0)
 h=tl.arange(0,16)[:,None]
 d=tl.arange(0,64)[None,:]
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 x=tl.load(X+t*1024+h*64+d).to(tl.float32)
 x=x*tl.rsqrt(tl.sum(x*x,1)/64.0+1e-05)[:,None]
 x=x*tl.sigmoid(tl.load(G+t*1024+h*64+d))
 tl.store(OUT+t*1024+h*64+d,x.to(tl.bfloat16))
def dense_ng(x,gate,w,T,state=None):
 N,K=w.shape
 if T>32 or(state is not None and state.get('mm_pick',{}).get((T,'o'),False)):
  xn=torch.empty((T,K),device=x.device,dtype=torch.bfloat16)
  _normgate[T,](x,gate,xn,num_warps=4,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
  return dense(xn,w,T,state,'o')
 BN,BK=(64,128)
 BT=16 if T<=16 else 32
 S=1
 P=torch.empty((S,T,N),device=x.device,dtype=torch.float32)
 grid=(N//BN,S,triton.cdiv(T,BT))
 _gemm_splitk_ng[grid](x,gate,w,P,T,N,K,KSPLIT=K//S,BN=BN,BT=BT,BK=BK,num_warps=4,num_stages=4,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 return(P,S)
TUNED_T=(1,2,4,8,16,32,64,128,256)
def _bucket(T):
 for t in TUNED_T:
  if T<=t:
   return t
 return TUNED_T[-1]
BFP_MAX_T=32
def dense(x,w,T,state=None,name=None):
 N,K=w.shape
 pick=state.get('mm_pick',{}).get((T,name),False)if state is not None else False
 if pick=='bfp' and T<=BFP_MAX_T and(name in _BFP_LAYER)and(state.get('bfp')is not None):
  return(_bfp_gemm(state,name,x,T,N,K).view(1,T,N),1)
 if pick is True or pick=='bfp':
  out=torch.mm(x,w.t(),out_dtype=torch.float32)
  return(out.view(1,T,N),1)
 if T>32:
  out=torch.mm(x,w.t(),out_dtype=torch.float32)
  return(out.view(1,T,N),1)
 BN,BK=(64,128)
 BT=16 if T<=16 else 32
 tiles=N//BN*triton.cdiv(T,BT)
 S=1
 while tiles*S*2<=600 and K//(S*2)>=2*BK:
  S*=2
 P=torch.empty((S,T,N),device=x.device,dtype=torch.float32)
 grid=(N//BN,S,triton.cdiv(T,BT))
 _gemm_splitk[grid](x,w,P,T,N,K,KSPLIT=K//S,BN=BN,BT=BT,BK=BK,num_warps=4,num_stages=4,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 return(P,S)
@triton.jit
def _f32_to_e4m3(x):
 x=tl.minimum(tl.maximum(x,-448.0),448.0)
 bits=x.to(tl.int32,bitcast=True)
 sign=bits>>24&128
 a=tl.abs(x)
 sub=(a*512.0+0.5).to(tl.int32)
 ab=a.to(tl.int32,bitcast=True)
 r=ab+524287+(ab>>20&1)
 r=r&2146435072
 e=(r>>23)-120
 m=r>>20&7
 nrm=e<<3|m
 nrm=tl.minimum(nrm,126)
 code=tl.where(a<0.015625,sub,nrm)
 return code|sign
@triton.jit
def _qk_prep(P,S:tl.constexpr,T,POS,LOC,INVF,KC,VC,KS,VS,QOUT,Q8OUT,GOUT,qk_factor,ROPE:tl.constexpr,USE_PDL:tl.constexpr=False):
 t=tl.program_id(0)
 base=P+t*2304
 hq=tl.arange(0,16)[:,None]
 hk=tl.arange(0,2)[:,None]
 i=tl.arange(0,32)[None,:]
 d=tl.arange(0,64)[None,:]
 qe=tl.zeros([16,32],dtype=tl.float32)
 qo=tl.zeros([16,32],dtype=tl.float32)
 ke=tl.zeros([2,32],dtype=tl.float32)
 ko=tl.zeros([2,32],dtype=tl.float32)
 v=tl.zeros([2,64],dtype=tl.float32)
 g=tl.zeros([1024],dtype=tl.float32)
 gi=tl.arange(0,1024)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 for s in range(S):
  b=base+s*T*2304
  qe+=tl.load(b+hq*64+2*i)
  qo+=tl.load(b+hq*64+2*i+1)
  ke+=tl.load(b+1024+hk*64+2*i)
  ko+=tl.load(b+1024+hk*64+2*i+1)
  v+=tl.load(b+1152+hk*64+d)
  g+=tl.load(b+1280+gi)
 rq=tl.rsqrt(tl.sum(qe*qe+qo*qo,1)/64.0+1e-05)[:,None]
 rk=tl.rsqrt(tl.sum(ke*ke+ko*ko,1)/64.0+1e-05)[:,None]
 qe=qe*rq
 qo=qo*rq
 ke=ke*rk
 ko=ko*rk
 if ROPE:
  pos=tl.load(POS+t).to(tl.float32)
  ang=pos*tl.load(INVF+i)
  c=tl.cos(ang)
  sn=tl.sin(ang)
  qe,qo=(qe*c-qo*sn,qe*sn+qo*c)
  ke,ko=(ke*c-ko*sn,ke*sn+ko*c)
 qb=QOUT+t*1024+hq*64+2*i
 tl.store(qb,(qe*qk_factor).to(tl.bfloat16))
 tl.store(qb+1,(qo*qk_factor).to(tl.bfloat16))
 q8b=Q8OUT+t*1024+hq*64+2*i
 tl.store(q8b,_f32_to_e4m3(qe).to(tl.uint8))
 tl.store(q8b+1,_f32_to_e4m3(qo).to(tl.uint8))
 tl.store(GOUT+t*1024+gi,g)
 loc=tl.load(LOC+t).to(tl.int64)
 kinv=1.0/tl.load(KS)
 vinv=1.0/tl.load(VS)
 kb=KC+loc*128+hk*64+2*i
 tl.store(kb,_f32_to_e4m3(ke*kinv).to(tl.uint8))
 tl.store(kb+1,_f32_to_e4m3(ko*kinv).to(tl.uint8))
 tl.store(VC+loc*128+hk*64+d,_f32_to_e4m3(v*vinv).to(tl.uint8))
@triton.jit
def _attn_split(Q,KC,VC,PT,SEQ,KS,ACC,ML,pt_stride,page_size,window,sm_scale,L:tl.constexpr,NSPLIT:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SLIDING:tl.constexpr):
 b=tl.program_id(0)
 s=tl.program_id(1)
 seq=tl.load(SEQ+b)
 m_off=tl.arange(0,BM)
 l_idx=m_off//8
 hh=m_off%8
 row_ok=m_off<L*8
 qpos=seq+l_idx
 d=tl.arange(0,64)
 qrow=(b*L+l_idx)*16+hh
 q0=tl.load(Q+qrow[:,None]*64+d[None,:],mask=row_ok[:,None],other=0.0).to(tl.float16)
 q1=tl.load(Q+(qrow+8)[:,None]*64+d[None,:],mask=row_ok[:,None],other=0.0).to(tl.float16)
 total=seq+L
 if SLIDING:
  lo=tl.maximum(seq-window+1,0)
 else:
  lo=seq*0
 n=total-lo
 per=tl.cdiv(tl.cdiv(n,NSPLIT),BN)*BN
 kst=lo+s*per
 ken=tl.minimum(total,kst+per)
 scale=sm_scale*256.0*tl.load(KS)*1.4426950408889634
 m0=tl.full([BM],float('-inf'),dtype=tl.float32)
 m1=tl.full([BM],float('-inf'),dtype=tl.float32)
 l0=tl.zeros([BM],dtype=tl.float32)
 l1=tl.zeros([BM],dtype=tl.float32)
 a0=tl.zeros([BM,64],dtype=tl.float32)
 a1=tl.zeros([BM,64],dtype=tl.float32)
 for kb in range(kst,ken,BN):
  offs=kb+tl.arange(0,BN)
  kv_ok=offs<ken
  page=tl.load(PT+b*pt_stride+offs//page_size,mask=kv_ok,other=0)
  row=page.to(tl.int64)*page_size+offs%page_size
  kptr=row[:,None]*128+d[None,:]
  ok=kv_ok[None,:]&(offs[None,:]<=qpos[:,None])
  if SLIDING:
   ok=ok&(offs[None,:]>qpos[:,None]-window)
  k8=tl.load(KC+kptr,mask=kv_ok[:,None],other=0).to(tl.int32)
  k16=((k8&127)<<7|(k8&128)<<8).to(tl.int16).to(tl.float16,bitcast=True)
  k8b=tl.load(KC+kptr+64,mask=kv_ok[:,None],other=0).to(tl.int32)
  k16b=((k8b&127)<<7|(k8b&128)<<8).to(tl.int16).to(tl.float16,bitcast=True)
  v8=tl.load(VC+kptr,mask=kv_ok[:,None],other=0).to(tl.int32)
  v16=((v8&127)<<7|(v8&128)<<8).to(tl.int16).to(tl.float16,bitcast=True)
  v8b=tl.load(VC+kptr+64,mask=kv_ok[:,None],other=0).to(tl.int32)
  v16b=((v8b&127)<<7|(v8b&128)<<8).to(tl.int16).to(tl.float16,bitcast=True)
  sc=tl.where(ok,tl.dot(q0,tl.trans(k16))*scale,float('-inf'))
  mn=tl.maximum(m0,tl.max(sc,1))
  mu=tl.where(mn==float('-inf'),0.0,mn)
  p=tl.exp2(sc-mu[:,None])
  al=tl.exp2(m0-mu)
  l0=l0*al+tl.sum(p,1)
  a0=a0*al[:,None]+tl.dot(p.to(tl.float16),v16)
  m0=mn
  sc=tl.where(ok,tl.dot(q1,tl.trans(k16b))*scale,float('-inf'))
  mn=tl.maximum(m1,tl.max(sc,1))
  mu=tl.where(mn==float('-inf'),0.0,mn)
  p=tl.exp2(sc-mu[:,None])
  al=tl.exp2(m1-mu)
  l1=l1*al+tl.sum(p,1)
  a1=a1*al[:,None]+tl.dot(p.to(tl.float16),v16b)
  m1=mn
 ob0=((b*2+0)*NSPLIT+s)*BM+m_off
 ob1=((b*2+1)*NSPLIT+s)*BM+m_off
 tl.store(ACC+ob0[:,None]*64+d[None,:],a0)
 tl.store(ACC+ob1[:,None]*64+d[None,:],a1)
 tl.store(ML+ob0*2,m0)
 tl.store(ML+ob0*2+1,l0)
 tl.store(ML+ob1*2,m1)
 tl.store(ML+ob1*2+1,l1)
@triton.jit
def _attn_combine(ACC,ML,GATE,VS,OUT,L:tl.constexpr,NSPLIT:tl.constexpr,BM:tl.constexpr,SB:tl.constexpr,NORMGATE:tl.constexpr=True):
 t=tl.program_id(0)
 h=tl.program_id(1)
 b=t//L
 l=t%L
 g=h//8
 m_row=l*8+h%8
 d=tl.arange(0,64)
 base=(b*2+g)*NSPLIT
 M=tl.full([SB],float('-inf'),dtype=tl.float32)
 for s0 in range(0,NSPLIT,SB):
  sidx=s0+tl.arange(0,SB)
  sm=sidx<NSPLIT
  M=tl.maximum(M,tl.load(ML+((base+sidx)*BM+m_row)*2,mask=sm,other=float('-inf')))
 Mx=tl.max(M,0)
 Mx=tl.where(Mx==float('-inf'),0.0,Mx)
 den=tl.zeros([SB],dtype=tl.float32)
 num=tl.zeros([64],dtype=tl.float32)
 for s0 in range(0,NSPLIT,SB):
  sidx=s0+tl.arange(0,SB)
  sm=sidx<NSPLIT
  rows=(base+sidx)*BM+m_row
  m_s=tl.load(ML+rows*2,mask=sm,other=float('-inf'))
  l_s=tl.load(ML+rows*2+1,mask=sm,other=0.0)
  w=tl.exp2(m_s-Mx)
  den+=w*l_s
  a=tl.load(ACC+rows[:,None]*64+d[None,:],mask=sm[:,None],other=0.0)
  num+=tl.sum(w[:,None]*a,0)
 o=num/tl.sum(den,0)*(256.0*tl.load(VS))
 if NORMGATE:
  o=o*tl.rsqrt(tl.sum(o*o,0)/64.0+1e-05)
  gt=tl.load(GATE+t*1024+h*64+d)
  o=o*tl.sigmoid(gt)
 tl.store(OUT+t*1024+h*64+d,o.to(tl.bfloat16))
@triton.jit
def _gemm_o(X,G,W,AOUT,SUMS,STREAM,A1,B1,T,N,K:tl.constexpr,BN:tl.constexpr,BT:tl.constexpr,BK:tl.constexpr,NORMGATE:tl.constexpr):
 pn=tl.program_id(0)
 pt=tl.program_id(1)
 rn=pn*BN+tl.arange(0,BN)
 rt=pt*BT+tl.arange(0,BT)
 rk=tl.arange(0,BK)
 tmask=rt[None,:]<T
 acc=tl.zeros([BN,BT],dtype=tl.float32)
 w_ptr=W+rn[:,None].to(tl.int64)*K+rk[None,:]
 x_ptr=X+rt[None,:]*K+rk[:,None]
 for _k in range(0,K,BK):
  w=tl.load(w_ptr)
  if NORMGATE:
   xv=tl.load(x_ptr,mask=tmask,other=0.0).to(tl.float32)
   gv=tl.load(G+rt[None,:]*K+(rk[:,None]+_k))
   xr=tl.reshape(xv,[BK//64,64,BT])
   rs=tl.rsqrt(tl.sum(xr*xr,1)/64.0+1e-05)
   xv=tl.reshape(xr*rs[:,None,:],[BK,BT])*tl.sigmoid(gv)
   x=xv.to(tl.bfloat16)
  else:
   x=tl.load(x_ptr,mask=tmask,other=0.0)
  acc=tl.dot(w,x,acc)
  w_ptr+=BK
  x_ptr+=BK
 tl.store(AOUT+rt[None,:]*N+rn[:,None],acc,mask=tmask)
 st=tl.load(STREAM+rt[None,:]*N+rn[:,None],mask=tmask,other=0.0)
 a1v,b1v=_gate_ab(A1,rn)
 as_=a1v[:,None]*st
 ba=b1v[:,None]*acc
 ok=(rt[None,:]<T)+tl.zeros([BN,BT],tl.int1)
 q0=tl.sum(tl.where(ok,acc*acc,0.0),0)
 q1=tl.sum(tl.where(ok,as_*as_,0.0),0)
 q2=tl.sum(tl.where(ok,as_*ba,0.0),0)
 q3=tl.sum(tl.where(ok,ba*ba,0.0),0)
 m=rt<T
 tl.atomic_add(SUMS+rt*4+0,q0,mask=m)
 tl.atomic_add(SUMS+rt*4+1,q1,mask=m)
 tl.atomic_add(SUMS+rt*4+2,q2,mask=m)
 tl.atomic_add(SUMS+rt*4+3,q3,mask=m)
@triton.jit
def _bnd1_apply(AOUT,SUMS,STREAM,A1,B1,G,S1OUT,HOUT,N:tl.constexpr,BC:tl.constexpr):
 t=tl.program_id(0)
 c0=tl.program_id(1)*BC
 offs=c0+tl.arange(0,BC)
 s0=tl.load(SUMS+t*4+0)
 s1q=tl.load(SUMS+t*4+1)
 s2q=tl.load(SUMS+t*4+2)
 s3q=tl.load(SUMS+t*4+3)
 r=tl.rsqrt(s0/N+1e-08)
 r1=tl.rsqrt((s1q+2.0*r*s2q+r*r*s3q)/N+1e-05)
 a=tl.load(AOUT+t*N+offs)
 a1v,b1v=_gate_ab(A1,offs)
 s1=a1v*tl.load(STREAM+t*N+offs)+b1v*a*r
 tl.store(S1OUT+t*N+offs,s1)
 tl.store(HOUT+t*N+offs,(s1*r1*(1.0+tl.load(G+offs).to(tl.float32))).to(tl.bfloat16))
@triton.jit
def _route_a(P,S:tl.constexpr,T,BIAS,IDS,WTS,LS,LIDS,POOL,PSUM,BC:tl.constexpr):
 t=tl.program_id(0)
 j=tl.program_id(1)
 c=j*BC+tl.arange(0,BC)
 pooled=tl.zeros([BC],dtype=tl.float32)
 for s in range(S):
  pooled+=tl.load(P+(s*T+t)*4608+c)
 tl.store(POOL+t*4096+c,pooled)
 tl.atomic_add(PSUM+t,tl.sum(pooled*pooled,0))
 if j==0:
  e=tl.arange(0,256)
  logit=tl.zeros([256],dtype=tl.float32)
  for s in range(S):
   b=P+(s*T+t)*4608
   logit+=tl.load(b+4096+e)+tl.load(b+4352+e)
  sc=tl.sigmoid(logit*0.1767766952966369)
  sel=sc+tl.load(BIAS+e)
  k8=tl.arange(0,8)
  ids=tl.zeros([8],dtype=tl.int32)
  wv=tl.zeros([8],dtype=tl.float32)
  for k in tl.static_range(8):
   idx=tl.argmax(sel,0)
   val=tl.sum(tl.where(e==idx,sc,0.0),0)
   ids=tl.where(k8==k,idx,ids)
   wv=tl.where(k8==k,val,wv)
   sel=tl.where(e==idx,float('-inf'),sel)
  wv=wv/(tl.sum(wv,0)+1e-15)
  tl.store(IDS+t*8+k8,ids)
  lid=(ids-tl.load(LS)+256)%256
  tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
  tl.store(WTS+t*8+k8,wv)
@triton.jit
def _route_b(POOL,PSUM,GPRE,XOUT,BC:tl.constexpr,PERMUTED:tl.constexpr):
 t=tl.program_id(0)
 c=tl.program_id(1)*BC+tl.arange(0,BC)
 r=tl.rsqrt(tl.load(PSUM+t)/4096.0+1e-05)
 x=tl.load(POOL+t*4096+c)*r*(1.0+tl.load(GPRE+c).to(tl.float32))
 if PERMUTED:
  ch=c//64
  kk=c%64
  kb=kk//16
  rr=kk%16
  po=((t*64+ch)*4+rr%8//2)*16+kb*4+rr//8*2+rr%2
  tl.store(XOUT+po,x.to(tl.bfloat16).to(tl.float16))
 else:
  tl.store(XOUT+t*4096+c,x.to(tl.bfloat16))
@triton.jit
def _bnd2_sums(P,S:tl.constexpr,T,NU:tl.constexpr,S1,A2,B2,GPOST,FOUT,SUMS,BC:tl.constexpr,LD:tl.constexpr=0):
 t=tl.program_id(0)
 c=tl.program_id(1)*BC+tl.arange(0,BC)
 m=c<NU
 f=tl.zeros([BC],dtype=tl.float32)
 for s in range(S):
  f+=tl.load(P+(s*T+t)*(LD if LD else NU)+c,mask=m,other=0.0)
 f=f*(1.0+tl.load(GPOST+c).to(tl.float32))
 tl.store(FOUT+t*8192+c,f)
 st=tl.load(S1+t*8192+c)
 a2v,b2v=_gate_ab(A2,c)
 as_=a2v*st
 bf=b2v*f
 tl.atomic_add(SUMS+t*4+0,tl.sum(f*f,0))
 tl.atomic_add(SUMS+t*4+1,tl.sum(as_*as_,0))
 tl.atomic_add(SUMS+t*4+2,tl.sum(as_*bf,0))
 tl.atomic_add(SUMS+t*4+3,tl.sum(bf*bf,0))
@triton.jit
def _bnd2_apply(FOUT,SUMS,S1,A2,B2,GNEXT,SOUT,HOUT,N:tl.constexpr,BC:tl.constexpr):
 t=tl.program_id(0)
 c=tl.program_id(1)*BC+tl.arange(0,BC)
 s0=tl.load(SUMS+t*4+0)
 s1q=tl.load(SUMS+t*4+1)
 s2q=tl.load(SUMS+t*4+2)
 s3q=tl.load(SUMS+t*4+3)
 r=tl.rsqrt(s0/N+1e-08)
 r2=tl.rsqrt((s1q+2.0*r*s2q+r*r*s3q)/N+1e-05)
 a2v,b2v=_gate_ab(A2,c)
 s2=a2v*tl.load(S1+t*N+c)+b2v*tl.load(FOUT+t*N+c)*r
 tl.store(SOUT+t*N+c,s2)
 tl.store(HOUT+t*N+c,(s2*r2*(1.0+tl.load(GNEXT+c).to(tl.float32))).to(tl.bfloat16))
@triton.jit
def _gate_ab(G,offs):
 w=tl.load(G+offs).to(tl.float32)/0.3
 beta=tl.sigmoid(w)
 alpha=tl.sqrt(tl.maximum(tl.sigmoid(-w)*(1.0+beta),0.001))
 return(alpha,beta)
@triton.jit
def _boundary1(P,S:tl.constexpr,T,STREAM,A1,B1,G,S1OUT,HOUT,ROUTER_OUT,WRITE_ROUTER:tl.constexpr=False,USE_PDL:tl.constexpr=False):
 t=tl.program_id(0)
 offs=tl.arange(0,8192)
 a1v,b1v=_gate_ab(A1,offs)
 stv=tl.load(STREAM+t*8192+offs)
 gw=1.0+tl.load(G+offs).to(tl.float32)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 a=tl.zeros([8192],dtype=tl.float32)
 for s in range(S):
  a+=tl.load(P+(s*T+t)*8192+offs)
 n=a*tl.rsqrt(tl.sum(a*a,0)/8192.0+1e-08)
 s1=a1v*stv+b1v*n
 tl.store(S1OUT+t*8192+offs,s1)
 hh=s1*tl.rsqrt(tl.sum(s1*s1,0)/8192.0+1e-05)*gw
 tl.store(HOUT+t*8192+offs,hh.to(tl.bfloat16))
 if WRITE_ROUTER:
  tl.store(ROUTER_OUT+t*8192+offs,hh)
@triton.jit
def _route(P,S:tl.constexpr,T,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,PERMUTED:tl.constexpr,USE_PDL:tl.constexpr=False):
 t=tl.program_id(0)
 e=tl.arange(0,256)
 logit=tl.zeros([256],dtype=tl.float32)
 pooled=tl.zeros([4096],dtype=tl.float32)
 c=tl.arange(0,4096)
 biasv=tl.load(BIAS+e)
 gpre=1.0+tl.load(GPRE+c).to(tl.float32)
 lsv=tl.load(LS)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 for s in range(S):
  b=P+(s*T+t)*4608
  logit+=tl.load(b+4096+e)+tl.load(b+4352+e)
  pooled+=tl.load(b+c)
 sc=tl.sigmoid(logit*0.1767766952966369)
 sel=sc+biasv
 k8=tl.arange(0,8)
 ids=tl.zeros([8],dtype=tl.int32)
 wv=tl.zeros([8],dtype=tl.float32)
 for k in tl.static_range(8):
  idx=tl.argmax(sel,0)
  val=tl.sum(tl.where(e==idx,sc,0.0),0)
  ids=tl.where(k8==k,idx,ids)
  wv=tl.where(k8==k,val,wv)
  sel=tl.where(e==idx,float('-inf'),sel)
 wv=wv/(tl.sum(wv,0)+1e-15)
 tl.store(IDS+t*8+k8,ids)
 lid=(ids-lsv+256)%256
 tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
 tl.store(WTS+t*8+k8,wv)
 x=pooled*tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)*gpre
 ch=c//64
 kk=c%64
 kb=kk//16
 r=kk%16
 if PERMUTED:
  po=((t*64+ch)*4+r%8//2)*16+kb*4+r//8*2+r%2
  tl.store(XOUT+po,x.to(tl.bfloat16).to(tl.float16))
 else:
  tl.store(XOUT+t*4096+c,x.to(tl.bfloat16))
@triton.jit
def _route_split(POOLED,LOGITS,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,PERMUTED:tl.constexpr,USE_PDL:tl.constexpr=False):
 t=tl.program_id(0)
 e=tl.arange(0,256)
 c=tl.arange(0,4096)
 biasv=tl.load(BIAS+e)
 gpre=1.0+tl.load(GPRE+c).to(tl.float32)
 lsv=tl.load(LS)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 logit=tl.load(LOGITS+t*256+e)
 pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
 sc=tl.sigmoid(logit*0.1767766952966369)
 sel=sc+biasv
 k8=tl.arange(0,8)
 ids=tl.zeros([8],dtype=tl.int32)
 wv=tl.zeros([8],dtype=tl.float32)
 for k in tl.static_range(8):
  idx=tl.argmax(sel,0)
  val=tl.sum(tl.where(e==idx,sc,0.0),0)
  ids=tl.where(k8==k,idx,ids)
  wv=tl.where(k8==k,val,wv)
  sel=tl.where(e==idx,float('-inf'),sel)
 wv=wv/(tl.sum(wv,0)+1e-15)
 tl.store(IDS+t*8+k8,ids)
 lid=(ids-lsv+256)%256
 tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
 tl.store(WTS+t*8+k8,wv)
 x=pooled*tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)*gpre
 ch=c//64
 kk=c%64
 kb=kk//16
 r=kk%16
 if PERMUTED:
  po=((t*64+ch)*4+r%8//2)*16+kb*4+r//8*2+r%2
  tl.store(XOUT+po,x.to(tl.bfloat16).to(tl.float16))
 else:
  tl.store(XOUT+t*4096+c,x.to(tl.bfloat16))
@triton.jit
def _pexp_norm_sum(x_ptr,w_ptr,s_ptr,out_ptr,ids_ptr,TOPK:tl.constexpr,H:tl.constexpr,eps,BLOCK_H:tl.constexpr):
 tok=tl.program_id(0)
 offs=tl.arange(0,BLOCK_H)
 mask=offs<H
 w=1.0+tl.load(w_ptr+offs,mask=mask,other=0.0).to(tl.float32)
 acc=tl.zeros([BLOCK_H],dtype=tl.float32)
 for k in tl.static_range(TOPK):
  if tl.load(ids_ptr+tok*TOPK+k)>=0:
   x=tl.load(x_ptr+(tok*TOPK+k)*H+offs,mask=mask,other=0.0).to(tl.float32)
   y=x*w
   y=y*tl.rsqrt(tl.sum(y*y,axis=0)/H+eps)
   acc+=y*tl.load(s_ptr+tok*TOPK+k).to(tl.float32)
 tl.store(out_ptr+tok*H+offs,acc.to(out_ptr.dtype.element_ty),mask=mask)
@triton.jit
def _boundary2(P,S:tl.constexpr,T,NU:tl.constexpr,S1,A2,B2,GPOST,GNEXT,SOUT,HOUT,USE_PDL:tl.constexpr=False,LD:tl.constexpr=0):
 t=tl.program_id(0)
 offs=tl.arange(0,8192)
 m=offs<NU
 gp=1.0+tl.load(GPOST+offs).to(tl.float32)
 gn=1.0+tl.load(GNEXT+offs).to(tl.float32)
 a2v,b2v=_gate_ab(A2,offs)
 s1v=tl.load(S1+t*8192+offs)
 if USE_PDL:
  tl.extra.cuda.gdc_launch_dependents()
  tl.extra.cuda.gdc_wait()
 f=tl.zeros([8192],dtype=tl.float32)
 for s in range(S):
  f+=tl.load(P+(s*T+t)*(LD if LD else NU)+offs,mask=m,other=0.0)
 f=f*gp
 n=f*tl.rsqrt(tl.sum(f*f,0)/8192.0+1e-08)
 s2=a2v*s1v+b2v*n
 tl.store(SOUT+t*8192+offs,s2)
 hh=s2*tl.rsqrt(tl.sum(s2*s2,0)/8192.0+1e-05)*gn
 tl.store(HOUT+t*8192+offs,hh.to(tl.bfloat16))
def _marlin_experts(x,topk_weights,topk_ids,state):
 from sgl_kernel.scalar_type import scalar_types
 from sglang.kernels.ops.activation.activation import silu_and_mul
 from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
 from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
 bank=state['bank']
 num_tokens,size_k=x.shape
 size_n=bank['size_n']
 gemm1_n=2*size_n
 local_ids=topk_ids
 mc=state.get('marlin_cfg',{})
 cfgm=mc.get(num_tokens,mc.get(_bucket(num_tokens)))
 if cfgm is None:
  for block_size_m in(8,16,32,48,64):
   if num_tokens*TOP_K/LOCAL_EXPERTS/block_size_m<0.9:
    break
  atomic=False
 else:
  block_size_m,atomic=cfgm
 sorted_ids,block_experts,n_padded=moe_align_block_size(local_ids,block_size_m,N_EXPERTS)
 cache2=torch.empty((num_tokens*TOP_K,size_n),device=x.device,dtype=x.dtype)
 cache13=torch.empty((num_tokens*TOP_K*max(gemm1_n,size_k),),device=x.device,dtype=x.dtype)
 cache1=cache13[:num_tokens*TOP_K*gemm1_n].view(-1,gemm1_n)
 cache3=cache13[:num_tokens*TOP_K*size_k].view(-1,size_k)
 common=dict(moe_block_size=block_size_m,mul_topk_weights=False,is_ep=True,b_q_type=scalar_types.float4_e2m1f,is_k_full=True,use_atomic_add=atomic,use_fp32_reduce=True,is_zp_float=False)
 ws=bank['workspace']
 cache1=moe_wna16_marlin_gemm(x,cache1,bank['w13'],None,bank['w13_s'],bank['w13_gs'],None,None,None,ws,sorted_ids,block_experts,n_padded,topk_weights,top_k=TOP_K,size_m=num_tokens,size_n=gemm1_n,size_k=size_k,**common)
 silu_and_mul(cache1.view(-1,gemm1_n),cache2,expert_ids=local_ids.view(-1),expert_step=1)
 y=moe_wna16_marlin_gemm(cache2,cache3,bank['w2'],None,bank['w2_s'],bank['w2_gs'],None,None,None,ws,sorted_ids,block_experts,n_padded,topk_weights,top_k=1,size_m=num_tokens*TOP_K,size_n=size_k,size_k=size_n,**common).view(num_tokens,TOP_K,size_k)
 m=torch.empty((num_tokens,size_k),device=x.device,dtype=x.dtype)
 _pexp_norm_sum[num_tokens,](y,state['g_postexp'],topk_weights,m,local_ids,TOPK=TOP_K,H=size_k,eps=1e-08,BLOCK_H=4096,num_warps=8,num_stages=2)
 return m
def _graph_time(fn,flush,reps=9):
 fn()
 torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  fn()
 ts=[]
 for _ in range(reps):
  _FLUSH_SINK.copy_(flush.sum())
  a=torch.cuda.Event(enable_timing=True)
  b=torch.cuda.Event(enable_timing=True)
  a.record()
  g.replay()
  b.record()
  torch.cuda.synchronize()
  ts.append(a.elapsed_time(b)*1000.0)
 ts.sort()
 return ts[len(ts)//2]
_FLUSH_SINK=None
def _calib_bias(st,dev,g,log=False):
 router=st['pr'][D_EXPERT:].float()
 router=router[:N_EXPERTS]+router[N_EXPERTS:]
 gc=torch.Generator(device=dev).manual_seed(987654321)
 h=torch.randn(512,HIDDEN,generator=gc,device=dev)
 h=h*torch.rsqrt(h.pow(2).mean(-1,keepdim=True)+1e-05)
 sc=torch.sigmoid(h.double()@router.double().T*ROUTER_MULT).float()
 idx=torch.arange(LOCAL_EXPERTS,device=dev).float()
 def stats(shape,delta):
  sel=sc+st['bias']
  sel[:,:LOCAL_EXPERTS]+=delta*shape
  ids=sel.topk(TOP_K,dim=-1).indices
  loc=ids<LOCAL_EXPERTS
  rpt=float(loc.float().sum(-1).mean())
  counts=[torch.unique(ids[i:i+32][loc[i:i+32]]).numel()for i in range(0,512,32)]
  d32=sum(counts)/len(counts)
  return(rpt,d32)
 best=None
 for width in(2.0,3.0,4.5,6.0,9.0):
  shape=torch.exp(-idx/width)
  lo,hi=(0.0,3.0)
  for _ in range(14):
   mid=0.5*(lo+hi)
   if stats(shape,mid)[0]<1.6:
    lo=mid
   else:
    hi=mid
  rpt,d32=stats(shape,hi)
  if best is None or abs(d32-15.7)<abs(best[3]-15.7):
   best=(shape,hi,rpt,d32)
 st['bias'][:LOCAL_EXPERTS]+=best[1]*best[0]
 if log:
  print(f'calib delta {best[1]:.3f} routes/token {best[2]:.2f} experts@32 {best[3]:.1f}',flush=True)
def _tune(st,log=False):
 dev=st['qkv'].device
 global _FLUSH_SINK
 flush=torch.zeros(int(60000000.0),dtype=torch.float32,device=dev)
 _FLUSH_SINK=torch.zeros((),dtype=torch.float32,device=dev)
 g=torch.Generator(device=dev).manual_seed(12345)
 bias0=st['bias'].clone()
 _calib_bias(st,dev,g,log)
 st['moe_pick']={}
 st['gluev2']={}
 st['marlin_cfg']={}
 st['mm_pick']={}
 for T in(1,2,4,8,16,32,64,128,256):
  data={'stream':torch.randn(T,HIDDEN,generator=g,device=dev),'local_start':torch.zeros(1,dtype=torch.int32,device=dev)}
  o_in=(torch.randn(T,1024,generator=g,device=dev)*0.1).to(torch.bfloat16)
  if T<=4:
   want=max(2,int(round(2.57*T/1.0))if T==1 else 2*T)
   for _ in range(40):
    _o,_s,_ids=_after_attention(data,st,o_in,None,T)
    if int(((_ids>=0)&(_ids<LOCAL_EXPERTS)).sum())>=min(want,8*T):
     break
    data['stream']=torch.randn(T,HIDDEN,generator=g,device=dev)
    o_in=(torch.randn(T,1024,generator=g,device=dev)*0.1).to(torch.bfloat16)
  best,bestt,bestv2=(None,1e+30,True)
  times,dfltv2=({},False)
  msg=[]
  nloc=ndis=-1
  for name,w,K in(('qkv',st['qkv'],HIDDEN),('o',st['o'],1024),('pr',st['pr'],HIDDEN),('un',st['unpool_slice']if T<=8 else st['unpool'],D_EXPERT)):
   xd=(torch.randn(T,K,generator=g,device=dev)*0.1).to(torch.bfloat16)
   if st.get('bfp')is not None:
    st['mm_pick'][T,name]='bfp'
    try:
     if name=='pr':
      t_bfp=_graph_time(lambda:(_bfp_gemm(st,'pool',xd,T,D_EXPERT,HIDDEN),_bfp_gemm(st,'router',xd,T,N_EXPERTS,HIDDEN)),flush,reps=5)
     else:
      nn=w.shape[0]
      t_bfp=_graph_time(lambda:_bfp_gemm(st,name,xd,T,nn,K),flush,reps=5)
    except Exception:
     t_bfp=1e+30
   else:
    t_bfp=1e+30
   st['mm_pick'][T,name]=False
   try:
    t_tri=_graph_time(lambda:dense(xd,w,T,st,name),flush,reps=5)
   except Exception:
    t_tri=1e+30
   st['mm_pick'][T,name]=True
   try:
    t_mm=_graph_time(lambda:dense(xd,w,T,st,name),flush,reps=5)
   except Exception:
    t_mm=1e+30
   t_bfpf=1e+30
   if name=='pr' and T<=32 and(st.get('bfp')is not None)and('bfp_fused_pooler_router' in globals()):
    try:
     t_bfpf=_graph_time(lambda:bfp_fused_pooler_router(xd,st['bfp']),flush,reps=5)
    except Exception:
     t_bfpf=1e+30
   opts={False:t_tri,True:t_mm,'bfp':t_bfp,'bfpf':t_bfpf}
   bestp=min(opts,key=lambda p:opts[p])
   st['mm_pick'][T,name]=bestp
   if log:
    msg.append(f"{name}{ {False: 'T', True: 'M', 'bfp': 'B', 'bfpf': 'F'}[bestp]}:{opts[bestp]:.0f}")
  if st['bank']is not None and T<=384:
   xm=(torch.randn(T,D_EXPERT,generator=g,device=dev)*0.1).to(torch.bfloat16)
   raw=torch.randint(0,N_EXPERTS,(T,8),generator=g,device=dev,dtype=torch.int32)
   mids=torch.where(raw<LOCAL_EXPERTS,raw,torch.full_like(raw,-1)).contiguous()
   mwt=torch.full((T,8),0.125,device=dev)
   bestm,bestmt=(None,1e+30)
   for bs in(8,16,32,48,64):
    for atomic in(False,True):
     st['marlin_cfg'][T]=(bs,atomic)
     try:
      tm=_graph_time(lambda:_marlin_experts(xm,mwt,mids,st),flush,reps=5)
     except Exception:
      continue
     if tm<bestmt:
      bestm,bestmt=((bs,atomic),tm)
   if bestm is not None:
    st['marlin_cfg'][T]=bestm
    if log:
     msg.append(f"mcfg{bestm[0]}{('a' if bestm[1] else '')}:{bestmt:.0f}")
   else:
    st['marlin_cfg'].pop(T,None)
  cands=[c for c in('marlin','agent')if(c!='marlin' or st['bank']is not None)and(c!='agent' or st['ma_ok'])]
  for moe in cands:
   if moe=='marlin' and st['bank']is None:
    continue
   if moe=='agent' and(not st['ma_ok']):
    continue
   st['moe_pick'][T]=moe
   for v2 in(False,):
    st['gluev2'][T]=v2
    try:
     t=_graph_time(lambda:_after_attention(data,st,o_in,None,T),flush)
    except Exception as ex:
     if log:
      msg.append(f'{moe[:3]}{(2 if v2 else 1)}:X{repr(ex)[:40]}')
     continue
    if log:
     msg.append(f'{moe[:3]}{(2 if v2 else 1)}:{t:.0f}')
     if nloc<0:
      _o,_s,_ids=_after_attention(data,st,o_in,None,T)
      loc=_ids[(_ids>=0)&(_ids<LOCAL_EXPERTS)]
      nloc,ndis=(int(loc.numel()),int(torch.unique(loc).numel()))
    if t<times.get(moe,1e+30):
     times[moe]=t
     if moe==DEFAULT_MOE:
      dfltv2=v2
    if t<bestt:
     best,bestt,bestv2=(moe,t,v2)
  if DEFAULT_MOE in times and best is not None and(best!=DEFAULT_MOE)and(times[best]>TUNE_MARGIN*times[DEFAULT_MOE]):
   best,bestv2=(DEFAULT_MOE,dfltv2)
  st['moe_pick'][T]=best if best is not None else DEFAULT_MOE
  st['gluev2'][T]=bestv2
  if log:
   print(f'T{T}/{nloc}r{ndis}e '+' '.join(msg),flush=True)
 st['bias'].copy_(bias0)
 st['pbmax']=0 if FORCE_PBMAX is None else FORCE_PBMAX
 if log:
  print('tune: pbmax',st['pbmax'],'moe',st['moe_pick'],'gluev2',st['gluev2'],flush=True)
 del flush
def prepare(weights):
 dev=weights['qkv_gate'].device
 router=weights['router'].float()
 hi=router.to(torch.bfloat16)
 lo=(router-hi.float()).to(torch.bfloat16)
 st={}
 st['router_fp32']=router.contiguous()
 st['qkv']=weights['qkv_gate'].contiguous()
 st['o']=weights['o'].contiguous()
 st['pr']=torch.cat([weights['pooler'],hi,lo],0).contiguous()
 st['unpool']=weights['unpooler'].contiguous()
 st['unpool_slice']=weights['unpooler'][:1024].contiguous()
 st['gate1']=weights['attn_residual_gate'].contiguous()
 st['gate2']=weights['ffn_residual_gate'].contiguous()
 st['g_preffn']=weights['pre_ffn_norm'].contiguous()
 st['g_preexp']=weights['pre_expert_norm'].contiguous()
 st['g_postexp']=weights['post_expert_norm'].contiguous()
 st['g_postffn']=weights['post_ffn_norm'].contiguous()
 st['g_next']=weights['next_pre_attn_norm'].contiguous()
 st['bias']=weights['router_bias'].float().contiguous()
 st['w13q']=_repack_q(weights['w13'].view(torch.uint8),True)
 st['w13s']=_repack_s(weights['w13_sf'].view(torch.uint8),True)
 st['gs13']=weights['w13_gs'].float().contiguous()
 st['w2q']=_repack_q(weights['w2'].view(torch.uint8),False)
 st['w2s']=_repack_s(weights['w2_sf'].view(torch.uint8),False)
 st['gs2']=weights['w2_gs'].float().contiguous()
 st['invf0']=torch.zeros(32,device=dev)
 st['invf']=(1.0/ROPE_THETA**(torch.arange(0,HEAD_DIM,2,device=dev).float()/HEAD_DIM)).contiguous()
 errs=[]
 def _build(fn):
  try:
   fn()
  except Exception as ex:
   errs.append(ex)
 global _MA_SFX,_MA_SC6W
 _MA_SFX=_MA_SFX_IF_PRMT if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'],weights['w2_sf'])else()
 _MA_SC6W=bool(SC6_WGS and _MA_SFX and _wgs_on()and _sc6_ok(weights['w13_sf'],weights['w2_sf']))
 print(f'[sc6] scales ok -> wgs sc6 {_MA_SC6W}',flush=True)
 st['ma_sfx']=tuple(_MA_SFX)
 st['ma_ext']={}
 ths=[threading.Thread(target=_build,args=(f,))for f in(_att7,_moe,_moe_tiny,_moe_tiny2,_moe_mid,bfp__get_ext,_graft_glue_module,_graft_b2_module,_sl_cluster_module,lambda:_moe(32))]
 for th in ths:
  th.start()
 for th in ths:
  th.join()
 if errs:
  raise errs[0]
 _ma_prepare(weights,st)
 if _MA_SC6W:
  try:
   for d in(tuple(MOE_DEFINES),tuple(MOE_DEFINES)+('-DOKC_B4FIN=1',)):
    print('[sc6] regs/local/smem (<false>, <true>)',d[-1],_ma_ext(d+tuple(_MA_SFX)).okc_attrs(),flush=True)
  except Exception as ex:
   print(f'[sc6] attrs failed: {ex!r}'[:200],flush=True)
 _bfp_prepare(weights,st)
 st['nsm']=torch.cuda.get_device_properties(dev).multi_processor_count
 st['fa3']=None
 st['bank']=None
 st['att_ok']=True
 st['ma_ok']=True
 st['pbmax']=2
 st['moe_pick']={}
 try:
  from sgl_kernel.flash_attn import flash_attn_with_kvcache
  st['fa3']=flash_attn_with_kvcache
  st['bank']=None
 except Exception as ex:
  print('fallback (no sgl_kernel/sglang):',repr(ex)[:200])
 try:
  _tune(st,log=_TUNE_LOG)
 except Exception as ex:
  print('tune failed:',repr(ex)[:200],flush=True)
  st['pbmax']=2
  st['moe_pick']={}
  st['gluev2']={}
  st['marlin_cfg']={}
  st['mm_pick']={}
 for k,v in PIN_PICK.items():
  st.setdefault('mm_pick',{})[k]=v
 torch.cuda.synchronize()
 if st.get('att_ok'):
  _attn_selftest(st)
 _check_guards()
 return st
def _attn_cfg(B,L,sliding):
 BM=16 if L==1 else 64
 if sliding:
  nsplit=max(1,min(32,264//B))
 else:
  nsplit=max(1,min(132,528//B))
 return(BM,nsplit)
_INV_FREQ_CACHE={}
def _inv_freq(theta,device):
 key=(float(theta),str(device))
 t=_INV_FREQ_CACHE.get(key)
 if t is None:
  if theta:
   t=1.0/theta**(torch.arange(0,64,2,device=device).float()/64)
  else:
   t=torch.zeros(32,device=device)
  _INV_FREQ_CACHE[key]=t.float().contiguous()
 return t
def _launch7(data,dbg=None,_mod=None,pdl=None,ffin=False,**override):
 cfg=data['config']
 B,L=(cfg['batch'],cfg['q_len'])
 hq,hkv,d,P=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim'],cfg['page_size'])
 qkv=data['qkv']
 device=qkv.device
 pairs=hkv//2
 window=cfg['window']
 page_table=data['page_table']
 out=torch.empty((B,L,hq*d),dtype=torch.bfloat16,device=device)
 plan=_plan7(B,pairs,L,window,page_table.shape[1],P,device)
 tuned=_TUNED7.get((B,L,bool(window),pairs))
 if tuned and(not override):
  override=tuned
 if override:
  plan=dict(plan,**override)
  if 'cs' in override and override['cs']>1:
   plan['flat']=0
   if 'ncl' not in override:
    plan['ncl']=max(1,plan['n_splits']//override['cs'])
   plan['n_splits']=plan['cs']*plan['ncl']
   if 'nc' not in override:
    plan['nc']=max(1,min(plan['ncl'],4))
  elif 'n_splits' in override and 'nc' not in override:
   plan['nc']=1 if plan['flat']else max(1,min(plan['n_splits'],4))
 n_splits,flat,cs,ncl,nc=(plan['n_splits'],plan['flat'],plan['cs'],plan['ncl'],plan['nc'])
 if flat:
  coop=int(plan.get('coop',int(OKC_FLATCOOP and L==8 and(n_splits*pairs<=2*_num_sms7(device)))))
 else:
  coop=int(plan.get('coop',0 if cs>1 or n_splits<64 else int(n_splits*B*pairs<=2*_num_sms7(device))))
 w0=int(plan.get('w0',(OKC_W0_L1 if L==1 else OKC_W0_L8)if flat and(coop or L==1)else OKC_W0_PR if coop and(not flat)and(B*pairs==1)else 1024))
 use_pdl=OKC_PDL if pdl is None else bool(pdl)
 tma=int(plan.get('tma',0))|coop<<1|min(max(w0,0),4095)<<2|int(use_pdl)<<16
 fbit=bool(ffin)and(not flat)and(cs<=1)and(B==1)and(L==1)and(pairs==1)and(hq==16)and(d==64)and(nc in(1,8))
 tma|=int(fbit)<<17
 if flat or cs<=1:
  cs,ncl=(0,1)
 ws_acc,ws_l,ws_cnt=_workspace7(B*pairs*nc*L*16,device)
 n_ctas=n_splits*(1 if flat else B)*pairs
 scratch,bar=_stable_attention_workspace(B,L,pairs,n_splits,flat,device)
 scale_log2=cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E
 used=(_mod or _att7()).run(qkv,data['seq_lens'],data['cache_loc'],data['k_cache'],data['v_cache'],page_table,data['k_scale'],data['v_scale'],_inv_freq(cfg['rope_theta'],device),out,ws_acc,ws_l,ws_cnt,B,L,hq,hkv,P,window,1 if cfg['rope_theta']else 0,n_splits,flat,nc,scale_log2,dbg,cs,ncl,scratch,bar,tma,*(_PF7 or(0,0)))
 if ffin:
  return(out,dict(wsa=ws_acc,wsl=ws_l,nc=int(nc),fsp=scratch,fbt=bar,nrec=int(n_splits))if fbit and int(used or 0)==1 else None)
 return out
def _supported7(cfg):
 P=cfg['page_size']
 return cfg['head_dim']==64 and cfg['num_q_heads']==8*cfg['num_kv_heads']and(cfg['num_kv_heads']%2==0)and(cfg['q_len']in(1,8))and(cfg['batch']<=512)and(P>0)and(P&P-1==0)and(cfg['batch']*(cfg['num_kv_heads']//2)<=4096)
ATT_HAS_PDL=True
def _decode_attention7(data,state,qkv):
 cfg=data['config']
 pdl={'pdl':_pdl(cfg['batch']*cfg['q_len'])}if ATT_HAS_PDL else{}
 global _PF7
 bst=state.get('bfp')
 _PF7=None
 if bst is not None and 'pooler' in bst.get('sk2',{})and(cfg['batch']*cfg['q_len']in(1,8)):
  _ps=bst['sk2']['pooler'][1]
  if cfg['batch']*cfg['q_len']==1 and cfg.get('window',0)>0 and GLE_FRT and state.get('codex_e3m2') is not None and _fio_gle_will_run(state,1):
   _ps=state['codex_e3m2']['image']
  _PF7=(_ps.data_ptr(),min(4<<20,_ps.numel()*_ps.element_size()))
 out=_launch7({'config':cfg,'qkv':qkv,'seq_lens':data['seq_lens'],'cache_loc':data['cache_loc'],'k_cache':data['k_cache'],'v_cache':data['v_cache'],'page_table':data['page_table'],'k_scale':data['k_scale'],'v_scale':data['v_scale']},**pdl)
 _PF7=None
 return out.view(cfg['batch']*cfg['q_len'],Q_DIM)
_GUARDS=[]
_GUARDED_IDS=set()
def _guarded(t):
 nbytes=t.numel()*t.element_size()
 words=(nbytes+3)//4
 full=torch.full((words+SCRATCH_GUARD,),SCRATCH_SENTINEL,dtype=torch.int32,device=t.device)
 full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
 v=full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
 _GUARDS.append((full,words))
 _GUARDED_IDS.add(id(v))
 return v
def _check_guards():
 torch.cuda.synchronize()
 for full,words in _GUARDS:
  bad=int((full[words:]!=SCRATCH_SENTINEL).sum())
  if bad:
   raise RuntimeError(f'a component kernel wrote {bad} words past a {words * 4}-byte buffer')
def _attn_selftest(st):
 dev=torch.device('cuda')
 g=torch.Generator(device=dev).manual_seed(4242)
 nq=st['qkv'].shape[0]
 for window,L,B,ctx,P in((2048,1,1,3000,1),(2048,1,16,2500,1),(2048,1,32,2500,1),(0,1,1,3000,1),(0,1,16,1500,1),(0,1,33,1000,1),(0,8,1,3000,1),(0,8,16,1500,1),(0,8,32,800,1),(2048,1,4,3000,64),(0,8,4,3000,64)):
  cfg=dict(batch=B,q_len=L,num_q_heads=NUM_Q_HEADS,num_kv_heads=NUM_KV_HEADS,head_dim=HEAD_DIM,page_size=P,window=window,rope_theta=ROPE_THETA if window else 0.0,qk_scale_factor=5.4730064863875,sm_scale=0.125)
  if not _supported7(cfg):
   continue
  seq=torch.full((B,),ctx,dtype=torch.int32,device=dev)
  per=(ctx+L+P-1)//P
  pt=torch.arange(B*per,dtype=torch.int32,device=dev).view(B,per)
  pos=(seq[:,None].long()+torch.arange(L,device=dev)).view(B,L)
  loc=(torch.gather(pt.long(),1,pos//P)*P+pos%P).reshape(-1)
  kc=torch.zeros((B*per,P,2,64),dtype=torch.float8_e4m3fn,device=dev)
  vc=torch.zeros_like(kc)
  qkv=(torch.randn(B*L,nq,generator=g,device=dev)*0.1).to(torch.bfloat16)
  one=torch.ones((),dtype=torch.float32,device=dev)
  _decode_attention7({'config':cfg,'seq_lens':seq,'cache_loc':loc,'k_cache':kc,'v_cache':vc,'page_table':pt,'k_scale':one,'v_scale':one},st,qkv)
def _att_fits7(data,cfg):
 if cfg['window']==0 and cfg['batch']>64:
  return False
 kc,vc=(data['k_cache'],data['v_cache'])
 rows=kc.numel()//max(1,cfg['num_kv_heads']*cfg['head_dim'])
 return kc.numel()<1<<32 and vc.numel()<1<<32 and(rows<1<<31)and(data['page_table'].numel()<1<<31)and(cfg['batch']*cfg['q_len']*QKV_ROWS<1<<31)and(cfg['batch']*(cfg['num_kv_heads']//2)<=4096)
def _kernel_fn_fa3(data,state):
 st2=dict(state)
 st2['att_ok']=False
 return kernel_fn(data,st2)
def kernel_fn(data,state):
 cfg=data['config']
 B,L,T=(cfg['batch'],cfg['q_len'],cfg['tokens'])
 agent_attn=state['att_ok']and _supported7(cfg)and _att_fits7(data,cfg)
 if agent_attn:
  qpick=state.get('mm_pick',{}).get((T,'qkv'),True)
  if qpick=='bfp' and T<=BFP_MAX_T and(state.get('bfp')is not None):
   qkv=_bfp_gemm(state,'qkv',data['attn_input'],T,state['qkv'].shape[0],HIDDEN)
  elif qpick is True or qpick=='bfp':
   qkv=torch.mm(data['attn_input'],state['qkv'].t())
  else:
   Pq,Sq=dense(data['attn_input'],state['qkv'],T)
   qkv=Pq[0]if Sq==1 else Pq.sum(0)
   qkv=qkv.to(torch.bfloat16)
  try:
   o_in=_decode_attention7(data,state,qkv)
  except RuntimeError:
   return _kernel_fn_fa3(data,state)
  return _after_attention(data,state,o_in,None,T)
 dev=data['attn_input'].device
 x=data['attn_input']
 sliding=cfg['window']>0
 use_fa3=state['fa3']is not None
 P,S=dense(x,state['qkv'],T)
 q=torch.empty((T,Q_DIM),device=dev,dtype=torch.bfloat16)
 q8=torch.empty((T,Q_DIM),device=dev,dtype=torch.uint8)
 gate=torch.empty((T,1024),device=dev,dtype=torch.float32)
 kc=data['k_cache'].view(torch.uint8)
 vc=data['v_cache'].view(torch.uint8)
 _qk_prep[T,](P,S,T,data['positions'],data['cache_loc'],state['invf'],kc,vc,data['k_scale'],data['v_scale'],q,q8,gate,cfg['qk_scale_factor'],ROPE=bool(cfg['rope_theta']),num_warps=4,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_fa3:
  descale={}
  if cfg['kv_scale']!=1.0:
   descale=dict(k_descale=data['k_scale'].reshape(1,1).expand(B,2),v_descale=data['v_scale'].reshape(1,1).expand(B,2))
  window=cfg['window']
  out=state['fa3'](q=q8.view(torch.float8_e4m3fn).view(T,16,64),k_cache=data['k_cache'],v_cache=data['v_cache'],page_table=data['page_table'],cache_seqlens=data['cache_seqlens'],cu_seqlens_q=data['cu_seqlens_q'],max_seqlen_q=L,softmax_scale=cfg['sm_scale']*cfg['qk_scale_factor'],causal=True,window_size=(window-1,0)if window else(-1,-1),scheduler_metadata=data['scheduler_metadata'],**descale)
  if isinstance(out,tuple):
   out=out[0]
  o_in=out.reshape(T,1024)
 else:
  BM,NS=_attn_cfg(B,L,sliding)
  acc=torch.empty((B*2*NS*BM,64),device=dev,dtype=torch.float32)
  ml=torch.empty((B*2*NS*BM,2),device=dev,dtype=torch.float32)
  pt=data['page_table']
  _attn_split[B,NS](q,kc,vc,pt,data['seq_lens'],data['k_scale'],acc,ml,pt.stride(0),cfg['page_size'],cfg['window'],cfg['sm_scale'],L=L,NSPLIT=NS,BM=BM,BN=64,SLIDING=sliding,num_warps=4,num_stages=3)
  o_in=torch.empty((T,Q_DIM),device=dev,dtype=torch.bfloat16)
  _attn_combine[T,16](acc,ml,gate,data['v_scale'],o_in,L=L,NSPLIT=NS,BM=BM,SB=min(64,triton.next_power_of_2(NS)),NORMGATE=False,num_warps=4)
 return _after_attention(data,state,o_in,gate,T)
def _pick_expert_backend(pick,marlin_available,agent_available):
 if pick=='marlin' and(not marlin_available):
  pick='agent'
 if pick!='marlin' and(not agent_available):
  pick='marlin'
 if pick=='marlin' and(not marlin_available):
  pick='agent'
 return pick
def _after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 gv=state.get('gluev2',{})
 v2=gv.get(T,gv.get(_bucket(T),False))if FORCE_GLUEV2 is None else FORCE_GLUEV2
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if v2:
  a_out=torch.empty((T,HIDDEN),**f32)
  sums=torch.zeros((T,4),**f32)
  BN,BT,BK=(64,16 if T<=16 else 32,128)
  _gemm_o[HIDDEN//BN,triton.cdiv(T,BT)](o_in,gate,state['o'],a_out,sums,data['stream'],state['gate1'],state['gate1'],T,HIDDEN,K=1024,BN=BN,BT=BT,BK=BK,NORMGATE=gate is not None,num_warps=4,num_stages=3)
  BC1=2048
  _bnd1_apply[T,HIDDEN//BC1](a_out,sums,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,N=HIDDEN,BC=BC1,num_warps=8)
 else:
  if gate is None:
   P,S=dense(o_in,state['o'],T,state,'o')
  else:
   P,S=dense_ng(o_in,gate,state['o'],T,state)
  _boundary1[T,](P,S,T,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,hr,WRITE_ROUTER=T<=8,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if T<=8 and v2:
  _router_input_norm[T,](s1,state['g_preffn'],hr,num_warps=8)
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 if not(use_marlin or use_ma):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _route_split[T,](pooled,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=not(use_marlin or use_ma),num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 elif v2:
  pool=torch.empty((T,D_EXPERT),**f32)
  psum=torch.zeros((T,),**f32)
  BCR=1024
  _route_a[T,D_EXPERT//BCR](P,S,T,state['bias'],ids,wts,data['local_start'],lids,pool,psum,BC=BCR,num_warps=8)
  _route_b[T,D_EXPERT//BCR](pool,psum,state['g_preexp'],xm,BC=BCR,PERMUTED=not(use_marlin or use_ma),num_warps=8)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=not(use_marlin or use_ma),num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if v2:
  fbuf=torch.zeros((T,HIDDEN),**f32)
  sums2=torch.zeros((T,4),**f32)
  BC2=1024
  _bnd2_sums[T,HIDDEN//BC2](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],fbuf,sums2,BC=BC2,num_warps=8,LD=P.stride(-2))
  _bnd2_apply[T,HIDDEN//BC2](fbuf,sums2,s1,state['gate2'],state['gate2'],state['g_next'],s2,out,N=HIDDEN,BC=BC2,num_warps=8)
 else:
  _boundary2[T,](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],state['g_next'],s2,out,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T),LD=P.stride(-2))
 return(out,s2,ids)
import ctypes as _C
import hashlib as _hashlib
from functools import lru_cache as _lru_cache
from triton.language.extra.cuda import gdc_wait as _gdc_wait,gdc_launch_dependents as _gdc_launch
from triton.experimental import gluon as _glx
from triton.experimental.gluon import language as _gl
_GRAFT_GLUE_T=(1,8,16,32,128,256)
_GRAFT_LT_T=(128,256)
_GRAFT_ROUTE_EARLY=False
_GRAFT_GLUE_CUDA=(
CU_shared_138
 + CU_ga_12
 + CU_glue_cluster_boundar_123
 + r"""float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N];
__shared__ float partials[2][NW];
"""
 + CU_shared_252
 + CU_shared_222
 + r"""if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
"""
 + CU_shared_50
 + r"""if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
}
}
float r2=gr(cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
"""
 + CU_shared_231
 + CU_glue_launch_94
 + r"""void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV router,bool write_router) {
GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
"""
 + CU_shared_299
 + r"""(BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0)};
"""
 + CU_shared_109
 + r"""void b2c(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),
"""
 + CU_shared_299
 + (
r"""(BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0)};
if(a.rows<1||a.rows>16) throw std::runtime_error("graft b2c: rows must be 1..16");
""" +
CUDA_TPL_64 +
r"""if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,true,false,false,true>,s);
else glue_launch(a,glue_cluster_boundary<4,32,true,false,false,false>,s);
}
"""
)
)
_GRAFT_B2_CUDA=(
r"""#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<tvm/ffi/container/tensor.h>
#include<tvm/ffi/extra/c_env_api.h>
#include<stdexcept>
#include<stdint.h>
using BF=__nv_bfloat16;
using TV=tvm::ffi::TensorView;
"""
 + CU_reuse_ga_9
 + (
r"""__device__ __forceinline__ void lf2(const float*p,float*x) {
float2 v=*reinterpret_cast<const float2*>(p); x[0]=v.x; x[1]=v.y;
}
__device__ __forceinline__ void lb2(const BF*p,float*x) {
unsigned u=*reinterpret_cast<const unsigned*>(p);
x[0]=__uint_as_float(u<<16); x[1]=__uint_as_float(u&0xffff0000u);
}
__device__ __forceinline__ void glf2(const float*p,float*x) {
asm volatile("ld.global.v2.f32 {%0,%1},[%2];":"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
}
__device__ __forceinline__ void gsf2(float*p,const float*x) {
asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
}
__device__ __forceinline__ void gsb2(BF*p,const float*x) {
unsigned u;
asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u):"f"(x[1]),"f"(x[0]));
asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u):"memory");
}
__device__ __forceinline__ float pair_sq(float x0,float x1) { return gf(x0,x0,gm(x1,x1)); }
__device__ __forceinline__ float butterfly(float x) {
#pragma unroll
for(int d=16;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
return x;
}
template<int P,bool SBF>
__global__ __launch_bounds__(P) void b2_single(const float*part,const float*stream,const BF*post,
const BF*pre,const float*alpha,const float*beta,BF*out,float*next,int rows) {
constexpr int J=1024/P,JL=512/P,WP=P/32;
const int t=threadIdx.x,lane=t&31,w=t>>5,row=blockIdx.x;
__shared__ float sm1[32],sm2[32];
const float*srow=stream+(size_t)row*8192;
float*nrow=next+(size_t)row*8192;
float ns[J][8],pr[J][8];
float s0[JL][2],al[JL][2],be[JL][2],po[JL][2];
float q1[JL],q23[JL];
#pragma unroll
for(int j=0;j<J;j++) {
const int L=t+P*j;
#pragma unroll
for(int r=0;r<4;r++) {
const int col=2*L+2048*r;
lb2(pre+col,pr[j]+2*r);
if(j<JL&&r==0) {
lf2(srow+col,s0[j]); lf2(alpha+col,al[j]); lf2(beta+col,be[j]); lb2(post+col,po[j]);
} else {
float s[2],a[2],b[2],p[2];
lf2(srow+col,s); lf2(alpha+col,a); lf2(beta+col,b); lb2(post+col,p);
#pragma unroll
for(int k=0;k<2;k++) ns[j][2*r+k]=gf(a[k],s[k],gm(b[k],gm(0.f,p[k])));
}
}
}
#pragma unroll
for(int j=0;j<J;j++) {
const int L=t+P*j;
#pragma unroll
for(int r=0;r<4;r++) if(!(j<JL&&r==0)) gsf2(nrow+2*L+2048*r,ns[j]+2*r);
}
#pragma unroll
for(int j=0;j<J;j++) {
if(j<JL) {
q1[j]=pair_sq(ns[j][2],ns[j][3]);
q23[j]=ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7]));
} else {
float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),pair_sq(ns[j][2],ns[j][3])),
ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7])));
v=butterfly(v);
if(lane==0) { sm2[w+WP*j]=v; sm1[w+WP*j]=0.f; }
}
}
""" +
CUDA_TPL_91 +
r"""float b[JL][2];
#pragma unroll
for(int j=0;j<JL;j++) {
const int col=2*(t+P*j);
if constexpr(SBF) {
unsigned u;
asm volatile("ld.global.b32 %0,[%1];":"=r"(u):"l"(reinterpret_cast<const BF*>(part)+(size_t)row*1024+col):"memory");
b[j][0]=gb(gm(__uint_as_float(u<<16),po[j][0]));
b[j][1]=gb(gm(__uint_as_float(u&0xffff0000u),po[j][1]));
} else {
float pp[8][2];
#pragma unroll
for(int sk=0;sk<8;sk++) glf2(part+((size_t)(sk*rows+row))*1024+col,pp[sk]);
#pragma unroll
for(int k=0;k<2;k++) {
float x=0.f;
#pragma unroll
for(int sk=0;sk<8;sk++) x=ga(x,pp[sk][k]);
x=gb(x);
b[j][k]=gb(gm(x,po[j][k]));
}
}
const float z=pair_sq(0.f,0.f);
float v=ga(ga(pair_sq(b[j][0],b[j][1]),z),ga(z,z));
v=butterfly(v);
if(lane==0) sm1[w+WP*j]=v;
}
__syncthreads();
const float r1=gr(butterfly(sm1[lane]),1.e-8f);
#pragma unroll
for(int j=0;j<JL;j++) {
const int col=2*(t+P*j);
#pragma unroll
for(int k=0;k<2;k++) {
float bn=gb(gm(b[j][k],r1));
ns[j][k]=gf(al[j][k],s0[j][k],gm(be[j][k],bn));
}
gsf2(nrow+col,ns[j]);
float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),q1[j]),q23[j]);
v=butterfly(v);
if(lane==0) sm2[w+WP*j]=v;
}
__syncthreads();
const float r2=gr(butterfly(sm2[lane]),1.e-5f);
BF*orow=out+(size_t)row*8192;
#pragma unroll
for(int j=0;j<J;j++) {
const int L=t+P*j;
#pragma unroll
for(int r=0;r<4;r++) {
float h[2];
#pragma unroll
for(int k=0;k<2;k++) h[k]=gm(gm(ns[j][2*r+k],r2),pr[j][2*r+k]);
gsb2(orow+2*L+2048*r,h);
}
}
}
void b2s(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
int rows=(int)stream.size(0);
if(stream.size(1)!=8192||branch.size(0)!=rows||branch.size(1)!=1024) throw std::runtime_error("graft b2s: shape");
""" +
CUDA_TPL_64 +
r"""cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(rows);cfg.blockDim=dim3(512);cfg.stream=s;
cudaLaunchAttribute attrs[1]{};
attrs[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attrs;cfg.numAttrs=1;
auto e=cudaLaunchKernelEx(&cfg,b2_single<512,true>,(const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
(BF*)out.data_ptr(),(float*)next.data_ptr(),rows);
if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
"""
)
)
@_lru_cache(None)
def _graft_glue_module():
 from tvm_ffi.cpp import load_inline as _tvm_load_inline
 return _tvm_load_inline(name='graft_glue_'+_hashlib.md5(_GRAFT_GLUE_CUDA.encode()).hexdigest()[:12],cuda_sources=_GRAFT_GLUE_CUDA,functions=['b1','b2c'],extra_cuda_cflags=['-O3','-std=c++20','--expt-relaxed-constexpr','--fmad=false','-gencode=arch=compute_90a,code=sm_90a','-lineinfo'])
@_lru_cache(None)
def _graft_b2_module():
 from tvm_ffi.cpp import load_inline as _tvm_load_inline
 return _tvm_load_inline(name='graft_b2_'+_hashlib.md5(_GRAFT_B2_CUDA.encode()).hexdigest()[:12],cuda_sources=_GRAFT_B2_CUDA,functions=['b2s'],extra_cuda_cflags=['-O3','-std=c++20','--expt-relaxed-constexpr','--fmad=false','-gencode=arch=compute_90a,code=sm_90a','-lineinfo'])
@_glx.jit
def _graft_row_boundary(Branch,Stream,PostW,PreW,Alpha,Beta,Out,NewStream,H:_gl.constexpr,F:_gl.constexpr,POST:_gl.constexpr,V:_gl.constexpr,NW:_gl.constexpr):
 _gdc_wait()
 _gdc_launch()
 row=_gl.program_id(0)
 c=_gl.arange(0,H,layout=_gl.BlockedLayout([V],[32],[NW],[0]))
 b=_gl.load(Branch+row*F+c,c<F,0).to(_gl.float32)
 if POST:
  w=_gl.load(PostW+c).to(_gl.float32)
  b=(b*w).to(_gl.bfloat16).to(_gl.float32)
 r=_gl.rsqrt(_gl.sum(b*b,0)/H+1e-08)
 b=(b*r).to(_gl.bfloat16).to(_gl.float32)
 a=_gl.load(Alpha+c)
 beta=_gl.load(Beta+c)
 s=_gl.load(Stream+row*H+c)
 ns=a*s+beta*b
 _gl.store(NewStream+row*H+c,ns)
 r=_gl.rsqrt(_gl.sum(ns*ns,0)/H+1e-05)
 w=_gl.load(PreW+c).to(_gl.float32)
 h=ns*r*w
 _gl.store(Out+row*H+c,h)
@_glx.jit
def _graft_row_boundary_pre(Branch,Stream,PostW,PreW,Alpha,Beta,Out,NewStream,H:_gl.constexpr,F:_gl.constexpr,POST:_gl.constexpr,V:_gl.constexpr,NW:_gl.constexpr):
 row=_gl.program_id(0)
 c=_gl.arange(0,H,layout=_gl.BlockedLayout([V],[32],[NW],[0]))
 pw=_gl.load(PreW+c).to(_gl.float32)
 a=_gl.load(Alpha+c)
 beta=_gl.load(Beta+c)
 if POST:
  post_w=_gl.load(PostW+c).to(_gl.float32)
 _gdc_wait()
 _gdc_launch()
 b=_gl.load(Branch+row*F+c,c<F,0).to(_gl.float32)
 if POST:
  b=(b*post_w).to(_gl.bfloat16).to(_gl.float32)
 r=_gl.rsqrt(_gl.sum(b*b,0)/H+1e-08)
 b=(b*r).to(_gl.bfloat16).to(_gl.float32)
 s=_gl.load(Stream+row*H+c)
 ns=a*s+beta*b
 _gl.store(NewStream+row*H+c,ns)
 r=_gl.rsqrt(_gl.sum(ns*ns,0)/H+1e-05)
 h=ns*r*pw
 _gl.store(Out+row*H+c,h)
@triton.jit
def _graft_route(POOLED,LOGITS,ALL,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,SPLIT:tl.constexpr,EARLY:tl.constexpr,PACKED:tl.constexpr):
 t=tl.program_id(0)
 kind=tl.program_id(1)
 if EARLY:
  _gdc_launch()
 _gdc_wait()
 if not EARLY:
  _gdc_launch()
 if kind==0:
  c=tl.arange(0,4096)
  if SPLIT:
   pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
  else:
   pooled=tl.load(ALL+t*4608+c)
  gpre=1.0+tl.load(GPRE+c).to(tl.float32)
  x=pooled*tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)*gpre
  tl.store(XOUT+t*4096+c,x.to(tl.bfloat16))
 else:
  e=tl.arange(0,256)
  if SPLIT:
   logit=tl.load(LOGITS+t*256+e)
  else:
   logit=tl.load(ALL+t*4608+4096+e)+tl.load(ALL+t*4608+4352+e)
  sc=tl.sigmoid(logit*0.1767766952966369)
  sel=sc+tl.load(BIAS+e)
  k8=tl.arange(0,8)
  if PACKED!=0:
   bits=sel.to(tl.uint32,bitcast=True)
   ordered=tl.where(bits&2147483648!=0,~bits,bits^2147483648).to(tl.uint32)
   packed=ordered.to(tl.uint64)<<32|(255-e).to(tl.uint64)
   if PACKED==1:
    picked=tl.topk(packed,8)
   else:
    sorted_values=tl.sort(packed,descending=True)
    picked=tl.gather(sorted_values,k8,0)
   ids=(255-(picked&255)).to(tl.int32)
   wv=tl.gather(sc,ids,0)
  else:
   ids=tl.zeros([8],dtype=tl.int32)
   wv=tl.zeros([8],dtype=tl.float32)
   for k in tl.static_range(8):
    idx=tl.argmax(sel,0)
    val=tl.sum(tl.where(e==idx,sc,0.0),0)
    ids=tl.where(k8==k,idx,ids)
    wv=tl.where(k8==k,val,wv)
    sel=tl.where(e==idx,float('-inf'),sel)
  wv=wv/(tl.sum(wv,0)+1e-15)
  tl.store(IDS+t*8+k8,ids)
  lid=(ids-tl.load(LS)+256)%256
  tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
  tl.store(WTS+t*8+k8,wv)
_GP,_GI,_GSZ=(_C.c_void_p,_C.c_int,_C.c_size_t)
class _GraftAlgo(_C.Structure):
 _fields_=[('data',_C.c_uint64*8)]
class _GraftHeur(_C.Structure):
 _fields_=[('algo',_GraftAlgo),('workspaceSize',_C.c_size_t),('state',_C.c_int),('wavesCount',_C.c_float),('reserved',_C.c_int*4)]
class _GraftLt:
 def __init__(self,transpose_a):
  self.lib=_C.CDLL('libcublasLt.so.13')
  sigs={'cublasLtCreate':[_C.POINTER(_GP)],'cublasLtMatmulDescCreate':[_C.POINTER(_GP),_GI,_GI],'cublasLtMatmulDescSetAttribute':[_GP,_GI,_GP,_GSZ],'cublasLtMatrixLayoutSetAttribute':[_GP,_GI,_GP,_GSZ],'cublasLtMatrixLayoutCreate':[_C.POINTER(_GP),_GI,_C.c_uint64,_C.c_uint64,_C.c_int64],'cublasLtMatmul':[_GP]*12+[_C.POINTER(_GraftAlgo),_GP,_GSZ,_GP],'cublasLtMatmulAlgoInit':[_GP,_GI,_GI,_GI,_GI,_GI,_GI,_GI,_C.POINTER(_GraftAlgo)],'cublasLtMatmulAlgoConfigSetAttribute':[_C.POINTER(_GraftAlgo),_GI,_GP,_GSZ],'cublasLtMatmulAlgoCheck':[_GP,_GP,_GP,_GP,_GP,_GP,_C.POINTER(_GraftAlgo),_C.POINTER(_GraftHeur)]}
  for name,types_ in sigs.items():
   fn=getattr(self.lib,name)
   fn.argtypes,fn.restype=(types_,_GI)
  self.handle=_GP()
  self.call('cublasLtCreate',_C.byref(self.handle))
  self.desc=_GP()
  self.call('cublasLtMatmulDescCreate',_C.byref(self.desc),68,0)
  op=_GI(1 if transpose_a else 0)
  self.call('cublasLtMatmulDescSetAttribute',self.desc,3,_C.byref(op),_C.sizeof(op))
  self.workspace=torch.empty(64<<20,device='cuda',dtype=torch.uint8)
  self.alpha,self.beta=(_C.c_float(1),_C.c_float(0))
 def call(self,name,*args):
  code=getattr(self.lib,name)(*args)
  if code:
   raise RuntimeError(f'{name} status {code}')
 def __deepcopy__(self,memo):
  import copy
  result=type(self).__new__(type(self))
  memo[id(self)]=result
  result.lib,result.handle,result.desc=(self.lib,self.handle,self.desc)
  result.alpha,result.beta=(self.alpha,self.beta)
  result.workspace=copy.deepcopy(self.workspace,memo)
  return result
class _GraftPlan(dict):
 def __deepcopy__(self,memo):
  import copy
  result=type(self)()
  memo[id(self)]=result
  for key,value in self.items():
   result[key]=value if key=='layouts' else copy.deepcopy(value,memo)
  return result
def _graft_layouts(lt,m,n,k,mode,batch,fp32):
 wa=(k,n//batch,k,k*n//batch)if mode=='tn' else(n//batch,k,n,n//batch)
 result=[]
 for index,(rows,cols,ld,stride)in enumerate((wa,(k,m,k,0),(n//batch,m,n,n//batch))):
  desc=_GP()
  lt.call('cublasLtMatrixLayoutCreate',_C.byref(desc),0 if fp32 and index==2 else 14,rows,cols,ld)
  count,offset=(_GI(batch),_C.c_int64(stride))
  lt.call('cublasLtMatrixLayoutSetAttribute',desc,5,_C.byref(count),_C.sizeof(count))
  lt.call('cublasLtMatrixLayoutSetAttribute',desc,6,_C.byref(offset),_C.sizeof(offset))
  result.append(desc)
 return result
_GRAFT_LT_PICKS={('pr',256):('tn',2,True,[785979015234,4294967331,0,562949953421312,558779540176897,60129542158,292057776128,0]),('pr',128):('tn',1,True,[575525617730,4294967331,0,1970324836974598,558779540176897,60129542158,292057776128,0]),('o',256):('nn',2,False,[85899345986,4294967331,0,1407374883553286,558779540176897,60129542158,292058693646,0]),('un',256):('nn',2,False,[85899345986,4294967331,0,1407374883553287,558779540176897,60129542158,292058693646,0]),('un',128):('nn',2,False,[77309411394,4294967331,0,1407374883553283,558779540176897,60129542158,292058693646,0]),('qkv',128):('tn',16,False,[395136991298,4294967331,0,1407374883553282,558779540176897,60129542158,292058693646,0]),('o',128):('nn',8,False,[77309411394,4294967331,0,1407374883553283,558779540176897,60129542158,292058693646,0])}
_GRAFT_QKV256={'id':66,'tile':124,'stages':35,'splitk':1,'red':0,'swz':0,'custom':0,'cluster':2}
_GRAFT_QKV256_ATTRS=(('tile',1,_C.c_uint32),('splitk',2,_C.c_int32),('red',3,_C.c_uint32),('swz',4,_C.c_uint32),('custom',5,_C.c_uint32),('stages',6,_C.c_uint32),('cluster',8,_C.c_uint16))
def _graft_lt_plan(st):
 lt_tn,lt_nn=(_GraftLt(True),_GraftLt(False))
 plans,status=({},{})
 src={'pr':st['pr'],'o':st['o'],'un':st['unpool'],'qkv':st['qkv']}
 for(name,m),(mode,batch,fp32,words)in _GRAFT_LT_PICKS.items():
  if m not in _GRAFT_LT_T:
   continue
  lt=lt_tn if mode=='tn' else lt_nn
  if mode=='tn':
   weight=src[name]
   n,k=weight.shape
  else:
   key='graft_t_'+name
   if key not in st:
    st[key]=src[name].t().contiguous()
   weight=st[key]
   k,n=weight.shape
  assert weight.is_contiguous()and weight.data_ptr()%128==0,(name,weight.data_ptr()%128)
  assert lt.workspace.data_ptr()%256==0 and n%batch==0 and(n//batch*2%16==0)
  layouts=_graft_layouts(lt,m,n,k,mode,batch,fp32)
  algo=_GraftAlgo((_C.c_uint64*8)(*words))
  heur=_GraftHeur()
  code=lt.lib.cublasLtMatmulAlgoCheck(lt.handle,lt.desc,*layouts,layouts[2],_C.byref(algo),_C.byref(heur))
  status[name,m]=(code,heur.workspaceSize)
  if code or heur.workspaceSize>lt.workspace.numel():
   continue
  plans[name,m]=_GraftPlan(lt=lt,layouts=layouts,algo=algo,weight=weight,n=n,fp32=fp32)
 if 256 in _GRAFT_LT_T:
  algo=_GraftAlgo()
  lt_tn.call('cublasLtMatmulAlgoInit',lt_tn.handle,68,0,14,14,14,14,_GRAFT_QKV256['id'],_C.byref(algo))
  for name,attr,ctype in _GRAFT_QKV256_ATTRS:
   value=ctype(_GRAFT_QKV256[name])
   lt_tn.call('cublasLtMatmulAlgoConfigSetAttribute',_C.byref(algo),attr,_C.byref(value),_C.sizeof(value))
  weight=st['qkv']
  n,k=weight.shape
  assert weight.is_contiguous()and weight.data_ptr()%128==0
  layouts=_graft_layouts(lt_tn,256,n,k,'tn',1,False)
  heur=_GraftHeur()
  code=lt_tn.lib.cublasLtMatmulAlgoCheck(lt_tn.handle,lt_tn.desc,*layouts,layouts[2],_C.byref(algo),_C.byref(heur))
  status['qkv',256]=(code,heur.workspaceSize)
  if not code and heur.workspaceSize<=lt_tn.workspace.numel():
   plans['qkv',256]=_GraftPlan(lt=lt_tn,layouts=layouts,algo=algo,weight=weight,n=n,fp32=False)
 st['graft_lt']=plans
 st['graft_lt_status']={f'{k[0]}:{k[1]}':v for k,v in status.items()}
def _graft_lt_run(x,plan):
 x=x.contiguous()
 assert x.data_ptr()%16==0
 out=torch.empty((x.shape[0],plan['n']),device=x.device,dtype=torch.float32 if plan['fp32']else torch.bfloat16)
 lt=plan['lt']
 a,b,c=plan['layouts']
 lt.call('cublasLtMatmul',lt.handle,lt.desc,_C.byref(lt.alpha),_GP(plan['weight'].data_ptr()),a,_GP(x.data_ptr()),b,_C.byref(lt.beta),_GP(out.data_ptr()),c,_GP(out.data_ptr()),c,_C.byref(plan['algo']),_GP(lt.workspace.data_ptr()),lt.workspace.numel(),_GP(torch.cuda.current_stream().cuda_stream))
 return out
_vj_dense=dense
def dense(x,w,T,state=None,name=None):
 plans=state.get('graft_lt')if state is not None else None
 plan=plans.get((name,T))if plans and T>32 else None
 if plan is not None:
  rq=_rq_gemm(state,name,x,T)
  if rq is not None:
   return(rq.view(1,T,rq.shape[1]),1)
  out=_graft_lt_run(x,plan)
  return(out.view(1,T,plan['n']),1)
 return _vj_dense(x,w,T,state,name)
def _graft_al(*ts):
 for t in ts:
  assert t.is_contiguous()and t.data_ptr()%16==0,(t.shape,t.data_ptr()%16)
def _graft_boundary(P,S,T,stream,st,post,s_out,h_out,nu=HIDDEN,router_out=None):
 g=st['graft']
 if S!=1:
  return False
 br=P.view(T,-1)
 width=br.shape[1]
 pfx='2' if post else '1'
 if T<=16 and br.dtype==torch.bfloat16:
  _graft_al(br,stream,s_out,h_out)
  if not post and width==HIDDEN:
   _graft_glue_module().b1(br,stream,g['pre1'],g['alpha1'],g['beta1'],h_out,s_out,router_out if router_out is not None else s_out,router_out is not None)
   return True
  if post and width==1024 and(nu==1024):
   _graft_b2_module().b2s(br,stream,g['post2'],g['pre2'],g['alpha2'],g['beta2'],h_out,s_out)
   return True
  if post and width==HIDDEN and(nu==HIDDEN):
   _graft_glue_module().b2c(br,stream,g['post2'],g['pre2'],g['alpha2'],g['beta2'],h_out,s_out)
   return True
  return False
 if 16<T<=32 and width==HIDDEN:
  _graft_al(br,stream,s_out,h_out)
  _graft_row_boundary_pre[T,](br,stream,g['post2'],g['pre2' if post else 'pre1'],g['alpha'+pfx],g['beta'+pfx],h_out,s_out,HIDDEN,width,post,4,32,num_warps=32,launch_pdl=True)
  return True
 if T>32 and width==HIDDEN:
  _graft_al(br,stream,s_out,h_out)
  _graft_row_boundary[T,](br,stream,g['post2'],g['pre2' if post else 'pre1'],g['alpha'+pfx],g['beta'+pfx],h_out,s_out,HIDDEN,width,post,4,16 if T>192 else 32,num_warps=16 if T>192 else 32,launch_pdl=True)
  return True
 return False
def _graft_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if gate is None:
  P,S=dense(o_in,state['o'],T,state,'o')
 else:
  P,S=dense_ng(o_in,gate,state['o'],T,state)
 if not _graft_boundary(P,S,T,data['stream'],state,False,s1,h,router_out=hr):
  _boundary1[T,](P,S,T,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,hr,WRITE_ROUTER=T<=8,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 if not(use_marlin or use_ma):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _graft_al(pooled,logits,xm,ids,wts,lids)
  if T in(16,32):
   nw,parts={16:(8,1),32:(8,1)}[T]
   _sl_tile_route[T,parts+1](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,EARLY=False,MODE=0,PARTS=parts,PRELOAD=True,num_warps=nw,launch_pdl=True)
  else:
   _graft_route[T,2](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,EARLY=_GRAFT_ROUTE_EARLY,PACKED=1 if T>32 else 0,num_warps=4 if T>32 else 1,launch_pdl=True)
 elif S==1 and P.shape[-1]==4608 and(P.dtype==torch.float32):
  allp=P.view(T,4608)
  _graft_al(allp,xm,ids,wts,lids)
  if T in(16,32):
   nw,parts={16:(8,1),32:(8,1)}[T]
   _sl_tile_route[T,parts+1](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=False,MODE=0,PARTS=parts,PRELOAD=True,num_warps=nw,launch_pdl=True)
  else:
   _graft_route[T,2](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=_GRAFT_ROUTE_EARLY,PACKED=1 if T>32 else 0,num_warps=4 if T>32 else 1,launch_pdl=True)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=False,num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if not _graft_boundary(P,S,T,s1,state,True,s2,out,nu=nu):
  _boundary2[T,](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],state['g_next'],s2,out,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T),LD=P.stride(-2))
 return(out,s2,ids)
_vj_after_attention=_after_attention
def _after_attention(data,state,o_in,gate,T):
 if 'graft' in state and T in _GRAFT_GLUE_T and state.get('compose_graft_enabled',{}).get(T,T in(1,8,128,256)):
  return _graft_after_attention(data,state,o_in,gate,T)
 return _vj_after_attention(data,state,o_in,gate,T)
_vj_kernel_fn=kernel_fn
def kernel_fn(data,state):
 cfg=data['config']
 T=cfg['tokens']
 plan=state.get('graft_lt',{}).get(('qkv',T))if T in(128,256)else None
 if plan is not None and state['att_ok']and _supported7(cfg)and _att_fits7(data,cfg)and(state.get('mm_pick',{}).get((T,'qkv'),True)is True):
  qkv=_rq_gemm(state,'qkv',data['attn_input'],T)
  if qkv is None:
   qkv=_graft_lt_run(data['attn_input'],plan)
  try:
   o_in=_decode_attention7(data,state,qkv)
  except RuntimeError:
   return _kernel_fn_fa3(data,state)
  return _after_attention(data,state,o_in,None,T)
 return _vj_kernel_fn(data,state)
_vj_prepare=prepare
def prepare(weights):
 st=_vj_prepare(weights)
 if _GRAFT_GLUE_T:
  if st.get('bfp')is not None:
   for T in _GRAFT_GLUE_T:
    if T<=16:
     st['mm_pick'][T,'o']='bfp'
  g={}
  for i,name in((1,'attn_residual_gate'),(2,'ffn_residual_gate')):
   gw=weights[name].float()/0.3
   beta=torch.sigmoid(gw)
   g['alpha%d'%i]=torch.sqrt(torch.clamp(torch.sigmoid(-gw)*(1.0+beta),min=0.001)).contiguous()
   g['beta%d'%i]=beta.contiguous()
  g['pre1']=(weights['pre_ffn_norm'].float()+1).to(torch.bfloat16).contiguous()
  g['post2']=(weights['post_ffn_norm'].float()+1).to(torch.bfloat16).contiguous()
  g['pre2']=(weights['next_pre_attn_norm'].float()+1).to(torch.bfloat16).contiguous()
  for v in g.values():
   assert v.data_ptr()%128==0,v.data_ptr()%128
  st['graft']=g
  _graft_glue_module()
  _graft_b2_module()
 if _GRAFT_LT_T:
  _graft_lt_plan(st)
 torch.cuda.synchronize()
 return st
_MA_ALT_SRCS['moe_helper0']=(
CU_shared_242
 + CU_st_keep_bf16_20
 + r"""#define TIDX ((int)((threadIdx.x+NT) % NTL))
"""
 + CU_dyn_pool_30
 + CU_shared_233
 + CU_muldiv_g_18
 + r"""#define DBG(k) do { if (OKC_DEBUG&&TIDX==0&&p.dbg) p.dbg[blockIdx.x*8+(k)]=gtimer(); } while (0)
"""
 + CU_ld_acquire_56
 + r"""const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);
"""
 + CU_codex_bf16_3
 + r"""constexpr int UNIT_CODES=32768,UNIT_SC=4096,UNIT_BYTES=UNIT_CODES+UNIT_SC;
"""
 + CU_smem_u32_177
 + r"""#endif
"""
 + CU_mbar_init_35
 + r"""if (TIDX==0) ring_issue<PB>(p,S,v,slot,bar);
"""
 + CU_load_x_regs_34
 + r"""const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=16u+p.zero;
"""
 + CU_shared_15
 + r"""const uint4 sc=*reinterpret_cast<const uint4*>(slot+UNIT_CODES+warp*512+lane*16);
"""
 + CU_skinny_ring_8
 + r"""const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=16u+p.zero;
"""
 + CU_shared_27
 + r"""const uint4 sc=*reinterpret_cast<const uint4*>(slot+UNIT_CODES+warp*512+lane*16);
"""
 + CU_fat_issue_7
 + r"""if (TIDX==0) {
"""
 + CU_wg_fence_0
 + r"""const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);
"""
 + CU_fat_stream_ni_2
 + r"""if (TIDX==0) S.preissued=0;
"""
 + CU_shared_174
 + r"""if (TIDX==NT-32) {
"""
 + CU_ws_issue_103
 + r"""const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);
const uint32_t k16=16u+p.zero;
"""
 + CU_shared_64
 + r"""const uint4 sc=*reinterpret_cast<const uint4*>(slot+UNIT_CODES+warp*512+lane*16);
"""
 + CU_ws_issue_13
 + r"""const int lane=TIDX&31;
"""
 + CU_skinny_split_9
 + r"""constexpr int WGS_PIECE=9216;
"""
 + CU_shared_101
 + CU_wgs_cost_75
 + r"""#define OKC_WGSFCI 3
"""
 + CU_wgs_wait_1
 + r"""if ((TIDX&31)!=0) return;
"""
 + CU_shared_135
 + r"""uint64_t*bar=S.bars+BW_F+ws;
const unsigned char*src=base+((size_t)(((S.jE[j]<<ubl)+ub)*16+st))*(size_t)UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(UNIT_BYTES) : "memory");
"""
 + CU_shared_289
 + r"""::"r"(smem_u32(ring+ws*UNIT_BYTES)),"l"(src),"r"(UNIT_BYTES),"r"(smem_u32(bar)) L2H_ARG : "memory");
"""
 + CU_wgs_xproducer_228
 + r"""if ((TIDX&31)==0) wgs_ranges(p,S);
__syncwarp();
WS_JOIN();
if ((TIDX&31)!=0) return;
"""
 + CU_shared_102
 + r"""if (!pb&&!(OKC_WGSX&8)) { while (ld_acquire(p.xready+j)<npad) __nanosleep(32); }
}
if (pb&&!(OKC_WGSX&8)) { while (ld_acquire(p.doneAs+j*16+st)<8) __nanosleep(32); }
"""
 + CU_wgs_gather_117
 + r"""const int tid=TIDX,nj=S.njF+S.njS;
"""
 + CU_shared_92
 + r"""v[k]=__ldg(reinterpret_cast<const uint4*>(p.x+(size_t)(S.ent[S.jS[j]+r]>>3)*HD)+tid);
"""
 + CU_shared_244
 + r"""asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready+jj),"r"(e-q) : "memory");
q=e;
}
}
}
struct WgsPend { int kind,u,slot,nst; };
template<bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params&p,const Smem&S,int j,int r16,int nt,const float*d4) {
const int lane=TIDX&31,g=lane>>2,t=lane&3;
"""
 + CU_shared_65
 + r"""st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0),wy[h]*w0);
st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0+8),wy[2+h]*w1);
}
}
"""
 + CU_wgs_flush_305
 + r"""const int tid=TIDX,warp=WARP_IDX(tid),wg=warp>>2,wp=warp&3,wt=tid&127;
"""
 + CU_shared_290
 + r"""if (pd.kind==1) {
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs+j*16+(ub>>1)),"r"(1) : "memory");
"""
 + CU_shared_41
 + r"""if (!PB) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg) : "memory");
if (wt==0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs+j*16+(ub>>1)),"r"(1) : "memory");
"""
 + CU_wgs_seg_265
 + r"""const int tid=TIDX,lane=tid&31;
const int warp=WARP_IDX(tid);
const int wg=warp>>2,wp=warp&3,g=lane>>2,wt=tid&127;
constexpr int UBL=PB ? 4 : 5;
const uint32_t k16c=16u+p.zero;
"""
 + CU_shared_85
 + r"""uint2 scn=*reinterpret_cast<const uint2*>(pc+8192+(wp*8+g)*8);
#pragma unroll
for (int lg=0; lg<4; ++lg) {
const uint4 cwg=cwn;
const uint2 scg=scn;
if (lg<3) {
cwn=*reinterpret_cast<const uint4*>(pc+(((lg+1)*4+wp)*32+lane)*16);
scn=*reinterpret_cast<const uint2*>(pc+8192+(((lg+1)*4+wp)*8+g)*8);
"""
 + CU_shared_172
 + CU_shared_283
 + CU_shared_36
 + CU_wgs_phase_49
 + CU_wgs_prefix_274
 + r"""acc+=(uint32_t)wgs_cost(0,S.jC[j])<<9;
accB+=(uint32_t)wgs_cost(1,S.jC[j])<<8;
"""
 + CU_wgs_stage_at_176
 + r"""const uint32_t cs=(uint32_t)wgs_cost(pb,S.jC[lo]);
return (lo<<(9-pb))+(int)((x-(uint32_t)pre[lo]) / cs);
"""
 + CU_wgs_range_154
 + r"""const int nj=S.njF+S.njS;
wgs_prefix(S,nj);
wgs_range(S,nj,0,blockIdx.x,gridDim.x,S.wgr[0],S.wgr[1]);
wgs_range(S,nj,1,blockIdx.x,gridDim.x,S.wgr[2],S.wgr[3]);
"""
 + CU_wgs_cta_of_280
 + r"""const uint32_t xe=(uint32_t)(pb ? S.wcpB : S.wcp)[j]+(uint32_t)((s&((1<<(9-pb))-1))+1)*(uint32_t)wgs_cost(pb,S.jC[j]);
"""
 + CU_run_phase_24
 + r"""const int tid=TIDX;
"""
 + CU_shared_4
 + r"""const int gen=*reinterpret_cast<volatile const int*>(p.ctr+3);
"""
 + CU_shared_217
 + CU_shared_263
 + CU_shared_32
 + CU_shared_128
 + r"""  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS&&OKC_WGSFINSS
"""
 + CU_shared_248
 + CU_shared_267
 + CU_shared_301
 + CU_shared_90
 + CU_shared_301
 + CU_shared_143
 + CU_shared_16
 + r"""return base+(size_t)okc::WGS_NS*okc::UNIT_BYTES+(size_t)okc::WGS_NX*okc::WGS_XS;
"""
 + CU_okc_set_pdl_149
 + CU_okc_run_25
 + r"""p.ybuf=p.ss+okc::EMAX;
"""
 + CU_shared_173
 + CU_shared_298
 + CU_shared_45
)
MOE_MID_DEFINES+=('@moe_helper0',)
def _df_patch(c):
 def s1(s,old,new):
  assert s.count(old)==1,(old[:80],s.count(old))
  return s.replace(old,new)
 c=s1(c,'#define OKC_NOLOAD 0\n','#define OKC_NOLOAD 0\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#define OKC_DF OKC_PRMTSC   // data-flag A->B hand-off (needs the PRMT scale decode builds)\n#define INTER_SENT_ROWS 128\n')
 c=s1(c,'constexpr int X1P = 512 + 8;',r"""// DF: phase-B x rows (the job's inter) straight from L2 until every value is written (sentinel 0xFFFF = bf16 NaN)
__device__ __forceinline__ uint32_t df_bad(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t b = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) b |= (uint32_t)(((w[i] & 0xFFFFu) == 0xFFFFu) | ((w[i] >> 16) == 0xFFFFu));
  return b;
}
__device__ __forceinline__ void load_x_inter_df(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const bool act = g < cnt;
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(st + (act ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0;; ++spin) {
    uint32_t bad = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = act ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = act ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      bad |= df_bad(x[2 * c]) | df_bad(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, bad != 0) || spin > 200000) break;
    __nanosleep(32);
  }
}

constexpr int X1P = 512 + 8;
""")
 a=c.index('__device__ void skinny_ring_ws(const Params& p')
 b=c.index('__device__ void ws_helper(')
 seg=c[a:b]
 seg=s1(seg,'      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);','      if (PB && OKC_DF) {\n        load_x_inter_df(p, S, j, lane, warp, x0);\n      } else {\n        if (PB) {\n          if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n          __syncwarp();\n        }\n        load_x_regs<PB>(p, S, j, lane, warp, x0);\n      }')
 c=c[:a]+seg+c[b:]
 c=s1(c,"if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters","if (!OKC_DF && q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters")
 c=s1(c,'  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n','#if !OKC_WGS\n  if (OKC_DF) {  // every CTA is past phase B: inter is dead until the next launch; give it back its "not yet written" sentinel\n    const int rows = min(INTER_SENT_ROWS, p.M * 8);\n    uint4* ip = reinterpret_cast<uint4*>(p.inter);\n    for (int i = blockIdx.x * NT + tid; i < rows * (ID / 8); i += gridDim.x * NT) ip[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);\n  }\n#endif\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n')
 c=s1(c,'  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\n','  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\n#if OKC_DF\n  p.inter += (size_t)128 * 4096;   // DF sentinel rows [128, 256) of the scratch: only DF launches (MID) use them\n#endif\n')
 return c
_MA_ALT_SRCS['moe_helper0df']=_df_patch(_MA_ALT_SRCS['moe_helper0'])
MOE_MID_DEFINES=tuple(('@moe_helper0df' if d=='@moe_helper0' else d for d in MOE_MID_DEFINES))
def _compose_times(fns,reps=16):
 graphs,outputs=([],[])
 for fn in fns:
  fn()
  torch.cuda.synchronize()
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
   out=fn()
  graphs.append(g)
  outputs.append(out)
 flush=torch.ones((65536,1024),device='cuda',dtype=torch.float32)
 sink=torch.empty(1024,device='cuda',dtype=torch.float32)
 events=[]
 for r in range(reps):
  order=range(len(graphs))if r%2==0 else reversed(range(len(graphs)))
  for i in order:
   torch.sum(flush,dim=0,out=sink)
   a,b=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
   a.record()
   graphs[i].replay()
   b.record()
   events.append((i,a,b))
 torch.cuda.synchronize()
 samples=[[]for _ in graphs]
 for i,a,b in events:
  samples[i].append(a.elapsed_time(b)*1000)
 return[sorted(s)[len(s)//2]for s in samples]
_stack_unpinned_prepare=prepare
def prepare(weights):
 st=_stack_unpinned_prepare(weights)
 bfp=st.get('bfp')
 if bfp is not None:
  for T in(1,8,16,32):
   for name,layer in _BFP_LAYER.items():
    bfp['choice'][layer,T]=bfp__static_choice(layer,T,bfp)
   for name in('qkv','o','un'):
    st['mm_pick'][T,name]='bfp'
   can_fuse=bfp['choice']['pooler',T][0]=='sk2' and bfp['choice']['router',T][0]=='sk2'
   st['mm_pick'][T,'pr']='bfpf' if T<=32 and can_fuse else 'bfp'
 for T in(128,256):
  for name in('qkv','o','pr','un'):
   st['mm_pick'][T,name]=True
 return st
_policy_parent_prepare=prepare
def _policy_variant(st,T,mode):
 ss=dict(st)
 ss['mm_pick']=dict(st['mm_pick'])
 ss['graft_lt']=dict(st.get('graft_lt',{}))
 ss['compose_graft_enabled']=dict(st.get('compose_graft_enabled',{}))
 ss['compose_boundary_warps']=dict(st.get('compose_boundary_warps',{}))
 graft,bw,drops=mode
 ss['compose_graft_enabled'][T]=graft
 ss['compose_boundary_warps'][T]=bw
 for name in drops:
  ss['graft_lt'].pop((name,T),None)
 return ss
def prepare(weights):
 st=_policy_parent_prepare(weights)
 st['compose_base_mm']=dict(st['mm_pick'])
 st['compose_base_graft_lt']=dict(st['graft_lt'])
 st['compose_active']=set()
 st['compose_selection']=[]
 st['compose_graft_enabled']={T:T in(1,8,128,256)for T in(1,8,16,32,128,256)}
 st['compose_boundary_warps']={}
 gen=torch.Generator(device=st['qkv'].device).manual_seed(1618033)
 for T in(1,8,16,32,128,256):
  original=st['compose_graft_enabled'][T]
  modes=[(original,16,()),(True,16,()),(False,16,()),(False,8,()),(False,4,())]
  modes=list(dict.fromkeys(modes))
  data={'stream':torch.randn(T,HIDDEN,device=st['qkv'].device,generator=gen),'local_start':torch.zeros(1,device=st['qkv'].device,dtype=torch.int32)}
  o_in=(0.1*torch.randn(T,1024,device=st['qkv'].device,generator=gen)).to(torch.bfloat16)
  ids=_after_attention(data,st,o_in,None,T)[2]
  counts=torch.bincount(ids.flatten().long()//32,minlength=8)
  data['local_start'].fill_(32*int(counts.argmax()))
  variants=[_policy_variant(st,T,mode)for mode in modes]
  ts=_compose_times([lambda ss=ss:_after_attention(data,ss,o_in,None,T)for ss in variants],reps=32)
  best=min(range(len(ts)),key=ts.__getitem__)
  if ts[best]>=ts[0]-0.4:
   best=0
  picked=variants[best]
  st['compose_graft_enabled'][T]=picked['compose_graft_enabled'][T]
  st['compose_boundary_warps'][T]=picked['compose_boundary_warps'][T]
  st['graft_lt']=picked['graft_lt']
  st['compose_selection'].append({'T':T,'region':'chain_policy','us':ts,'modes':modes,'choice':modes[best]})
 return st
_SL_GLUE_CUDA=(
CU_shared_138
 + r"""const float*alpha2;
float*tail;
"""
 + CU_ga_12
 + r"""template<int NW,int N>
__device__ __forceinline__ float cluster_squares_pair(const float (&x)[N],const float (&y)[N],
float*sm,float*smy,cg::cluster_group cluster,int rank,float&tail) {
constexpr int warps_per_cta=NW/8;
int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
float sx=butterfly(local_squares(x),16);
float sy=butterfly(local_squares(y),16);
if(lane==0&&warp<warps_per_cta) {
#pragma unroll
for(int dst=0;dst<8;dst++) {
volatile float*px=cluster.map_shared_rank(sm,dst);
volatile float*py=cluster.map_shared_rank(smy,dst);
px[rank*warps_per_cta+warp]=sx;
py[rank*warps_per_cta+warp]=sy;
}
}
cluster.sync();
tail=butterfly(smy[lane&(NW-1)],NW/2);
return butterfly(sm[lane&(NW-1)],NW/2);
}
"""
 + CU_glue_cluster_boundar_123
 + r"""float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N];
  __shared__ float partials[3][NW];
"""
 + CU_shared_252
 + r"""glf<V>(a.alpha2+col,a2+r*V);
"""
 + CU_shared_222
 + CU_shared_50
 + (
r"""}
}
""" +
CUDA_TPL_34 +
r"""#pragma unroll
for(int j=0;j<V;j++) {
int k=r*V+j;
carry[k]=gm(a2[k],ns[k]);
masked[k]=(col+j>=1024) ? carry[k] : 0.f;
}
}
float tail;
  float r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);
if(rank==0&&tid==0) a.tail[row]=tail;
"""
)
 + CU_shared_231
 + r"""gsf<V>(a.next+row*8192+col,carry+r*V);
"""
 + CU_glue_launch_94
 + r"""void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
"""
 + CU_shared_299
 + r"""(BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0),(const float*)alpha2.data_ptr(),(float*)tail.data_ptr()};
"""
 + CU_shared_109
)
@_lru_cache(None)
def _sl_cluster_module():
 from tvm_ffi.cpp import load_inline as _tvm_load_inline
 return _tvm_load_inline(name='sl_early_tail_'+_hashlib.md5(_SL_GLUE_CUDA.encode()).hexdigest()[:12],cuda_sources=_SL_GLUE_CUDA,functions=['b1'],extra_cuda_cflags=['-O3','-std=c++17','--use_fast_math'])
@triton.jit
def _sl_cluster_finish(P,T,CARRY,TAIL,BETA,POST,NEXT,SOUT,HOUT,BC:tl.constexpr,USE_PDL:tl.constexpr=True):
 t=tl.program_id(0)
 tile=tl.program_id(1)
 c=tl.arange(0,1024)
 beta=tl.load(BETA+c)
 gp=tl.load(POST+c).to(tl.float32)
 carry=tl.load(CARRY+t*8192+c)
 tail=tl.load(TAIL+t)
 o=tile*BC+tl.arange(0,BC)
 outcarry=tl.load(CARRY+t*8192+o)
 gn=tl.load(NEXT+o).to(tl.float32)
 if USE_PDL:
  tl.extra.cuda.gdc_wait()
  tl.extra.cuda.gdc_launch_dependents()
 f=(tl.load(P+t*1024+c).to(tl.float32)*gp).to(tl.bfloat16).to(tl.float32)
 inv=tl.rsqrt(tl.sum(f*f,0)/8192.0+1e-08)
 n=(f*inv).to(tl.bfloat16).to(tl.float32)
 head=carry+beta*n
 invnext=tl.rsqrt((tail+tl.sum(head*head,0))/8192.0+1e-05)
 result=tl.where(o<1024,tl.gather(head,o%1024,0),outcarry)
 tl.store(SOUT+t*8192+o,result)
 tl.store(HOUT+t*8192+o,(result*invnext*gn).to(tl.bfloat16))
SL_CLUSTER_CONFIG={1:(8,256),8:(16,1024)}
def _sl_cluster_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 tail=torch.empty((T,),**f32)
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if gate is None:
  P,S=dense(o_in,state['o'],T,state,'o')
 else:
  P,S=dense_ng(o_in,gate,state['o'],T,state)
 if S!=1 or P.dtype!=torch.bfloat16:
  return _graft_after_attention(data,state,o_in,gate,T)
 g=state['graft']
 _sl_cluster_module().b1(P.view(T,8192),data['stream'],g['pre1'],g['alpha1'],g['beta1'],h,s1,g['alpha2'],tail,hr if T<=8 else s1,T<=8)
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 if not(use_marlin or use_ma):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _graft_al(pooled,logits,xm,ids,wts,lids)
  _sl_graft_route[T,2](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,EARLY=SL_ROUTE_CONFIG[T][2],MODE=SL_ROUTE_CONFIG[T][1],num_warps=SL_ROUTE_CONFIG[T][0],launch_pdl=True)
 elif S==1 and P.shape[-1]==4608 and(P.dtype==torch.float32):
  allp=P.view(T,4608)
  _graft_al(allp,xm,ids,wts,lids)
  _sl_graft_route[T,2](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=SL_ROUTE_CONFIG[T][2],MODE=SL_ROUTE_CONFIG[T][1],num_warps=SL_ROUTE_CONFIG[T][0],launch_pdl=True)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=False,num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if S!=1 or P.dtype!=torch.bfloat16:
  raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
 nw,bc=SL_CLUSTER_CONFIG[T]
 _sl_cluster_finish[T,8192//bc](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
 return(out,s2,ids)
_sl_previous_after_attention=_after_attention
def _after_attention(data,state,o_in,gate,T):
 if T in SL_CLUSTER_CONFIG and 'graft' in state and state.get('compose_graft_enabled',{}).get(T,True):
  return _sl_cluster_after_attention(data,state,o_in,gate,T)
 return _sl_previous_after_attention(data,state,o_in,gate,T)
_sl_previous_prepare=prepare
def prepare(weights):
 st=_sl_previous_prepare(weights)
 _sl_cluster_module()
 return st
@triton.jit
def _sl_graft_route(POOLED,LOGITS,ALL,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,SPLIT:tl.constexpr,EARLY:tl.constexpr,MODE:tl.constexpr):
 t=tl.program_id(0)
 kind=tl.program_id(1)
 if EARLY:
  _gdc_launch()
 _gdc_wait()
 if not EARLY:
  _gdc_launch()
 if kind==0:
  c=tl.arange(0,4096)
  if SPLIT:
   pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
  else:
   pooled=tl.load(ALL+t*4608+c)
  gpre=1.0+tl.load(GPRE+c).to(tl.float32)
  x=pooled*tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)*gpre
  tl.store(XOUT+t*4096+c,x.to(tl.bfloat16))
 else:
  e=tl.arange(0,256)
  if SPLIT:
   logit=tl.load(LOGITS+t*256+e)
  else:
   logit=tl.load(ALL+t*4608+4096+e)+tl.load(ALL+t*4608+4352+e)
  sc=tl.sigmoid(logit*0.1767766952966369)
  sel=sc+tl.load(BIAS+e)
  k8=tl.arange(0,8)
  if MODE!=2:
   bits=sel.to(tl.uint32,bitcast=True)
   ordered=tl.where(bits&2147483648!=0,~bits,bits^2147483648).to(tl.uint32)
   packed=ordered.to(tl.uint64)<<32|(255-e).to(tl.uint64)
   if MODE==0:
    picked=tl.topk(packed,8)
   else:
    sorted_values=tl.sort(packed,descending=True)
    picked=tl.gather(sorted_values,k8,0)
   ids=(255-(picked&255)).to(tl.int32)
   wv=tl.gather(sc,ids,0)
  else:
   ids=tl.zeros([8],dtype=tl.int32)
   wv=tl.zeros([8],dtype=tl.float32)
   for k in tl.static_range(8):
    idx=tl.argmax(sel,0)
    val=tl.sum(tl.where(e==idx,sc,0.0),0)
    ids=tl.where(k8==k,idx,ids)
    wv=tl.where(k8==k,val,wv)
    sel=tl.where(e==idx,float('-inf'),sel)
  wv=wv/(tl.sum(wv,0)+1e-15)
  tl.store(IDS+t*8+k8,ids)
  lid=(ids-tl.load(LS)+256)%256
  tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
  tl.store(WTS+t*8+k8,wv)
SL_ROUTE_CONFIG={1:(8,0,0),8:(4,0,0)}
@triton.jit
def _sl_tile_route(POOLED,LOGITS,ALL,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,SPLIT:tl.constexpr,EARLY:tl.constexpr,MODE:tl.constexpr,PARTS:tl.constexpr,PRELOAD:tl.constexpr,QSUM:tl.constexpr=False):
 t=tl.program_id(0)
 kind=tl.program_id(1)
 if kind<PARTS:
  c=tl.arange(0,4096)
  oc=kind*(4096//PARTS)+tl.arange(0,4096//PARTS)
  if PRELOAD:
   gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
  _gdc_launch()
  _gdc_wait()
  if SPLIT:
   pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
  else:
   pooled=tl.load(ALL+t*4608+c)
  inv=tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)
  if not PRELOAD:
   gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
  if PARTS==1:
   vals=pooled
  elif SPLIT:
   vals=tl.load(POOLED+t*4096+oc).to(tl.float32)
  else:
   vals=tl.load(ALL+t*4608+oc)
  tl.store(XOUT+t*4096+oc,(vals*inv*gpre).to(tl.bfloat16))
 else:
  e=tl.arange(0,256)
  if PRELOAD:
   bias=tl.load(BIAS+e)
   ls=tl.load(LS)
  _gdc_launch()
  _gdc_wait()
  if not PRELOAD:
   bias=tl.load(BIAS+e)
   ls=tl.load(LS)
  if QSUM:
   q=e//8*1024+e%8+t*8
   logit=((tl.load(LOGITS+q)+tl.load(LOGITS+q+256))+tl.load(LOGITS+q+512))+tl.load(LOGITS+q+768)
  elif SPLIT:
   logit=tl.load(LOGITS+t*256+e)
  else:
   logit=tl.load(ALL+t*4608+4096+e)+tl.load(ALL+t*4608+4352+e)
  sc=tl.sigmoid(logit*0.1767766952966369)
  sel=sc+bias
  k8=tl.arange(0,8)
  if MODE!=2:
   bits=sel.to(tl.uint32,bitcast=True)
   ordered=tl.where(bits&2147483648!=0,~bits,bits^2147483648).to(tl.uint32)
   packed=ordered.to(tl.uint64)<<32|(255-e).to(tl.uint64)
   if MODE==0:
    picked=tl.topk(packed,8)
   else:
    sorted_values=tl.sort(packed,descending=True)
    picked=tl.gather(sorted_values,k8,0)
   ids=(255-(picked&255)).to(tl.int32)
   wv=tl.gather(sc,ids,0)
  else:
   ids=tl.zeros([8],dtype=tl.int32)
   wv=tl.zeros([8],dtype=tl.float32)
   for k in tl.static_range(8):
    idx=tl.argmax(sel,0)
    val=tl.sum(tl.where(e==idx,sc,0.0),0)
    ids=tl.where(k8==k,idx,ids)
    wv=tl.where(k8==k,val,wv)
    sel=tl.where(e==idx,float('-inf'),sel)
  wv=wv/(tl.sum(wv,0)+1e-15)
  tl.store(IDS+t*8+k8,ids)
  lid=(ids-ls+256)%256
  tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
  tl.store(WTS+t*8+k8,wv)
SL_TILE_CONFIG={1:(4,1,True),8:(4,4,True)}
def _sl_tile_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 tail=torch.empty((T,),**f32)
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if gate is None:
  P,S=dense(o_in,state['o'],T,state,'o')
 else:
  P,S=dense_ng(o_in,gate,state['o'],T,state)
 if S!=1 or P.dtype!=torch.bfloat16:
  return _graft_after_attention(data,state,o_in,gate,T)
 g=state['graft']
 _sl_cluster_module().b1(P.view(T,8192),data['stream'],g['pre1'],g['alpha1'],g['beta1'],h,s1,g['alpha2'],tail,hr if T<=8 else s1,T<=8)
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 if not(use_marlin or use_ma):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _graft_al(pooled,logits,xm,ids,wts,lids)
  _sl_tile_route[T,SL_TILE_CONFIG[T][1]+1](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,QSUM=logits.dim()==1,EARLY=SL_ROUTE_CONFIG[T][2],MODE=SL_ROUTE_CONFIG[T][1],PARTS=SL_TILE_CONFIG[T][1],PRELOAD=SL_TILE_CONFIG[T][2],num_warps=SL_TILE_CONFIG[T][0],launch_pdl=True)
 elif S==1 and P.shape[-1]==4608 and(P.dtype==torch.float32):
  allp=P.view(T,4608)
  _graft_al(allp,xm,ids,wts,lids)
  _sl_tile_route[T,SL_TILE_CONFIG[T][1]+1](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=SL_ROUTE_CONFIG[T][2],MODE=SL_ROUTE_CONFIG[T][1],PARTS=SL_TILE_CONFIG[T][1],PRELOAD=SL_TILE_CONFIG[T][2],num_warps=SL_TILE_CONFIG[T][0],launch_pdl=True)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=False,num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if S!=1 or P.dtype!=torch.bfloat16:
  raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
 nw,bc=SL_CLUSTER_CONFIG[T]
 _sl_cluster_finish[T,8192//bc](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
 return(out,s2,ids)
_sl_tile_prior_after=_after_attention
def _after_attention(data,state,o_in,gate,T):
 if T in SL_TILE_CONFIG and 'graft' in state and state.get('compose_graft_enabled',{}).get(T,True):
  return _sl_tile_after_attention(data,state,o_in,gate,T)
 return _sl_tile_prior_after(data,state,o_in,gate,T)
MOE_TINY2_DEFINES+=('@moe_helper0',)
MOE_TINY_DEFINES+=('@moe_helper0','-DOKC_FINPF=1')
_DE_EXT=None
_DE_RUN=bfp__run_sk2
_DE_PREPARE=prepare
def _de_source():
 cfg=('qkv8n_r144','qkv_gate',2304,24,3,1,4,2,2,1)
 _,nstage=bfp__sk2_geom(cfg,8)
 dispatch= f'launch_sk2<1, 8, 3, 1, 4, 2, {nstage}, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return;'
 source=bfp_SK2_SRC.replace('@@SK2_DISPATCH@@',dispatch).replace('@@SK2F_DISPATCH@@','')
 source=source.replace('(NSTAGE >= 4 ? 4 : NSTAGE)','4').replace('NW + (COMP ? NESC : 0)','NW')
 source=source.replace('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");','')
 a=source.index('      int pe = 1;')
 b=source.index('\n    }\n    mbar_arrive(cbar);',a)
 source=source[:a]+'\n      for(int pe=1+ew;pe<=cnt;pe+=NESC) {\n        const int2 e=ptab_s[pe];const int kk=e.x&65535;\n        if(lane<M && kk>=gs0*KST && kk<(gs0+nst)*KST)\n          cr[lane*CP+(e.x>>16)] += __int_as_float(e.y)*__bfloat162float(x[(size_t)lane*K+kk]);\n      }\n'+source[b:]
 shared=bfp_CUDA_SRC.replace('@@MBAR@@',bfp_MBAR_HELPERS).replace('@@BODY@@','')
 return shared+bfp_MAP_SRC+source
def _de_ext():
 global _DE_EXT
 if _DE_EXT is None:
  import hashlib
  source=_de_source()
  tag=hashlib.md5(source.encode()).hexdigest()[:12]
  source=source.replace('sk2_kernel','sk2_kernel_narrow_'+tag).replace('launch_sk2','launch_sk2_narrow_'+tag)
  cpp=bfp_CPP_SRC[bfp_CPP_SRC.index('void sk2('):bfp_CPP_SRC.index('void sk2f(')]+'void sk2_set_pdl(int64_t n);'
  _DE_EXT=load_inline('proj_dl_escape_'+hashlib.md5(source.encode()).hexdigest()[:12],'#include <torch/extension.h>\n'+cpp,cuda_sources=source,functions=['sk2','sk2_set_pdl'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],verbose=False)
 return _DE_EXT
def prepare(weights):
 _de_ext()
 return _DE_PREPARE(weights)
def bfp__run_sk2(x,layer,m,n,k,state,dg=0,dbg=None):
 if layer!='qkv_gate' or not 1<=m<=8:
  return _DE_RUN(x,layer,m,n,k,state,dg,dbg)
 name=bfp__sk2_name(layer,m)
 ci,stream,tab,pmax,b4,n_rows=state['sk2'][name]
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 ext=_de_ext()
 ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.sk2(stream,x,out,tab,pmax,b4,m,n,k,ci,bfp__sk2_tokr(m),dg,state['dummy']if dbg is None else dbg)
 return out
import threading as _GlueContextThreading
_GLUE_CONTEXT_TLS=_GlueContextThreading.local()
_GLUE_CONTEXT_API=None
def _glue_context_api():
 global _GLUE_CONTEXT_API
 if _GLUE_CONTEXT_API is None:
  api=_C.CDLL('libcuda.so.1')
  for name,args in(('cuCtxGetCurrent',[_C.POINTER(_C.c_void_p)]),('cuCtxGetDevice',[_C.POINTER(_C.c_int)]),('cuDeviceGet',[_C.POINTER(_C.c_int),_C.c_int]),('cuDevicePrimaryCtxRetain',[_C.POINTER(_C.c_void_p),_C.c_int]),('cuCtxSetCurrent',[_C.c_void_p])):
   function=getattr(api,name)
   function.argtypes,function.restype=(args,_C.c_int)
  _GLUE_CONTEXT_API=api
 return _GLUE_CONTEXT_API
def _glue_context_check(status,operation):
 if status:
  raise RuntimeError(f'{operation} failed with CUDA driver status {status}')
def _glue_bind_context(x):
 index=x.device.index if x.device.index is not None else 0
 if getattr(_GLUE_CONTEXT_TLS,'device',None)==index:
  return
 api=_glue_context_api()
 context=_C.c_void_p()
 _glue_context_check(api.cuCtxGetCurrent(_C.byref(context)),'cuCtxGetCurrent')
 current_device=_C.c_int(-1)
 if context.value:
  _glue_context_check(api.cuCtxGetDevice(_C.byref(current_device)),'cuCtxGetDevice')
 if not context.value or current_device.value!=index:
  device,primary=(_C.c_int(),_C.c_void_p())
  _glue_context_check(api.cuDeviceGet(_C.byref(device),index),'cuDeviceGet')
  _glue_context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary),device),'cuDevicePrimaryCtxRetain')
  _glue_context_check(api.cuCtxSetCurrent(primary),'cuCtxSetCurrent')
 _GLUE_CONTEXT_TLS.device=index
_glue_context_parent_kernel=kernel_fn
def kernel_fn(data,state):
 _glue_bind_context(data['attn_input'])
 return _glue_context_parent_kernel(data,state)
@triton.jit
def _router_input_norm(S1,G,OUT):
 t=tl.program_id(0)
 offs=tl.arange(0,8192)
 s1=tl.load(S1+t*8192+offs)
 gw=1.0+tl.load(G+offs).to(tl.float32)
 hh=s1*tl.rsqrt(tl.sum(s1*s1,0)/8192.0+1e-05)*gw
 tl.store(OUT+t*8192+offs,hh)
def _pool_router_fp32(h,hr,T,state,ppick):
 if T<=8:
  if state.get('bfp')is not None and ppick in('bfp','bfpf'):
   if ppick=='bfpf':
    _bfp_pdl(T,'pool')
   pooled=_bfp_gemm(state,'pool',h,T,D_EXPERT,HIDDEN)
  else:
   pooled=F.linear(h,state['pr'][:D_EXPERT])
  logits=_router_fp32_gemv(hr,state)
  return((pooled,logits),-1)
 if ppick=='bfpf' and T<=32 and(state.get('bfp')is not None):
  _bfp_pdl(T,'pool')
  return(bfp_fused_pooler_router(h,state['bfp']),-1)
 if ppick=='bfp' and state.get('bfp')is not None:
  pooled=_bfp_gemm(state,'pool',h,T,D_EXPERT,HIDDEN)
  logits=_bfp_gemm(state,'router',h,T,N_EXPERTS,HIDDEN)
  return((pooled,logits),-1)
 return dense(h,state['pr'],T,state,'pr')
_tune_with_bias_restore=_tune
def _tune(st,log=False):
 bias0=st['bias'].clone()
 try:
  return _tune_with_bias_restore(st,log=log)
 finally:
  st['bias'].copy_(bias0)
_moe_global_cache=_moe
class _RouterExt:
 def __init__(self,module):
  self._module=module
 def __getattr__(self,name):
  return getattr(self._module,name)
 def __deepcopy__(self,memo):
  return self
def _moe(M=None,state=None):
 if state is None:
  return _moe_global_cache(M)
 sfx=tuple(state['ma_sfx'])
 if M is not None and MOE_TINY_DEFINES and(M<=MOE_TINY_MAX_M):
  key,defines=('tiny',MOE_TINY_DEFINES)
 elif M is not None and MOE_TINY2_DEFINES and(M<=MOE_TINY2_MAX_M)and(sfx or '-DOKC_WGS=1' not in tuple(MOE_TINY2_DEFINES)):
  key,defines=('tiny2',MOE_TINY2_DEFINES)
 elif M is not None and MOE_MID_DEFINES and(M<=MOE_MID_MAX_M):
  key,defines=('mid',MOE_MID_DEFINES)
 elif M is not None and 16<M<=32 and(tuple(_main_defines(sfx))==tuple(MOE_DEFINES)):
  key,defines=('b4',tuple(MOE_DEFINES)+('-DOKC_B4FIN=1',))
 else:
  key,defines=('main',_main_defines(sfx))
 ext=state['ma_ext'].get(key)
 if ext is None:
  ext=_RouterExt(_ma_ext(tuple(defines)+sfx))
  if MOE_HAS_PDL:
   ext.okc_set_pdl(0)
  state['ma_ext'][key]=ext
 return ext
_router_fp32_parent_prepare=prepare
def prepare(weights):
 st=_router_fp32_parent_prepare(weights)
 for T in(1,8,16,32,128,256):
  _moe(T,st)
 return st
_ROUTER_FP32_CUDA=r"""#include<cuda_runtime.h>
#include<stdint.h>
__global__ __launch_bounds__(256) void router_fp32_kernel(
const float*__restrict__ x,const float*__restrict__ w,float*__restrict__ out,int m) {
const int expert=blockIdx.x;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const float*row=w+(size_t)expert*8192;
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll 1
for (int k=tid*4; k<8192; k+=1024) {
const float4 b=*(const float4*)(row+k);
#pragma unroll
for (int t=0; t<8; ++t) if (t<m) {
const float4 a=*(const float4*)(x+(size_t)t*8192+k);
acc[t]=fmaf(a.x,b.x,acc[t]);
acc[t]=fmaf(a.y,b.y,acc[t]);
acc[t]=fmaf(a.z,b.z,acc[t]);
acc[t]=fmaf(a.w,b.w,acc[t]);
}
}
#pragma unroll
for (int t=0; t<8; ++t) {
#pragma unroll
for (int d=16; d; d >>= 1) acc[t]+=__shfl_xor_sync(0xffffffffu,acc[t],d);
}
__shared__ float partial[8][8];
if (lane==0) {
#pragma unroll
for (int t=0; t<8; ++t) partial[warp][t]=acc[t];
}
__syncthreads();
if (warp<m) {
float v=lane<8 ? partial[lane][warp] : 0.f;
#pragma unroll
for (int d=4; d; d >>= 1) v+=__shfl_xor_sync(0xffffffffu,v,d);
if (lane==0) out[(size_t)warp*256+expert]=v;
}
}
int router_fp32_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream) {
if (m<1||m>8) return-1;
router_fp32_kernel<<<256,256,0,(cudaStream_t)stream>>>(
(const float*)x,(const float*)w,(float*)out,m);
return (int)cudaGetLastError();
}
"""
_ROUTER_FP32_EXT=None
def _router_fp32_ext():
 global _ROUTER_FP32_EXT
 if _ROUTER_FP32_EXT is None:
  import hashlib
  digest=hashlib.md5(_ROUTER_FP32_CUDA.encode()).hexdigest()[:12]
  cpp='#include <pybind11/pybind11.h>\n#include <stdint.h>\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);'
  _ROUTER_FP32_EXT=load_inline(name='router_fp32_'+digest,cpp_sources=cpp,cuda_sources=_ROUTER_FP32_CUDA,functions=['router_fp32_launch'],no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'])
 return _ROUTER_FP32_EXT
def _router_fp32_gemv(x,state):
 m=x.shape[0]
 out=torch.empty((m,256),dtype=torch.float32,device=x.device)
 rc=state['router_fp32_ext'].router_fp32_launch(x.data_ptr(),state['router_fp32'].data_ptr(),out.data_ptr(),m,torch.cuda.current_stream().cuda_stream)
 if rc:
  raise RuntimeError(f'FP32 router launch failed: {rc}')
 return out
_router_fp32_native_parent_prepare=prepare
def prepare(weights):
 state=_router_fp32_native_parent_prepare(weights)
 state['router_fp32_ext']=_RouterExt(_router_fp32_ext())
 return state
_kfix_router_fp32_gemv=_router_fp32_gemv
def _router_fp32_gemv(x,state):
 if state.get('router_fp32_ext')is None:
  state['router_fp32_ext']=_RouterExt(_router_fp32_ext())
 return _kfix_router_fp32_gemv(x,state)
GLE_T={1:True}
GLE_FRT=True
GLE_ILV=1
GLE_CAPTURE=None
GLE_RC={1:8}
_GLE_EXT=None
_FIO_GLE_PRE='  if constexpr (FFIN) {   // FIN-IN-O: this consumer thread\'s gate chunk (head tid >> 3, dims 8 (tid & 7) ..) and v_scale, before\n    // the wait: qkv is complete when any o CTA runs (every attention CTA triggers after its own wait on qkv); v_scale is an input.\n    // Both land in stage 0\'s unused x bytes (x is M = 1 row of 128 B per unit: bytes 512 .. 4095 of every slot are free)\n    if (tid < NC) {\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + 1024u + (uint32_t)tid * 16u), "l"(ep.gate + tid * 8) : "memory");\n      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sbase + 3072u + (uint32_t)tid * 4u), "l"(ep.vsc) : "memory");\n      asm volatile("cp.async.commit_group;" ::: "memory");\n    }\n  }\n'
_FIO_GLE_FIN=r"""  if constexpr (FFIN) {
    // FIN-IN-O: the attention's finalize, here. Thread (head hh = tid >> 3, dims 8 part .. 8 part + 7, part = tid & 7) is fin_nc1's
    // lane at one workspace copy and the cooperative slice's lane at eight (sum_copies' eight-copy order): the same arithmetic in
    // the same order on the same workspace, so x is the attention's 'out' bit for bit. Head hh is unit hh & 3 of stage hh >> 2; the
    // BF16 row goes into that slot's x tile in the TMA's 128B swizzle (the whole K sits in the ring: nst == NSTAGE, no refill)
    static_assert(MT == 1 && NC == 128 && UPS == 4 && R == 32 && COMP && !FUSE && CL == 1 && NSTAGE * UPS * 64 == 1024,
                  "FIN-IN-O: the o8h geometry at M 1");
    const int hh = tid >> 3, part = tid & 7;
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (ep.fnc == 1) {   // fin_nc1: the copy's values themselves
      const float* ac = ep.wsa + hh * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(ac));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(ac) + 1);
      lsum = __ldcg(ep.wsl + hh);
      y[0] = xa.x; y[1] = xa.y; y[2] = xa.z; y[3] = xa.w; y[4] = xb.x; y[5] = xb.y; y[6] = xb.z; y[7] = xb.w;
    } else {             // sum_copies (OKC_SC8): every copy's loads in one round trip, then 0 + c0 + ... + c7 in copy order
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* ac = ep.wsa + (c * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(ac));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(ac) + 1);
        lc[c] = __ldcg(ep.wsl + c * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
      }
    }
    // Every O CTA reads the same immutable exceptional records after its full
    // attention dependency wait. Only the downstream route kernel clears tags.
    if (__ldcg(ep.fbt + hh)) {
      float common = -INFINITY;
      if (lsum > 0.f) {
        const int e = int((__float_as_uint(lsum) >> 23) & 255u) - 126;
        const float power = __uint_as_float(unsigned(127 - e) << 23);
        lsum = __fmul_rn(lsum, power);
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = __fmul_rn(y[k], power);
        common = float(e);
      }
      for (int record = 0; record < ep.fnrec; ++record) {
        const int ri = record * 16 + hh;
        if (__ldcg(ep.fbt + 16 + ri) == 1) {
          const float* src = ep.fsp + (long long)ri * 68;
          const float m = __ldcg(src + 64), d = __ldcg(src + 65);
          const int e = int((__float_as_uint(d) >> 23) & 255u) - 126;
          const float power = __uint_as_float(unsigned(127 - e) << 23);
          const float dn = __fmul_rn(d, power), sm = m + float(e);
          const float next = fmaxf(common, sm);
          float old_scale, new_scale;
          asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(old_scale) : "f"(common-next));
          asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(new_scale) : "f"(sm-next));
          const float4 a = __ldcg(reinterpret_cast<const float4*>(src + part * 8));
          const float4 z = __ldcg(reinterpret_cast<const float4*>(src + part * 8 + 4));
          const float v[8] = {a.x, a.y, a.z, a.w, z.x, z.y, z.z, z.w};
#pragma unroll
          for (int k = 0; k < 8; ++k)
            y[k] = y[k] * old_scale + __fmul_rn(v[k], power) * new_scale;
          lsum = lsum * old_scale + dn * new_scale;
          common = next;
        }
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");   // this thread's own gate chunk and v_scale (issued before the wait)
    const uint4 graw = *reinterpret_cast<const uint4*>(gbase + 1024 + tid * 16);
    const float vscale = *reinterpret_cast<const float*>(gbase + 3072 + tid * 4);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = y[e] * inv; ss += y[e] * y[e]; }   // (pr8 is the identity)
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = __fdividef(1.f, 1.f + __expf(-gt.x)), s1 = __fdividef(1.f, 1.f + __expf(-gt.y));   // (sigm)
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    const int ui = hh & 3;
    *reinterpret_cast<uint4*>(gbase + (hh >> 2) * SST + ui * XU + ((part ^ ((ui * Mb) & 7)) << 4)) = ov;
    asm volatile("bar.sync 2, %0;" :: "n"(NC + 32 * NESC) : "memory");   // x is in the ring for the consumers and the escape warps
  }
"""
_FIO_GLE_EDITS=(('          bool PK, bool FUSE>\n__global__','          bool PK, bool FUSE, bool FFIN = false>\n__global__'),('  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds\n','  const int dgv = (SK2_DIAG ? dg : 0) | (FFIN ? 4 : 0);   // diagnostics (dg) compiled out of production builds; FIN-IN-O: bit 4 = no x TMA\n'),('  __syncthreads();\n  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread',_FIO_GLE_PRE+'  __syncthreads();\n  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread'),('      const int cnt = ptab_s[0].x;\n      constexpr int KST = UPS * 64;\n      int pe = 1;\n','      const int cnt = ptab_s[0].x;\n      constexpr int KST = UPS * 64;\n      int pe = 1;\n      if constexpr (FFIN) asm volatile("bar.sync 2, %0;" :: "n"(NC + 32 * NESC) : "memory");   // FIN-IN-O: x finalized\n'),('  float afq[32];\n#pragma unroll\n  for(int q=0;q<32;++q)afq[q]=0.f;\n',_FIO_GLE_FIN+'  float afq[32];\n#pragma unroll\n  for(int q=0;q<32;++q)afq[q]=0.f;\n'),('          bool FUSE = false>\nstatic void launch_sk2(','          bool FUSE = false, bool FFIN = false>\nstatic void launch_sk2('),('    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;\n','    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE, FFIN>;\n'),('  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});','  if constexpr (FFIN) go(std::true_type{}); else if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});'))
_FIO_GLE_HOST=(
r"""
void gle_o_fin(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
               at::Tensor s, at::Tensor a, at::Tensor b, at::Tensor a2, at::Tensor p, at::Tensor uv, at::Tensor part, at::Tensor uvf,
               at::Tensor wsa, at::Tensor wsl, at::Tensor qkv, int64_t goff, at::Tensor vsc, int64_t nc, at::Tensor fsp, at::Tensor fbt, int64_t nrec) {
  // FIN-IN-O: gle_o with the attention's finalize in its x stage (M = 1): x from the attention workspace (nc copies), the gate
  // row of qkv and v_scale; the x tensor is not read (its map is built and prefetched, no box is loaded)
  TORCH_CHECK(M == 1 && s.size(0) == 1 && uv.size(0) == 2 && uvf.size(0) == 2 && part.numel() >= 256 * 8 && (nc == 1 || nc == 8) &&
              wsa.scalar_type() == at::kFloat && wsl.scalar_type() == at::kFloat && vsc.scalar_type() == at::kFloat &&
              qkv.scalar_type() == at::kBFloat16 && qkv.is_contiguous() && goff >= 0 && goff % 8 == 0 && qkv.numel() >= goff + 1024 &&
              wsa.numel() >= nc * 1024 && wsl.numel() >= nc * 16 && nrec > 0 &&
              fsp.scalar_type() == at::kFloat && fbt.scalar_type() == at::kInt &&
              fsp.numel() >= nrec * 16 * 68 && fbt.numel() >= 16 + nrec * 16, "gle_o_fin: shapes");
"""
 + CU_reuse_shared_36
 + r"""  g_gle.wsa = wsa.data_ptr<float>(); g_gle.wsl = wsl.data_ptr<float>(); g_gle.vsc = vsc.data_ptr<float>();
  g_gle.gate = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()) + goff; g_gle.fnc = (int)nc;
  g_gle.fsp = fsp.data_ptr<float>(); g_gle.fbt = fbt.data_ptr<int>(); g_gle.fnrec = int(nrec);
  launch_sk2<1, 8, @NT@, @NWR@, @WSK@, @UPW@, @NSTAGE@, true, false, @NACC@, @CL@, __nv_bfloat16, false, true>(Ws, x, out, ptab, pmax, base4, (int)M, 8192, 1024, 0, nullptr);
  g_gle = GleEpi{};
}
"""
)
_FIO_CUR=[None]
def _gle_source():
 cfg=next((c for c in bfp_SK2_CONFIGS if c[0]==bfp_SK2_PICK['o',8]))
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 assert(layer,R,NWR*WSK,CL)==('o',32,4,1),cfg
 _,nstage=bfp__sk2_geom(cfg,8)
 s=bfp_SK2_SRC
 s=s.replace('#define SK2_DIAG 0','#define SK2_DIAG 0\nstruct GleEpi { const float *s, *a, *b, *a2; const __nv_bfloat16* p; __nv_bfloat16* uv; float* part; float* uvf; const float *x32, *w32; int fpr, ilv; const float *wsa, *wsl, *vsc; const __nv_bfloat16* gate; int fnc; const float *fsp; const int *fbt; int fnrec; };\nstatic GleEpi g_gle;',1)
 s=s.replace('           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {','           float* __restrict__ part, int* __restrict__ rcnt, int pdl, const GleEpi ep) {',1)
 pre=r"""  __shared__ __align__(16) float4 gx_s[64], gx_a[64], gx_b[64], gx_a2[64];
  __shared__ __align__(16) uint2 gx_p[64];
  // the epilogue's input-side vectors (residual stream row, alpha / beta / alpha2 / pre) go to shared memory by
  // cp.async before the wait and are awaited only in the epilogue: no registers held across the main loop (2 CTAs / SM
  // next to attention) and no stall behind the pre-wait weight stages
  // ep.s is data['stream'], the layer's input residual stream: nothing in the call writes it, which is what makes this
  // pre-wait copy safe (keep it that way: any in-call writer of data['stream'] must move this copy after the wait)
  if (!FUSE && tid < 8 * M) {   // o only (this source also holds the fused pooler)
    const size_t col = (size_t)cta * R + (tid & 7) * 4;
    const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(&gx_s[tid]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d0), "l"(ep.s + (size_t)(tid >> 3) * N + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a[tid])), "l"(ep.a + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_b[tid])), "l"(ep.b + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a2[tid])), "l"(ep.a2 + col) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_p[tid])), "l"(ep.p + col) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
"""
 anchor='  __syncthreads();\n  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread'
 assert s.count(anchor)==1
 s=s.replace(anchor,pre+anchor,1)
 epi=r"""  constexpr int R4 = R / 4;
  if constexpr (!FUSE) {   // o: the gle epilogue; the fused pooler keeps the stock epilogue loop below
  static_assert(R4 == 8 && CL == 1 && sizeof(OutT) == 2, "gle epilogue: o8h geometry, BF16 out");
    const int tt = tid >> 3, row = (tid & 7) * 4;
    const bool on = tid < R4 * M;
    float q[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (on) {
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
      }
      const size_t col = (size_t)cta * R + row;
      OutT* o = out + (size_t)tt * N + col;
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
      const float pf[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
      asm volatile("cp.async.wait_all;" ::: "memory");   // this thread's own copies
      const uint2 xp = gx_p[tid];
      const float4 xs = gx_s[tid], xa = gx_a[tid], xb = gx_b[tid], xa2 = gx_a2[tid];
      const float4 xas = make_float4(__fmul_rn(xa.x, xs.x), __fmul_rn(xa.y, xs.y), __fmul_rn(xa.z, xs.z), __fmul_rn(xa.w, xs.w));
      // pre = 1 + pre_ffn_norm in FP32 (the reference's (1 + w), not a BF16-rounded copy)
      const float pp[4] = {__fadd_rn(1.f, __uint_as_float(xp.x << 16)), __fadd_rn(1.f, __uint_as_float(xp.x & 0xffff0000u)),
                           __fadd_rn(1.f, __uint_as_float(xp.y << 16)), __fadd_rn(1.f, __uint_as_float(xp.y & 0xffff0000u))};
      const float ex_as[4] = {xas.x, xas.y, xas.z, xas.w}, ex_b[4] = {xb.x, xb.y, xb.z, xb.w};
      const float ex_a2[4] = {xa2.x, xa2.y, xa2.z, xa2.w};
      float uu[4], vv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float as = ex_as[j], bp = __fmul_rn(ex_b[j], pf[j]);
        uu[j] = __fmul_rn(as, pp[j]);
        vv[j] = __fmul_rn(bp, pp[j]);
        q[0] = __fmaf_rn(pf[j], pf[j], q[0]);
        q[1] = __fmaf_rn(as, as, q[1]);
        q[2] = __fmaf_rn(as, bp, q[2]);
        q[3] = __fmaf_rn(bp, bp, q[3]);
        if (col >= 1024) {
          const float x = __fmul_rn(ex_a2[j], as), y = __fmul_rn(ex_a2[j], bp);
          q[4] = __fmaf_rn(x, x, q[4]);
          q[5] = __fmaf_rn(x, y, q[5]);
          q[6] = __fmaf_rn(y, y, q[6]);
        }
      }
      // u, v: FP32 rows for the router (uvf) and BF16 rows for the pooler (uv); rows tt (u) and M + tt (v)
      auto put = [&](const float* f, size_t r) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(f[0], f[1]), h1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 hk;
        hk.x = *reinterpret_cast<uint32_t*>(&h0); hk.y = *reinterpret_cast<uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ep.uv + r * N + col) = hk;
        *reinterpret_cast<float4*>(ep.uvf + r * N + col) = make_float4(f[0], f[1], f[2], f[3]);
      };
      put(uu, (size_t)tt);
      put(vv, (size_t)(M + tt));
    }
    // the 8 lanes of one token (one aligned lane group) sum their columns: one partial row per (CTA, token)
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 4);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 2);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 1);
    }
    if (on && (tid & 7) == 0) {
      float4* pq = reinterpret_cast<float4*>(ep.part + ((size_t)cta * M + tt) * 8);
      pq[0] = make_float4(q[0], q[1], q[2], q[3]);
      pq[1] = make_float4(q[4], q[5], q[6], 0.f);
    }
  }
  else
  for (int idx = tid; idx < R4 * M; idx += NC) {
"""
 anchor='  constexpr int R4 = R / 4;\n  for (int idx = tid; idx < R4 * M; idx += NC) {'
 assert s.count(anchor)==1
 s=s.replace(anchor,epi,1)
 fpr_stage='        } else if (ep.fpr) {   // FP32 router stage j = st - nst: columns rq * 2048 + 512 j .. + 511\n          const int kb = rq * 2048 + (st - nst) * 512;\n          mbar_expect_tx(full0 + 8 * slot, 8 * 2048 + M * 2048);\n          for (int r = 0; r < 8; ++r)\n            bulk_g2s(s0 + r * 2048, reinterpret_cast<const uint8_t*>(ep.w32 + (size_t)(rt * 8 + r) * 8192 + kb), 2048, full0 + 8 * slot);\n          for (int t = 0; t < M; ++t)\n            bulk_g2s(s0 + 16384 + t * 2048, reinterpret_cast<const uint8_t*>(ep.x32 + (size_t)t * 8192 + kb), 2048, full0 + 8 * slot);\n        } else {   // router piece: global router stage rq * 4 + j of tile rt'
 fpr_cons=r"""  if constexpr (FUSE) {
    if (ep.fpr) {
      static_assert(!FUSE || (NW == 8 && SST >= 32768), "fp32 router stages: 8 consumer warps, 32 KB slots");
      // thread: column group cg = tid & 127 (4 of the stage's 512 columns) x all 8 router rows x tokens 4h .. 4h + 3
      // (h = tid >> 7): every shared-memory float4 is read by 2 threads, not 8 warps; FP32 FMAs
      const int cg = tid & 127, th = tid >> 7;
      float af[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) af[i] = 0.f;
      for (int st = nst; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        const float* ws = reinterpret_cast<const float*>(gbase + slot * SST) + cg * 4;
        const float* xs = reinterpret_cast<const float*>(gbase + slot * SST + 16384) + cg * 4;
        float4 xa[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
          xa[u] = (th * 4 + u < M) ? *reinterpret_cast<const float4*>(xs + (th * 4 + u) * 512) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 bw = *reinterpret_cast<const float4*>(ws + r * 512);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            float v = af[r * 4 + u];
            v = fmaf(xa[u].x, bw.x, v); v = fmaf(xa[u].y, bw.y, v); v = fmaf(xa[u].z, bw.z, v); v = fmaf(xa[u].w, bw.w, v);
            af[r * 4 + u] = v;
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // reduction over the 128 column groups through the (now idle) ring: red[th][cg][33] (static indices only)
      if constexpr (COMP) mbar_wait(cbar, 0);   // as the BF16 router: the escape warps are done with the ring
      named_bar(1, NC);                         // and every consumer is done reading its last stage
      float* red32 = reinterpret_cast<float*>(gbase);
#pragma unroll
      for (int i = 0; i < 32; ++i) red32[(th * 128 + cg) * 33 + i] = af[i];
      named_bar(1, NC);
      float* red2 = red32 + 256 * 33;
      {
        const int o = tid & 63, pq = tid >> 6, h = o >> 5, e = o & 31;
        float v = 0.f;
        for (int c = pq * 32; c < pq * 32 + 32; ++c) v += red32[(h * 128 + c) * 33 + e];
        red2[pq * 64 + o] = v;
      }
      named_bar(1, NC);
      if (tid < 64) {
        const int h = tid >> 5, e = tid & 31, r = e >> 2, t = h * 4 + (e & 3);
        const float v = red2[tid] + red2[64 + tid] + red2[128 + tid] + red2[192 + tid];
        if (t < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + t * 8 + r, v);
      }
      named_bar(1, NC);
    } else {
    // router piece:"""
 ilv_edits=(('  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;\n','  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;\n  const bool ilv = FUSE && ep.fpr && ep.ilv && (nstt % 4) == 0 && nstt / 4 > P;\n  const int PER = ilv ? nstt / 4 : (1 << 30);\n  const int OFF = ilv ? (ep.ilv == 2 ? P : PER - 1) : 0;   // router stage slot inside each period\n'),(CUDA_shared3,'        const bool isr = ilv ? (st % PER == OFF) : (FUSE && st >= nst);\n        const int ps = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;\n        if (!isr) {\n          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);\n          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + ps) * wstride, WBY, full0 + 8 * slot);\n          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + ps) * UPS);\n'),('          const int kb = rq * 2048 + (st - nst) * 512;\n','          const int kb = rq * 2048 + (ilv ? st / PER : st - nst) * 512;\n'),('        if (FUSE && st >= nst) {   // router stages:','        if (ilv ? (st % PER == OFF) : (FUSE && st >= nst)) {   // router stages:'),('        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;\n','        const int psq = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;\n        const int kbeg = (gs0 + psq) * KST, kend = kbeg + KST;\n'),('        if ((st % NESC) != ew) {','        if ((psq % NESC) != ew) {'),('  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n','  float afq[32];\n#pragma unroll\n  for(int q=0;q<32;++q)afq[q]=0.f;\n  for (int st = 0; st < (ilv ? nstt : nst); ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    if constexpr(FUSE)if(ilv && st%PER==OFF){\n      const int rh=warp>>2,kq=warp&3,k=kq*128+lane*4;\n      const float*ws=reinterpret_cast<const float*>(gbase+slot*SST)+rh*4*512+k;\n      const float*xs=reinterpret_cast<const float*>(gbase+slot*SST+16384)+k;\n      float4 wx[4];\n#pragma unroll\n      for(int r=0;r<4;++r)wx[r]=*reinterpret_cast<const float4*>(ws+r*512);\n#pragma unroll\n      for(int t=0;t<8;++t)if(t<M){\n        const float4 x=*reinterpret_cast<const float4*>(xs+t*512);\n#pragma unroll\n        for(int r=0;r<4;++r){\n          float z=afq[r*8+t];\n          z=fmaf(x.x,wx[r].x,z);z=fmaf(x.y,wx[r].y,z);\n          z=fmaf(x.z,wx[r].z,z);z=fmaf(x.w,wx[r].w,z);\n          afq[r*8+t]=z;\n        }\n      }\n      __syncwarp();\n      if(lane==0)mbar_arrive(empty0+8*slot);\n      continue;\n    }\n'),('  if constexpr (FUSE) {\n    if (ep.fpr) {\n','  if constexpr (FUSE) {\n    if(ilv){\n#pragma unroll\n      for(int q=0;q<16;++q){\n        float send=(lane&16)?afq[q]:afq[q+16];\n        const float peer=__shfl_xor_sync(0xffffffffu,send,16);\n        afq[q]=((lane&16)?afq[q+16]:afq[q])+peer;\n      }\n#pragma unroll\n      for(int q=0;q<8;++q){\n        float send=(lane&8)?afq[q]:afq[q+8];\n        const float peer=__shfl_xor_sync(0xffffffffu,send,8);\n        afq[q]=((lane&8)?afq[q+8]:afq[q])+peer;\n      }\n#pragma unroll\n      for(int q=0;q<4;++q){\n        float send=(lane&4)?afq[q]:afq[q+4];\n        const float peer=__shfl_xor_sync(0xffffffffu,send,4);\n        afq[q]=((lane&4)?afq[q+4]:afq[q])+peer;\n      }\n#pragma unroll\n      for(int q=0;q<2;++q){\n        float send=(lane&2)?afq[q]:afq[q+2];\n        const float peer=__shfl_xor_sync(0xffffffffu,send,2);\n        afq[q]=((lane&2)?afq[q+2]:afq[q])+peer;\n      }\n#pragma unroll\n      for(int q=0;q<1;++q){\n        float send=(lane&1)?afq[q]:afq[q+1];\n        const float peer=__shfl_xor_sync(0xffffffffu,send,1);\n        afq[q]=((lane&1)?afq[q+1]:afq[q])+peer;\n      }\n      __shared__ float rqs[256];\n      rqs[warp*32+lane]=afq[0];\n      named_bar(1,NC);\n      if(tid<64){\n        const int r=tid>>3,t=tid&7,half=r>>2,o=tid&31;\n        const float*rp=rqs+half*128+o;\n        const float v=((rp[0]+rp[32])+rp[64])+rp[96];\n        if(t<M)__stcg(part+((size_t)rt*4+rq)*32*8+t*8+r,v);\n      }\n      if constexpr(COMP)mbar_wait(cbar,0);\n      named_bar(1,NC);\n    } else if (ep.fpr) {\n'))
 for old,new in(('        } else {   // router piece: global router stage rq * 4 + j of tile rt',fpr_stage),('  if constexpr (FUSE) {\n    // router piece:',fpr_cons),('    named_bar(1, NC);\n    __shared__ int s_rlast;','    named_bar(1, NC);\n    }\n    __shared__ int s_rlast;')):
  assert s.count(old)==1,old[:60]
  s=s.replace(old,new,1)
 for old,new in ilv_edits:
  assert s.count(old)==1,old[:70]
  s=s.replace(old,new,1)
 s=s.replace('wsr, outr, part, rcnt, pdl));','wsr, outr, part, rcnt, pdl, g_gle));',1)
 s=s.replace('wsr, outr, part, rcnt, 0);','wsr, outr, part, rcnt, 0, g_gle);',1)
 host= f'void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {{'
 assert s.count(host)==1
 disp= f'if (tokr == 8 && N == 8192 && K == 1024 && M <= 8) {{ launch_sk2<1, 8, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {NACC}, {CL}, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, 0, nullptr); return; }}'
 pcfg=next((c for c in bfp_SK2_CONFIGS if c[0]=='pooler'))
 flines=[]
 for tokr in(8,):
  _,pns=bfp__sk2_geom(pcfg,tokr)
  _,_,_,pR,pNT,pNWR,pWSK,pUPW,pNACC,pCL=pcfg
  flines.append(f'if (tokr == {tokr}) {{ launch_sk2<1, {tokr}, {pNT}, {pNWR}, {pWSK}, {pUPW}, {pns}, true, false, {pNACC}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}')
 s=s.replace('@@SK2_DISPATCH@@',disp).replace('@@SK2F_DISPATCH@@','\n  '.join(flines))
 s+=(
r"""
void gle_o(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
           at::Tensor s, at::Tensor a, at::Tensor b, at::Tensor a2, at::Tensor p, at::Tensor uv, at::Tensor part, at::Tensor uvf) {
  TORCH_CHECK(M >= 1 && M <= 8 && s.size(0) == M && uv.size(0) == 2 * M && uvf.size(0) == 2 * M && part.numel() >= 256 * M * 8, "gle_o: shapes");
"""
 + CU_reuse_shared_36
 + r"""  sk2(Ws, x, out, ptab, pmax, base4, M, 8192, 1024, 0, 8, 0, ptab);
}
void gle_pr(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
            int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, at::Tensor x32, at::Tensor w32, int64_t wpf) {
  // fused pooler (BF16 x rows) + FP32 router (FP32 x32 rows, FP32 weights w32) at M <= 8
  TORCH_CHECK(M >= 1 && M <= 8 && x.size(0) == M && x32.size(0) == M && x32.scalar_type() == at::kFloat &&
              w32.scalar_type() == at::kFloat && w32.size(0) == 256 && w32.size(1) == 8192, "gle_pr: shapes");
  g_gle = GleEpi{};
  g_gle.x32 = x32.data_ptr<float>(); g_gle.w32 = w32.data_ptr<float>(); g_gle.fpr = 1; g_gle.ilv = (int)wpf;
  sk2f(Ws, Wsr, x, out, outr, ptab, pmax, base4, part, rcnt, M, 8);
  g_gle = GleEpi{};
}
"""
)
 for old,new in _FIO_GLE_EDITS:
  assert s.count(old)==1,old[:70]
  s=s.replace(old,new,1)
 s+=_FIO_GLE_HOST.replace('@NT@',str(NT)).replace('@NWR@',str(NWR)).replace('@WSK@',str(WSK)).replace('@UPW@',str(UPW)).replace('@NSTAGE@',str(nstage)).replace('@NACC@',str(NACC)).replace('@CL@',str(CL))
 shared=bfp_CUDA_SRC.replace('@@MBAR@@',bfp_MBAR_HELPERS).replace('@@BODY@@','')
 return shared+bfp_MAP_SRC+s
def _gle_ext():
 global _GLE_EXT
 if _GLE_EXT is None:
  source=_gle_source()
  tag=_hashlib.md5(source.encode()).hexdigest()[:12]
  source=source.replace('sk2_kernel','sk2_kernel_gle'+tag).replace('launch_sk2','launch_sk2_gle'+tag).replace('void sk2(','void sk2_gle'+tag+'(').replace('  sk2(Ws,','  sk2_gle'+tag+'(Ws,').replace('void sk2f(','void sk2f_gle'+tag+'(').replace('  sk2f(Ws,','  sk2f_gle'+tag+'(Ws,')
  cpp='void gle_o(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, torch::Tensor s, torch::Tensor a, torch::Tensor b, torch::Tensor a2, torch::Tensor p, torch::Tensor uv, torch::Tensor part, torch::Tensor uvf);\nvoid gle_pr(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab, int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, torch::Tensor x32, torch::Tensor w32, int64_t wpf);\nvoid sk2_set_pdl(int64_t n);\nvoid gle_o_fin(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, torch::Tensor s, torch::Tensor a, torch::Tensor b, torch::Tensor a2, torch::Tensor p, torch::Tensor uv, torch::Tensor part, torch::Tensor uvf, torch::Tensor wsa, torch::Tensor wsl, torch::Tensor qkv, int64_t goff, torch::Tensor vsc, int64_t nc, torch::Tensor fsp, torch::Tensor fbt, int64_t nrec);\n'
  _GLE_EXT=load_inline('gle_o_'+tag,'#include <torch/extension.h>\n'+cpp,cuda_sources=source,functions=['gle_o','gle_pr','sk2_set_pdl','gle_o_fin'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],verbose=False)
 return _GLE_EXT
@triton.jit
def _gle_carry(PO,S,ALPHA,BETA,ALPHA2,t,cols,r1,ROWS1:tl.constexpr):
 p=tl.load(PO+t*8192+cols).to(tl.float32)
 s=tl.load(S+t*8192+cols)
 a=tl.load(ALPHA+cols)
 b=tl.load(BETA+cols)
 bn=(p*r1).to(tl.bfloat16).to(tl.float32)
 if ROWS1:
  ns=tl.fma(b,bn,a*s)
 else:
  ns=tl.where(cols<4096,tl.fma(a,s,b*bn),tl.fma(b,bn,a*s))
 return tl.load(ALPHA2+cols)*ns
@triton.jit
def _gle_route(POOLED,LOGITS,PART,T,BIAS,GPRE,IDS,WTS,XOUT,LS,LIDS,RT,PO,S,ALPHA,BETA,ALPHA2,S1,WSA,WSL,SBAR,MODE:tl.constexpr,PARTS:tl.constexpr,NCH:tl.constexpr,TT:tl.constexpr,ZWS:tl.constexpr,ZB:tl.constexpr,ZL:tl.constexpr,ZTAGB:tl.constexpr,ZTOTAL:tl.constexpr,PART_PUBLISHED:tl.constexpr=False):
 if not PART_PUBLISHED:
  _gdc_wait()
 t=tl.program_id(0)
 kind=tl.program_id(1)
 k8=tl.arange(0,8)
 cta=tl.arange(0,256)
 q=tl.sum(tl.load(PART+(cta[:,None]*T+t)*8+k8[None,:]),0)
 q0=tl.sum(tl.where(k8==0,q,0.0),0)
 q1=tl.sum(tl.where(k8==1,q,0.0),0)
 q2=tl.sum(tl.where(k8==2,q,0.0),0)
 q3=tl.sum(tl.where(k8==3,q,0.0),0)
 r1=tl.rsqrt(q0/8192.0+1e-08)
 r2=tl.rsqrt((q1+2.0*r1*q2+r1*r1*q3)/8192.0+1e-05)
 if kind>PARTS:
  cc=((kind-PARTS-1)*TT+t)*(8192//(NCH*TT))+tl.arange(0,8192//(NCH*TT))
  for tok in tl.static_range(TT):
   r1t=tl.rsqrt(tl.sum(tl.load(PART+(cta*TT+tok)*8),0)/8192.0+1e-08)
   tl.store(S1+tok*8192+cc,_gle_carry(PO,S,ALPHA,BETA,ALPHA2,tok,cc,r1t,TT==1))
  if ZWS:
   _gdc_wait() 
   zi=(kind-PARTS-1)*ZTAGB+tl.arange(0,ZTAGB)
   tl.store(SBAR+zi,tl.zeros([ZTAGB],dtype=tl.int32),zi<ZTOTAL)
   zo=(kind-PARTS-1)*ZB+tl.arange(0,ZB)
   tl.store(WSA+zo,tl.zeros([ZB],dtype=tl.float32))
   if kind==PARTS+1:
    tl.store(WSL+tl.arange(0,ZL),tl.zeros([ZL],dtype=tl.float32))
 elif kind<PARTS:
  c=tl.arange(0,4096)
  oc=kind*(4096//PARTS)+tl.arange(0,4096//PARTS)
  gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
  _gdc_wait()
  _gdc_launch()
  pooled=(tl.load(POOLED+t*4096+c).to(tl.float32)+tl.load(POOLED+(T+t)*4096+c).to(tl.float32)*r1)*r2
  inv=tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-05)
  if PARTS==1:
   vals=pooled
  else:
   vals=(tl.load(POOLED+t*4096+oc).to(tl.float32)+tl.load(POOLED+(T+t)*4096+oc).to(tl.float32)*r1)*r2
  tl.store(XOUT+t*4096+oc,(vals*inv*gpre).to(tl.bfloat16))
 else:
  e=tl.arange(0,256)
  bias=tl.load(BIAS+e)
  ls=tl.load(LS)
  q4=tl.sum(tl.where(k8==4,q,0.0),0)
  q5=tl.sum(tl.where(k8==5,q,0.0),0)
  q6=tl.sum(tl.where(k8==6,q,0.0),0)
  tail=q4+2.0*r1*q5+r1*r1*q6
  _gdc_wait()
  _gdc_launch()
  tl.store(RT+t,r1)
  tl.store(RT+T+t,tail)
  logit=(tl.load(LOGITS+t*256+e)+tl.load(LOGITS+(T+t)*256+e)*r1)*r2
  sc=tl.sigmoid(logit*0.1767766952966369)
  sel=sc+bias
  if MODE!=2:
   bits=sel.to(tl.uint32,bitcast=True)
   ordered=tl.where(bits&2147483648!=0,~bits,bits^2147483648).to(tl.uint32)
   packed=ordered.to(tl.uint64)<<32|(255-e).to(tl.uint64)
   if MODE==0:
    picked=tl.topk(packed,8)
   else:
    sorted_values=tl.sort(packed,descending=True)
    picked=tl.gather(sorted_values,k8,0)
   ids=(255-(picked&255)).to(tl.int32)
   wv=tl.gather(sc,ids,0)
  else:
   ids=tl.zeros([8],dtype=tl.int32)
   wv=tl.zeros([8],dtype=tl.float32)
   for k in tl.static_range(8):
    idx=tl.argmax(sel,0)
    val=tl.sum(tl.where(e==idx,sc,0.0),0)
    ids=tl.where(k8==k,idx,ids)
    wv=tl.where(k8==k,val,wv)
    sel=tl.where(e==idx,float('-inf'),sel)
  wv=wv/(tl.sum(wv,0)+1e-15)
  tl.store(IDS+t*8+k8,ids)
  lid=(ids-ls+256)%256
  tl.store(LIDS+t*8+k8,tl.where(lid<32,lid,-1))
  tl.store(WTS+t*8+k8,wv)
def _gle_frt(xb,x32,state):
 bst=state['bfp']
 m=xb.shape[0]
 dev=xb.device
 if 'fused_part' not in bst:
  bst['fused_part']=torch.empty(32*4*32*8,dtype=torch.float32,device=dev)
  bst['fused_cnt']=torch.zeros(32,dtype=torch.int32,device=dev)
 pci,pstream,ptab_,ppmax,pb4,_=bst['sk2']['pooler']
 pooled=torch.empty((m,4096),device=dev,dtype=torch.bfloat16)
 logits=torch.empty((m,256),device=dev,dtype=torch.float32)
 _bfp_pdl(m,'pool')
 ext=_gle_ext()
 ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.gle_pr(pstream,bst['sk2']['router'][1],xb,pooled,logits,ptab_,ppmax,pb4,bst['fused_part'],bst['fused_cnt'],m,x32,state['router_fp32'],int(GLE_ILV))
 return(pooled,logits)
_gle_prior_pool_router_fp32=_pool_router_fp32
def _pool_router_fp32(h,hr,T,state,ppick):
 if GLE_FRT and T<=8 and(hr is not None)and(ppick in('bfp','bfpf'))and(state.get('bfp')is not None)and(state.get('router_fp32')is not None)and hr.is_contiguous()and h.is_contiguous():
  return(_gle_frt(h,hr,state),-1)
 return _gle_prior_pool_router_fp32(h,hr,T,state,ppick)
def _gle_o_choice(state,T):
 bst=state.get('bfp')
 if bst is None or not bst.get('sm90'):
  return False
 ch=bst.get('choice',{}).get(('o',T))or bfp__nearby_choice('o',T,bst)or bfp__static_choice('o',T,bst)
 return ch[0]=='sk2' and bfp__sk2_name('o',T)==bfp_SK2_PICK['o',8]
def _gle_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 g=state['graft']
 bst=state['bfp']
 ci,stream,tab,pmax,b4,n_rows=bst['sk2'][bfp__sk2_name('o',T)]
 P=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 uv=torch.empty((2*T,HIDDEN),device=dev,dtype=torch.bfloat16)
 uvf=torch.empty((2*T,HIDDEN),**f32)
 part=torch.empty((256*T*8,),**f32)
 rt=torch.empty((2,T),**f32)
 nch=GLE_RC.get(T,GLE_RC.get(str(T),0))
 s1=torch.empty((T,HIDDEN),**f32)
 _bfp_pdl(T,'o')
 ext=_gle_ext()
 ext.sk2_set_pdl(bfp_SK2_PDL)
 fio=_FIO_CUR[0]
 _FIO_CUR[0]=None
 if fio is not None:
  ext.gle_o_fin(stream,o_in,P,tab,pmax,b4,T,data['stream'],g['alpha1'],g['beta1'],g['alpha2'],state['g_preffn'],uv,part,uvf,fio['wsa'],fio['wsl'],fio['qkv'],fio['goff'],fio['vs'],fio['nc'],fio['fsp'],fio['fbt'],fio['nrec'])
 else:
  ext.gle_o(stream,o_in,P,tab,pmax,b4,T,data['stream'],g['alpha1'],g['beta1'],g['alpha2'],state['g_preffn'],uv,part,uvf)
 if GLE_FRT:
  entry=state.get('codex_e3m2')
  if entry is not None and entry.get('high_ok',False) and T==1 and data.get('config',{}).get('window',0)>0:
   pooled,logits=_codex_e3_run(uv,uvf,dict(entry,rs=3))
  else:
   pooled,logits=_gle_frt(uv,uvf,state)
 else:
  pooled=_bfp_gemm(state,'pool',uv,2*T,D_EXPERT,HIDDEN)
  logits=_router_fp32_gemv(uvf,state)
 if GLE_CAPTURE is not None:
  GLE_CAPTURE.update(logits=logits,pooled=pooled,part=part,P=P)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 _graft_al(pooled,logits,xm,ids,wts,lids,part,rt)
 _part_entry=state.get('codex_e3m2')
 _part_published=bool(GLE_FRT and T==1 and _part_entry is not None and _part_entry.get('ext') is _CODEX_E3_BUILD.get('ext'))
 _gle_route[T,SL_TILE_CONFIG[T][1]+1+nch](pooled,logits,part,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,rt,P,data['stream'],g['alpha1'],g['beta1'],g['alpha2'],s1,fio['wsa']if fio is not None else s1,fio['wsl']if fio is not None else s1,fio['fbt']if fio is not None else s1,MODE=SL_ROUTE_CONFIG[T][1],PARTS=SL_TILE_CONFIG[T][1],NCH=nch,TT=T,ZWS=fio is not None,ZB=fio['nc']*1024//nch if fio is not None else 1,ZL=16*fio['nc']if fio is not None else 1,ZTAGB=triton.next_power_of_2((16*(fio['nrec']+1)+nch-1)//nch)if fio is not None else 1,ZTOTAL=16*(fio['nrec']+1)if fio is not None else 1,PART_PUBLISHED=_part_published,num_warps=SL_TILE_CONFIG[T][0],launch_pdl=True)
 m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 mx=state['codex_t1_w2_fp32']if T==1 and data.get('config',{}).get('window',0)>0 and 'codex_t1_w2_fp32'in state else _moe(T,state)
 if MOE_HAS_PDL:
  mx.okc_set_pdl(1 if _pdl(T)else 0)
 for m0 in range(0,T,_MA_MMAX):
  m1=min(T,m0+_MA_MMAX)
  mx.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 U,S=dense(m,state['unpool_slice'],T,state,'un')
 if S!=1 or U.dtype!=torch.bfloat16:
  raise RuntimeError('gle: BF16 sliced unpooler expected')
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 nw,bc=SL_CLUSTER_CONFIG[T]
 _sl_cluster_finish[T,8192//bc](U,T,s1,rt[1],g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
 return(out,s2,ids)
_gle_prior_after=_after_attention
def _after_attention(data,state,o_in,gate,T):
 if GLE_T.get(T,GLE_T.get(str(T),False))and GLE_RC.get(T,0)>0 and(gate is None)and _pdl(T)and('graft' in state)and state.get('compose_graft_enabled',{}).get(T,True)and(T in SL_TILE_CONFIG)and(T in SL_CLUSTER_CONFIG):
  mmp=state.get('mm_pick',{})
  ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
  opick=mmp.get((T,'o'),mmp.get((_bucket(T),'o'),False))
  moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
  gw=state.get('g_preffn')
  if ppick in('bfp','bfpf')and opick=='bfp' and(moe=='agent')and(state.get('bfp')is not None)and(state.get('router_fp32')is not None)and(state.get('router_fp32_ext')is not None)and(gw is not None)and(gw.dtype==torch.bfloat16)and(gw.numel()==HIDDEN)and gw.is_contiguous()and _gle_o_choice(state,T):
   return _gle_after_attention(data,state,o_in,gate,T)
 return _gle_prior_after(data,state,o_in,gate,T)
_gle_prior_prepare=prepare
def prepare(weights):
 _gle_ext()
 return _gle_prior_prepare(weights)
GLE_B1X=True
_GLE_W_CUR=None
def _gle_b1x_source():
 return r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
namespace cg=cooperative_groups;
using BF=__nv_bfloat16;
using TV=tvm::ffi::TensorView;
struct GlueArgs{
  const BF*branch,*post,*pre;
  const float*part,*stream,*alpha,*beta;
  BF*out;
  float*next,*router;
  int rows;
  const float*alpha2;
  float*tail;
};
__device__ __forceinline__ float ga(float x,float y){
  float z;asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y));return z;
}
__device__ __forceinline__ float gm(float x,float y){
  float z;asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y));return z;
}
__device__ __forceinline__ float gf(float x,float y,float a){
  float z;asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a));return z;
}
__device__ __forceinline__ float gb(float x){
  BF z=__float2bfloat16_rn(x);return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x,float eps){
  float z=gf(x,0.0001220703125f,eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z));return z;
}
template<int V>__device__ __forceinline__ void glf(const float*p,float*x){
  {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
      :"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
  }
}
template<int V>__device__ __forceinline__ void glb(const BF*p,float*x){
  unsigned u[V/2];
  {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
  }
  #pragma unroll
  for(int j=0;j<V/2;j++){
    x[2*j]=__uint_as_float(u[j]<<16);
    x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
  }
}
template<int V>__device__ __forceinline__ void gsf(float*p,const float*x){
  {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
      ::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
  }
}
template<int V>__device__ __forceinline__ void gsb(BF*p,const float*x){
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++){
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
  }
  {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
  }
}
template<int N>__device__ __forceinline__ float local_squares(const float(&x)[N]){
  float q[N/2];
  #pragma unroll
  for(int j=0;j<N/2;j++)q[j]=gf(x[2*j],x[2*j],gm(x[2*j+1],x[2*j+1]));
  #pragma unroll
  for(int width=N/2;width>1;width/=2){
    #pragma unroll
    for(int j=0;j<width/2;j++)q[j]=ga(q[2*j],q[2*j+1]);
  }
  return q[0];
}
__device__ __forceinline__ float butterfly(float x,int first){
  #pragma unroll
  for(int d=first;d;d>>=1)x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares_pair(const float(&x)[N],const float(&y)[N],
    float*sm,float*smy,cg::cluster_group cluster,int rank,float&tail){
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  float sx=butterfly(local_squares(x),16);
  float sy=butterfly(local_squares(y),16);
  if(lane==0&&warp<warps_per_cta){
    #pragma unroll
    for(int dst=0;dst<8;dst++){
      volatile float*px=cluster.map_shared_rank(sm,dst);
      volatile float*py=cluster.map_shared_rank(smy,dst);
      px[rank*warps_per_cta+warp]=sx;
      py[rank*warps_per_cta+warp]=sy;
    }
  }
  cluster.sync();
  tail=butterfly(smy[lane&(NW-1)],NW/2);
  return butterfly(sm[lane&(NW-1)],NW/2);
}
template<int NW>
__device__ __forceinline__ void cluster_squares_7(float(&q)[8],float*sm,cg::cluster_group cluster,int rank){
  int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  #pragma unroll
  for(int i=0;i<7;i++)if(i!=1&&i!=4)q[i]=butterfly(q[i],16);
  if(lane<8&&warp<NW/8){
    float4*p=(float4*)cluster.map_shared_rank(sm+(rank*(NW/8)+warp)*8,lane);
    p[0]=make_float4(q[0],q[1],q[2],q[3]);
    p[1]=make_float4(q[4],q[5],q[6],0.f);
  }
  cluster.sync();
  #pragma unroll
  for(int i=0;i<7;i++)q[i]=butterfly(sm[(lane&(NW-1))*8+i],NW/2);
}
template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
__global__ __launch_bounds__(128,8)void glue_cluster_boundary(GlueArgs a){
  constexpr int logical_threads=NW*32;
  constexpr int per_cta=logical_threads/8;
  constexpr int N=8192/logical_threads;
  constexpr int repeats=N/V;
  cg::cluster_group cluster=cg::this_cluster();
  int rank=cluster.block_rank(),tid=threadIdx.x;
  int logical=rank*per_cta+(tid%per_cta);
  int row=blockIdx.x/8;
  bool active=tid<per_cta;
  float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N],nsx[N];
  __shared__ float partials[4][NW];
  #pragma unroll
  for(int r=0;r<repeats;r++){
    int col=logical*V+r*logical_threads*V;
    glf<V>(a.stream+row*8192+col,s+r*V);
    glf<V>(a.alpha+col,alpha+r*V);
    glf<V>(a.beta+col,beta+r*V);
    glf<V>(a.alpha2+col,a2+r*V);
    glb<V>(a.pre+col,pre+r*V);
    if constexpr(POST||ROUTER)glb<V>(a.post+col,post+r*V);
    {}
  }
  float q7[8]={};
  __shared__ __align__(16)float x7[ROUTER?NW*8:4];
  cluster.sync();
  {
    #pragma unroll
    for(int r=0;r<repeats;r++){
      int col=logical*V+r*logical_threads*V;
      #pragma unroll
      for(int j=0;j<V;j++){
        int k=r*V+j;
        s[k]=gm(alpha[k],s[k]);
        const float xa=(col+j>=1024)?gm(a2[k],s[k]):0.f;
        q7[1]=gf(s[k],s[k],q7[1]);
        q7[4]=gf(xa,xa,q7[4]);
      }
    }
    q7[1]=butterfly(q7[1],16);
    q7[4]=butterfly(q7[4],16);
  }
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;":::"memory");
  #pragma unroll
  for(int r=0;r<repeats;r++){
    int col=logical*V+r*logical_threads*V;
    {
      glb<V>(a.branch+row*8192+col,b+r*V);
    }
    {}
  }
  float r1;
  {
    #pragma unroll
    for(int r=0;r<repeats;r++){
      int col=logical*V+r*logical_threads*V;
      #pragma unroll
      for(int j=0;j<V;j++){
        int k=r*V+j;
        float ub=gm(beta[k],b[k]),xb=(col+j>=1024)?gm(a2[k],ub):0.f;
        q7[2]=gf(s[k],ub,q7[2]);
        q7[3]=gf(ub,ub,q7[3]);
        const float xa=(col+j>=1024)?gm(a2[k],s[k]):0.f;
        q7[5]=gf(xa,xb,q7[5]);
        q7[6]=gf(xb,xb,q7[6]);
      }
    }
    q7[0]=local_squares(b);
    cluster_squares_7<NW>(q7,x7,cluster,rank);
    r1=gr(q7[0],1.e-8f);
  }
  #pragma unroll
  for(int r=0;r<repeats;r++){
    int col=logical*V+r*logical_threads*V;
    if(!SLICED||col<1024){
      #pragma unroll
      for(int j=0;j<V;j++){
        int k=r*V+j;
        float bn=ROUTER?gm(b[k],r1):gb(gm(b[k],r1));
        {
          ns[k]=gf(beta[k],bn,s[k]);
          nsx[k]=ns[k];
        }
      }
    }
  }
  #pragma unroll
  for(int r=0;r<repeats;r++){
    int col=logical*V+r*logical_threads*V;
    #pragma unroll
    for(int j=0;j<V;j++){
      int k=r*V+j;
      carry[k]=gm(a2[k],ns[k]);
      masked[k]=(col+j>=1024)?carry[k]:0.f;
    }
  }
  float tail;
  float r2,r2x=0.f;
  {
    const float nsum=gf(r1,gf(r1,q7[3],ga(q7[2],q7[2])),q7[1]);
    const float tsum=gf(r1,gf(r1,q7[6],ga(q7[5],q7[5])),q7[4]);
    const float nscale=ga(q7[1],gm(gm(r1,r1),q7[3]));
    const float tscale=ga(q7[4],gm(gm(r1,r1),q7[6]));
    // Lane zero has the same reduction order in every warp and cluster rank.
    // Broadcast its decision so a cancellation fallback cannot split a cluster barrier.
    const int stable=__shfl_sync(0xffffffffu,int(nsum>0.001f*nscale && tsum>0.001f*tscale),0);
    if(stable){r2=gr(nsum,1.e-5f);tail=tsum;}
    else {r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);}
    r2x=r2;
  }
  if(rank==0&&tid==0)a.tail[row]=tail;
  #pragma unroll
  for(int r=0;r<repeats;r++){
    int col=logical*V+r*logical_threads*V;
    float h[V];
    #pragma unroll
    for(int j=0;j<V;j++)h[j]=gm(gm(ns[r*V+j],r2),pre[r*V+j]);
    if(active){
      gsb<V>(a.out+row*8192+col,h);
      gsf<V>(a.next+row*8192+col,carry+r*V);
      {
        float hx[V];
        #pragma unroll
        for(int j=0;j<V;j++)hx[j]=gm(gm(nsx[r*V+j],r2x),ga(1.f,post[r*V+j]));
        gsf<V>(a.router+row*8192+col,hx);
      }
    }
  }
}
template<typename F>void glue_launch(GlueArgs a,F fn,cudaStream_t stream){
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim={8,1,1};
  attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=2;
  auto e=cudaLaunchKernelEx(&cfg,fn,a);
  if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router,TV w){
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)w.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0),(const float*)alpha2.data_ptr(),(float*)tail.data_ptr()};
  if(a.rows<1||a.rows>16)throw std::runtime_error("graft b1: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(write_router){
    if(a.rows>1)glue_launch(a,glue_cluster_boundary<4,32,false,false,true,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,true,false>,s);
  }else{throw std::runtime_error("router boundary requires write_router");}
}
"""
@_lru_cache(None)
def _gle_b1x_module():
 from tvm_ffi.cpp import load_inline as _tvm_load_inline
 src=_gle_b1x_source()
 return _tvm_load_inline(name='gle_b1x_'+_hashlib.md5(src.encode()).hexdigest()[:12],cuda_sources=src,functions=['b1'],extra_cuda_cflags=['-O3','-std=c++17','--use_fast_math'])
class _GleB1x:
 def __init__(self,base):
  self.base=base
 def b1(self,branch,stream,pre,alpha,beta,out,nxt,alpha2,tail,router,write_router):
  if write_router and GLE_B1X and(_GLE_W_CUR is not None):
   return _gle_b1x_module().b1(branch,stream,pre,alpha,beta,out,nxt,alpha2,tail,router,True,_GLE_W_CUR)
  return self.base.b1(branch,stream,pre,alpha,beta,out,nxt,alpha2,tail,router,write_router)
_gle_b1x_prior_module=_sl_cluster_module
def _sl_cluster_module():
 return _GleB1x(_gle_b1x_prior_module())
_gle_b1x_prior_after=_after_attention
def _after_attention(data,state,o_in,gate,T):
 global _GLE_W_CUR
 gw=state.get('g_preffn')
 _GLE_W_CUR=gw if gw is not None and gw.dtype==torch.bfloat16 and(gw.numel()==HIDDEN)and gw.is_contiguous()else None
 return _gle_b1x_prior_after(data,state,o_in,gate,T)
_gle_b1x_prior_prepare=prepare
def prepare(weights):
 _gle_b1x_module()
 return _gle_b1x_prior_prepare(weights)
_pin_parent_prepare=prepare
def prepare(weights):
 st=_pin_parent_prepare(weights)
 cge=st.setdefault('compose_graft_enabled',{})
 for T in(1,8):
  cge[T]=True
 return st
def _make_chen():
 import torch,time,hashlib
 from torch.utils.cpp_extension import load_inline
 _T0=time.time()
 _EYE={}
 _rqmod=[None,None]
 _rqthr=[]
 RQMS={}
 RQFLAGS=['-gencode=arch=compute_90a,code=sm_90a','-O3','-DNDEBUG','--expt-relaxed-constexpr']
 _OS=((0,4,8,12,16,20,24,28),(0,8,16,24,4,12,20,28))
 _SS=((3,11,19,27,7,15,23,31),(7,15,23,31,11,19,27,3))
 RQV=[('t32s6hzwP1EKfixed', 32, 6, 1, 0, 0, 0, 680788067), ('p1s6hzwPG8P64fixed', 128, 6, 1, 0, 0, 0, 1519657155)]
 RQPROD=[v[0]for v in RQV]
 RQI={v[0]:i for i,v in enumerate(RQV)}
 RQCU=(
r"""#include<torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<cuda.h>
#include<cuda_bf16.h>
#include<stdint.h>
#include<type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
const uint8_t*W;
const uint32_t*esc;
const uint32_t*esc2;
int ecap;
__nv_bfloat16*out;
int*cnt;
unsigned long long*prof;
uint32_t*sink;
int m,N,K,KC,NB,walias,ncnt;
uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b,uint32_t ph) {
asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b),"r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b,uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b),"r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst),"l"(src),"r"(bytes),"r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst,const RqTmap*tm,int k0,int r0,uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
:: "r"(dst),"l"((unsigned long long)tm),"r"(k0),"r"(r0),"r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst,const RqTmap*tm,int k0,int r0,uint32_t bar,uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
:: "r"(dst),"l"((unsigned long long)tm),"r"(k0),"r"(r0),"r"(bar),"l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a,uint32_t b,uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a),"r"(b),"r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t Tb,uint32_t*a) {
const uint32_t hl=(C&0x87878787u)+Tb,hh=(__funnelshift_r(C,C,4)&0x87878787u)+Tb;
a[0]=rq_prmt(L0,hl,0x5140); a[1]=rq_prmt(L0,hl,0x7362); a[2]=rq_prmt(L1,hh,0x5140); a[3]=rq_prmt(L1,hh,0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4&q0,const uint4&q1,const uint4&q2,uint32_t Tb,uint32_t*A) {
rq_dec(q0.x,q0.y,q2.x,Tb,A); rq_dec(q0.z,q0.w,q2.y,Tb,A+4);
rq_dec(q1.x,q1.y,q2.z,Tb,A+8); rq_dec(q1.z,q1.w,q2.w,Tb,A+12);
}
__device__ __forceinline__ void rq_unit_ilp(const uint4&q0,const uint4&q1,const uint4&q2,uint32_t Tb,uint32_t*A) {
const uint32_t hl0=(q2.x&0x87878787u)+Tb,hh0=(__funnelshift_r(q2.x,q2.x,4)&0x87878787u)+Tb;
const uint32_t hl1=(q2.y&0x87878787u)+Tb,hh1=(__funnelshift_r(q2.y,q2.y,4)&0x87878787u)+Tb;
const uint32_t hl2=(q2.z&0x87878787u)+Tb,hh2=(__funnelshift_r(q2.z,q2.z,4)&0x87878787u)+Tb;
const uint32_t hl3=(q2.w&0x87878787u)+Tb,hh3=(__funnelshift_r(q2.w,q2.w,4)&0x87878787u)+Tb;
A[0]=rq_prmt(q0.x,hl0,0x5140); A[1]=rq_prmt(q0.x,hl0,0x7362);
A[2]=rq_prmt(q0.y,hh0,0x5140); A[3]=rq_prmt(q0.y,hh0,0x7362);
A[4]=rq_prmt(q0.z,hl1,0x5140); A[5]=rq_prmt(q0.z,hl1,0x7362);
A[6]=rq_prmt(q0.w,hh1,0x5140); A[7]=rq_prmt(q0.w,hh1,0x7362);
A[8]=rq_prmt(q1.x,hl2,0x5140); A[9]=rq_prmt(q1.x,hl2,0x7362);
A[10]=rq_prmt(q1.y,hh2,0x5140); A[11]=rq_prmt(q1.y,hh2,0x7362);
A[12]=rq_prmt(q1.z,hl3,0x5140); A[13]=rq_prmt(q1.z,hl3,0x7362);
A[14]=rq_prmt(q1.w,hh3,0x5140); A[15]=rq_prmt(q1.w,hh3,0x7362);
}
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16],uint32_t w) {
if (w&0x8000u) {
const int r=(int)((w>>8)&15);
const uint32_t xr=(w&0x7fu)<<(8+((w>>7)&1)*16);
#pragma unroll
for (int i=0; i<16; i++) if (i==r) A[i] ^= xr;
}
}
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16],int seq,uint32_t&nx,uint32_t&nxs,int&ei,uint32_t&ec,const uint32_t*el,int lane) {
#pragma unroll
for (int it=0; it<2; it++) {
if (nxs==(uint32_t)seq) {
const int r=(int)((nx>>8)&15);
const uint32_t xr=(nx&0x7fu)<<(8+((nx>>7)&1)*16);
const bool me=lane==(int)((nx>>12)&31);
#pragma unroll
for (int i=0; i<16; i++) if (me&&i==r) A[i] ^= xr;
++ei;
if ((ei&31)==0) ec=__ldg(el+ei+lane);
nx=__shfl_sync(0xffffffffu,ec,ei&31);
nxs=nx>>17;
}
}
}
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16],int seq,uint32_t&nx,uint32_t&nxs,int&ei,uint32_t&ec,const uint32_t*el,int lane) {
while (nxs==(uint32_t)seq) {
if (lane==(int)((nx>>12)&31)) {
""" +
CUDA_TPL_22 +
r"""}
++ei;
if ((ei&31)==0) ec=__ldg(el+ei+lane);
nx=__shfl_sync(0xffffffffu,ec,ei&31);
nxs=nx>>17;
}
}
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16],int seq,uint32_t&nx,uint32_t&nxs,int&ei,uint32_t&ec,const uint32_t*el,int lane) {
while (nxs==(uint32_t)seq) {
uint32_t nxn=__shfl_sync(0xffffffffu,ec,(ei+1)&31);
if (lane==(int)((nx>>12)&31)) {
""" +
CUDA_TPL_22 +
r"""}
++ei;
if ((ei&31)==0) { ec=__ldg(el+ei+lane); nxn=__shfl_sync(0xffffffffu,ec,0); }
nx=nxn;
nxs=nx>>17;
}
}
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16],uint32_t nx) {
const uint32_t xr=(nx&0x7fu)<<(8+((nx>>7)&1)*16),r=(nx>>8)&15;
asm volatile(
"{\n\t.reg .pred p;\n\t"
"setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
"setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
"setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
"setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
"setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
"setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
"setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
"setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
"setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
"setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
"setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
"setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
"setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
"setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
"setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
"setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
: "+r"(A[0]),"+r"(A[1]),"+r"(A[2]),"+r"(A[3]),"+r"(A[4]),"+r"(A[5]),"+r"(A[6]),"+r"(A[7]),
"+r"(A[8]),"+r"(A[9]),"+r"(A[10]),"+r"(A[11]),"+r"(A[12]),"+r"(A[13]),"+r"(A[14]),"+r"(A[15])
: "r"(r),"r"(xr));
}
template<int CAP>
__device__ __forceinline__ void rq_adv(uint4&E,uint4&T,uint32_t&hs) {
E.x=E.y;E.y=E.z;E.z=E.w;
if constexpr(CAP==8){E.w=T.x;T.x=T.y;T.y=T.z;T.z=T.w;T.w=~0u;}else E.w=~0u;
hs=E.x>>17;
}
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16],uint32_t nx) {
""" +
CUDA_TPL_22 +
r"""}
template<int CAP> __device__ __forceinline__ void rq_fixc(uint32_t (&A)[16],int seq,uint4&E,uint4&T,uint32_t&hs) {
while (hs==(uint32_t)seq) { rq_xor16(A,E.x); rq_adv<CAP>(E,T,hs); }
}
template<int CAP> __device__ __forceinline__ void rq_fixv(uint32_t (&A)[16],int seq,uint4&E,uint4&T,uint32_t&hs) {
while (__any_sync(0xffffffffu,hs==(uint32_t)seq)) {
if (hs==(uint32_t)seq) { rq_xor16s(A,E.x); rq_adv<CAP>(E,T,hs); }
}
}
template<int CAP> __device__ __forceinline__ void rq_fixw(uint32_t (&A)[16],int seq,uint4&E,uint4&T,uint32_t&hs) {
while (__any_sync(0xffffffffu,hs==(uint32_t)seq)) {
if (hs==(uint32_t)seq) { rq_xor16(A,E.x); rq_adv<CAP>(E,T,hs); }
}
}
__device__ __forceinline__ void rq_hi8(const uint4&q0,const uint4&q1,const uint4&q2,uint32_t Tb,uint32_t*H) {
H[0]=(q2.x&0x87878787u)+Tb; H[1]=(__funnelshift_r(q2.x,q2.x,4)&0x87878787u)+Tb;
H[2]=(q2.y&0x87878787u)+Tb; H[3]=(__funnelshift_r(q2.y,q2.y,4)&0x87878787u)+Tb;
H[4]=(q2.z&0x87878787u)+Tb; H[5]=(__funnelshift_r(q2.z,q2.z,4)&0x87878787u)+Tb;
H[6]=(q2.w&0x87878787u)+Tb; H[7]=(__funnelshift_r(q2.w,q2.w,4)&0x87878787u)+Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4&q0,const uint4&q1,const uint32_t*H,uint32_t*A) {
A[0]=rq_prmt(q0.x,H[0],0x5140); A[1]=rq_prmt(q0.x,H[0],0x7362);
A[2]=rq_prmt(q0.y,H[1],0x5140); A[3]=rq_prmt(q0.y,H[1],0x7362);
A[4]=rq_prmt(q0.z,H[2],0x5140); A[5]=rq_prmt(q0.z,H[2],0x7362);
A[6]=rq_prmt(q0.w,H[3],0x5140); A[7]=rq_prmt(q0.w,H[3],0x7362);
A[8]=rq_prmt(q1.x,H[4],0x5140); A[9]=rq_prmt(q1.x,H[4],0x7362);
A[10]=rq_prmt(q1.y,H[5],0x5140); A[11]=rq_prmt(q1.y,H[5],0x7362);
A[12]=rq_prmt(q1.z,H[6],0x5140); A[13]=rq_prmt(q1.z,H[6],0x7362);
A[14]=rq_prmt(q1.w,H[7],0x5140); A[15]=rq_prmt(q1.w,H[7],0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t*H,uint32_t nx) {
const uint32_t r=(nx>>8)&15u;
const uint32_t xr=(nx&0x7fu)<<(16*(r&1u)+8*((nx>>7)&1u));
const uint32_t ri=r>>1;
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
: "+r"(H[0]),"+r"(H[1]),"+r"(H[2]),"+r"(H[3]),"+r"(H[4]),"+r"(H[5]),"+r"(H[6]),"+r"(H[7])
: "r"(ri),"r"(xr));
}
template<int CAP> __device__ __forceinline__ void rq_fixp8(uint32_t*H,int seq,uint4&E,uint4&T,uint32_t&hs) {
while (__any_sync(0xffffffffu,hs==(uint32_t)seq)) {
if (hs==(uint32_t)seq) { rq_xor8(H,E.x); rq_adv<CAP>(E,T,hs); }
}
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
return (uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
template<int ND>__device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
for (int i=0; i<ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
for (int i=0; i<16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo,float hi) {
uint32_t d;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi),"f"(lo));
return d;
}
template<int NT>__device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2],const uint32_t*a,uint64_t desc,int scd);
template<int NT>__device__ __forceinline__ void rq_wgss(float (&D)[NT / 2],uint64_t da,uint64_t db,int scd);
@@WGMMA@@
template<int NT,int ST,int GS,int PRB,int WM,int INS,int FL,int MS>
struct RqC {
static_assert(PRB==0&&INS==0&&(FL&(32768|256))==0,"RQ production variants only");
static constexpr int XB=NT*128,WB=(FL&16) ? 6144 : 12288,ND=NT / 2;
static constexpr int XBS=MS*XB,WBS=MS*WB;
static constexpr int PTW=68;
static constexpr int SMEM=1024+ST*(XBS+WBS)+24*ST+16+((FL&32768) ? ST*8*PTW*4 : 0);
};
template<int NT,int ST,int GS,int PRB,int WM,int INS,int FL,int MS>
__global__ void __launch_bounds__((FL&1024) ? 256 : 384,(FL&3072) ? 2 : 1) rq(const RqP pin,const __grid_constant__ RqTmap tx,const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
RqP p=pin;
if constexpr(FL&536870912) {
 p.m=NT; p.N=ST==5 ? 4096 : 2304; p.K=8192; p.KC=128; p.NB=ST==5 ? 32 : 18; p.walias=0;
}
if constexpr(FL&1073741824) {
 p.m=128; p.N=8192; p.K=4096; p.KC=64; p.NB=64; p.walias=0;
}
using C=RqC<NT,ST,GS,PRB,WM,INS,FL,MS>;
constexpr int XB=C::XB,WB=C::WB,ND=C::ND,XBS=C::XBS,WBS=C::WBS;
constexpr bool HINT=FL&1,ZI=(FL&2)&&PRB==0;
constexpr bool MRG=(FL&64)!=0;
constexpr bool RLAX=(FL&128)!=0;
constexpr bool NOE=(FL&512)!=0;
constexpr bool FX2=(FL&16384)!=0;
constexpr bool WK=(FL&32768)!=0;
constexpr bool DILP=(FL&4096)!=0;
constexpr bool WPF=(FL&8192)!=0;
static_assert(!WK||(PRB==0&&MS==1),"WK: full kernel, MS == 1");
constexpr bool RES=PRB==8||PRB==10;
constexpr bool XON=PRB!=1&&PRB!=5&&PRB!=7&&!RES;
constexpr bool WON=PRB!=7&&!RES;
constexpr bool SELF=PRB==5||PRB==6;
constexpr bool HALF=(FL&16)!=0;
static_assert(!(FL&65536)||(NT==128&&GS==MS&&(ST>=5&&ST<=8)&&PRB==0&&WM<=1&&INS==0&&(FL==65538||FL==65539||FL==65570||FL==65571))
||(NT==256&&GS==MS&&ST==5&&PRB==0&&WM==1&&INS==0&&FL==65603),"EH backport approved M128/ST5-8/selfzero full-output variants only");
constexpr int NW=HALF ? 4 : 8,CW=HALF ? 64 : 128;
constexpr bool H2=(FL&1024)!=0,F2=(FL&2048)!=0;
static_assert(!H2||HALF,"H2 needs HALF (64 W rows, one math warpgroup)");
constexpr int PW=H2 ? 4 : 8;
constexpr int MREG=H2 ? 128 : (F2 ? 96 : 232);
constexpr bool EARLY=(FL&32)!=0&&PRB==0;
constexpr bool ORDER=(FL&134217728)!=0;
constexpr int OUTPAD=(FL&268435456)!=0 ? 64 : 0;
static_assert(!ORDER||MS==1,"K-major payload requires one K chunk");
static_assert(MS==1||(GS==MS&&!HALF),"MS > 1: GS == MS and no HALF");
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem),sbase=(sraw+1023u)&~1023u;
const uint32_t xring=sbase,wring=sbase+ST*XBS,bars=wring+ST*WBS;
const uint32_t full=bars,wempty=bars+8*ST,xempty=bars+16*ST,zflag=bars+24*ST;
const uint32_t ptab=bars+24*ST+16;
uint32_t*const ptabp=(uint32_t*)(smem+(sbase-sraw)+ptab);
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int nb=HALF ? (int)(blockIdx.x>>1) : (int)blockIdx.x,hh=HALF ? (int)(blockIdx.x&1) : 0,ks=blockIdx.y,KS=(FL&536870912) ? (ST==5 ? 4 : 7) : (FL&1073741824) ? 2 : gridDim.y;
const int cb=nb*128+64*hh;
// Keep the validated unpooler partition bound dynamic: forcing32 iterations
// makes ptxas serialize the accumulator lifetime in this exact geometry.
const int partitionKC=((FL&1073741824)||((FL&536870912)&&ST==5)) ? pin.KC : p.KC;
const int s0=(int)((long long)ks*partitionKC / KS),KCS=(int)((long long)(ks+1)*partitionKC / KS)-s0;
const unsigned long long gt0=0;
constexpr bool CUR=(FL&1048576)!=0,NOESC=(FL&2097152)!=0,VOTE=(FL&4194304)!=0,
VASM=(FL&8388608)!=0;
constexpr bool CURP=(FL&33554432)!=0;
const uint32_t*el=p.esc+(size_t)((ks*p.NB+nb)*8+(HALF ? 4*hh+(warp&3) : (warp&7)))*p.ecap;
constexpr bool ESPLIT=(FL&256)!=0,EFENCE=(FL&512)!=0;
constexpr bool ONEP=(FL&262144)!=0;
static_assert(!ONEP||(MRG&&PRB==0&&!ESPLIT&&!WK&&!SELF&&XON&&WON),"ONEP: merged release, full streaming kernel");
uint32_t ec=(warp<NW&&!CUR) ? __ldg(el+lane) : 0u;
constexpr int CAPT=(FL&16777216) ? 8 : 4;
uint4 E4=make_uint4(~0u,~0u,~0u,~0u),E8=E4;
if(CUR&&warp<NW){
const uint4*ep=(const uint4*)(p.esc2+(size_t)(((ks*p.NB+nb)*8+(HALF ? 4*hh+(warp&3) : (warp&7)))*32+lane)*CAPT);
E4=ep[0];if constexpr(CAPT==8)E8=ep[1];
}
uint32_t hs=E4.x>>17;
if (tid==(EARLY ? PW*32 : 0)) {
for (int i=0; i<ST; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full+8*i),"r"((ONEP ? 1 : (XON ? 2 : 1))+(WK ? 1 : 0)));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty+8*i),"r"(NW));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty+8*i),"r"(NW));
}
asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
if (EARLY) {
""" +
CUDA_TPL_26 +
r"""const uint8_t*src=p.W+tile*12288+hh*6144;
uint64_t pw=0,px=0;
if (HINT) {
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
}
for (int s=0; s<MS*ST&&s<KCS; s+=MS) {
const int n=(KCS-s<MS) ? KCS-s : MS,slot=(s / MS) % ST;
if (ONEP) rq_expect(full+8*slot,n*(WB+XB));
else { rq_expect(full+8*slot,n*WB); rq_expect(full+8*slot,n*XB); }
if (HINT) rq_bulkh(wring+slot*WBS,src+(size_t)s*step,n*WB,full+8*slot,pw);
else rq_bulk(wring+slot*WBS,src+(size_t)s*step,n*WB,full+8*slot);
for (int j=0; j<n; j++) {
if (HINT) rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,px);
else rq_tile(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot);
}
}
}
}
if (tid==(PW+2)*32&&XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
__syncthreads();
const unsigned long long cta=(unsigned long long)blockIdx.y*gridDim.x+blockIdx.x;
uint32_t ec0=0xffffffffu;
if (WK&&warp==PW+3&&lane<8) ec0=__ldg(p.esc+(size_t)((ks*p.NB+nb)*8+(lane&7))*p.ecap);
auto walk=[]() {};
if (warp>=PW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (warp==PW&&lane==0&&WON) {
""" +
CUDA_TPL_26 +
r"""const uint8_t*src=p.W+tile*12288+hh*6144;
uint64_t pol=0;
if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
uint64_t polx=0;
if (HINT&&ONEP) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polx));
unsigned long long tw=0;
""" +
CUDA_TPL_35 +
r"""rq_wait((SELF ? full : wempty)+8*slot,(r&1) ^ 1);

}
if (ONEP) rq_expect(full+8*slot,n*(WB+XB)); else rq_expect(full+8*slot,n*WB);
if (HINT) rq_bulkh(wring+slot*WBS,src+(size_t)s*step,n*WB,full+8*slot,pol);
else rq_bulk(wring+slot*WBS,src+(size_t)s*step,n*WB,full+8*slot);
if (ONEP) {
for (int j=0; j<n; j++) {
if (HINT) rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,polx);
else rq_tile(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot);
}
}
if (++slot==ST) { slot=0; r++; }
}
if (SELF&&!XON) for (int s=(KCS>MS*ST ? KCS-MS*ST : 0); s<KCS; s+=MS) rq_wait(full+8*((s / MS) % ST),((s / MS) / ST)&1);

} else if (warp==PW+1&&lane==0&&XON&&!ONEP) {
uint64_t pol=0;
if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
unsigned long long tw=0;
""" +
CUDA_TPL_35 +
r"""rq_wait((SELF ? full : (MRG ? wempty : xempty))+8*slot,(r&1) ^ 1);

}
rq_expect(full+8*slot,n*XB);
for (int j=0; j<n; j++) {
if (HINT) rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,pol);
else rq_tile(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot);
}
if (++slot==ST) { slot=0; r++; }
}
if (SELF) for (int s=(KCS>MS*ST ? KCS-MS*ST : 0); s<KCS; s+=MS) rq_wait(full+8*((s / MS) % ST),((s / MS) / ST)&1);

} else if (ZI&&warp>=PW+2) {
const int t=tid-(PW+2)*32,r0=(int)((long long)ks*p.m / KS),r1=(int)((long long)(ks+1)*p.m / KS);
for (int e=t; e<(r1-r0)*(CW / 8); e+=64) {
__nv_bfloat16*d=p.out+(size_t)(r0+e / (CW / 8))*(p.N+OUTPAD)+cb+(e % (CW / 8))*8;
asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d),"r"(0) : "memory");
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
asm volatile("bar.sync 4, 64;\n" ::: "memory");
if (t==0) {
asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt+blockIdx.x) : "memory");
uint32_t c=0;
for (int it=0; it<(1<<22); it++) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt+blockIdx.x) : "memory");
if ((int)c>=KS) break;
__nanosleep(128);
}
if ((int)c<KS) asm volatile("trap;");
asm volatile("fence.proxy.async.global;\n" ::: "memory");
asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
if (atomicAdd(p.cnt+gridDim.x+blockIdx.x,1)==KS-1) { p.cnt[blockIdx.x]=0; p.cnt[gridDim.x+blockIdx.x]=0; }
}
if (WK&&warp==PW+3) walk();
} else if (WK&&warp==PW+3) {
walk();
}
return;
}
if constexpr (MREG==232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
else if constexpr (MREG==128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
if (SELF||(HALF&&warp>=4)) return;
const int g=warp>>2,w=warp&3;
int ei=0;
uint32_t nx=__shfl_sync(0xffffffffu,ec,0),nxs=nx>>17;
uint32_t Tb=p.Tb;
asm volatile("" : "+r"(Tb));
const uint32_t wl=wring+warp*1536+lane*16;
const uint64_t xd0=rq_desc(xring);
float D[ND];
uint32_t A0[GS][16],A1[GS][16];
#pragma unroll
for (int j=0; j<GS; j++)
#pragma unroll
for (int i=0; i<16; i++) A0[j][i]=A1[j][i]=0u;
uint4 Q[GS][3];
#pragma unroll
for (int j=0; j<GS; j++) Q[j][0]=Q[j][1]=Q[j][2]=make_uint4(0,0,0,0);
uint32_t sink=0;
unsigned long long pc[9]={0,0,0,0,0,0,0,0,0},tq=0,tq0=0;
#define RQ_T0() ((void)0)
#define RQ_T1(i) ((void)0)

const unsigned long long gtl0=0;
unsigned long long gtw0=0;
const int NGF=KCS / GS,NGT=(KCS+GS-1) / GS;
auto ldr=[&](int G) {
#pragma unroll
for (int j=0; j<GS; j++) {
const int s=GS*G+j;
if (s<KCS) {
const int slot=RES ? 0 : (s / MS) % ST;
if (!RES&&(j % MS)==0) rq_wait(full+8*slot,((s / MS) / ST)&1);
if (PRB!=1&&PRB!=2) {
const uint32_t a=wl+slot*WBS+(s % MS)*WB;
Q[j][0]=rq_lds(a); Q[j][1]=rq_lds(a+512); Q[j][2]=rq_lds(a+1024);
}
}
}
RQ_T1(1);
if (!RES&&!MRG) {
__syncwarp();
if (lane==0) {
#pragma unroll
for (int j=0; j<GS; j+=MS) if (GS*G+j<KCS) rq_arrive(wempty+8*(((GS*G+j) / MS) % ST));
}
}
RQ_T1(2);
};
auto xrel=[&](int G) {
if (!RES) {
__syncwarp();
if (lane==0) {
#pragma unroll
for (int j=0; j<GS; j+=MS) if (GS*G+j<KCS) {
const uint32_t b=(MRG ? wempty : xempty)+8*(((GS*G+j) / MS) % ST);
if (RLAX) rq_arrive_r(b); else rq_arrive(b);
}
}
}
RQ_T1(7);
};
auto dec=[&](int G,int ns,uint32_t (&A)[GS][16]) {

#pragma unroll
for (int j=0; j<GS; j++) {
if (j<ns) {
if (PRB==10) {
#pragma unroll
for (int i=0; i<16; i++) A[j][i]=Tb+i*lane;
} else {
if constexpr (CURP) {
uint32_t H[8];
rq_hi8(Q[j][0],Q[j][1],Q[j][2],Tb,H);
rq_fixp8<CAPT>(H,GS*G+j,E4,E8,hs);
rq_prmtA(Q[j][0],Q[j][1],H,A[j]);
} else {
const uint32_t*const tb=ptabp+((((GS*G+j) / MS) % ST)*8+(warp&7))*C::PTW;
const uint32_t ph=WK ? tb[0] : 0u,pw0=WK ? tb[3+lane*2] : 0u,pw1=WK ? tb[4+lane*2] : 0u;
if (DILP) rq_unit_ilp(Q[j][0],Q[j][1],Q[j][2],Tb,A[j]);
else rq_unit(Q[j][0],Q[j][1],Q[j][2],Tb,A[j]);
if (WK) {
if (__builtin_expect(ph!=0u,0)) { rq_patch(A[j],pw0); rq_patch(A[j],pw1); }
} else if constexpr (CUR&&VASM) rq_fixw<CAPT>(A[j],GS*G+j,E4,E8,hs);
else if constexpr (CUR&&VOTE) rq_fixv<CAPT>(A[j],GS*G+j,E4,E8,hs);
else if constexpr (CUR) rq_fixc<CAPT>(A[j],GS*G+j,E4,E8,hs);
else if (NOE) { } else if (FX2) rq_fix2(A[j],GS*G+j,nx,nxs,ei,ec,el,lane);
else if (WPF) rq_fixp(A[j],GS*G+j,nx,nxs,ei,ec,el,lane);
else rq_fix(A[j],GS*G+j,nx,nxs,ei,ec,el,lane);
}
}
}
}
RQ_T1(3);
};
auto mma=[&](int G,auto NSC,uint32_t (&A)[GS][16]) {
constexpr int NS=decltype(NSC)::value;
rq_facc<ND>(D);
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
for (int j=0; j<NS; j++) {
const int s=GS*G+j;
const uint64_t d=xd0+(uint64_t)(((RES ? 0 : ((s / MS) % ST)*XBS+(s % MS)*XB))>>4);
#pragma unroll
for (int q=0; q<4; q++) rq_wgmma<NT>(D,A[j]+4*q,d+2*q,(s|q)!=0);
}
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
rq_facc<ND>(D);

RQ_T1(5);
};
auto fa=[&](uint32_t (&A)[GS][16]) {
#pragma unroll
for (int j=0; j<GS; j++) rq_fa(A[j]);
};
if (PRB==1||PRB==2||PRB==3) {
#pragma unroll 1
for (int G=0; G<NGT; G++) {
ldr(G);
if (PRB==3) {
dec(G,KCS-GS*G,A0);
#pragma unroll
for (int j=0; j<GS; j++)
#pragma unroll
for (int i=0; i<16; i++) sink ^= A0[j][i];
}
if (PRB!=1) xrel(G);
}
} else if (PRB==0||PRB==4||RES) {
uint32_t A2[GS][16];
#pragma unroll
for (int j=0; j<GS; j++)
#pragma unroll
for (int i=0; i<16; i++) A2[j][i]=0u;
auto round=[&](int G,auto NSC,uint32_t (&A)[GS][16],uint32_t (&An)[GS][16],uint32_t (&Ap)[GS][16]) {
if (WM==0) {
dec(G,decltype(NSC)::value,A);
mma(G,NSC,A);
if (G+1<NGT) ldr(G+1);
asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
fa(Ap);
RQ_T1(6);
if (G>0) xrel(G-1);
} else if (WM==1) {
mma(G,NSC,A);
if (G+1<NGT) { ldr(G+1); dec(G+1,KCS-GS*(G+1),An); }
asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
fa(A);
RQ_T1(6);
xrel(G);
} else {
mma(G,NSC,A);
if (G+1<NGT) { ldr(G+1); dec(G+1,KCS-GS*(G+1),An); }
asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
fa(Ap);
RQ_T1(6);
if (G>0) xrel(G-1);
}
};
using FULLR=std::integral_constant<int,GS>;
using ONER=std::integral_constant<int,1>;
ldr(0);
if (WM!=0) dec(0,GS,A0);
int G=0;
if (WM==2) {
round(0,FULLR{},A0,A1,A2);
G=1;
#pragma unroll 1
for (; G+2<NGF; G+=3) { round(G,FULLR{},A1,A2,A0); round(G+1,FULLR{},A2,A0,A1); round(G+2,FULLR{},A0,A1,A2); }
if (G<NGF) { round(G,FULLR{},A1,A2,A0); G++; }
if (G<NGF) { round(G,FULLR{},A2,A0,A1); G++; }
if (GS>1&&NGT>NGF) {
const int b=G % 3;
if (b==0) round(G,ONER{},A0,A1,A2);
else if (b==1) round(G,ONER{},A1,A2,A0);
else round(G,ONER{},A2,A0,A1);
G++;
}
} else {
round(0,FULLR{},A0,A1,A1);
G=1;
#pragma unroll 1
for (; G+1<NGF; G+=2) { round(G,FULLR{},A1,A0,A0); round(G+1,FULLR{},A0,A1,A1); }
if (G<NGF) { round(G,FULLR{},A1,A0,A0); G++; }
if (GS>1&&NGT>NGF) {
if (G&1) round(G,ONER{},A1,A0,A0);
else round(G,ONER{},A0,A1,A1);
G++;
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
rq_facc<ND>(D);
fa(A0); fa(A1); fa(A2);
if (WM!=1) xrel(NGT-1);
}

const unsigned long long gtl1=0;
RQ_T0();
if (PRB==0||PRB==7) {
if (PRB==7) {
#pragma unroll
for (int i=0; i<ND; i++) D[i]=(float)((i+tid)&7)*0.125f;
}
if constexpr (FL&65536) {
""" +
CUDA_TPL_36 +
r"""constexpr bool EH=(FL&65536)!=0,EP=false;
const bool issuer=(w==0&&lane==0);
auto zpoll=[&]() {
""" +
CUDA_TPL_50 +
r"""asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
};
if (EP&&issuer) zpoll();
auto stsm=[&](int pp) {
const int i0=2*pp,i=i0+(j>>1),ch=2*w+(j&1),tok=8*i+rr;
""" +
CUDA_TPL_10 +
r"""};
auto issue=[&](int tok0,uint32_t src) {
if (FL&4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"((unsigned long long)&to),"r"(cb+64*g),"r"(tok0),"r"(src) : "memory");
else if (!(FL&8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"((unsigned long long)&to),"r"(cb+64*g),"r"(tok0),"r"(src) : "memory");
};
if (EH) {
#pragma unroll
for (int pp=0; pp<NT / 32; pp++) stsm(pp);
""" +
CUDA_TPL_12 +
r"""if (issuer) {
if (!EP) zpoll();
issue(0,slab);
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
#pragma unroll
for (int pp=NT / 32; pp<NT / 16; pp++) stsm(pp);
""" +
CUDA_TPL_12 +
r"""
if (issuer) {

issue(NT / 2,slab+(NT / 2)*128);
""" +
CUDA_TPL_27 +
r"""}
} else {
#pragma unroll
for (int pp=0; pp<NT / 16; pp++) stsm(pp);
""" +
CUDA_TPL_12 +
r"""
if (issuer) {
if (!EP) zpoll();

issue(0,slab);
""" +
CUDA_TPL_27 +
r"""}
}
RQ_T1(8);

} else {
""" +
CUDA_TPL_36 +
r"""#pragma unroll
for (int pp=0; pp<NT / 16; pp++) {
const int i0=2*pp,i=i0+(j>>1),ch=2*w+(j&1),tok=8*i+rr;
""" +
CUDA_TPL_10 +
r"""}
""" +
CUDA_TPL_12 +
r"""
if (w==0&&lane==0) {
""" +
CUDA_TPL_50 +
r"""if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

if (FL&4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"((unsigned long long)&to),"r"(cb+64*g),"r"(0),"r"(slab) : "memory");
else if (!(FL&8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"((unsigned long long)&to),"r"(cb+64*g),"r"(0),"r"(slab) : "memory");
""" +
CUDA_TPL_27 +
r"""}
RQ_T1(8);

}
} else {
if (sink==0x9e3779b9u||D[0]==1.2345f) p.sink[0]=sink;
}

#undef RQ_T0
#undef RQ_T1
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,
const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,
CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap)==sizeof(RqTmap),"CUtensorMap size");
static int rq_map(RqTmap*tm,const void*ptr,int64_t inner,int64_t outer,int box_outer,int64_t ld=0) {
static RqEnc enc=nullptr;
if (!enc) {
void*fn=nullptr;
cudaDriverEntryPointQueryResult q;
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&fn,12000,cudaEnableDefault,&q)!=cudaSuccess||!fn) { cudaGetLastError(); return-20; }
enc=(RqEnc)fn;
}
if (((uintptr_t)ptr) % 16||(inner*2) % 16||box_outer<1||box_outer>256) return-21;
cuuint64_t dims[2]={(cuuint64_t)inner,(cuuint64_t)outer};
cuuint64_t strides[1]={(cuuint64_t)(ld ? ld : inner)*2};
cuuint32_t box[2]={64,(cuuint32_t)box_outer};
cuuint32_t estr[2]={1,1};
return enc((CUtensorMap*)tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS ? 0 :-22;
}
template<int NT,int ST,int GS,int PRB,int WM,int INS,int FL,int MS>
static int rq_go(RqP&p,torch::Tensor x,torch::Tensor out,int KS,int info) {
using C=RqC<NT,ST,GS,PRB,WM,INS,FL,MS>;
auto k=rq<NT,ST,GS,PRB,WM,INS,FL,MS>;
if (info) {
cudaFuncAttributes a;
if (cudaFuncGetAttributes(&a,k)!=cudaSuccess) { cudaGetLastError(); return-1; }
if (info==4) {
int nb=0;
cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,C::SMEM);
if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,k,(FL&1024) ? 256 : 384,C::SMEM)!=cudaSuccess) { cudaGetLastError(); return-1; }
return nb;
}
return info==1 ? a.numRegs : info==2 ? (int)a.localSizeBytes : C::SMEM;
}
if (p.m<1||p.m>NT||KS<1||p.KC / KS<GS||KS>64) return-4;
if constexpr(FL&536870912) {
 if((NT!=32&&NT!=128)||p.m!=NT||p.K!=8192||p.KC!=128||p.walias!=0)return-51;
 if constexpr(ST==5) {if(NT!=128||p.N!=4096||p.NB!=32||KS!=4)return-53;}
 else {if(ST!=6||p.N!=2304||p.NB!=18||KS!=7)return-51;}
}
if constexpr(FL&1073741824) if(NT!=128||p.m!=128||p.N!=8192||p.K!=4096||p.NB!=64||p.KC!=64||KS!=2||p.walias!=0)return-52;
if constexpr (NT==32&&(ST==4||ST==5)&&FL==52) {
if (p.m!=32||p.N!=8192||p.K!=1024||p.KC!=16||KS!=1||p.walias!=0) return-45;
}
if (p.ncnt<2*p.NB*((FL&16) ? 2 : 1)) return-5;
RqTmap tx,to;
int r=rq_map(&tx,x.data_ptr(),p.K,p.m,NT);
if (r) return r;
if(out.stride(1)!=1||out.stride(0)!=p.N+((FL&268435456)?64:0))return-50;
r=rq_map(&to,out.data_ptr(),p.N,p.m,(FL&65536) ? NT / 2 : NT,p.N+((FL&268435456)?64:0));
if (r) return r;
static bool once=false;
if (!once) {
if (cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,C::SMEM)!=cudaSuccess) { cudaGetLastError(); return-6; }
once=true;
}
k<<<dim3(p.NB*((FL&16) ? 2 : 1),KS),dim3((FL&1024) ? 256 : 384),C::SMEM,at::cuda::getCurrentCUDAStream()>>>(p,tx,to);
const cudaError_t e=cudaGetLastError();
return e==cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v,torch::Tensor W,torch::Tensor x,torch::Tensor out,torch::Tensor esc,torch::Tensor esc2,torch::Tensor cnt,int64_t KS,
int64_t Tb,int64_t walias,torch::Tensor prof,torch::Tensor sink,int64_t info) {
RqP p={};
if (!info) {
if (W.dim()!=4||W.size(2)!=8||W.size(3)!=1536||x.dim()!=2||out.dim()!=2||x.size(0)!=out.size(0)) return-10;
if (x.size(1)!=W.size(1)*64||out.size(1)!=W.size(0)*128||x.scalar_type()!=torch::kBFloat16||out.scalar_type()!=torch::kBFloat16) return-11;
const int64_t nl=KS*W.size(0)*8;
if (esc.numel()<nl*32+32||(esc.numel()-32) % nl||sink.numel()<1) return-12;
if (cnt.numel()<2*W.size(0)||cnt.scalar_type()!=torch::kInt32) return-13;
p.ncnt=(int)cnt.numel();
if (esc2.numel()&&esc2.numel()<nl*128) return-14;
p.W=(const uint8_t*)W.data_ptr(); p.esc=(const uint32_t*)esc.data_ptr(); p.ecap=(int)((esc.numel()-32) / nl);
p.esc2=esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
p.out=(__nv_bfloat16*)out.data_ptr(); p.cnt=cnt.data_ptr<int>();
p.prof=prof.numel()>=2*KS*W.size(0)*32 ? (unsigned long long*)prof.data_ptr() : nullptr;
p.sink=(uint32_t*)sink.data_ptr();
p.m=(int)x.size(0); p.K=(int)x.size(1); p.N=(int)out.size(1); p.KC=(int)W.size(1); p.NB=(int)W.size(0);
p.walias=(int)walias; p.Tb=(uint32_t)(Tb&0xffffffff);
}
switch (v) {
@@CASES@@
}
return-2;
}
"""
)
 def _c12(fr,dv=1):
  T,KC=fr.shape[:2]
  dev=fr.device
  b=fr.reshape(T,KC,4,32,8).view(torch.int16).int()&65535
  h7,sg=(b>>8&127,b>>15)
  win=torch.bincount(h7.flatten(),minlength=128).unfold(0,8,1).sum(1)
  B=int(win.argmax())
  d=h7-B
  inw=(d>=0)&(d<8)
  d=torch.where(inw,d,0).long()
  C=(d<<torch.tensor(_OS[dv],device=dev)|sg.long()<<torch.tensor(_SS[dv],device=dev)).sum(-1)
  C=torch.where(C>=2**31,C-2**32,C).int()
  lo=(b&255).to(torch.uint8)
  p0=lo[:,:,0:2].permute(0,1,3,2,4).reshape(T,KC,32,16)
  p1=lo[:,:,2:4].permute(0,1,3,2,4).reshape(T,KC,32,16)
  p2=C.permute(0,1,3,2).contiguous().view(torch.uint8).view(T,KC,32,16)
  data=torch.stack((p0,p1,p2),2).contiguous()
  ei=(~inw).nonzero()
  esc=torch.cat((ei,(h7[tuple(ei.t())]^B)[:,None].long()),1)
  tab=B*16843009 if dv else sum((B+i<<8*i for i in range(8)))
  if not torch.equal(_unc12(data,tab,esc,dv),b):
   return None
  return(data,tab-2**64 if tab>=2**63 else tab,esc)
 def _unc12(data,tab,esc,dv):
  T,KC=data.shape[:2]
  dev=data.device
  w=data.view(torch.int32).view(T,KC,3,32,4).long()&4294967295
  L=torch.stack((w[:,:,0,:,0],w[:,:,0,:,1],w[:,:,0,:,2],w[:,:,0,:,3],w[:,:,1,:,0],w[:,:,1,:,1],w[:,:,1,:,2],w[:,:,1,:,3]),2).view(T,KC,4,2,32)
  C=w[:,:,2].permute(0,1,3,2)
  off=C[...,None]>>torch.tensor(_OS[dv],device=dev)&7
  sgn=C[...,None]>>torch.tensor(_SS[dv],device=dev)&1
  tb=torch.tensor([tab>>8*i&255 for i in range(8)],device=dev)
  hi=((tab&255)+off if dv else tb[off])|sgn<<7
  lob=L.permute(0,1,2,4,3)[...,None]>>8*torch.arange(4,device=dev)&255
  val=hi<<8|lob.reshape(T,KC,4,32,8)
  if len(esc):
   t,c,j,l,vv,x=esc.t()
   val[t,c,j,l,vv]^=x<<8
  return val.int()
 def _pack_nat(w):
  N,K=w.shape
  W=w.view(N//16,2,8,K//64,4,2,4,2)
  return W.permute(0,3,4,2,6,5,1,7).reshape(N//16,K//64,4,32,8).contiguous()
 def _rqpack(w):
  N,K=w.shape
  c=_c12(_pack_nat(w),1)
  if c is None or N%128:
   return None
  data,tab,esc=c
  T,KC=data.shape[:2]
  lay=data.reshape(N//128,8,KC,1536).permute(0,2,1,3).contiguous()
  return(lay,tab,esc)
 def _rqunpack(lay,tab,esc,N,K):
  NB,KC=lay.shape[:2]
  data=lay.permute(0,2,1,3).reshape(NB*8,KC,3,32,16)
  v=_unc12(data,tab,esc,1)
  W=v.view(N//16,K//64,4,8,4,2,2,2)
  return W.permute(0,6,3,1,2,5,4,7).reshape(N,K)
 def _rqesc(esc6,NB,KC,KS,dev):
  G=KS*NB*8
  if len(esc6):
   tile,ch,q,ln,v,xr=[t.long()for t in esc6.t()]
   nb,wt=(tile//8,tile%8)
   s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
   ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
   u=ch-s0[ks]
   ent=u<<17|ln<<12|q*4+v//2<<8|v%2<<7|xr
   gw=(ks*NB+nb)*8+wt
   o=torch.argsort(gw*65536+u)
   gw,ent=(gw[o],ent[o])
   rank=torch.arange(len(gw),device=dev)-torch.searchsorted(gw,gw)
   cap=(int(torch.bincount(gw,minlength=G).max())+1+31)//32*32
  else:
   cap=32
  arr=torch.full((G*cap+32,),4294967295,dtype=torch.long,device=dev)
  if len(esc6):
   arr[gw*cap+rank]=ent
  arr=torch.where(arr>=2**31,arr-2**32,arr).int()
  return(arr.contiguous(),torch.zeros(1,dtype=torch.int32,device=dev))
 def _rqesc2(esc6,NB,KC,KS,dev,CAPT=4):
  G=KS*NB*8
  if not len(esc6):
   return(torch.full((G*32*CAPT,),4294967295,dtype=torch.int32,device=dev),0)
  tile,ch,q,ln,v,xr=[t.long()for t in esc6.t()]
  nb,wt=(tile//8,tile%8)
  s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
  ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
  u=ch-s0[ks]
  ent=u<<17|ln<<12|q*4+v//2<<8|v%2<<7|xr
  slot=((ks*NB+nb)*8+wt)*32+ln
  o=torch.argsort(slot*65536+u)
  slot,ent=(slot[o],ent[o])
  rank=torch.arange(len(slot),device=dev)-torch.searchsorted(slot,slot)
  mx=int(rank.max())+1
  if mx>CAPT:
   return(None,mx)
  arr=torch.full((G*32*CAPT,),4294967295,dtype=torch.long,device=dev)
  arr[slot*CAPT+rank]=ent
  return(torch.where(arr>=2**31,arr-2**32,arr).int().contiguous(),mx)
 def _rqwg(n):
  nd=n//2
  d=', '.join(('%%%d'%i for i in range(nd)))
  a=', '.join(('%%%d'%(nd+i)for i in range(4)))
  outs=', '.join(('"+f"(D[%d])'%i for i in range(nd)))
  return 'template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n    : %s\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));\n}\n'%(n,nd,nd+5,n,d,a,nd+4,outs)
 def _rqss(n):
  nd=n//2
  d=', '.join(('%%%d'%i for i in range(nd)))
  outs=', '.join(('"+f"(D[%d])'%i for i in range(nd)))
  return 'template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n    : %s\n    : "l"(da), "l"(db), "r"(scd));\n}\n'%(n,nd,nd+2,n,d,nd,nd+1,outs)
 def _rqsrc(vs):
  cases='\n'.join(('    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);'%(i,', '.join((str(a)for a in v[1:8]+(RQMS.get(v[0],1),))))for i,v in enumerate(vs)))
  return RQCU.replace('@@WGMMA@@',_rqwg(16)+_rqwg(32)+_rqwg(128)+_rqwg(256)+_rqss(128)+_rqss(256)).replace('@@CASES@@',cases)
 def _rqext(vs=None,verbose=False,slot=None):
  vs=RQV if vs is None else vs
  src=_rqsrc(vs)
  slot=_rqmod if slot is None else slot
  if slot[0]is None or slot[1]!=src:
   import os
   tag=('rq128_%x' if slot is _rqmod else 'rq32_%x')%int(hashlib.sha256(src.encode()).hexdigest()[:8],16)
   flags=RQFLAGS+(['-Xptxas=-v']if verbose else[])
   slot[0]=load_inline(tag+('v' if verbose else ''),cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);',cuda_sources=src,functions=['rqrun'],extra_cuda_cflags=flags,verbose=verbose)
   slot[1]=src
  return slot[0]
 def _rqcall(st,p,x,out):
  e2=p.get('esc2')
  if e2 is None:
   e2=st.get('rq_e2e')
   if e2 is None:
    e2=st['rq_e2e']=torch.empty(0,dtype=torch.int32,device=x.device)
  return p.get('mod',_rqmod[0]).rqrun(p['i'],p['lay'],x,out,p['esc'],e2,p['cnt'],p['KS'],p['tab'],0,st['rq_e'],st['rq_sink'],0)
 def _rqval(fn,w,m,n,gen,tol,pad=0):
  K=w.shape[1]
  out=torch.empty((m,n+pad),dtype=torch.bfloat16,device=w.device)[:,:n]
  exact=w[:n].t()
  if K not in _EYE:
   _EYE[K]=torch.eye(K,dtype=torch.bfloat16,device=w.device)*8.0
  eye=_EYE[K]
  for start in range(0,K,m):
   x=eye[start:start+m]
   if x.shape[0]<m:
    x=torch.cat((x,torch.zeros((m-x.shape[0],K),dtype=x.dtype,device=x.device)))
   if fn(x.contiguous(),out)!=0:
    return(False,'launch error')
   got=out[:min(m,K-start)]
   want=exact[start:start+got.shape[0]]*8.0
   if not torch.isfinite(got).all()or not torch.equal(got.float(),want.float()):
    return(False,'one-hot mismatch at column %d'%start)
  for dist in(1.0,30.0):
   x=torch.randn((m,K),generator=gen,device=w.device)
   if dist!=1.0:
    x[:,torch.randperm(K,generator=gen,device=w.device)[:K//100]]*=dist
   x=x.to(torch.bfloat16)
   o=torch.empty((m,n+pad),dtype=torch.bfloat16,device=w.device)[:,:n]
   fn(x,o)
   ref=x.double()@w[:n].double().t()
   err=float((o.double()-ref).norm()/ref.norm())
   row=float(((o.double()-ref).norm(dim=-1)/ref.norm(dim=-1).clamp(min=1e-30)).max())
   if not(err<=tol and row<=5*tol and torch.isfinite(o).all()):
    return(False,'random rel L2 %.2e row %.2e > %.0e'%(err,row,tol))
  return(True,'ok %.1e'%err)
 def _reset_prepare_clock():
  nonlocal _T0
  _T0=time.time()
 def _rqstart(prod=None,slot=None,thr=None,tag='rq'):
  import threading
  prod=RQPROD if prod is None else prod
  thr=_rqthr if thr is None else thr
  def build():
   try:
    _rqext([RQV[RQI[nm]]for nm in prod],slot=slot)
    thr.append('ok')
    thr.append(time.time()-_T0)
   except Exception as error:
    thr.append('failed: %s'%(str(error).splitlines()[-1][:200]if str(error)else type(error).__name__))
  t=threading.Thread(target=build,daemon=True)
  t.start()
  print('PREP %s thread started at %.0fs'%(tag,time.time()-_T0),flush=True)
  return t
 def _rqbake(st,thr):
  st['rq']={}
  thr.join(timeout=180)
  if _rqmod[0] is None:
   return
  dev=st['qkv_gate_raw'].device
  st['rq_e']=torch.empty(0,dtype=torch.int64,device=dev)
  st['rq_e2e']=torch.empty(0,dtype=torch.int32,device=dev)
  st['rq_sink']=torch.zeros(4,dtype=torch.int32,device=dev)
  for layer,m,n,k,ks,index,pad in (('qkv_gate',32,2304,8192,7,0,0),('unpooler',128,8192,4096,2,1,64)):
   w=st[layer+'_raw']
   if tuple(w.shape)!=(n,k) or w.dtype!=torch.bfloat16:continue
   pk=_rqpack(w)
   if pk is None or not torch.equal(_rqunpack(*pk,n,k),w.view(torch.int16).int()&65535):continue
   lay,tab,esc6=pk
   esc2,_=_rqesc2(esc6,lay.shape[0],lay.shape[1],ks,dev)
   if esc2 is None:continue
   esc=_rqesc(esc6,lay.shape[0],lay.shape[1],ks,dev)[0]
   if layer=='qkv_gate':
    ordered=lay.transpose(0,1).contiguous().reshape_as(lay)
    restored=ordered.reshape(lay.shape[1],lay.shape[0],8,1536).transpose(0,1).contiguous()
   else:
    ordered=lay.reshape(lay.shape[0]//8,8,lay.shape[1],8,1536).transpose(1,2).contiguous().reshape_as(lay)
    restored=ordered.reshape(lay.shape[0]//8,lay.shape[1],8,8,1536).transpose(1,2).contiguous().reshape_as(lay)
   assert torch.equal(lay,restored)
   p={'i':index,'lay':ordered,'esc':esc,'esc2':esc2,'cnt':torch.zeros(8*lay.shape[0],device=dev,dtype=torch.int32),'KS':ks,'tab':tab,'n':n,'outpad':pad,'mod':_rqmod[0]}
   gen=torch.Generator(device=dev).manual_seed(3278192 if index==0 else 12824096)
   ok,msg=_rqval(lambda x,out:_rqcall(st,p,x,out),w,m,n,gen,0.008 if ks==7 else 0.005,pad=pad)
   if not ok or bool(p['cnt'].any()):
    print('[rq transfer] retained library fallback',layer,msg,flush=True)
    continue
   st['rq'][layer,m]=p
   print('[rq transfer] exact inverse, all columns and numerical gate',layer,m,flush=True)
 return dict(locals())
import time as _rq_time
_CHEN=_make_chen()
_RQ_NAMES={'qkv_gate':'qkv','unpooler':'un'}
_rq_prior_prepare=prepare
def prepare(weights):
 t0=_rq_time.time()
 thr=None
 try:
  thr=_CHEN['_rqstart']()
 except Exception as ex:
  print(f'[rq] start failed: {ex!r}'[:200],flush=True)
 st=_rq_prior_prepare(weights)
 print(f'[rq] layer prepare done at {_rq_time.time() - t0:.0f}s',flush=True)
 st['chen_rq']={}
 if thr is None:
  return st
 try:
  cs={'gv':{},'lt':{},'pooler_raw':weights['pooler'],'qkv_gate_raw':weights['qkv_gate'],'unpooler_raw':weights['unpooler']}
  _CHEN['_rqbake'](cs,thr)
  for(lay,m),p in cs.get('rq',{}).items():
   if(_RQ_NAMES[lay],m)in RQ_USE:
    st['chen_rq'][_RQ_NAMES[lay],m]=p
  st['chen_st']={'rq_e':cs['rq_e'],'rq_sink':cs['rq_sink']}
  print(f"[rq] picks {sorted(st['chen_rq'])} (baked {sorted(cs.get('rq', {}))}) at {_rq_time.time() - t0:.0f}s",flush=True)
 except Exception as ex:
  st['chen_rq']={}
  print(f'[rq] bake failed: {(str(ex).splitlines()[-1][:200] if str(ex) else repr(ex))}',flush=True)
 torch.cuda.synchronize()
 return st
RQ_USE={('un',128),('qkv',256),('qkv',128)}
def _rq_gemm(state,name,x,T):
 p=state.get('chen_rq',{}).get((name,T))if state is not None else None
 if p is None:
  return None
 out=torch.empty((T,p['n']),dtype=torch.bfloat16,device=x.device)
 if _CHEN['_rqcall'](state['chen_st'],p,x.contiguous(),out)!=0:
  return None
 return out
import hashlib as _o16_hashlib
import sys as _o16_sys
import tempfile as _o16_tempfile
import threading as _o16_threading
import time as _o16_time
from torch.utils.cpp_extension import load_inline as _o16_torch_load_inline
_O16_HIDDEN=8192
_O16_D_EXPERT=4096
_O16_N_EXPERTS=256
_O16_TOP_K=8
_O16_LOCAL_EXPERTS=32
_O16_POST_NORM_EPS=1e-08
_O16_SLICED_UNPOOL_MAX_TOKENS=8
_O16_BLOCK_SIZE_M_SMALL=8
_O16_BLOCK_SIZE_M_LARGE=16
_O16_BLOCK_SIZE_M_SWITCH=32
_O16_MOE_MAX_GROUPS=32
_O16_MOE_MAX_PAIRS=512
_O16_MOE_SELF_ROUTE_MAX_IDS=1024
_O16_MOE_STEP_BYTES=576
_O16_STEP_BYTES=576
_o16_X18_T=((0,0,64,0),(0,8192,130,0),(0,64,1,67108864),(0,128,0,0),(0,256,0,0),(0,536870912,131072,0),(64,0,67108864,1),(128,0,0,0),(256,0,0,0),(0,0,32768,0),(0,1074790400,256,0),(0,32800,0,33554432),(0,0,0,64),(8192,0,0,130),(1064960,0,0,256),(2129920,0,0,512),(0,0,4194304,0),(0,536870912,8519680,0),(0,4194304,66560,0),(0,8388608,0,0),(0,16777216,0,0),(0,0,0,32768),(4194304,0,0,66560),(8388608,0,0,0),(16777216,0,0,0),(0,0,2147483648,0),(1073741840,0,16777216,0),(0,2149580800,512,0),(0,0,0,4194304),(536870912,0,0,8519680),(0,16400,0,16777216),(2147483680,0,33554432,0),(0,0,268435456,0),(0,0,536870912,0),(0,67108864,0,0),(0,134217728,0,0),(0,268435456,0,0),(0,0,0,2147483648),(67108864,0,0,0),(134217728,0,0,0),(268435456,0,0,0),(0,0,0,32),(0,0,1073741824,0),(8,0,0,0),(0,0,0,268435456),(0,0,0,536870912),(0,0,0,1073741824),(0,8,0,0),(0,0,0,4096),(0,0,0,8192),(1024,0,0,0),(2048,0,0,0),(4096,0,0,0),(0,0,32,0),(0,1024,0,0),(0,2048,0,0),(0,4096,0,0),(0,0,0,2097152),(0,0,0,16384),(524288,0,0,0),(0,0,4096,0),(0,0,8192,0),(0,0,16384,0),(0,524288,0,0),(0,0,4,0),(0,0,8,0),(0,1,0,0),(0,2,0,0),(0,4,0,0),(0,0,2097152,0),(1,0,0,0),(2,0,0,0),(4,0,0,0),(0,0,2048,0),(0,0,16,0),(0,512,0,0),(0,0,0,4),(0,0,0,8),(0,0,0,16),(512,0,0,0),(0,0,262144,0),(0,0,524288,0),(0,65536,0,0),(0,131072,0,0),(0,262144,0,0),(0,0,0,2048),(65536,0,0,0),(131072,0,0,0),(262144,0,0,0),(0,0,134217728,0),(0,0,1048576,0),(0,33554432,0,0),(0,0,0,262144),(0,0,0,524288),(0,0,0,1048576),(33554432,0,0,0),(0,16,0,0),(0,32,0,0),(1073741824,0,0,0),(32,0,33554432,0),(0,0,0,1),(0,0,0,134217728),(16,0,0,0),(32,0,0,0),(0,0,67108864,1),(0,8192,0,0),(0,0,1,67108864),(8192,0,0,2),(0,16384,0,0),(0,32,0,33554432),(0,0,1,0),(8192,0,0,0),(0,1048576,0,0),(0,2097152,0,0),(16384,0,0,0),(2097152,0,0,512),(0,0,0,65536),(0,8192,2,0),(1048576,0,0,0),(2097152,0,0,0),(0,0,0,66560),(0,536870912,0,0),(0,0,66560,0),(536870912,0,0,131072),(0,1073741824,0,0),(0,2097152,512,0),(0,0,65536,0),(536870912,0,0,0))
_o16_X18_LUTS={}
_o16_E2M1=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0)
_o16_BIND_CUDA=CU_scalar_type_57 + CU_shared_234 + r"""#define OKC_MAX_LOCAL 256
#define OKC_THREADS 256
#define OKC_PER_THREAD 8
#define OKC_MAX_GROUPS 32
#define OKC_MAX_PAIRS 1024
""" + CU_shared_170 + r"""constexpr int kScNib=4*512;
""" + CU_shared_247 + r"""constexpr int kSvcAllMaxTokens=16;
constexpr bool kC18Jit=true;
__device__ __forceinline__ bool svc_all(int numel) { return numel<=kSvcAllMaxTokens*8; }
""" + CU_mma_bf16_16816_98 + (
r"""// The lane step's 4 stored words (the uint4 every consumer holds: w.x..w.w = tiles 0..3) -> the 16 bf16x2 A registers of its
// 4 j + i = the body's register i of word j: nibble pair (n0,n1) / (n4,n5) / (n2,n3) / (n6,n7) of tile j at bf16 positions
// Group j is the four registers the body consumes as "word j" (the same pair -> register -> k-slice mapping and the same bf16
__device__ __forceinline__ void dequant_word_x18(const uint4&w,int j,uint32_t sg,uint32_t sg8,uint32_t*a) {
const uint32_t M=0x81C081C0u;
uint32_t p0,p1,p2,p3;
if (j==0) {
p0=w.x&M; p1=w.y&M; p2=w.z&M; p3=w.w&M;
} else if (j==1) {
p0=__funnelshift_r(w.x,w.y,20)&M; p1=__funnelshift_r(w.y,w.x,20)&M;
p2=__funnelshift_r(w.z,w.w,22)&M; p3=__funnelshift_r(w.w,w.z,22)&M;
} else if (j==2) {
p0=(w.x<<6)&M; p1=(w.y<<6)&M; p2=(w.z<<4)&M; p3=(w.w<<4)&M;
} else {
const uint32_t f23=__funnelshift_r(w.z,w.w,18),f32=__funnelshift_r(w.w,w.z,18);
p0=(f23 ^ (w.x<<2))&M; p1=(f23 ^ __byte_perm(w.x,w.w,0x6143u))&M;
p2=(f32 ^ (w.y<<2))&M; p3=(f32 ^ __byte_perm(w.y,w.z,0x6341u))&M;
}
a[0]=bf16x2_mul(p0,sg);
""" +
CUDA_TPL_01 +
r"""return v;
}
__device__ __forceinline__ void compute_step_sg(const uint4&w,uint32_t sg,uint32_t sg8,const XStep&xs,float*acc) {
const uint32_t xw[8]={xs.x[0].x,xs.x[0].y,xs.x[0].z,xs.x[0].w,xs.x[1].x,xs.x[1].y,xs.x[1].z,xs.x[1].w};
#pragma unroll
for (int j=0; j<4; ++j) {
uint32_t a[4];
dequant_word_x18(w,j,sg,sg8,a);
mma_bf16_16816(acc,a,xw[2*j],xw[2*j+1]);
}
}
__device__ __forceinline__ void sc7b_scales(uint32_t word,uint32_t tail,int jj,uint32_t&sg,uint32_t&sg8) {
uint32_t f;
if (jj==0)      f=word;
else if (jj==1) f=word>>12;
else if (jj==2) f=__funnelshift_r(word,tail,24);
else              f=tail>>4;
sg=(f&63u)*0x00100010u+0x74007400u;
sg8=((f>>6)&63u)*0x00100010u+0x74007400u;
}
""" +
CUDA_TPL_38 +
r"""__device__ __forceinline__ void mbar_init(uint32_t bar,uint32_t count) {
""" +
CUDA_TPL_02
) + CU_shared_309 + ((
CUDA_TPL_25 +
r"""}
template<int kNS,int kR,int kPS>
""" +
CUDA_TPL_31 +
r"""};
template<int kNS,int kR,int kPS>
__device__ __forceinline__ void ring_issue_n(const WRing<kNS,kR,kPS>&rg,uint32_t s,const uint8_t*p0,uint32_t bytes) {
static_assert(kNS==1,"sc6: one slab per stage");
const uint32_t b=rg.bar+s*8;
fence_proxy_async();
mbar_expect_tx(b,bytes);
bulk_g2s(rg.base+s*WRing<kNS,kR,kPS>::kStageBytes,p0,bytes,b,rg.pol);
}
struct SUnit {
const uint8_t*sp0;
const uint8_t*sp1;
const uint16_t*xg;
int id,gi,j,e,N;
unsigned gate;
bool valid,k2u;
};
""" +
CUDA_TPL_43 +
r"""}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(v) : "r"(addr));
return v;
}
// registers (warp w of the warpgroup = rows 16 w .. 16 w + 15 of the 64-row tile, the mma.m16n8k16 A layout per warp),
"""
) + CUDA_common0 + (
r"""template<>
__device__ __forceinline__ void wgmma_rs<8>(float (&acc)[8][4],const uint32_t (&a)[4],uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
""" +
CUDA_TPL_24 +
r""""+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),
"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),
"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]),"+f"(acc[7][0]),"+f"(acc[7][1]),"+f"(acc[7][2]),"+f"(acc[7][3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));
}
"""
)) + CU_shared_69 + r"""constexpr bool kTfn=false;
constexpr bool kRtr=true;
__device__ __align__(16) uint32_t g_rt_wide[kRtWords];
__device__ int g_rt_wide_flag=0;
__device__ int g_rt_pair_flag=0;
template<int T,typename RT>
__device__ __forceinline__ void rt_fetch_tf(RT&rt,const uint32_t*__restrict__ src) {
constexpr int W=(int)(sizeof(RT) / 4);
constexpr int P0=(int)(__builtin_offsetof(RT,pref) / 4),P1=P0+(int)(sizeof(RT::pref) / 4);
constexpr int NW=W-(P1-P0);
constexpr int NI=(NW+T-1) / T;
static_assert(P0>=0&&P1<=W&&NW>0&&NI>=1,"rt_fetch_tf: the pref words lie inside the struct");
uint32_t*d=reinterpret_cast<uint32_t*>(&rt);
uint32_t v[NI];
#pragma unroll
for (int k=0; k<NI; ++k) {
const int j=(int)threadIdx.x+k*T;
const int i=(j<P0) ? j : j+(P1-P0);
if (j<NW) v[k]=src[i];
}
#pragma unroll
for (int k=0; k<NI; ++k) {
const int j=(int)threadIdx.x+k*T;
const int i=(j<P0) ? j : j+(P1-P0);
if (j<NW) d[i]=v[k];
}
""" + CU_route_cta_43 + CU_route_cta2_29 + r"""__device__ __forceinline__ void bar_sync_1_256() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void bar_sync_2_288() { asm volatile("bar.sync 2, 288;" ::: "memory"); }
constexpr int kSvcThreads=288;
template<int T>
__device__ __forceinline__ void route_cta_nb(const int*__restrict__ ids,int numel,int local_start,int local_count,
""" + CU_reuse_shared_55 + (
r"""bar_sync_1_256();
int e[R],rw[R];
#pragma unroll
for (int j=0; j<R; ++j) {
""" +
CUDA_TPL_07 +
r"""if (e[j]>=0&&rw[j]==0) rt.pref[j*W+warp][e[j]]=__popc(m);
}
bar_sync_1_256();
if (tid<32) {
int acc=0;
for (int jw=0; jw<32; ++jw) { const int c=rt.pref[jw][tid]; rt.pref[jw][tid]=acc; acc+=c; }
""" +
CUDA_TPL_23 +
r"""rt.gidx[tid]=(c>0) ? gi :-1;
if (c>0) { rt.gexp[gi]=tid; rt.gcnt[gi]=c; }
if (tid==0) rt.ng=__popc(bal);
}
bar_sync_1_256();
""" +
CUDA_TPL_59 +
r"""rt.pairs[rt.gidx[e[j]]*kRoutePairs+r]=(uint16_t)(tid+j*T);
}
}
bar_sync_1_256();
}
template<int T>
__device__ __forceinline__ void route_cta128_nb(const int (&rid)[4],int numel,int local_start,int local_count,Routing&rt) {
const int tid=threadIdx.x,lane=tid&31;
if (tid<32) {
int e[4],rw[4];
#pragma unroll
for (int s=0; s<4; ++s) {
e[s]=-1;
if (lane+32*s<numel) {
const int v=rid[s]-local_start;
if ((unsigned)v<(unsigned)local_count) e[s]=v;
}
}
#pragma unroll
for (int s=0; s<4; ++s) rt.pref[s][lane]=0;
__syncwarp();
#pragma unroll
for (int s=0; s<4; ++s) {
const unsigned m=__match_any_sync(0xffffffffu,e[s]);
rw[s]=__popc(m&((1u<<lane)-1u));
if (e[s]>=0&&rw[s]==0) rt.pref[s][e[s]]=__popc(m);
}
__syncwarp();
int cs[4],pre[4];
#pragma unroll
for (int s=0; s<4; ++s) cs[s]=rt.pref[s][lane];
pre[0]=0; pre[1]=cs[0]; pre[2]=cs[0]+cs[1]; pre[3]=cs[0]+cs[1]+cs[2];
const int c=(lane<local_count) ? (pre[3]+cs[3]) : 0;
"""
) + CU_reuse_shared_57 + (
r"""#pragma unroll
for (int s=0; s<4; ++s) rt.pref[s][lane]=pre[s];
__syncwarp();
#pragma unroll
for (int s=0; s<4; ++s)
if (e[s]>=0) rt.pairs[rt.gidx[e[s]]*kRoutePairs+rt.pref[s][e[s]]+rw[s]]=(uint16_t)(lane+32*s);
}
bar_sync_1_256();
}
__device__ __forceinline__ float silu_f32(float v) { return __fdividef(v,1.0f+__expf(-v)); }
struct CF { int id,gi,j,e,N,valid,k2u; unsigned gse; int po,mul; };
template<int kSteps,int kNS,int kR,int kPS,bool kCoh,class NW>
__device__ __forceinline__ void stream_unit_sc(WRing<kNS,kR,kPS>&rg,const SUnit&cur,NW&&nxt_w,
float*acc0,float*acc1,int lane) {
static_assert(kNS==1&&kPS==4,"sc7b: the service ring streams one slab in four-step pieces");
""" +
CUDA_TPL_13 +
r"""static_assert(kPieces % (2*kR)==0,"r6 v53: every unit consumes whole ring cycles with an even wrap count");
constexpr uint32_t kPieceBytes=kScNib+128u+64u;
const int t=lane&3;
const uint32_t woff=rg.base+lane*16;
const uint32_t swd=rg.base+kScNib+4*lane;
const uint32_t stl=rg.base+kScNib+128+2*lane;
XStep xb[2];
load_x<kCoh>(xb[0],cur.xg,t);
load_x<kCoh>(xb[1],cur.xg+64,t);
uint32_t word=0u,tail=0u;
uint32_t sgn=0u,sg8n=0u;
#pragma unroll
for (int i=0; i<kSteps; ++i) {
const int pc=i / kPS;
const int jj=i % kPS;
const uint32_t s=(uint32_t)(pc % kR);
const uint32_t par=(uint32_t)((pc / kR)&1);
if (jj==0) mbar_wait(rg.bar+s*8,par);
const uint32_t a=s*WRing<kNS,kR,kPS>::kStageBytes;
const uint4 w0=lds128(woff+a+jj*512);
if (jj==0) {
word=lds32(swd+a);
tail=lds16(stl+a);
sc7b_scales(word,tail,0,sgn,sg8n);
}
const uint32_t sg=sgn,sg8=sg8n;
if (jj+1<kPS) sc7b_scales(word,tail,jj+1,sgn,sg8n);
compute_step_sg(w0,sg,sg8,xb[i&1],acc0);
if (jj==kPS-1) {
const int p=pc+kR;
if (lane==0) {
if (p<kPieces) ring_issue_n(rg,s,cur.sp0+p*(kPS*kStepBytes),kPieceBytes);
else {
const uint8_t*q0; const uint8_t*q1;
if (nxt_w(q0,q1)) ring_issue_n(rg,s,q0+(p-kPieces)*(kPS*kStepBytes),kPieceBytes);
}
}
}
if (i+2<kSteps) load_x<kCoh>(xb[i&1],cur.xg+(i+2)*64,t);
}
}
template<int kPairs,bool kParallelTables,bool kSvcAll>
__global__ void __launch_bounds__(kSvcThreads,3)
okc_moe_svc_kernel(const uint8_t*__restrict__ wbase,const float*__restrict__ gs_eff,
"""
) + CU_shared_132 + r"""int*__restrict__ exp_ctr,const uint8_t*__restrict__ cls13,const uint8_t*__restrict__ cls2) {
constexpr bool kK1=true;
constexpr int kR=2;
""" + CU_shared_191 + r"""__shared__ int s_ustart[(kSvcAll ? 2 : 1)*OKC_MAX_GROUPS+1];
""" + CU_shared_314 + (
r"""__shared__ int s_cf[2][8];
__shared__ int s_seq[2];
__shared__ int s_go[2];
__shared__ int s_b1;
__shared__ int s_pr[2][8];
__shared__ __align__(8) unsigned long long s_wp[2][8];
__shared__ Routing rt;
__shared__ int s_u0;
constexpr int kUnitsPerGroup=(kPairs==1) ? 128 : 256;
constexpr int kUnitsPerGroup2=128;
constexpr int kSlabsPerExpert=512;
constexpr int kSteps=(kPairs==2) ? 8 : 32;
constexpr int kSteps2=(kPairs==1) ? 16 : 8;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2;
const bool svc=(warp==8);
const int local_start=__ldg(local_start_p);   // c66-dl-import r20 (bind, P2): local_start is a graph input of the layer (a device scalar)
if (wait_entry) pdl_wait();
int rid[4]={0,0,0,0};
if constexpr (kRtr&&kSvcAll) {
if (self_route&&tid<32) {
#pragma unroll
for (int s=0; s<4; ++s) if (lane+32*s<numel) rid[s]=__ldg(topk_ids+lane+32*s);
}
}
pdl_trigger();
int u0=0;
if constexpr (kSvcAll) {
if (tid==kThreads) { if (wait_entry) pdl_wait(); u0=atomicAdd(unit_ctr,1); s_u0=u0; }
} else {
if (tid==kThreads) u0=atomicAdd(unit_ctr,1);
}
if (self_route&&!svc) {
if constexpr (kSvcAll) {
if constexpr (kRtr) { if (numel<=128) route_cta128_nb<kThreads>(rid,numel,local_start,local_count,rt); else route_cta_nb<kThreads>(topk_ids,numel,local_start,local_count,rt); }
else route_cta_nb<kThreads>(topk_ids,numel,local_start,local_count,rt);
} else {
if constexpr (!kTfn) route_cta_nb<kThreads>(topk_ids,numel,local_start,local_count,rt);
}
}
if constexpr (kTfn&&!kSvcAll) {
if (self_route&&tid==kThreads) { while (ld_acquire_gpu(&g_rt_wide_flag)==0u) __nanosleep(64); }
}
if (wait_entry) pdl_wait();
__syncthreads();
const Routing*__restrict__ grt=reinterpret_cast<const Routing*>(g_rt_wide);
auto rt_ng=[&]() -> int { if constexpr (kSvcAll||!kTfn) return rt.ng; else return __ldg(&grt->ng); };
auto rt_gcnt=[&](int i) -> int { if constexpr (kSvcAll||!kTfn) return rt.gcnt[i]; else return __ldg(grt->gcnt+i); };
auto rt_gexp=[&](int i) -> int { if constexpr (kSvcAll||!kTfn) return rt.gexp[i]; else return __ldg(grt->gexp+i); };
auto rt_pair=[&](int i) -> int { if constexpr (kSvcAll||!kTfn) return (int)rt.pairs[i]; else return (int)__ldg(grt->pairs+i); };
const int n_groups=self_route ? rt_ng() : __ldg(n_groups_ptr);
int n1=0,n_units=0;
if constexpr (kParallelTables) {
if (svc) {
if constexpr (kSvcAll) {
const bool all=svc_all(numel);
const int c=(lane<n_groups) ? (self_route ? rt_gcnt(lane) : __ldg(grp_count+lane)) : 0;
const int r=all ? c : (c % kWideN);
const bool mine=(lane<n_groups)&&(r>0)&&(all||r<=kSmallMaxN);
const int nsub=mine ? ((r+kSmallMaxN-1) / kSmallMaxN) : 0;
const unsigned below=(1u<<lane)-1u;
int before=0,nblk=0;
#pragma unroll
for (int bit=0; bit<5; ++bit) {
const unsigned bb=__ballot_sync(0xffffffffu,(nsub>>bit)&1);
before+=__popc(bb&below)<<bit;
nblk+=__popc(bb)<<bit;
}
if (mine) {
const int word=lane|(nsub<<8)|(before<<16);
for (int s=0; s<nsub; ++s) s_ustart[before+s]=word;
}
if (lane<n_groups) {
s_ustart2[lane]=before*kUnitsPerGroup2;
s_off[lane]=c-r;
s_cnt[lane]=r;
}
if (lane==0) {
n1=nblk*kUnitsPerGroup;
n_units=n1+nblk*kUnitsPerGroup2;
s_ustart2[n_groups]=n_units-n1;
s_seq[0]=-1; s_seq[1]=-1; s_go[0]=-1; s_go[1]=-1; s_b1=-1;
}
__syncwarp();
} else {
const int c=(lane<n_groups) ? (self_route ? rt_gcnt(lane) : __ldg(grp_count+lane)) : 0;
""" +
CUDA_TPL_53 +
r"""if (mine) s_ustart[before]=lane;
if (lane<n_groups) {
s_ustart2[lane]=before*kUnitsPerGroup2;
s_off[lane]=c-r;
s_cnt[lane]=r;
}
if (lane==0) {
n1=__popc(bal)*kUnitsPerGroup;
n_units=n1+__popc(bal)*kUnitsPerGroup2;
s_ustart[n_groups]=n1;
s_ustart2[n_groups]=n_units-n1;
s_seq[0]=-1; s_seq[1]=-1; s_go[0]=-1; s_go[1]=-1;
}
__syncwarp();
}
}
} else {
if (tid==kThreads) {
int acc_u=0,acc_u2=0;
for (int gi=0; gi<n_groups; ++gi) {
const int c=self_route ? rt_gcnt(gi) : __ldg(grp_count+gi);
const int r=c % kWideN;
s_ustart[gi]=acc_u;
s_ustart2[gi]=acc_u2;
s_off[gi]=c-r;
s_cnt[gi]=r;
const bool mine=(r>0&&r<=kSmallMaxN);
acc_u+=mine ? kUnitsPerGroup : 0;
acc_u2+=mine ? kUnitsPerGroup2 : 0;
}
s_ustart[n_groups]=acc_u;
s_ustart2[n_groups]=acc_u2;
n1=acc_u;
n_units=acc_u+acc_u2;
s_seq[0]=-1; s_seq[1]=-1; s_go[0]=-1; s_go[1]=-1;
}
}
auto pair_row=[&](int gi,int N,int n,int po) {
if constexpr (kSvcAll) {
return self_route ? rt_pair(gi*kRoutePairs+s_off[gi]+po+min(n,N-1))
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+s_off[gi]+po+min(n,N-1));
} else {
return self_route ? rt_pair(gi*kRoutePairs+s_off[gi]+min(n,N-1))
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+s_off[gi]+min(n,N-1));
}
};
auto decode_cta=[&](int u,CF&F,int hgi,bool hk2) {
F.id=u;
F.valid=(u<n_units);
F.gi=0; F.j=0; F.e=0; F.N=1; F.k2u=0; F.gse=0u; F.po=0; F.mul=1;
if (!F.valid) return;
F.k2u=(u>=n1);
const int uu=F.k2u ? u-n1 : u;
int gi;
if constexpr (kParallelTables) {
static_assert(kUnitsPerGroup==128&&kUnitsPerGroup2==128,"compact service map requires uniform 128-unit groups");
if constexpr (kSvcAll) {
const int m=s_ustart[uu>>7];
gi=m&0xff;
const int ns=(m>>8)&0x1f;
const int q=uu-((m>>16)<<7);
F.j=(ns==1) ? q : ((ns==2) ? (q>>1) : (q / ns));
F.po=(q-F.j*ns)*kSmallMaxN;
F.mul=ns;
} else {
gi=s_ustart[uu>>7];
F.j=uu&127;
}
} else {
const int*ust=F.k2u ? s_ustart2 : s_ustart;
gi=((F.k2u!=0)==hk2) ? hgi : 0;
while (gi+1<n_groups&&ust[gi+1]<=uu) ++gi;
F.j=uu-ust[gi];
}
F.gi=gi;
F.e=self_route ? rt_gexp(gi) : __ldg(grp_expert+gi);
F.N=s_cnt[gi];
if constexpr (kSvcAll) { if (F.mul>1) F.N=min(kSmallMaxN,F.N-F.po); }
F.gse=__float_as_uint(__ldg((F.k2u ? gs_eff2 : gs_eff)+F.e));
};
auto need_units=[&](const CF&F) -> unsigned { if constexpr (kSvcAll) return (unsigned)(kUnitsPerGroup*F.mul); else return (unsigned)kUnitsPerGroup; };
auto wptrs=[&](const CF&F,const uint8_t*&p0,const uint8_t*&p1) {
const uint8_t*ebase=F.k2u ? wbase2+(size_t)F.e*256*kSlabBytes : wbase+(size_t)F.e*kSlabsPerExpert*kSlabBytes;
if constexpr (kPairs==1) {
int slab,q,steps;
const int wq=warp&3;
if (F.k2u) { slab=2*F.j+(warp>>2); q=wq; steps=kSteps2; }
else { slab=((warp<4) ? 0 : 256)+2*F.j+(wq>>1); q=wq&1; steps=kSteps; }
p0=ebase+(size_t)slab*kSlabBytes+(size_t)q*steps*kStepBytes;
p1=p0;
} else {
const int q=warp;
int slab0,slab1;
if (F.k2u) { slab0=2*F.j; slab1=2*F.j+1; }
else { slab0=F.j; slab1=256+F.j; }
p0=ebase+(size_t)slab0*kSlabBytes+(size_t)q*kSteps*kStepBytes;
p1=ebase+(size_t)slab1*kSlabBytes+(size_t)q*kSteps*kStepBytes;
}
};
auto derive=[&](const CF&F,SUnit&U) {
U.id=F.id; U.gi=F.gi; U.j=F.j; U.e=F.e; U.N=F.N; U.valid=F.valid; U.k2u=F.k2u; U.gate=F.gse;
if (!U.valid) return;
const int pr=pair_row(F.gi,F.N,g,F.po);
const uint16_t*xrow=F.k2u ? reinterpret_cast<const uint16_t*>(out)+(size_t)pr*kKDim
: xin+(size_t)(pr>>3)*kKDim;
wptrs(F,U.sp0,U.sp1);
if constexpr (kPairs==1) {
const int wq=warp&3;
int q,steps;
if (F.k2u) { q=wq; steps=kSteps2; }
else { q=wq&1; steps=kSteps; }
U.xg=xrow+q*steps*64;
} else {
U.xg=xrow+warp*kSteps*64;
}
};
auto derive2=[&](const CF&F,SUnit&U,int bb) {
U.id=F.id; U.gi=F.gi; U.j=F.j; U.e=F.e; U.N=F.N; U.valid=F.valid; U.k2u=F.k2u; U.gate=F.gse;
if (!U.valid) return;
const int pr=s_pr[bb][g];
const uint16_t*xrow=F.k2u ? reinterpret_cast<const uint16_t*>(out)+(size_t)pr*kKDim
: xin+(size_t)(pr>>3)*kKDim;
U.sp0=reinterpret_cast<const uint8_t*>(s_wp[bb][warp]);
U.sp1=U.sp0;
const int wq=warp&3;
int q,steps;
if (F.k2u) { q=wq; steps=kSteps2; }
else { q=wq&1; steps=kSteps; }
U.xg=xrow+q*steps*64;
};
auto publish_fields=[&](const CF&F,int b) {
s_cf[b][0]=F.id; s_cf[b][1]=F.gi; s_cf[b][2]=F.j; s_cf[b][3]=F.e;
s_cf[b][4]=F.N; s_cf[b][5]=F.valid; s_cf[b][6]=F.k2u; s_cf[b][7]=(int)F.gse;
};
auto aux_pr=[&](const CF&F,int b,int gq) { s_pr[b][gq]=F.valid ? pair_row(F.gi,F.N,gq,F.po) : 0; };
auto aux_wp=[&](const CF&F,int b,int w) {
if (!F.valid) { s_wp[b][w]=0ull; return; }
const uint8_t*ebase=F.k2u ? wbase2+(size_t)F.e*256*kSlabBytes : wbase+(size_t)F.e*kSlabsPerExpert*kSlabBytes;
int slab,q,steps;
const int wq=w&3;
if (F.k2u) { slab=2*F.j+(w>>2); q=wq; steps=kSteps2; }
else { slab=((w<4) ? 0 : 256)+2*F.j+(wq>>1); q=wq&1; steps=kSteps; }
s_wp[b][w]=reinterpret_cast<unsigned long long>(ebase+(size_t)slab*kSlabBytes+(size_t)q*steps*kStepBytes);
};
auto publish_seq=[&](int b,int seq) {
__threadfence_block();
*reinterpret_cast<volatile int*>(&s_seq[b])=seq;
};
static_assert(kPairs==1,"r6 v55: the descriptor-side derive is written for the kPairs-1 layout");
auto fetch=[&](CF&F,int b) {
F.id=s_cf[b][0]; F.gi=s_cf[b][1]; F.j=s_cf[b][2]; F.e=s_cf[b][3];
F.N=s_cf[b][4]; F.valid=s_cf[b][5]; F.k2u=s_cf[b][6]; F.gse=(unsigned)s_cf[b][7];
};
WRing<kNS,kR,kPS>rg;
if (!svc) {
"""
) + CU_shared_264 + r"""for (int r=0; r<kR; ++r) mbar_init(rg.bar+r*8,1u);
fence_barrier_init();
}
}
bool cs1_issued=false;
if constexpr (kSvcAll) {
if (!svc&&lane==0&&self_route) {
const int cs1_u=s_u0;
const int cs1_blk=cs1_u>>7;
int cs1_before=0,cs1_gi=-1,cs1_ns=0,cs1_b0=0;
for (int g2=0; g2<n_groups; ++g2) {
const int c2=rt.gcnt[g2];
const int ns2=(c2>0) ? ((c2+kSmallMaxN-1) / kSmallMaxN) : 0;
if (cs1_gi<0&&cs1_blk>=cs1_before&&cs1_blk<cs1_before+ns2) { cs1_gi=g2; cs1_ns=ns2; cs1_b0=cs1_before; }
cs1_before+=ns2;
}
if (cs1_gi>=0&&cs1_u<cs1_before*kUnitsPerGroup) {
const int cs1_q=cs1_u-(cs1_b0<<7);
const int cs1_j=(cs1_ns==1) ? cs1_q : ((cs1_ns==2) ? (cs1_q>>1) : (cs1_q / cs1_ns));
const int cs1_e=rt.gexp[cs1_gi];
const int cs1_wq=warp&3;
const int cs1_slab=((warp<4) ? 0 : 256)+2*cs1_j+(cs1_wq>>1);
const uint8_t*cs1_p0=wbase+(size_t)cs1_e*kSlabsPerExpert*kSlabBytes+(size_t)cs1_slab*kSlabBytes+(size_t)(cs1_wq&1)*kSteps*kStepBytes;
#pragma unroll
for (int k=0; k<kR; ++k) ring_issue_n(rg,(uint32_t)k,cs1_p0+k*(kPS*kStepBytes),kScNib+128u+64u);
cs1_issued=true;
}
}
}
CF cur_s,nxt_s;
int nid=0;
if (tid==kThreads) {
decode_cta(u0,cur_s,0,false);
if (cur_s.valid) {
if constexpr (!(kC18Jit&&kSvcAll)) nid=atomicAdd(unit_ctr,1);
if (cur_s.k2u) {
unsigned v=ld_acquire_gpu(exp_ctr+cur_s.e);
while (v<need_units(cur_s)) { __nanosleep(128); v=ld_acquire_gpu(exp_ctr+cur_s.e); }
}
s_go[0]=0;
} else if (u0==n_units+(int)gridDim.x-1) {
*unit_ctr=0;
}
publish_fields(cur_s,0);
}
if (svc) {
CF A;
A.id=0; A.gse=0u; A.mul=1;
A.valid=__shfl_sync(0xffffffffu,cur_s.valid,0); A.k2u=__shfl_sync(0xffffffffu,cur_s.k2u,0);
A.gi=__shfl_sync(0xffffffffu,cur_s.gi,0); A.N=__shfl_sync(0xffffffffu,cur_s.N,0);
A.j=__shfl_sync(0xffffffffu,cur_s.j,0); A.e=__shfl_sync(0xffffffffu,cur_s.e,0);
if constexpr (kSvcAll) A.po=__shfl_sync(0xffffffffu,cur_s.po,0); else A.po=0;
if (lane<8) { aux_pr(A,0,lane); aux_wp(A,0,lane); }
__syncwarp();
if (lane==0) publish_seq(0,0);
}
__syncthreads();
if (svc) {
int b=0,seq=0;
int nvalid=__shfl_sync(0xffffffffu,cur_s.valid,0);
while (nvalid) {
int nn=0;
int go=1;
if (lane==0) {
if constexpr (kC18Jit&&kSvcAll) nid=atomicAdd(unit_ctr,1);
decode_cta(nid,nxt_s,cur_s.gi,cur_s.k2u);
publish_fields(nxt_s,b ^ 1);
}
{
CF A;
A.id=0; A.gse=0u; A.mul=1;
A.valid=__shfl_sync(0xffffffffu,nxt_s.valid,0); A.k2u=__shfl_sync(0xffffffffu,nxt_s.k2u,0);
A.gi=__shfl_sync(0xffffffffu,nxt_s.gi,0); A.N=__shfl_sync(0xffffffffu,nxt_s.N,0);
A.j=__shfl_sync(0xffffffffu,nxt_s.j,0); A.e=__shfl_sync(0xffffffffu,nxt_s.e,0);
if constexpr (kSvcAll) A.po=__shfl_sync(0xffffffffu,nxt_s.po,0); else A.po=0;
if (lane<8) { aux_pr(A,b ^ 1,lane); aux_wp(A,b ^ 1,lane); }
__syncwarp();
}
if (lane==0) {
publish_seq(b ^ 1,seq+1);
if constexpr (!(kC18Jit&&kSvcAll)) { if (nxt_s.valid) nn=atomicAdd(unit_ctr,1); }
if (nxt_s.valid&&nxt_s.k2u) {
const unsigned need=need_units(nxt_s)-((!cur_s.k2u&&cur_s.e==nxt_s.e) ? 1u : 0u);
go=(ld_acquire_gpu(exp_ctr+nxt_s.e)>=need) ? 1 : 0;
if constexpr (kSvcAll) {
while (!go) {
__nanosleep(256);
if (*reinterpret_cast<volatile int*>(&s_b1)==seq) break;
go=(ld_acquire_gpu(exp_ctr+nxt_s.e)>=need) ? 1 : 0;
}
}
if (go) { __threadfence_block();*reinterpret_cast<volatile int*>(&s_go[b ^ 1])=seq+1; }
}
}
__syncwarp();
bar_sync_2_288();
nvalid=__shfl_sync(0xffffffffu,nxt_s.valid,0);
if (lane==0) {
const bool pp2_pend=(nvalid&&nxt_s.k2u&&!go);
unsigned pp2_v=0u;
if (pp2_pend) pp2_v=ld_acquire_gpu(exp_ctr+nxt_s.e);
{ __threadfence(); atomicAdd(exp_ctr+cur_s.e,1); }
if (pp2_pend) {
unsigned v=pp2_v;
while (v<need_units(nxt_s)) { __nanosleep(128); v=ld_acquire_gpu(exp_ctr+nxt_s.e); }
__threadfence_block();*reinterpret_cast<volatile int*>(&s_go[b ^ 1])=seq+1;
}
if (!nvalid&&nxt_s.id==n_units+(int)gridDim.x-1)*unit_ctr=0;
}
if (!nvalid) break;
cur_s=nxt_s; if constexpr (!(kC18Jit&&kSvcAll)) nid=nn; b ^= 1; ++seq;
}
pdl_wait();
return;
}
SUnit cur;
int b=0,seq=0;
{
CF F;
fetch(F,0);
if (!F.valid) { pdl_wait(); return; }
derive2(F,cur,0);
}
if (lane==0&&!cs1_issued) {
#pragma unroll
for (int k=0; k<kR; ++k) ring_issue_n(rg,(uint32_t)k,cur.sp0+k*(kPS*kStepBytes),kScNib+128u+64u);
}
for (;;) {
auto nxt_w=[&](const uint8_t*&q0,const uint8_t*&q1) -> bool {
while (*reinterpret_cast<volatile int*>(&s_seq[b ^ 1])!=seq+1) { __nanosleep(32); }
__threadfence_block();
if (!s_cf[b ^ 1][5]) return false;
q0=reinterpret_cast<const uint8_t*>(s_wp[b ^ 1][warp]);
q1=q0;
return true;
};
float acc0[4]={0.f,0.f,0.f,0.f},acc1[4]={0.f,0.f,0.f,0.f};
if (cur.k2u) stream_unit_sc<kSteps2,kNS,kR,kPS,true>(rg,cur,nxt_w,acc0,acc1,lane);
else stream_unit_sc<kSteps,kNS,kR,kPS,false>(rg,cur,nxt_w,acc0,acc1,lane);
""" + CU_shared_206 + r"""bar_sync_1_256();
if constexpr (kSvcAll) { if (tid==0)*reinterpret_cast<volatile int*>(&s_b1)=seq; }
const int j=cur.j,N=cur.N,gi=cur.gi;
const bool k2u=cur.k2u;
const float gse=__uint_as_float(cur.gate);
if (!k2u) {
""" + CU_shared_150 + r"""reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pr[b][n]*kKDim+j*32+c]=__float2bfloat16(v);
""" + CU_shared_80 + r"""if (n<N) reinterpret_cast<__nv_bfloat16*>(out2)[(size_t)s_pr[b][n]*kKDim+j*32+c]=__float2bfloat16(y*gse);
""" + CU_shared_251 + r"""if (n<N) reinterpret_cast<__nv_bfloat16*>(out2)[(size_t)pair_row(gi,N,n)*kKDim+j*32+r]=__float2bfloat16(y*gse);
}
}
bar_sync_2_288();
{
CF F;
fetch(F,b ^ 1);
if (!F.valid) break;
if (F.k2u) {
while (*reinterpret_cast<volatile int*>(&s_go[b ^ 1])!=seq+1) { __nanosleep(32); }
__threadfence_block();
}
derive2(F,cur,b ^ 1);
}
b ^= 1;
++seq;
}
pdl_wait();
}
static bool svc_attrs_set=false;
template<int kPairs,bool kParallelTables,bool kSvcAll>
void launch_svc(const okc::Tensor&w,const okc::Tensor&gs_eff,const okc::Tensor&xin,okc::Tensor&out,
""" + CU_shared_268 + r"""int self_route,const okc::Tensor&topk_ids,const int*local_start,int local_count,
const okc::Tensor&w2,const okc::Tensor&gs2,okc::Tensor&out2,const okc::Tensor&ectr,
const okc::Tensor&cls13,const okc::Tensor&cls2) {
auto stream=okc::current_stream();
constexpr int kR=2;
constexpr int kSmem=(kThreads / 32)*kR*kPairs*((kPairs==1) ? 4 : 2)*kStepBytes;
if (!svc_attrs_set) {
auto e=cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmem);
TORCH_CHECK(e==cudaSuccess,"okc_moe_svc serial smem attribute: ",cudaGetErrorString(e));
e=cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmem);
TORCH_CHECK(e==cudaSuccess,"okc_moe_svc parallel (all pairs) smem attribute: ",cudaGetErrorString(e));
e=cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs,true,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmem);
TORCH_CHECK(e==cudaSuccess,"okc_moe_svc parallel (trailing pairs) smem attribute: ",cudaGetErrorString(e));
svc_attrs_set=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);
cfg.blockDim=dim3(kSvcThreads);
""" + CU_shared_221 + r"""auto err=cudaLaunchKernelEx(&cfg,okc_moe_svc_kernel<kPairs,kParallelTables,kSvcAll>,
""" + CU_shared_266 + r"""grp_pairs.data_ptr<int>(),n_groups.data_ptr<int>(),ctr.data_ptr<int>(),wait_entry,
self_route,topk_ids.data_ptr<int>(),(int)topk_ids.numel(),local_start,local_count,
(const uint8_t*)w2.data_ptr(),gs2.data_ptr<float>(),(void*)out2.data_ptr(),ectr.data_ptr<int>(),
(const uint8_t*)cls13.data_ptr(),(const uint8_t*)cls2.data_ptr());
TORCH_CHECK(err==cudaSuccess,"okc_moe_svc launch failed: ",cudaGetErrorString(err));
}
constexpr float kPostNormEps=1e-8f;
__device__ __forceinline__ float bf16lo(uint32_t v) { return __uint_as_float(v<<16); }
__device__ __forceinline__ float bf16hi(uint32_t v) { return __uint_as_float(v&0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo,float hi) {
return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(lo))|((uint32_t)__bfloat16_as_ushort(__float2bfloat16(hi))<<16);
}
__global__ void __launch_bounds__(256,3)
okc_finalize_poll_kernel(const uint16_t*__restrict__ y,const uint16_t*__restrict__ pnw,const float*__restrict__ topk_w,
const int*__restrict__ ids,const int*__restrict__ local_start_p,int local_count,int numel,uint16_t*__restrict__ out,
int*__restrict__ exp_ctr,int*__restrict__ fin_ctr) {
__shared__ int s_ecnt[OKC_MAX_GROUPS];
__shared__ float s_q[2][8];
__shared__ float s_rs[2];
__shared__ float s_g[8];
__shared__ int s_row[8];
__shared__ int s_nlive;
const int tok=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int c0=tid*16;
const int local_start=__ldg(local_start_p);
pdl_trigger();
if (tid<OKC_MAX_GROUPS) s_ecnt[tid]=0;
__syncthreads();
for (int i=tid; i<numel; i+=256) {
const int e=__ldg(ids+i)-local_start;
if ((unsigned)e<(unsigned)local_count) atomicAdd(&s_ecnt[e],1);
}
const uint4 w0=__ldg(reinterpret_cast<const uint4*>(pnw+c0)),w1=__ldg(reinterpret_cast<const uint4*>(pnw+c0+8));
const uint32_t wp[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
__syncthreads();
int es=-1,fret=0;
if (warp==0) {
if (lane<8) {
es=__ldg(ids+tok*8+lane)-local_start;
if ((unsigned)es>=(unsigned)local_count) es=-1;
}
const unsigned bal=__ballot_sync(0xffffffffu,es>=0);
if (es>=0) {
const int k=__popc(bal&((1u<<lane)-1u));
s_row[k]=tok*8+lane;
s_g[k]=__ldg(topk_w+tok*8+lane);
const int c=s_ecnt[es],r=c&(kWideN-1);
const bool all=svc_all(numel);
const unsigned tgt_s=all ? 256u*(unsigned)((c+kSmallMaxN-1) / kSmallMaxN) : ((r>0&&r<=kSmallMaxN) ? 256u : 0u);
const unsigned tgt_w=all ? 0u : 96u*(unsigned)((c / kWideN)+(r>kSmallMaxN ? 1 : 0));
const int*ps=exp_ctr+es;
const int*pw=exp_ctr+OKC_MAX_GROUPS+es;
unsigned v,w;
unsigned polls=0u;
#pragma unroll 1
do {
v=ld_acquire_gpu(ps);
w=(tgt_w!=0u) ? ld_acquire_gpu(pw) : 0u;
if ((v<tgt_s||w<tgt_w)&&++polls==kGateMaxPolls) { pdl_wait(); atomicAdd(g_okc_gate_fb+0,1); v=tgt_s; w=tgt_w; }
} while (v<tgt_s||w<tgt_w);
fret=atomicAdd(fin_ctr+es,1);
}
if (lane==0) s_nlive=__popc(bal);
}
__syncthreads();
const int nlive=s_nlive;
float acc[16];
#pragma unroll
for (int i=0; i<16; ++i) acc[i]=0.f;
for (int g0=0; g0<nlive; g0+=2) {
uint4 r[2][2];
#pragma unroll
for (int k=0; k<2; ++k) {
if (g0+k<nlive) {
const uint4*p=reinterpret_cast<const uint4*>(y+(size_t)s_row[g0+k]*kKDim+c0);
r[k][0]=__ldcg(p);
r[k][1]=__ldcg(p+1);
} else {
r[k][0]=make_uint4(0u,0u,0u,0u);
r[k][1]=r[k][0];
}
}
#pragma unroll
for (int k=0; k<2; ++k) {
const uint32_t rw[8]={r[k][0].x,r[k][0].y,r[k][0].z,r[k][0].w,r[k][1].x,r[k][1].y,r[k][1].z,r[k][1].w};
float q=0.f;
#pragma unroll
for (int i=0; i<8; ++i) {
const float vlo=bf16lo(rw[i])*(__bfloat162float(__float2bfloat16_rn(1.f+bf16lo(wp[i])))),vhi=bf16hi(rw[i])*(__bfloat162float(__float2bfloat16_rn(1.f+bf16hi(wp[i]))));
q+=vlo*vlo+vhi*vhi;
}
q+=__shfl_xor_sync(0xffffffffu,q,16);
q+=__shfl_xor_sync(0xffffffffu,q,8);
q+=__shfl_xor_sync(0xffffffffu,q,4);
q+=__shfl_xor_sync(0xffffffffu,q,2);
q+=__shfl_xor_sync(0xffffffffu,q,1);
if (lane==0) s_q[k][warp]=q;
}
__syncthreads();
if (tid<2) {
float tt=0.f;
#pragma unroll
for (int w_=0; w_<8; ++w_) tt+=s_q[tid][w_];
s_rs[tid]=(g0+tid<nlive) ? s_g[g0+tid]*rsqrtf(tt*(1.f / kKDim)+kPostNormEps) : 0.f;
}
__syncthreads();
#pragma unroll
for (int k=0; k<2; ++k) {
const float rs=s_rs[k];
const uint32_t rw[8]={r[k][0].x,r[k][0].y,r[k][0].z,r[k][0].w,r[k][1].x,r[k][1].y,r[k][1].z,r[k][1].w};
#pragma unroll
for (int i=0; i<8; ++i) {
acc[2*i]+=(bf16lo(rw[i])*(__bfloat162float(__float2bfloat16_rn(1.f+bf16lo(wp[i])))))*rs;
acc[2*i+1]+=(bf16hi(rw[i])*(__bfloat162float(__float2bfloat16_rn(1.f+bf16hi(wp[i])))))*rs;
}
}
}
uint32_t o[8];
#pragma unroll
for (int i=0; i<8; ++i) o[i]=pack_bf16x2(acc[2*i],acc[2*i+1]);
uint4*dst=reinterpret_cast<uint4*>(out+(size_t)tok*kKDim+c0);
dst[0]=make_uint4(o[0],o[1],o[2],o[3]);
dst[1]=make_uint4(o[4],o[5],o[6],o[7]);
if (es>=0&&fret==s_ecnt[es]-1) { exp_ctr[es]=0; exp_ctr[OKC_MAX_GROUPS+es]=0; fin_ctr[es]=0; }
pdl_wait();
}
void launch_finalize_poll(const okc::Tensor&y,const okc::Tensor&pnw,const okc::Tensor&topk_w,const okc::Tensor&ids,
const int*local_start,int local_count,okc::Tensor&out,okc::Tensor&exp_ctr,okc::Tensor&fin_ctr) {
auto stream=okc::current_stream();
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)out.size(0));
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
""" + CU_reuse_shared_68 + r"""auto err=cudaLaunchKernelEx(&cfg,okc_finalize_poll_kernel,(const uint16_t*)y.data_ptr(),(const uint16_t*)pnw.data_ptr(),
topk_w.data_ptr<float>(),ids.data_ptr<int>(),local_start,local_count,(int)ids.numel(),
(uint16_t*)out.data_ptr(),exp_ctr.data_ptr<int>(),fin_ctr.data_ptr<int>());
TORCH_CHECK(err==cudaSuccess,"okc_finalize_poll launch failed: ",cudaGetErrorString(err));
""" + CU_okc_gate_fb_impl_207 + r"""void okc_finalize_poll_impl(okc::Tensor y,okc::Tensor pnw,okc::Tensor topk_w,okc::Tensor topk_ids,okc::Tensor out,
okc::Tensor local_start,int64_t local_count,okc::Tensor exp_ctr,okc::Tensor fin_ctr) {
TORCH_CHECK(out.size(1)==kKDim&&y.size(1)==kKDim,"okc_finalize_poll: H must be 4096");
TORCH_CHECK(topk_ids.numel()==out.size(0)*8&&topk_w.numel()==topk_ids.numel(),"okc_finalize_poll: ids / weights");
TORCH_CHECK(topk_ids.scalar_type()==okc::kInt32&&topk_w.scalar_type()==okc::kFloat32,"okc_finalize_poll: ids int32, weights fp32");
TORCH_CHECK(exp_ctr.numel()>=2*OKC_MAX_GROUPS&&fin_ctr.numel()>=OKC_MAX_GROUPS,"okc_finalize_poll: exp_ctr >= 64 ints, fin_ctr >= 32 ints");
TORCH_CHECK(y.size(0)>=topk_ids.numel(),"okc_finalize_poll: y rows");
TORCH_CHECK(local_start.scalar_type()==okc::kInt32&&local_start.numel()>=1,"okc_finalize_poll: local_start is an int32 device scalar");
launch_finalize_poll(y,pnw,topk_w,topk_ids,local_start.data_ptr<int>(),(int)local_count,out,exp_ctr,fin_ctr);
}
void okc_moe_fused_impl(okc::Tensor w13,okc::Tensor gs13,okc::Tensor x,okc::Tensor inter,
okc::Tensor w2,okc::Tensor gs2,okc::Tensor y,okc::Tensor grp_expert,okc::Tensor grp_count,
okc::Tensor grp_pairs,okc::Tensor n_groups,okc::Tensor topk_ids,okc::Tensor ctr,
okc::Tensor exp_ctr,int64_t grid,int64_t pairs,int64_t wait_entry,int64_t self_route,
okc::Tensor local_start,int64_t local_count,okc::Tensor cls13,okc::Tensor cls2) {
TORCH_CHECK(pairs==1||pairs==2,"okc_moe_fused: pairs must be 1 or 2");
TORCH_CHECK(cls13.scalar_type()==okc::kByte&&cls2.scalar_type()==okc::kByte&&cls13.numel()==w13.size(0)*512*2&&cls2.numel()==w2.size(0)*256*4,"okc_moe_fused: sc6 width tables uint8 [E, 512, 2] / [E, 256, 4]");
TORCH_CHECK(!self_route||topk_ids.numel()<=kRouteMaxIds,"okc_moe_fused: self-routing serves <= 2048 route ids");
TORCH_CHECK(exp_ctr.numel()>=OKC_MAX_GROUPS,"okc_moe_fused: expert counters");
TORCH_CHECK(local_start.scalar_type()==okc::kInt32&&local_start.numel()>=1,"okc_moe_fused: local_start is an int32 device scalar");
const int we=(int)wait_entry,sr=(int)self_route,lc=(int)local_count;
const int*ls=local_start.data_ptr<int>();
if (pairs==1) {
if (topk_ids.numel()<=kSvcAllMaxTokens*8)
launch_svc<1,true,true>(w13,gs13,x,inter,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,we,sr,topk_ids,ls,lc,w2,gs2,y,exp_ctr,cls13,cls2);
else
launch_svc<1,true,false>(w13,gs13,x,inter,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,we,sr,topk_ids,ls,lc,w2,gs2,y,exp_ctr,cls13,cls2);
} else
TORCH_CHECK(false,"okc_moe_fused (bind TU): pairs must be 1 (the service kernel); the pairs-2 small kernel stays on the layer's main TU");
}
"""
_o16_BIND_CPP=(
CU_reuse_scalar_type_8
 + (
r"""void okc_finalize_poll_impl(okc::Tensor y,okc::Tensor pnw,okc::Tensor topk_w,okc::Tensor topk_ids,okc::Tensor out,okc::Tensor local_start,int64_t local_count,okc::Tensor exp_ctr,okc::Tensor fin_ctr);
""" +
CUDA_TPL_56 +
r"""void okc_moe_fused_impl(okc::Tensor w13,okc::Tensor gs13,okc::Tensor x,okc::Tensor inter,okc::Tensor w2,okc::Tensor gs2,okc::Tensor y,okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,okc::Tensor n_groups,okc::Tensor topk_ids,okc::Tensor ctr,okc::Tensor exp_ctr,int64_t grid,int64_t pairs,int64_t wait_entry,int64_t self_route,okc::Tensor local_start,int64_t local_count,okc::Tensor cls13,okc::Tensor cls2);
void okc_finalize_poll(torch::Tensor y,torch::Tensor pnw,torch::Tensor topk_w,torch::Tensor topk_ids,torch::Tensor out,torch::Tensor local_start,int64_t local_count,torch::Tensor exp_ctr,torch::Tensor fin_ctr) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_finalize_poll_impl(okc_ref(y),okc_ref(pnw),okc_ref(topk_w),okc_ref(topk_ids),okc_ref(out),okc_ref(local_start),local_count,okc_ref(exp_ctr),okc_ref(fin_ctr)); }
void okc_moe_fused(torch::Tensor w13,torch::Tensor gs13,torch::Tensor x,torch::Tensor inter,torch::Tensor w2,torch::Tensor gs2,torch::Tensor y,torch::Tensor grp_expert,torch::Tensor grp_count,torch::Tensor grp_pairs,torch::Tensor n_groups,torch::Tensor topk_ids,torch::Tensor ctr,torch::Tensor exp_ctr,int64_t grid,int64_t pairs,int64_t wait_entry,int64_t self_route,torch::Tensor local_start,int64_t local_count,torch::Tensor cls13,torch::Tensor cls2) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_fused_impl(okc_ref(w13),okc_ref(gs13),okc_ref(x),okc_ref(inter),okc_ref(w2),okc_ref(gs2),okc_ref(y),okc_ref(grp_expert),okc_ref(grp_count),okc_ref(grp_pairs),okc_ref(n_groups),okc_ref(topk_ids),okc_ref(ctr),okc_ref(exp_ctr),grid,pairs,wait_entry,self_route,okc_ref(local_start),local_count,okc_ref(cls13),okc_ref(cls2)); }
"""
)
)
def _o16_okc_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_o16_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_o16_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=os.environ.get('TORCH_EXTENSIONS_DIR')or os.path.join(os.path.expanduser('~'),'.cache','torch_extensions', f"py{_o16_sys.version_info[0]}{_o16_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=os.path.join(root,full)
  os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_o16_tempfile.mkdtemp(prefix=f'{name}_')
 return _o16_torch_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
def _o16_build_bind():
 t0=_o16_time.perf_counter()
 ext=_o16_okc_load_inline(name='okc_c66i_moebind_r20',cpp_sources=[_o16_BIND_CPP],cuda_sources=[_o16_BIND_CUDA],functions=['okc_moe_fused','okc_finalize_poll','okc_gate_fb'],with_cuda=True,extra_cflags=['-std=c++20','-O3'],extra_cuda_cflags=['-std=c++20','-O3','-gencode','arch=compute_90a,code=sm_90a'],verbose=False)
 print(f'[c66i bind16] load_inline compiled in {_o16_time.perf_counter() - t0:.1f} s')
 return ext
def _o16_scales_ok(sf):
 b=sf.view(torch.uint8)
 return bool((b&128==0).all()and(b&120!=0).all()and(b&127!=127).all())
def _o16_fw5_check(word,nib):
 M=2176876992
 wn=torch.roll(word,shifts=-1,dims=2)
 regs=(word&M,word<<4&M,word<<6&2160099520|word>>2&16777472,(word>>6|(wn&63)<<26)&M)
 s=nib>>3&1
 m=nib&7
 ok=True
 for r,(lo,hi)in zip(regs,((0,1),(4,5),(2,3),(6,7))):
  e=s[...,lo]<<15|m[...,lo]<<6|s[...,hi]<<31|m[...,hi]<<22
  ok=ok and bool(torch.equal(r,e))
 return ok
def _o16_x18_lut(device):
 key=str(device)
 if key not in _o16_X18_LUTS:
  T=torch.tensor(_o16_X18_T,dtype=torch.int64,device=device)
  v=torch.arange(256,dtype=torch.int64,device=device)
  lut=torch.zeros((16,256,4),dtype=torch.int64,device=device)
  for b in range(16):
   for i in range(8):
    lut[b]^=(v>>i&1).view(256,1)*T[8*b+i]
  _o16_X18_LUTS[key]=lut
 return _o16_X18_LUTS[key]
def _o16_x18_code(word):
 lut=_o16_x18_lut(word.device)
 v=word.permute(0,1,3,2)
 s=torch.zeros_like(v)
 for b in range(16):
  s^=lut[b][v[...,b//4]>>8*(b%4)&255]
 return s.permute(0,1,3,2)
def _o16_x18_check(word,nib):
 M=2176876992
 FULL=4294967295
 w=[word[:,:,t,:]for t in range(4)]
 def fsr(lo,hi,k):
  return(lo>>k|hi<<32-k&FULL)&FULL
 def prmt(x,y,sel):
  b=[x>>8*i&255 for i in range(4)]+[y>>8*i&255 for i in range(4)]
  r=b[sel&7]
  for i in range(1,4):
   r=r|b[sel>>4*i&7]<<8*i
  return r
 f23,f32=(fsr(w[2],w[3],18),fsr(w[3],w[2],18))
 regs=(w[0]&M,w[1]&M,w[2]&M,w[3]&M,fsr(w[0],w[1],20)&M,fsr(w[1],w[0],20)&M,fsr(w[2],w[3],22)&M,fsr(w[3],w[2],22)&M,w[0]<<6&M,w[1]<<6&M,w[2]<<4&M,w[3]<<4&M,(f23^w[0]<<2)&M,(f23^prmt(w[0],w[3],24899))&M,(f32^w[1]<<2)&M,(f32^prmt(w[1],w[2],25409))&M)
 s=nib>>3&1
 m=nib&7
 ok=True
 for k,r in enumerate(regs):
  t,(lo,hi)=(k//4,((0,1),(4,5),(2,3),(6,7))[k%4])
  e=s[:,:,t,:,lo]<<15|m[:,:,t,:,lo]<<6|s[:,:,t,:,hi]<<31|m[:,:,t,:,hi]<<22
  ok=ok and bool(torch.equal(r,e))
 return ok
def _o16_x18_repack_expert(w,sf):
 N,K2=w.shape
 K=2*K2
 R,C=(N//16,K//16)
 nib=torch.stack((w&15,w>>4),dim=-1).view(N,K)
 nib=nib.view(R,2,8,64,4,4,4).permute(0,3,5,2,4,1,6)
 nib=nib.reshape(R,C,32,8).to(torch.int64)
 sign=nib>>3&1
 mag=nib&7
 word=mag[...,0]<<6|sign[...,0]<<15|mag[...,1]<<22|sign[...,1]<<31|mag[...,4]<<2|sign[...,4]<<11|mag[...,5]<<18|sign[...,5]<<27|mag[...,2]&3|sign[...,2]<<9|mag[...,2]>>2<<10|(mag[...,3]&3)<<16|sign[...,3]<<25|mag[...,3]>>2<<26|mag[...,6]<<12|sign[...,6]<<21|mag[...,7]<<28
 word=word.view(R,64,4,32)
 word=word|torch.roll(sign[...,7].view(R,64,4,32),shifts=1,dims=2)<<5
 ok=_o16_fw5_check(word,nib.view(R,64,4,32,8))
 word=_o16_x18_code(word)
 ok=ok and _o16_x18_check(word,nib.view(R,64,4,32,8))
 word=word.reshape(R,C,32)
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 words=word.view(R,64,4,32).permute(0,1,3,2).reshape(R,64,128)
 wbytes=words.contiguous().view(torch.uint8).view(R,64,512)
 sb=(sf.view(torch.uint8)&127).view(R,2,8,64,4).permute(0,3,2,4,1).reshape(R,64,64)
 return(torch.cat((wbytes,sb.contiguous()),dim=-1).contiguous(),ok)
def _o16_x18_recode_inplace(dst,w,sf):
 E=w.shape[0]
 v=dst.view(E,w.shape[1]//16,64,_O16_MOE_STEP_BYTES)
 ok=True
 for e in range(E):
  out_e,ok_e=_o16_x18_repack_expert(w[e],sf[e])
  v[e].copy_(out_e)
  ok=ok and ok_e
  del out_e
  torch.cuda.empty_cache()
 return ok
def _o16_sc6_pack_width(nib,field,steps,W):
 E,R,Q,P=(field.shape[0],field.shape[1],field.shape[2],field.shape[3])
 tailw=1<<W-5
 kbit=(W*torch.arange(8,device=field.device)).view(1,1,1,1,1,8)
 val=((field&(1<<W)-1)<<kbit).sum(dim=-1)
 wbytes=torch.stack([val>>8*i&255 for i in range(4)],dim=-1).to(torch.uint8)
 tbytes=torch.stack([val>>32+8*i&255 for i in range(tailw)],dim=-1).to(torch.uint8)
 word=wbytes.reshape(E,R,Q,P,4*32)
 tail=tbytes.reshape(E,R,Q,P,tailw*32)
 piece=torch.cat((nib,word,tail),dim=-1)
 pb=2176+32*tailw
 piece=torch.nn.functional.pad(piece,(0,4*_O16_STEP_BYTES-pb))
 return piece.reshape(E,R,Q,steps*_O16_STEP_BYTES)
def _o16_sc6_bank(pk,steps):
 E,R=(pk.shape[0],pk.shape[1])
 Q,P=(64//steps,steps//4)
 v=pk.view(E,R,Q,P,4,_O16_STEP_BYTES)
 nib=v[...,:512].reshape(E,R,Q,P,2048)
 sc=v[...,512:].reshape(E,R,Q,P,4,32,2).to(torch.int64)
 mn=sc.amin(dim=(3,4,5,6))
 inw=mn>=64
 W=torch.full_like(mn,6).to(torch.uint8)
 scp=sc.permute(0,1,2,3,5,4,6).reshape(E,R,Q,P,32,8)
 out=_o16_sc6_pack_width(nib,scp-64,steps,6)
 return(out.reshape(E,R,64,_O16_STEP_BYTES).contiguous(),W.contiguous(),inw)
def _o16_unsc6_bank(sc,W,steps):
 E,R=(sc.shape[0],sc.shape[1])
 Q,P=(64//steps,steps//4)
 v=sc.view(E,R,Q,steps*_O16_STEP_BYTES)
 decs=[]
 for w in(6,):
  base=128-(1<<w)
  tailw=1<<w-5
  pb=2176+32*tailw
  pieces=v.reshape(E,R,Q,P,4*_O16_STEP_BYTES)[...,:pb]
  nib=pieces[...,:2048].reshape(E,R,Q,P,4,512)
  wb=pieces[...,2048:2176].reshape(E,R,Q,P,32,4).to(torch.int64)
  word=sum((wb[...,i]<<8*i for i in range(4)))
  tb=pieces[...,2176:pb].reshape(E,R,Q,P,32,tailw).to(torch.int64)
  tail=sum((tb[...,i]<<8*i for i in range(tailw)))
  val=word|tail<<32
  kb=(w*torch.arange(8,device=sc.device)).view(1,1,1,1,1,8)
  fld=(val[...,None]>>kb&(1<<w)-1)+base
  sb=fld.reshape(E,R,Q,P,32,4,2).permute(0,1,2,3,5,4,6).reshape(E,R,Q,P,4,64).to(torch.uint8)
  dec=torch.cat((nib,sb),dim=-1).reshape(E,R,Q,steps*_O16_STEP_BYTES)
  decs.append(dec)
 out=decs[0]
 return out.reshape(E,R,64,_O16_STEP_BYTES).contiguous()
def _o16_scb_bank(pk,steps):
 E=pk.shape[0]
 out=torch.empty_like(pk)
 Ws,inws=([],[])
 for e in range(E):
  o,W,inw=_o16_sc6_bank(pk[e:e+1],steps)
  out[e].copy_(o[0])
  Ws.append(W)
  inws.append(inw)
  del o
 torch.cuda.empty_cache()
 return(out,torch.cat(Ws,0).contiguous(),torch.cat(inws,0))
def _o16_scb_inverse_ok(sc,W,steps,ref):
 E=sc.shape[0]
 ok=True
 for e in range(E):
  ok=ok and bool(torch.equal(_o16_unsc6_bank(sc[e:e+1],W[e:e+1],steps),ref[e:e+1]))
 torch.cuda.empty_cache()
 return ok
def _o16_workspace(state,tokens,device):
 ws=state['ws'].get(tokens)
 if ws is None:
  size_n=state['bank']['size_n']
  gemm1_n=2*size_n
  ws={'cache2':torch.empty((tokens*_O16_TOP_K,size_n),device=device,dtype=torch.bfloat16),'cache13':torch.empty((tokens*_O16_TOP_K*max(gemm1_n,_O16_D_EXPERT),),device=device,dtype=torch.bfloat16)}
  if tokens<=_O16_SLICED_UNPOOL_MAX_TOKENS:
   ws['unpool']=torch.zeros((tokens,_O16_HIDDEN),device=device,dtype=torch.bfloat16)
  bs=_o16_block_size_m(tokens)
  numel=tokens*_O16_TOP_K
  sorted_len=-(-(numel+_O16_LOCAL_EXPERTS*(bs-1))//bs)*bs
  ws['sorted_ids']=torch.empty((sorted_len,),dtype=torch.int32,device=device)
  ws['expert_ids']=torch.empty((sorted_len//bs,),dtype=torch.int32,device=device)
  ws['n_padded']=torch.empty((1,),dtype=torch.int32,device=device)
  ws['grp_expert']=torch.empty((_O16_MOE_MAX_GROUPS,),dtype=torch.int32,device=device)
  ws['grp_count']=torch.empty((_O16_MOE_MAX_GROUPS,),dtype=torch.int32,device=device)
  ws['grp_pairs']=torch.empty((_O16_MOE_MAX_GROUPS*_O16_MOE_MAX_PAIRS,),dtype=torch.int32,device=device)
  ws['n_groups']=torch.empty((1,),dtype=torch.int32,device=device)
  state['ws'][tokens]=ws
 return ws
def _o16_block_size_m(num_tokens):
 return _O16_BLOCK_SIZE_M_SMALL if num_tokens<_O16_BLOCK_SIZE_M_SWITCH else _O16_BLOCK_SIZE_M_LARGE
def _o16_dequant_torch(w,sf,gs):
 codes=torch.stack((w&15,w>>4),dim=-1).view(w.shape[0],-1).long()
 grid=torch.tensor(_o16_E2M1,dtype=torch.float32,device=w.device)
 mag=grid[codes&7]
 vals=torch.where(codes&8!=0,-mag,mag)
 return vals*(sf.float()*gs.float()).repeat_interleave(16,dim=-1)
def _o16_rel_l2(a,b):
 return float((a.float()-b.float()).norm()/b.float().norm().clamp(min=1e-12))
_O16_BACKEND='ours16'
_O16_TOKENS=(16,)
_O16_BUILD={}
def _o16_build_run():
 try:
  _O16_BUILD['ext']=_o16_build_bind()
 except BaseException as exc:
  _O16_BUILD['exc']=exc
_O16_BUILD_THREAD=_o16_threading.Thread(target=_o16_build_run,name='o16-build-bind',daemon=True)
_O16_BUILD_THREAD.start()
def _o16_ext():
 _O16_BUILD_THREAD.join()
 if 'exc' in _O16_BUILD:
  raise _O16_BUILD['exc']
 return _O16_BUILD['ext']
def _o16_experts16(x,topk_weights,topk_ids,local_start,o,ws):
 bank=o['bank']
 num_tokens,size_k=x.shape
 topk_weights=topk_weights.to(torch.float32).contiguous()
 numel=num_tokens*_O16_TOP_K
 inter=ws['cache2']
 y=torch.empty((numel,size_k),dtype=torch.bfloat16,device=x.device)
 grid,ctr,ectr=(bank['grid'],o['moe_unit_ctr'],o['exp_ctr'])
 sr=1 if numel<=_O16_MOE_SELF_ROUTE_MAX_IDS else 0
 gs13,gs2=(bank['gs13_eff'],bank['gs2_eff'])
 ge,gc,gp,ng=(ws['grp_expert'],ws['grp_count'],ws['grp_pairs'],ws['n_groups'])
 ext=o['ext']
 ext.okc_moe_fused(bank['w13_sc'],gs13,x,inter,bank['w2_sc'],gs2,y,ge,gc,gp,ng,topk_ids,ctr,ectr[:_O16_MOE_MAX_GROUPS],grid,1,1,sr,local_start,_O16_LOCAL_EXPERTS,bank['c13'],bank['c2'])
 out=torch.empty((num_tokens,size_k),device=x.device,dtype=torch.bfloat16)
 ext.okc_finalize_poll(y,o['post_expert_w_raw'],topk_weights,topk_ids,out,local_start,_O16_LOCAL_EXPERTS,ectr,o['fin_ctr'])
 return out
def _o16_pick(moe,state,T):
 o=state.get('ours')
 return _O16_BACKEND if T in _O16_TOKENS and o is not None and o.get('ok')else moe
def _o16_bank(weights,device):
 w13,w2=(weights['w13'],weights['w2'])
 if w13.shape[0]!=_O16_LOCAL_EXPERTS or w2.shape[0]!=_O16_LOCAL_EXPERTS or w13.shape[1]!=2*_O16_D_EXPERT or(w13.shape[2]*2!=_O16_D_EXPERT)or(w2.shape[1]!=_O16_D_EXPERT)or(w2.shape[2]*2!=_O16_D_EXPERT):
  return(None, f'unexpected expert shapes {tuple(w13.shape)} / {tuple(w2.shape)}')
 if not(_o16_scales_ok(weights['w13_sf'])and _o16_scales_ok(weights['w2_sf'])):
  return(None,'scale codes outside the non-negative normal range')
 t0=_o16_time.perf_counter()
 x13=torch.empty((w13.shape[0],w13.shape[1]//16,64,_O16_MOE_STEP_BYTES),dtype=torch.uint8,device=device)
 x2=torch.empty((w2.shape[0],w2.shape[1]//16,64,_O16_MOE_STEP_BYTES),dtype=torch.uint8,device=device)
 x18_ok=_o16_x18_recode_inplace(x13,w13,weights['w13_sf'])and _o16_x18_recode_inplace(x2,w2,weights['w2_sf'])
 if not x18_ok:
  return(None,'x18 recode: exact decode FAIL')
 sc13,c13,in13=_o16_scb_bank(x13,32)
 sc2,c2,in2=_o16_scb_bank(x2,16)
 sc_ok=bool(in13.all()and in2.all()and _o16_scb_inverse_ok(sc13,c13,32,x13)and _o16_scb_inverse_ok(sc2,c2,16,x2))
 n13,n2=((int(in13.sum()),in13.numel()),(int(in2.sum()),in2.numel()))
 del x13,x2
 torch.cuda.empty_cache()
 if not sc_ok:
  return(None, f'coded bank: streams in the window {n13[0]} / {n13[1]} and {n2[0]} / {n2[1]}, or the exact inverse FAIL')
 sms=torch.cuda.get_device_properties(device).multi_processor_count
 bank={'w13_sc':sc13,'w2_sc':sc2,'c13':c13,'c2':c2,'gs13_eff':(weights['w13_gs'].float()*float(2**22)).contiguous(),'gs2_eff':(weights['w2_gs'].float()*float(2**22)).contiguous(),'grid':3*sms,'sms':sms,'size_n':w13.shape[1]//2}
 torch.cuda.synchronize()
 return(bank, f'x18 + coded bank exact, streams in the window {n13[0]} / {n13[1]} and {n2[0]} / {n2[1]} ({_o16_time.perf_counter() - t0:.1f} s)')
def _o16_moe_ref(x,ids,tw,ls,weights):
 out=torch.zeros(x.shape,dtype=torch.float32,device=x.device)
 loc=(ids.long()-ls)%_O16_N_EXPERTS
 pw=1.0+weights['post_expert_norm'].float()
 for e in torch.unique(loc).tolist():
  if not 0<=e<_O16_LOCAL_EXPERTS:
   continue
  tok,slot=(loc==e).nonzero(as_tuple=True)
  h=x[tok].float()@_o16_dequant_torch(weights['w13'][e],weights['w13_sf'][e],weights['w13_gs'][e]).T
  inter=F.silu(h[:,:_O16_D_EXPERT])*h[:,_O16_D_EXPERT:]
  y=inter@_o16_dequant_torch(weights['w2'][e],weights['w2_sf'][e],weights['w2_gs'][e]).T*pw
  y=y*torch.rsqrt(y.pow(2).mean(-1,keepdim=True)+_O16_POST_NORM_EPS)
  out.index_add_(0,tok,y*tw[tok,slot,None])
 return out
def _o16_cases(weights,device):
 gen=torch.Generator(device=device).manual_seed(20)
 cases=[]
 for ls in(0,96):
  x=torch.randn((16,_O16_D_EXPERT),generator=gen,device=device).to(torch.bfloat16)
  score=torch.rand((16,_O16_N_EXPERTS),generator=gen,device=device)
  score[:,ls:ls+_O16_LOCAL_EXPERTS]*=3.0
  ids=score.topk(_O16_TOP_K,dim=1).indices.to(torch.int32).contiguous()
  tw=torch.rand((16,_O16_TOP_K),generator=gen,device=device)
  tw=(tw/tw.sum(-1,keepdim=True)).float().contiguous()
  cases.append((x,ids,tw,torch.tensor([ls],dtype=torch.int32,device=device),_o16_moe_ref(x,ids,tw,ls,weights)))
 return cases
def _o16_pre(weights):
 device=weights['qkv_gate'].device
 bank,why=_o16_bank(weights,device)
 if bank is None:
  return(None,why)
 o={'bank':bank,'post_expert_w_raw':weights['post_expert_norm'].detach().to(torch.bfloat16).contiguous().clone(),'fin_ctr':torch.zeros((_O16_MOE_MAX_GROUPS,),dtype=torch.int32,device=device),'moe_unit_ctr':torch.zeros((6,),dtype=torch.int32,device=device),'exp_ctr':torch.zeros((8256,),dtype=torch.int32,device=device),'ws':{},'ok':False}
 o['ws16']=_o16_workspace(o,16,device)
 o['cases']=_o16_cases(weights,device)
 torch.cuda.synchronize()
 return(o,why)
def _o16_selftest(o,cases):
 ws=o['ws16']
 worst,msgs,got=(0.0,[],None)
 for x,ids,tw,ls_t,ref in cases:
  got=_o16_experts16(x,tw,ids,ls_t,o,ws).clone()
  torch.cuda.synchronize()
  ctr_ok=bool((o['moe_unit_ctr']==0).all())and bool((o['exp_ctr'][:2*_O16_MOE_MAX_GROUPS]==0).all())and bool((o['fin_ctr']==0).all())
  err=_o16_rel_l2(got,ref)
  worst=max(worst,err)
  fin=bool(torch.isfinite(got).all())
  if not(fin and err<0.01 and ctr_ok):
   return(False, f'local start {int(ls_t)}: rel L2 {err:.2e} vs the fp32 reference, finite {fin}, counters reset {ctr_ok}')
  again=_o16_experts16(x,tw,ids,ls_t,o,ws)
  torch.cuda.synchronize()
  if not torch.equal(again,got):
   return(False, f'local start {int(ls_t)}: a second call differs')
  msgs.append(f'local start {int(ls_t)} rel L2 {err:.1e}')
 x,ids,tw,ls_t,_=cases[-1]
 s=torch.cuda.Stream()
 s.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(s):
  _o16_experts16(x,tw,ids,ls_t,o,ws)
 torch.cuda.current_stream().wait_stream(s)
 torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=s):
  o_g=_o16_experts16(x,tw,ids,ls_t,o,ws)
 torch.cuda.synchronize()
 same=True
 for _ in range(3):
  g.replay()
  torch.cuda.synchronize()
  same=same and bool(torch.equal(o_g,got))
 del g
 torch.cuda.empty_cache()
 if not same:
  return(False,'the captured node is not replay-identical to its eager run')
 return(True, f"T 16 vs the fp32 reference: {'; '.join(msgs)} (worst {worst:.1e}); counters reset; a second call equal; replay-identical")
def _graft_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if gate is None:
  P,S=dense(o_in,state['o'],T,state,'o')
 else:
  P,S=dense_ng(o_in,gate,state['o'],T,state)
 if not _graft_boundary(P,S,T,data['stream'],state,False,s1,h,router_out=hr):
  _boundary1[T,](P,S,T,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,hr,WRITE_ROUTER=T<=8,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 moe=_o16_pick(moe,state,T)
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 use_o16=moe==_O16_BACKEND
 if not(use_marlin or use_ma or use_o16):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _graft_al(pooled,logits,xm,ids,wts,lids)
  if T in(16,32):
   nw,parts={16:(8,1),32:(8,1)}[T]
   _sl_tile_route[T,parts+1](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,EARLY=False,MODE=0,PARTS=parts,PRELOAD=True,num_warps=nw,launch_pdl=True)
  else:
   _graft_route[T,2](pooled,logits,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=True,EARLY=_GRAFT_ROUTE_EARLY,PACKED=1 if T>32 else 0,num_warps=4 if T>32 else 1,launch_pdl=True)
 elif S==1 and P.shape[-1]==4608 and(P.dtype==torch.float32):
  allp=P.view(T,4608)
  _graft_al(allp,xm,ids,wts,lids)
  if T in(16,32):
   nw,parts={16:(8,1),32:(8,1)}[T]
   _sl_tile_route[T,parts+1](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=False,MODE=0,PARTS=parts,PRELOAD=True,num_warps=nw,launch_pdl=True)
  else:
   _graft_route[T,2](allp,allp,allp,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,SPLIT=False,EARLY=_GRAFT_ROUTE_EARLY,PACKED=1 if T>32 else 0,num_warps=4 if T>32 else 1,launch_pdl=True)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=False,num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_o16:
  m=_o16_experts16(xm,wts,ids,data['local_start'],state['ours'],state['ours']['ws16'])
 elif use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if not _graft_boundary(P,S,T,s1,state,True,s2,out,nu=nu):
  _boundary2[T,](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],state['g_next'],s2,out,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T),LD=P.stride(-2))
 return(out,s2,ids)
def _o16_vj_after_attention(data,state,o_in,gate,T):
 dev=o_in.device
 f32=dict(device=dev,dtype=torch.float32)
 gv=state.get('gluev2',{})
 v2=gv.get(T,gv.get(_bucket(T),False))if FORCE_GLUEV2 is None else FORCE_GLUEV2
 s1=torch.empty((T,HIDDEN),**f32)
 h=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 hr=torch.empty((T,HIDDEN),**f32)if T<=8 else None
 if v2:
  a_out=torch.empty((T,HIDDEN),**f32)
  sums=torch.zeros((T,4),**f32)
  BN,BT,BK=(64,16 if T<=16 else 32,128)
  _gemm_o[HIDDEN//BN,triton.cdiv(T,BT)](o_in,gate,state['o'],a_out,sums,data['stream'],state['gate1'],state['gate1'],T,HIDDEN,K=1024,BN=BN,BT=BT,BK=BK,NORMGATE=gate is not None,num_warps=4,num_stages=3)
  BC1=2048
  _bnd1_apply[T,HIDDEN//BC1](a_out,sums,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,N=HIDDEN,BC=BC1,num_warps=8)
 else:
  if gate is None:
   P,S=dense(o_in,state['o'],T,state,'o')
  else:
   P,S=dense_ng(o_in,gate,state['o'],T,state)
  _boundary1[T,](P,S,T,data['stream'],state['gate1'],state['gate1'],state['g_preffn'],s1,h,hr,WRITE_ROUTER=T<=8,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if T<=8 and v2:
  _router_input_norm[T,](s1,state['g_preffn'],hr,num_warps=8)
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 P,S=_pool_router_fp32(h,hr,T,state,ppick)
 ids=torch.empty((T,8),device=dev,dtype=torch.int32)
 lids=torch.empty((T,8),device=dev,dtype=torch.int32)
 wts=torch.empty((T,8),**f32)
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 moe=_o16_pick(moe,state,T)
 use_marlin=moe=='marlin'
 use_ma=moe=='agent'
 use_o16=moe==_O16_BACKEND
 if not(use_marlin or use_ma or use_o16):
  raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
 xm=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
 if S==-1:
  pooled,logits=P
  _route_split[T,](pooled,logits,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=not(use_marlin or use_ma or use_o16),num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 elif v2:
  pool=torch.empty((T,D_EXPERT),**f32)
  psum=torch.zeros((T,),**f32)
  BCR=1024
  _route_a[T,D_EXPERT//BCR](P,S,T,state['bias'],ids,wts,data['local_start'],lids,pool,psum,BC=BCR,num_warps=8)
  _route_b[T,D_EXPERT//BCR](pool,psum,state['g_preexp'],xm,BC=BCR,PERMUTED=not(use_marlin or use_ma or use_o16),num_warps=8)
 else:
  _route[T,](P,S,T,state['bias'],state['g_preexp'],ids,wts,xm,data['local_start'],lids,PERMUTED=not(use_marlin or use_ma or use_o16),num_warps=8,USE_PDL=_pdl(T),launch_pdl=_pdl(T))
 if use_o16:
  m=_o16_experts16(xm,wts,ids,data['local_start'],state['ours'],state['ours']['ws16'])
 elif use_ma:
  m=torch.empty((T,D_EXPERT),device=dev,dtype=torch.bfloat16)
  ext=_moe(T,state)
  if MOE_HAS_PDL:
   ext.okc_set_pdl(1 if _pdl(T)else 0)
  for m0 in range(0,T,_MA_MMAX):
   m1=min(T,m0+_MA_MMAX)
   ext.okc_run(state['ma_w'],state['ma_scratch'],xm[m0:m1],lids[m0:m1],wts[m0:m1],m[m0:m1],0,32,state['nsm'])
 elif use_marlin:
  m=_marlin_experts(xm,wts,lids,state)
 wu=state['unpool_slice']if T<=8 else state['unpool']
 P,S=dense(m,wu,T,state,'un')
 nu=wu.shape[0]
 s2=torch.empty((T,HIDDEN),**f32)
 out=torch.empty((T,HIDDEN),device=dev,dtype=torch.bfloat16)
 if v2:
  fbuf=torch.zeros((T,HIDDEN),**f32)
  sums2=torch.zeros((T,4),**f32)
  BC2=1024
  _bnd2_sums[T,HIDDEN//BC2](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],fbuf,sums2,BC=BC2,num_warps=8,LD=P.stride(-2))
  _bnd2_apply[T,HIDDEN//BC2](fbuf,sums2,s1,state['gate2'],state['gate2'],state['g_next'],s2,out,N=HIDDEN,BC=BC2,num_warps=8)
 else:
  _boundary2[T,](P,S,T,nu,s1,state['gate2'],state['gate2'],state['g_postffn'],state['g_next'],s2,out,num_warps=state.get('compose_boundary_warps',{}).get(T,16),USE_PDL=_pdl(T),launch_pdl=_pdl(T),LD=P.stride(-2))
 return(out,s2,ids)
_vj_after_attention=_o16_vj_after_attention
_o16_prior_prepare=prepare
def prepare(weights):
 t0=_o16_time.perf_counter()
 try:
  o,why=_o16_pre(weights)
 except Exception as exc:
  o,why=(None, f'pre: {type(exc).__name__}: {str(exc)[:300]}')
 t1=_o16_time.perf_counter()
 st=_o16_prior_prepare(weights)
 t2=_o16_time.perf_counter()
 if o is not None:
  try:
   o['ext']=_o16_ext()
   t3=_o16_time.perf_counter()
   ok,msg=_o16_selftest(o,o.pop('cases'))
   o['ok']=bool(ok)
   why= f'{why}; the TU joined {t3 - t2:.1f} s after the body; {msg}'
  except Exception as exc:
   o['ok']=False
   why= f'{why}; finish: {type(exc).__name__}: {str(exc)[:300]}'
  o.pop('cases',None)
 so=st.get('ours')or{}
 st['ours']=so
 if o is not None and o.get('ok'):
  so.update(o)
 st['ours_why']=why
 cge=st.get('compose_graft_enabled',{})or{}
 print(f"[o16] T 16 expert backend {_O16_BACKEND}: {('ON' if so.get('ok') else 'OFF (the agent backend)')}: {why}; before the body {t1 - t0:.1f} s, the body {t2 - t1:.1f} s, after {_o16_time.perf_counter() - t2:.1f} s; the T 16 chain {('graft' if cge.get(16) else 'base')} (compose_graft_enabled[16] {cge.get(16)})",flush=True)
 torch.cuda.synchronize()
 return st
import hashlib as _r5_hashlib
import os as _r5_os
import sys as _r5_sys
import tempfile as _r5_tempfile
import time as _r5_time
from torch.utils.cpp_extension import load_inline as _r5_cpp_load_inline
_R5_CUDA_WL8=True
_R5_CUDA_WL8_MIN_BATCH=16
_R5_CUDA_WL8_MAX_BATCH=33
_R5_WL8_TICKETS=4096
_R5_LOG2E=1.4426950408889634
_R5_RMS_EPS=1e-05
_R5_ATTN_PDL=True
_R5_ROPE_THETA=500000.0
_R5_T=(128,256)
_R5_WL8_WR={2:1088,3:704,4:576,8:320,16:192}
_R5_WL8_CUDA_SRC=CU_shared_249 + r"""#define WL_NST 8
#define WL_MERGE 1
#define WL_PROLOGUE 1
#define WL_CONSUME 1
#define WL_DBG 0
#define WL_QRELOAD 1
#define WL_PWARPS 4
#define WL_TRACK 1
#define WL_STAMP 0
#define WL_HALF 1
#define WL_TD 2
#define WL_TKB32 0
#define WL_NCW_K 3
#define WL_FASTMAX 0
#define WL_TKF 0
#define WL_PCV 0
#define WL_PDLM 0
#define WL_OCC 1
#define WL_ABL 0
#define WL_TKE 1
#define WL_TMA 0
#define WL_OWN 2
#define WL_MLB 1
#define WL_TKS 0
#define WL_SMR 0
#define WL_SMRC 128
#define WL_MRG8 2
#define WL_CMB 1
#define WL_DSM 1
#define WL_TDT 0
#define WL_H1 0
namespace {
constexpr int WL_PT=32*WL_PWARPS;
constexpr int WL_NCW=WL_NCW_K;
constexpr int WL_CT=128*WL_NCW;
constexpr int WL_NV16=WL_PCV ? WL_NST : WL_NCW;
constexpr int WL_NT=WL_CT+WL_PT;
constexpr int WL_GK=64;
constexpr int WL_RT=64;
constexpr int WL_XS=72;
constexpr int WL_LMAX=8;
constexpr int WL_RB=WL_HALF ? 64 : 128;
constexpr int WL_SLOT=2*WL_GK*WL_RB;
constexpr int WL_TDE=WL_TD ? WL_TD : WL_NST-1;
__device__ __forceinline__ int wl_swz(int row,int chunk) { return WL_HALF ? (chunk ^ ((row>>1)&3)) : (chunk ^ (row&7)); }
template<int CS>constexpr int wl_per() { return (2047+WL_LMAX+CS-1) / CS; }
template<int CS>constexpr int wl_wr() { return ((wl_per<CS>()+WL_GK-1) / WL_GK)*WL_GK; }
template<int CS>constexpr int wl_ng() { return wl_wr<CS>() / WL_GK; }
template<int CS>constexpr int wl_rpc() { return (WL_RT+CS-1) / CS; }
struct WParams {
""" + CU_shared_168 + r"""float*__restrict__ ws;
unsigned*__restrict__ tk;
int pdl;
int B,L,Hq,Hkv,qkv_stride,table_stride,row_bytes,page_shift,window,rope;
""" + CU_smem_u32_165 + CU_cp_async_commit_180 + (
r"""case 7: cp_async_wait<7>(); break; case 6: cp_async_wait<6>(); break; case 5: cp_async_wait<5>(); break;
case 4: cp_async_wait<4>(); break; case 3: cp_async_wait<3>(); break; case 2: cp_async_wait<2>(); break;
case 1: cp_async_wait<1>(); break; default: cp_async_wait<0>(); break;
}
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t a) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
""" +
CUDA_TPL_63 +
r"""__device__ __forceinline__ void mbar_arrive(uint32_t a) {
asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a,uint32_t parity) {
asm volatile("{\n.reg .pred p;\nWLW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WLW_%=;\n}\n"
:: "r"(a),"r"(parity) : "memory");
}
__device__ __forceinline__ void bar_sync(int id,int count) { asm volatile("bar.sync %0, %1;\n" :: "r"(id),"r"(count) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned*p) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a,uint32_t tx) {
asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n" :: "r"(a),"r"(tx) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t mbar) {
""" +
CUDA_TPL_48 +
r""":: "r"(dst),"l"(src),"r"(bytes),"r"(mbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
""" +
CUDA_TPL_47 +
CUDA_TPL_89 +
r"""}
__device__ __forceinline__ void st_dsm_f32x2(uint32_t a,float x,float y) {
asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\n" :: "r"(a),"f"(x),"f"(y) : "memory");
}
__device__ __forceinline__ void bulk_s2c(uint32_t dst_cluster,uint32_t src_cta,uint32_t bytes,uint32_t mbar_cluster) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst_cluster),"r"(src_cta),"r"(bytes),"r"(mbar_cluster) : "memory");
"""
) + CU_reuse_st_dsm_f32x4_72 + r"""__device__ __forceinline__ uint32_t pack_e4m3x2(float lo,float hi) {
unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi),"f"(lo)); return (uint32_t)d;
}
""" + CU_reuse_shared_73 + CU_bf16x8_to_f32_110 + CU_rms8_148 + r"""__device__ __forceinline__ void rope8_tab(float*x,const float*sn,const float*cn) {
""" + CU_shared_291 + r"""__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template<int N>__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_operand(float&r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t smem_addr) {
uint64_t d=0;
d |= (uint64_t)((smem_addr&0x3FFFFu)>>4);
d |= (uint64_t)1u<<16;
d |= (uint64_t)(1024u>>4)<<32;
d |= (uint64_t)1u<<62;
return d;
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t smem_addr) {
uint64_t d=0;
d |= (uint64_t)((smem_addr&0x3FFFFu)>>4);
d |= (uint64_t)1u<<16;
d |= (uint64_t)(512u>>4)<<32;
d |= (uint64_t)2u<<62;
return d;
}
__device__ __forceinline__ uint64_t desc_k(uint32_t smem_addr) { return WL_HALF ? desc_sw64(smem_addr) : desc_sw128(smem_addr); }
__device__ __forceinline__ void wgmma_e4m3_rs_n64(float*d,const uint32_t*a,uint64_t db,uint32_t scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
""" + CU_shared_145 + r""": "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(scale_d));
}
__device__ __forceinline__ void wgmma_f16_rs_n64_tB(float*d,const uint32_t*a,uint64_t db,uint32_t scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}"
""" + CU_shared_145 + r""": "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(scale_d));
""" + CU_e4m3x2_to_f16x2_159 + (
r"""#define WL_NSTAMP 16
constexpr float WL_TAU=0.0f;
constexpr float WL_POFF=8.0f;
template<int CS,bool TK=false>
constexpr int64_t wl_smem_bytes() {
return 1024+(int64_t)WL_NST*WL_SLOT+WL_NV16*WL_GK*128+(WL_NCW-1)*36*128*4+WL_RT*64+2*WL_LMAX*64+2*WL_LMAX*32*4
+((WL_DSM&&!TK) ? CS*wl_rpc<CS>()*WL_XS*4 : 0)+wl_wr<CS>()*4+8*(2*WL_NST+2)+64;
}
constexpr int WL_TB=16;
__device__ __forceinline__ int wl_ldg_pred_s32(const int*ptr,bool pred) {
int v=0;
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p ld.global.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(ptr),"r"((int)pred));
return v;
}
template<int CS,bool TK>
__global__ void __launch_bounds__(WL_NT,WL_OCC) wl8r_kernel(const WParams p) {
static_assert(WL_OCC==1||(WL_PDLM==1&&WL_NCW==1),"OCC 2 needs PDLM (no clusters) and one consumer warpgroup");
static_assert(CS==2||CS==3||CS==4||CS==8||CS==16,"cluster size 2, 3, 4, 8 or 16");
constexpr int WR=wl_wr<CS>();
constexpr int RPC=wl_rpc<CS>();
constexpr bool RAGGED=(CS*RPC!=WL_RT);
__shared__ int s_last;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
uint8_t*ring=smem;
uint8_t*sV16=ring+WL_NST*WL_SLOT;
float*xchg=reinterpret_cast<float*>(sV16+WL_NV16*WL_GK*128);
uint8_t*q8=reinterpret_cast<uint8_t*>(xchg+(WL_NCW-1)*36*128);
uint8_t*stashK=q8+WL_RT*64;
uint8_t*stashV=stashK+WL_LMAX*64;
float*s_sin=reinterpret_cast<float*>(stashV+WL_LMAX*64);
float*s_cos=s_sin+WL_LMAX*32;
float*xrec=s_cos+WL_LMAX*32;
int*pid=reinterpret_cast<int*>(xrec+(TK ? 0 : CS*RPC*WL_XS));
const uint32_t mbar0=(smem_u32(pid+WR)+15u)&~15u;
auto MB_FULL=[&](int s) { return mbar0+8u*(uint32_t)s; };
auto MB_EMPTY=[&](int s) { return mbar0+8u*(uint32_t)(WL_NST+s); };
const uint32_t MB_ANG=mbar0+8u*(uint32_t)(2*WL_NST);
const uint32_t MB_STASH=mbar0+8u*(uint32_t)(2*WL_NST+1);
const uint32_t MB_INBOX=mbar0+8u*(uint32_t)(2*WL_NST+2);
const int tid=threadIdx.x,lane=tid&31;
const bool producer=tid>=WL_CT;
const int ptid=tid-WL_CT;
const int wg=tid>>7;
const int ctid=tid&127;
const int L=p.L,window=p.window;
const int b=blockIdx.x / CS,r=blockIdx.x-b*CS;
const int hk=blockIdx.y;
const int ps=p.page_shift;
const int pmask=(1<<ps)-1;
const float kscale=*p.k_scale,vscale=*p.v_scale;
#define STAMP(i) do {} while (0)
#define PH_BEGIN() do {} while (0)
#define PH_MARK(i) do {} while (0)
STAMP(0);
if (tid==0) {
#pragma unroll
for (int s=0; s<WL_NST; ++s) { mbar_init(MB_FULL(s),WL_TMA ? (uint32_t)WL_PT : 2u*WL_PT); mbar_init(MB_EMPTY(s),128u); }
mbar_init(MB_ANG,(uint32_t)WL_CT);
mbar_init(MB_STASH,128u);
if constexpr (!TK) {
mbar_init(MB_INBOX,1u);
mbar_arrive_expect_tx(MB_INBOX,(uint32_t)((CS-1)*(RAGGED ? min(RPC,WL_RT-RPC*r) : RPC)*(WL_XS*4)));
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
constexpr int ITEMS=TK ? WL_RT*8 : RPC*8;
static_assert(ITEMS<=WL_NT,"MRG8: one merge item per thread");
constexpr int ROW0=TK ? 0 : RPC;
uint4 graw=make_uint4(0u,0u,0u,0u);
if (tid<ITEMS) {
const int row=ROW0*r+(tid>>3),c=tid&7;
const int qh=row>>3,j=row&7;
if (j<L&&(!RAGGED||row<WL_RT)) {
const uint16_t*gp=p.qkv+((size_t)b*L+j)*p.qkv_stride+(size_t)(p.Hq+2*p.Hkv+hk*8+qh)*64;
const uint2 g0=*reinterpret_cast<const uint2*>(gp+c*4),g1=*reinterpret_cast<const uint2*>(gp+32+c*4);
graw=make_uint4(g0.x,g0.y,g1.x,g1.y);
}
}
asm volatile("" : "+r"(graw.x),"+r"(graw.y),"+r"(graw.z),"+r"(graw.w) :: "memory");
const int d8=(tid&7)*8;
constexpr int WL_QK=(WL_RT*8+WL_CT-1) / WL_CT;
uint4 qraw[WL_QK];
if (!producer) {
#pragma unroll
for (int k=0; k<WL_QK; ++k) {
const int i=tid+WL_CT*k;
const int rr=i>>3,qh=rr>>3,j=rr&7;
qraw[k]=make_uint4(0u,0u,0u,0u);
if (i<WL_RT*8&&j<L)
qraw[k]=*reinterpret_cast<const uint4*>(p.qkv+((size_t)b*L+j)*p.qkv_stride+(size_t)(hk*8+qh)*64+d8);
}
}
""" +
CUDA_TPL_62 +
r"""const int per=(nb-wlo+CS-1) / CS;
"""
) + CU_shared_296 + r"""const int ng=(cnt+WL_GK-1) / WL_GK;
__syncthreads();
if constexpr (!TK) cluster_arrive_relaxed();
if (producer) {
""" + CU_shared_294 + r"""STAMP(1);
for (int i0=0; i0<nent; i0+=WL_TB*WL_PT) {
int tv[WL_TB];
#pragma unroll
for (int u=0; u<WL_TB; ++u) { const int i=i0+ptid+u*WL_PT; tv[u]=wl_ldg_pred_s32(tab+e0+i,i<nent); }
#pragma unroll
for (int u=0; u<WL_TB; ++u) { const int i=i0+ptid+u*WL_PT; if (i<nent) pid[i]=tv[u]; }
}
bar_sync(1,WL_PT);
STAMP(2);
constexpr int CPR=WL_RB / 16;
const int chl=ptid % CPR;
auto pcv_convert=[&](int) {};
const int nown=cnt-ncached;
const int g_lo=nown>0 ? ncached / WL_GK : 1<<30;
const int g_hi=nown>0 ? (cnt-1) / WL_GK :-1;
#pragma unroll 1
for (int g=0; g<ng; ++g) {
const int s=g % WL_NST;
if (g>=WL_NST) mbar_wait(MB_EMPTY(s),(uint32_t)(((g / WL_NST)-1)&1));
const uint32_t slotK=smem_u32(ring+s*WL_SLOT),slotV=slotK+WL_GK*WL_RB;
#pragma unroll
for (int u=0; u<(WL_GK*CPR) / WL_PT; ++u) {
const int kl=(ptid / CPR)+(WL_PT / CPR)*u;
const int kk=g*WL_GK+kl;
const int t=klo+kk;
const bool cached=kk<ncached;
const bool own=(kk>=ncached)&&(kk<cnt);
int64_t rowi=0;
if (cached) rowi=(ps==0) ? (int64_t)pid[kk] : (((int64_t)pid[(t>>ps)-e0]<<ps)|(t&pmask));
const size_t goff=(size_t)rowi*p.row_bytes+(WL_HALF ? (size_t)hk*64 : (size_t)(hk>>1)*128)+chl*16;
const uint32_t dst=(uint32_t)(kl*WL_RB+(wl_swz(kl,chl)<<4));
if (!own) {
cp_async_16(slotK+dst,p.kc+goff,cached ? 16 : 0);
cp_async_16(slotV+dst,p.vc+goff,cached ? 16 : 0);
}
}
cp_async_commit();
if (g==0) STAMP(3);
if (g==g_lo&&nown>0) mbar_wait(MB_STASH,0u);
if (g>=g_lo&&g<=g_hi) {
const int k0=max(ncached,g*WL_GK),k1=min(cnt,g*WL_GK+WL_GK);
for (int it=ptid; it<(k1-k0)*2*CPR; it+=WL_PT) {
const int kk=k0+it / (2*CPR),piece=it % (2*CPR),cch=piece % CPR;
const int kl=kk-g*WL_GK;
const int j=klo+kk-seq;
const bool isv=piece>=CPR;
const uint8_t*src=(isv ? stashV : stashK)+j*64;
uint8_t*dstp=ring+s*WL_SLOT+(isv ? WL_GK*WL_RB : 0)+kl*WL_RB+(wl_swz(kl,cch)<<4);
const int ch_lo=WL_HALF ? 0 : 4*(hk&1);
uint4 v=make_uint4(0u,0u,0u,0u);
if (cch>=ch_lo&&cch<ch_lo+4) v=*reinterpret_cast<const uint4*>(src+(cch-ch_lo)*16);
*reinterpret_cast<uint4*>(dstp)=v;
}
fence_proxy_async();
}
if (g>=WL_TDE) { cp_async_wait<WL_TDE>(); pcv_convert((g-WL_TDE) % WL_NST); mbar_arrive(MB_FULL((g-WL_TDE) % WL_NST)); mbar_arrive(MB_FULL((g-WL_TDE) % WL_NST)); }
}
for (int g=max(ng-WL_TDE,0); g<ng; ++g) {
cp_async_wait<0>();
pcv_convert(g % WL_NST);
mbar_arrive(MB_FULL(g % WL_NST)); mbar_arrive(MB_FULL(g % WL_NST));
}
STAMP(4);
if constexpr (!TK) cluster_wait_acq();
} else {
const int wq=ctid>>5,g_row=lane>>2,t4=lane&3;
const int h=hk&1;
if (p.rope) {
for (int i=tid; i<256; i+=WL_CT) {                      // 8 positions x 32 frequencies over the consumer threads
const int j=i>>5,f=i&31;
float sn,cn;
sincosf((float)(seq+j)*p.inv_freq[f],&sn,&cn);
s_sin[j*32+f]=sn; s_cos[j*32+f]=cn;
}
}
mbar_arrive(MB_ANG);
bar_sync(2+WL_NCW,WL_CT);
#pragma unroll
for (int k=0; k<WL_QK; ++k) {
const int i=tid+WL_CT*k;
const int rr=i>>3,j=rr&7;
if (i>=WL_RT*8) break;
uint2 packed=make_uint2(0u,0u);
if (j<L) {
float x[8];
bf16x8_to_f32(qraw[k],x);
rms8(x,p.eps);
if (p.rope) rope8_tab(x,s_sin+j*32+(d8>>1),s_cos+j*32+(d8>>1));
packed=pack_e4m3x8(x);
}
*reinterpret_cast<uint2*>(q8+rr*64+d8)=packed;
}
bar_sync(2+WL_NCW,WL_CT);
if (wg==WL_NCW-1) {
const int nown=cnt-ncached;
if (nown>0) {
const float rk=__frcp_rn(kscale),rv=__frcp_rn(vscale);
for (int it=ctid; it<64; it+=128) {
const int j=it>>3,pd8=(it&7)*8;
const int t=seq+j;
if ((j<L)&&(t>=klo)&&(t<khi)) {
const uint16_t*row=p.qkv+((size_t)b*L+j)*p.qkv_stride;
const uint4 kraw=*reinterpret_cast<const uint4*>(row+(size_t)(p.Hq+hk)*64+pd8);
const uint4 vraw=*reinterpret_cast<const uint4*>(row+(size_t)(p.Hq+p.Hkv+hk)*64+pd8);
const int64_t kv_loc=p.cache_loc[(size_t)b*L+j];
const size_t goff=(size_t)kv_loc*p.row_bytes+(size_t)hk*64+pd8;
float x[8];
bf16x8_to_f32(kraw,x);
rms8(x,p.eps);
if (p.rope) rope8_tab(x,s_sin+j*32+(pd8>>1),s_cos+j*32+(pd8>>1));
#pragma unroll
for (int i=0; i<8; ++i) x[i]*=rk;
const uint2 kq=pack_e4m3x8(x);
*reinterpret_cast<uint2*>(p.kc+goff)=kq;
*reinterpret_cast<uint2*>(stashK+j*64+pd8)=kq;
""" + CU_shared_281 + (
r"""*reinterpret_cast<uint2*>(stashV+j*64+pd8)=vq;
}
}
}
mbar_arrive(MB_STASH);
}
uint32_t acc=0u;
const float scale2=p.scale_base*kscale;
uint32_t qa[2][4];
float S[32],O[32];
#pragma unroll
for (int i=0; i<32; ++i) { S[i]=0.f; O[i]=0.f; }
uint32_t pa[2][4];
float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f,a0=1.f,a1=1.f;
bool pending=false;
const int j_tok=g_row;
const int vis_hi=seq+j_tok;
const int vis_lo=window ? vis_hi-window+1 : 0;
const int in_lo=window ? max(seq+L-window,0) : 0;
uint8_t*mytile=sV16+wg*(WL_GK*128);
const uint32_t vbase=smem_u32(mytile);
const int cv_kk=ctid&63;
#pragma unroll 1
for (int g=wg; g<ng; g+=WL_NCW) {
const int s=g % WL_NST;
PH_BEGIN();
mbar_wait(MB_FULL(s),(uint32_t)((g / WL_NST)&1));
PH_MARK(1);
if (g==0) STAMP(5);
fence_proxy_async();
const int t0=klo+g*WL_GK;
const uint32_t slotK=smem_u32(ring+s*WL_SLOT)+(WL_HALF ? 0 : h*64);
const uint8_t*slotV=ring+s*WL_SLOT+WL_GK*WL_RB;
// the loop-invariant Q fragment registers -> garbage QK from group 1 on
#pragma unroll
for (int ks=0; ks<2; ++ks) {
const uint8_t*qrow=q8+(wq*16+g_row)*64+ks*32+t4*4;
qa[ks][0]=*reinterpret_cast<const volatile uint32_t*>(qrow);
qa[ks][1]=*reinterpret_cast<const volatile uint32_t*>(qrow+8*64);
qa[ks][2]=*reinterpret_cast<const volatile uint32_t*>(qrow+16);
qa[ks][3]=*reinterpret_cast<const volatile uint32_t*>(qrow+8*64+16);
}
wgmma_fence();
wgmma_e4m3_rs_n64(S,qa[0],desc_k(slotK),0u);
wgmma_e4m3_rs_n64(S,qa[1],desc_k(slotK+32u),1u);
wgmma_commit();
PH_MARK(2);
static_assert(WL_HALF==1&&WL_PCV==0,"e4m3 PV: the consumer-side V^T tile on half rows");
(void)cv_kk; (void)mytile;
{
const int l8=lane&7,m4=lane>>3;
const int key=wq*16+8*(m4&1)+l8;
const uint32_t sv=smem_u32(slotV);
#pragma unroll
for (int u=0; u<2; ++u) {
const int c=2*u+(m4>>1);
const uint32_t srow=sv+(uint32_t)(key*WL_RB+(wl_swz(key,c)<<4));
uint32_t r0,r1,r2,r3;
""" +
CUDA_TPL_92 +
r""": "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(srow) : "memory");
uint32_t e0,o0,e1,o1;
asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(e0) : "r"(r0),"r"(r1));
asm("prmt.b32 %0, %1, %2, 0x7531;\n" : "=r"(o0) : "r"(r0),"r"(r1));
asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(e1) : "r"(r2),"r"(r3));
asm("prmt.b32 %0, %1, %2, 0x7531;\n" : "=r"(o1) : "r"(r2),"r"(r3));
const int d=16*(2*u+(m4>>1))+2*l8+(m4&1);
const uint32_t drow=vbase+(uint32_t)(d*64+((wq ^ (l8&3))<<4));
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(drow),"r"(e0),"r"(o0),"r"(e1),"r"(o1) : "memory");
}
}
fence_proxy_async();
PH_MARK(4);
bar_sync(2+wg,128);
PH_MARK(5);
wgmma_wait<0>();
mbar_arrive(MB_EMPTY(s));
#pragma unroll
for (int i=0; i<32; ++i) fence_operand(S[i]);
PH_MARK(6);
{
const bool interior=(t0>=in_lo)&&(t0+WL_GK<=min(khi,seq+1));
if (!interior) {
#pragma unroll
for (int i=0; i<32; ++i) {
const int key=t0+8*(i>>2)+2*t4+(i&1);
const bool ok=(key<khi)&&(key<=vis_hi)&&(key>=vis_lo);
if (!ok) S[i]=-INFINITY;
}
}
float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
for (int i=0; i<32; i+=4) {
mx0=fmaxf(mx0,fmaxf(S[i],S[i+1]));
mx1=fmaxf(mx1,fmaxf(S[i+2],S[i+3]));
}
"""
) + CU_shared_220 + (
r"""const bool up0=mx0>m0+WL_TAU,up1=mx1>m1+WL_TAU;
if (__any_sync(0xffffffffu,up0||up1)) {
a0=up0 ? ex2(m0-mx0) : 1.0f;
a1=up1 ? ex2(m1-mx1) : 1.0f;
m0=up0 ? mx0 : m0;
m1=up1 ? mx1 : m1;
l0*=a0; l1*=a1;
pending=true;
} else {
pending=false;
}
const float off0=WL_POFF-m0,off1=WL_POFF-m1;
#pragma unroll
for (int i=0; i<32; i+=4) {
const float p0=ex2(fmaf(S[i],scale2,off0)),p1=ex2(fmaf(S[i+1],scale2,off0));
const float p2=ex2(fmaf(S[i+2],scale2,off1)),p3=ex2(fmaf(S[i+3],scale2,off1));
l0+=p0+p1; l1+=p2+p3;
S[i]=p0; S[i+1]=p1; S[i+2]=p2; S[i+3]=p3;
}
}
#pragma unroll
for (int kk=0; kk<2; ++kk) {
#pragma unroll
for (int i=0; i<4; ++i) {
const int bq=16*kk+8*(i>>1)+2*(i&1);
pa[kk][i]=pack_e4m3x2(S[bq],S[bq+1])|(pack_e4m3x2(S[bq+4],S[bq+5])<<16);
}
}
PH_MARK(0);
#pragma unroll
for (int i=0; i<32; ++i) fence_operand(O[i]);
if (pending) {
#pragma unroll
for (int n=0; n<8; ++n) { O[4*n]*=a0; O[4*n+1]*=a0; O[4*n+2]*=a1; O[4*n+3]*=a1; }
}
wgmma_fence();
wgmma_e4m3_rs_n64(O,pa[0],desc_sw64(vbase),1u);
wgmma_e4m3_rs_n64(O,pa[1],desc_sw64(vbase+32u),1u);
wgmma_commit();
wgmma_wait<0>();
#pragma unroll
for (int i=0; i<32; ++i) fence_operand(O[i]);
PH_MARK(3);
bar_sync(2+wg,128);
PH_MARK(7);
}
STAMP(6);
if constexpr (TK) {
if (tid==0) {
const unsigned old=atomicInc(p.tk+2u*(unsigned)(b*p.Hkv+hk),(unsigned)(CS-1));
s_last=(old==(unsigned)(CS-1)) ? 1 : 0;
}
}
static_assert(WL_NCW==3,"CMB: three consumer warpgroups");
const int wl=ng>0 ? (ng-1) % 3 : 0;
const int wm=ng>1 ? (ng-2) % 3 : (wl+1) % 3;
const int wf=3-wl-wm;
auto xw_write=[&](float*xw) {
xw[0*128+ctid]=m0; xw[1*128+ctid]=l0; xw[2*128+ctid]=m1; xw[3*128+ctid]=l1;
#pragma unroll
for (int i=0; i<32; ++i) xw[(4+i)*128+ctid]=O[i];
};
auto xw_fold=[&](const float*xw) {
const float m0b=xw[0*128+ctid],l0b=xw[1*128+ctid],m1b=xw[2*128+ctid],l1b=xw[3*128+ctid];
const float M0=fmaxf(m0,m0b),M1=fmaxf(m1,m1b);
const float f0=ex2(m0-M0),f0b=ex2(m0b-M0),f1=ex2(m1-M1),f1b=ex2(m1b-M1);
#pragma unroll
for (int n=0; n<8; ++n) {
O[4*n]=O[4*n]*f0+xw[(4+4*n)*128+ctid]*f0b;
O[4*n+1]=O[4*n+1]*f0+xw[(5+4*n)*128+ctid]*f0b;
O[4*n+2]=O[4*n+2]*f1+xw[(6+4*n)*128+ctid]*f1b;
O[4*n+3]=O[4*n+3]*f1+xw[(7+4*n)*128+ctid]*f1b;
}
l0=l0*f0+l0b*f0b; l1=l1*f1+l1b*f1b;
m0=M0; m1=M1;
};
if (wg==wf) xw_write(xchg);
if (wg!=wl) bar_sync(6,256);
if (wg==wm) { xw_fold(xchg); xw_write(xchg+36*128); }
bar_sync(2+WL_NCW,WL_CT);
if constexpr (!TK) cluster_wait_acq();
if (wg==wl) {
xw_fold(xchg+36*128);
l0+=__shfl_xor_sync(0xffffffffu,l0,1); l0+=__shfl_xor_sync(0xffffffffu,l0,2);
l1+=__shfl_xor_sync(0xffffffffu,l1,1); l1+=__shfl_xor_sync(0xffffffffu,l1,2);
const int row0=wq*16+g_row,row1=row0+8;
if constexpr (!TK) {
const int d0=row0 / RPC,d1=row1 / RPC;
float*stage=reinterpret_cast<float*>(ring);
float*s0=(d0==r ? xrec+(size_t)(r*RPC)*WL_XS : stage+(size_t)(d0*RPC)*WL_XS)+(size_t)(row0 % RPC)*WL_XS;
float*s1=(d1==r ? xrec+(size_t)(r*RPC)*WL_XS : stage+(size_t)(d1*RPC)*WL_XS)+(size_t)(row1 % RPC)*WL_XS;
#pragma unroll
for (int n=0; n<8; ++n) {
*reinterpret_cast<float2*>(s0+8*n+2*t4)=make_float2(O[4*n],O[4*n+1]);
*reinterpret_cast<float2*>(s1+8*n+2*t4)=make_float2(O[4*n+2],O[4*n+3]);
}
if (t4==0) {*reinterpret_cast<float2*>(s0+64)=make_float2(m0,l0);*reinterpret_cast<float2*>(s1+64)=make_float2(m1,l1); }
fence_proxy_async();
bar_sync(2+wg,128);
if (ctid<CS&&ctid!=r) {
const int d=ctid;
const uint32_t rows_d=(uint32_t)(RAGGED ? min(RPC,WL_RT-RPC*d) : RPC);
bulk_s2c(mapa_u32(smem_u32(xrec+(size_t)(r*RPC)*WL_XS),d),smem_u32(stage+(size_t)(d*RPC)*WL_XS),
rows_d*(uint32_t)(WL_XS*4),mapa_u32(MB_INBOX,d));
}
} else {
float*rec=p.ws+((size_t)((b*p.Hkv+hk)*CS+r))*(WL_RT*WL_XS);
#pragma unroll
for (int n=0; n<8; ++n) {
*reinterpret_cast<float2*>(rec+row0*WL_XS+8*n+2*t4)=make_float2(O[4*n],O[4*n+1]);
*reinterpret_cast<float2*>(rec+row1*WL_XS+8*n+2*t4)=make_float2(O[4*n+2],O[4*n+3]);
}
if (t4==0) {
*reinterpret_cast<float2*>(rec+row0*WL_XS+64)=make_float2(m0,l0);
*reinterpret_cast<float2*>(rec+row1*WL_XS+64)=make_float2(m1,l1);
}
}
}
(void)acc;
}
STAMP(7);
if constexpr (TK) {
__syncthreads();
if (!s_last) {
if (tid==0) { __threadfence(); atomicAdd(p.tk+2u*(unsigned)(b*p.Hkv+hk)+1u,1u); }
return;
}
if (tid==0) {
unsigned*done=p.tk+2u*(unsigned)(b*p.Hkv+hk)+1u;
while (ld_acquire_gpu(done)<(unsigned)(CS-1)) { }
*done=0u;
}
__syncthreads();
} else {
__syncthreads();
mbar_wait(MB_INBOX,0u);
}
STAMP(8);
{
const float*mbase=TK ? p.ws+((size_t)((b*p.Hkv+hk)*CS))*(WL_RT*WL_XS)+(size_t)(ROW0*r)*WL_XS : xrec;
constexpr size_t QSTRIDE=TK ? (size_t)WL_RT*WL_XS : (size_t)RPC*WL_XS;
const int it=tid<ITEMS ? tid : 0;
const int slot=it>>3,c=it&7;
const float*rowp=mbase+(size_t)slot*WL_XS;
float mk[CS],lk[CS];
float4 oa[CS],ob[CS];
#pragma unroll
for (int q=0; q<CS; ++q) {
const float*srcp=rowp+(size_t)q*QSTRIDE;
if constexpr (!TK) {
float2 ml=make_float2(0.f,0.f);
if (c==0||!WL_MLB) ml=*reinterpret_cast<const float2*>(srcp+64);
mk[q]=ml.x; lk[q]=ml.y;
oa[q]=*reinterpret_cast<const float4*>(srcp+(WL_MRG8==2 ? c*4 : c*8));
ob[q]=*reinterpret_cast<const float4*>(srcp+(WL_MRG8==2 ? 32+c*4 : c*8+4));
} else {
float2 ml=make_float2(0.f,0.f);
if (c==0) ml=__ldcg(reinterpret_cast<const float2*>(srcp+64));
mk[q]=ml.x; lk[q]=ml.y;
oa[q]=__ldcg(reinterpret_cast<const float4*>(srcp+(WL_MRG8==2 ? c*4 : c*8)));
ob[q]=__ldcg(reinterpret_cast<const float4*>(srcp+(WL_MRG8==2 ? 32+c*4 : c*8+4)));
}
}
#pragma unroll
for (int q=0; q<CS; ++q) {
mk[q]=__shfl_sync(0xffffffffu,mk[q],lane&24,32);
lk[q]=__shfl_sync(0xffffffffu,lk[q],lane&24,32);
}
float M=mk[0];
#pragma unroll
for (int q=1; q<CS; ++q) M=fmaxf(M,mk[q]);
{ fence_operand(M); STAMP(9);
}
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float l=0.f;
#pragma unroll
for (int q=0; q<CS; ++q) {
const float f=ex2(mk[q]-M);
acc[0]+=oa[q].x*f; acc[1]+=oa[q].y*f; acc[2]+=oa[q].z*f; acc[3]+=oa[q].w*f;
acc[4]+=ob[q].x*f; acc[5]+=ob[q].y*f; acc[6]+=ob[q].z*f; acc[7]+=ob[q].w*f;
l+=lk[q]*f;
}
const int row=ROW0*r+slot;
const int qh=row>>3,j=row&7;
const size_t tok=(size_t)b*L+j;
const float inv=__fdividef(vscale,l);
float v[8];
float ss=0.f;
#pragma unroll
for (int i=0; i<8; ++i) { v[i]=acc[i]*inv; ss+=v[i]*v[i]; }
""" +
CUDA_TPL_14 +
r"""const float rstd=rsqrtf(ss*(1.0f / 64.0f)+p.eps);
if (tid<ITEMS&&j<L&&(!RAGGED||row<WL_RT)) {
float gt[8];
bf16x8_to_f32(graw,gt);
#pragma unroll
for (int i=0; i<8; ++i) v[i]=v[i]*rstd*__fdividef(1.0f,1.0f+ex2(-gt[i]*1.4426950408889634f));
uint4 ov;
ov.x=f32x2_to_bf16x2(v[0],v[1]); ov.y=f32x2_to_bf16x2(v[2],v[3]);
ov.z=f32x2_to_bf16x2(v[4],v[5]); ov.w=f32x2_to_bf16x2(v[6],v[7]);
uint16_t*op=p.out+tok*(size_t)(p.Hq*64)+(size_t)(hk*8+qh)*64;
*reinterpret_cast<uint2*>(op+c*4)=make_uint2(ov.x,ov.y);
*reinterpret_cast<uint2*>(op+32+c*4)=make_uint2(ov.z,ov.w);
}
}
STAMP(10);
}
template<int CS,bool TK>
void wl8r_attrs_t() {
const size_t smem=(size_t)wl_smem_bytes<CS,TK>();
TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS,TK>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem)==cudaSuccess,
"cudaFuncSetAttribute (wl8r, smem) failed");
if (!TK)
TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS,TK>,cudaFuncAttributeNonPortableClusterSizeAllowed,1)==cudaSuccess,
"cudaFuncSetAttribute (wl8r, non-portable) failed");
TORCH_CHECK(cudaFuncSetAttribute(wl8r_kernel<CS,TK>,cudaFuncAttributePreferredSharedMemoryCarveout,100)==cudaSuccess,
"cudaFuncSetAttribute (wl8r, carveout) failed");
}
template<int CS,bool TK>
void wl8r_launch_t(const WParams&p,cudaStream_t stream,int pdl) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)(p.B*CS),(unsigned)(WL_H1 ? 1 : p.Hkv),1u);
cfg.blockDim=dim3(WL_NT,1u,1u);
cfg.dynamicSmemBytes=(size_t)wl_smem_bytes<CS,TK>();
cfg.stream=stream;
cudaLaunchAttribute attr[2];
int na=0;
if (!(TK||WL_PDLM==1||p.pdl)) {
attr[na].id=cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=(unsigned)CS; attr[na].val.clusterDim.y=1u; attr[na].val.clusterDim.z=1u;
++na;
}
if (pdl) {
"""
) + CU_shared_303 + r"""}
cfg.attrs=attr; cfg.numAttrs=na;
const cudaError_t e=cudaLaunchKernelEx(&cfg,wl8r_kernel<CS,TK>,p);
TORCH_CHECK(e==cudaSuccess,"wl8r_kernel launch failed: ",cudaGetErrorString(e));
}
}
void wl8_init_attrs() {
wl8r_attrs_t<2,false>(); wl8r_attrs_t<3,false>();
}
void wl8_launch(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor table,
torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor ws,torch::Tensor tickets,
int64_t cs,int64_t ticket,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_shift,int64_t window,int64_t rope,
double scale_base,double eps,int64_t pdl) {
WParams p;
p.qkv=reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.seq_lens=seq_lens.data_ptr<int>();
p.cache_loc=reinterpret_cast<const int64_t*>(cache_loc.data_ptr<int64_t>());
""" + CU_shared_181 + r"""p.ws=ws.data_ptr<float>();
p.tk=reinterpret_cast<unsigned*>(tickets.data_ptr<int>());
p.pdl=(ticket==2) ? 1 : 0;
p.B=(int)seq_lens.size(0);
p.L=(int)L;
p.Hq=(int)Hq; p.Hkv=(int)Hkv;
""" + CU_shared_260 + r"""p.scale_base=(float)scale_base;
p.eps=(float)eps;
TORCH_CHECK(L>=1&&L<=8,"q_len out of range");
cudaStream_t stream=at::cuda::getCurrentCUDAStream().stream();
TORCH_CHECK(WL_PDLM==2||ticket!=2,"the runtime PDL merge needs PDLM 2");
TORCH_CHECK(ticket!=1,"the ticket geometry is not compiled: B16 runs the cs-3 cluster reduce");
if (cs==2) wl8r_launch_t<2,false>(p,stream,(int)pdl);
else if (cs==3) wl8r_launch_t<3,false>(p,stream,(int)pdl);
else TORCH_CHECK(false,"cluster size 2 or 3");
}
std::vector<int64_t>wl8_attrs(int64_t cs,int64_t ticket) {
cudaFuncAttributes a;
int nb=0;
TORCH_CHECK(!ticket,"the ticket geometry is not compiled");
int smem=(int)(cs==2 ? wl_smem_bytes<2>() : wl_smem_bytes<3>());
#define WL_ATTRS(N,T) { TORCH_CHECK(cudaFuncGetAttributes(&a,wl8r_kernel<N,T>)==cudaSuccess,"attrs"); \
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,wl8r_kernel<N,T>,WL_NT,smem); }
if (cs==2) { WL_ATTRS(2,false) }
else { TORCH_CHECK(cs==3,"cluster geometry: cs 2 or 3"); WL_ATTRS(3,false) }
#undef WL_ATTRS
""" + CU_shared_250 + r"""m.def("wl8_launch",&wl8_launch);
m.def("wl8_init_attrs",&wl8_init_attrs);
m.def("wl8_attrs",&wl8_attrs);
}
"""
def _r5_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_r5_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_r5_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=_r5_os.environ.get('TORCH_EXTENSIONS_DIR')or _r5_os.path.join(_r5_os.path.expanduser('~'),'.cache','torch_extensions', f"py{_r5_sys.version_info[0]}{_r5_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=_r5_os.path.join(root,full)
  _r5_os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_r5_tempfile.mkdtemp(prefix=f'{name}_')
 return _r5_cpp_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
def _r5_build_wl8():
 t0=_r5_time.perf_counter()
 arch=_r5_os.environ.get('TORCH_CUDA_ARCH_LIST')
 _r5_os.environ['TORCH_CUDA_ARCH_LIST']='9.0a'
 try:
  ext=_r5_load_inline(name='okc_attn_wl8_r35t_ncw3',cpp_sources='',cuda_sources=_R5_WL8_CUDA_SRC,functions=None,with_cuda=True,verbose=False,extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG'])
 finally:
  if arch is None:
   _r5_os.environ.pop('TORCH_CUDA_ARCH_LIST',None)
  else:
   _r5_os.environ['TORCH_CUDA_ARCH_LIST']=arch
 ext.wl8_init_attrs()
 print(f'[r5] wl8r TU ready in {_r5_time.perf_counter() - t0:.1f} s; <3> = {ext.wl8_attrs(3, 0)}; <2> = {ext.wl8_attrs(2, 0)}',flush=True)
 return ext
try:
 _R5_WL8_EXT=_r5_build_wl8()if _R5_CUDA_WL8 and torch.cuda.is_available()else None
except Exception as _r5_exc:
 _R5_WL8_EXT=None
 print(f"[r5] wl8r TU build failed ({type(_r5_exc).__name__}: {str(_r5_exc)[:300]}): rows 8 / 10 keep the body's attention",flush=True)
def _r5_wl8_mode(cfg):
 units=cfg['batch']*cfg['num_kv_heads']
 if units<=32:
  return(3,False)
 if units<=66:
  return(2,False)
 return None
def _r5_wl8_ok(cfg)->bool:
 if not(_R5_CUDA_WL8 and _R5_WL8_EXT is not None):
  return False
 batch,length,window,page=(cfg['batch'],cfg['q_len'],cfg['window'],cfg['page_size'])
 if not(window and length==8 and(_R5_CUDA_WL8_MIN_BATCH<=batch<=_R5_CUDA_WL8_MAX_BATCH)):
  return False
 mode=_r5_wl8_mode(cfg)
 if mode is None:
  return False
 cs=mode[0]
 return cfg['head_dim']==64 and cfg['num_kv_heads']%2==0 and(cfg['num_q_heads']==8*cfg['num_kv_heads'])and(page>=1)and(page&page-1==0)and(-(-(window+length-1)//cs)<=_R5_WL8_WR[cs])and(batch*cfg['num_kv_heads']<=_R5_WL8_TICKETS)
def _r5_wl8_attention(qkv,data,cfg,state,out):
 batch,length,window=(cfg['batch'],cfg['q_len'],cfg['window'])
 hq,hkv,page=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['page_size'])
 cs,tk=_r5_wl8_mode(cfg)
 ws=torch.empty(batch*hkv*cs*64*72,dtype=torch.float32,device=qkv.device)
 _R5_WL8_EXT.wl8_launch(qkv,data['seq_lens'],data['cache_loc'],data['page_table'],data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],state['inv_freq'],out,ws,state['wl8_tickets'],cs,1 if tk else 0,length,hq,hkv,page.bit_length()-1,window,1 if cfg['rope_theta']else 0,cfg['qk_scale_factor']*cfg['sm_scale']*_R5_LOG2E,_R5_RMS_EPS,1 if _R5_ATTN_PDL else 0)
 return out
def _r5_owns(data,state,qkv):
 cfg=data['config']
 so=state.get('ours')if isinstance(state,dict)else None
 return isinstance(so,dict)and so.get('r5_wl8')is True and(cfg.get('tokens')in _R5_T)and bool(cfg['window'])and(cfg['batch']*cfg['q_len']==cfg['tokens'])and _r5_wl8_ok(cfg)and(qkv.dtype==torch.bfloat16)and(qkv.dim()==2)and(qkv.stride(-1)==1)and(qkv.shape[0]==cfg['tokens'])and(qkv.shape[1]==(2*cfg['num_q_heads']+2*cfg['num_kv_heads'])*cfg['head_dim'])
_r5_prior_decode_attention7=_decode_attention7
def _decode_attention7(data,state,qkv):
 if _r5_owns(data,state,qkv):
  cfg=data['config']
  out=torch.empty((cfg['tokens'],cfg['num_q_heads']*cfg['head_dim']),dtype=torch.bfloat16,device=qkv.device)
  return _r5_wl8_attention(qkv,data,cfg,state['ours'],out)
 return _r5_prior_decode_attention7(data,state,qkv)
def _r5_selftest(st,so,dev):
 fp8=torch.float8_e4m3fn
 g=torch.Generator(device=dev).manual_seed(5005)
 msgs=[]
 for B in(16,32):
  L,P=(8,1)
  cfg=dict(batch=B,q_len=L,tokens=B*L,num_q_heads=16,num_kv_heads=2,head_dim=64,page_size=P,window=2048,rope_theta=_R5_ROPE_THETA,qk_scale_factor=5.4730064863875,sm_scale=0.125)
  assert _r5_wl8_ok(cfg)and _r5_wl8_mode(cfg)[0]==(3 if B==16 else 2)
  seq=torch.randint(2100,3000,(B,),generator=g,device=dev,dtype=torch.int32)
  per=(int(seq.max())+L+P-1)//P
  pt=torch.arange(B*per,dtype=torch.int32,device=dev).view(B,per)
  pos=(seq[:,None].long()+torch.arange(L,device=dev)).view(B,L)
  loc=(torch.gather(pt.long(),1,pos//P)*P+pos%P).reshape(-1)
  kc=torch.randn((B*per,P,2,64),generator=g,device=dev).to(fp8)
  vc=torch.randn((B*per,P,2,64),generator=g,device=dev).to(fp8)
  qkv=torch.randn((B*L,2304),generator=g,device=dev).to(torch.bfloat16)
  one=torch.ones((),dtype=torch.float32,device=dev)
  da={'config':cfg,'seq_lens':seq,'cache_loc':loc,'k_cache':kc.clone(),'v_cache':vc.clone(),'page_table':pt,'k_scale':one,'v_scale':one}
  db={**da,'k_cache':kc.clone(),'v_cache':vc.clone()}
  so['r5_wl8']=True
  try:
   assert _r5_owns(da,st,qkv),'the owner predicate rejects the self-test geometry'
   oa=_decode_attention7(da,st,qkv)
  finally:
   so['r5_wl8']=False
  ob=_decode_attention7(db,st,qkv)
  torch.cuda.synchronize()
  rel=float((oa.float()-ob.float()).norm()/ob.float().norm().clamp(min=1e-30))
  rows=loc
  ka=da['k_cache'].view(-1,2,64)[rows].float()
  kb=db['k_cache'].view(-1,2,64)[rows].float()
  va=da['v_cache'].view(-1,2,64)[rows].float()
  vb=db['v_cache'].view(-1,2,64)[rows].float()
  relk=float((ka-kb).norm()/kb.norm().clamp(min=1e-30))
  relv=float((va-vb).norm()/vb.norm().clamp(min=1e-30))
  tick=int(so['wl8_tickets'].abs().sum().item())
  ok=bool(torch.isfinite(oa.float()).all())and rel<0.1 and(relk<0.1)and(relv<0.1)and(tick==0)and(tuple(oa.shape)==tuple(ob.shape))and(oa.dtype==ob.dtype)
  msgs.append(f'B {B} cs {_r5_wl8_mode(cfg)[0]}: rel L2 vs the body {rel:.2e}, new k {relk:.2e}, new v {relv:.2e}, tickets {tick}')
  if not ok:
   raise RuntimeError('; '.join(msgs))
 return '; '.join(msgs)
_r5_prior_prepare=prepare
def prepare(weights):
 st=_r5_prior_prepare(weights)
 so=st.get('ours')or{}
 st['ours']=so
 so['r5_wl8']=False
 if _R5_WL8_EXT is None:
  print("[r5] no wl8r TU: rows 8 / 10 keep the body's attention",flush=True)
  return st
 try:
  dev=st['qkv'].device if isinstance(st.get('qkv'),torch.Tensor)else torch.device('cuda')
  inv=1.0/_R5_ROPE_THETA**(torch.arange(0,64,2,device=dev).float()/64)
  if 'inv_freq' in so and(not torch.equal(so['inv_freq'],inv)):
   raise RuntimeError("st['ours']['inv_freq'] is held by another block with other values")
  so.setdefault('inv_freq',inv)
  so.setdefault('wl8_tickets',torch.zeros(_R5_WL8_TICKETS,dtype=torch.int32,device=dev))
  msg=_r5_selftest(st,so,dev)
  so['r5_wl8']=True
  print(f'[r5] wl8r owns the attention of T {_R5_T} sliding: {msg}',flush=True)
 except Exception as ex:
  so['r5_wl8']=False
  print(f"[r5] self-test failed ({type(ex).__name__}: {str(ex)[:400]}): rows 8 / 10 keep the body's attention",flush=True)
 torch.cuda.synchronize()
 return st
import hashlib as _r3_hashlib
import os as _r3_os
import sys as _r3_sys
import tempfile as _r3_tempfile
import threading as _r3_threading
import time as _r3_time
from torch.utils.cpp_extension import load_inline as _r3_load_inline_torch
_R3_K3R_SRC=(
(
r"""#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<cuda.h>
#include<cstdint>
#include<cstring>
#define K3_ST (at::cuda::getCurrentCUDAStream().stream())
#define K3_DEVI __device__ __forceinline__
namespace okc_k3r {
static inline void check(cudaError_t e) { TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e)); }
K3_DEVI unsigned smid_u32() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
K3_DEVI unsigned cluster_rank_u32() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
K3_DEVI uint32_t smem_u32(const void*p) { return (uint32_t)__cvta_generic_to_shared(p); }
K3_DEVI unsigned dyn_smem_size() { unsigned r; asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(r)); return r; }
K3_DEVI void mbar_init(uint32_t a,unsigned count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a),"r"(count) : "memory"); }
K3_DEVI void mbar_expect_tx(uint32_t a,unsigned bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a),"r"(bytes) : "memory"); }
K3_DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
K3_DEVI void mbar_wait(uint32_t a,unsigned parity) {
asm volatile("{\n.reg .pred p;\nK3WAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra K3WAIT;\n}" :: "r"(a),"r"(parity) : "memory");
}
K3_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
K3_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
K3_DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
K3_DEVI void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
K3_DEVI uint32_t mapa_u32(uint32_t a,unsigned rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a),"r"(rank)); return r; }
K3_DEVI void st_async_v4(uint32_t raddr,float a,float b,float c,float d,uint32_t rbar) {
""" +
CUDA_TPL_46 +
r""":: "r"(raddr),"r"(__float_as_uint(a)),"r"(__float_as_uint(b)),"r"(__float_as_uint(c)),"r"(__float_as_uint(d)),"r"(rbar) : "memory"); }
K3_DEVI float4 ld_shared_v4(uint32_t a) {
float4 v; asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(a) : "memory"); return v; }
K3_DEVI void tma2d_hint(uint32_t dst,const void*tmap,int c0,int c1,uint32_t bar,uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst),"l"((uint64_t)tmap),"r"(c0),"r"(c1),"r"(bar),"l"(pol) : "memory"); }
K3_DEVI void bulk1d_hint(uint32_t dst,const void*src,unsigned bytes,uint32_t bar,uint64_t pol) {
"""
)
 + CU_shared_309
 + (
r""":: "r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol) : "memory"); }
K3_DEVI uint64_t policy_ef() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
K3_DEVI uint64_t policy_el() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
K3_DEVI uint64_t make_desc_sw(uint32_t saddr) {
uint64_t d=(uint64_t)((saddr&0x3FFFFu)>>4);
d |= (uint64_t)1<<16;
d |= (uint64_t)64<<32;
d |= (uint64_t)1<<62;
return d;
}
K3_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
K3_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N>K3_DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
K3_DEVI void wgmma_ss128(float*d,uint64_t da,uint64_t db) {
asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]) : "l"(da),"l"(db));
}
constexpr int ROWS=128,TOK=128,SPLIT=3;
constexpr int STAGES=5;
constexpr int SBW=ROWS*128,SBX=TOK*128;
constexpr int SB=SBW+SBX;
constexpr int RING=STAGES*SB;
constexpr int NACC=64;
constexpr int NQUAD=2*NACC / 4;
constexpr int MAXOWN=(NQUAD+SPLIT-1) / SPLIT;
constexpr int RECV_OFF=RING,RECV_BYTES=2*MAXOWN*128*16;
constexpr int BARS_OFF=RECV_OFF+RECV_BYTES,BARS_BYTES=8*(2*STAGES+1);
static_assert(RING+RECV_BYTES+BARS_BYTES+1024<=232448,"the ring, the receive slots and the barriers fit");
static_assert(SBW % 1024==0&&SBX % 1024==0&&SB % 1024==0,"1024-B aligned SW128 boxes");
__global__ void __launch_bounds__(160,1) k3_kernel(const __grid_constant__ CUtensorMap xmap,const uint8_t*__restrict__ wimg,
float*__restrict__ out,int ldo,int kblocks,unsigned long long*stamps) {
extern __shared__ __align__(1024) uint8_t smem[];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
asm volatile("griddepcontrol.wait;" ::: "memory");
const uint32_t base=(smem_u32(smem)+1023u)&~1023u;
const uint32_t fb=base+(uint32_t)BARS_OFF,eb=fb+8u*(uint32_t)STAGES,rb=eb+8u*(uint32_t)STAGES;
const int b=(int)blockIdx.x;
const int tile=b / SPLIT;
const int rank=(int)cluster_rank_u32();
if (rank!=b % SPLIT) __trap();
const int row0=ROWS*tile;
const int kper=kblocks / SPLIT,krem=kblocks-kper*SPLIT;
const int kb0=rank*kper+(rank<krem ? rank : krem);
const int NSLOT=kper+(rank<krem ? 1 : 0);
const int own=NQUAD / SPLIT+(rank<NQUAD % SPLIT ? 1 : 0);
if (base-smem_u32(smem)+(uint32_t)(RING+RECV_BYTES+BARS_BYTES)>dyn_smem_size()) __trap();
auto issue_slot=[&](int t,uint64_t pef,uint64_t pel) {
const int s=t % STAGES;
const uint32_t bar=fb+8u*(uint32_t)s;
const uint32_t st=base+(uint32_t)(s*SB);
const int kb=kb0+t;
mbar_expect_tx(bar,(unsigned)SB);
bulk1d_hint(st,wimg+((size_t)tile*(size_t)kblocks+(size_t)kb)*(size_t)SBW,(unsigned)SBW,bar,pef);
tma2d_hint(st+(uint32_t)SBW,&xmap,64*kb,0,bar,pel);
};
const bool wprod=(warp==4);
if (wprod&&lane==0) {
for (int s=0; s<STAGES; ++s) { mbar_init(fb+8u*(uint32_t)s,1u); mbar_init(eb+8u*(uint32_t)s,4u); }
mbar_init(rb,1u);
fence_proxy_async();
fence_barrier_init();
mbar_expect_tx(rb,(unsigned)(2*own*128*16));
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
const uint64_t pef=policy_ef(),pel=policy_el();
for (int t=0; t<STAGES&&t<NSLOT; ++t) issue_slot(t,pef,pel);
}
__syncthreads();
cluster_arrive_relaxed();
if (wprod) {
if (lane==0) {
const uint64_t pef=policy_ef(),pel=policy_el();
#pragma unroll 1
for (int t=STAGES; t<NSLOT; ++t) {
const unsigned ph=(unsigned)(((t / STAGES)-1)&1);
mbar_wait(eb+8u*(uint32_t)(t % STAGES),ph);
issue_slot(t,pef,pel);
}
}
__syncwarp();
cluster_wait_acquire();
return;
}
float acc0[NACC],acc1[NACC];
#pragma unroll
for (int i=0; i<NACC; ++i) { asm volatile("mov.b32 %0, 0;" : "=f"(acc0[i])); asm volatile("mov.b32 %0, 0;" : "=f"(acc1[i])); }
""" +
CUDA_TPL_08 +
r"""{
constexpr uint64_t DSTEP=(uint64_t)(SB>>4);
constexpr uint64_t DWRAP=(uint64_t)(STAGES-1)*DSTEP;
constexpr uint64_t DHALF=(uint64_t)(SBW / 2)>>4;
const uint64_t dw0=make_desc_sw(base),dx0=make_desc_sw(base+(uint32_t)SBW);
uint64_t dw=dw0,dx=dx0;
int s=0;
#pragma unroll 1
for (int t=0; t<NSLOT; ++t) {
mbar_wait(fb+8u*(uint32_t)s,(unsigned)((t / STAGES)&1));
""" +
CUDA_TPL_08 +
r"""wgmma_fence();
#pragma unroll
for (int u=0; u<4; ++u) {
wgmma_ss128(acc0,dw+(uint64_t)(2*u),dx+(uint64_t)(2*u));
wgmma_ss128(acc1,dw+DHALF+(uint64_t)(2*u),dx+(uint64_t)(2*u));
}
wgmma_commit();
wgmma_wait<1>();
""" +
CUDA_TPL_08 +
r"""{
const int done=t-1;
if (done>=0&&done+STAGES<NSLOT&&lane==0) mbar_arrive(eb+8u*(uint32_t)(done % STAGES));
}
if (s==STAGES-1) { s=0; dw-=DWRAP; dx-=DWRAP; }
else { ++s; dw+=DSTEP; dx+=DSTEP; }
}
}
wgmma_wait<0>();
""" +
CUDA_TPL_08 +
r"""cluster_wait_acquire();
const int rr=16*warp+(lane>>2),tq=2*(lane&3);
#pragma unroll
for (int j=0; j<NQUAD; ++j) {
const int dst=j % SPLIT;
if (dst!=rank) {
const int src=(rank<dst) ? rank : rank-1;
const uint32_t la=base+(uint32_t)(RECV_OFF+((src*MAXOWN+j / SPLIT)*128+tid)*16);
if (j<NACC / 4) st_async_v4(mapa_u32(la,(unsigned)dst),acc0[4*j],acc0[4*j+1],acc0[4*j+2],acc0[4*j+3],mapa_u32(rb,(unsigned)dst));
else st_async_v4(mapa_u32(la,(unsigned)dst),acc1[4*(j-NACC / 4)],acc1[4*(j-NACC / 4)+1],acc1[4*(j-NACC / 4)+2],acc1[4*(j-NACC / 4)+3],mapa_u32(rb,(unsigned)dst));
}
}
mbar_wait(rb,0u);
#pragma unroll
for (int j=0; j<NQUAD; ++j) {
if (j % SPLIT==rank) {
const int slot=j / SPLIT;
const uint32_t a0=base+(uint32_t)(RECV_OFF+(slot*128+tid)*16);
const float4 p=ld_shared_v4(a0),q=ld_shared_v4(a0+(uint32_t)(MAXOWN*128*16));
float4 s,m;
if (j<NACC / 4) { m.x=acc0[4*j]; m.y=acc0[4*j+1]; m.z=acc0[4*j+2]; m.w=acc0[4*j+3]; }
else { m.x=acc1[4*(j-NACC / 4)]; m.y=acc1[4*(j-NACC / 4)+1]; m.z=acc1[4*(j-NACC / 4)+2]; m.w=acc1[4*(j-NACC / 4)+3]; }
if (rank==0) { s.x=(m.x+p.x)+q.x; s.y=(m.y+p.y)+q.y; s.z=(m.z+p.z)+q.z; s.w=(m.w+p.w)+q.w; }
else if (rank==1) { s.x=(p.x+m.x)+q.x; s.y=(p.y+m.y)+q.y; s.z=(p.z+m.z)+q.z; s.w=(p.w+m.w)+q.w; }
else { s.x=(p.x+q.x)+m.x; s.y=(p.y+q.y)+m.y; s.z=(p.z+q.z)+m.z; s.w=(p.w+q.w)+m.w; }
const int tok=8*(j<NACC / 4 ? j : j-NACC / 4)+tq,row=row0+rr+(j<NACC / 4 ? 0 : 64);
float*o=out+(size_t)tok*(size_t)ldo+(size_t)row;
o[0]=s.x; o[ldo]=s.y; o[8]=s.z; o[ldo+8]=s.w;
}
}
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,
const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,
CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode_fn() {
static EncodeTiledFn fn=nullptr;
if (!fn) {
void*p=nullptr; cudaDriverEntryPointQueryResult q;
cudaError_t e=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q);
TORCH_CHECK(e==cudaSuccess&&q==cudaDriverEntryPointSuccess&&p!=nullptr,"cuTensorMapEncodeTiled lookup failed");
fn=(EncodeTiledFn)p;
}
return fn;
}
static void encode_map2(CUtensorMap*mp,const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows) {
cuuint64_t gdim[2]={cols,rows};
cuuint64_t gstride[1]={cols*2};
cuuint32_t box[2]={64,box_rows};
cuuint32_t estr[2]={1,1};
CUresult r=get_encode_fn()(mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),gdim,gstride,box,estr,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);
}
struct MapSlot { const void*ptr=nullptr; uint64_t rows=0,cols=0; uint32_t box=0; alignas(64) CUtensorMap mp; };
static CUtensorMap map_for(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows) {
static MapSlot slots[16];
static int next=0;
for (int i=0; i<16; ++i)
if (slots[i].ptr==ptr&&slots[i].rows==rows&&slots[i].cols==cols&&slots[i].box==box_rows) return slots[i].mp;
alignas(64) CUtensorMap mp;
encode_map2(&mp,ptr,rows,cols,box_rows);
MapSlot&s=slots[next]; next=(next+1)&15;
s.mp=mp; s.ptr=ptr; s.rows=rows; s.cols=cols; s.box=box_rows;
return mp;
}
static size_t smem_of() { return (size_t)RING+RECV_BYTES+BARS_BYTES+1024; }
static int g_max_active=-2;
static cudaLaunchConfig_t launch_cfg(int grid,cudaLaunchAttribute*attr) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)grid);
cfg.blockDim=dim3(160);
cfg.dynamicSmemBytes=smem_of();
cfg.stream=K3_ST;
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=(unsigned)SPLIT; attr[0].val.clusterDim.y=1; attr[0].val.clusterDim.z=1;
"""
)
 + CU_shared_275
 + r"""return cfg;
}
std::vector<int64_t>k3_setup(int64_t grid) {
const void*k=(const void*)k3_kernel;
cudaFuncAttributes fa; check(cudaFuncGetAttributes(&fa,k));
check(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem_of()));
check(cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg=launch_cfg((int)grid,attr);
int ncl=-1;
if (cudaOccupancyMaxActiveClusters(&ncl,k,&cfg)!=cudaSuccess) { cudaGetLastError(); ncl=-1; }
const int n=ncl<0 ?-1 : SPLIT*ncl;
g_max_active=n;
return {(int64_t)fa.numRegs,(int64_t)fa.localSizeBytes,(int64_t)smem_of(),(int64_t)n,(int64_t)fa.maxThreadsPerBlock,(int64_t)SPLIT};
}
void k3_run(torch::Tensor x,torch::Tensor W,torch::Tensor wimg,torch::Tensor out,torch::Tensor stamps) {
TORCH_CHECK(x.is_cuda()&&W.is_cuda()&&out.is_cuda()&&wimg.is_cuda(),"k3: CUDA tensors");
TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&W.scalar_type()==torch::kBFloat16&&out.scalar_type()==torch::kFloat,"k3: x / W bf16, out fp32");
TORCH_CHECK(x.is_contiguous()&&W.is_contiguous()&&out.is_contiguous(),"k3: contiguous");
TORCH_CHECK(x.dim()==2&&W.dim()==2&&out.dim()==2,"k3: 2-D");
const int M=(int)x.size(0),K=(int)x.size(1),N=(int)W.size(0);
TORCH_CHECK(M==TOK&&(int)W.size(1)==K&&(int)out.size(0)==M&&(int)out.size(1)==N,"k3: shapes");
TORCH_CHECK(K % 64==0&&K / 64>=SPLIT&&N % ROWS==0&&N>=ROWS,"k3: K a multiple of 64 (>= 192), N a multiple of 128");
TORCH_CHECK(((uintptr_t)x.data_ptr()&15u)==0&&((uintptr_t)out.data_ptr()&15u)==0,"k3: 16-B alignment");
const int grid=SPLIT*(N / ROWS);
TORCH_CHECK(g_max_active>=grid,"k3: setup not run or the grid does not place in one wave");
TORCH_CHECK(wimg.scalar_type()==torch::kUInt8&&wimg.is_contiguous()&&wimg.numel()==(int64_t)N*K*2,"k3: the W image");
TORCH_CHECK(((uintptr_t)wimg.data_ptr()&127u)==0,"k3: the W image's 128-B alignment");
const uint8_t*wip=reinterpret_cast<const uint8_t*>(wimg.data_ptr());
alignas(64) CUtensorMap xml=map_for(x.data_ptr(),(uint64_t)M,(uint64_t)K,(uint32_t)TOK);
float*op=out.data_ptr<float>();
int ldo=N,kblocks=K / 64;
unsigned long long*stp=nullptr;
TORCH_CHECK(stamps.numel()==0,"K3 production path has no diagnostic stamp buffer");
if (stamps.numel()>0) {
TORCH_CHECK(stamps.is_cuda()&&stamps.numel()*(int64_t)stamps.element_size()>=(int64_t)grid*5*8,"k3: the stamps buffer is too small");
stp=reinterpret_cast<unsigned long long*>(stamps.data_ptr());
}
void*args[]={&xml,&wip,&op,&ldo,&kblocks,&stp};
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg=launch_cfg(grid,attr);
const cudaError_t e=cudaLaunchKernelExC(&cfg,(const void*)k3_kernel,args);
TORCH_CHECK(e==cudaSuccess,"k3 launch failed: ",cudaGetErrorString(e));
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("k3_setup",&okc_k3r::k3_setup); m.def("k3_run",&okc_k3r::k3_run); }
"""
)
def _r3_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_r3_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_r3_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=_r3_os.environ.get('TORCH_EXTENSIONS_DIR')or _r3_os.path.join(_r3_os.path.expanduser('~'),'.cache','torch_extensions', f"py{_r3_sys.version_info[0]}{_r3_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=_r3_os.path.join(root,full)
  _r3_os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_r3_tempfile.mkdtemp(prefix=f'{name}_')
 return _r3_load_inline_torch(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
def _r3_build_k3r():
 t0=_r3_time.perf_counter()
 ext=_r3_load_inline(name='okc_dl_k3r_c66c_r24nt',cpp_sources='',cuda_sources=_R3_K3R_SRC,functions=None,with_cuda=True,verbose=True,extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG','-Xptxas=-v'])
 print(f'[r3 k3r] the k3r stack TU load_inline built in {_r3_time.perf_counter() - t0:.1f} s',flush=True)
 return ext
_R3_BUILD={}
def _r3_build_run():
 try:
  _R3_BUILD['result']=_r3_build_k3r()
 except BaseException as exc:
  _R3_BUILD['result']=exc
_R3_BUILD['thread']=_r3_threading.Thread(target=_r3_build_run,name='okc-build-r3-k3r',daemon=True)
_R3_BUILD['thread'].start()
_R3_K3R_EXT=None
_R3_K3R_N=4608
_R3_LAYER={'sliding':False}
_R3_PREPARE_BUDGET_S=285.0
def _r3_k3r_stack(h,st_ours):
 W,wimg,e0=st_ours['k3r']
 out=torch.empty((h.shape[0],W.shape[0]),device=h.device,dtype=torch.float32)
 _R3_K3R_EXT.k3_run(h,W,wimg,out,e0)
 return out
def _r3_k3r_prepare(st,t_start):
 global _R3_K3R_EXT
 ours=st.get('ours')or{}
 st['ours']=ours
 ours.pop('k3r',None)
 t0=_r3_time.perf_counter()
 try:
  th=_R3_BUILD.get('thread')
  if th is None:
   raise RuntimeError('no build thread')
  th.join(max(5.0,_R3_PREPARE_BUDGET_S-(_r3_time.perf_counter()-t_start)))
  if th.is_alive():
   raise RuntimeError('the TU is still building at the prepare budget')
  ext=_R3_BUILD.get('result')
  if isinstance(ext,BaseException):
   raise ext
  if ext is None:
   raise RuntimeError('no build result')
  W=st.get('pr')
  if not isinstance(W,torch.Tensor)or tuple(W.shape)!=(_R3_K3R_N,HIDDEN)or W.dtype!=torch.bfloat16 or(not W.is_cuda)or(not W.is_contiguous()):
   raise RuntimeError(f"state['pr'] is not [{_R3_K3R_N}, {HIDDEN}] bf16 contiguous CUDA")
  dev=W.device
  tiles,kbs=(_R3_K3R_N//128,HIDDEN//64)
  grid=3*tiles
  su=[int(v)for v in ext.k3_setup(grid)]
  if su[3]<grid:
   raise RuntimeError(f'placement: max active CTAs {su[3]} < {grid}')
  if su[1]!=0:
   raise RuntimeError(f'local memory {su[1]} B (a spill or a stack frame)')
  if su[0]>255:
   raise RuntimeError(f'registers {su[0]} > 255')
  e0=torch.empty((0,),dtype=torch.int64,device=dev)
  nb=_R3_K3R_N*HIDDEN*2
  Wv=W.view(tiles,128,kbs,8,8).permute(0,2,1,3,4)
  r_=torch.arange(128,device=dev)
  c_=torch.arange(8,device=dev)
  idx=(c_[None,:]^r_[:,None]&7)[None,None,:,:,None].expand(tiles,kbs,128,8,8)
  img_bf16=torch.gather(Wv,3,idx).contiguous()
  wimg=torch.empty((nb,),dtype=torch.uint8,device=dev)
  wimg.copy_(img_bf16.view(torch.uint8).reshape(-1))
  torch.cuda.synchronize(dev)
  if wimg.data_ptr()%128!=0:
   raise RuntimeError('the image storage is not 128-B aligned')
  del img_bf16,idx,Wv
  torch.cuda.empty_cache()
  gen=torch.Generator(device=dev).manual_seed(8192+22)
  x=torch.randn((128,HIDDEN),generator=gen,device=dev).to(torch.bfloat16)
  probes=[(3+7*i,k,1.0)for i,k in enumerate([5,77,1000,4095,4096,8191,6000,8128])]
  probes+=[(70+9*i,k,2.0**(-3+2*i))for i,k in enumerate([2,500,8129,8190])]
  for row,k,sc in probes:
   x[row].zero_()
   x[row,k]=sc
  out=torch.empty((128,_R3_K3R_N),dtype=torch.float32,device=dev)
  ext.k3_run(x,W,wimg,out,e0)
  out2=torch.empty((128,_R3_K3R_N),dtype=torch.float32,device=dev)
  ext.k3_run(x,W,wimg,out2,e0)
  torch.cuda.synchronize(dev)
  ref=x.float()@W.float().T
  rel=float(((out-ref).norm()/(ref.norm()+1e-30)).item())
  exact=sum((int(torch.equal(out[row],W[:,k].float()*sc))for row,k,sc in probes))
  same=bool(torch.equal(out,out2))
  finite=bool(torch.isfinite(out).all().item())
  body=''
  try:
   P,S=dense(x,W,128,st,'pr')
   pb=P.reshape(128,-1)
   if S==1 and pb.dtype==torch.float32 and(pb.shape[1]==_R3_K3R_N):
    body= f"; the body's node on the same x: rel L2 vs ours {float(((pb - out).norm() / (out.norm() + 1e-30)).item()):.3e}, vs fp32 {float(((pb - ref).norm() / (ref.norm() + 1e-30)).item()):.3e}"
   del P,pb
  except Exception as exc:
   body= f"; the body's node not read ({type(exc).__name__})"
  del out2,ref
  torch.cuda.empty_cache()
  if not(exact==len(probes)and rel<0.0001 and same and finite):
   raise RuntimeError(f'proof failed: {exact}/{len(probes)} probe rows exact, rel {rel:.3e}, identical {same}, finite {finite}')
  del out,x
  torch.cuda.empty_cache()
  _R3_K3R_EXT=ext
  ours['k3r']=(W,wimg,e0)
  plan=(st.get('graft_lt')or{}).get(('pr',128))
  print(f"[r3 k3r] T 128 stack on sliding layers -> k3r in its own TU (PDL at entry; {grid} CTAs in {tiles} clusters of 3 x 160 threads, regs {su[0]}, local {su[1]} B, smem {su[2]} B, max active {su[3]}; proof {exact}/{len(probes)} probe rows exact, rel {rel:.3e}, two runs identical; image {nb} B from state['pr']; the body's Lt plan (pr, 128) {('present' if plan is not None else 'absent')}; {_r3_time.perf_counter() - t0:.1f} s{body})",flush=True)
 except Exception as exc:
  ours.pop('k3r',None)
  print(f"[r3 k3r] T 128 stack route dropped ({type(exc).__name__}: {str(exc)[:200]}): the body's (128, 'pr') node stays",flush=True)
_r3_prior_pool_router_fp32=_pool_router_fp32
def _pool_router_fp32(h,hr,T,state,ppick):
 ours=state.get('ours')if T==128 and _R3_LAYER['sliding']else None
 if ours and 'k3r' in ours and(ppick is True)and(_R3_K3R_EXT is not None)and(h.dtype==torch.bfloat16)and h.is_contiguous()and(tuple(h.shape)==(128,HIDDEN)):
  return(_r3_k3r_stack(h,ours).view(1,T,_R3_K3R_N),1)
 return _r3_prior_pool_router_fp32(h,hr,T,state,ppick)
_r3_prior_after_attention=_after_attention
def _after_attention(data,state,o_in,gate,T):
 if T!=128:
  return _r3_prior_after_attention(data,state,o_in,gate,T)
 cfg=data.get('config')if isinstance(data,dict)else None
 prev=_R3_LAYER['sliding']
 _R3_LAYER['sliding']=bool(isinstance(cfg,dict)and cfg.get('window',0))
 try:
  return _r3_prior_after_attention(data,state,o_in,gate,T)
 finally:
  _R3_LAYER['sliding']=prev
_r3_prior_prepare=prepare
def prepare(weights):
 t_start=_r3_time.perf_counter()
 st=_r3_prior_prepare(weights)
 _r3_k3r_prepare(st,t_start)
 return st
import hashlib as _r4_hashlib
import os as _r4_os
import sys as _r4_sys
import tempfile as _r4_tempfile
import threading as _r4_threading
import time as _r4_time
from torch.utils.cpp_extension import load_inline as _r4_cpp_load_inline
def _r4_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_r4_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_r4_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=_r4_os.environ.get('TORCH_EXTENSIONS_DIR')or _r4_os.path.join(_r4_os.path.expanduser('~'),'.cache','torch_extensions', f"py{_r4_sys.version_info[0]}{_r4_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=_r4_os.path.join(root,full)
  _r4_os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_r4_tempfile.mkdtemp(prefix=f'{name}_')
 return _r4_cpp_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
_R4_BF33_CUDA_SRC=(
r"""#include<ATen/cuda/CUDAContext.h>
#include<cuda.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<cooperative_groups.h>
#include<cstdint>
#include<cstdio>
#include<type_traits>
namespace cg=cooperative_groups;
#define BF33_PDL 1
// r49o ESCF: the o kernel's meta read hoisted above griddepcontrol.wait (PREMETA) + the escape x reads picked from the x vector registers (rs_kernel); bit-identical by construction
__device__ __forceinline__ void bf33_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void bf33_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
"""
 + CU_mma_bf16_16816_61
 + (
(
r"""__device__ __forceinline__ uint4 okc_rs_ld_na(const uint4*p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
return v;
}
template<int MT,int P,int R,int NWARP,int CL,int MINB,int DIAG,int OPT=0>
__global__ void __launch_bounds__(32*NWARP,MINB)
rs_kernel(const uint4*__restrict__ wp,const int*__restrict__ meta,const __nv_bfloat16*__restrict__ x,
__nv_bfloat16*__restrict__ out,const int m,const int n,const int k) {
static_assert(MT % 8==0&&MT<=32,"MT: whole token tiles");
static_assert(P==1||P==2||P==4,"P positions per unit (a unit stays inside one slab)");
static_assert(R>=1&&R<=4,"R row-blocks per unit");
static_assert(CL>=1&&CL<=8,"portable cluster sizes");
constexpr int G=MT / 8;
constexpr bool ACC2=(OPT&1)!=0,BMETA=(OPT&2)!=0;
constexpr bool STSEC=(OPT&64)!=0;
static_assert(!STSEC||(R==1&&DIAG!=5&&32*NWARP>=MT*8),"STSEC: the R-1 complete form, one END lane per (tok, column pair)");
""" +
CUDA_TPL_85 +
r"""constexpr int XP=20;
constexpr int PART=STSEC ? (MT*XP) : NOUT;
__shared__ __align__(16) float part[NWARP][PART];
__shared__ __align__(16) float recv[(CL>1) ? CL : 1][PART];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t4=lane&3;
const int nch=k>>10;
const int rank=(CL>1) ? (int)(blockIdx.x % CL) : 0;
const int rb0=(int)(blockIdx.x / CL)*R;
const int pos0=(rank*NWARP+warp)*P;
const int slab_c=pos0>>4,q0=pos0&15;
const int kbase=pos0*64;
uint4 pc[R][P][3];
#pragma unroll
for (int r=0; r<R; ++r) {
const uint4*gp=wp+((size_t)(((rb0+r)*nch+slab_c)*16+q0)*3)*32+lane;
#pragma unroll
for (int p=0; p<P; ++p)
#pragma unroll
for (int j=0; j<3; ++j) {
if constexpr ((OPT&4)!=0) pc[r][p][j]=okc_rs_ld_na(gp+(p*3+j)*32);
else if constexpr ((OPT&8)!=0) pc[r][p][j]=__ldcg(gp+(p*3+j)*32);
else pc[r][p][j]=__ldcs(gp+(p*3+j)*32);
}
}
int mh[R];
#pragma unroll
for (int r=0; r<R; ++r) {
const int*mp=meta+(size_t)((rb0+r)*nch+slab_c)*16;
mh[r]=BMETA ? __ldg(mp) : __ldg(mp+(lane&15));
}
#if BF33_PDL
bf33_pdl_wait(); bf33_pdl_trigger();
#endif
uint4 xv[G][2*P];
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok=8*j+g;
const __nv_bfloat16*xp=x+(size_t)tok*k+kbase+8*t4;
#pragma unroll
for (int pp=0; pp<2*P; ++pp) {
xv[j][pp]=make_uint4(0u,0u,0u,0u);
if (DIAG!=3&&tok<m) xv[j][pp]=__ldg(reinterpret_cast<const uint4*>(xp+32*pp));
}
}
float acc[R][G][4],acc2[R][G][4];
#pragma unroll
for (int r=0; r<R; ++r)
""" +
CUDA_TPL_40 +
r"""}
auto rs_escapes=[&]() {
if constexpr (!NOESC) {
#pragma unroll
for (int r=0; r<R; ++r) {
const int*mp=meta+(size_t)((rb0+r)*nch+slab_c)*16;
const int m0=BMETA ? mh[r] : __shfl_sync(0xffffffffu,mh[r],0);
const int nesc=(m0>>8)&0xFF;
const float wdec=__uint_as_float(((unsigned)m0&0xFFu)<<24);
if constexpr ((OPT&32)!=0) {
#pragma unroll
for (int e=1; e<16; ++e) {
const int ent=BMETA ? __ldg(mp+e) : __shfl_sync(0xffffffffu,mh[r],e);
const int su=(int)((unsigned)ent>>24)-4*q0;
const int le=(ent>>19)&31,slot=(ent>>16)&7;
const bool live=(e<=nesc)&&(su>=0)&&(su<4*P)&&((le>>2)==g);
const float delta=live ? (__uint_as_float(((unsigned)ent&0xFFFFu)<<16)-wdec) : 0.f;
const int kabs=kbase+32*(su>>1)+8*(le&3)+4*(su&1)+((slot&1)|((slot>>2)<<1));
const bool hi=((slot>>1)&1)!=0;
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok0=8*j+2*t4;
const float x0=(live&&tok0<m) ? __bfloat162float(x[(size_t)tok0*k+kabs]) : 0.f;
const float x1=(live&&tok0+1<m) ? __bfloat162float(x[(size_t)(tok0+1)*k+kabs]) : 0.f;
""" +
CUDA_TPL_33 +
r"""} else {
for (int e=1; e<=nesc; ++e) {
const int ent=BMETA ? __ldg(mp+e) : __shfl_sync(0xffffffffu,mh[r],e);
const int su=(int)((unsigned)ent>>24)-4*q0;
if (su<0||su>=4*P) continue;
const int le=(ent>>19)&31,slot=(ent>>16)&7;
const float delta=__uint_as_float(((unsigned)ent&0xFFFFu)<<16)-wdec;
const int kabs=kbase+32*(su>>1)+8*(le&3)+4*(su&1)+((slot&1)|((slot>>2)<<1));
const bool hi=((slot>>1)&1)!=0;
const int widx=2*su+((slot>>2)&1);
const int src0=8*t4+(le&3);
unsigned xe0[G],xe1[G];
#pragma unroll
for (int j=0; j<G; ++j) {
unsigned wsel=0u;
#pragma unroll
for (int pp=0; pp<2*P; ++pp) {
const uint4 q=xv[j][pp];
const unsigned wq=((widx&3)==0) ? q.x : ((widx&3)==1) ? q.y : ((widx&3)==2) ? q.z : q.w;
wsel=((widx>>2)==pp) ? wq : wsel;
}
xe0[j]=__shfl_sync(0xffffffffu,wsel,src0);
xe1[j]=__shfl_sync(0xffffffffu,wsel,src0+4);
}
if ((le>>2)==g) {
#pragma unroll
for (int j=0; j<G; ++j) {
const int tok0=8*j+2*t4;
float x0,x1;
if constexpr (DIAG==3) {
x0=(tok0<m) ? __bfloat162float(x[(size_t)tok0*k+kabs]) : 0.f;
x1=(tok0+1<m) ? __bfloat162float(x[(size_t)(tok0+1)*k+kabs]) : 0.f;
} else {
const unsigned h0=(slot&1) ? (xe0[j]>>16) : (xe0[j]&0xFFFFu);
const unsigned h1=(slot&1) ? (xe1[j]>>16) : (xe1[j]&0xFFFFu);
x0=(tok0<m) ? __uint_as_float(h0<<16) : 0.f;
x1=(tok0+1<m) ? __uint_as_float(h1<<16) : 0.f;
}
"""
)
 + CU_reuse_shared_63
 + r"""if constexpr ((OPT&16)!=0) rs_escapes();
#pragma unroll
for (int r=0; r<R; ++r) {
const unsigned base4=((unsigned)(BMETA ? mh[r] : __shfl_sync(0xffffffffu,mh[r],0))&0xFFu)*0x01010101u;
#pragma unroll
for (int p=0; p<P; ++p) {
#pragma unroll
for (int q=0; q<4; ++q) {
const uint4 lw=pc[r][p][q>>1];
const unsigned lo0=(q&1) ? lw.z : lw.x;
const unsigned lo1=(q&1) ? lw.w : lw.y;
const uint4 nw=pc[r][p][2];
"""
 + CU_reuse_shared_43
 + (
r"""const unsigned b0=(s&1) ? xv[j][pp].z : xv[j][pp].x;
const unsigned b1=(s&1) ? xv[j][pp].w : xv[j][pp].y;
""" +
CUDA_TPL_20 +
r"""}
if constexpr (ACC2) {
#pragma unroll
for (int r=0; r<R; ++r)
#pragma unroll
for (int j=0; j<G; ++j)
#pragma unroll
for (int c=0; c<4; ++c) acc[r][j][c]+=acc2[r][j][c];
}
if constexpr ((OPT&16)==0) rs_escapes();
#pragma unroll
for (int r=0; r<R; ++r)
#pragma unroll
for (int j=0; j<G; ++j) {
if constexpr (STSEC) {
const int tb=(8*j+2*t4)*XP+g;
part[warp][tb]=acc[r][j][0];
part[warp][tb+XP]=acc[r][j][1];
part[warp][tb+8]=acc[r][j][2];
part[warp][tb+XP+8]=acc[r][j][3];
} else {
*reinterpret_cast<float4*>(&part[warp][((r*G+j)*32+lane)*4])=
make_float4(acc[r][j][0],acc[r][j][1],acc[r][j][2],acc[r][j][3]);
}
}
__syncthreads();
auto store_i=[&](const int i,const float v) {
const int r=i / (G*128),rem=i-r*(G*128);
""" +
CUDA_TPL_52 +
r"""};
if constexpr (STSEC) {
if constexpr (CL==1) {
"""
)
 + CU_reuse_shared_49
)
 + CU_shared_194
 + (
r"""} else {
cg::cluster_group cluster=cg::this_cluster();
float*r0=cluster.map_shared_rank(&recv[0][0],0)+rank*PART;
"""
 + CU_reuse_shared_49
 + r"""v0+=pr.x;
v1+=pr.y;
}
*reinterpret_cast<float2*>(r0+tok*XP+2*q)=make_float2(v0,v1);
}
cluster.sync();
if (rank==0&&tid<MT*8) {
const int tok=8*(warp>>1)+2*(warp&1)+(lane>>4)+4*((lane>>3)&1),q=lane&7;
float v0=0.f,v1=0.f;
#pragma unroll
for (int c=0; c<CL; ++c) {
const float2 pr=*reinterpret_cast<const float2*>(&recv[c][tok*XP+2*q]);
"""
)
 + CU_shared_194
 + r"""}
} else if constexpr (CL==1||DIAG==5) {
for (int i=tid; i<NOUT; i+=NT) {
float v=0.f;
#pragma unroll
for (int w=0; w<NWARP; ++w) v+=part[w][i];
store_i(i,v);
}
} else {
cg::cluster_group cluster=cg::this_cluster();
float*r0=cluster.map_shared_rank(&recv[0][0],0)+rank*NOUT;
for (int i=tid; i<NOUT; i+=NT) {
float v=0.f;
#pragma unroll
for (int w=0; w<NWARP; ++w) v+=part[w][i];
r0[i]=v;
}
cluster.sync();
if (rank==0) {
for (int i=tid; i<NOUT; i+=NT) {
float v=0.f;
#pragma unroll
for (int c=0; c<CL; ++c) v+=recv[c][i];
store_i(i,v);
}
}
}
}
template<int ID,int MT,int P,int R,int NWARP,int CL,int MINB,int DIAG=0,int OPT=0>
struct RsVariant {
static constexpr int NT=32*NWARP;
static inline int s_slots=0;
static auto kernel() { return rs_kernel<MT,P,R,NWARP,CL,MINB,DIAG,OPT>; }
"""
 + CU_setup_120
 + (
r"""if constexpr (CL>1) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(2048);
cfg.blockDim=dim3(NT);
cfg.dynamicSmemBytes=0;
""" +
CUDA_TPL_58 +
r"""cfg.attrs=attr; cfg.numAttrs=1;
int nc=-1;
if (cudaOccupancyMaxActiveClusters(&nc,(const void*)kfn,&cfg)!=cudaSuccess) { cudaGetLastError(); nc=-1; }
if (nc>0) s_slots=nc*CL;
printf("[okc] %s: MT %d P %d R %d NWARP %d CL %d MINB %d DIAG %d OPT %d: regs %d, local %zu B, CTAs/SM %d, active clusters %d -> %d CTAs per wave\n",
name,MT,P,R,NWARP,CL,MINB,DIAG,OPT,regs,local,nb,nc,s_slots);
} else {
printf("[okc] %s: MT %d P %d R %d NWARP %d CL %d MINB %d DIAG %d OPT %d: regs %d, local %zu B, CTAs/SM %d -> %d CTAs per wave\n",
name,MT,P,R,NWARP,CL,MINB,DIAG,OPT,regs,local,nb,s_slots);
}
""" +
CUDA_TPL_11 +
r"""TORCH_CHECK(m>=1&&m<=MT,"rs: m out of bucket");
TORCH_CHECK(k==64*CL*NWARP*P,"rs: k does not match the variant (CL x NWARP x P positions)");
TORCH_CHECK(n % (16*R)==0,"rs: n must be a multiple of 16 R");
TORCH_CHECK(wp.scalar_type()==torch::kUInt8&&(int64_t)(n / 16)*(k / 1024)*24576<=wp.numel(),"rs: packed weight too small for n");
TORCH_CHECK(meta.scalar_type()==torch::kInt32&&(int64_t)(n / 16)*(k / 1024)*16<=meta.numel(),"rs: meta too small for n");
TORCH_CHECK(out.size(0)==m,"rs: out rows");
const unsigned grid=(unsigned)((n / (16*R))*CL);
auto kfn=kernel();
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);
cfg.blockDim=dim3(NT);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream().stream();
""" +
CUDA_TPL_58 +
r"""cfg.attrs=attr; cfg.numAttrs=(CL>1) ? 1 : 0;
const cudaError_t e=cudaLaunchKernelEx(&cfg,kfn,
""" +
CUDA_TPL_30 +
r"""TORCH_CHECK(e==cudaSuccess,"rs launch failed: ",cudaGetErrorString(e));
}
};
template<int MT,int P,int R,int NWARP,int D,int KPOS,int MINB,int DIAG,int OPT,int DX>
"""
)
 + CU___launch_bounds___273
 + r"""__nv_bfloat16*__restrict__ out,const int m,const int n,const int k) {
"""
 + CU_shared_40
 + CU_shared_203
 + r"""const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t4=lane&3;
"""
 + CU_shared_227
 + r"""for (int r=0; r<RW; ++r) gp[r]=wp+((size_t)(rbw+r)*nch*16+pos0)*96+lane;
"""
 + CU_shared_232
 + r"""uint4 pc[D][RW][P][3];
uint4 xv[DXE][G][2*P];
int mh[D][RW];
int mh0[RW];
if constexpr (!MH_RING) {
"""
 + CU_shared_84
 + r"""for (int j=0; j<3; ++j) pc[d][r][p][j]=__ldcg(gp[r]+off+(p*3+j)*32);
if constexpr (DXE==D) issue_x(d,u);
"""
 + CU_shared_17
 + r"""auto compute=[&](const int d,const int dx) {
"""
 + CU_shared_152
 + (
r"""const uint4 nw=pc[d][r][p][2];
"""
 + CU_reuse_shared_43
 + r"""const unsigned b0=(s&1) ? xv[dx][j][pp].z : xv[dx][j][pp].x;
const unsigned b1=(s&1) ? xv[dx][j][pp].w : xv[dx][j][pp].y;
"""
)
 + CU_shared_137
 + r"""if constexpr (ESCF) escape_correction();
if constexpr (ESCM) escape_prefetch();
#if BF33_PDL
bf33_pdl_wait(); bf33_pdl_trigger();
#endif
constexpr int UMID=((U / PER) / 2)*PER;
if constexpr (UNROLL||UNROLL2) {
auto round_body=[&](const int ub) {
"""
 + CU_shared_188
 + CUDA_shared9
 + CU_shared_188
 + CUDA_shared6
 + CU_shared_237
 + r"""__syncthreads();
"""
 + CU_shared_133
 + r"""template<int ID,int MT,int P,int R,int NWARP,int D,int KPOS,int MINB,int DIAG=0,int OPT=5,int DX=0>
struct RspVariant {
static constexpr int NT=32*NWARP;
static inline int s_slots=0;
static auto kernel() { return rsp_kernel<MT,P,R,NWARP,D,KPOS,MINB,DIAG,OPT,DX>; }
"""
 + CU_setup_120
 + (
(
r"""printf("[okc] %s: MT %d P %d R %d NWARP %d D %d DX %d KPOS %d MINB %d DIAG %d OPT %d: regs %d, local %zu B, CTAs/SM %d -> %d CTAs per wave; "
"%d positions per warp, %d units, %d KB in flight per warp\n",
name,MT,P,R,NWARP,D,(DX==0) ? D : DX,KPOS,MINB,DIAG,OPT,regs,local,nb,s_slots,KPOS / (((OPT&128)!=0) ? (NWARP / R) : NWARP),KPOS / (((OPT&128)!=0) ? (NWARP / R) : NWARP) / P,(D*P*3) / 2);
""" +
CUDA_TPL_11 +
r"""TORCH_CHECK(m>=1&&m<=MT,"rsp: m out of bucket");
TORCH_CHECK(k==64*KPOS,"rsp: k does not match the variant (KPOS positions per row-block)");
TORCH_CHECK(n % (16*R)==0,"rsp: n must be a multiple of 16 R");
TORCH_CHECK(wp.scalar_type()==torch::kUInt8&&(int64_t)(n / 16)*(k / 1024)*24576<=wp.numel(),"rsp: packed weight too small for n");
TORCH_CHECK(meta.scalar_type()==torch::kInt32&&(int64_t)(n / 16)*(k / 1024)*16<=meta.numel(),"rsp: meta too small for n");
TORCH_CHECK(out.size(0)==m,"rsp: out rows");
const unsigned grid=(unsigned)(n / (16*R));
"""
)
 + CU_reuse_shared_26
 + (
r"""TORCH_CHECK(e==cudaSuccess,"rsp launch failed: ",cudaGetErrorString(e));
}
};
__device__ __forceinline__ uint4 rsw_ld16(const uint4*p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ unsigned rsw_patch_half(const unsigned a,const unsigned raw,const bool hi) {
return hi ? ((a&0x0000FFFFu)|(raw<<16)) : ((a&0xFFFF0000u)|raw);
}
template<int MT,int WR,int KW,int KPOS,int SL,int ORD,int OPT,int DIAG>
__global__ void __launch_bounds__(32*WR*KW,1)
rsw_kernel(const uint4*__restrict__ wp,const int*__restrict__ meta,const __nv_bfloat16*__restrict__ x,
__nv_bfloat16*__restrict__ out,const int m,const int n,const int k) {
static_assert(MT==8,"rsw: one token tile (m <= 8)");
static_assert(KPOS % KW==0,"rsw: the positions split over the K strips");
static_assert(SL==1||SL==2,"rsw: one or two units in flight per warp");
static_assert(ORD==0||ORD==1,"rsw: the unit order");
constexpr int NWARP=WR*KW;
constexpr int L=KPOS / KW;
static_assert(L>=SL&&L<=16&&(16 % L)==0&&(L % SL)==0,"rsw: a strip lies inside one slab, whole slot rounds");
constexpr bool WCG=(OPT&1)!=0,BAND=(OPT&2)!=0,FENCE=(OPT&4)!=0,XAHEAD=(OPT&8)!=0;
constexpr bool EARLY=(OPT&16)!=0,XEARLY=(OPT&32)!=0,R0LATE=(OPT&64)!=0;
static_assert(EARLY||!XEARLY,"rsw: XEARLY needs EARLY");
static_assert(XEARLY||!R0LATE,"rsw: R0LATE needs XEARLY");
constexpr bool LOADS_ONLY=(DIAG==6);
__shared__ __align__(16) float4 part[NWARP][32];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t4=lane&3;
const int rg=warp % WR,ks=warp / WR;
const int rb=(int)blockIdx.x*WR+rg;
const int pos0=ks*L,slab=pos0>>4,q0=pos0&15;
const int nch=k>>10;
const int n_rb=n>>4;
const size_t wstride=BAND ? (size_t)n_rb*96 : (size_t)96;
const uint4*wn=wp+(BAND ? ((size_t)pos0*n_rb+rb)*96 : ((size_t)rb*KPOS+pos0)*96)+lane;
const int tok=(g<m) ? g : (m-1);
const __nv_bfloat16*xn=x+(size_t)tok*k+pos0*64+8*t4;
float acc[4]={0.f,0.f,0.f,0.f};
uint4 w[SL][3];
auto issue=[&](auto stag) {
constexpr int s=decltype(stag)::value;
if constexpr (WCG) { w[s][0]=__ldcg(wn); w[s][1]=__ldcg(wn+32); w[s][2]=__ldcg(wn+64); }
else { w[s][0]=rsw_ld16(wn); w[s][1]=rsw_ld16(wn+32); w[s][2]=rsw_ld16(wn+64); }
wn+=wstride;
};
uint4 xa=make_uint4(0u,0u,0u,0u),xb=make_uint4(0u,0u,0u,0u);
auto load_x=[&](uint4&p0,uint4&p1) {
p0=__ldg(reinterpret_cast<const uint4*>(xn));
p1=__ldg(reinterpret_cast<const uint4*>(xn+32));
xn+=64;
};
if constexpr (EARLY) {
issue(std::integral_constant<int,0>{});
if constexpr (SL==2) issue(std::integral_constant<int,1>{});
if constexpr (XEARLY||XAHEAD) load_x(xa,xb);
}
#if BF33_PDL
bf33_pdl_wait(); bf33_pdl_trigger();
#endif
const int mh=__ldg(meta+((size_t)rb*nch+slab)*16+(lane&15));
const int m0=__shfl_sync(0xffffffffu,mh,0);
const unsigned base4=((unsigned)m0&0xFFu)*0x01010101u;
const int nesc=(m0>>8)&0xFF;
int ecur=1;
unsigned enext=0xFFFFFFFFu;
if constexpr (!LOADS_ONLY) {
while (ecur<=nesc) {
const unsigned ent=(unsigned)__shfl_sync(0xffffffffu,mh,ecur);
if ((int)(ent>>26)>=q0) { enext=ent; break; }
++ecur;
}
}
auto next_escape=[&]() {
++ecur;
enext=(ecur<=nesc) ? (unsigned)__shfl_sync(0xffffffffu,mh,ecur) : 0xFFFFFFFFu;
};
if constexpr (!EARLY) {
issue(std::integral_constant<int,0>{});
if constexpr (SL==2) issue(std::integral_constant<int,1>{});
if constexpr (XAHEAD) load_x(xa,xb);
}
unsigned sink=0u;
auto unit=[&](const int u,auto stag,auto ftag) {
constexpr int s=decltype(stag)::value;
constexpr bool first=decltype(ftag)::value;
uint4 xc,xd;
if constexpr (XAHEAD||(XEARLY&&first)) { xc=xa; xd=xb; }
else load_x(xc,xd);
const bool more=(u+SL<L);
if constexpr (LOADS_ONLY) {
sink ^= w[s][0].x ^ w[s][0].y ^ w[s][0].z ^ w[s][0].w ^ w[s][1].x ^ w[s][1].y ^ w[s][1].z ^ w[s][1].w
^ w[s][2].x ^ w[s][2].y ^ w[s][2].z ^ w[s][2].w ^ xc.x ^ xc.y ^ xc.z ^ xc.w ^ xd.x ^ xd.y ^ xd.z ^ xd.w;
if (more) issue(stag);
if constexpr (XAHEAD) { if (u+1<L) load_x(xa,xb); }
} else if constexpr (ORD==0) {
unsigned A[16];
{
const uint4 s0=dec8_13(w[s][0].x,w[s][0].y,w[s][2].x,base4);
const uint4 s1=dec8_13(w[s][0].z,w[s][0].w,w[s][2].y,base4);
const uint4 s2=dec8_13(w[s][1].x,w[s][1].y,w[s][2].z,base4);
const uint4 s3=dec8_13(w[s][1].z,w[s][1].w,w[s][2].w,base4);
A[0]=s0.x; A[1]=s0.y; A[2]=s0.z; A[3]=s0.w;
A[4]=s1.x; A[5]=s1.y; A[6]=s1.z; A[7]=s1.w;
A[8]=s2.x; A[9]=s2.y; A[10]=s2.z; A[11]=s2.w;
A[12]=s3.x; A[13]=s3.y; A[14]=s3.z; A[15]=s3.w;
}
if constexpr (!(R0LATE&&first)) { if (more) issue(stag); }
if constexpr (FENCE) asm volatile("" ::: "memory");
if constexpr (XAHEAD) { if (u+1<L) load_x(xa,xb); }
const unsigned pos=(unsigned)(q0+u);
while ((enext>>26)==pos) {
if (((enext>>19)&31u)==(unsigned)lane) {
const int idx=(int)((enext>>24)&3u)*4+(int)((enext>>17)&3u);
const unsigned raw=enext&0xFFFFu;
const bool hi=((enext>>16)&1u)!=0;
#pragma unroll
for (int i=0; i<16; ++i)
if (idx==i) A[i]=rsw_patch_half(A[i],raw,hi);
}
next_escape();
}
mma_bf16_16816(acc,make_uint4(A[0],A[1],A[2],A[3]),xc.x,xc.y);
mma_bf16_16816(acc,make_uint4(A[4],A[5],A[6],A[7]),xc.z,xc.w);
mma_bf16_16816(acc,make_uint4(A[8],A[9],A[10],A[11]),xd.x,xd.y);
mma_bf16_16816(acc,make_uint4(A[12],A[13],A[14],A[15]),xd.z,xd.w);
if constexpr (R0LATE&&first) { if (more) issue(stag); }
} else {
#pragma unroll
for (int q=0; q<4; ++q) {
const uint4 lw=w[s][q>>1];
const unsigned lo0=(q&1) ? lw.z : lw.x,lo1=(q&1) ? lw.w : lw.y;
const unsigned nib=(q==0) ? w[s][2].x : (q==1) ? w[s][2].y : (q==2) ? w[s][2].z : w[s][2].w;
uint4 a=dec8_13(lo0,lo1,nib,base4);
const unsigned step=(unsigned)((q0+u)*4+q);
while (((enext>>24)&0xFFu)==step) {
if (((enext>>19)&31u)==(unsigned)lane) {
const int r=(int)((enext>>17)&3u);
const unsigned raw=enext&0xFFFFu;
const bool hi=((enext>>16)&1u)!=0;
if (r==0) a.x=rsw_patch_half(a.x,raw,hi);
if (r==1) a.y=rsw_patch_half(a.y,raw,hi);
if (r==2) a.z=rsw_patch_half(a.z,raw,hi);
if (r==3) a.w=rsw_patch_half(a.w,raw,hi);
}
next_escape();
}
const uint4 xv=(q<2) ? xc : xd;
const unsigned b0=(q&1) ? xv.z : xv.x,b1=(q&1) ? xv.w : xv.y;
mma_bf16_16816(acc,a,b0,b1);
}
if (more) issue(stag);
if constexpr (FENCE) asm volatile("" ::: "memory");
if constexpr (XAHEAD) { if (u+1<L) load_x(xa,xb); }
}
};
if constexpr (XEARLY) {
unit(0,std::integral_constant<int,0>{},std::true_type{});
if constexpr (SL==2) unit(1,std::integral_constant<int,1>{},std::false_type{});
#pragma unroll 1
for (int u=SL; u<L; u+=SL) {
""" +
CUDA_TPL_93 +
r"""} else {
#pragma unroll 1
for (int u=0; u<L; u+=SL) {
""" +
CUDA_TPL_93 +
r"""}
if constexpr (LOADS_ONLY) acc[0]=__uint_as_float(sink&0x3FFFFFFFu);
part[warp][lane]=make_float4(acc[0],acc[1],acc[2],acc[3]);
__syncthreads();
if (tid<WR*32) {
const int rg2=tid>>5,ln=tid&31;
float4 v=part[rg2][ln];
#pragma unroll
for (int s=1; s<KW; ++s) {
const float4 p=part[s*WR+rg2][ln];
v.x+=p.x; v.y+=p.y; v.z+=p.z; v.w+=p.w;
}
const int row=16*((int)blockIdx.x*WR+rg2)+(ln>>2);
const int tk=2*(ln&3);
__nv_bfloat16*o=out+(size_t)tk*n+row;
if (tk<m) { o[0]=__float2bfloat16_rn(v.x); o[8]=__float2bfloat16_rn(v.z); }
if (tk+1<m) { o[n]=__float2bfloat16_rn(v.y); o[n+8]=__float2bfloat16_rn(v.w); }
}
}
template<int ID,int WR,int KW,int KPOS,int SL=1,int ORD=0,int OPT=0,int DIAG=0>
struct RswVariant {
static constexpr int NT=32*WR*KW;
static inline int s_slots=0;
static inline int s_regs=-1;
static inline int s_local=0;
static inline int s_per_sm=-1;
static auto kernel() { return rsw_kernel<8,WR,KW,KPOS,SL,ORD,OPT,DIAG>; }
"""
)
 + CU_reuse_setup_16
 + (
r"""s_slots=nb*sms; s_regs=regs; s_local=(int)local; s_per_sm=nb;
printf("[okc] %s: rsw WR %d KW %d KPOS %d SL %d ORD %d OPT %d DIAG %d: regs %d, local %zu B, CTAs/SM %d -> %d CTAs per wave; %d positions per strip, "
"%d threads, %d B static smem\n",name,WR,KW,KPOS,SL,ORD,OPT,DIAG,regs,local,nb,s_slots,KPOS / KW,NT,(int)sizeof(float4)*32*WR*KW);
""" +
CUDA_TPL_11 +
r"""TORCH_CHECK(m>=1&&m<=8,"rsw: m out of bucket");
TORCH_CHECK(k==64*KPOS,"rsw: k does not match the variant");
TORCH_CHECK(n % (16*WR)==0,"rsw: n must be a multiple of 16 WR");
TORCH_CHECK(wp.scalar_type()==torch::kUInt8&&(int64_t)(n / 16)*(k / 1024)*24576<=wp.numel(),"rsw: packed weight too small");
TORCH_CHECK(meta.scalar_type()==torch::kInt32&&(int64_t)(n / 16)*(k / 1024)*16<=meta.numel(),"rsw: meta too small");
TORCH_CHECK(out.size(0)==m,"rsw: out rows");
const unsigned grid=(unsigned)(n / (16*WR));
"""
)
 + CU_reuse_shared_26
 + r"""TORCH_CHECK(e==cudaSuccess,"rsw launch failed: ",cudaGetErrorString(e));
}
};
using S883=RsVariant<883,8,2,1,8,1,4,0,81>;
using T5971=RspVariant<5971,8,1,2,16,4,128,1,0,201>;
using T7012=RswVariant<7012,2,16,128,1,0,18,0>;
using S812=RsVariant<812,16,4,1,4,1,4>;
template<typename V,int CL_>
static void bf33_launch_cfg(const void*kfn,unsigned grid,unsigned nt,const torch::Tensor&x,const torch::Tensor&wp,
const torch::Tensor&meta,torch::Tensor&out,int m,int n,int k,const char*who) {
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);
cfg.blockDim=dim3(nt);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream().stream();
cudaLaunchAttribute attr[2];
int na=0;
if constexpr (CL_>1) {
attr[na].id=cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=(unsigned)CL_; attr[na].val.clusterDim.y=1; attr[na].val.clusterDim.z=1;
++na;
}
#if BF33_PDL
"""
)
 + CU_shared_303
 + r"""#endif
cfg.attrs=attr; cfg.numAttrs=na;
const uint4*wpp=reinterpret_cast<const uint4*>(wp.data_ptr());
const int*mp=reinterpret_cast<const int*>(meta.data_ptr());
const __nv_bfloat16*xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
__nv_bfloat16*op=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const cudaError_t e=cudaLaunchKernelEx(&cfg,(void (*)(const uint4*,const int*,const __nv_bfloat16*,__nv_bfloat16*,int,int,int))kfn,wpp,mp,xp,op,m,n,k);
TORCH_CHECK(e==cudaSuccess,who," launch failed: ",cudaGetErrorString(e));
}
static void bf33_checks(const torch::Tensor&x,const torch::Tensor&wp,const torch::Tensor&meta,const torch::Tensor&out,int mt,int kwant,int nmul,const char*who) {
TORCH_CHECK(x.is_cuda()&&wp.is_cuda()&&meta.is_cuda()&&out.is_cuda(),who,": cuda tensors");
TORCH_CHECK(x.is_contiguous()&&wp.is_contiguous()&&meta.is_contiguous()&&out.is_contiguous(),who,": contiguous tensors");
TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&out.scalar_type()==torch::kBFloat16,who,": bf16 x / out");
const int m=(int)x.size(0),k=(int)x.size(1),n=(int)out.size(1);
TORCH_CHECK(m>=1&&m<=mt,who,": m out of bucket");
TORCH_CHECK(k==kwant,who,": k does not match the variant");
TORCH_CHECK(n % nmul==0,who,": n must be a multiple of ",nmul);
TORCH_CHECK(wp.scalar_type()==torch::kUInt8&&(int64_t)(n / 16)*(k / 1024)*24576<=wp.numel(),who,": packed weight too small for n");
TORCH_CHECK(meta.scalar_type()==torch::kInt32&&(int64_t)(n / 16)*(k / 1024)*16<=meta.numel(),who,": meta too small for n");
TORCH_CHECK(out.size(0)==m,who,": out rows");
}
void bf33_setup() {
S883::setup("S883");
T5971::setup("T5971");
T7012::setup("T7012");
S812::setup("S812");
}
int64_t bf33_occ(int64_t which) {
switch (which) {
case 883: return S883::s_slots;
case 5971: return T5971::s_slots;
case 7012: return T7012::s_slots;
case 812: return S812::s_slots;
default: return-1;
}
}
void bf33_launch(int64_t which,torch::Tensor x,torch::Tensor wp,torch::Tensor meta,torch::Tensor out) {
const int m=(int)x.size(0),k=(int)x.size(1),n=(int)out.size(1);
if (which==883) {
bf33_checks(x,wp,meta,out,8,64*1*8*2,16,"bf33 S883");
bf33_launch_cfg<S883,1>((const void*)S883::kernel(),(unsigned)(n / 16),(unsigned)S883::NT,x,wp,meta,out,m,n,k,"bf33 S883");
} else if (which==5971) {
bf33_checks(x,wp,meta,out,8,64*128,32,"bf33 T5971");
bf33_launch_cfg<T5971,1>((const void*)T5971::kernel(),(unsigned)(n / 32),(unsigned)T5971::NT,x,wp,meta,out,m,n,k,"bf33 T5971");
} else if (which==7012) {
bf33_checks(x,wp,meta,out,8,64*128,32,"bf33 T7012");
bf33_launch_cfg<T7012,1>((const void*)T7012::kernel(),(unsigned)(n / 32),(unsigned)T7012::NT,x,wp,meta,out,m,n,k,"bf33 T7012");
} else if (which==812) {
bf33_checks(x,wp,meta,out,16,64*1*4*4,16,"bf33 S812");
bf33_launch_cfg<S812,1>((const void*)S812::kernel(),(unsigned)(n / 16),(unsigned)S812::NT,x,wp,meta,out,m,n,k,"bf33 S812");
} else {
TORCH_CHECK(false,"bf33: unknown variant ",which);
}
}
"""
)
_R4_BF33_CPP_SRC='\n#include <torch/extension.h>\nvoid bf33_setup();\nint64_t bf33_occ(int64_t which);\nvoid bf33_launch(int64_t which, torch::Tensor x, torch::Tensor wp, torch::Tensor meta, torch::Tensor out);\n'
_R4_BUILDS={}
_R4_THREADS={}
_R4_BF33_EXT=None
def _r4_build_bf33():
 t0=_r4_time.perf_counter()
 ext=_r4_load_inline(name='okc_c66i_bf39_t5971_t7012_s883_s812_r39',cpp_sources=[_R4_BF33_CPP_SRC],cuda_sources=[_R4_BF33_CUDA_SRC],functions=['bf33_setup','bf33_occ','bf33_launch'],extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG'],verbose=False)
 print(f'[r4 o8] the S883 TU loaded in {_r4_time.perf_counter() - t0:.1f} s (thread form)',flush=True)
 return ext
def _r4_start(key,fn):
 def run():
  try:
   _R4_BUILDS[key]=fn()
  except BaseException as exc:
   _R4_BUILDS[key]=exc
 th=_r4_threading.Thread(target=run,name=f'okc-r4-{key}',daemon=True)
 th.start()
 _R4_THREADS[key]=th
_r4_start('bf33',_r4_build_bf33)
_R4_PACK_ESC_MAX=15
def _r4_pack13(wf:torch.Tensor):
 n_rb,ksteps,lanes,slots=wf.shape
 assert lanes==32 and slots==8 and(ksteps%64==0),wf.shape
 nch=ksteps//64
 ns=n_rb*nch
 dev=wf.device
 bits=wf.contiguous().view(torch.int16).view(ns,64,32,8).to(torch.int32)&65535
 eh=bits>>8&127
 hist=torch.zeros((ns,128),dtype=torch.int32,device=dev)
 hist.scatter_add_(1,eh.view(ns,-1).to(torch.int64),torch.ones((ns,64*256),dtype=torch.int32,device=dev))
 cum=torch.cat([torch.zeros((ns,1),dtype=torch.int32,device=dev),hist.cumsum(1,dtype=torch.int32)],1)
 win=cum[:,8:129]-cum[:,0:121]
 base=win.argmax(1).to(torch.int32)
 d=eh-base.view(ns,1,1,1)
 inwin=(d>=0)&(d<8)
 nesc=(~inwin).view(ns,-1).sum(1,dtype=torch.int32)
 if int(nesc.max())>_R4_PACK_ESC_MAX:
  return None
 zero=torch.zeros_like(bits)
 nib=torch.where(inwin,bits>>15<<3|d&7,zero)
 low=torch.where(inwin,bits&255,zero)
 low_g=low.view(ns,16,4,32,8).permute(0,1,3,2,4).reshape(ns,16,32,32)
 nib_g=nib.view(ns,16,4,32,8).permute(0,1,3,2,4).reshape(ns,16,32,4,8)
 piece0=low_g[...,0:16]
 piece1=low_g[...,16:32]
 nlo,nhi=(nib_g[...,0:4],nib_g[...,4:8])
 piece2=((nlo&8)<<4|nlo&7|(nhi&7)<<4|nhi&8).reshape(ns,16,32,16)
 packed=torch.stack([piece0,piece1,piece2],2).to(torch.uint8).contiguous().view(-1)
 meta=torch.full((ns,16),-1,dtype=torch.int64,device=dev)
 meta[:,0]=(base|nesc<<8).to(torch.int64)
 idx=(~inwin).nonzero()
 if idx.shape[0]:
  slab,step,lane_i,slot=idx.unbind(1)
  vals=bits[slab,step,lane_i,slot].to(torch.int64)
  entry=step<<24|lane_i<<19|slot<<16|vals
  counts=nesc.to(torch.int64)
  starts=torch.cumsum(counts,0)-counts
  rank=torch.arange(idx.shape[0],device=dev)-starts[slab]
  meta[slab,1+rank]=entry
 return(packed,meta.to(torch.int32))
def _r4_unpack13(packed:torch.Tensor,meta:torch.Tensor,ns:int)->torch.Tensor:
 p=packed.view(ns,16,3,32,16).to(torch.int32)
 base=(meta[:,0].to(torch.int32)&255).view(ns,1,1,1)
 low=torch.cat([p[:,:,0],p[:,:,1]],-1)
 byte=p[:,:,2].view(ns,16,32,4,4)
 nlo=byte>>4&8|byte&7
 nhi=byte>>4&7|byte&8
 nibs=torch.cat([nlo,nhi],-1).reshape(ns,16,32,32)
 hi=(nibs&8)<<4|(nibs&7)+base
 val=(hi<<8|low).view(ns,16,32,4,8).permute(0,1,3,2,4).reshape(ns,64,32,8).contiguous()
 e=meta[:,1:].to(torch.int64)&4294967295
 valid=e!=4294967295
 if bool(valid.any()):
  idx=valid.nonzero()
  ent=e[valid]
  val[idx[:,0],ent>>24,ent>>19&31,ent>>16&7]=(ent&65535).to(torch.int32)
 return val
def _r4_repack_rs(w:torch.Tensor)->torch.Tensor:
 n,kk=w.shape
 assert n%16==0 and kk%32==0,w.shape
 tiles=w.view(n//16,16,kk//32,32).permute(0,2,1,3).reshape(n//16,kk//32,512)
 lane=torch.arange(32,device=w.device)
 g,t=(lane//4,lane%4)
 rows=torch.stack([g,g,g+8,g+8,g,g,g+8,g+8],1)
 coff=torch.tensor([0,1,0,1,2,3,2,3],device=w.device).view(1,8)
 idx=torch.cat([(rows*32+(8*t+4*e).view(32,1)+coff).reshape(-1)for e in(0,1)])
 return tiles[:,:,idx].reshape(n//16,kk//16,32,8).contiguous()
def _r4_join(key,deadline):
 th=_R4_THREADS.get(key)
 if th is not None:
  th.join(max(10.0,deadline-_r4_time.perf_counter()))
  if th.is_alive():
   raise RuntimeError(f'the {key} TU is still building past the budget')
 res=_R4_BUILDS.get(key)
 if res is None:
  raise RuntimeError(f'the {key} TU left no build result')
 if isinstance(res,BaseException):
  raise res
 return res
def _r4_recover():
 try:
  torch.cuda.synchronize()
  (torch.zeros((1,),device='cuda')+1).sum().item()
 except Exception:
  pass
def _r4_o8_run(r4,x):
 out=torch.empty((x.shape[0],8192),device=x.device,dtype=torch.bfloat16)
 _R4_BF33_EXT.bf33_launch(883,x,r4['o8_r'],r4['o8_rm'],out)
 return out
def _r4_prepare_o8(r4,w,dev,deadline):
 global _R4_BF33_EXT
 r4['o8_ok']=False
 t0=_r4_time.perf_counter()
 try:
  ext=_r4_join('bf33',deadline)
  ext.bf33_setup()
  occ=int(ext.bf33_occ(883))
  if occ<512:
   raise RuntimeError(f'resident CTA slots {occ} below the grid 512')
  wf=_r4_repack_rs(w)
  r=_r4_pack13(wf)
  if r is None:
   raise RuntimeError("an o slab needs more than the pack's escapes in the rs order")
  packed,meta=r
  ns=meta.shape[0]
  ref=wf.contiguous().view(torch.int16).view(ns,64,32,8).to(torch.int32)&65535
  if not torch.equal(_r4_unpack13(packed,meta,ns),ref):
   raise RuntimeError('the o rs-order pack does not round-trip')
  nesc=int((meta[:,0]>>8&255).sum())
  del wf,ref
  _R4_BF33_EXT=ext
  r4['o8_r'],r4['o8_rm']=(packed,meta)
  gen=torch.Generator(device=dev).manual_seed(331133)
  info=[]
  for mm in(1,2,5,8):
   xo=(torch.randn((mm,1024),generator=gen,device=dev,dtype=torch.float32)*0.5).to(torch.bfloat16)
   got=_r4_o8_run(r4,xo)
   got2=_r4_o8_run(r4,xo)
   if not torch.equal(got,got2):
    raise RuntimeError(f'the o kernel is not deterministic at m {mm}')
   want=xo.float()@w.float().t()
   err=((got.float()-want).abs()/(want.abs()+0.01)).max().item()
   if not err<0.02:
    raise RuntimeError(f'o parity at m {mm}: rel err {err:.3e} vs the fp32 product')
   info.append(f'm {mm} err {err:.2e}')
  torch.cuda.synchronize()
  r4['o8_ok']=True
  print(f"[r4 o8] ON at T 8 sliding: S883 slots {occ}; the o pack {packed.numel() / 2 ** 20:.1f} MiB, {nesc} escapes, round trip bit-exact; eager determinism 2 of 2; {'; '.join(info)} ({_r4_time.perf_counter() - t0:.1f} s)",flush=True)
 except Exception as exc:
  _r4_recover()
  for key in('o8_r','o8_rm'):
   r4.pop(key,None)
  r4['o8_ok']=False
  print(f"[r4 o8] OFF (the body's o at T 8): {type(exc).__name__}: {str(exc)[:300]}",flush=True)
def _r4_o(r4,x,w,T):
 if not(x.dim()==2 and x.shape[0]==T and(x.shape[1]==1024)and(x.dtype==torch.bfloat16)and x.is_contiguous()and(x.data_ptr()%16==0)and(tuple(w.shape)==(8192,1024))):
  return None
 if T==8 and r4.get('o8_ok')and(_R4_BF33_EXT is not None):
  return _r4_o8_run(r4,x)
 return None
_R4_WINDOW=[None]
_r4_prior_after_attention=_after_attention
def _after_attention(data,state,o_in,gate,T):
 cfg=data.get('config')if isinstance(data,dict)else None
 prev=_R4_WINDOW[0]
 _R4_WINDOW[0]=cfg.get('window')if isinstance(cfg,dict)else None
 try:
  return _r4_prior_after_attention(data,state,o_in,gate,T)
 finally:
  _R4_WINDOW[0]=prev
_r4_prior_dense=dense
def dense(x,w,T,state=None,name=None):
 if name=='o' and T==8 and _R4_WINDOW[0]and(state is not None):
  ours=state.get('ours')
  r4=ours.get('r4')if isinstance(ours,dict)else None
  if r4 is not None:
   y=_r4_o(r4,x,w,T)
   if y is not None:
    return(y.view(1,T,y.shape[1]),1)
 return _r4_prior_dense(x,w,T,state,name)
_r4_prior_prepare=prepare
def prepare(weights):
 t0=_r4_time.perf_counter()
 st=_r4_prior_prepare(weights)
 t1=_r4_time.perf_counter()
 r4={'o8_ok':False}
 try:
  ours=st.get('ours')
  if not isinstance(ours,dict):
   ours={}
   st['ours']=ours
  ours['r4']=r4
  w=st.get('o')
  if not(isinstance(w,torch.Tensor)and tuple(w.shape)==(8192,1024)and(w.dtype==torch.bfloat16)and w.is_cuda and w.is_contiguous()):
   raise RuntimeError("the body's W_o is not [8192, 1024] bf16 contiguous on the GPU")
  wo=weights.get('o')if isinstance(weights,dict)else None
  if isinstance(wo,torch.Tensor)and(not torch.equal(wo,w)):
   raise RuntimeError("the body's W_o differs from the weights' o")
  deadline=t0+280.0
  _r4_prepare_o8(r4,w,w.device,deadline)
 except Exception as exc:
  _r4_recover()
  r4['o8_ok']=False
  print(f"[r4] OFF (the body's o everywhere): {type(exc).__name__}: {str(exc)[:300]}",flush=True)
 torch.cuda.synchronize()
 print(f"[r4] prepare: the body {t1 - t0:.1f} s, the block {_r4_time.perf_counter() - t1:.1f} s; o8 {r4['o8_ok']}",flush=True)
 return st
import hashlib as _r8_hashlib
import os as _r8_os
import sys as _r8_sys
import tempfile as _r8_tempfile
import time as _r8_time
from torch.utils.cpp_extension import load_inline as _r8_cpp_load_inline
_R8_CUDA_WINDOW=True
_R8_LOG2E=1.4426950408889634
_R8_RMS_EPS=1e-05
_R8_ROPE_THETA=500000.0
_R8_CUDA_L8_NMT1_MAX=4
_R8_CUDA_B1_L8_CS=9
_R8_C_MAXB=256
_R8_C_MAXG=32
_R8_T=(8,)
_R8_WIN_CUDA_SRC=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
namespace{
constexpr int NT=256;
constexpr int SKEYS=128;
constexpr int ROWB=128;
constexpr int POOL_BYTES=SKEYS*ROWB;
constexpr int STAGE_BYTES=2*POOL_BYTES;
constexpr int MAXB=256;
constexpr int NTS=6;
__device__ __forceinline__ int ldg_pred_s32(const int*ptr,int pred){
  int v=0;
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p ld.global.nc.s32 %0, [%1];\n}\n":"+r"(v):"l"(ptr),"r"(pred));
  return v;
}
struct Params{
  const uint16_t*__restrict__ qkv;
  const int*__restrict__ seq_lens;
  const int64_t*__restrict__ cache_loc;
  const int*__restrict__ table;
  uint8_t*__restrict__ kc;
  uint8_t*__restrict__ vc;
  const float*__restrict__ k_scale;
  const float*__restrict__ v_scale;
  const float*__restrict__ inv_freq;
  uint16_t*__restrict__ out;
  float*__restrict__ rec;
  float*__restrict__ grec;
  int*__restrict__ cnt;
  int B,L,G,Hq,Hkv,npairs,qkv_stride,table_stride,row_bytes,page_shift,window,rope,cs,group;
  float scale_base,eps;
};
__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void cp_async_16(uint32_t dst,const void*src,int bytes){
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes));
}
__device__ __forceinline__ void cp_async_commit(){asm volatile("cp.async.commit_group;\n"::);}
template<int N>__device__ __forceinline__ void cp_async_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}
__device__ __forceinline__ void ldsm_x4(uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3,uint32_t addr){
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               :"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3,uint32_t addr){
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               :"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));
}
__device__ __forceinline__ void mma_e4m3(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
               :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void mma_f16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
               :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t sel){
  uint32_t d;asm("prmt.b32 %0, %1, %1, %2;\n":"=r"(d):"r"(a),"r"(sel));return d;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v){
  unsigned short s=(unsigned short)v;uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n":"=r"(d):"h"(s));return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo,float hi){
  uint32_t d;asm("cvt.rn.f16x2.f32 %0, %1, %2;\n":"=r"(d):"f"(hi),"f"(lo));return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float lo,float hi){
  unsigned short d;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n":"=h"(d):"f"(hi),"f"(lo));return(uint32_t)d;
}
__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;\n":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ void cluster_wait_acq(){
  asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed(){
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr,int rank){
  uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(d):"r"(saddr),"r"(rank));return d;
}
__device__ __forceinline__ void mbar_init(uint32_t a,uint32_t count){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(count):"memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster(){
  asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t a,uint32_t bytes){
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");
}
__device__ __forceinline__ void mbar_wait_parity(uint32_t a,uint32_t parity){
  asm volatile("{\n\t.reg .pred P1;\nLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\nDONE:\n}\n"
               ::"r"(a),"r"(parity):"memory");
}
__device__ __forceinline__ void st_async_f32x4(uint32_t a,float4 v,uint32_t mbar){
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               ::"r"(a),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mbar):"memory");
}
__device__ __forceinline__ void st_async_f32x2(uint32_t a,float x,float y,uint32_t mbar){
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"
               ::"r"(a),"f"(x),"f"(y),"r"(mbar):"memory");
}
__device__ __forceinline__ void bf16x8_to_f32(const uint4 v,float*f){
  f[0]=__uint_as_float(v.x<<16);f[1]=__uint_as_float(v.x&0xffff0000u);
  f[2]=__uint_as_float(v.y<<16);f[3]=__uint_as_float(v.y&0xffff0000u);
  f[4]=__uint_as_float(v.z<<16);f[5]=__uint_as_float(v.z&0xffff0000u);
  f[6]=__uint_as_float(v.w<<16);f[7]=__uint_as_float(v.w&0xffff0000u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float lo,float hi){
  __nv_bfloat162 b=__floats2bfloat162_rn(lo,hi);
  return*reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ void rms8(float*x,float eps){
  const unsigned mask=0xffu<<((threadIdx.x&31)&~7);
  float ss=0.f;
#pragma unroll
  for(int i=0;i<8;++i)ss+=x[i]*x[i];
  ss+=__shfl_xor_sync(mask,ss,1);
  ss+=__shfl_xor_sync(mask,ss,2);
  ss+=__shfl_xor_sync(mask,ss,4);
  const float rstd=rsqrtf(ss*(1.0f/64.0f)+eps);
#pragma unroll
  for(int i=0;i<8;++i)x[i]*=rstd;
}
__device__ __forceinline__ void rope_angles(int pos,float4 invf,float*sn,float*cn){
  const float fpos=(float)pos;
  const float fr[4]={invf.x,invf.y,invf.z,invf.w};
#pragma unroll
  for(int i=0;i<4;++i)sincosf(fpos*fr[i],&sn[i],&cn[i]);
}
__device__ __forceinline__ void rope8(float*x,const float*sn,const float*cn){
#pragma unroll
  for(int i=0;i<4;++i){
    const float x0=x[2*i],x1=x[2*i+1];
    x[2*i]=x0*cn[i]-x1*sn[i];
    x[2*i+1]=x0*sn[i]+x1*cn[i];
  }
}
__device__ __forceinline__ uint2 pack_e4m3x8(const float*x){
  uint2 r;
  r.x=pack_e4m3x2(x[0],x[1])|(pack_e4m3x2(x[2],x[3])<<16);
  r.y=pack_e4m3x2(x[4],x[5])|(pack_e4m3x2(x[6],x[7])<<16);
  return r;
}
template<int LMAX>constexpr int wrows(){return LMAX==1?256:288;}
constexpr int XS=68;
constexpr int SCR=72;
template<int LMAX>constexpr int mrows(){return LMAX==1?8:16;}
template<int LMAX,int NMT>constexpr int rt_cta(){return NMT*mrows<LMAX>();}
template<int LMAX,int NMT>constexpr bool sep_inbox(){return rt_cta<LMAX,NMT>()<=64;}
template<int LMAX,int NMT>constexpr bool half_rows(){return LMAX==8?NMT<=4:NMT==1;}
template<int LMAX,int NMT>constexpr int wrows2(){return half_rows<LMAX,NMT>()?(LMAX==1?256:(NMT==1?288:576)):wrows<LMAX>();}
template<int LMAX,int NMT>constexpr int inbox_rows(){return rt_cta<LMAX,NMT>()<16?16:((LMAX==8&&NMT==1)?32:rt_cta<LMAX,NMT>());}
template<int LMAX,int NMT>constexpr int rowb2(){return half_rows<LMAX,NMT>()?64:ROWB;}
template<int LMAX,int NMT>constexpr bool q8_cta(){return LMAX==8&&NMT==1;}
template<int LMAX,int NMT>
constexpr int64_t window_smem_bytes(){
  return(int64_t)2*wrows2<LMAX,NMT>()*rowb2<LMAX,NMT>()+(q8_cta<LMAX,NMT>()?rt_cta<LMAX,NMT>():16*LMAX)*64+2*LMAX*128
         +wrows2<LMAX,NMT>()*4+(sep_inbox<LMAX,NMT>()?inbox_rows<LMAX,NMT>()*XS*4:0);
}
constexpr int GM_SMEM_PAD=116*1024;
template<int LMAX,int OCC,int NMT,int NTW=NT,int GM=0>
__global__ void __launch_bounds__(NTW,OCC)window_kernel(const Params p){
  static_assert(LMAX==1||LMAX==8,"LMAX in {1, 8}");
  static_assert(LMAX==1?(NMT==2||NMT==1):(NMT==1||NMT==2||NMT==4||NMT==8),"NMT");
  constexpr int ROWS=8*LMAX;
  constexpr int RT=2*ROWS;
  constexpr int LP=ROWS/8;
  constexpr int MR=mrows<LMAX>();
  constexpr int MSP=(LMAX==1)?(NMT==1?2:1):8/NMT;
  constexpr int RTC=rt_cta<LMAX,NMT>();
  constexpr int LRTC=(RTC==8)?3:(RTC==16)?4:(RTC==32)?5:(RTC==64)?6:7;
  constexpr int NWARP=NTW/32;
  static_assert(!GM||(LMAX==8&&(NMT==4||NMT==8))||(LMAX==1&&NMT==2),
                "the global merge is built for the NMT-4 / NMT-8 q_len-8 kernels and the q_len-1 NMT-2 singleton form");
  constexpr int GCS=(NMT==8||LMAX==1)?8:4;
  constexpr int NIT=(RTC*16)/NTW;
  constexpr bool GPRE=GM&&(NIT<=4);
  __shared__ int s_last;
  __shared__ __align__(8)uint64_t s_mbar;
  constexpr int WPM=NWARP/NMT;
  constexpr int LWPM=(WPM==1)?0:(WPM==2)?1:(WPM==4)?2:(WPM==8)?3:4;
  static_assert(WPM*NMT==NWARP&&WPM>=1&&WPM<=16,"warps per m-tile");
  constexpr int NP=(RTC>=16)?RTC/16:1;
  constexpr bool SEP=sep_inbox<LMAX,NMT>();
  constexpr bool HALF=half_rows<LMAX,NMT>();
  constexpr int RB=rowb2<LMAX,NMT>();
  constexpr int WR=wrows2<LMAX,NMT>();
  auto swz=[](int kk,int ch){return HALF?(ch^((kk>>1)&3)):(ch^(kk&7));};
  constexpr bool FP8PV=false;
  constexpr bool PSPLIT=false;
  constexpr bool PIPE=(OCC==2);
  constexpr bool TPV=false;
  constexpr int NDS=WR/32;
  constexpr int NDW=(NDS+WPM-1)/WPM;
  constexpr int RPW=(LMAX==1)?1:2;
  static_assert(NWARP*MR*SCR*4<=2*WR*RB,"scratch fits sK + sV");
  static_assert(RTC*16<=8*NTW,"merge items");
  extern __shared__ __align__(128)uint8_t smem[];
  uint8_t*sK=smem;
  uint8_t*sV=smem+WR*RB;
  constexpr bool Q8C=q8_cta<LMAX,NMT>();
  uint8_t*q8=sV+WR*RB;
  uint8_t*stashK=q8+(Q8C?RTC:RT)*64;
  uint8_t*stashV=stashK+LMAX*128;
  int*pid=reinterpret_cast<int*>(stashV+LMAX*128);
  float*inbox=SEP?reinterpret_cast<float*>(pid+WR):reinterpret_cast<float*>(sV);
  float*sxch=reinterpret_cast<float*>(sK);
  float*scratch=reinterpret_cast<float*>(sK);
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  constexpr bool B1C=(LMAX==8&&NMT==1&&GM==0);
  const int cs=B1C?9:p.cs;
  const int lcs=(cs==16)?4:(cs==8)?3:2;
  constexpr bool GENERIC=(NMT==1);
  constexpr bool SROT=!TPV&&GENERIC&&(LMAX==8);
  constexpr bool GEN16=(LMAX==1&&NMT==1);
  constexpr bool LM8=(LMAX==1&&NMT==2&&OCC==2)&&false;
  constexpr bool EWP2=LM8&&false;
  constexpr bool R16=true;
  constexpr int XSR=(GM&&LMAX==1&&R16)?34:XS;
  const int rpc=GENERIC?(RTC+cs-1)/cs:RTC/cs;
  const int lrpc=GENERIC?((rpc==1)?0:(rpc==2)?1:(rpc==4)?2:(rpc==8)?3:4):LRTC-lcs;
  const int nfin=GENERIC?RTC/rpc:cs;
  const int b=B1C?0:blockIdx.x/(cs*MSP);
  const int rem=blockIdx.x-b*cs*MSP;
  const int msp=rem/cs,r=rem-msp*cs;
  const int pair=blockIdx.y;
  const int seq_e=p.seq_lens[b];
  const int L=B1C?8:p.L,window=p.window;
  const int ps=p.page_shift;
  constexpr int NPU=(WR+NTW-1)/NTW;
  constexpr bool H8=(LMAX==8)&&HALF&&GENERIC&&(NTW==256);
  constexpr int NPG=H8?(WR+63)/64:NPU;
  int pg[NPG];
  int seq_g=0;
  {
    seq_g=(p.table_stride<<ps)-L;
    const int nb_g=seq_g+L;
    const int wlo_g=window?max(0,nb_g-L-window+1):0;
    const int per_g=(nb_g-wlo_g+cs-1)/cs;
    const int klo_g=wlo_g+r*per_g;
    const int khi_g=min(klo_g+per_g,nb_g);
    const int ncached_g=max(min(khi_g,seq_g)-klo_g,0);
    const int e0_g=klo_g>>ps;
    const int nent_g=ncached_g>0?(((klo_g+ncached_g-1)>>ps)-e0_g+1):0;
    const int*tab_g=p.table+(size_t)b*p.table_stride;
#pragma unroll
    for(int u=0;u<NPG;++u){const int i=H8?(tid/4+64*u):(tid+u*NTW);pg[u]=ldg_pred_s32(tab_g+e0_g+min(i,nent_g>0?nent_g-1:0),i<nent_g);}
  }
  {
    if(tid==0){
      mbar_init(smem_u32(&s_mbar),1u);
      fence_mbar_init_cluster();
      mbar_arrive_expect_tx(smem_u32(&s_mbar),GENERIC?(uint32_t)((r<nfin)?cs*rpc*264:0):(uint32_t)(RTC*264));
    }
    cluster_arrive_relaxed();
  }
  const int mt0=msp*NMT;
  const int pmask=(1<<ps)-1;
  const float kscale=*p.k_scale,vscale=*p.v_scale;
  const float scale2=p.scale_base*kscale;
  const int mtl=warp>>LWPM;
  const int kb=warp&(WPM-1);
  const int gm=mt0+mtl;
  const int h=(LMAX==1)?gm:(gm>>2);
  const int h_cta=(LMAX==1)?(HALF?mt0:0):(mt0>>2);
  const int g=lane>>2,t4=lane&3;
  const int d8=(tid&7)*8;
  const float4 invf=*reinterpret_cast<const float4*>(p.inv_freq+(d8>>1));
  const int r_q0=(tid&127)>>3;
  const int j_t=(LMAX==1)?0:(r_q0&7);
  const bool math_warp=tid>=128&&tid<256;
  const bool q_ok=!(LMAX==1&&HALF)||(r_q0<8);
  uint4 qraw=make_uint4(0u,0u,0u,0u);
  const bool kv_row=math_warp&&(r_q0<2*L);
  int hk=0,j_kv=0;
  uint4 kraw=make_uint4(0u,0u,0u,0u),vraw=make_uint4(0u,0u,0u,0u);
  int64_t kv_loc=0;
  if(kv_row){
    hk=r_q0/L;j_kv=r_q0-hk*L;
    kv_loc=p.cache_loc[(size_t)b*L+j_kv];
  }
  const int items=(GENERIC&&r>=nfin)?0:rpc*16;
  const bool m_ok=tid<items;
  const int m_rr=r*rpc+((m_ok?tid:0)>>4),m_c=tid&15;
  const int m_R=mt0*MR+m_rr;
  const int m_qh=pair*16+m_R/LP,m_j=m_R%LP;
  const size_t m_tok=(size_t)b*L+m_j;
  uint2 graw_g[GPRE?NIT:1];
#pragma unroll
  for(int u=0;u<(GPRE?NIT:1);++u)graw_g[u]=make_uint2(0u,0u);
  uint2 graw=make_uint2(0u,0u);
  const int seq=seq_e;
  const int nb=seq+L;
  const int wlo=window?max(0,nb-L-window+1):0;
  const int per=(nb-wlo+cs-1)/cs;
  const int klo=wlo+r*per;
  const int khi=min(klo+per,nb);
  const int cnt=max(khi-klo,0);
  const int ncached=max(min(khi,seq)-klo,0);
  const int*tab=p.table+(size_t)b*p.table_stride;
  const int e0=klo>>ps;
  const int nent=ncached>0?(((klo+ncached-1)>>ps)-e0+1):0;
  const bool hit=GENERIC&&seq==seq_g;
  if(hit){
    if(!H8||ps!=0){
#pragma unroll
      for(int u=0;u<NPG;++u){const int i=H8?(tid/4+64*u):(tid+u*NTW);if(i<nent&&(!H8||(tid&3)==0))pid[i]=pg[u];}
    }
  }else{
#pragma unroll
    for(int u=0;u<NPU;++u){const int i=tid+u*NTW;if(i<nent)pid[i]=tab[e0+i];}
  }
  const bool kv_own=kv_row&&(seq+j_kv>=klo)&&(seq+j_kv<khi);
  if(!H8||!hit||ps!=0)__syncthreads();
  const int cnt_pad=min(WR,(cnt+31)&~31);
  if(HALF||(!math_warp&&tid<256)){
    constexpr int LPR=HALF?4:8;
    constexpr int BT=HALF?NTW:128;
    const int chl=HALF?(tid&3):(tid&7);
    const int ch=HALF?(4*h_cta+chl):chl;
    if(H8&&hit&&ps==0){
      static_assert(!H8||(LPR==4&&BT==256),"H8 takes the HALF burst: 4 lanes per 64-B row, 64 rows per step");
#pragma unroll
      for(int u=0;u<NPG;++u){
        const int kk=tid/4+64*u;
        if(kk>=cnt_pad)break;
        if(kk>=ncached&&kk<cnt)continue;
        const bool valid=kk<ncached;
        const int64_t rowi=valid?(int64_t)pg[u]:0;
        const size_t goff=(size_t)rowi*p.row_bytes+(size_t)pair*128+ch*16;
        const uint32_t dst=smem_u32(sK+kk*RB+(swz(kk,chl)<<4));
        cp_async_16(dst,p.kc+goff,valid?16:0);
        cp_async_16(dst+WR*RB,p.vc+goff,valid?16:0);
      }
    }else{
#pragma unroll 2
    for(int kk=tid/LPR;kk<cnt_pad;kk+=BT/LPR){
      if(kk>=ncached&&kk<cnt)continue;
      const int t=klo+kk;
      const bool valid=kk<ncached;
      int64_t rowi=0;
      if(valid)rowi=(ps==0)?(int64_t)pid[kk]:(((int64_t)pid[(t>>ps)-e0]<<ps)|(t&pmask));
      const size_t goff=(size_t)rowi*p.row_bytes+(size_t)pair*128+ch*16;
      const uint32_t dst=smem_u32(sK+kk*RB+(swz(kk,chl)<<4));
      cp_async_16(dst,p.kc+goff,valid?16:0);
      cp_async_16(dst+WR*RB,p.vc+goff,valid?16:0);
    }
    }
  }
  cp_async_commit();
  float sn[4]={0.f,0.f,0.f,0.f},cn[4]={1.f,1.f,1.f,1.f};
  asm volatile("griddepcontrol.wait;":::"memory");
  asm volatile("griddepcontrol.launch_dependents;":::"memory");
  if(math_warp&&j_t<L&&q_ok){
    const int R0=mt0*MR+r_q0;
    qraw=*reinterpret_cast<const uint4*>(p.qkv+((size_t)b*L+j_t)*p.qkv_stride
                                           +(size_t)(pair*16+R0/LP)*64+d8);
  }
  if(kv_row){
    const uint16_t*row=p.qkv+((size_t)b*L+j_kv)*p.qkv_stride;
    kraw=*reinterpret_cast<const uint4*>(row+(size_t)(p.Hq+pair*2+hk)*64+d8);
    vraw=*reinterpret_cast<const uint4*>(row+(size_t)(p.Hq+p.Hkv+pair*2+hk)*64+d8);
  }
  if(m_ok&&m_j<L)
    graw=*reinterpret_cast<const uint2*>(p.qkv+m_tok*p.qkv_stride+(size_t)(p.Hq+2*p.Hkv+m_qh)*64+m_c*4);
  if(p.rope&&math_warp)rope_angles(seq+j_t,invf,sn,cn);
  const int p_lo=math_warp?0:(tid<256?max(NP/2,1):NP),p_hi=math_warp?max(NP/2,1):NP;
  uint4 qr[NP];
  qr[0]=qraw;
#pragma unroll
  for(int pp=1;pp<NP;++pp){
    qr[pp]=make_uint4(0u,0u,0u,0u);
    if(pp>=p_lo&&pp<p_hi&&j_t<L&&q_ok){
      const int R=mt0*MR+pp*16+r_q0;
      qr[pp]=*reinterpret_cast<const uint4*>(p.qkv+((size_t)b*L+j_t)*p.qkv_stride+(size_t)(pair*16+R/LP)*64+d8);
    }
  }
#pragma unroll
  for(int pp=0;pp<NP;++pp){
    if(pp<p_lo||pp>=p_hi)continue;
    const int R=mt0*MR+pp*16+r_q0;
    uint2 packed=make_uint2(0u,0u);
    if(j_t<L){
      float x[8];
      bf16x8_to_f32(qr[pp],x);
      rms8(x,p.eps);
      if(p.rope)rope8(x,sn,cn);
      packed=pack_e4m3x8(x);
    }
    if(q_ok)*reinterpret_cast<uint2*>(q8+(Q8C?R-mt0*MR:R)*64+d8)=packed;
  }
  if(kv_own){
    const size_t goff=(size_t)kv_loc*p.row_bytes+(size_t)pair*128+hk*64+d8;
    const float rk=__frcp_rn(kscale),rv=__frcp_rn(vscale);
    float x[8];
    bf16x8_to_f32(kraw,x);
    rms8(x,p.eps);
    if(p.rope){
      if(j_kv==j_t)rope8(x,sn,cn);
      else{float s2[4],c2[4];rope_angles(seq+j_kv,invf,s2,c2);rope8(x,s2,c2);}
    }
#pragma unroll
    for(int i=0;i<8;++i)x[i]*=rk;
    const uint2 kq=pack_e4m3x8(x);
    if(msp==0)*reinterpret_cast<uint2*>(p.kc+goff)=kq;
    static_assert(HALF&&LMAX==8,"ROPE-LATE stores the CTA's kv-head half rows of <8,2,1>");
    if(hk==h_cta){const int kk2=seq+j_kv-klo;*reinterpret_cast<uint2*>(sK+kk2*RB+(swz(kk2,d8>>4)<<4)+(d8&15))=kq;}
    bf16x8_to_f32(vraw,x);
#pragma unroll
    for(int i=0;i<8;++i)x[i]*=rv;
    const uint2 vq=pack_e4m3x8(x);
    if(msp==0)*reinterpret_cast<uint2*>(p.vc+goff)=vq;
    if(hk==h_cta){const int kk2=seq+j_kv-klo;*reinterpret_cast<uint2*>(sV+kk2*RB+(swz(kk2,d8>>4)<<4)+(d8&15))=vq;}
  }
  cp_async_wait<0>();
  __syncthreads();
  uint32_t qa[2][4];
#pragma unroll
  for(int ks=0;ks<2;++ks){
    const uint8_t*qr=q8+((Q8C?gm-mt0:gm)*MR+g)*64+ks*32+t4*4;
    qa[ks][0]=*reinterpret_cast<const uint32_t*>(qr);
    qa[ks][2]=*reinterpret_cast<const uint32_t*>(qr+16);
    {
      qa[ks][1]=*reinterpret_cast<const uint32_t*>(qr+8*64);
      qa[ks][3]=*reinterpret_cast<const uint32_t*>(qr+8*64+16);
    }
  }
  float O[8][4];
#pragma unroll
  for(int i=0;i<8;++i){O[i][0]=0.f;O[i][1]=0.f;O[i][2]=0.f;O[i][3]=0.f;}
  float m_r[2]={-1e30f,-1e30f},l_r[2]={0.f,0.f};
  const int pos_hi=seq+g;
  const int pos_lo=window?pos_hi-window+1:0;
  const bool row_ok=(LMAX==1)||(g<L);
  const int in_lo=window?max(seq+8-window,0):0;
  const int in_hi=min(khi,seq+1);
  {
#pragma unroll 2
  for(int i=0;i<NDW;++i){
    const int ds=kb+WPM*i;
    const int ks0=ds*32;
    if(ks0>=cnt)break;
    float S[4][4];
#pragma unroll
    for(int nt=0;nt<4;++nt){
      S[nt][0]=0.f;S[nt][1]=0.f;S[nt][2]=0.f;S[nt][3]=0.f;
      const int kk=ks0+nt*8+(lane&7);
      const int ch=(HALF?0:4*h)+(lane>>3);
      uint32_t k0,k1,k2,k3;
      ldsm_x4(k0,k1,k2,k3,smem_u32(sK+kk*RB+(swz(kk,ch)<<4)));
      mma_e4m3(S[nt],qa[0],k0,k1);
      mma_e4m3(S[nt],qa[1],k2,k3);
    }
    const bool interior=(LMAX>1)&&(klo+ks0>=in_lo)&&(klo+ks0+32<=in_hi);
    if(!interior){
#pragma unroll
      for(int nt=0;nt<4;++nt){
#pragma unroll
        for(int e=0;e<2;++e){
          const int key=klo+ks0+nt*8+2*t4+e;
          bool ok=key<khi;
          ok=ok&&row_ok&&key<=pos_hi&&key>=pos_lo;
          if(!ok){S[nt][e]=-INFINITY;S[nt][2+e]=-INFINITY;}
        }
      }
    }
    float pr[2][8];
    float alpha[2];
#pragma unroll
    for(int q=0;q<(LMAX==1?1:2);++q){
      float mx=fmaxf(fmaxf(fmaxf(S[0][2*q],S[0][2*q+1]),fmaxf(S[1][2*q],S[1][2*q+1])),
                       fmaxf(fmaxf(S[2][2*q],S[2][2*q+1]),fmaxf(S[3][2*q],S[3][2*q+1])));
      mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,1));
      mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,2));
      mx*=scale2;
      const float m_new=fmaxf(m_r[q],mx);
      alpha[q]=ex2(m_r[q]-m_new);
      const float mo=FP8PV?(8.0f-m_new):-m_new;
#pragma unroll
      for(int nt=0;nt<4;++nt){
#pragma unroll
        for(int e=0;e<2;++e)pr[q][nt*2+e]=ex2(fmaf(S[nt][2*q+e],scale2,mo));
      }
      l_r[q]=l_r[q]*alpha[q]+((pr[q][0]+pr[q][1])+(pr[q][2]+pr[q][3]))
                                 +((pr[q][4]+pr[q][5])+(pr[q][6]+pr[q][7]));
      m_r[q]=m_new;
    }
    uint32_t pa[2][4];
    uint32_t pe[4],pl[4];
    {
#pragma unroll
    for(int hf=0;hf<2;++hf){
      pa[hf][0]=pack_f16x2(pr[0][hf*4+0],pr[0][hf*4+1]);
      pa[hf][2]=pack_f16x2(pr[0][hf*4+2],pr[0][hf*4+3]);
      {
        pa[hf][1]=pack_f16x2(pr[1][hf*4+0],pr[1][hf*4+1]);
        pa[hf][3]=pack_f16x2(pr[1][hf*4+2],pr[1][hf*4+3]);
      }
    }
    }
    {
      if(__any_sync(0xffffffffu,(alpha[0]!=1.0f)||(alpha[1]!=1.0f))){
#pragma unroll
        for(int i=0;i<8;++i){O[i][0]*=alpha[0];O[i][1]*=alpha[0];O[i][2]*=alpha[1];O[i][3]*=alpha[1];}
      }
    }
    {
#pragma unroll
    for(int hf=0;hf<2;++hf){
#pragma unroll
      for(int cp=0;cp<2;++cp){
        const int mi=lane>>3,rr=lane&7;
        const int kk=ks0+hf*16+rr+8*(mi&1);
        const int ch=(HALF?0:4*h)+cp*2+(mi>>1);
        uint32_t v0,v1,v2,v3;
        ldsm_x4_t(v0,v1,v2,v3,smem_u32(sV+kk*RB+(swz(kk,ch)<<4)));
        const int c=cp*2;
        mma_f16(O[2*c],pa[hf],e4m3x2_to_f16x2(prmt(v0,0x3320u)),e4m3x2_to_f16x2(prmt(v1,0x3320u)));
        mma_f16(O[2*c+1],pa[hf],e4m3x2_to_f16x2(prmt(v0,0x3331u)),e4m3x2_to_f16x2(prmt(v1,0x3331u)));
        mma_f16(O[2*c+2],pa[hf],e4m3x2_to_f16x2(prmt(v2,0x3320u)),e4m3x2_to_f16x2(prmt(v3,0x3320u)));
        mma_f16(O[2*c+3],pa[hf],e4m3x2_to_f16x2(prmt(v2,0x3331u)),e4m3x2_to_f16x2(prmt(v3,0x3331u)));
      }
    }
    }
  }
  }
  __syncthreads();
  {
    float ls[2]={l_r[0],l_r[1]};
#pragma unroll
    for(int q=0;q<RPW;++q){
      ls[q]+=__shfl_xor_sync(0xffffffffu,ls[q],1);
      ls[q]+=__shfl_xor_sync(0xffffffffu,ls[q],2);
      float*wr=scratch+(warp*MR+g+8*q)*SCR;
#pragma unroll
      for(int c=0;c<4;++c)
        *reinterpret_cast<float4*>(wr+(SROT?((((c*4+t4)+2*(g&1))&15)<<2):c*16+t4*4))=
            make_float4(O[2*c][2*q],O[2*c+1][2*q],O[2*c][2*q+1],O[2*c+1][2*q+1]);
      if(t4==0){wr[64]=m_r[q];wr[65]=ls[q];}
    }
  }
  __syncthreads();
  float4 acc=make_float4(0.f,0.f,0.f,0.f);
  float l=0.f;
  {
  cg::cluster_group cluster=cg::this_cluster();
  const uint32_t inbox_s=smem_u32(inbox);
  cluster_wait_acq();
  {
#pragma unroll
    for(int it=tid;it<RTC*16;it+=NTW){
      const int lr=it>>4,cc=it&15;
      const int ml=lr/MR,rr=lr-ml*MR;
      const float*base=scratch+((ml*WPM)*MR+rr)*SCR;
      float mw[WPM],M=-1e30f;
#pragma unroll
      for(int w=0;w<WPM;++w){mw[w]=base[w*MR*SCR+64];M=fmaxf(M,mw[w]);}
      float l=0.f;
      float4 o=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
      for(int w=0;w<WPM;++w){
        const float f=ex2(mw[w]-M);
        const float*wr=base+w*MR*SCR;
        l+=wr[65]*f;
        const float4 v=*reinterpret_cast<const float4*>(wr+(SROT?(((cc+2*(rr&1))&15)<<2):cc*4));
        o.x+=v.x*f;o.y+=v.y*f;o.z+=v.z*f;o.w+=v.w*f;
      }
      const int dst=lr>>lrpc,slot=lr&(rpc-1);
      const uint32_t base_s=mapa_u32(inbox_s+(uint32_t)((r*rpc+slot)*XS)*4u,dst);
      {
        const uint32_t mb=mapa_u32(smem_u32(&s_mbar),dst);
        st_async_f32x4(base_s+cc*16,o,mb);
        if(cc==0)st_async_f32x2(base_s+64*4,M,l,mb);
      }
    }
  }
  {if(r>=nfin)return;}
  {
    mbar_wait_parity(smem_u32(&s_mbar),0u);
    __syncthreads();
  }
  {
  if(cs==4){
    const int it=m_ok?tid:0;
    const float*row0=inbox+(it>>4)*XS;
    float mk[4];
    float M=-1e30f;
#pragma unroll
    for(int kr=0;kr<4;++kr){mk[kr]=row0[kr*rpc*XS+64];M=fmaxf(M,mk[kr]);}
#pragma unroll
    for(int kr=0;kr<4;++kr){
      const float f=ex2(mk[kr]-M);
      const float*src=row0+kr*rpc*XS;
      const float4 o=*reinterpret_cast<const float4*>(src+(it&15)*4);
      acc.x+=o.x*f;acc.y+=o.y*f;acc.z+=o.z*f;acc.w+=o.w*f;
      l+=src[65]*f;
    }
  }else if(cs==9){
    const int it=m_ok?tid:0;
    const float*row0=inbox+(it>>4)*XS;
    float mk[9];
    float M=-1e30f;
#pragma unroll
    for(int kr=0;kr<9;++kr){mk[kr]=row0[kr*rpc*XS+64];M=fmaxf(M,mk[kr]);}
#pragma unroll
    for(int kr=0;kr<9;++kr){
      const float f=ex2(mk[kr]-M);
      const float*src=row0+kr*rpc*XS;
      const float4 o=*reinterpret_cast<const float4*>(src+(it&15)*4);
      acc.x+=o.x*f;acc.y+=o.y*f;acc.z+=o.z*f;acc.w+=o.w*f;
      l+=src[65]*f;
    }
  }else{
    const int kr=tid&(cs-1);
#pragma unroll 2
    for(int it=tid>>lcs;it<items;it+=NTW>>lcs){
      const float*src=inbox+(kr*rpc+(it>>4))*XS;
      const float mk=src[64];
      const float lk=src[65];
      const float4 ok=*reinterpret_cast<const float4*>(src+(it&15)*4);
      float M=mk;
#pragma unroll
      for(int s=1;s<16;s<<=1)if(s<cs)M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,s));
      const float f=ex2(mk-M);
      float ax=ok.x*f,ay=ok.y*f,az=ok.z*f,aw=ok.w*f,al=lk*f;
#pragma unroll
      for(int s=1;s<16;s<<=1){
        if(s<cs){
          ax+=__shfl_xor_sync(0xffffffffu,ax,s);ay+=__shfl_xor_sync(0xffffffffu,ay,s);
          az+=__shfl_xor_sync(0xffffffffu,az,s);aw+=__shfl_xor_sync(0xffffffffu,aw,s);
          al+=__shfl_xor_sync(0xffffffffu,al,s);
        }
      }
      if(kr==0){
        float*dst=sxch+it*8;
        *reinterpret_cast<float4*>(dst)=make_float4(ax,ay,az,aw);
        dst[4]=al;
      }
    }
    __syncthreads();
    acc=*reinterpret_cast<const float4*>(sxch+(m_ok?tid:0)*8);
    l=sxch[(m_ok?tid:0)*8+4];
  }
  }
  }
  {
    const float inv=__fdividef(vscale,l);
    float v[4]={acc.x*inv,acc.y*inv,acc.z*inv,acc.w*inv};
    float ss=v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3];
    ss+=__shfl_xor_sync(0xffffffffu,ss,1);
    ss+=__shfl_xor_sync(0xffffffffu,ss,2);
    ss+=__shfl_xor_sync(0xffffffffu,ss,4);
    ss+=__shfl_xor_sync(0xffffffffu,ss,8);
    const float rstd=rsqrtf(ss*(1.0f/64.0f)+p.eps);
    if(m_ok&&m_j<L){
      float gt[4]={__uint_as_float(graw.x<<16),__uint_as_float(graw.x&0xffff0000u),
                     __uint_as_float(graw.y<<16),__uint_as_float(graw.y&0xffff0000u)};
#pragma unroll
      for(int i=0;i<4;++i)v[i]=v[i]*rstd*__fdividef(1.0f,1.0f+ex2(-gt[i]*1.4426950408889634f));
      uint2 ov;
      ov.x=f32x2_to_bf16x2(v[0],v[1]);
      ov.y=f32x2_to_bf16x2(v[2],v[3]);
      *reinterpret_cast<uint2*>(p.out+m_tok*(size_t)(p.Hq*64)+(size_t)m_qh*64+m_c*4)=ov;
    }
  }
}
template<int LMAX>
constexpr int64_t smem_bytes(){
  return(int64_t)3*STAGE_BYTES+(2*8*LMAX)*64+2*LMAX*128+(MAXB+1)*4+NTS*SKEYS*4;
}
template<int LMAX,int OCC,int NMT,int NTW=NT,int GM=0,bool PAD=false>
void window_attrs_t(){
  const size_t smem=PAD?(size_t)GM_SMEM_PAD:(size_t)window_smem_bytes<LMAX,NMT>();
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX, OCC, NMT, NTW, GM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
              "cudaFuncSetAttribute (window, smem) failed");
  TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX, OCC, NMT, NTW, GM>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess,
              "cudaFuncSetAttribute (window, non-portable) failed");
  if constexpr(NMT==1)TORCH_CHECK(cudaFuncSetAttribute(window_kernel<LMAX, OCC, NMT, NTW, GM>, cudaFuncAttributePreferredSharedMemoryCarveout, 28) == cudaSuccess,
                                      "cudaFuncSetAttribute (window, carveout) failed");
}
template<int LMAX,int OCC,int NMT,int NTW=NT>
void launch_cluster_t(const Params&p,cudaStream_t stream,int carve=-1){
  constexpr int MSP=(LMAX==1)?(NMT==1?2:1):8/NMT;
  const size_t smem=(size_t)window_smem_bytes<LMAX,NMT>();
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3((unsigned)(p.B*p.cs*MSP),(unsigned)p.npairs,1u);
  cfg.blockDim=dim3(NTW,1u,1u);
  cfg.dynamicSmemBytes=smem;
  cfg.stream=stream;
  cudaLaunchAttribute attr[3];
  attr[0].id=cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x=(unsigned)p.cs;attr[0].val.clusterDim.y=1u;attr[0].val.clusterDim.z=1u;
  attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attr;cfg.numAttrs=2;
  if(carve>=0){attr[2].id=cudaLaunchAttributePreferredSharedMemoryCarveout;attr[2].val.sharedMemCarveout=(unsigned)carve;cfg.numAttrs=3;}
  const cudaError_t e=cudaLaunchKernelEx(&cfg,window_kernel<LMAX,OCC,NMT,NTW>,p);
  TORCH_CHECK(e == cudaSuccess, "window_kernel launch failed: ", cudaGetErrorString(e));
}
}
int64_t record_floats(int64_t L){return(L==1?16:128)*66;}
void init_attrs(){window_attrs_t<8,2,1>();}
void launch(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor table,
            torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,torch::Tensor v_scale,
            torch::Tensor inv_freq,torch::Tensor out,torch::Tensor ws,torch::Tensor cnt,
            int64_t G,int64_t cs,int64_t group,int64_t L,int64_t Hq,int64_t Hkv,int64_t page_shift,
            int64_t window,int64_t rope,double scale_base,double eps,int64_t nmt,int64_t cfull){
  Params p;
  p.qkv=reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  p.seq_lens=seq_lens.data_ptr<int>();
  p.cache_loc=cache_loc.data_ptr<int64_t>();
  p.table=table.data_ptr<int>();
  p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale=k_scale.data_ptr<float>();
  p.v_scale=v_scale.data_ptr<float>();
  p.inv_freq=inv_freq.data_ptr<float>();
  p.out=reinterpret_cast<uint16_t*>(out.data_ptr());
  p.cnt=cnt.data_ptr<int>();
  p.B=(int)seq_lens.size(0);
  p.L=(int)L;
  p.G=(int)G;
  p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.npairs=(int)(Hkv/2);
  p.qkv_stride=(int)qkv.stride(0);
  p.table_stride=(int)table.stride(0);
  p.row_bytes=(int)(Hkv*64);
  p.page_shift=(int)page_shift;
  p.window=(int)window;
  p.rope=(int)rope;
  p.cs=(int)cs;
  p.group=(int)group;
  p.scale_base=(float)scale_base;
  p.eps=(float)eps;
  const int64_t RECF=record_floats(L);
  p.rec=ws.data_ptr<float>();
  p.grec=p.rec+(size_t)(G+p.B)*p.npairs*RECF;
  TORCH_CHECK(p.B <= MAXB, "batch too large for the CUDA path");
  TORCH_CHECK(L >= 1 && L <= 8, "q_len out of range for the CUDA path");
  cudaStream_t stream=at::cuda::getCurrentCUDAStream().stream();
TORCH_CHECK(p.B==1&&L==8&&Hq==16&&Hkv==2&&cs==9&&nmt==1&&cfull==0,"R8 guarded window geometry");
TORCH_CHECK(window>0&&window+L-1<=8*288,"R8 guarded window capacity");
launch_cluster_t<8,2,1>(p,stream);
}
std::vector<int64_t>kernel_attrs(int64_t L,int64_t cluster){
  cudaFuncAttributes a;
  int nb=0;
  int smem=(int)(L==1?smem_bytes<1>():smem_bytes<8>());
  TORCH_CHECK(cluster == 1 && L != 1, "kernel_attrs: this build keeps window_kernel<8, 2, 1> only");
  {smem=(int)window_smem_bytes<8,1>();
           TORCH_CHECK(cudaFuncGetAttributes(&a, window_kernel<8, 2, 1>) == cudaSuccess, "attrs");
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,window_kernel<8,2,1>,NT,smem);}
  return{(int64_t)a.numRegs,(int64_t)a.localSizeBytes,(int64_t)a.sharedSizeBytes,(int64_t)a.maxThreadsPerBlock,
          (int64_t)smem,(int64_t)nb};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  m.def("launch",&launch);
  m.def("init_attrs",&init_attrs);
  m.def("kernel_attrs",&kernel_attrs);
}
"""
def _r8_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_r8_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_r8_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=_r8_os.environ.get('TORCH_EXTENSIONS_DIR')or _r8_os.path.join(_r8_os.path.expanduser('~'),'.cache','torch_extensions', f"py{_r8_sys.version_info[0]}{_r8_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=_r8_os.path.join(root,full)
  _r8_os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_r8_tempfile.mkdtemp(prefix=f'{name}_')
 return _r8_cpp_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
def _r8_build_win():
 t0=_r8_time.perf_counter()
 arch=_r8_os.environ.get('TORCH_CUDA_ARCH_LIST')
 _r8_os.environ['TORCH_CUDA_ARCH_LIST']='9.0a'
 try:
  ext=_r8_load_inline(name='okc_attn_win_c66c_r12t24',cpp_sources='',cuda_sources=_R8_WIN_CUDA_SRC,functions=None,with_cuda=True,verbose=True,extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG','-Xptxas','-v'])
 finally:
  if arch is None:
   _r8_os.environ.pop('TORCH_CUDA_ARCH_LIST',None)
  else:
   _r8_os.environ['TORCH_CUDA_ARCH_LIST']=arch
 ext.init_attrs()
 print(f'[r8] window TU ready in {_r8_time.perf_counter() - t0:.1f} s; window_kernel<8,2,1> (regs, local, static smem, max threads, dyn smem, CTAs per SM) = {ext.kernel_attrs(8, 1)}',flush=True)
 return ext
try:
 _R8_WIN_EXT=_r8_build_win()if _R8_CUDA_WINDOW and torch.cuda.is_available()else None
except Exception as _r8_exc:
 _R8_WIN_EXT=None
 print(f"[r8] window TU build failed ({type(_r8_exc).__name__}: {str(_r8_exc)[:300]}): row 6 keeps the body's attention",flush=True)
def _r8_win_ok(cfg):
 page=cfg['page_size']
 return cfg['batch']==1 and cfg['q_len']==8 and bool(cfg['window'])and(cfg['window']+cfg['q_len']-1<=8*288)and(cfg['head_dim']==64)and(cfg['num_kv_heads']==2)and(cfg['num_q_heads']==8*cfg['num_kv_heads'])and(page>=1)and(page&page-1==0)
def _r8_owns(data,state,qkv):
 cfg=data['config']
 so=state.get('ours')if isinstance(state,dict)else None
 return isinstance(so,dict)and so.get('r8_win')is True and(_R8_WIN_EXT is not None)and(cfg.get('tokens')in _R8_T)and(cfg['batch']*cfg['q_len']==cfg['tokens'])and _r8_win_ok(cfg)and isinstance(qkv,torch.Tensor)and(qkv.dtype==torch.bfloat16)and(qkv.dim()==2)and(qkv.stride(-1)==1)and(qkv.shape[0]==cfg['tokens'])and(qkv.shape[1]==(2*cfg['num_q_heads']+2*cfg['num_kv_heads'])*cfg['head_dim'])and(data['cache_loc'].dtype==torch.int64)and(data['seq_lens'].dtype==torch.int32)and(data['page_table'].dtype==torch.int32)
def _r8_window_attention(qkv,data,cfg,state):
 batch,length,window=(cfg['batch'],cfg['q_len'],cfg['window'])
 hq,hkv,d,page=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim'],cfg['page_size'])
 tokens=batch*length
 device=qkv.device
 table=data['page_table']
 npairs=hkv//2
 out=torch.empty((tokens,hq*d),dtype=torch.bfloat16,device=device)
 nmt=1 if batch*npairs<=_R8_CUDA_L8_NMT1_MAX else 4
 cs=((_R8_CUDA_B1_L8_CS if batch==1 else 16)if batch*npairs*8<=8 else 8)if nmt==1 else 4
 tickets=state['attn_cuda_cnt']
 ws=torch.empty(16,dtype=torch.float32,device=device)
 _R8_WIN_EXT.launch(qkv,data['seq_lens'],data['cache_loc'],table,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],state['inv_freq'],out,ws,tickets,0,cs,0,length,hq,hkv,page.bit_length()-1,window,1 if cfg['rope_theta']else 0,cfg['qk_scale_factor']*cfg['sm_scale']*_R8_LOG2E,_R8_RMS_EPS,nmt,0)
 return out
_r8_prior_decode_attention7=_decode_attention7
def _decode_attention7(data,state,qkv):
 if _r8_owns(data,state,qkv):
  return _r8_window_attention(qkv,data,data['config'],state['ours'])
 return _r8_prior_decode_attention7(data,state,qkv)
def _r8_selftest(st,so,dev):
 fp8=torch.float8_e4m3fn
 g=torch.Generator(device=dev).manual_seed(8008)
 msgs=[]
 for extra in(0,5):
  B,L,P=(1,8,1)
  cfg=dict(batch=B,q_len=L,tokens=B*L,num_q_heads=16,num_kv_heads=2,head_dim=64,page_size=P,window=2048,rope_theta=_R8_ROPE_THETA,qk_scale_factor=5.4730064863875,sm_scale=0.125)
  assert _r8_win_ok(cfg)
  seq=torch.randint(2100,3000,(B,),generator=g,device=dev,dtype=torch.int32)
  per=(int(seq.max())+L+P-1)//P+extra
  pt=torch.arange(B*per,dtype=torch.int32,device=dev).view(B,per)
  pos=(seq[:,None].long()+torch.arange(L,device=dev)).view(B,L)
  loc=(torch.gather(pt.long(),1,pos//P)*P+pos%P).reshape(-1)
  kc=torch.randn((B*per,P,2,64),generator=g,device=dev).to(fp8)
  vc=torch.randn((B*per,P,2,64),generator=g,device=dev).to(fp8)
  qkv=torch.randn((B*L,2304),generator=g,device=dev).to(torch.bfloat16)
  one=torch.ones((),dtype=torch.float32,device=dev)
  da={'config':cfg,'seq_lens':seq,'cache_loc':loc,'k_cache':kc.clone(),'v_cache':vc.clone(),'page_table':pt,'k_scale':one,'v_scale':one}
  db={**da,'k_cache':kc.clone(),'v_cache':vc.clone()}
  so['r8_win']=True
  try:
   assert _r8_owns(da,st,qkv),'the owner predicate rejects the self-test geometry'
   oa=_decode_attention7(da,st,qkv)
  finally:
   so['r8_win']=False
  ob=_decode_attention7(db,st,qkv)
  torch.cuda.synchronize()
  rel=float((oa.float()-ob.float()).norm()/ob.float().norm().clamp(min=1e-30))
  ka=da['k_cache'].view(-1,2,64)[loc].float()
  kb=db['k_cache'].view(-1,2,64)[loc].float()
  va=da['v_cache'].view(-1,2,64)[loc].float()
  vb=db['v_cache'].view(-1,2,64)[loc].float()
  relk=float((ka-kb).norm()/kb.norm().clamp(min=1e-30))
  relv=float((va-vb).norm()/vb.norm().clamp(min=1e-30))
  ok=bool(torch.isfinite(oa.float()).all())and rel<0.1 and(relk<0.1)and(relv<0.1)and(tuple(oa.shape)==tuple(ob.shape))and(oa.dtype==ob.dtype)
  msgs.append(f"table {('hit' if extra == 0 else 'miss')}: rel L2 vs the body {rel:.2e}, new k {relk:.2e}, new v {relv:.2e}")
  if not ok:
   raise RuntimeError('; '.join(msgs))
 return '; '.join(msgs)
_r8_prior_prepare=prepare
def prepare(weights):
 st=_r8_prior_prepare(weights)
 so=st.get('ours')or{}
 st['ours']=so
 so['r8_win']=False
 if _R8_WIN_EXT is None:
  print("[r8] no window TU: row 6 keeps the body's attention",flush=True)
  return st
 try:
  dev=st['qkv'].device if isinstance(st.get('qkv'),torch.Tensor)else torch.device('cuda')
  inv=1.0/_R8_ROPE_THETA**(torch.arange(0,64,2,device=dev).float()/64)
  if 'inv_freq' in so and(not torch.equal(so['inv_freq'],inv)):
   raise RuntimeError("st['ours']['inv_freq'] is held by another block with other values")
  so.setdefault('inv_freq',inv)
  so.setdefault('attn_cuda_cnt',torch.zeros(_R8_C_MAXB*(_R8_C_MAXG+1)*8,dtype=torch.int32,device=dev))
  msg=_r8_selftest(st,so,dev)
  so['r8_win']=True
  print(f'[r8] window_kernel<8,2,1> owns the attention of T {_R8_T} sliding (batch 1, q_len 8): {msg}',flush=True)
 except Exception as ex:
  so['r8_win']=False
  print(f"[r8] self-test failed ({type(ex).__name__}: {str(ex)[:400]}): row 6 keeps the body's attention",flush=True)
 torch.cuda.synchronize()
 return st
_codex_prior_prepare_with_svc_overlap=prepare
def prepare(weights):
 _CHEN['_reset_prepare_clock']()
 return _codex_prior_prepare_with_svc_overlap(weights)
_CODEX_PUB_NATIVE=CU_shared_241 + r"""__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n=0
#define SPIN_CHECK do { if (++_spin_n>(1u<<24)) spin_fail(); } while (0)
template<int L,bool F>
struct Cfg {
static constexpr int NT=(L==1) ? 128 : 256;
static constexpr bool WS=F;
static constexpr int NP=WS ? 128 : 0;
static constexpr int NTX=NT+NP;
static constexpr int MINB=2;
static constexpr int BASEREGS=(65536 / (2*NTX)) / 8*8>255 ? 248 : (65536 / (2*NTX)) / 8*8;
static constexpr int PREGS=(L==1) ? 56 : 32;
""" + CU_shared_286 + r"""static constexpr int STAGES=F ? ((L==1) ? 3 : 4) : 3;
""" + CU_shared_82 + r"""int ld_qkv,row_bytes;
float scale_log2;
int coop;
int lp;
int lrb;
int off32;
const uint8_t*pf;
unsigned pf_chunk;
unsigned ns_magic;
""" + CU_smem_u32_58 + CU_mbar_fence_init_37 + r"""}
__device__ __forceinline__ void bulk_red_add_f32(float*dst,const void*src,int bytes) {
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
::"l"(dst),"r"(smem_u32(src)),"r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() {
asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() {
asm volatile("fence.proxy.async.global;\n" ::: "memory");
""" + CU_cp_async16_zero_6 + CU_ldsm_x4_t_213 + (CUDA_common1) + CU_shared_145 + CUDA_shared7 + CU_reuse_shared_30 + CU_shared_145 + r""": "l"(da),"l"(db),"r"(scale_d));
}
""" + CU_wgmma_m64n72k32_e4m3_44 + r"""__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f,1.f+__expf(-x)); }
""" + CU_pdl_wait_224 + CU_tfor_47 + CU_quad_max_93 + r"""__device__ __forceinline__ int cl_gid(const Params&p) {
return (blockIdx.z*gridDim.y+blockIdx.y)*(gridDim.x / p.cs)+blockIdx.x / p.cs;
}
""" + CU_cl_sync_254 + CU_cl_ld1_77 + r"""template<bool PW>
struct WSR {
static constexpr int STR=PW ? 72 : 64;
};
constexpr int WSL=64;
#define WSL_AT(PW,row) ((PW) ? (p.ws_acc+(long long)(row)*72+WSL) : (p.ws_l+row))
""" + CU_shared_151 + r"""alignas(1024) uint8_t kvq[(L==1) ? L*16*64*2 : 18432];
alignas(1024) uint8_t q8s[(L==8) ? 8192 : 16];
""" + CU_shared_115 + CU_cluster_multi_139 + r"""float*acc=p.ws_acc+((ix_t)(bp*p.nc+copy)*L*16+row)*WSR<false>::STR+(e&15)*4;
const float4 a=*reinterpret_cast<const float4*>(&RB[e*4]);
red_v4(acc,a.x,a.y,a.z,a.w);
}
for (int e=tid; e<RPC; e+=NT) red_f32(WSL_AT(false,(bp*p.nc+copy)*L*16+row0+e),RL[e]);
""" + CU_shared_166 + r"""if (c<p.nc) v[c]=__ldcg(reinterpret_cast<const float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*WSR<false>::STR+(e&15)*4));
""" + CU_shared_277 + r"""*reinterpret_cast<float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*WSR<false>::STR+(e&15)*4)=make_float4(0.f,0.f,0.f,0.f);
""" + CU_shared_311 + r"""float*lw=WSL_AT(false,(bp*p.nc+c)*L*16+row0+e);
a+=__ldcg(lw);
*lw=0.f;
}
RL[e]=a;
}
if (tid==0) p.ws_cnt[bp*CS+rank]=0;
__syncthreads();
}
return fin;
}
""" + CU_cluster_finish_105 + r"""cl_sync(p,1);
const int row0=rank*RPC;
if constexpr (L==1) {
const int TOT0=RPC*17*CS;
const int lcs=31-__clz(CS);
#pragma unroll 1
int TOT=TOT0;
for (int k0=0; k0<TOT; k0+=2*NT) {
""" + CU_shared_68 + r"""} else
{
""" + CU_shared_107 + r"""}
cl_sync(p,2);
bool fin=true;
if (p.ncl>1) {
fin=cluster_multi<L>(p,S,CS,rank,RPC,row0,bp,RB,RL);
}
if (fin) {
""" + CU_shared_42 + CU_cluster_stage_gate_108 + r"""template<int L,bool PW>
""" + CU_sum_copies_272 + r"""if (p.nc==1) {
if (act) {
float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" + CU_shared_302 + r"""const float lc=__ldcg(WSL_AT(PW,(bp*L+j)*16+hh));
""" + CU_shared_218 + r"""if (part==0)*WSL_AT(PW,(bp*L+j)*16+hh)=0.f;
}
return;
}
if (p.nc==8) {
if (act) {
float4 xa[8],xb[8];
float lc[8];
#pragma unroll
for (int c=0; c<8; ++c) {
const float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*WSR<PW>::STR+part*8;
xa[c]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[c]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
lc[c]=__ldcg(WSL_AT(PW,((bp*8+c)*L+j)*16+hh));
""" + CU_shared_256 + r"""float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" + CU_shared_297 + r"""if (part==0)*WSL_AT(PW,((bp*8+c)*L+j)*16+hh)=0.f;
""" + CU_shared_197 + (
r"""const float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" +
CUDA_TPL_19 +
r"""lc[u]=__ldcg(WSL_AT(PW,((bp*p.nc+c)*L+j)*16+hh));
"""
) + CU_shared_225 + r"""float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" + CU_shared_297 + r"""if (part==0)*WSL_AT(PW,((bp*p.nc+c)*L+j)*16+hh)=0.f;
}
}
}
}
template<int L,bool PW,int NT>
""" + CU_fin_nc1_126 + (
r"""const float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" +
CUDA_TPL_19 +
r"""lc[u]=__ldcg(WSL_AT(PW,(bp*L+j)*16+hh));
"""
) + CU_shared_223 + r"""float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*WSR<PW>::STR+part*8;
""" + CU_shared_287 + r"""if (part==0)*WSL_AT(PW,(bp*L+j)*16+hh)=0.f;
""" + CU_ws_patch_ni_39 + r"""*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);
""" + CU_segment_144 + CU_shared_200 + r"""constexpr bool PADWS=L==1&&!FLAT&&!ONE;
""" + CU_shared_243 + r"""constexpr int IDX_SLOTS=2*STAGES;
constexpr bool WS=Cfg<L,FLAT>::WS;
const int tid=threadIdx.x,lane=tid&31,warp=__shfl_sync(0xffffffffu,tid>>5,0);
""" + CU_shared_186 + r"""if (!skip_init_) {
if (ROLE==2&&tid==0) {
for (int st=0; st<STAGES; ++st) {
mbar_init_n(&S.full[st],NP);
mbar_init_n(&S.empty[st],NT);
}
mbar_fence_init();
}
__syncthreads();
}
if constexpr (ROLE==1) {
Params producer=p;
if constexpr (L==8 && FLAT && (MODE&16)) {
producer.lp=0; producer.lrb=7; producer.P=1;
producer.row_bytes=128; producer.off32=1;
}
const Params&p=producer;
const int q=tid-NT;
const int ch=q&7;
const int r0=L==8 ? 16*(q>>5)+((q&31)>>3) : q>>3;
constexpr int ROWSTEP=L==8 ? 4 : PR;
""" + CU_shared_246 + r"""const bool pfast=p.off32&&p.lp==0;
const uint32_t pcol=(uint32_t)(pair*128+ch*16);
const uint32_t pso=r0*ROWB+((ch ^ (r0&7))<<4);
constexpr bool TMAPG_ON=(L==1);
constexpr int PS=4,PD=3;
int pgb=0;
if constexpr (TMAPG_ON) {
""" + CU_shared_279 + r"""const long long pt_total=(long long)p.B*p.max_pages;
const long long pt_lim=(pt_total+3)&-4;
""" + CU_shared_276 + r"""const long long w0=e0&-4;
const long long w1=min(pt_lim,(e0+64+3)&-4);
""" + CU_shared_104 + r"""auto load_one_page=[&](int x) {
const int lane_p=q&31;
const int pos=start+x*TILE+16*(q>>5)+lane_p;
return (lane_p<16&&x<ntiles&&pos<cache_end)
? __ldg(ptr+(pos>>p.lp)) : 0;
};
auto load_pages=[&](int x,int*dst) {
if constexpr (L==8) {
static_assert(PK==4&&NP==128);
const int lane_p=q&31;
const int pos=start+x*TILE+16*(q>>5)+lane_p;
int page=0;
if (lane_p<16&&x<ntiles&&pos<cache_end)
page=__ldg(ptr+(pos>>p.lp));
#pragma unroll
for (int k=0; k<4; ++k)
dst[k]=__shfl_sync(0xffffffffu,page,4*k+(lane_p>>3));
} else {
""" + CU_shared_284 + r"""}
};
if constexpr (!TMAPG_ON) load_pages(0,pg);
for (int x=0; x<ntiles; ++x) {
const int st=(tb+x) % STAGES;
int pgn[PK];
int next_page=0;
if constexpr (TMAPG_ON) {
fetch_pages(x+PD);
load_pages_t(x,pg);
} else if constexpr (L==8) {
next_page=load_one_page(x+1);
} else {
load_pages(x+1,pgn);
}
if (tb+x>=STAGES) mbar_wait_full(&S.empty[st],(((tb+x) / STAGES)-1)&1);
""" + CU_shared_226 + r"""const uint32_t so=(pso+k*(ROWSTEP*ROWB)) ^
((L==8&&(k&1)) ? 64u : 0u);
cp_async16(kb+so,p.k_cache+off,16);
cp_async16(vb+so,p.v_cache+off,16);
}
} else
#pragma unroll
for (int k=0; k<PK; ++k) {
const int r=r0+ROWSTEP*k;
""" + CU_shared_100 + r"""if constexpr (TMAPG_ON) {
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
} else if constexpr (L==8) {
#pragma unroll
for (int k=0; k<4; ++k) {
const int source_lane=4*k+((q&31)>>3);
asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, -1;"
: "=r"(pg[k]) : "r"(next_page),"r"(source_lane) : "memory");
}
} else {
#pragma unroll
for (int k=0; k<PK; ++k) pg[k]=pgn[k];
}
}
cp_wait<0>();
__syncthreads();
""" + CU_shared_229 + r"""auto issue_kv=[&](int x,bool with_new,const int*preg=nullptr) {
""" + CU_shared_67 + (
r"""const uint32_t off=((((uint32_t)(preg ? preg[k] : idxs[r])<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+cchunk*16);
""" +
CUDA_TPL_88 +
r"""} else
{
const int64_t row=((int64_t)(preg ? preg[k] : idxs[r])<<p.lp)+(pos&(p.P-1));
"""
) + CU_shared_73 + r"""auto ws_patch=[&](int i,int st) {
""" + CU_shared_122 + r"""auto ws_acquire=[&](int i,int st) {
mbar_wait_full(&S.full[st],((tb+i) / STAGES)&1);
""" + CU_shared_122 + CU_shared_306 + r"""constexpr bool QDIR=L==8&&!WS;
constexpr bool IDXF=!WS;
{
int pgr[STAGES-1][TILE / RPP];
if constexpr (!WS&&ONE) {
#pragma unroll
for (int y=0; y<STAGES-1; ++y)
#pragma unroll
for (int k=0; k<TILE / RPP; ++k) {
const int pos=start+y*TILE+crow0+RPP*k;
pgr[y][k]=(y<ntiles&&pos<end&&pos<seq) ? __ldg(pt_row+(pos>>p.lp)) : 0;
}
} else if constexpr (!WS) {
#pragma unroll
for (int y=0; y<STAGES-1; ++y) issue_idx(y);
}
cp_commit();
if (!WS&&(MODE&8)) {
asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL=tidL&7;
}
pdl_wait();
pdl_launch_dependents();
""" + CU_shared_78 + r"""else if (!FLAT&&M_COOP&&tidL==10)
""" + CU_shared_124 + r"""if constexpr (WS||!ONE) csync<WS,NT>();
if constexpr (!FLAT&&(MODE&8)!=0) {
if (seq_real_!=seq) {
cp_wait<0>();
__syncthreads();
return false;
}
}
if constexpr (!WS) {
constexpr int PRE=STAGES-1;
bool one=false;
if (ONE&&p.off32&&p.lp==0) {
""" + CU_shared_193 + r"""const int pr=start+r;
const bool cached=pr<cend;
const bool doit=cached||pr>=end;
const uint32_t off=((uint32_t)pgr[0][k]<<p.lrb)+col;
""" + CU_shared_312 + CU_shared_307 + r"""if (k<PRE&&k<ntiles) issue_kv(k,false,ONE ? pgr[k] : (const int*)nullptr);
issue_idx(k+STAGES-1);
if (k<PRE-1||k==STAGES-2) cp_commit();
}
}
}
""" + CU_shared_136 + r"""const float kscale=S.scl[0],vscale=S.scl[1];
const float sl2=p.scale_log2*kscale;
if constexpr (QDIR) {
""" + CU_shared_21 + r"""const float qsc=(L==8) ? 1.f : sl2;
""" + CU_shared_87 + CU_shared_31 + r"""if (!WS&&has_new) {
for (int x=0; x<(STAGES-1)&&x<ntiles; ++x) {
""" + CU_shared_125 + r"""constexpr int MT=1;
constexpr int NROW=(L==1) ? 1 : 2;
const int hk=__shfl_sync(0xffffffffu,(L==1) ? (warp&1) : ((warp&7)>>2),0);
const int wsub=__shfl_sync(0xffffffffu,(L==1) ? (warp>>1) : (warp&3),0);
const int wgi=hk;
""" + CU_shared_160 + r"""const int hi_all=__shfl_sync(0xffffffffu,min(end-1,seq),0);
""" + CU_shared_146 + CUDA_shared8 + CU_shared_66 + CU_shared_76 + r"""for (int ks=0; ks<2; ++ks) {
""" + CU_shared_182 + r"""mbar_arrive(&S.empty[(tb+i) % STAGES]);
}
}
} else {
uint8_t*V16=S.kvq;
""" + CU_shared_97 + CU_shared_153 + r"""float cr[2]={0.f,0.f};
const float ssc=sl2;
float thr[2]={0.f,0.f};
float lacc[4]={0.f,0.f,0.f,0.f};
bool first=true;
""" + CU_shared_288 + r"""const int ckey=tid>>2,cq=tid&3;
""" + CU_shared_269 + CU_shared_196 + CU_shared_304 + r"""constexpr bool STSM_ON=!FLAT;
uint32_t pa[2][4]={{0u,0u,0u,0u},{0u,0u,0u,0u}};
constexpr bool LSYNCN=!WS&&!FLAT;
constexpr bool LSYNC=WS;
int st_c=tb % STAGES;
uint32_t ph_c=(uint32_t)(tb / STAGES)&1u;
""" + CU_shared_201 + r"""const uint32_t vsrc0=smem_u32(S.v);
uint8_t*vtb_c=S.kvq+hk*4608;
const uintptr_t vtb_x=uintptr_t(S.kvq+hk*4608) ^ uintptr_t(S.kvq+(2+hk)*4608);
""" + CU_shared_239 + r"""uint32_t r_lo=0x7fffffffu,r_span=0u;
if constexpr (WS) {
""" + CU_shared_190 + r"""int i_cur=0,cnt2=0;
const int nit=ntiles;
constexpr int UNR8=WS ? 2 : 1;
#pragma unroll (UNR8)
for (int jj=0; jj<nit; ++jj) {
const int i=jj;
if constexpr (WS) {
bool patched;
mbar_wait_full(&S.full[st_c],ph_c);
patched=((uint32_t)i-r_lo>r_span)&&(i>=i_new)&&ws_patch_ni<L,NT,false>(&S,i,st_c,start,seq,end,tid);
if (patched||i==0) csync<WS,NT>();
} else {
cp_wait<STAGES-2>();
__syncthreads();
}
const int st=st_c;
float s[32];
wgmma_fence();
""" + CU_shared_214 + (
r"""wgmma_m64n64k32_e4m3_ss(s,qdesc0,kd,0);
wgmma_m64n64k32_e4m3_ss(s,qd2,kd2,1);
wgmma_commit();
if constexpr (!WS) {
""" +
CUDA_TPL_81 +
r"""}
if constexpr (FLAT) {
"""
) + CU_shared_215 + r"""uint8_t*V16t=V16+0;
uint8_t*vtb=vtb_c;
if (jj==0) {
const int wt=tid&127;
*reinterpret_cast<uint2*>(S.kvq+((0+(wt>>6))*2+hk)*4608+4096+(wt&63)*8)=
make_uint2(0x38383838u,0x38383838u);
}
const uint32_t vsrc=vsrc0+st*STAGE_BYTES;
#pragma unroll
for (int u=0; u<2; ++u) {
uint32_t r0,r1,r2,r3;
ldsm_x4_t(vsrc+(u ? (vld_off0 ^ 32u) : vld_off0),r0,r1,r2,r3);
""" + CU_shared_134 + r"""if (!LSYNC&&!LSYNCN) fence_proxy_async();
if (LSYNC||LSYNCN) {
} else wgsync(wgi);
wgmma_wait<0>();
#pragma unroll
for (int e=0; e<32; ++e) reg_fence(s[e]);
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
if constexpr (WS) {
mbar_arrive(&S.empty[st]);
}
const bool common_t=WS&&((uint32_t)i-r_lo<=r_span);
const int t0=start+i*TILE;
const bool interior=common_t||((t0>=lo_all)&&(t0+TILE-1<=hi_all));
""" + CU_shared_158 + r"""constexpr bool PCHK=WS;
""" + CU_shared_236 + r"""if (!chk) {
mlo*=ssc;
mhi*=ssc;
}
float dlo,dhi;
if (first) {
mlo=quad_max(mlo); mhi=quad_max(mhi);
dlo=(mlo==-INFINITY) ? 0.f : mlo;
dhi=(mhi==-INFINITY) ? 0.f : mhi;
cr[0]=dlo; cr[1]=dhi;
first=false;
} else {
dlo=cr[0]; dhi=cr[1];
if (!PCHK&&__any_sync(0xffffffffu,(mlo>cr[0]+8.f||mhi>cr[1]+8.f))) {
mlo=quad_max(mlo); mhi=quad_max(mhi);
""" + CU_shared_169 + r"""}
}
constexpr bool PK2=PCHK;
""" + CU_shared_88 + r"""constexpr uint32_t PB=0x07070707u;
""" + CU_shared_53 + r"""wgmma_m64n72k32_e4m3(odk,lacc,pa[0],vdesc_c);
wgmma_m64n72k32_e4m3(odk,lacc,pa[1],vdesc_c+2);
""" + CU_shared_71 + r"""constexpr uint32_t PB=0x07070707u;
""" + CU_shared_111 + r"""if ((kk==1)) {
""" + CU_shared_140 + CU_shared_164 + r"""wgmma_m64n72k32_e4m3(od,lacc,pa[kk],vdesc_c+2*kk);
wgmma_commit();
}
float*od=&o[0][0][0];
""" + CU_shared_230 + CU_shared_282 + r"""wgmma_wait<0>();
#pragma unroll
for (int e=0; e<8; ++e) asm volatile("" : "+r"(pa[e>>2][e&3]));
""" + CU_shared_285 + r"""m_r[0]=first ?-INFINITY : cr[0];
m_r[1]=first ?-INFINITY : cr[1];
l_r[0]=0.25f*lacc[0];
l_r[1]=0.25f*lacc[2];
}
bool do_red=true;
if (L==1) {
""" + CU_shared_74 + r"""for (int ph=0; ph<1; ++ph) {
if (ph==1) csync<WS,NT>();
const bool mine=true;
""" + CU_shared_63 + r"""constexpr bool BULKRED=PADWS;
constexpr int PSTR=WSR<PADWS>::STR;
float*pbuf=reinterpret_cast<float*>(S.v);
""" + CU_shared_210 + (
r"""float*acc=p.ws_acc+((ix_t)((bp*p.nc+copy)*L+j)*16+hh)*WSR<PADWS>::STR;
if constexpr (BULKRED) {
""" +
CUDA_TPL_103 +
r"""*reinterpret_cast<float4*>(pbuf+hh*PSTR+16*tig+8*c+t4)=
make_float4(o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,
o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
if (tig==0) {
*reinterpret_cast<float4*>(pbuf+hh*PSTR+WSL)=make_float4(lsum*f,0.f,0.f,0.f);
*reinterpret_cast<float4*>(pbuf+hh*PSTR+WSL+4)=make_float4(0.f,0.f,0.f,0.f);
}
continue;
} else if constexpr (L==1) {
"""
) + CU_shared_91 + r"""if (tig==0) red_f32(WSL_AT(PADWS,((bp*p.nc+copy)*L+j)*16+hh),lsum*f);
}
}
if constexpr (BULKRED) {
fence_proxy_async();
csync<WS,NT>();
if (tid==0) {
bulk_red_add_f32(p.ws_acc+((ix_t)((bp*p.nc+copy)*L)*16)*WSR<PADWS>::STR,pbuf,
L*16*WSR<PADWS>::STR*4);
bulk_commit();
bulk_wait_all();
fence_proxy_async_global();
}
}
const bool mode1=!((FLAT&&(L==8))&&M_COOP)&&!(!FLAT&&M_COOP);
if (!(mode1||!mode1)) gpu_fence();
csync<WS,NT>();
if ((FLAT&&(L==8))&&M_COOP) {
} else if (!FLAT&&M_COOP) {
const int split_idx=(int)blockIdx.x;
int nact=fdiv_i(n_keys+chunk-1,chunk);
int R=fdiv_i(L*16+nact-1,nact);
asm volatile("" : "+r"(nact),"+r"(R));
if (tid==0) {
const int ep=S.sense;
int*c=p.ws_cnt+((ep&1) ? 12288 : 8192)+bp;
const int mine=end-start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c),"r"(mine) : "memory");
""" + CU_shared_118 + r"""__nanosleep(64);
}
}
csync<WS,NT>();
""" + CU_reuse_shared_53 + CU_reuse_shared_59 + r"""sum_copies<L,PADWS>(p,bp,j,hh,part,act,y,lsum);
""" + CU_shared_70 + r"""} else {
if (tid==0) {
const int mine=end-start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt+bp),"r"(mine) : "memory");
S.flag=(old+mine==n_keys);
}
csync<WS,NT>();
if (S.flag) {
if (p.nc==1) {
fin_nc1<L,PADWS,NT>(p,b,pair,bp,vscale,0);
""" + CU_shared_185 + r"""sum_copies<L,PADWS>(p,bp,j,hh,part,true,y,lsum);
""" + CU_shared_79 + r"""if (p.dbg&&tid==0) p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*16+6]=1;
}
}
__syncthreads();
}
return true;
}
""" + CU_flat_finalize_183 + r"""csync<WS,NT>();
if (tid==0) {
cp_wait<0>();
const int ep=*reinterpret_cast<const volatile int*>(sense_s);
int*ac=p.ws_cnt+30020+(ep&1);
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
if (old+1==G) {
p.ws_cnt[30020+((ep&1) ^ 1)]=0;
p.ws_cnt[30022]=ep+1;
""" + CU_shared_258 + r"""} else   if (tid==0) {
""" + CU_shared_253 + r"""}
""" + CU_reuse_shared_17 + CU_reuse_shared_59 + r"""sum_copies<L,false>(p,bp,j,hh,part,act,y,lsum);
""" + CU_shared_70 + CU___launch_bounds___129 + CU_shared_147 + CU_shared_211 + r"""chunk=(chunk+15)&-16;
if ((MODE&3)==0 ? p.cs<=1 : (MODE&3)!=2) {
const int ntl=((n_keys+63)>>6)+p.n_splits-1;
chunk=(p.ns_magic ? (int)__umulhi((unsigned)ntl,p.ns_magic) : ntl)<<6;
}
int start=lo+split*chunk;
int end=min(seq+L,start+chunk);
""" + CU_shared_89 + r"""if constexpr (FLAT&&(L==8)) {
if (p.coop&&threadIdx.x==0) {
cp_async4(smem_u32(&S.sense),p.ws_cnt+30022);
cp_commit();
}
}
int w0g_rank=2,w0g_par=0,w0g_gen=0;
unsigned w0_smid=0;
int w0_rank=0;
constexpr bool fpart=L==1;
if constexpr (L==1&&Cfg<L,FLAT>::WS) {
if (threadIdx.x==32) {
for (int st=0; st<Cfg<L,FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st],Cfg<L,FLAT>::NP);
mbar_init_n(&S.empty[st],Cfg<L,FLAT>::NT);
""" + CU_shared_95 + r"""constexpr int SEGKF=(L==8) ? 600 : 400;
""" + CU_shared_72 + r"""constexpr int SEGKF=(L==8) ? 600 : 400;
""" + CU_shared_62 + r"""if (mi!=0u&&csf<cef) {
""" + CU_shared_96 + r"""const int64_t T0=S.cum[p.B];
constexpr int SEGK=(L==8) ? 600 : 400;
const int64_t T=T0+(int64_t)(p.B-1)*SEGK;
const int c=blockIdx.x,G=gridDim.x;
const int cpart=c;
""" + CU_shared_293 + r"""int vc=c;
if (!fpart) {
""" + CU_shared_219 + r"""if (cs>=ce) {
if constexpr (L==8) {
""" + CU_shared_235 + CU_shared_198 + CU_shared_161 + r"""if (s0<s1) {
segment<L,FLAT,R,MODE>(p,S,b,pair,s0==lo,s0,s1,seq,n_keys,vc-fdiv_i(vc,p.nc)*p.nc,0,
0,0,
L==1&&Cfg<L,FLAT>::WS&&k==0);
tb+=(s1-s0+TILE-1) / TILE;
}
}
};
if constexpr (Cfg<L,FLAT>::WS) {
if (threadIdx.x>=Cfg<L,FLAT>::NT) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::PREGS));
run_segments(std::integral_constant<int,1>());
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::CREGS));
run_segments(std::integral_constant<int,2>());
if constexpr (L==8) {
""" + CU_shared_308 + r"""if constexpr (FLAT&&(L==8)) {
if (p.coop) flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);
}
}
}
}
template<int L>
void codex_pub_pages_launch(const Params&p0,dim3 grid,cudaStream_t stream,int cs,bool pdl) {
Params p=p0;
static int occ_p1=0;
""" + CU_shared_202 + r"""static const KernFn kn[4]={attn_kernel<L,false,2>,attn_kernel<L,false,1>,
attn_kernel<L,false,2>,attn_kernel<L,false,3>};
static const KernFn kn1[4]={0,attn_kernel<L,false,5>,0,attn_kernel<L,false,7>};
static const KernFn ksp[4]={0,attn_kernel<L,false,9>,0,attn_kernel<L,false,11>};
static const KernFn ksp1[4]={0,attn_kernel<L,false,13>,0,attn_kernel<L,false,15>};
if (!init) {
for (int m=1; m<4; ++m)
cudaFuncSetAttribute(kn[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
""" + CU_shared_156 + r"""cudaFuncSetAttribute(attn_kernel<L,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm_f);
if constexpr (L==8) {
cudaFuncSetAttribute(attn_kernel<8,true,16>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm_f);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_p1,attn_kernel<8,true,16>,Cfg<8,true>::NTX,sm_f);
}
cudaFuncSetAttribute(kn[2],cudaFuncAttributeNonPortableClusterSizeAllowed,1);
""" + CU_shared_83 + r"""const bool cl=cs>1;
KernFn kern=p.flat ? (KernFn)attn_kernel<L,true>: kn[cl ? 2 : (q.coop ? 3 : 1)];
if constexpr (L==8) {
if (p.flat==1 && p.P==1 && p.Hq==16 && p.Hkv==2 && p.lp==0 && p.lrb==7 &&
p.row_bytes==128 && p.off32 && p.ld_qkv==2304 && p.window==0 && p.rope==0 &&
(p.B==16 || p.B==32) && p.nc==1 && cs==0 && p.ncl==1 && q.coop &&
p.n_splits==264 && grid.x==264 && grid.y==1 && grid.z==1 && occ_p1>=2 && nsm==132)
kern=attn_kernel<8,true,16>;
}
if (!p.flat&&!cl) {
""" + CU_shared_292 + r"""if ((long long)p.n_splits*64>=kmax) kern=kn1[q.coop ? 3 : 1];
}
if (!p.flat&&!cl&&p.B==1&&p.P==1&&p.max_pages>=L&&(int)grid.y==1) {
const bool one=kern!=kn[q.coop ? 3 : 1];
kern=one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
}
if (q.coop&&!p.flat&&!cl) {
""" + CU_shared_187 + CU_shared_295 + r"""cfg.dynamicSmemBytes=sm;
""" + CU_shared_112 + CU_shared_209 + r"""void run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
""" + CU_shared_28 + r"""TORCH_CHECK(n_splits<=1024,"n_splits <= 1024");
""" + CU_shared_313 + CU_shared_199 + r"""TORCH_CHECK(ws_acc.numel()<(1LL<<31),"workspace too large");
TORCH_CHECK(B*(Hkv / 2)<=4096,"at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(qkv.numel()<(1LL<<31),"qkv too large");
TORCH_CHECK((out.numel()<(1LL<<31)&&page_table.numel()<(1LL<<31)),"out / page table too large");
""" + CU_shared_178 + r"""p.coop=(int)((tma>>1)&1);
const bool pdl=((tma>>16)&1);
if (L==1) codex_pub_pages_launch<1>(p,grid,stream,(int)cs,pdl);
else codex_pub_pages_launch<8>(p,grid,stream,(int)cs,pdl);
}
"""
_CODEX_PUB_NATIVE=_CODEX_PUB_NATIVE.replace(r"""#pragma unroll
for (int e=0; e<4; ++e) qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);""",r"""if constexpr (L==8) {
// Round the normalized/RoPE query directly to its permitted E4M3 value.
// The shared FP16 tile is an exact carrier; later E4M3 packing is idempotent.
const uint32_t q0=e4m3x4f(x[0],x[1],x[2],x[3]);
const uint32_t q1=e4m3x4f(x[4],x[5],x[6],x[7]);
qwp[0]=cvt2(q0); qwp[1]=cvt2h(q0);
qwp[2]=cvt2(q1); qwp[3]=cvt2h(q1);
} else {
#pragma unroll
for (int e=0; e<4; ++e) qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);
}""")
assert __import__("hashlib").sha256(_CODEX_PUB_NATIVE.encode()).hexdigest()=='f409d9dac610b313d6b251be9b36e2832409bbf9c57dabde0728d09eaf2b34b9'
_CODEX_PUB_NATIVE=_stable_attention_source(_CODEX_PUB_NATIVE,8)
assert __import__("hashlib").sha256(_CODEX_PUB_NATIVE.encode()).hexdigest()=='3c91c3770077c9c2ee029c62773d28f5d5d159c9c3a7ebffae4e77d30de7e19d'
_CODEX_PUB_EXT=None
_CODEX_PUB_ERROR=None
_CODEX_PUB_READY=False
_CODEX_PUB_WS={}
def _codex_pub_build():
 global _CODEX_PUB_EXT,_CODEX_PUB_ERROR
 try:
  from torch.utils.cpp_extension import load_inline
  _CODEX_PUB_EXT=load_inline(name='codex_pub_xfer_'+__import__('hashlib').sha256(_CODEX_PUB_NATIVE.encode()).hexdigest()[:12],cpp_sources=ATT7_CPP_SRC,cuda_sources=_CODEX_PUB_NATIVE,functions=['run'],with_cuda=True,verbose=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-Xptxas','-v'])
 except Exception as exc:
  _CODEX_PUB_ERROR=str(exc)
_CODEX_PUB_THREAD=threading.Thread(target=_codex_pub_build,daemon=True)
_CODEX_PUB_THREAD.start()
def _codex_pub_workspace(nrows,device):
 key=str(device)
 if key not in _CODEX_PUB_WS or _CODEX_PUB_WS[key][0].numel()<nrows*72:
  n=max(nrows,32768)
  _CODEX_PUB_WS[key]=(torch.zeros(n*72,device=device),torch.zeros(n,device=device),torch.zeros(n,dtype=torch.int32,device=device))
 return _CODEX_PUB_WS[key]
def _codex_pub_launch(data,dbg=None,_mod=None,pdl=None,**override):
 cfg=data['config']
 B,L=(cfg['batch'],cfg['q_len'])
 hq,hkv,d,P=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim'],cfg['page_size'])
 qkv=data['qkv']
 device=qkv.device
 pairs=hkv//2
 window=cfg['window']
 page_table=data['page_table']
 out=torch.empty((B,L,hq*d),dtype=torch.bfloat16,device=device)
 plan=_plan7(B,pairs,L,window,page_table.shape[1],P,device)
 tuned=_TUNED7.get((B,L,bool(window),pairs))
 if tuned and(not override):
  override=tuned
 if override:
  plan=dict(plan,**override)
  if 'cs' in override and override['cs']>1:
   plan['flat']=0
   if 'ncl' not in override:
    plan['ncl']=max(1,plan['n_splits']//override['cs'])
   plan['n_splits']=plan['cs']*plan['ncl']
   if 'nc' not in override:
    plan['nc']=max(1,min(plan['ncl'],4))
  elif 'n_splits' in override and 'nc' not in override:
   plan['nc']=1 if plan['flat']else max(1,min(plan['n_splits'],4))
 n_splits,flat,cs,ncl,nc=(plan['n_splits'],plan['flat'],plan['cs'],plan['ncl'],plan['nc'])
 if flat:
  coop=int(plan.get('coop',int(OKC_FLATCOOP and L==8 and(n_splits*pairs<=2*_num_sms7(device)))))
 else:
  coop=int(plan.get('coop',0 if cs>1 or n_splits<64 else int(n_splits*B*pairs<=2*_num_sms7(device))))
 w0=int(plan.get('w0',(OKC_W0_L1 if L==1 else OKC_W0_L8)if flat and(coop or L==1)else OKC_W0_PR if coop and(not flat)and(B*pairs==1)else 1024))
 use_pdl=OKC_PDL if pdl is None else bool(pdl)
 tma=int(plan.get('tma',0))|coop<<1|min(max(w0,0),4095)<<2|int(use_pdl)<<16
 if flat or cs<=1:
  cs,ncl=(0,1)
 ws_acc,ws_l,ws_cnt=_codex_pub_workspace(B*pairs*nc*L*16,device)
 n_ctas=n_splits*(1 if flat else B)*pairs
 scratch,bar=_stable_attention_workspace(B,L,pairs,n_splits,flat,device)
 scale_log2=cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E
 _CODEX_PUB_EXT.run(qkv,data['seq_lens'],data['cache_loc'],data['k_cache'],data['v_cache'],page_table,data['k_scale'],data['v_scale'],_inv_freq(cfg['rope_theta'],device),out,ws_acc,ws_l,ws_cnt,B,L,hq,hkv,P,window,1 if cfg['rope_theta']else 0,n_splits,flat,nc,scale_log2,dbg,cs,ncl,scratch,bar,tma,*(_PF7 or(0,0)))
 return out
_codex_pub_previous_launch=_launch7
def _launch7(data,dbg=None,_mod=None,pdl=None,**override):
 cfg=data['config']
 if _CODEX_PUB_READY and cfg['q_len']==8 and(cfg['window']==0)and(cfg.get('tokens',cfg['batch']*cfg['q_len'])in(8,128,256)):
  return _codex_pub_launch(data,dbg,_mod,pdl,**override)
 return _codex_pub_previous_launch(data,dbg,_mod,pdl,**override)
_codex_pub_previous_prepare=prepare
def prepare(weights):
 global _CODEX_PUB_READY
 started=_rq_time.time()
 state=_codex_pub_previous_prepare(weights)
 _CODEX_PUB_THREAD.join(timeout=max(0.0,280.0-(_rq_time.time()-started)))
 if _CODEX_PUB_EXT is not None:
  _codex_pub_workspace(32768,weights['qkv_gate'].device)
  _CODEX_PUB_READY=True
  print('[codex attention] full q8 transfer enabled; source prepared from readable native code',flush=True)
 else:
  print('[codex attention] original path retained:',_CODEX_PUB_ERROR,flush=True)
 return state
import hashlib as _codex_e3_hashlib
import threading as _codex_e3_threading
import time as _codex_e3_time
from torch.utils.cpp_extension import load_inline as _codex_e3_load_inline
_CODEX_E3_ESC_MAX_LANE=16
def _codex_e3_pack(wf:torch.Tensor,rowsplit:bool=False):
 n_rb,ksteps,lanes,slots=wf.shape
 assert lanes==32 and slots==8 and(ksteps%64==0),wf.shape
 nch=ksteps//64
 ns=n_rb*nch
 dev=wf.device
 bits=wf.contiguous().view(torch.int16).view(ns,64,32,8).to(torch.int32)&65535
 eh=bits>>8&127
 hist=torch.zeros((ns,128),dtype=torch.int32,device=dev)
 hist.scatter_add_(1,eh.view(ns,-1).to(torch.int64),torch.ones((ns,64*256),dtype=torch.int32,device=dev))
 cum=torch.cat([torch.zeros((ns,1),dtype=torch.int32,device=dev),hist.cumsum(1,dtype=torch.int32)],1)
 win=cum[:,4:129]-cum[:,0:125]
 b2=win.argmax(1).to(torch.int32)
 h=eh-b2.view(ns,1,1,1)
 inwin=(h>=0)&(h<4)
 fld=torch.where(inwin,bits>>15<<2|h&3,torch.zeros_like(bits))
 low=bits&255
 low_g=low.view(ns,16,4,32,8).permute(0,1,3,2,4).reshape(ns,16,32,32)
 low_r=low_g.view(ns,4,4,32,2,16).permute(0,1,2,4,3,5).reshape(ns,4,8,32,16)
 fld_g=fld.view(ns,16,4,32,8).permute(0,1,3,2,4)
 prim=fld_g[:,:,:,0:3,:]
 plo,phi=(prim[...,0:4],prim[...,4:8])
 byte=plo>>2<<7|plo&3|phi>>2<<3|(phi&3)<<4
 sp=fld_g[:,:,:,3,:]
 splo,sphi=(sp[...,0:4],sp[...,4:8])
 sb=torch.stack([splo>>2&1,splo>>1&1,splo&1],3)
 hb=torch.stack([sphi>>2&1,sphi>>1&1,sphi&1],3)
 byte=byte|sb<<2|hb<<6
 words=byte.reshape(ns,4,4,32,3,4).permute(0,1,2,4,3,5).reshape(ns,4,12,32,4)
 fpieces=words.view(ns,4,3,4,32,4).permute(0,1,2,4,3,5).reshape(ns,4,3,32,16)
 image=torch.cat([low_r,fpieces],2).to(torch.uint8).contiguous().view(-1)
 esc=(~inwin).permute(0,2,1,3).contiguous()
 idx=esc.nonzero()
 total=int(idx.shape[0])
 hdr0=ns*32+32
 if total:
  slab_i,lane_i,step_i,slot_i=idx.unbind(1)
  v=bits[slab_i,step_i,lane_i,slot_i].to(torch.int64)
  kpos=32*(step_i>>1)+4*(step_i&1)+8*(lane_i&3)+(slot_i&1)+2*(slot_i>>2)
  ent=v<<16|(slot_i>>1&1)<<10|kpos
  if rowsplit:
   grp=(slab_i*8+(lane_i>>2))*2+(slot_i>>1&1)
   gcnt=torch.bincount(grp,minlength=ns*16)
   if int(gcnt.max())>2*_CODEX_E3_ESC_MAX_LANE:
    return None
   gstart=torch.cumsum(gcnt,0)-gcnt
   srt=torch.sort(grp,stable=True)
   rank=torch.empty_like(grp)
   rank[srt.indices]=torch.arange(total,device=dev)-gstart[srt.values]
   owner_lane=(lane_i>>2)*4+2*(slot_i>>1&1)+(rank&1)
  else:
   grp=slab_i*8+(lane_i>>2)
   gcnt=torch.bincount(grp,minlength=ns*8)
   if int(gcnt.max())>4*_CODEX_E3_ESC_MAX_LANE:
    return None
   gstart=torch.cumsum(gcnt,0)-gcnt
   rank=torch.arange(total,device=dev)-gstart[grp]
   owner_lane=(lane_i>>2)*4+(rank&3)
  owner=slab_i*32+owner_lane
  cnt=torch.bincount(owner,minlength=ns*32)
  if int(cnt.max())>_CODEX_E3_ESC_MAX_LANE:
   return None
  ostart=torch.cumsum(cnt,0)-cnt
  order=torch.sort(owner,stable=True).indices
  slot=torch.arange(total,device=dev)-ostart[owner[order]]
  cmax=cnt.view(ns,32).max(1).values
  rbase=hdr0+torch.cumsum(cmax*32,0)-cmax*32
  pos=rbase[slab_i[order]]+32*slot+owner_lane[order]
  nstream=int((cmax*32).sum())
  stream=torch.zeros((nstream,),dtype=torch.int64,device=dev)
  stream[pos-hdr0]=ent[order]
 else:
  cnt=torch.zeros((ns*32,),dtype=torch.int64,device=dev)
  cmax=torch.zeros((ns,),dtype=torch.int64,device=dev)
  rbase=torch.full((ns,),hdr0,dtype=torch.int64,device=dev)
  stream=torch.zeros((0,),dtype=torch.int64,device=dev)
 if hdr0+stream.numel()+640>=1<<20:
  return None
 hdr=torch.empty((hdr0,),dtype=torch.int64,device=dev)
 hdr[:ns*32]=(b2.to(torch.int64).view(ns,1)<<25).expand(ns,32).reshape(-1)|cnt<<20|rbase.view(ns,1).expand(ns,32).reshape(-1)
 hdr[ns*32:]=hdr0+stream.numel()
 meta=torch.cat([hdr,stream,torch.zeros((640,),dtype=torch.int64,device=dev)])
 meta=torch.where(meta>=1<<31,meta-(1<<32),meta).to(torch.int32).contiguous()
 return(image,meta)
def _codex_e3_entries(m64:torch.Tensor,ns:int):
 hdr=m64[:ns*32].view(ns,32)
 cnt=hdr>>20&31
 rbase=hdr[:,0]&1048575
 dev=m64.device
 i=torch.arange(32,device=dev).view(1,1,32)
 live=i<cnt.view(ns,32,1)
 addr=rbase.view(ns,1,1)+32*i+torch.arange(32,device=dev).view(1,32,1)
 sl,ln,_=live.nonzero().unbind(1)
 return(sl,ln,m64[addr[live]])
def _codex_e3_unpack(image:torch.Tensor,meta:torch.Tensor,ns:int,placeholders:bool=False)->torch.Tensor:
 img=image.view(ns,4,11,32,16).to(torch.int64)
 m64=meta.to(torch.int64)&4294967295
 hdr=m64[:ns*32].view(ns,32)
 b2=(hdr[:,0]>>25).view(ns,1,1,1)
 e4=b2*16843009
 low=img[:,:,0:8].view(ns,4,4,2,32,16).permute(0,1,2,4,3,5).reshape(ns,4,4,32,32)
 wb=img[:,:,8:11].view(ns,4,3,32,4,4).permute(0,1,2,4,3,5).reshape(ns,4,12,32,4)
 words=wb[...,0]|wb[...,1]<<8|wb[...,2]<<16|wb[...,3]<<24
 w=words.view(ns,4,4,3,32).permute(0,1,2,4,3)
 w0,w1,w2=(w[...,0],w[...,1],w[...,2])
 his=[]
 for q in range(3):
  wq=(w0,w1,w2)[q]
  hlo=(wq&2206434179)+e4&4294967295
  hhi=((wq>>4&50529027)+e4|wq<<4&2155905152)&4294967295
  his.append((hlo,hhi))
 hlo=((w1&67372036)>>1)+((w2&67372036)>>2)+e4|w0<<5&2155905152
 hhi=(w1>>5&33686018|w2>>6&16843009)+e4|w0<<1&2155905152
 his.append((hlo&4294967295,hhi&4294967295))
 val=torch.zeros((ns,4,4,32,4,8),dtype=torch.int64,device=image.device)
 for q in range(4):
  hlo,hhi=his[q]
  for b in range(4):
   val[...,q,b]=(hlo>>8*b&255)<<8|low[...,q*8+b]
   val[...,q,4+b]=(hhi>>8*b&255)<<8|low[...,q*8+4+b]
 val=val.view(ns,16,32,4,8).permute(0,1,3,2,4).reshape(ns,64,32,8).contiguous()
 if placeholders:
  return val.to(torch.int32)
 slab_i,lane_i,ent=_codex_e3_entries(m64,ns)
 if ent.numel():
  v=ent>>16
  rowhi=ent>>10&1
  kpos=ent&1023
  lane_i=lane_i&~3|kpos>>3&3
  step=2*(kpos>>5)+(kpos>>2&1)
  slot=kpos&1|rowhi<<1|(kpos>>1&1)<<2
  val[slab_i,step,lane_i,slot]=v
 return val.to(torch.int32)
_CODEX_E3_CUDA=(
(
 r"""#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
namespace codex_e3m2_comp {
"""
 + CU_mma_bf16_16816_61
 + (
r"""__device__ __forceinline__ uint4 dec8_11e(const unsigned lo0,const unsigned lo1,const unsigned w,const unsigned base4) {
const unsigned hlo=(w&0x83838383u)+base4;
const unsigned hhi=(((w>>4)&0x03030303u)+base4)|((w<<4)&0x80808080u);
""" +
CUDA_TPL_21 +
r"""}
__device__ __forceinline__ uint4 dec8_11s(const unsigned lo0,const unsigned lo1,const unsigned w0,const unsigned w1,const unsigned w2,
const unsigned base4) {
const unsigned hlo=(((w1&0x04040404u)>>1)+((w2&0x04040404u)>>2)+base4)|((w0<<5)&0x80808080u);
const unsigned hhi=((((w1>>5)&0x02020202u)|((w2>>6)&0x01010101u))+base4)|((w0<<1)&0x80808080u);
""" +
CUDA_TPL_21 +
r"""}
template<int MT,int P,int R,int NWARP,int D,int KPOS,int MINB,int DIAG,int OPT,int DX,int EM,bool HIGH>
"""
)
 + CU___launch_bounds___273
 + r"""__nv_bfloat16*__restrict__ out,const int m,const int n,const int k,const float*__restrict__ router_w,const float*__restrict__ router_x,float*__restrict__ router_out) {
"""
 + CU_shared_40
 + r"""constexpr bool E3=(OPT&1024)!=0;
constexpr bool E3S=E3&&(OPT&2048)!=0;
static_assert(!E3||(P==1&&D==4&&DX==0&&R==1&&MT==8&&L==16&&UNROLL&&ESCM&&!WRS),"E3: one slab per warp, rounds of 4 units, m 1");
"""
 + CU_shared_203
 + r"""__shared__ float router_part[EM][NWARP];
float router_acc[EM]={};
__shared__ __align__(16) uint4 sx4[E3 ? NWARP*128*EM : 1];
extern __shared__ __align__(128) unsigned char e3high_mem[];
__shared__ __align__(8) unsigned long long e3high_bars[8];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const uint4*e3high_wp=reinterpret_cast<const uint4*>(e3high_mem)+warp*384;
const unsigned e3high_b=(unsigned)__cvta_generic_to_shared(e3high_bars+warp);
const int g=lane>>2,t4=lane&3;
const uint4*sxw=sx4+(E3 ? warp*128*EM : 0);
"""
 + CU_shared_227
 + r"""for (int r=0; r<RW; ++r) gp[r]=E3 ? (wp+((size_t)(rbw+r)*nch*4+(pos0>>2))*352+lane) : (wp+((size_t)(rbw+r)*nch*16+pos0)*96+lane);
"""
 + CU_shared_232
 + (
r"""uint4 pc[D][RW][P][E3 ? 2 : 3];
uint4 fw[E3 ? 3 : 1];
uint4 xv[DXE][G][2*P];
int mh[D][RW];
int mh0[RW];
int hv=0;
unsigned e3b2=0u,e3a=0u,e3b=0u;
if constexpr (E3) {
hv=__ldg(meta+((size_t)rbw*nch+slab0)*32+lane);
} else if constexpr (!MH_RING) {
"""
 + CU_reuse_shared_13
 + r"""auto issue=[&](const int d,const int u,const bool load_high=true) {
const int off=u*(P*96);
#pragma unroll
for (int r=0; r<RW; ++r)
#pragma unroll
for (int p=0; p<P; ++p)
#pragma unroll
for (int j=0; j<(E3 ? 2 : 3); ++j) pc[d][r][p][j]=__ldcg(gp[r]+(E3 ? ((u>>2)*352+(u&3)*64) : off)+(p*3+j)*32);
if constexpr(HIGH) {
if constexpr (E3) { if (load_high&&(u&3)>=1) fw[((u&3)-1)]=*(e3high_wp+(u>>2)*96+((u&3)-1)*32+lane); }
} else {
if constexpr (E3) { if ((u&3)>=1) fw[E3 ? ((u&3)-1) : 0]=__ldcg(gp[0]+(u>>2)*352+256+((u&3)-1)*32); }
}
if constexpr (DXE==D&&!E3) issue_x(d,u);
"""
)
 + CU_shared_17
 + r"""auto fwd=[&](const int j) -> unsigned {
const uint4 v=(j<4) ? fw[0] : (j<8) ? fw[E3 ? 1 : 0] : fw[E3 ? 2 : 0];
return ((j&3)==0) ? v.x : ((j&3)==1) ? v.y : ((j&3)==2) ? v.z : v.w;
};
float esc_lo[EM]={},esc_hi[EM]={},esc_lp[EM]={},esc_hp[EM]={};
auto esc_step=[&](const int t) {
if constexpr (E3&&!NOESC) {
const unsigned cnt=((unsigned)hv>>20)&31u;
const unsigned e4=e3b2*0x01010101u;
const unsigned*st=reinterpret_cast<const unsigned*>(meta)+((unsigned)hv&0xFFFFFu)+lane;
const unsigned short*sxh=reinterpret_cast<const unsigned short*>(sxw);
const unsigned e=e3a;
e3a=e3b;
e3b=__ldg(st+(t+2)*32);
const bool va=(unsigned)t<cnt;
const float tv=__uint_as_float(e&0xFFFF0000u);
const float pv=__uint_as_float(prmt_b32(e,e4,0x42CCu));
#pragma unroll
for(int em=0;em<EM;++em) {
const float xq=__uint_as_float((unsigned)sxh[em*1024+(e&0x3FFu)]<<16);
if constexpr (E3S) {
const float tvsum=fmaf(tv,xq,esc_lo[em]);
const float pvsum=fmaf(pv,xq,esc_lp[em]);
esc_lo[em]=va ? tvsum : esc_lo[em];
esc_lp[em]=va ? pvsum : esc_lp[em];
} else {
const bool hi=(e&0x400u)!=0u;
const float tvsum=fmaf(tv,xq,hi ? esc_hi[em] : esc_lo[em]);
const float pvsum=fmaf(pv,xq,hi ? esc_hp[em] : esc_lp[em]);
esc_hi[em]=(va&&hi) ? tvsum : esc_hi[em];
esc_lo[em]=(va&&!hi) ? tvsum : esc_lo[em];
esc_hp[em]=(va&&hi) ? pvsum : esc_hp[em];
esc_lp[em]=(va&&!hi) ? pvsum : esc_lp[em];
}
}
}
};
auto compute=[&](const int d,const int dx,const int u) {
"""
 + CU_shared_152
 + (
r"""uint4 a;
if constexpr (E3) {
const unsigned e4=e3b2*0x01010101u;
const unsigned w0=fwd(3*d),w1=fwd(3*d+1),w2=fwd(3*d+2);
if (q<3) a=dec8_11e(lo0,lo1,(q==0) ? w0 : (q==1) ? w1 : w2,e4);
else a=dec8_11s(lo0,lo1,w0,w1,w2,e4);
} else {
const uint4 nw=pc[d][r][p][E3 ? 0 : 2];
const unsigned nib=(q==0) ? nw.x : (q==1) ? nw.y : (q==2) ? nw.z : nw.w;
if constexpr (NODEC) a=make_uint4(lo0,lo1,nib,base4);
else a=dec8_13(lo0,lo1,nib,base4);
}
const int s=4*p+q,pp=s>>1;
#pragma unroll
for (int j=0; j<G; ++j) {
uint4 xb;
if constexpr (E3) xb=sxw[((g<EM)?g:(EM-1))*128+u*8+pp*4+t4];
else xb=xv[dx][j][pp];
const unsigned b0=(s&1) ? xb.z : xb.x;
const unsigned b1=(s&1) ? xb.w : xb.y;
"""
 + CU_reuse_shared_31
 + r"""if (d<U) issue(d,d,false);
if constexpr (DXE<D) {
#pragma unroll
for (int d=0; d<DXE; ++d)
if (d<U) issue_x(d,d);
}
if constexpr (E3) {
if constexpr(HIGH) {
if(lane==0) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(e3high_b):"memory");
 asm volatile("fence.proxy.async.shared::cta;":::"memory");
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(e3high_b),"r"(6144):"memory");
#pragma unroll
 for(int q=0;q<4;++q) {
  const unsigned dest=(unsigned)__cvta_generic_to_shared(e3high_wp+q*96);
  const uint4*source=wp+((size_t)blockIdx.x*8*4+warp*4+q)*352+256;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dest),"l"(source),"r"(1536),"r"(e3high_b):"memory");
 }
}
}
asm volatile("griddepcontrol.wait;":::"memory");
if(tid==0)asm volatile("fence.release.gpu; griddepcontrol.launch_dependents;":::"memory");
#pragma unroll
for(int em=0;em<EM;++em) {
const uint4*xsrc=reinterpret_cast<const uint4*>(x+(size_t)em*k+(size_t)slab0*1024)+lane;
uint4*xdst=sx4+warp*128*EM+em*128+lane;
#pragma unroll
for (int i=0; i<4; ++i) xdst[i*32]=__ldg(xsrc+i*32);
}
e3b2=(unsigned)__shfl_sync(0xffffffffu,hv,0)>>25;
const unsigned*st=reinterpret_cast<const unsigned*>(meta)+((unsigned)hv&0xFFFFFu)+lane;
e3a=__ldg(st);
e3b=__ldg(st+32);
__syncwarp();
if constexpr(HIGH) {
asm volatile("{ .reg .pred ready; E3H_WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0; @!ready bra E3H_WAIT; }"::"r"(e3high_b):"memory");
#pragma unroll
for(int h=0;h<3;++h) fw[h]=*(e3high_wp+h*32+lane);
}
}
if constexpr (ESCF) escape_correction();
if constexpr (ESCM&&!E3) escape_prefetch();
constexpr int UMID=((U / PER) / 2)*PER;
if constexpr (UNROLL||UNROLL2) {
auto round_body=[&](const int ub) {
"""
)
 + CU_shared_81
 + CUDA_shared9
 + CU_shared_81
 + (
CU_reuse_shared_51
 + r"""if constexpr (E3) {
#pragma unroll
for(int em=0;em<EM;++em) {
float lo=esc_lo[em],hi=esc_hi[em],lp=esc_lp[em],hp=esc_hp[em];
if constexpr (E3S) {
float v=esc_lo[em],p=esc_lp[em];
v+=__shfl_xor_sync(0xffffffffu,v,1);
p+=__shfl_xor_sync(0xffffffffu,p,1);
lo=v;lp=p;
hi=__shfl_xor_sync(0xffffffffu,v,2);
hp=__shfl_xor_sync(0xffffffffu,p,2);
} else {
lo+=__shfl_xor_sync(0xffffffffu,lo,1);
hi+=__shfl_xor_sync(0xffffffffu,hi,1);
lp+=__shfl_xor_sync(0xffffffffu,lp,1);
hp+=__shfl_xor_sync(0xffffffffu,hp,1);
lo+=__shfl_xor_sync(0xffffffffu,lo,2);
hi+=__shfl_xor_sync(0xffffffffu,hi,2);
lp+=__shfl_xor_sync(0xffffffffu,lp,2);
hp+=__shfl_xor_sync(0xffffffffu,hp,2);
}
acc[0][0][em]=__fadd_rn(__fadd_rn(acc[0][0][em],-lp),lo);
acc[0][0][2+em]=__fadd_rn(__fadd_rn(acc[0][0][2+em],-hp),hi);
}
}
"""
)
 + CU_shared_237
 + r"""#pragma unroll
for(int em=0;em<EM;++em) {
float v=router_acc[em];
#pragma unroll
for(int off=16;off>0;off>>=1)v+=__shfl_down_sync(0xffffffffu,v,off);
if(lane==0)router_part[em][warp]=v;
}
__syncthreads();
if(tid<EM) {
float r=0;
#pragma unroll
for(int w=0;w<NWARP;++w)r+=router_part[tid][w];
router_out[(size_t)tid*256+blockIdx.x]=r;
}
"""
 + CU_shared_133
 + (
r"""template<int EM,int RS,bool HIGH=false>auto kernel() {return rsp_kernel<8,1,1,8,4,128,2,0,RS?3401:1353,0,EM,HIGH>;}
template<int EM,int RS,bool HIGH=false>void run(at::Tensor x,at::Tensor w,at::Tensor meta,at::Tensor out,at::Tensor rw,at::Tensor rx,at::Tensor ro) {
TORCH_CHECK(x.size(0)==EM&&x.size(1)==8192&&out.size(1)==4096,"E3M2 shapes");
auto fn=kernel<EM,RS,HIGH>();
if constexpr(HIGH) {
 static const cudaError_t configured=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,49152);
 TORCH_CHECK(configured==cudaSuccess,cudaGetErrorString(configured));
}
cudaLaunchConfig_t cfg={}; if constexpr(HIGH) cfg.dynamicSmemBytes=49152;
cfg.gridDim=dim3(256);cfg.blockDim=dim3(256);cfg.stream=at::cuda::getCurrentCUDAStream().stream();
""" +
CUDA_TPL_54 +
r"""const cudaError_t e=cudaLaunchKernelEx(&cfg,fn,(const uint4*)w.data_ptr(),(const int*)meta.data_ptr(),
(const __nv_bfloat16*)x.data_ptr(),(__nv_bfloat16*)out.data_ptr(),EM,4096,8192,(const float*)rw.data_ptr(),(const float*)rx.data_ptr(),(float*)ro.data_ptr());
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
}
void e3_launch(int64_t rs,at::Tensor x,at::Tensor w,at::Tensor meta,at::Tensor out,at::Tensor rw,at::Tensor rx,at::Tensor ro) {
TORCH_CHECK(rw.scalar_type()==at::kFloat&&rx.scalar_type()==at::kFloat&&ro.scalar_type()==at::kFloat,"FP32 router stays FP32");
if(rs==3) {codex_e3m2_comp::run<2,1,true>(x,w,meta,out,rw,rx,ro);return;}
if(x.size(0)==1) {if(rs)codex_e3m2_comp::run<1,1>(x,w,meta,out,rw,rx,ro);else codex_e3m2_comp::run<1,0>(x,w,meta,out,rw,rx,ro);}
else {if(rs)codex_e3m2_comp::run<2,1>(x,w,meta,out,rw,rx,ro);else codex_e3m2_comp::run<2,0>(x,w,meta,out,rw,rx,ro);}
}
"""
)
)
)
_CODEX_E3_BUILD={}
def _codex_e3_build():
 try:
  ext=_codex_e3_load_inline(name='codex_e3m2_'+_codex_e3_hashlib.sha256(_CODEX_E3_CUDA.lstrip('\n').encode()).hexdigest()[:12],cpp_sources='void e3_launch(int64_t,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor,at::Tensor);',cuda_sources=_CODEX_E3_CUDA.lstrip('\n'),functions=['e3_launch'],extra_cflags=['-O3','-std=c++20'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','-Xptxas=-v'],verbose=False)
  _CODEX_E3_BUILD['ext']=ext
 except BaseException as exc:
  _CODEX_E3_BUILD['error']=exc
_CODEX_E3_THREAD=_codex_e3_threading.Thread(target=_codex_e3_build,name='codex-e3m2-build',daemon=True)
_CODEX_E3_THREAD.start()
def _codex_e3_run(xb,x32,entry):
 pooled=torch.empty((2,4096),device=xb.device,dtype=torch.bfloat16)
 logits=torch.empty((2,256),device=xb.device,dtype=torch.float32)
 entry['ext'].e3_launch(entry['rs'],xb,entry['image'],entry['meta'],pooled,entry['router'],x32,logits)
 return(pooled,logits)
def _codex_e3_high_check(entry,w):
 entry['high_ok']=False
 if entry['rs']!=1:return
 try:
  hi=dict(entry,rs=3)
  gen=torch.Generator(device=w.device).manual_seed(2026110749)
  for scale in(0.001,1.0,1000.0):
   x=(torch.randn((2,8192),device=w.device,generator=gen)*scale).to(torch.bfloat16)
   rx=torch.randn((2,8192),device=w.device,generator=gen)*scale
   a,b=_codex_e3_run(x,rx,entry)
   c,d=_codex_e3_run(x,rx,hi)
   assert torch.equal(a,c)and torch.equal(b,d)
  x=torch.zeros((2,8192),device=w.device,dtype=torch.bfloat16)
  rx=torch.zeros_like(x,dtype=torch.float32)
  rows=torch.arange(2,device=w.device)
  for k in range(0,8192,2):
   x.zero_();rx.zero_();x[rows,k+rows]=1;rx[rows,k+rows]=1
   a,b=_codex_e3_run(x,rx,hi)
   assert torch.equal(a,w[:,k:k+2].T)and torch.equal(b,entry['router'][:,k:k+2].T)
  entry['high_ok']=True
  print('[codex E3] high-plane bulk enabled for T1 sliding; all columns exact',flush=True)
 except Exception as exc:
  print('[codex E3] keeping original high-plane loads:',str(exc)[:160],flush=True)
def _codex_e3_prepare(state,t_start):
 state.pop('codex_e3m2',None)
 try:
  _CODEX_E3_THREAD.join(max(1.0,285.0-(_codex_e3_time.perf_counter()-t_start)))
  if _CODEX_E3_THREAD.is_alive():
   raise RuntimeError('native build did not complete within preparation budget')
  if 'error' in _CODEX_E3_BUILD:
   raise _CODEX_E3_BUILD['error']
  ext=_CODEX_E3_BUILD['ext']
  w=state['pr'][:4096].contiguous()
  rw=state['router_fp32']
  assert w.shape==(4096,8192)and w.dtype==torch.bfloat16 and w.is_cuda
  assert rw.shape==(256,8192)and rw.dtype==torch.float32 and rw.is_cuda and rw.is_contiguous()
  wf=_r4_repack_rs(w)
  rs=1
  packed=_codex_e3_pack(wf,True)
  if packed is None:
   rs=0
   packed=_codex_e3_pack(wf,False)
  if packed is None:
   raise RuntimeError('both lossless E3 representations refused; keeping existing fused path')
  image,meta=packed
  refbits=wf.view(torch.int16).reshape(-1,64,32,8).int()&65535
  assert torch.equal(_codex_e3_unpack(image,meta,refbits.shape[0]),refbits),'packed weights changed'
  entry={'ext':ext,'rs':rs,'image':image,'meta':meta,'router':rw}
  del wf,refbits
  gen=torch.Generator(device=w.device).manual_seed(202611032)
  worst=0.0
  rworst=0.0
  for scale in(0.001,1.0,1000.0):
   x=(torch.randn((2,8192),device=w.device,generator=gen)*scale).to(torch.bfloat16)
   rx=torch.randn((2,8192),device=w.device,generator=gen)*scale
   po,ro=_codex_e3_run(x,rx,entry)
   po2,ro2=_codex_e3_run(x,rx,entry)
   want=x.float()@w.float().T
   rref=rx@rw.T
   rel=float((po.float()-want).norm()/want.norm())
   rrel=float((ro-rref).norm()/rref.norm())
   assert torch.equal(po,po2)and torch.equal(ro,ro2)and(rel<0.004)and(rrel<1e-05)and bool(torch.isfinite(po).all())and bool(torch.isfinite(ro).all())
   worst=max(worst,rel)
   rworst=max(rworst,rrel)
  x=torch.zeros((2,8192),device=w.device,dtype=torch.bfloat16)
  rx=torch.zeros_like(x,dtype=torch.float32)
  rows=torch.arange(2,device=w.device)
  for k in range(0,8192,2):
   x.zero_()
   rx.zero_()
   x[rows,k+rows]=1
   rx[rows,k+rows]=1
   po,ro=_codex_e3_run(x,rx,entry)
   assert torch.equal(po,w[:,k:k+2].T.contiguous()),('pooler one-hot',k)
   assert torch.equal(ro,rw[:,k:k+2].T.contiguous()),('FP32 router one-hot',k)
  _codex_e3_high_check(entry,w)
  state['codex_e3m2']=entry
  print(f'[codex E3 M2] live: rs={rs}, weight bytes={image.numel() + 4 * meta.numel()}, exact pack and 8192 native one-hot columns; BF16 pooler rel={worst:.3e}, FP32 router rel={rworst:.3e}; prepare elapsed={_codex_e3_time.perf_counter() - t_start:.1f}s',flush=True)
 except Exception as exc:
  state.pop('codex_e3m2',None)
  print(f'[codex E3 M2] keeping existing fused path: {type(exc).__name__}: {str(exc)[:200]}',flush=True)
_codex_e3_parent_prepare=prepare
def prepare(weights):
 t_start=_codex_e3_time.perf_counter()
 state=_codex_e3_parent_prepare(weights)
 _codex_e3_prepare(state,t_start)
 return state
_codex_e3_parent_frt=_gle_frt
def _gle_frt(xb,x32,state):
 entry=state.get('codex_e3m2')
 if entry is not None and xb.shape==(2,8192)and(x32.shape==(2,8192))and(xb.dtype==torch.bfloat16)and(x32.dtype==torch.float32)and xb.is_contiguous()and x32.is_contiguous():
  return _codex_e3_run(xb,x32,entry)
 return _codex_e3_parent_frt(xb,x32,state)
import torch
_CODEX_CG_EXP=128
_CODEX_CG_WIN=8
_CODEX_CG_ED=200
_CODEX_CG_B4=16843009
def _codex_cg_window(e71):
 hist=torch.bincount(e71.flatten(),minlength=_CODEX_CG_EXP)
 win=torch.stack([hist[b:b+_CODEX_CG_WIN].sum()for b in range(_CODEX_CG_EXP-_CODEX_CG_WIN+1)])
 base=int(win.argmax())
 return(base,(e71-base).clamp(0,_CODEX_CG_WIN-1))
def _codex_cg_escapes(e71,base):
 return(e71<base)|(e71>base+_CODEX_CG_WIN-1)
def _codex_cg_pack(w,rows_per_cta):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 hi,low=(bits>>8,bits&255)
 e71,sign=(hi&127,hi>>7)
 base,o=_codex_cg_window(e71)
 code=(sign<<3|o).to(torch.uint8)
 esc=_codex_cg_escapes(e71,base)
 if int(esc.sum())>n*k//_CODEX_CG_ED:
  return None
 g=code.view(n,k//8,8)
 C=(g[:,:,0:4]|g[:,:,4:8]<<4).reshape(n,k//2).contiguous()
 L=low.to(torch.uint8).contiguous()
 rows,cols=esc.nonzero(as_tuple=True)
 dec=((sign[rows,cols]<<7|base+o[rows,cols])<<8|low[rows,cols]).to(torch.int16).view(torch.bfloat16).float()
 wtrue=w[rows,cols].float()
 delta=(wtrue-dec).contiguous()
 if not bool((dec+delta==wtrue).all()):
  return None
 ncta=n//rows_per_cta
 cta=rows//rows_per_cta
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max())+1 if rows.numel()else 1
 start=torch.cumsum(counts,0)-counts
 pos=torch.arange(rows.numel(),device=w.device)-start[cta]+1
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=w.device)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,pos,0]=(rows-cta*rows_per_cta<<16|cols).to(torch.int32)
 tab[cta,pos,1]=bits[rows,cols].to(torch.int32)
 return{'L':L,'C':C,'tab':tab.contiguous(),'pmax':pmax,'base4':base*_CODEX_CG_B4}
_CODEX_CG_SRC=(
r"""#include <torch/extension.h>
#include<ATen/cuda/CUDAContext.h>
#include<c10/cuda/CUDAException.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
__device__ __forceinline__ float esc_delta(uint32_t t,uint32_t bq) {
const uint32_t hi=(t>>8)&0xFFu,e71=hi&0x7Fu;
const uint32_t dhi=(hi&0x80u)|(e71<bq ? bq : bq+7u);
return __uint_as_float(t<<16)-__uint_as_float(((dhi<<8)|(t&0xFFu))<<16);
}
__device__ __forceinline__ uint32_t cg_hib(uint32_t c,uint32_t base4) {
return ((c&0x07070707u)+base4)|((c<<4)&0x80808080u);
}
template<int ROWS,int NTH,int K,bool DEFER>
__global__ void __launch_bounds__(NTH+32) cgemv_kernel(const uint8_t*__restrict__ L,const uint8_t*__restrict__ C,
const __nv_bfloat16*__restrict__ x,const int2*__restrict__ etab,int pmax,
__nv_bfloat16*__restrict__ out,uint32_t base4) {
constexpr int PER=K / (16*NTH);
constexpr int NWARP=NTH / 32;
static_assert(PER>=1,"cgemv: K >= 16 NTH");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int r0=blockIdx.x*ROWS;
if constexpr(!DEFER){cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();}
__shared__ float red[ROWS][NWARP+1];
if (warp==NWARP) {
const int2*tb=etab+(size_t)blockIdx.x*pmax;
int2 mine=make_int2(0,0);
if (lane<pmax) mine=__ldg(&tb[lane]);
const int cnt=__shfl_sync(0xffffffffu,mine.x,0);
float ec[ROWS];
#pragma unroll
for (int r=0; r<ROWS; ++r) ec[r]=0.f;
if constexpr(DEFER){cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();}
for (int i0=0; i0<=cnt; i0+=32) {
const int i=i0+lane;
int2 en=mine;
if (i0>0) en=(i<=cnt) ? __ldg(&tb[i]) : make_int2(0,0);
if (i>=1&&i<=cnt) {
const float c=__bfloat162float(x[en.x&0xFFFF])*esc_delta((uint32_t)en.y,base4&0xFFu);
const int rl=en.x>>16;
#pragma unroll
for (int r=0; r<ROWS; ++r) ec[r]+=(rl==r) ? c : 0.f;
}
}
#pragma unroll
for (int r=0; r<ROWS; ++r) {
float v=ec[r];
""" +
CUDA_TPL_105 +
r"""if (lane==0) red[r][NWARP]=v;
}
__syncthreads();
return;
}
uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
for (int r=0; r<ROWS; ++r)
#pragma unroll
for (int j=0; j<PER; ++j) {
const size_t e0=(size_t)(r0+r)*K+(size_t)j*16*NTH+16*tid;
lw[r][j]=__ldg(reinterpret_cast<const uint4*>(L+e0));
cw[r][j]=__ldg(reinterpret_cast<const uint2*>(C+e0 / 2));
}
if constexpr(DEFER){cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();}
#pragma unroll
for (int j=0; j<PER; ++j) {
const __nv_bfloat16*xp=x+j*16*NTH+16*tid;
xv[j][0]=__ldg(reinterpret_cast<const uint4*>(xp));
xv[j][1]=__ldg(reinterpret_cast<const uint4*>(xp+8));
}
float acc[ROWS];
#pragma unroll
for (int r=0; r<ROWS; ++r) acc[r]=0.f;
#pragma unroll
for (int j=0; j<PER; ++j) {
float xf[16];
#pragma unroll
for (int h=0; h<2; ++h) {
const uint32_t*xw=reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
for (int e=0; e<4; ++e) { xf[8*h+2*e]=__uint_as_float(xw[e]<<16); xf[8*h+2*e+1]=__uint_as_float(xw[e]&0xFFFF0000u); }
}
#pragma unroll
for (int r=0; r<ROWS; ++r) {
const uint32_t lws[4]={lw[r][j].x,lw[r][j].y,lw[r][j].z,lw[r][j].w};
const uint32_t cws[2]={cw[r][j].x,cw[r][j].y};
float v=acc[r];
#pragma unroll
for (int g=0; g<2; ++g) {
const uint32_t ha=cg_hib(cws[g]&0x0F0F0F0Fu,base4);
const uint32_t hb=cg_hib((cws[g]>>4)&0x0F0F0F0Fu,base4);
const uint32_t la=lws[2*g],lb=lws[2*g+1];
const uint32_t p01=__byte_perm(la,ha,0x5140),p23=__byte_perm(la,ha,0x7362);
const uint32_t p45=__byte_perm(lb,hb,0x5140),p67=__byte_perm(lb,hb,0x7362);
const float*xg=xf+8*g;
v=fmaf(__uint_as_float(p01<<16),xg[0],v); v=fmaf(__uint_as_float(p01&0xFFFF0000u),xg[1],v);
v=fmaf(__uint_as_float(p23<<16),xg[2],v); v=fmaf(__uint_as_float(p23&0xFFFF0000u),xg[3],v);
v=fmaf(__uint_as_float(p45<<16),xg[4],v); v=fmaf(__uint_as_float(p45&0xFFFF0000u),xg[5],v);
v=fmaf(__uint_as_float(p67<<16),xg[6],v); v=fmaf(__uint_as_float(p67&0xFFFF0000u),xg[7],v);
}
acc[r]=v;
}
}
#pragma unroll
for (int r=0; r<ROWS; ++r) {
float v=acc[r];
""" +
CUDA_TPL_105 +
r"""if (lane==0) red[r][warp]=v;
}
__syncthreads();
if (tid<ROWS) {
float v=0.f;
#pragma unroll
for (int q=0; q<=NWARP; ++q) v+=red[tid][q];
out[r0+tid]=__float2bfloat16_rn(v);
}
}
void run(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,int64_t pmax,at::Tensor out,int64_t base4,bool defer){
TORCH_CHECK(x.size(0)==1&&((x.size(1)==8192&&out.size(1)==2304)||(x.size(1)==4096&&out.size(1)==1024)),"cg shape");
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(1152);cfg.blockDim=dim3(544);cfg.stream=at::cuda::getCurrentCUDAStream();
""" +
CUDA_TPL_54 +
r"""auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();
auto xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
auto tp=reinterpret_cast<const int2*>(tab.data_ptr<int>());
auto op=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if(x.size(1)==4096){
cfg.gridDim=dim3(512);cfg.blockDim=dim3(160);
if(defer) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,cgemv_kernel<2,128,4096,true>,lp,cp,xp,tp,(int)pmax,op,(uint32_t)base4));
else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,cgemv_kernel<2,128,4096,false>,lp,cp,xp,tp,(int)pmax,op,(uint32_t)base4));
C10_CUDA_KERNEL_LAUNCH_CHECK();return;
}
if(defer) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,cgemv_kernel<2,512,8192,true>,lp,cp,xp,tp,(int)pmax,op,(uint32_t)base4));
else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,cgemv_kernel<2,512,8192,false>,lp,cp,xp,tp,(int)pmax,op,(uint32_t)base4));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
)
_CODEX_CG_BUILD={}
def _codex_cg_build():
 try:
  from torch.utils.cpp_extension import load_inline
  _CODEX_CG_BUILD['ext']=load_inline(name='codex_decode_cg_'+__import__('hashlib').sha256(_CODEX_CG_SRC.encode()).hexdigest()[:12],cpp_sources='void run(at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t,at::Tensor,int64_t,bool);',cuda_sources=_CODEX_CG_SRC,functions=['run'],with_cuda=True,verbose=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-Xptxas','-v'])
 except Exception as exc:
  _CODEX_CG_BUILD['error']=str(exc)
_CODEX_CG_THREAD=threading.Thread(target=_codex_cg_build,daemon=True)
_CODEX_CG_THREAD.start()
_codex_cg_previous_prepare=prepare
def prepare(weights):
 start=_rq_time.time()
 state=_codex_cg_previous_prepare(weights)
 _CODEX_CG_THREAD.join(max(0.0,280.0-(_rq_time.time()-start)))
 if 'ext' not in _CODEX_CG_BUILD:
  return state
 try:
  w=state['qkv']
  p=_codex_cg_pack(w,2)
  if p is None:
   return state
  c=p['C'].view(2304,1024,4).int()
  code=torch.cat((c&15,c>>4),2).reshape(2304,8192)
  bits=((code&8)<<4|(p['base4']&255)+(code&7))<<8|p['L'].int()
  tab=p['tab']
  nc,pm=tab.shape[:2]
  pos=torch.arange(pm,device=w.device)[None,:]
  live=(pos>0)&(pos<=tab[:,0,0,None])
  e=tab[live]
  ct=torch.arange(nc,device=w.device)[:,None].expand(nc,pm)[live]
  bits[ct*2+(e[:,0]>>16),e[:,0]&65535]=e[:,1]
  assert torch.equal(bits,w.view(torch.int16).int()&65535)
  p['ext']=_CODEX_CG_BUILD['ext']
  state['codex_cg_qkv']=p
  print('[codex CG] T1 sliding QKV ready; exact packed weights',flush=True)
 except Exception as exc:
  print('[codex CG] original QKV retained:',str(exc)[:200],flush=True)
 return state
_codex_cg_previous_kernel=kernel_fn
def kernel_fn(data,state):
 cfg=data['config']
 p=state.get('codex_cg_qkv')
 if p is not None and cfg['tokens']==1 and(cfg['q_len']==1)and(cfg['window']>0)and state['att_ok']and _supported7(cfg)and _att_fits7(data,cfg):
  x=data['attn_input']
  _glue_bind_context(x)
  qkv=torch.empty((1,2304),device=x.device,dtype=torch.bfloat16)
  p['ext'].run(p['L'],p['C'],x,p['tab'],p['pmax'],qkv,p['base4'],False)
  try:
   o_in=_decode_attention7(data,state,qkv)
  except RuntimeError:
   return _kernel_fn_fa3(data,state)
  return _after_attention(data,state,o_in,None,1)
 return _codex_cg_previous_kernel(data,state)
import hashlib as _r7_hashlib
import sys as _r7_sys
import tempfile as _r7_tempfile
import threading as _r7_threading
import time as _r7_time
from torch.utils.cpp_extension import load_inline as _r7_torch_load_inline
_R7_D_EXPERT=4096
_R7_TOP_K=8
_R7_LOCAL_EXPERTS=32
_R7_N_EXPERTS=256
_R7_MOE_STEP_BYTES=576
_R7_MOE_MAX_GROUPS=32
_R7_MOE_MAX_PAIRS=512
_R7_MOE_SELF_ROUTE_MAX_IDS=1024
_R7_POST_NORM_EPS=1e-08
_R7_ATTN_PDL=True
_R7_PORT_GW_ONE_GROUP=192
_R7_PORT_GW_ONE_GROUP_MAX_TOKENS=40
_R7_PORT_LC_MAX_IDS=504
R7_ROUTE_ACTIVE_ROWS=(
r"""}
template<int T,int ROWS>
__device__ __forceinline__ void route_cta_rows(const int*__restrict__ ids,int numel,int local_start,int local_count,
Routing&rt) {
constexpr int W=T / 32,R=ROWS*32 / T;
static_assert(R*W==ROWS,"route_cta: (round, warp) slots");
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
for (int i=tid; i<ROWS*32; i+=T) (&rt.pref[0][0])[i]=0;
"""
 + CU_reuse_shared_19
 + r"""for (int jw=0; jw<ROWS; ++jw) { const int c=rt.pref[jw][tid]; rt.pref[jw][tid]=acc; acc+=c; }
"""
 + CU_reuse_shared_18
 + r"""}
__syncthreads();
}
template<int T>
__device__ __forceinline__ void route_cta(const int*__restrict__ ids,int numel,int local_start,int local_count,Routing&rt) {
if (numel==256) route_cta_rows<T,8>(ids,numel,local_start,local_count,rt);
else route_cta_rows<T,32>(ids,numel,local_start,local_count,rt);
"""
 + CU_reuse_route_cta2_3
)
_r7_PORT_CUDA=CU_scalar_type_57 + r"""#ifndef TORCH_CHECK
""" + CU_shared_234 + r"""#endif
#define OKC_MAX_LOCAL 256
#define OKC_THREADS 256
#define OKC_PER_THREAD 8
#define OKC_MAX_GROUPS 32
#define OKC_MAX_PAIRS 512
""" + CU_shared_170 + CU_shared_247 + CU_mma_bf16_16816_98 + (
r"""// 8 nibbles of one lane's word -> the 4 bf16x2 A registers of mma.m16n8k16, scaled.
// FW5 (the five-piece funnel-window word; prepare's repack): pair (n0,n1) sits at bf16 positions {15 | 8:6} / {31 | 24:22},
__device__ __forceinline__ void dequant_word(uint32_t w,uint32_t wn,uint32_t sg,uint32_t sg8,uint32_t*a) {
const uint32_t M=0x81C081C0u;
uint32_t p0=w&M;
uint32_t p1=(w<<4)&M;
uint32_t p2=((w<<6) ^ (w>>2))&M;
uint32_t p3=__funnelshift_r(w,wn,6)&M;
a[0]=bf16x2_mul(p0,sg);
""" +
CUDA_TPL_01 +
r"""return v;
}
__device__ __forceinline__ void gate_wait_bounded(const int*p,unsigned tgt,int gate) {
unsigned left=kGateMaxPolls;
#pragma unroll 1
while (ld_acquire_gpu(p)<tgt&&--left!=0u) __nanosleep(128);
if (left==0u) { pdl_wait(); atomicAdd(g_okc_gate_fb+gate,1); }
}
__device__ __forceinline__ void compute_step_b(const uint4&w,uint32_t b,uint32_t b8,const XStep&xs,float*acc) {
const uint32_t ww[4]={w.x,w.y,w.z,w.w};
"""
) + CU_shared_205 + r"""dequant_word(ww[j],ww[(j+1)&3],sg,sg8,a);
""" + CU_smem_u32_11 + ((
r"""struct SUnit {
const uint8_t*sp0;
const uint8_t*sp1;
const uint16_t*xg;
int id,gi,j,e,N;
unsigned gate;
bool valid,k2u;
};
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
""" +
CUDA_TPL_43 +
r"""}
__device__ __forceinline__ uint32_t lds8(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
return v;
}
__device__ __forceinline__ void cp_async4(uint32_t dst,const void*src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst),"l"(src) : "memory");
}
// registers (warp w of the warpgroup = rows 16 w .. 16 w + 15 of the 64-row tile, the mma.m16n8k16 A layout per warp),
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
uint64_t d=(uint64_t)((saddr&0x3FFFFu)>>4);
d |= (uint64_t)1<<16;
d |= (uint64_t)64<<32;
d |= (uint64_t)1<<62;
return d;
}
template<int kNB>
__device__ __forceinline__ void fence_acc(float (&acc)[kNB][4]) {
#pragma unroll
for (int nb=0; nb<kNB; ++nb)
#pragma unroll
for (int r=0; r<4; ++r) asm volatile("" : "+f"(acc[nb][r])::"memory");
}
"""
) + CUDA_common0) + CU_shared_69 + CU_rt_publish_114 + R7_ROUTE_ACTIVE_ROWS + r"""__device__ __forceinline__ float silu_f32(float v) { return __fdividef(v,1.0f+__expf(-v)); }
template<int kSteps,int kNS,int kR,int kPS,bool kCoh>
__device__ __forceinline__ void stream_unit(WRing<kNS,kR,kPS>&rg,const SUnit&cur,const SUnit&nxt,
""" + CU_shared_240 + r"""const int g=lane>>2,t=lane&3;
""" + CU_shared_310 + CU_shared_99 + (
r"""const uint8_t*q0; const uint8_t*q1; bool ok;
if (p<kPieces) { q0=cur.sp0+p*(kPS*kStepBytes); q1=cur.sp1+p*(kPS*kStepBytes); ok=true; }
else { q0=nxt.sp0+(p-kPieces)*(kPS*kStepBytes); q1=nxt.sp1+(p-kPieces)*(kPS*kStepBytes); ok=nxt.valid; }
if (true) { if (lane==0&&ok) rg.issue(s,q0,q1); }
else { if (ok) rg.issue_cp(s,q0,q1,lane); }
rg.advance();
}
if (i+2<kSteps) load_x<kCoh>(xb[i&1],cur.xg+(i+2)*64,t);
}
}
#define OKC_LC_K1_CLAIM 16
#define OKC_LC_K1_PUB 6
#define OKC_LC_K2_CLAIM 2
#define OKC_LC_K2_PUB 5
template<int kSteps,int kNS,int kR,int kPS,bool kCoh,int kClaim,int kPub,class NW>
__device__ __forceinline__ void stream_unit_lc(WRing<kNS,kR,kPS>&rg,const SUnit&cur,NW&&nxt_w,
float*acc0,float*acc1,int lane,int tid,int*unit_ctr,long long*s_nx,int kk) {
""" +
CUDA_TPL_13 +
r"""static_assert(kClaim>=0&&kPub>=1&&kClaim+kPub<=(kPieces-kR)*kPS+kPS-2,"the claim must publish before the first cross-unit refill");
const int g=lane>>2,t=lane&3;
XStep xb[2];
load_x<kCoh>(xb[0],cur.xg,t);
load_x<kCoh>(xb[1],cur.xg+64,t);
unsigned pend=0u;
#pragma unroll
for (int i=0; i<kSteps; ++i) {
if (i==kClaim) { if (tid==0) asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(pend) : "l"(unit_ctr) : "memory"); }
if (i==kClaim+kPub) { if (tid==0)*reinterpret_cast<volatile long long*>(s_nx)=((long long)(kk+1)<<32)|(long long)pend; }
"""
) + CU_shared_99 + CU_shared_216 + r"""rg.advance();
}
if (i+2<kSteps) load_x<kCoh>(xb[i&1],cur.xg+(i+2)*64,t);
}
}
template<bool kK1,int kPairs,bool kFused,bool kR2=false,bool kLate=false>
__global__ void __launch_bounds__(kThreads,(kPairs==1) ? 3 : 3)
okc_moe_small_kernel(const uint8_t*__restrict__ wbase,const float*__restrict__ gs_eff,
""" + (
CUDA_TPL_09 +
r"""int*__restrict__ unit_ctr,int wait_entry_arg,int self_route_arg,
const int*__restrict__ topk_ids,int numel,const int*__restrict__ local_start_p,int local_count_arg,
const uint8_t*__restrict__ wbase2,const float*__restrict__ gs_eff2,void*__restrict__ out2,
"""
) + r"""int*__restrict__ exp_ctr,int fused_flag) {
constexpr bool fused=kFused;
constexpr int self_route=1,local_count=32,wait_entry=kK1 ? 0 : 2;
(void)self_route_arg;(void)local_count_arg;(void)wait_entry_arg;
(void)fused_flag;
static_assert(!kLate||(kPairs==1&&!kFused),"sk1t lc: the late claim serves the non-fused kPairs-1 kernels");
constexpr int kClaimStep=kLate ? (kK1 ? OKC_LC_K1_CLAIM : OKC_LC_K2_CLAIM) : 0;
constexpr int kClaimPub=kLate ? (kK1 ? OKC_LC_K1_PUB : OKC_LC_K2_PUB) : 1;
constexpr int kR=(kPairs==1) ? 2 : 2;
""" + CU_shared_191 + r"""__shared__ int s_ustart[OKC_MAX_GROUPS+1];
""" + CU_shared_314 + (
r"""__shared__ int s_unit[2];
__shared__ long long s_nx;
using RT=typename std::conditional<kR2,RoutingB,Routing>::type;
__shared__ RT rt;
constexpr int kUnitsPerGroup=(kPairs==1) ? 128 : (kK1 ? 256 : 128);
constexpr int kUnitsPerGroup2=128;
constexpr int kSlabsPerExpert=kK1 ? 512 : 256;
constexpr int kSteps=(kPairs==2) ? 8 : (kK1 ? 32 : 16);
constexpr int kSteps2=(kPairs==1) ? 16 : 8;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int g=lane>>2;
""" +
CUDA_TPL_109 +
r"""pdl_trigger();
if (wait_entry!=2||!kR2) {
if constexpr (kR2) {
if (self_route) route_cta2<kThreads>(topk_ids,numel,local_start,local_count,rt);
} else {
if (self_route) route_cta<kThreads>(topk_ids,numel,local_start,local_count,rt);
}
if constexpr (kK1&&!kFused&&kR2) {
if (self_route&&blockIdx.x==0) rt_publish<kThreads>(rt,g_rt_tables[2+(kR2 ? 1 : 0)]);
}
}
if (wait_entry==2) {
if (tid==0) { gate_wait_bounded(unit_ctr+4,(unsigned)gridDim.x,1); }
__syncthreads();
if constexpr (kR2) {
if (self_route) {
rt_fetch<kThreads>(rt,g_rt_tables[2+(kR2 ? 1 : 0)]);
__syncthreads();
}
}
} else if (wait_entry) {
pdl_wait();
}
int n_groups;
if (self_route) {
n_groups=rt.ng;
} else {
n_groups=__ldg(n_groups_ptr);
}
if (warp==0) {
const int c=(lane<n_groups) ? (self_route ? rt.gcnt[lane] : __ldg(grp_count+lane)) : 0;
""" +
CUDA_TPL_53 +
r"""if (lane<n_groups) {
if constexpr (kFused) s_ustart[lane]=before*kUnitsPerGroup;
else if (mine) s_ustart[before]=lane;
s_ustart2[lane]=before*kUnitsPerGroup2;
s_off[lane]=c-r;
s_cnt[lane]=r;
}
if (lane==0) {
s_ustart[n_groups]=__popc(bal)*kUnitsPerGroup;
s_ustart2[n_groups]=__popc(bal)*kUnitsPerGroup2;
s_unit[0]=atomicAdd(unit_ctr,1);
if constexpr (kLate) s_nx=0;
}
}
WRing<kNS,kR,kPS>rg;
"""
) + CU_shared_264 + r"""for (int r=0; r<kR; ++r) mbar_init(rg.bar+r*8,true ? 1u : 32u);
fence_barrier_init();
}
__syncthreads();
const int n1=s_ustart[n_groups];
const int n_units=fused ? n1+s_ustart2[n_groups] : n1;
const int u0=s_unit[0];
if constexpr (!kLate) { if (tid==0&&u0<n_units) s_unit[1]=atomicAdd(unit_ctr,1); }
auto pair_row=[&](int gi,int N,int n) {
if constexpr (kR2) {
return self_route ? (int)rt.pairs[rt.gstart[gi]+s_off[gi]+min(n,N-1)]
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+s_off[gi]+min(n,N-1));
} else {
return self_route ? (int)rt.pairs[gi*kRoutePairs+s_off[gi]+min(n,N-1)]
: __ldg(grp_pairs+gi*OKC_MAX_PAIRS+s_off[gi]+min(n,N-1));
}
};
auto decode=[&](int u,SUnit&U,int hgi,bool hk2) {
U.id=u;
U.valid=(u<n_units);
if (!U.valid) return;
U.k2u=fused&&(u>=n1);
const int uu=U.k2u ? u-n1 : u;
int gi;
if constexpr (!kFused) {
static_assert((kUnitsPerGroup&(kUnitsPerGroup-1))==0,"compact small map requires a power-of-two unit count per group");
gi=s_ustart[uu / kUnitsPerGroup];
U.j=uu % kUnitsPerGroup;
} else {
const int*ust=U.k2u ? s_ustart2 : s_ustart;
gi=(U.k2u==hk2) ? hgi : 0;
while (gi+1<n_groups&&ust[gi+1]<=uu) ++gi;
U.j=uu-ust[gi];
}
U.gi=gi;
U.e=self_route ? rt.gexp[gi] : __ldg(grp_expert+gi);
U.N=s_cnt[gi];
U.gate=0u;
if (U.k2u&&tid==0) U.gate=ld_acquire_gpu(exp_ctr+U.e);
const int pr=pair_row(gi,U.N,g);
const uint16_t*xrow=U.k2u ? reinterpret_cast<const uint16_t*>(out)+(size_t)pr*kKDim
: xin+(size_t)(kK1 ? (pr>>3) : pr)*kKDim;
const uint8_t*ebase=U.k2u ? wbase2+(size_t)U.e*256*kSlabBytes : wbase+(size_t)U.e*kSlabsPerExpert*kSlabBytes;
if constexpr (kPairs==1) {
int slab,q,steps;
const int wq=warp&3;
if (U.k2u) { slab=2*U.j+(warp>>2); q=wq; steps=kSteps2; }
else if (kK1) { slab=((warp<4) ? 0 : 256)+2*U.j+(wq>>1); q=wq&1; steps=kSteps; }
else { slab=2*U.j+(warp>>2); q=wq; steps=kSteps; }
U.sp0=ebase+(size_t)slab*kSlabBytes+(size_t)q*steps*kStepBytes;
U.sp1=U.sp0;
U.xg=xrow+q*steps*64;
} else {
const int q=warp;
int slab0,slab1;
if (U.k2u) { slab0=2*U.j; slab1=2*U.j+1; }
else { slab0=kK1 ? U.j : 2*U.j; slab1=kK1 ? 256+U.j : 2*U.j+1; }
U.sp0=ebase+(size_t)slab0*kSlabBytes+(size_t)q*kSteps*kStepBytes;
U.sp1=ebase+(size_t)slab1*kSlabBytes+(size_t)q*kSteps*kStepBytes;
U.xg=xrow+q*kSteps*64;
}
};
SUnit cur,nxt;
decode(u0,cur,0,false);
__syncthreads();
if (!cur.valid) {
if (u0==n_units+(int)gridDim.x-1) {
*unit_ctr=0;
if constexpr (!kK1&&!kFused) unit_ctr[4]=0;
}
if constexpr (kK1&&!kFused) { if (tid==0) { __threadfence(); atomicAdd(unit_ctr+5,1); } }
pdl_wait();
return;
}
if constexpr (!kLate) decode(s_unit[1],nxt,cur.gi,cur.k2u);
int kk=0;
auto nxt_w=[&](const uint8_t*&q0,const uint8_t*&q1) -> bool {
if constexpr (kPairs==1) {
long long v;
unsigned left=1u<<22;
for (;;) { v=*reinterpret_cast<volatile long long*>(&s_nx); if ((int)(v>>32)==kk+1||--left==0u) break; __nanosleep(32); }
const int id=(int)(v&0xffffffffLL);
if (id>=n_units) return false;
const int gi2=s_ustart[id / kUnitsPerGroup];
const int j2=id % kUnitsPerGroup;
const int e2=self_route ? (int)rt.gexp[gi2] : __ldg(grp_expert+gi2);
const uint8_t*eb=wbase+(size_t)e2*kSlabsPerExpert*kSlabBytes;
const int wq=warp&3;
const int slab=kK1 ? (((warp<4) ? 0 : 256)+2*j2+(wq>>1)) : (2*j2+(warp>>2));
const int qq=kK1 ? (wq&1) : wq;
q0=eb+(size_t)slab*kSlabBytes+(size_t)qq*kSteps*kStepBytes;
q1=q0;
return true;
} else {
q0=nullptr; q1=nullptr;
return false;
}
};
(void)nxt_w;
if (true) {
if (lane==0) {
#pragma unroll
for (int k=0; k<kR; ++k) rg.issue((uint32_t)k,cur.sp0+k*(kPS*kStepBytes),cur.sp1+k*(kPS*kStepBytes));
}
} else {
#pragma unroll
for (int k=0; k<kR; ++k) rg.issue_cp((uint32_t)k,cur.sp0+k*(kPS*kStepBytes),cur.sp1+k*(kPS*kStepBytes),lane);
}
int slot=0;
for (;;) {
if (cur.k2u) {
if (tid==0) {
unsigned v=cur.gate;
while (v<(unsigned)kUnitsPerGroup) { __nanosleep(128); v=ld_acquire_gpu(exp_ctr+cur.e); }
}
__syncthreads();
}
float acc0[4]={0.f,0.f,0.f,0.f},acc1[4]={0.f,0.f,0.f,0.f};
if constexpr (kLate) stream_unit_lc<kSteps,kNS,kR,kPS,false,kClaimStep,kClaimPub>(rg,cur,nxt_w,acc0,acc1,lane,tid,unit_ctr,&s_nx,kk);
else if (fused&&cur.k2u) stream_unit<kSteps2,kNS,kR,kPS,true>(rg,cur,nxt,acc0,acc1,lane);
else stream_unit<kSteps,kNS,kR,kPS,false>(rg,cur,nxt,acc0,acc1,lane);
""" + CU_shared_206 + r"""__syncthreads();
if constexpr (!kLate) { if (tid==0&&nxt.valid) s_unit[slot]=atomicAdd(unit_ctr,1); }
const int e=cur.e,j=cur.j,N=cur.N,gi=cur.gi;
const bool k2u=cur.k2u;
const float gse=__ldg((k2u ? gs_eff2 : gs_eff)+e);
void*__restrict__ outu=k2u ? out2 : out;
if (kK1&&!k2u) {
""" + CU_shared_150 + r"""reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(gi,N,n)*kKDim+j*32+c]=__float2bfloat16(v);
""" + CU_shared_80 + r"""if (n<N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(gi,N,n)*kKDim+j*32+c]=__float2bfloat16(y*gse);
""" + CU_shared_251 + r"""if (n<N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(gi,N,n)*kKDim+j*32+r]=__float2bfloat16(y*gse);
}
}
__syncthreads();
if constexpr (fused) {
if (!k2u) { if (tid==0) { __threadfence(); atomicAdd(exp_ctr+e,1); } }
else if (tid==0&&atomicAdd(exp_ctr+e,1)==kUnitsPerGroup+kUnitsPerGroup2-1) exp_ctr[e]=0;
}
if constexpr (kLate) {
const int nn=(int)(s_nx&0xffffffffLL);
++kk;
if (nn>=n_units) {
if (nn==n_units+(int)gridDim.x-1) {
*unit_ctr=0;
if constexpr (!kK1&&!kFused) unit_ctr[4]=0;
}
break;
}
decode(nn,cur,cur.gi,false);
} else {
if (!nxt.valid) {
if (nxt.id==n_units+(int)gridDim.x-1) {
*unit_ctr=0;
if constexpr (!kK1&&!kFused) unit_ctr[4]=0;
}
break;
}
const int nn=s_unit[slot];
cur=nxt;
decode(nn,nxt,cur.gi,cur.k2u);
slot ^= 1;
}
}
if constexpr (kK1&&!kFused) {
if (tid==0) { __threadfence(); atomicAdd(unit_ctr+5,1); }
}
pdl_wait();
}
template<bool kK1,int kPairs,bool kFused,bool kR2=false,bool kLate=false>
void launch_small(const okc::Tensor&w,const okc::Tensor&gs_eff,const okc::Tensor&xin,okc::Tensor&out,
""" + CU_shared_268 + r"""int self_route,const okc::Tensor&topk_ids,const okc::Tensor&local_start,int local_count,
const okc::Tensor&w2,const okc::Tensor&gs2,okc::Tensor&out2,const okc::Tensor&ectr,int fused) {
auto stream=okc::current_stream();
constexpr int kR=(kPairs==1) ? 2 : 2;
constexpr int kSmem=(kThreads / 32)*kR*kPairs*((kPairs==1) ? 4 : 2)*kStepBytes;
static bool attr_set=false;
if (!attr_set) {
auto e=cudaFuncSetAttribute(okc_moe_small_kernel<kK1,kPairs,kFused,kR2,kLate>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmem);
TORCH_CHECK(e==cudaSuccess,"okc_moe_small smem attribute: ",cudaGetErrorString(e));
attr_set=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);
cfg.blockDim=dim3(kThreads);
""" + CU_shared_221 + r"""auto err=cudaLaunchKernelEx(&cfg,okc_moe_small_kernel<kK1,kPairs,kFused,kR2,kLate>,
""" + CU_shared_266 + r"""grp_pairs.data_ptr<int>(),n_groups.data_ptr<int>(),ctr.data_ptr<int>()+(kK1 ? 0 : 1),wait_entry,
self_route,topk_ids.data_ptr<int>(),(int)topk_ids.numel(),local_start.data_ptr<int>(),local_count,
(const uint8_t*)w2.data_ptr(),gs2.data_ptr<float>(),(void*)out2.data_ptr(),ectr.data_ptr<int>(),fused);
TORCH_CHECK(err==cudaSuccess,"okc_moe_small launch failed: ",cudaGetErrorString(err));
}
constexpr int kXStages=8;
constexpr int kXStepBytes=kWideN*128;
constexpr int kBatch=2;
constexpr int kLook=kXStages / kBatch-1;
constexpr int kW2Threads=256;
template<bool B>struct W2Last { static constexpr bool value=B; };
constexpr int kW2XStages=8;
constexpr int kW2Look=2;
constexpr int kW2WSlot=kW2Threads / 32*kStepBytes;
constexpr int kW2WRing=8*kW2WSlot;
constexpr int kW2Ahead=0;
constexpr int kW2Wait=2;
constexpr int kW2Ring=kW2XStages*kXStepBytes;
constexpr int kW2Pad=1024;
constexpr int kW2KParts=2;
constexpr int kW2KSlots=3072;
__device__ int g_w2k_arr[kW2KSlots];
__device__ float g_w2k_ws[(size_t)kW2KSlots*kW2KParts*16*kW2Threads];
// same words land in the same smem positions, so the wgmma reads, the fp32 order and every rounding point are unchanged.  Those rows
__device__ __forceinline__ int xperm64(int e) {
const int w=e>>1;
return 2*(4*(w&7)+2*(w>>4)+((w>>3)&1))+(e&1);
}
__device__ __forceinline__ void cp_async16_ca(uint32_t dst,const void*src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),"l"(src) : "memory");
}
template<int kNB,bool kK1,bool kXP=false,int kParts=1>
__device__ __forceinline__ void wide2_unit(const uint8_t*__restrict__ sp,const uint16_t*__restrict__ xb,uint32_t xs_base,uint32_t ws_base,
int lane,int g,int t,int warp,int wg,int cw,float*red,float gse,
void*__restrict__ out,const int*s_pairs,int N,int j,
float*__restrict__ ws=nullptr,int*__restrict__ arr=nullptr,int slot=0,int part=0) {   // w2k: the partials' workspace, the arrival counters, this unit's slot and part
constexpr int kHS=kStepsPerSlab / kParts;
""" + CU_reuse_shared_71 + (
r"""if constexpr (kK1&&!kXP) {
""" +
CUDA_TPL_42 +
r"""xso[q]=(uint32_t)(p>>3)*(uint32_t)(kKDim*2);
"""
) + CU_reuse_shared_58 + r"""xso[0]=(uint32_t)(kK1 ? (p>>3) : p)*(uint32_t)(kKDim*2);
""" + CU_reuse_shared_61 + (
r"""if constexpr (kK1&&!kXP) asm volatile("" : "+r"(xo[0]),"+r"(xo[1]));
else asm volatile("" : "+r"(xo[0]));
""" +
CUDA_TPL_77 +
r"""if constexpr (kK1&&!kXP) {
"""
) + CU_shared_86 + r"""if constexpr (kK1&&!kXP) asm volatile("" : "+l"(xs_cur[0]),"+l"(xs_cur[1]),"+l"(sp_cur));
""" + CU_shared_46 + (
r"""if constexpr (kK1&&!kXP) xs_cur[1]+=8*128;
sp_cur+=8*kStepBytes;
}
""" +
CUDA_TPL_68 +
r"""if constexpr (kK1) {
__syncthreads();
const int ln=cw*32+lane;
if (wg==0) {
#pragma unroll
for (int nb=0; nb<kNB; ++nb)
#pragma unroll
for (int r=0; r<4; ++r) red[(nb*4+r)*128+ln]=acc[nb][r];
}
__syncthreads();
if (wg==1) {
""" +
CUDA_TPL_96 +
r"""if (n<N) {
const float gate=__bfloat162float(__float2bfloat16_rn(red[(nb*4+r)*128+ln]*gse)),up=__bfloat162float(__float2bfloat16_rn(acc[nb][r]*gse));
reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n]*kKDim+64*j+xperm64(16*cw+row)]=__float2bfloat16(silu_f32(gate)*up);
}
}
}
} else {
if constexpr (kParts>1) {
const int tid=warp*32+lane;
float*wsl=ws+(size_t)slot*((size_t)kParts*16*kW2Threads);
#pragma unroll
for (int i=0; i<16; ++i) __stcg(wsl+(part*16+i)*kW2Threads+tid,acc[i>>2][i&3]);
__threadfence();
__syncthreads();
__shared__ int s_w2k_last;
if (tid==0) s_w2k_last=(atomicAdd(arr+slot,1)==kParts-1) ? 1 : 0;
__syncthreads();
if (s_w2k_last) {
__threadfence();
#pragma unroll
for (int i=0; i<16; ++i) {
float s=0.f;
#pragma unroll
for (int q=0; q<kParts; ++q) s+=(q==part) ? acc[i>>2][i&3] : __ldcg(wsl+(q*16+i)*kW2Threads+tid);
acc[i>>2][i&3]=s;
}
"""
) + CU_shared_192 + r"""if (tid==0) arr[slot]=0;
}
} else {
""" + CU_shared_192 + r"""}
}
}
template<bool kK1,bool kR2=false,bool kXP=false,bool kSplit=false>
__global__ void __maxnreg__(88)
okc_moe_wide2_kernel(const uint8_t*__restrict__ wbase,const float*__restrict__ gs_eff,
""" + CU_reuse_shared_24 + r"""constexpr int kParts=(kK1||kR2||!kSplit) ? 1 : kW2KParts;
constexpr int kUnitsPerGroup=kK1 ? 64 : 32*kParts;
""" + CU_shared_22 + r"""if constexpr (kParts>1) { if (n_units>kW2KSlots*kParts) __trap(); }
bool first_unit=true;
bool worked=false;
""" + CU_shared_116 + r"""const int jb=j / kParts,part=j-jb*kParts;
const int slot=s_ustart[gi] / kParts+jb*nng+ng;
""" + CU_shared_113 + r"""const int slab=kK1 ? ((wg==0) ? 4*jb+cw : 256+4*jb+cw) : (8*jb+2*cw+wg);
const uint8_t*sp=wbase+(size_t)e*kSlabsPerExpert*kSlabBytes+(size_t)slab*kSlabBytes+(size_t)part*(kStepsPerSlab / kParts)*kStepBytes;
""" + CU_reuse_shared_65 + r"""wide2_unit<4,kK1,kXP,kParts>(sp,xin+(size_t)part*(kStepsPerSlab / kParts)*64,ring_u32,ring_u32+kW2Ring,lane,g,t,warp,wg,cw,red,gse,out,s_pairs,N,jb,
g_w2k_ws,g_w2k_arr,slot,part);
__syncthreads();
worked=true;
}
if constexpr (kK1) {
if (tid==0) { __threadfence(); atomicAdd(unit_ctr+2,1); }
} else {
if (worked||n_units==0||!kSplit) pdl_wait();
}
}
template<bool kK1,bool kR2=false,bool kXP=false,bool kSplit=false>
void launch_wide2(const okc::Tensor&w,const okc::Tensor&gs_eff,const okc::Tensor&xin,okc::Tensor&out,
""" + CU_shared_127 + r"""auto e=cudaFuncSetAttribute(okc_moe_wide2_kernel<kK1,kR2,kXP,kSplit>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmemRoute);
TORCH_CHECK(e==cudaSuccess,"okc_moe_wide2 smem attribute: ",cudaGetErrorString(e));
e=cudaFuncSetAttribute(okc_moe_wide2_kernel<kK1,kR2,kXP,kSplit>,cudaFuncAttributePreferredSharedMemoryCarveout,(int)cudaSharedmemCarveoutMaxShared);
""" + CU_shared_131 + r"""auto err=cudaLaunchKernelEx(&cfg,okc_moe_wide2_kernel<kK1,kR2,kXP,kSplit>,
""" + CU_shared_266 + CU_reuse_shared_37 + r"""}
template<int kNB,bool kK1,bool kXP=false>
__device__ __forceinline__ void wide2_pair_unit(const uint8_t*__restrict__ sp,const uint16_t*__restrict__ xb,uint32_t xs_base,uint32_t ws_base,
int lane,int g,int t,int warp,int wg,int cw,float*red,float gse,
void*__restrict__ out,const int*s_pairs,int N,int j) {
constexpr int kHS=kStepsPerSlab;
""" + CU_reuse_shared_71 + (
r"""if constexpr (!kXP) {
""" +
CUDA_TPL_42 +
r"""xso[q]=(uint32_t)(kK1 ? (p>>3) : p)*(uint32_t)(kKDim*2);
"""
) + CU_reuse_shared_58 + r"""xso[0]=(uint32_t)(p>>3)*(uint32_t)(kKDim*2);
""" + CU_reuse_shared_61 + (
r"""if constexpr (!kXP) asm volatile("" : "+r"(xo[0]),"+r"(xo[1]));
else asm volatile("" : "+r"(xo[0]));
""" +
CUDA_TPL_77 +
r"""if constexpr (!kXP) {
"""
) + CU_shared_86 + r"""if constexpr (!kXP) asm volatile("" : "+l"(xs_cur[0]),"+l"(xs_cur[1]),"+l"(sp_cur));
""" + CU_shared_46 + (
r"""if constexpr (!kXP) xs_cur[1]+=8*128;
sp_cur+=8*kStepBytes;
}
""" +
CUDA_TPL_68 +
r"""static_assert(kK1,"rowpair entry is K1 only");
#pragma unroll
for (int nb=0; nb<kNB; ++nb)
#pragma unroll
for (int q=0; q<2; ++q) {
const int n=nb*8+2*t+q;
if (n<N) {
const float gate=__bfloat162float(__float2bfloat16_rn(acc[nb][q]*gse)),up=__bfloat162float(__float2bfloat16_rn(acc[nb][q+2]*gse));
reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n]*kKDim+64*j+xperm64(32*wg+8*cw+g)]=
__float2bfloat16(silu_f32(gate)*up);
}
}
}
template<bool kK1,bool kR2=false,bool kXP=false>
__global__ void __maxnreg__(88)
okc_moe_wide2_pair_kernel(const uint8_t*__restrict__ wbase,const float*__restrict__ gs_eff,
"""
) + CU_reuse_shared_24 + r"""constexpr int kUnitsPerGroup=kK1 ? 64 : 32;
""" + CU_shared_22 + r"""bool first_unit=true;
""" + CU_shared_116 + CU_shared_113 + r"""static_assert(kK1,"rowpair kernel is K1 only");
const int slab=8*j+4*wg+cw;
const uint8_t*sp=wbase+(size_t)e*kSlabsPerExpert*kSlabBytes+(size_t)slab*kSlabBytes;
""" + CU_reuse_shared_65 + r"""wide2_pair_unit<4,kK1,kXP>(sp,xin,ring_u32,ring_u32+kW2Ring,lane,g,t,warp,wg,cw,red,gse,out,s_pairs,N,j);
__syncthreads();
}
if constexpr (kK1) {
if (tid==0) { __threadfence(); atomicAdd(unit_ctr+2,1); }
} else {
pdl_wait();
}
}
template<bool kK1,bool kR2=false,bool kXP=false>
void launch_wide2_pair(const okc::Tensor&w,const okc::Tensor&gs_eff,const okc::Tensor&xin,okc::Tensor&out,
""" + CU_shared_127 + r"""auto e=cudaFuncSetAttribute(okc_moe_wide2_pair_kernel<kK1,kR2,kXP>,cudaFuncAttributeMaxDynamicSharedMemorySize,kSmemRoute);
TORCH_CHECK(e==cudaSuccess,"okc_moe_wide2 smem attribute: ",cudaGetErrorString(e));
e=cudaFuncSetAttribute(okc_moe_wide2_pair_kernel<kK1,kR2,kXP>,cudaFuncAttributePreferredSharedMemoryCarveout,(int)cudaSharedmemCarveoutMaxShared);
""" + CU_shared_131 + r"""auto err=cudaLaunchKernelEx(&cfg,okc_moe_wide2_pair_kernel<kK1,kR2,kXP>,
""" + CU_shared_266 + CU_reuse_shared_37 + CU_okc_gate_fb_impl_207 + (
r"""void okc_moe_small_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,
okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,
okc::Tensor n_groups,okc::Tensor ctr,int64_t grid,bool is_k1,int64_t wait_entry,int64_t pairs,
int64_t self_route,okc::Tensor topk_ids,okc::Tensor local_start,int64_t local_count) {
TORCH_CHECK(pairs==1&&self_route==1&&local_count==32&&topk_ids.numel()>=136&&topk_ids.numel()<=504,
"R7 small entry requires prepared T17..63 routing");
TORCH_CHECK(wait_entry==(is_k1 ? 8 : 10),"R7 small entry requires the retained wait mode");
""" +
CUDA_TPL_98 +
r"""const int we=(int)wait_entry&7;
if (is_k1) launch_small<true,1,false,false,true>(w,gs_eff,xin,out,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,we,sr,topk_ids,ls,lc,w,gs_eff,out,ctr,0);
else launch_small<false,1,false>(w,gs_eff,xin,out,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,we,sr,topk_ids,ls,lc,w,gs_eff,out,ctr,0);
}
void okc_moe_wide2_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,
"""
) + CU_reuse_shared_47 + (
r"""TORCH_CHECK((is_k1 ? xperm==0 : xperm==2)&&self_route==1&&local_count==32&&topk_ids.numel()>=136&&topk_ids.numel()<=504,
"R7 wide entry requires prepared plain-K1 or split-K2 T17..63 routing");
""" +
CUDA_TPL_98 +
r"""if (is_k1) launch_wide2<true>(w,gs_eff,xin,out,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,sr,topk_ids,ls,lc);
else launch_wide2<false,false,false,true>(w,gs_eff,xin,out,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,sr,topk_ids,ls,lc);
}
void okc_moe_wide2_pair_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,
"""
) + CU_reuse_shared_47 + (
r"""TORCH_CHECK(is_k1&&xperm==0&&self_route==1&&local_count==32&&topk_ids.numel()>=136&&topk_ids.numel()<=504,
"R7 pair entry requires prepared paired-K1 T17..63 routing");
""" +
CUDA_TPL_98 +
r"""launch_wide2_pair<true,false>(w,gs_eff,xin,out,grp_expert,grp_count,grp_pairs,n_groups,ctr,(int)grid,sr,topk_ids,ls,lc);
}
"""
)
_r7_PORT_CPP=(
CU_reuse_scalar_type_8
 + (
r"""void okc_moe_small_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,okc::Tensor n_groups,okc::Tensor ctr,int64_t grid,bool is_k1,int64_t wait_entry,int64_t pairs,int64_t self_route,okc::Tensor topk_ids,okc::Tensor local_start,int64_t local_count);
void okc_moe_wide2_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,okc::Tensor n_groups,okc::Tensor ctr,int64_t grid,bool is_k1,int64_t self_route,okc::Tensor topk_ids,okc::Tensor local_start,int64_t local_count,int64_t xperm);
void okc_moe_wide2_pair_impl(okc::Tensor w,okc::Tensor gs_eff,okc::Tensor xin,okc::Tensor out,okc::Tensor grp_expert,okc::Tensor grp_count,okc::Tensor grp_pairs,okc::Tensor n_groups,okc::Tensor ctr,int64_t grid,bool is_k1,int64_t self_route,okc::Tensor topk_ids,okc::Tensor local_start,int64_t local_count,int64_t xperm);
void okc_moe_small(torch::Tensor w,torch::Tensor gs_eff,torch::Tensor xin,torch::Tensor out,torch::Tensor grp_expert,torch::Tensor grp_count,torch::Tensor grp_pairs,torch::Tensor n_groups,torch::Tensor ctr,int64_t grid,bool is_k1,int64_t wait_entry,int64_t pairs,int64_t self_route,torch::Tensor topk_ids,torch::Tensor local_start,int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_small_impl(okc_ref(w),okc_ref(gs_eff),okc_ref(xin),okc_ref(out),okc_ref(grp_expert),okc_ref(grp_count),okc_ref(grp_pairs),okc_ref(n_groups),okc_ref(ctr),grid,is_k1,wait_entry,pairs,self_route,okc_ref(topk_ids),okc_ref(local_start),local_count); }
void okc_moe_wide2(torch::Tensor w,torch::Tensor gs_eff,torch::Tensor xin,torch::Tensor out,torch::Tensor grp_expert,torch::Tensor grp_count,torch::Tensor grp_pairs,torch::Tensor n_groups,torch::Tensor ctr,int64_t grid,bool is_k1,int64_t self_route,torch::Tensor topk_ids,torch::Tensor local_start,int64_t local_count,int64_t xperm) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide2_impl(okc_ref(w),okc_ref(gs_eff),okc_ref(xin),okc_ref(out),okc_ref(grp_expert),okc_ref(grp_count),okc_ref(grp_pairs),okc_ref(n_groups),okc_ref(ctr),grid,is_k1,self_route,okc_ref(topk_ids),okc_ref(local_start),local_count,xperm); }
void okc_moe_wide2_pair(torch::Tensor w,torch::Tensor gs_eff,torch::Tensor xin,torch::Tensor out,torch::Tensor grp_expert,torch::Tensor grp_count,torch::Tensor grp_pairs,torch::Tensor n_groups,torch::Tensor ctr,int64_t grid,bool is_k1,int64_t self_route,torch::Tensor topk_ids,torch::Tensor local_start,int64_t local_count,int64_t xperm) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide2_pair_impl(okc_ref(w),okc_ref(gs_eff),okc_ref(xin),okc_ref(out),okc_ref(grp_expert),okc_ref(grp_count),okc_ref(grp_pairs),okc_ref(n_groups),okc_ref(ctr),grid,is_k1,self_route,okc_ref(topk_ids),okc_ref(local_start),local_count,xperm); }
""" +
CUDA_TPL_56
)
)
def _r7_okc_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_r7_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_r7_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=os.environ.get('TORCH_EXTENSIONS_DIR')or os.path.join(os.path.expanduser('~'),'.cache','torch_extensions', f"py{_r7_sys.version_info[0]}{_r7_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=os.path.join(root,full)
  os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_r7_tempfile.mkdtemp(prefix=f'{name}_')
 return _r7_torch_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
def _r7_build_port():
 t0=_r7_time.perf_counter()
 ext=_r7_okc_load_inline(name='okc_c8m_r6i_moeport_fw5',cpp_sources=[_r7_PORT_CPP],cuda_sources=[_r7_PORT_CUDA],functions=['okc_moe_small','okc_moe_wide2','okc_moe_wide2_pair','okc_gate_fb'],with_cuda=True,extra_cflags=['-std=c++20','-O3'],extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG'],verbose=False)
 print(f'[c14 port] load_inline compiled in {_r7_time.perf_counter() - t0:.1f} s')
 return ext
def _r7_scales_ok(sf):
 b=sf.view(torch.uint8)
 return bool((b&128==0).all()and(b&120!=0).all()and(b&127!=127).all())
def _r7_repack_expert(w,sf):
 N,K2=w.shape
 K=2*K2
 R,C=(N//16,K//16)
 nib=torch.stack((w&15,w>>4),dim=-1).view(N,K)
 nib=nib.view(R,2,8,64,4,4,4).permute(0,3,5,2,4,1,6)
 nib=nib.reshape(R,C,32,8).to(torch.int64)
 sign=nib>>3&1
 mag=nib&7
 word=mag[...,0]<<6|sign[...,0]<<15|mag[...,1]<<22|sign[...,1]<<31|mag[...,4]<<2|sign[...,4]<<11|mag[...,5]<<18|sign[...,5]<<27|mag[...,2]&3|sign[...,2]<<9|mag[...,2]>>2<<10|(mag[...,3]&3)<<16|sign[...,3]<<25|mag[...,3]>>2<<26|mag[...,6]<<12|sign[...,6]<<21|mag[...,7]<<28
 word=word.view(R,64,4,32)
 word=word|torch.roll(sign[...,7].view(R,64,4,32),shifts=1,dims=2)<<5
 ok=_r7_fw5_check(word,nib.view(R,64,4,32,8))
 word=word.reshape(R,C,32)
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 words=word.view(R,64,4,32).permute(0,1,3,2).reshape(R,64,128)
 wbytes=words.contiguous().view(torch.uint8).view(R,64,512)
 sb=(sf.view(torch.uint8)&127).view(R,2,8,64,4).permute(0,3,2,4,1).reshape(R,64,64)
 return(torch.cat((wbytes,sb.contiguous()),dim=-1).contiguous(),ok)
def _r7_fw5_check(word,nib):
 M=2176876992
 wn=torch.roll(word,shifts=-1,dims=2)
 regs=(word&M,word<<4&M,word<<6&2160099520|word>>2&16777472,(word>>6|(wn&63)<<26)&M)
 s=nib>>3&1
 m=nib&7
 ok=True
 for r,(lo,hi)in zip(regs,((0,1),(4,5),(2,3),(6,7))):
  e=s[...,lo]<<15|m[...,lo]<<6|s[...,hi]<<31|m[...,hi]<<22
  ok=ok and bool(torch.equal(r,e))
 return ok
_r7_FW5X_CODE=((17,25),(9,17),(1,9),(0,8),(16,24),(10,2),(26,18))
def _r7_fw5x_code(word):
 for c,k in _r7_FW5X_CODE:
  word=word^(word>>k&1)<<c
 return word
def _r7_fw5x_bank(pk):
 out=torch.empty_like(pk)
 R,S=(pk.shape[1],pk.shape[2])
 for e in range(pk.shape[0]):
  w=pk[e,:,:,:512].contiguous().view(torch.int32).to(torch.int64)&4294967295
  w=_r7_fw5x_code(w)
  w=torch.where(w>=2**31,w-2**32,w).to(torch.int32)
  out[e,:,:,:512]=w.view(torch.uint8).view(R,S,512)
  out[e,:,:,512:]=pk[e,:,:,512:]
 return out
def _r7_fw5x_bank_check(pk,pkx):
 M=2176876992
 if not bool(torch.equal(pk[...,512:],pkx[...,512:])):
  return False
 R,S=(pk.shape[1],pk.shape[2])
 for e in range(pk.shape[0]):
  w=(pk[e,:,:,:512].contiguous().view(torch.int32).to(torch.int64)&4294967295).view(R,S,32,4)
  c=(pkx[e,:,:,:512].contiguous().view(torch.int32).to(torch.int64)&4294967295).view(R,S,32,4)
  wn=torch.roll(w,shifts=-1,dims=3)
  cn=torch.roll(c,shifts=-1,dims=3)
  ok=bool(torch.equal(c&M,w&M))and bool(torch.equal(c<<4&M,w<<4&M))and bool(torch.equal((c<<6^c>>2)&M,w<<6&2160099520|w>>2&16777472))and bool(torch.equal((c>>6|(cn&63)<<26)&M,(w>>6|(wn&63)<<26)&M))
  if not ok:
   return False
 return True
def _r7_repack_bank(w,sf):
 E=w.shape[0]
 out=torch.empty((E,w.shape[1]//16,64,_R7_MOE_STEP_BYTES),dtype=torch.uint8,device=w.device)
 ok=True
 for e in range(E):
  out[e],ok_e=_r7_repack_expert(w[e],sf[e])
  ok=ok and ok_e
 return(out,ok)
def _r7_rowpair_raw_rows(w,sf):
 n,k2=w.shape
 assert n==2*_R7_D_EXPERT and k2==_R7_D_EXPERT//2,'rowpair: W13 [8192, 2048] nibbles'
 wp=w.view(2,512,8,k2).permute(1,0,2,3).reshape(n,k2).contiguous()
 sb=sf.view(torch.uint8)
 sp=sb.view(2,512,8,256).permute(1,0,2,3).reshape(n,256).contiguous()
 wi=wp.view(512,2,8,k2).permute(1,0,2,3).reshape(n,k2)
 si=sp.view(512,2,8,256).permute(1,0,2,3).reshape(n,256)
 assert torch.equal(wi,w)and torch.equal(si,sb),'rowpair raw byte round trip'
 return(wp,sp)
def _r7_rowpair_bank(w,sf):
 out=torch.empty((w.shape[0],w.shape[1]//16,64,_R7_MOE_STEP_BYTES),dtype=torch.uint8,device=w.device)
 ok=True
 for e in range(w.shape[0]):
  wp,sp=_r7_rowpair_raw_rows(w[e],sf[e])
  out[e],ok_e=_r7_repack_expert(wp,sp)
  ok=ok and ok_e
 return(out,ok)
def _r7_port_gw(state,tokens):
 gw=state['port_grid_wide']
 cap=256 if tokens==32 else _R7_PORT_GW_ONE_GROUP
 return min(gw,cap) if tokens<=_R7_PORT_GW_ONE_GROUP_MAX_TOKENS else gw
def _r7_port_lc(topk_ids):
 return 8 if topk_ids.numel()<=_R7_PORT_LC_MAX_IDS else 0
def _r7_port_moe(bank,state,x,inter,y,ge,gc,gp,ng,grid,sr,topk_ids,local_start,x_perm=None):
 pctr=state['port_ctr']
 gw=_r7_port_gw(state,x.shape[0])
 w13,gs13,w2,gs2=(bank['w13_pkx'],bank['gs13_eff'],bank['w2_pkx'],bank['gs2_eff'])
 xk1,xp=(x_perm,1)if x_perm is not None else(x,0)
 if bank.get('rowpair_ok'):
  _R7_PORT_EXT.okc_moe_wide2_pair(bank['w13_pair_pk'],gs13,xk1,inter,ge,gc,gp,ng,pctr,gw,True,sr,topk_ids,local_start,_R7_LOCAL_EXPERTS,xp)
 else:
  _R7_PORT_EXT.okc_moe_wide2(w13,gs13,xk1,inter,ge,gc,gp,ng,pctr,gw,True,sr,topk_ids,local_start,_R7_LOCAL_EXPERTS,xp)
 _R7_PORT_EXT.okc_moe_small(w13,gs13,x,inter,ge,gc,gp,ng,pctr,grid,True,0|_r7_port_lc(topk_ids),1,sr,topk_ids,local_start,_R7_LOCAL_EXPERTS)
 _R7_PORT_EXT.okc_moe_wide2(w2,gs2,inter,y,ge,gc,gp,ng,pctr,gw,False,sr,topk_ids,local_start,_R7_LOCAL_EXPERTS,2 if topk_ids.numel()<=504 else 0)
 _R7_PORT_EXT.okc_moe_small(w2,gs2,inter,y,ge,gc,gp,ng,pctr,grid,False,2|_r7_port_lc(topk_ids),1,sr,topk_ids,local_start,_R7_LOCAL_EXPERTS)
@triton.jit
def _r7_okc_post_norm_kernel(y_ptr,w_ptr,s_ptr,ids_ptr,ls_ptr,out_ptr,eps,local_count,TOPK:tl.constexpr,H:tl.constexpr,BLOCK_H:tl.constexpr):
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 tok=tl.program_id(0)
 offs_k=tl.arange(0,TOPK)
 offs_h=tl.arange(0,BLOCK_H)
 hmask=offs_h<H
 rows=tok*TOPK+offs_k
 local_start=tl.load(ls_ptr)
 ids=tl.load(ids_ptr+rows)-local_start
 live=(ids>=0)&(ids<local_count)
 x=tl.load(y_ptr+rows[:,None]*H+offs_h[None,:],mask=live[:,None]&hmask[None,:],other=0.0).to(tl.float32)
 w=tl.load(w_ptr+offs_h,mask=hmask,other=0.0).to(tl.float32)
 yv=x*w[None,:]
 var=tl.sum(yv*yv,axis=1)/H
 s=tl.load(s_ptr+rows).to(tl.float32)
 scale=tl.where(live,s*tl.rsqrt(var+eps),0.0)
 acc=tl.sum(yv*scale[:,None],axis=0)
 tl.store(out_ptr+tok*H+offs_h,acc.to(out_ptr.dtype.element_ty),mask=hmask)
def _r7_rel_l2(a,b):
 return float((a.float()-b.float()).norm()/b.float().norm().clamp(min=1e-12))
_R7_T_MIN,_R7_T_MAX=(17,63)
_R7_BUILD={}
_R7_PORT_EXT=None
def _r7_build_run():
 try:
  _R7_BUILD['ext']=_r7_build_port()
 except BaseException as exc:
  _R7_BUILD['exc']=exc
_R7_BUILD_THREAD=_r7_threading.Thread(target=_r7_build_run,name='r7-build-port',daemon=True)
if torch.cuda.is_available():
 _R7_BUILD_THREAD.start()
def _r7_ext():
 global _R7_PORT_EXT
 if _R7_BUILD_THREAD.ident is None:
  raise RuntimeError('the port TU build never started (no CUDA device at import)')
 _R7_BUILD_THREAD.join()
 if 'exc' in _R7_BUILD:
  raise _R7_BUILD['exc']
 _R7_PORT_EXT=_R7_BUILD['ext']
 return _R7_PORT_EXT
def _r7_on(state):
 so=state.get('ours')if isinstance(state,dict)else None
 if isinstance(so,dict)and so.get('r7_moe')is True:
  return so.get('r7')
 return None
def _r7_experts32(x,topk_weights,topk_ids,local_start,o,out):
 bank=o['bank']
 num_tokens,size_k=x.shape
 topk_weights=topk_weights.to(torch.float32).contiguous()
 numel=num_tokens*_R7_TOP_K
 ws=o['ws'][num_tokens]
 inter=ws['cache2']
 y=torch.empty((numel,size_k),dtype=torch.bfloat16,device=x.device)
 grid=bank['grid']
 sr=1
 ge,gc,gp,ng=(ws['grp_expert'],ws['grp_count'],ws['grp_pairs'],ws['n_groups'])
 _r7_port_moe(bank,o,x,inter,y,ge,gc,gp,ng,grid,sr,topk_ids,local_start,None)
 _r7_okc_post_norm_kernel[num_tokens,](y,o['post_expert_w'],topk_weights,topk_ids,local_start,out,_R7_POST_NORM_EPS,_R7_LOCAL_EXPERTS,TOPK=_R7_TOP_K,H=size_k,BLOCK_H=triton.next_power_of_2(size_k),num_warps=16,launch_pdl=_R7_ATTN_PDL)
 return out
def _r7_args_ok(T,x,ids,wts,out,e0,ne):
 return e0==0 and ne==_R7_LOCAL_EXPERTS and(x.dim()==2)and(tuple(x.shape)==(T,_R7_D_EXPERT))and(x.dtype==torch.bfloat16)and x.is_contiguous()and(tuple(ids.shape)==(T,_R7_TOP_K))and(ids.dtype==torch.int32)and ids.is_contiguous()and(tuple(wts.shape)==(T,_R7_TOP_K))and(wts.dtype==torch.float32)and(tuple(out.shape)==(T,_R7_D_EXPERT))and(out.dtype==torch.bfloat16)and out.is_contiguous()and(x.device==out.device==ids.device==wts.device)
class _R7MoeNode:
 __slots__=('_t','_st')
 def __init__(self,T,state):
  self._t,self._st=(T,state)
 def _prior(self):
  return _r7_prior_moe(self._t,self._st)
 def okc_set_pdl(self,flag):
  return self._prior().okc_set_pdl(flag)
 def okc_run(self,w,scratch,x,ids,wts,out,e0,ne,nsm):
  o=_r7_on(self._st)
  if o is None or not _r7_args_ok(self._t,x,ids,wts,out,e0,ne):
   return self._prior().okc_run(w,scratch,x,ids,wts,out,e0,ne,nsm)
  _r7_experts32(x,wts,ids,o['ls0'],o,out)
  return None
 def __getattr__(self,name):
  return getattr(self._prior(),name)
 def __deepcopy__(self,memo):
  return self
def _r7_bank(weights,device):
 w13,w2=(weights['w13'],weights['w2'])
 if w13.shape[0]!=_R7_LOCAL_EXPERTS or w2.shape[0]!=_R7_LOCAL_EXPERTS or w13.shape[1]!=2*_R7_D_EXPERT or(w13.shape[2]*2!=_R7_D_EXPERT)or(w2.shape[1]!=_R7_D_EXPERT)or(w2.shape[2]*2!=_R7_D_EXPERT):
  return(None, f'unexpected expert shapes {tuple(w13.shape)} / {tuple(w2.shape)}')
 if not(_r7_scales_ok(weights['w13_sf'])and _r7_scales_ok(weights['w2_sf'])):
  return(None,'scale codes outside the non-negative normal range')
 t0=_r7_time.perf_counter()
 pk13,ok13=_r7_repack_bank(w13,weights['w13_sf'])
 pk2,ok2=_r7_repack_bank(w2,weights['w2_sf'])
 pkx13,pkx2=(_r7_fw5x_bank(pk13),_r7_fw5x_bank(pk2))
 fx_ok=_r7_fw5x_bank_check(pk13,pkx13)and _r7_fw5x_bank_check(pk2,pkx2)
 del pk13,pk2
 pair,rp_ok=_r7_rowpair_bank(w13,weights['w13_sf'])
 pair=_r7_fw5x_bank(pair)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 if not(ok13 and ok2 and fx_ok and rp_ok):
  return(None, f'fw5 repack self-check {ok13 and ok2}, fw5x code {fx_ok}, row-paired repack {rp_ok}')
 sms=torch.cuda.get_device_properties(device).multi_processor_count
 bank={'w13_pkx':pkx13,'w2_pkx':pkx2,'w13_pair_pk':pair,'gs13_eff':(weights['w13_gs'].float()*float(2**22)).contiguous(),'gs2_eff':(weights['w2_gs'].float()*float(2**22)).contiguous(),'grid':3*sms,'sms':sms,'size_n':w13.shape[1]//2,'rowpair_ok':True}
 return(bank, f'fw5 repack + fw5x code + row-paired W13 exact ({_r7_time.perf_counter() - t0:.1f} s)')
def _r7_state(weights):
 device=weights['w13'].device
 bank,why=_r7_bank(weights,device)
 if bank is None:
  return(None,why)
 o={'bank':bank,'port_ctr':torch.zeros((6,),dtype=torch.int32,device=device),'port_grid_wide':2*bank['sms'],'post_expert_w':(1.0+weights['post_expert_norm'].float()).to(torch.bfloat16).contiguous(),'ls0':torch.zeros((1,),dtype=torch.int32,device=device),'ws':{}}
 for tokens in range(_R7_T_MIN,_R7_T_MAX+1):
  o['ws'][tokens]={'cache2':torch.empty((tokens*_R7_TOP_K,bank['size_n']),device=device,dtype=torch.bfloat16),'grp_expert':torch.empty((_R7_MOE_MAX_GROUPS,),dtype=torch.int32,device=device),'grp_count':torch.empty((_R7_MOE_MAX_GROUPS,),dtype=torch.int32,device=device),'grp_pairs':torch.empty((_R7_MOE_MAX_GROUPS*_R7_MOE_MAX_PAIRS,),dtype=torch.int32,device=device),'n_groups':torch.empty((1,),dtype=torch.int32,device=device)}
 torch.cuda.synchronize()
 return(o,why)
def _r7_cases(device):
 gen=torch.Generator(device=device).manual_seed(7007)
 cases=[]
 for T,ls in((17,224),(32,0),(40,32),(48,96),(63,160)):
  x=torch.randn((T,_R7_D_EXPERT),generator=gen,device=device).to(torch.bfloat16)
  score=torch.rand((T,_R7_N_EXPERTS),generator=gen,device=device)
  score[:,ls:ls+_R7_LOCAL_EXPERTS]*=1.6
  ids=score.topk(_R7_TOP_K,dim=1).indices.to(torch.int32).contiguous()
  loc=ids-ls
  lids=torch.where((loc>=0)&(loc<_R7_LOCAL_EXPERTS),loc,torch.full_like(loc,-1)).to(torch.int32).contiguous()
  tw=torch.rand((T,_R7_TOP_K),generator=gen,device=device)
  tw=(tw/tw.sum(-1,keepdim=True)).float().contiguous()
  cases.append((T,ls,x,ids,lids,tw))
 return cases
def _r7_selftest(st,o):
 dev=o['ls0'].device
 bank=o['bank']
 size_n=bank['size_n']
 msgs,worst,pair_ok=([],0.0,True)
 cases=_r7_cases(dev)
 for T,ls,x,ids,lids,tw in cases:
  numel=T*_R7_TOP_K
  ws=o['ws'][T]
  ls_t=torch.tensor([ls],dtype=torch.int32,device=dev)
  res={}
  for rp in(False,True):
   bank['rowpair_ok']=rp
   inter=torch.zeros((numel,size_n),dtype=torch.bfloat16,device=dev)
   y=torch.zeros((numel,_R7_D_EXPERT),dtype=torch.bfloat16,device=dev)
   _r7_port_moe(bank,o,x,inter,y,ws['grp_expert'],ws['grp_count'],ws['grp_pairs'],ws['n_groups'],bank['grid'],1,ids,ls_t,None)
   torch.cuda.synchronize()
   if not bool((o['port_ctr']==0).all()):
    raise RuntimeError(f"T {T}: the port counters are not zero after the chain: {o['port_ctr'].tolist()}")
   res[rp]=(inter,y)
  pair_ok=pair_ok and bool(torch.equal(res[False][0],res[True][0]))and bool(torch.equal(res[False][1],res[True][1]))
  del res
 bank['rowpair_ok']=pair_ok
 for T,ls,x,ids,lids,tw in cases:
  ls_t=torch.tensor([ls],dtype=torch.int32,device=dev)
  out_l=_r7_experts32(x,tw,lids,o['ls0'],o,torch.empty((T,_R7_D_EXPERT),dtype=torch.bfloat16,device=dev))
  out_g=_r7_experts32(x,tw,ids,ls_t,o,torch.empty((T,_R7_D_EXPERT),dtype=torch.bfloat16,device=dev))
  out_r=_r7_experts32(x,tw,lids,o['ls0'],o,torch.empty((T,_R7_D_EXPERT),dtype=torch.bfloat16,device=dev))
  torch.cuda.synchronize()
  ctr0=bool((o['port_ctr']==0).all())
  fin=bool(torch.isfinite(out_l.float()).all())
  conv,rep=(bool(torch.equal(out_l,out_g)),bool(torch.equal(out_l,out_r)))
  err=None
  if st.get('ma_ok'):
   m_k=torch.empty((T,_R7_D_EXPERT),dtype=torch.bfloat16,device=dev)
   _r7_prior_moe(T,st).okc_run(st['ma_w'],st['ma_scratch'],x,lids,tw,m_k,0,_R7_LOCAL_EXPERTS,st['nsm'])
   torch.cuda.synchronize()
   err=_r7_rel_l2(out_l,m_k)
   worst=max(worst,err)
  if not(ctr0 and fin and conv and rep and(err is None or err<0.01)):
   raise RuntimeError(f"T {T} local start {ls}: counters zero {ctr0}, finite {fin}, local ids = global ids {conv}, a second call equal {rep}, rel L2 vs the body's node {err}")
  msgs.append(f"T {T} rel L2 vs the body's node {('n/a' if err is None else f'{err:.1e}')}")
 return f"row-paired K1 {('bitwise equal to the plain wide K1: ON' if pair_ok else 'DIFFERS from the plain wide K1: OFF')}; {'; '.join(msgs)} (worst {worst:.1e}); local ids with a zero start = global ids with theirs; a second call equal; counters zero"
_r7_prior_moe=_moe
def _moe(M=None,state=None):
 if isinstance(M,int)and _R7_T_MIN<=M<=_R7_T_MAX and(_r7_on(state)is not None):
  return _R7MoeNode(M,state)
 return _r7_prior_moe(M,state)
_r7_prior_prepare=prepare
def prepare(weights):
 st=_r7_prior_prepare(weights)
 t0=_r7_time.perf_counter()
 so=st.get('ours')
 if not isinstance(so,dict):
  so={}
  st['ours']=so
 so.pop('r7_moe',None)
 so.pop('r7',None)
 try:
  _r7_ext()
  t1=_r7_time.perf_counter()
  o,why=_r7_state(weights)
  if o is None:
   raise RuntimeError(why)
  t2=_r7_time.perf_counter()
  msg=_r7_selftest(st,o)
  so['r7']=o
  so['r7_moe']=True
  print(f"[r7] the T {_R7_T_MIN}..{_R7_T_MAX} expert node is ours: {why}; {msg} (the TU joined {t1 - t0:.1f} s after the body's prepare, the state {t2 - t1:.1f} s, the self-test {_r7_time.perf_counter() - t2:.1f} s)",flush=True)
 except Exception as exc:
  so.pop('r7_moe',None)
  so.pop('r7',None)
  torch.cuda.empty_cache()
  print(f"[r7] OFF ({type(exc).__name__}: {str(exc)[:400]}): the body's expert node at every T",flush=True)
 torch.cuda.synchronize()
 return st
@_glx.jit
def _graft_row_boundary_pre(Branch,Stream,PostW,PreW,Alpha,Beta,Out,NewStream,H:_gl.constexpr,F:_gl.constexpr,POST:_gl.constexpr,V:_gl.constexpr,NW:_gl.constexpr):
 row=_gl.program_id(0)
 c=_gl.arange(0,H,layout=_gl.BlockedLayout([V],[32],[NW],[0]))
 pw=_gl.load(PreW+c).to(_gl.float32)
 a=_gl.load(Alpha+c)
 beta=_gl.load(Beta+c)
 if POST:
  post_w=_gl.load(PostW+c).to(_gl.float32)
 s=_gl.load(Stream+row*H+c)
 _gdc_wait()
 _gdc_launch()
 b=_gl.load(Branch+row*F+c,c<F,0).to(_gl.float32)
 if POST:
  b=(b*post_w).to(_gl.bfloat16).to(_gl.float32)
 r=_gl.rsqrt(_gl.sum(b*b,0)/H+1e-08)
 b=(b*r).to(_gl.bfloat16).to(_gl.float32)
 ns=a*s+beta*b
 _gl.store(NewStream+row*H+c,ns)
 r=_gl.rsqrt(_gl.sum(ns*ns,0)/H+1e-05)
 h=ns*r*pw
 _gl.store(Out+row*H+c,h)
import re as _cx18_re
import hashlib as _cx18_hashlib
_CX18_HELPER=(WGS_part50)
_CX18_CPP='\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_runtime.h>\nvoid recode_cuda(const unsigned char*,unsigned char*,int*,int64_t,int64_t,cudaStream_t);\nstd::vector<torch::Tensor> recode(torch::Tensor src,int64_t piece) {\n TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.scalar_type()==torch::kUInt8,"packed bytes required");\n TORCH_CHECK((piece==8960 || piece==9216) && src.numel()%piece==0,"invalid WGS piece shape");\n auto dst=src.clone();auto bad=torch::zeros({1},src.options().dtype(torch::kInt32));\n recode_cuda(src.data_ptr<unsigned char>(),dst.data_ptr<unsigned char>(),bad.data_ptr<int>(),piece,src.numel()/piece*512,at::cuda::getCurrentCUDAStream());\n return {dst,bad};\n}\n'
_CX18_CUDA=(
r"""#include<cuda_runtime.h>
#include<cstdint>
"""
 + CU_reuse_dq_x18_10
 + r"""__device__ __forceinline__ uint4 x18_encode(const uint4&q) {
uint4 z;
z.x=((q.x&0x80000000u)>>26) ^
((q.x&0x04000000u)>>12) ^
((q.x&0x00004000u)>>10) ^
((q.x&0x04000000u)>>6) ^
(q.x&0x81c081c0u) ^
((q.x&0x00008000u)<<6) ^
((q.x&0x00020002u)<<12) ^
((q.x&0x00004000u)<<16) ^
((q.y&0x081c0800u)>>8) ^
((q.y&0x000001c0u)<<20) ^
((q.z&0x81c081c0u)>>6) ^
((q.w&0x00040000u)>>4) ^
((q.w&0x80c080c0u)>>2) ^
((q.w&0x08080808u)<<2) ^
((q.w&0x00000004u)<<28);
z.y=((q.x&0x20000000u)>>16) ^
((q.x&0x40000000u)>>10) ^
((q.x&0x08000c00u)>>6) ^
(q.x&0x40000000u) ^
((q.x&0x081c0c1cu)<<4) ^
((q.x&0x00002000u)<<16) ^
((q.y&0x81c08000u)>>12) ^
((q.y&0x0000001cu)<<24) ^
((q.z&0x081c081cu)>>2) ^
((q.w&0x30000000u)>>24) ^
((q.w&0x02020202u)<<4) ^
((q.w&0x00203020u)<<8) ^
((q.w&0x00010001u)<<14);
z.z=((q.x&0x20000000u)>>28) ^
((q.x&0x70000000u)>>22) ^
((q.x&0x08000000u)>>18) ^
((q.x&0x00040000u)>>8) ^
((q.x&0x80000000u)>>6) ^
((q.x&0x00040004u)>>2) ^
((q.x&0x00002000u)<<4) ^
((q.x&0x00207020u)<<10) ^
((q.x&0x00000040u)<<20) ^
((q.y&0x02030200u)>>4) ^
(q.y&0x70000000u) ^
((q.y&0x00000400u)<<4) ^
((q.z&0x70000000u)>>26) ^
((q.z&0x00207020u)<<6) ^
((q.w&0x40000000u)>>30) ^
((q.w&0x04000000u)>>26) ^
((q.w&0x02020200u)>>8) ^
((q.w&0x00004000u)>>4) ^
((q.w&0x00004000u)<<2) ^
((q.w&0x00000400u)<<6) ^
((q.w&0x00000100u)<<18) ^
((q.w&0x00000008u)<<22);
z.w=((q.x&0x04000000u)>>18) ^
((q.x&0x00400000u)>>12) ^
((q.x&0x00408040u)>>6) ^
(q.x&0x00020002u) ^
((q.x&0x02030203u)<<6) ^
((q.x&0x00000c00u)<<14) ^
((q.x&0x00000004u)<<24) ^
(q.y&0x00207020u) ^
((q.y&0x04000000u)<<4) ^
((q.y&0x00000003u)<<28) ^
((q.z&0x04000000u)>>22) ^
((q.z&0x02030203u)<<2) ^
((q.z&0x00000400u)<<10) ^
((q.w&0x01000000u)>>14) ^
((q.w&0x08080800u)>>10) ^
((q.w&0x01000100u)>>8) ^
((q.w&0x40100010u)>>4) ^
((q.w&0x00000002u)<<24);
return z;
}
__device__ __forceinline__ void raw_dq(uint32_t q,uint32_t&a,uint32_t&b,uint32_t&c,uint32_t&d) {
constexpr uint32_t M=0x81C081C0u;a=q&M;b=(q*16u)&M;c=__funnelshift_l(q,q,10)&M;
d=((q*64u)&0x80C080C0u)|(__funnelshift_l(q,q,14)&0x01000100u);
}
__global__ void recode_kernel(const unsigned char*src,unsigned char*dst,int*bad,int64_t piece,int64_t n) {
const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
const int64_t off=(i/512)*piece+(i%512)*16;
const uint4 q=__ldg(reinterpret_cast<const uint4*>(src+off));
const uint4 z=x18_encode(q);
bool ok=true;
#pragma unroll
for(int j=0;j<4;++j) {
uint32_t a,b,c,d,e,f,g,h;const uint32_t w=j==0?q.x:j==1?q.y:j==2?q.z:q.w;
raw_dq(w,a,b,c,d);dq_x18(z,j,e,f,g,h);ok&=(a==e&&b==f&&c==g&&d==h);
}
if(!ok)atomicOr(bad,1);
*reinterpret_cast<uint4*>(dst+off)=z;
}
void recode_cuda(const unsigned char*src,unsigned char*dst,int*bad,int64_t piece,int64_t n,cudaStream_t st) {
recode_kernel<<<(unsigned)((n+255)/256),256,0,st>>>(src,dst,bad,piece,n);
}
"""
)
def _cx18_source(source):
 pat='template\\s*<\\s*bool\\s+PB\\s*,\\s*int\\s+NTT\\s*>\\s*__device__\\s+__forceinline__\\s+void\\s+wgs_seg\\s*\\('
 begin=_cx18_re.search(pat,source)
 assert begin is not None,'WGS template missing'
 tail=_cx18_re.search('template\\s*<\\s*bool\\s+PB\\s*>\\s*__device__\\s+__forceinline__\\s+void\\s+wgs_phase\\s*\\(',source[begin.end():])
 assert tail is not None,'WGS phase boundary missing'
 end=begin.end()+tail.start()
 body,count=_cx18_re.subn('dq4\\s*\\(\\s*q\\s*,\\s*r0\\s*,\\s*r1\\s*,\\s*r2\\s*,\\s*r3\\s*\\)\\s*;','dq_x18(cwg, js, r0, r1, r2, r3);',source[begin.start():end])
 assert count==1,'WGS decode replacement must be unique'
 return source[:begin.start()]+_CX18_HELPER+body+source[end:]
class _CX18Node:
 def __init__(self,ext,bank):
  self.ext,self.bank=(ext,bank)
 def __getattr__(self,name):
  return getattr(self.ext,name)
 def okc_run(self,bank,*args):
  return self.ext.okc_run(self.bank,*args)
_cx18_previous_moe=_moe
def _moe(M=None,state=None):
 if isinstance(M,int)and M>=64 and isinstance(state,dict)and(state.get('cx18_node')is not None):
  return state['cx18_node']
 return _cx18_previous_moe(M,state)
_cx18_previous_prepare=prepare
def prepare(weights):
 import threading as _cx18_threads
 import time as _cx18_clock
 started=_cx18_clock.perf_counter()
 built={}
 thread=None
 try:
  sfx=tuple(_MA_SFX_IF_PRMT)if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'],weights['w2_sf'])else()
  if '-DOKC_WGS=1' in tuple(_main_defines(sfx)):
   sc6=bool(SC6_WGS and sfx and _wgs_on()and _sc6_ok(weights['w13_sf'],weights['w2_sf']))
   _MA_ALT_SRCS['codex_wgs_x18']=_CX18_INDEXED_CUDA if sc6 and tuple(_main_defines(sfx))+sfx==('-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1','-DOKC_PRMTSC=1') else _cx18_source(MOE_CUDA_SRC)
   defines=tuple(_main_defines(sfx))+sfx+('@codex_wgs_x18',)+(('-DOKC_SC6W=1',)if sc6 else('-DOKC_SC6OFF=1',))
   def build():
    try:
     tag=_cx18_hashlib.sha256((_CX18_CPP+_CX18_CUDA).encode()).hexdigest()[:12]
     built['encoder']=load_inline(name='codex_wgs_x18_repack_'+tag,cpp_sources=_CX18_CPP,cuda_sources=_CX18_CUDA,functions=['recode'],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False)
     built['ext']=_ma_ext(defines)
     built['sfx'],built['sc6']=(sfx,sc6)
    except Exception as error:
     built['error']=str(error)
   thread=_cx18_threads.Thread(target=build,daemon=True)
   thread.start()
 except Exception as error:
  built['error']=str(error)
 state=_cx18_previous_prepare(weights)
 if not state.get('ma_ok')or '-DOKC_WGS=1' not in tuple(_main_defines(state['ma_sfx'])):
  return state
 try:
  if thread is not None:
   thread.join(max(0.0,285.0-(_cx18_clock.perf_counter()-started)))
  if 'ext' not in built or 'encoder' not in built:
   raise RuntimeError(built.get('error','X18 source build exceeded preparation window'))
  if built['sfx']!=tuple(state['ma_sfx'])or built['sc6']!=bool(_MA_SC6W):
   raise RuntimeError('X18 source configuration differs from prepared weight format')
  bank=list(state['ma_w'])
  piece=8960 if _MA_SC6W else 9216
  for idx in(12,13):
   encoded,bad=built['encoder'].recode(bank[idx],piece)
   if bad.item()!=0:
    raise RuntimeError('X18 complete weight-bit reconstruction failed')
   bank[idx]=encoded
  state['cx18_node']=_CX18Node(built['ext'],bank)
  print('[cx18] exact large-WGS weights prepared; independent builds overlapped',flush=True)
 except Exception as error:
  state.pop('cx18_node',None)
  print('[cx18] retained large-WGS fallback:',str(error)[:300],flush=True)
 return state
FIO_ON=True
FIO_ROWS={'sliding':True,'full':False}
_FIO_REQ=[False]
def _fio_gle_will_run(state,T):
 if not(GLE_T.get(T,GLE_T.get(str(T),False))and GLE_RC.get(T,0)>0 and _pdl(T)and('graft' in state)and state.get('compose_graft_enabled',{}).get(T,True)and(T in SL_TILE_CONFIG)and(T in SL_CLUSTER_CONFIG)):
  return False
 mmp=state.get('mm_pick',{})
 ppick=mmp.get((T,'pr'),mmp.get((_bucket(T),'pr'),False))
 opick=mmp.get((T,'o'),mmp.get((_bucket(T),'o'),False))
 moe=_pick_expert_backend(state['moe_pick'].get(T,state['moe_pick'].get(_bucket(T),'agent')),marlin_available=state['bank']is not None,agent_available=state['ma_ok'])
 gw=state.get('g_preffn')
 return bool(ppick in('bfp','bfpf')and opick=='bfp' and(moe=='agent')and(state.get('bfp')is not None)and(state.get('router_fp32')is not None)and(state.get('router_fp32_ext')is not None)and(gw is not None)and(gw.dtype==torch.bfloat16)and(gw.numel()==HIDDEN)and gw.is_contiguous()and _gle_o_choice(state,T))
def _fio_wants(data,state):
 cfg=data.get('config')if isinstance(data,dict)else None
 if not(FIO_ON and isinstance(cfg,dict)and isinstance(state,dict)and(state.get('fio_ok')is True)and state.get('att_ok')):
  return False
 if not(cfg.get('tokens')==1 and cfg.get('batch')==1 and(cfg.get('q_len')==1)and(cfg.get('page_size')==1)and(GLE_RC.get(1)==8)and FIO_ROWS.get('sliding' if cfg.get('window')else 'full',False)):
  return False
 return bool(_supported7(cfg)and _fio_gle_will_run(state,1))
def _fio_attention(data,state,qkv):
 cfg=data['config']
 pdl={'pdl':_pdl(cfg['batch']*cfg['q_len'])}if ATT_HAS_PDL else{}
 global _PF7
 bst=state.get('bfp')
 _PF7=None
 if bst is not None and 'pooler' in bst.get('sk2',{})and(cfg['batch']*cfg['q_len']in(1,8)):
  _ps=bst['sk2']['pooler'][1]
  if cfg['batch']*cfg['q_len']==1 and cfg.get('window',0)>0 and GLE_FRT and state.get('codex_e3m2') is not None and _fio_gle_will_run(state,1):
   _ps=state['codex_e3m2']['image']
  _PF7=(_ps.data_ptr(),min(4<<20,_ps.numel()*_ps.element_size()))
 out,info=_launch7({'config':cfg,'qkv':qkv,'seq_lens':data['seq_lens'],'cache_loc':data['cache_loc'],'k_cache':data['k_cache'],'v_cache':data['v_cache'],'page_table':data['page_table'],'k_scale':data['k_scale'],'v_scale':data['v_scale']},ffin=True,**pdl)
 _PF7=None
 if info is not None:
  _FIO_CUR[0]=dict(info,qkv=qkv,goff=(cfg['num_q_heads']+2*cfg['num_kv_heads'])*cfg['head_dim'],vs=data['v_scale'])
 return out.view(cfg['batch']*cfg['q_len'],Q_DIM)
_fio_prior_decode_attention7=_decode_attention7
def _decode_attention7(data,state,qkv):
 if _FIO_REQ[0]:
  _FIO_REQ[0]=False
  return _fio_attention(data,state,qkv)
 return _fio_prior_decode_attention7(data,state,qkv)
_fio_prior_kernel_fn=kernel_fn
def kernel_fn(data,state):
 if not _fio_wants(data,state):
  return _fio_prior_kernel_fn(data,state)
 _FIO_REQ[0]=True
 _FIO_CUR[0]=None
 try:
  res=_fio_prior_kernel_fn(data,state)
 finally:
  _FIO_REQ[0]=False
  pend=_FIO_CUR[0]is not None
  _FIO_CUR[0]=None
 if pend:
  raise RuntimeError('FIN-IN-O: the q_len 1 attention left its finalize to the gle o and no gle o took it')
 return res
def _fio_rel(a,b):
 return float((a.float()-b.float()).norm()/b.float().norm().clamp(min=1e-30))
def _fio_selftest(st):
 global GLE_CAPTURE
 if not _fio_gle_will_run(st,1):
  raise RuntimeError('the T-1 call does not take the gle chain')
 dev=st['qkv'].device
 nq=st['qkv'].shape[0]
 g=torch.Generator(device=dev).manual_seed(5150)
 msgs=[]
 try:
  for window,ctx,exact in((2048,40,True),(0,40,True),(2048,3000,False),(0,20000,False)):
   if not FIO_ROWS.get('sliding' if window else 'full',False):
    continue
   cfg=dict(batch=1,q_len=1,tokens=1,num_q_heads=NUM_Q_HEADS,num_kv_heads=NUM_KV_HEADS,head_dim=HEAD_DIM,page_size=1,window=window,rope_theta=ROPE_THETA if window else 0.0,qk_scale_factor=5.4730064863875,sm_scale=0.125,kv_scale=1.0)
   seq=torch.full((1,),ctx,dtype=torch.int32,device=dev)
   pt=torch.arange(ctx+1,dtype=torch.int32,device=dev).view(1,ctx+1)
   loc=torch.full((1,),ctx,dtype=torch.int64,device=dev)
   kc=torch.randn((ctx+1,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn)
   vc=torch.randn((ctx+1,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn)
   qkv=(torch.randn(1,nq,generator=g,device=dev)*0.5).to(torch.bfloat16)
   side={'stream':torch.randn(1,HIDDEN,generator=g,device=dev),'local_start':torch.zeros(1,dtype=torch.int32,device=dev)}
   one=torch.ones((),dtype=torch.float32,device=dev)
   da={'config':cfg,'seq_lens':seq,'cache_loc':loc,'k_cache':kc.clone(),'v_cache':vc.clone(),'page_table':pt,'k_scale':one,'v_scale':one}
   db={**da,'k_cache':kc.clone(),'v_cache':vc.clone()}
   _FIO_CUR[0]=None
   cap_a,cap_b=({},{})
   oa=_fio_prior_decode_attention7(da,st,qkv)
   GLE_CAPTURE=cap_a
   ra=_gle_after_attention(side,st,oa,None,1)
   GLE_CAPTURE=None
   torch.cuda.synchronize()
   ra=tuple((t.clone()for t in ra))
   na={k:cap_a[k].clone()for k in('P','part')}
   ob=_fio_attention(db,st,qkv)
   info=_FIO_CUR[0]
   if info is None:
    raise RuntimeError(f'window {window} ctx {ctx}: the MODE | 16 build did not launch')
   GLE_CAPTURE=cap_b
   rb=_gle_after_attention(side,st,ob,None,1)
   GLE_CAPTURE=None
   if _FIO_CUR[0]is not None:
    raise RuntimeError('the gle o did not take the workspace')
   torch.cuda.synchronize()
   nb={k:cap_b[k].clone()for k in('P','part')}
   nc=info['nc']
   zero=bool((info['wsa'][:nc*1024]==0).all())and bool((info['wsl'][:nc*16]==0).all())
   node_eq={k:bool(torch.equal(na[k],nb[k]))for k in na}
   node_rel={k:_fio_rel(nb[k],na[k])for k in na}
   out_eq=[bool(torch.equal(x,y))for x,y in zip(ra,rb)]
   out_rel=[_fio_rel(y,x)for x,y in zip(ra[:2],rb[:2])]
   fin=all((bool(torch.isfinite(t.float()).all())for t in rb[:2]))and all((bool(torch.isfinite(v.float()).all())for v in nb.values()))
   ok=zero and fin and(max(out_rel)<0.05)and(all(node_eq.values())if exact else max(node_rel.values())<0.01)
   msgs.append(f"{('sliding' if window else 'full')} ctx {ctx} nc {nc}: o node equal {node_eq} rel P {node_rel['P']:.1e}; layer equal {out_eq} rel {out_rel[0]:.1e}/{out_rel[1]:.1e}; ws zero {zero}")
   if not ok:
    raise RuntimeError('; '.join(msgs))
 finally:
  GLE_CAPTURE=None
  _FIO_CUR[0]=None
 return '; '.join(msgs)
_fio_prior_prepare=prepare
def prepare(weights):
 st=_fio_prior_prepare(weights)
 st['fio_ok']=False
 try:
  msg=_fio_selftest(st)
  st['fio_ok']=True
  print(f'[fio] FIN-IN-O on (rows: {sorted((k for k, v in FIO_ROWS.items() if v))}): {msg}',flush=True)
 except Exception as ex:
  st['fio_ok']=False
  print(f"[fio] OFF (the body's finalize): {type(ex).__name__}: {str(ex)[:600]}",flush=True)
 _FIO_CUR[0]=None
 _FIO_REQ[0]=False
 torch.cuda.synchronize()
 return st
import hashlib as _rf_hashlib
import os as _rf_os
import sys as _rf_sys
import tempfile as _rf_tempfile
import threading as _rf_threading
import time as _rf_time
from torch.utils.cpp_extension import load_inline as _rf_cpp_load_inline
def _rf_load_inline(name,cpp_sources,cuda_sources,**kw):
 h=_rf_hashlib.sha1()
 for s in([cpp_sources]if isinstance(cpp_sources,str)else list(cpp_sources))+([cuda_sources]if isinstance(cuda_sources,str)else list(cuda_sources)):
  h.update(s.encode())
  h.update(b'\x00')
 for k in('extra_cflags','extra_cuda_cflags','extra_ldflags','functions','with_cuda'):
  h.update(repr(kw.get(k)).encode())
  h.update(b'\x00')
 h.update(f'{torch.__version__}|{torch.version.cuda}|{_rf_sys.version_info[:2]}'.encode())
 full= f'{name}_{h.hexdigest()[:12]}'
 try:
  root=_rf_os.environ.get('TORCH_EXTENSIONS_DIR')or _rf_os.path.join(_rf_os.path.expanduser('~'),'.cache','torch_extensions', f"py{_rf_sys.version_info[0]}{_rf_sys.version_info[1]}_cu{str(torch.version.cuda).replace('.', '')}")
  bdir=_rf_os.path.join(root,full)
  _rf_os.makedirs(bdir,exist_ok=True)
 except Exception:
  bdir=_rf_tempfile.mkdtemp(prefix=f'{name}_')
 return _rf_cpp_load_inline(name=full,cpp_sources=cpp_sources,cuda_sources=cuda_sources,build_directory=bdir,**kw)
_RF_CUDA=(
(
CU_reuse_ldsm_x4_2
 + CU_reuse_mbar_init_1
 + r"""  """
)
 + CU_shared_309
 + (
CU_reuse_mbar_wait_cluster_12
 + CU_reuse_okc_spin_trap_34
 + CU_reuse_tma_load_2d_pol_0
)
 + CU_shared_245
 + r"""void sk2_set_pdl_rf(int64_t n) { g_sk2_pdl=(int)n; }
"""
 + CU___launch_bounds___142
 + r"""sk2_kernel_rf227bcb6d54dd(const __grid_constant__ CUtensorMap xmap,const uint8_t*__restrict__ Ws,
"""
 + CU_shared_55
 + r"""constexpr int WBP=NW*UPW*NT*TU;
constexpr int WBY=WBP+(FUSE ? NW*512 : 0);
"""
 + CU_shared_59
 + r"""float*rbuf=reinterpret_cast<float*>(ptab_s+pmax)+32;
"""
 + CU_shared_130
 + r"""constexpr int NSTR=0;
static_assert(!FUSE||(COMP&&CL==1&&UPW==1&&UPS==8&&NW==8),"sk2 fused (fold): the pooler config only");
"""
 + CU_shared_19
 + r"""{
mbar_expect_tx(full0+8*slot,((dgv&4) ? 0 : XBYr)+WBY);
bulk_g2s(s0+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*slot);
if (!(dgv&4)) tma_load_3d(s0,&xmap,full0+8*slot,0,0,(gs0+st)*UPS);
"""
 + CU_shared_119
 + CU_shared_38
 + r"""float accr[FUSE ? MT : 1][4];
#pragma unroll
for (int mt=0; mt<(FUSE ? MT : 1); ++mt) accr[mt][0]=accr[mt][1]=accr[mt][2]=accr[mt][3]=0.f;
"""
 + CU_shared_23
 + r"""uint32_t brf[FUSE ? 8 : 1];
if constexpr (FUSE) {
const uint32_t ar=lane<16 ? s0+XBY+WBP+warp*512+lane*16 : zrow;
const uint32_t ar2=lane<16 ? ar+256 : zrow;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(brf[0]),"=r"(brf[1]),"=r"(brf[2]),"=r"(brf[3]) : "r"(ar));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(brf[4]),"=r"(brf[5]),"=r"(brf[6]),"=r"(brf[7]) : "r"(ar2));
}
"""
 + CU_shared_255
 + r"""}
if constexpr (FUSE) {
#pragma unroll
for (int j=0; j<4; ++j)
#pragma unroll
for (int mt=0; mt<MT; ++mt)
mma_bf16(accr[mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],brf[2*j],brf[2*j+1]);
"""
 + CU_shared_54
 + r"""if constexpr (FUSE) {
if ((st&3)==3) {
if (t4<2) {
#pragma unroll
for (int mt=0; mt<MT; ++mt) {
float*rp=rbuf+(((st>>2)*WSK+wk)*TOKS+mt*16+g)*4+2*t4;
*reinterpret_cast<float2*>(rp)=make_float2(accr[mt][0],accr[mt][1]);
*reinterpret_cast<float2*>(rp+32)=make_float2(accr[mt][2],accr[mt][3]);
}
}
#pragma unroll
for (int mt=0; mt<MT; ++mt) accr[mt][0]=accr[mt][1]=accr[mt][2]=accr[mt][3]=0.f;
}
}
"""
 + CU_shared_300
 + CU_shared_10
 + r"""if constexpr (FUSE) {
const int i=tid-(NC-8*M);
const int o=i>>2,tok=o>>1,r=o&1;
float v=0.f;
if (i>=0) {
const float*rp=rbuf+((i&3)*WSK*TOKS+tok)*4+r;
#pragma unroll
for (int w=0; w<WSK; ++w) v+=rp[w*TOKS*4]+rp[w*TOKS*4+2];
}
const float v1=__shfl_down_sync(0xffffffffu,v,1);
const float v2=__shfl_down_sync(0xffffffffu,v,2);
const float v3=__shfl_down_sync(0xffffffffu,v,3);
if (i>=0&&(i&3)==0) outr[(size_t)tok*256+cta*2+r]=((v+v1)+v2)+v3;
}
"""
 + CU_shared_162
 + r"""bool FUSE=false>
static void launch_sk2_rf227bcb6d54dd(const at::Tensor&Ws,const at::Tensor&x,at::Tensor&out,const at::Tensor&ptab,
"""
 + CU_shared_179
 + r"""constexpr int WBY=NW*UPW*NT*TU+(FUSE ? NW*512 : 0);
"""
 + CU_shared_167
 + r"""(CL>1 ? (size_t)(CL-1)*WSK*TOKS*RP*4 : 0)+(size_t)pmax*8+128+
(FUSE ? (size_t)64*WSK*TOKS : 0);
auto go=[&](auto pkc) {
constexpr bool PK=decltype(pkc)::value;
auto kern=sk2_kernel_rf227bcb6d54dd<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,COMP,HL,NACC,CL,OutT,PK,FUSE>;
"""
 + CU_shared_26
 + r"""void sk2f_rf(at::Tensor Ws,at::Tensor Wsr,at::Tensor x,at::Tensor out,at::Tensor outr,at::Tensor ptab,int64_t pmax,
int64_t base4,at::Tensor part,at::Tensor rcnt,int64_t M,int64_t tokr) {
if (tokr == 16) { launch_sk2_rf227bcb6d54dd<1,16,4,1,8,1,4, true, false, 2, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }
if (tokr == 32) { launch_sk2_rf227bcb6d54dd<2,32,4,1,8,1,3, true, false, 2, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }
TORCH_CHECK(false,"sk2f: no config");
}
void sk2_rf227bcb6d54dd(at::Tensor Ws,at::Tensor x,at::Tensor out,at::Tensor ptab,int64_t pmax,int64_t base4,
int64_t M,int64_t N,int64_t K,int64_t cfg,int64_t tokr,int64_t dg,at::Tensor dbgt) {
unsigned long long*dbg=dbgt.numel()>=8192+3*1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
TORCH_CHECK(false,"sk2: no config");
}
"""
)
_RF_CPP='void sk2f_rf(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,\n             int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);\nvoid sk2_set_pdl_rf(int64_t n);\n'
_RF_BUILD={'thread':None,'ext':None,'err':None,'s':0.0}
def _rf_build():
 t0=_rf_time.perf_counter()
 try:
  _RF_BUILD['ext']=_rf_load_inline('proj_dl_rfold','#include <torch/extension.h>\n'+_RF_CPP,cuda_sources=_RF_CUDA,functions=['sk2f_rf','sk2_set_pdl_rf'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False)
 except Exception as exc:
  _RF_BUILD['err']= f'{type(exc).__name__}: {str(exc)[:600]}'
 _RF_BUILD['s']=_rf_time.perf_counter()-t0
def _rf_start_build():
 if _RF_BUILD.get('thread')is None:
  th=_rf_threading.Thread(target=_rf_build,name='rf-build',daemon=True)
  _RF_BUILD['thread']=th
  th.start()
_rf_start_build()
def _rf_fragments(rs):
 dev=rs.device
 assert rs.dtype==torch.uint8 and rs.numel()==16*32*8*2048,(rs.dtype,tuple(rs.shape))
 src=rs.reshape(16,32,8,2,32,2,16).permute(1,3,4,0,2,5,6)
 c=torch.arange(128,device=dev).view(128,1,1)
 n=torch.arange(4,device=dev).view(1,4,1)
 t=torch.arange(4,device=dev).view(1,1,4)
 g=src[(c>>2).expand(128,4,4),(n>>1).expand(128,4,4),((2*(c&3)+(n&1))*4+t).expand(128,4,4)]
 return g.permute(3,0,4,5,1,2,6).reshape(16,128,4096).contiguous()
def _rf_run(x,state,rf):
 m=x.shape[0]
 ci,stream,tab,pmax,b4,n_rows=state['sk2']['pooler']
 out=torch.empty((m,4096),dtype=torch.bfloat16,device=x.device)
 outr=torch.empty((m,256),dtype=torch.float32,device=x.device)
 ext=rf['ext']
 ext.sk2_set_pdl_rf(bfp_SK2_PDL)
 ext.sk2f_rf(rf['stream'],rf['stream'],x,out,outr,tab,pmax,b4,rf['part'],rf['cnt'],m,bfp__sk2_tokr(m))
 return(out,outr)
def _rf_selftest(bst,rf):
 dev=rf['stream'].device
 gen=torch.Generator(device=dev)
 gen.manual_seed(1380339532)
 exact,msgs=(True,[])
 for m in(16,32,9,24):
  x=(torch.randn((m,8192),generator=gen,device=dev)*0.1).to(torch.bfloat16)
  pa,la=_rf_prior_fused_pooler_router(x,bst)
  pb,lb=_rf_run(x,bst,rf)
  torch.cuda.synchronize()
  if not torch.equal(pa,pb):
   raise RuntimeError(f"m {m}: the pooler output differs from the body's (max |d| {float((pa.float() - pb.float()).abs().max()):.3e})")
  if not bool(torch.isfinite(lb).all()):
   raise RuntimeError(f'm {m}: the router output is not finite')
  d,s=(float((la-lb).abs().max()),float(la.abs().max()))
  if d>1e-06*s:
   raise RuntimeError(f'm {m}: the router output max |d| {d:.3e} against max |ref| {s:.3e}')
  same=bool(torch.equal(la,lb))
  exact=exact and same
  msgs.append(f"m {m} {('equal' if same else f'max |d| {d:.1e}')}")
 return("self-test vs the body's node: pooler equal; router "+', '.join(msgs),exact)
_rf_prior_fused_pooler_router=bfp_fused_pooler_router
def bfp_fused_pooler_router(x,state):
 rf=state.get('rf')if isinstance(state,dict)else None
 if rf is not None and x.dim()==2 and(9<=x.shape[0]<=32)and(x.shape[1]==8192)and(x.dtype==torch.bfloat16)and x.is_contiguous():
  return _rf_run(x,state,rf)
 return _rf_prior_fused_pooler_router(x,state)
def _rf_prepare(st):
 t0=_rf_time.perf_counter()
 bst=st.get('bfp')if isinstance(st,dict)else None
 if isinstance(bst,dict):
  bst.pop('rf',None)
 try:
  if not(isinstance(bst,dict)and bst.get('sm90')and('pooler' in bst.get('sk2',{}))and('router' in bst.get('sk2',{}))):
   raise RuntimeError('no sk2 pooler / router state')
  th=_RF_BUILD.get('thread')
  if th is not None:
   th.join()
  ext=_RF_BUILD.get('ext')
  if ext is None:
   raise RuntimeError(f"no TU ({_RF_BUILD.get('err')})")
  pstream=bst['sk2']['pooler'][1]
  assert pstream.dtype==torch.uint8 and pstream.numel()==16*128*24576,(pstream.dtype,tuple(pstream.shape))
  stream=torch.cat([pstream.reshape(16,128,24576),_rf_fragments(bst['sk2']['router'][1])],dim=2).contiguous()
  dev=stream.device
  rf={'ext':ext,'stream':stream,'part':torch.zeros(8,dtype=torch.float32,device=dev),'cnt':torch.zeros(8,dtype=torch.int32,device=dev)}
  msg,exact=_rf_selftest(bst,rf)
  rf['bit_identical']=exact
  bst['rf']=rf
  print(f"[rf] ROUTER-FOLD owns the fused pooler + router at T 9..32 (stream {tuple(stream.shape)}, {stream.numel()} B; {msg}; TU {_RF_BUILD['s']:.1f} s; prepare {_rf_time.perf_counter() - t0:.1f} s)",flush=True)
 except Exception as exc:
  if isinstance(bst,dict):
   bst.pop('rf',None)
  print(f"[rf] ROUTER-FOLD off ({type(exc).__name__}: {str(exc)[:400]}): the body's fused pooler + router serves",flush=True)
 torch.cuda.synchronize()
_rf_prior_prepare=prepare
def prepare(weights):
 st=_rf_prior_prepare(weights)
 _rf_prepare(st)
 return st
RQ_USE.discard(('qkv',128))
RQ_USE.discard(('qkv',256))
_TSR_NATIVE=(
r"""















#define TSR_FORM 1
#define TSR_UNRP4 1
#define TSR_ARVREL 0
#define TSR_STAMPS 0
#ifndef TSR_FORM
#define TSR_FORM 1
#endif
#ifndef TSR_UNRP4
#define TSR_UNRP4 1
#endif
#ifndef TSR_STAMPS
#define TSR_STAMPS 0
#endif
#ifndef TSR_WAITVOTE
#define TSR_WAITVOTE 0
#endif
#ifndef TSR_ARVREL
#define TSR_ARVREL 0
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>
#include <cstring>
#define TSR_ST (at::cuda::getCurrentCUDAStream().stream())
#define TSR_DEVI __device__ __forceinline__
namespace okc_tsr {
static inline void check(cudaError_t e) { TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e)); }

TSR_DEVI unsigned smid_u32() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
TSR_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TSR_DEVI unsigned dyn_smem_size() { unsigned r; asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(r)); return r; }
TSR_DEVI void mbar_init(uint32_t a, unsigned count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory"); }
TSR_DEVI void mbar_expect_tx(uint32_t a, unsigned bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }
TSR_DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
TSR_DEVI void named_bar_128() { asm volatile("bar.sync 1, 128;" ::: "memory"); }

TSR_DEVI void mbar_wait(uint32_t a, unsigned parity) {
""" +
CUDA_TPL_57 +
r"""}


TSR_DEVI void mbar_wait_wg(uint32_t a, unsigned parity) {
#if TSR_WAITVOTE
  asm volatile("{\n.reg .pred p, q;\nTSRWAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\nvote.sync.all.pred q, p, 0xffffffff;\n@!q bra TSRWAIT;\n}" :: "r"(a), "r"(parity) : "memory");
#else
""" +
CUDA_TPL_57 +
r"""#endif
}

TSR_DEVI void mbar_wait_tied(uint32_t a, unsigned parity, uint64_t d0, uint64_t d1) {
#if TSR_WAITVOTE
  asm volatile("{\n.reg .pred p, q;\nTSRWAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\nvote.sync.all.pred q, p, 0xffffffff;\n@!q bra TSRWAIT;\n}" :: "r"(a), "r"(parity), "l"(d0), "l"(d1) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nTSRWAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra TSRWAIT;\n}" :: "r"(a), "r"(parity), "l"(d0), "l"(d1) : "memory");
#endif
}
TSR_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
TSR_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#if TSR_ARVREL
TSR_DEVI void cluster_arrive_post_init() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
#else
TSR_DEVI void cluster_arrive_post_init() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
#endif
TSR_DEVI void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
TSR_DEVI uint32_t mapa_u32(uint32_t a, unsigned rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
TSR_DEVI void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  """ +
CUDA_TPL_46 +
r"""               :: "r"(raddr), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)), "r"(__float_as_uint(d)), "r"(rbar) : "memory"); }
TSR_DEVI float4 lds_f4(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory"); return v; }
TSR_DEVI uint4 lds_u4(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }
TSR_DEVI void stmatrix_x2_trans(uint32_t a, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(a), "r"(r0), "r"(r1) : "memory"); }

TSR_DEVI uint32_t pack_bf16x2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TSR_DEVI void stg128(void* p, uint4 v) { asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
TSR_DEVI void tma2d_hint(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory"); }
TSR_DEVI uint64_t policy_ef() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
TSR_DEVI uint64_t policy_el() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }

TSR_DEVI uint64_t make_desc_sw(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)64 << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
TSR_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
TSR_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> TSR_DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> TSR_DEVI void wgmma_ss(float* d, uint64_t da, uint64_t db, uint32_t scale_d);
template <> TSR_DEVI void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  (void)scale_d;
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}


constexpr int ROWS = 64, TOK = 128, SPLIT = 3;
constexpr int STAGES = 8, LAG = 2;
constexpr int WTILE = ROWS * 128, XTILE = TOK * 128;   
constexpr int SBW = WTILE, SB = WTILE + XTILE;         
constexpr int RING = STAGES * SB;
constexpr int NCHUNK = TOK / 8, MAXOWN = (NCHUNK + SPLIT - 1) / SPLIT;   
constexpr int RECV_BYTES = 2 * MAXOWN * 128 * 16;      
constexpr int RECV_OFF = RING;
constexpr int BARS_OFF = RING + RECV_BYTES, BARS_BYTES = 8 * (2 * STAGES + 1);
constexpr int IMG_PITCH = 144;                         
constexpr int NACC = TOK / 2;
static_assert(TOK * IMG_PITCH <= SB, "the epilogue image fits one drained stage");

__global__ void __launch_bounds__(256) tsr_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
                                                  __nv_bfloat16* __restrict__ out, int ldo, int kblocks, unsigned long long* stamps) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  """ +
CUDA_TPL_91 +
r"""#if TSR_STAMPS
  unsigned long long t_loop = 0;
#endif
  const uint32_t base = (smem_u32(smem) + 1023u) & ~1023u;
  const uint32_t fb = base + (uint32_t)BARS_OFF, eb = fb + 8u * STAGES, rb = eb + 8u * STAGES;
  const int b = (int)blockIdx.x;
  const int g = b / SPLIT;
  const int r = b % SPLIT;
  const int kb0 = (kblocks * r) / SPLIT, kb1 = (kblocks * (r + 1)) / SPLIT;
  const int NSTG = kb1 - kb0;
  const int row0 = ROWS * g;
  const int own = (NCHUNK - r + SPLIT - 1) / SPLIT;
  if (base - smem_u32(smem) + (uint32_t)(RING + RECV_BYTES + BARS_BYTES) > dyn_smem_size()) __trap();
  
  auto issue = [&](int j, uint64_t pef, uint64_t pel) {
    const int s = j & (STAGES - 1);
    const int kc = 64 * (kb0 + j);
    const uint32_t st = base + (uint32_t)(s * SB);
    mbar_expect_tx(fb + 8u * s, (unsigned)SB);
    tma2d_hint(st, &wmap, kc, row0, fb + 8u * s, pef);
    tma2d_hint(st + (uint32_t)SBW, &xmap, kc, 0, fb + 8u * s, pel);
  };
  if (tid == 128) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(fb + 8u * s, 1u); mbar_init(eb + 8u * s, 4u); }
    mbar_init(rb, 1u);
    mbar_expect_tx(rb, (unsigned)(2 * own * 128 * 16));   
    fence_proxy_async();
    fence_barrier_init();
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    {
      const uint64_t pef = policy_ef(), pel = policy_el();
#pragma unroll
      for (int j = 0; j < STAGES; ++j) if (j < NSTG) issue(j, pef, pel);
    }
  }
  __syncthreads();
  cluster_arrive_post_init();      
  if (warp >= 4) {
    if (warp == 4 && lane == 0) {
      const uint64_t pef = policy_ef(), pel = policy_el();
#if TSR_UNRP4
#pragma unroll 4
#endif
      for (int j = STAGES; j < NSTG; ++j) {
        mbar_wait(eb + 8u * (uint32_t)(j & (STAGES - 1)), (unsigned)(((j / STAGES) - 1) & 1));
        issue(j, pef, pel);
      }
    }
    __syncwarp();
    cluster_wait_acquire();
    return;
  }
  
  
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) asm volatile("mov.b32 %0, 0;" : "=f"(acc[i]));
#pragma unroll
  for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
  {
    constexpr uint64_t DSTEP = (uint64_t)(SB >> 4);                    
    constexpr uint64_t DWRAP = (uint64_t)(STAGES - 1) * DSTEP;
    const uint64_t dw0 = make_desc_sw(base), dx0 = make_desc_sw(base + (uint32_t)SBW);
#if TSR_FORM == 1
    uint32_t fbar = fb;
    unsigned ph = 0u;
    uint64_t dw = dw0, dx = dx0;
    int s = 0;
#endif
#pragma unroll 1
    for (int j = 0; j < NSTG; ++j) {
#if TSR_FORM == 1
      mbar_wait_wg(fbar, ph);
#else
      const uint32_t soff = (uint32_t)(j & (STAGES - 1)) * (uint32_t)SB;
      const unsigned ph = (unsigned)((j / STAGES) & 1);
      const uint64_t dw = dw0 + (uint64_t)(soff >> 4), dx = dx0 + (uint64_t)(soff >> 4);
#if TSR_FORM == 2
      mbar_wait_tied(fb + 8u * (uint32_t)(j & (STAGES - 1)), ph, dw, dx);
#else
      mbar_wait_wg(fb + 8u * (uint32_t)(j & (STAGES - 1)), ph);
#endif
#endif
#pragma unroll
      for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
      wgmma_fence();
#pragma unroll
      for (int u = 0; u < 4; ++u) wgmma_ss<TOK>(acc, dw + (uint64_t)(2 * u), dx + (uint64_t)(2 * u), 1u);
      wgmma_commit();
      wgmma_wait<LAG>();
#pragma unroll
      for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
      {
        const int done = j - LAG;
        if (done >= 0 && done + STAGES < NSTG) { if (lane == 0) mbar_arrive(eb + 8u * (uint32_t)(done & (STAGES - 1))); }
      }
#if TSR_FORM == 1
      if (s == STAGES - 1) { s = 0; ph ^= 1u; fbar = fb; dw -= DWRAP; dx -= DWRAP; }
      else { ++s; fbar += 8u; dw += DSTEP; dx += DSTEP; }
#endif
    }
  }
  wgmma_wait<0>();
#pragma unroll
  for (int i = 0; i < NACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
#if TSR_STAMPS
#endif
  
  cluster_wait_acquire();
#pragma unroll
  for (int j = 0; j < NCHUNK; ++j) {
    const int dst = j % SPLIT;
    if (dst != r) {
      const int src = (r < dst) ? r : r - 1;
      const uint32_t la = base + (uint32_t)(RECV_OFF + ((src * MAXOWN + j / SPLIT) * 128 + tid) * 16);
      st_async_v4(mapa_u32(la, (unsigned)dst), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], mapa_u32(rb, (unsigned)dst));
    }
  }
  mbar_wait_wg(rb, 0u);
  
  const uint32_t img = base;
  const int q8 = lane & 7, half = (lane >> 3) & 1;
#pragma unroll
  for (int j = 0; j < NCHUNK; ++j) {
    if (j % SPLIT == r) {
      const int slot = j / SPLIT;
      const uint32_t a0 = base + (uint32_t)(RECV_OFF + (slot * 128 + tid) * 16);
      const float4 p = lds_f4(a0), q = lds_f4(a0 + (uint32_t)(MAXOWN * 128 * 16));
      float4 s;
      if (r == 0) { s.x = (acc[4 * j] + p.x) + q.x; s.y = (acc[4 * j + 1] + p.y) + q.y; s.z = (acc[4 * j + 2] + p.z) + q.z; s.w = (acc[4 * j + 3] + p.w) + q.w; }
      else if (r == 1) { s.x = (p.x + acc[4 * j]) + q.x; s.y = (p.y + acc[4 * j + 1]) + q.y; s.z = (p.z + acc[4 * j + 2]) + q.z; s.w = (p.w + acc[4 * j + 3]) + q.w; }
      else { s.x = (p.x + q.x) + acc[4 * j]; s.y = (p.y + q.y) + acc[4 * j + 1]; s.z = (p.z + q.z) + acc[4 * j + 2]; s.w = (p.w + q.w) + acc[4 * j + 3]; }
      acc[4 * j] = s.x; acc[4 * j + 1] = s.y; acc[4 * j + 2] = s.z; acc[4 * j + 3] = s.w;
    }
  }
  named_bar_128();
#pragma unroll
  for (int j = 0; j < NCHUNK; ++j) {
    if (j % SPLIT == r) {
      const uint32_t lo = pack_bf16x2(acc[4 * j], acc[4 * j + 1]), hi = pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]);
      stmatrix_x2_trans(img + (uint32_t)((8 * j + q8) * IMG_PITCH + (16 * warp + 8 * half) * 2), lo, hi);
    }
  }
  named_bar_128();
  
  for (int qq = tid; qq < own * 64; qq += 128) {
    const int tok = 8 * (r + SPLIT * (qq >> 6)) + ((qq >> 3) & 7), c0 = (qq & 7) * 8;
    const uint4 v = lds_u4(img + (uint32_t)(tok * IMG_PITCH + c0 * 2));
    stg128(out + (size_t)tok * (size_t)ldo + (size_t)(row0 + c0), v);
  }
#if TSR_STAMPS
#endif
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* p = nullptr; cudaDriverEntryPointQueryResult q;
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(e == cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr, "cuTensorMapEncodeTiled lookup failed");
    fn = (EncodeTiledFn)p;
  }
  return fn;
}

static void encode_map2(CUtensorMap* mp, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  cuuint64_t gdim[2] = {cols, rows};
  cuuint64_t gstride[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_fn()(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), gdim, gstride, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

struct MapSlot { const void* ptr = nullptr; uint64_t rows = 0, cols = 0; uint32_t box = 0; alignas(64) CUtensorMap mp; };
static const CUtensorMap& map_for(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  static MapSlot slots[16];
  static int next = 0;
  for (int i = 0; i < 16; ++i)
    if (slots[i].ptr == ptr && slots[i].rows == rows && slots[i].cols == cols && slots[i].box == box_rows) return slots[i].mp;
  MapSlot& s = slots[next]; next = (next + 1) & 15;
  encode_map2(&s.mp, ptr, rows, cols, box_rows);
  s.ptr = ptr; s.rows = rows; s.cols = cols; s.box = box_rows;
  return s.mp;
}


static size_t smem_of() { return (size_t)BARS_BYTES + (size_t)RING + RECV_BYTES; }
static int g_max_clusters = -2;

static cudaLaunchConfig_t launch_cfg(int grid, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem_of();
  cfg.stream = TSR_ST;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = SPLIT; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 2;
  return cfg;
}
static const void* kernel_of() { return (const void*)tsr_kernel; }


std::vector<int64_t> tsr_setup(int64_t groups, int64_t red) {
  TORCH_CHECK(red == 0, "tsr: red 0 only in this TU");
  const void* k = kernel_of();
  cudaFuncAttributes fa; check(cudaFuncGetAttributes(&fa, k));
  check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_of()));
  check(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = launch_cfg((int)groups * SPLIT, attr);
  int n = -1;
  if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; }
  g_max_clusters = n;
  const int64_t knobs = 4000000 + TSR_ARVREL * 1000000 + TSR_WAITVOTE * 100000 + TSR_FORM * 1000 + TSR_UNRP4 * 10 + TSR_STAMPS;
  return {(int64_t)fa.numRegs, (int64_t)fa.localSizeBytes, (int64_t)smem_of(), (int64_t)n, (int64_t)fa.maxThreadsPerBlock, knobs};
}


void tsr_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets, int64_t red) {
  TORCH_CHECK(red == 0, "tsr: red 0 only in this TU");
  TORCH_CHECK(x.is_cuda() && W.is_cuda() && out.is_cuda(), "tsr: CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && W.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16, "tsr: bf16");
  TORCH_CHECK(x.is_contiguous() && W.is_contiguous() && out.is_contiguous(), "tsr: contiguous");
  TORCH_CHECK(x.dim() == 2 && W.dim() == 2 && out.dim() == 2, "tsr: 2-D");
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)W.size(0);
  TORCH_CHECK(M == TOK && (int)W.size(1) == K && (int)out.size(0) == M && (int)out.size(1) == N, "tsr: shapes");
  TORCH_CHECK(K % 64 == 0 && K / 64 >= 3 && N % ROWS == 0 && N >= ROWS, "tsr: K a multiple of 64, N a multiple of 64");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15u) == 0 && ((uintptr_t)W.data_ptr() & 15u) == 0 && ((uintptr_t)out.data_ptr() & 15u) == 0, "tsr: 16-B alignment");
  const int groups = N / ROWS;
  TORCH_CHECK(g_max_clusters >= groups, "tsr: setup not run or the grid does not place in one wave");
  alignas(64) CUtensorMap wml = map_for(W.data_ptr(), (uint64_t)N, (uint64_t)K, (uint32_t)ROWS);
  alignas(64) CUtensorMap xml = map_for(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)TOK);
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ldo = N, kblocks = K / 64;
  unsigned long long* stp = nullptr;
#if TSR_STAMPS
  TORCH_CHECK(ws.is_cuda() && ws.numel() * (int64_t)ws.element_size() >= (int64_t)groups * SPLIT * 4 * 4 * 8, "tsr: the stamps buffer (ws) is too small");
  stp = reinterpret_cast<unsigned long long*>(ws.data_ptr());
#endif
  void* args[] = {&wml, &xml, &op, &ldo, &kblocks, &stp};
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = launch_cfg(groups * SPLIT, attr);
  const cudaError_t e = cudaLaunchKernelExC(&cfg, kernel_of(), args);
  TORCH_CHECK(e == cudaSuccess, "tsr launch failed: ", cudaGetErrorString(e));
}
}  

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("tsr_setup", &okc_tsr::tsr_setup); m.def("tsr_run", &okc_tsr::tsr_run); }
"""
)
_TSR_BUILD={}
def _tsr_build():
 try:
  from torch.utils.cpp_extension import load_inline
  _TSR_BUILD['ext']=load_inline(name='codex_decode_m128_tsr_'+__import__('hashlib').sha256(_TSR_NATIVE.encode()).hexdigest()[:12],cpp_sources='',cuda_sources=_TSR_NATIVE,functions=None,with_cuda=True,verbose=True,extra_cuda_cflags=['-O3','-std=c++20','-gencode','arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr','-DNDEBUG','-Xptxas=-v'])
 except Exception as exc:
  _TSR_BUILD['error']=str(exc)
_tsr_prior_prepare=prepare
def prepare(weights):
 start=_rq_time.time()
 thread=threading.Thread(target=_tsr_build,daemon=True)
 thread.start()
 st=_tsr_prior_prepare(weights)
 thread.join(max(0.0,280.0-(_rq_time.time()-start)))
 ext=_TSR_BUILD.get('ext')
 if ext is None:
  print('[TSR] stable cuBLAS fallback:',str(_TSR_BUILD.get('error','build deadline'))[:200],flush=True)
  return st
 try:
  w=st['qkv']
  if w.dtype!=torch.bfloat16 or tuple(w.shape)!=(2304,8192) or not w.is_contiguous():
   return st
  setup=list(ext.tsr_setup(36,0))
  if setup[1]!=0 or setup[3]<36:
   return st
  ws=torch.empty(1,device=w.device)
  tickets=torch.empty(36,device=w.device,dtype=torch.int32)
  x=torch.randn((128,8192),device=w.device,dtype=torch.bfloat16)
  y=torch.empty((128,2304),device=w.device,dtype=torch.bfloat16)
  ext.tsr_run(x,w,y,ws,tickets,0)
  ref=(x.float()@w.float().T).to(torch.bfloat16)
  error=(y.float()-ref.float()).norm()/ref.float().norm().clamp(min=1e-30)
  if bool(torch.isfinite(y).all()) and float(error)<0.004:
   st['tsr_qkv128']=(ext,w,ws,tickets)
   print('[TSR] exact BF16 weights, FP32 cluster reduction, QKV128 ready',setup,flush=True)
  else:
   print('[TSR] stable cuBLAS fallback: selftest error',float(error),flush=True)
 except Exception as exc:
  print('[TSR] stable cuBLAS fallback:',str(exc)[:200],flush=True)
 return st
_tsr_prior_rq_gemm=_rq_gemm
def _rq_gemm(state,name,x,T):
 p=state.get('tsr_qkv128') if state is not None and name=='qkv' and T==128 else None
 if p is not None and x.dtype==torch.bfloat16 and tuple(x.shape)==(128,8192) and x.is_contiguous():
  ext,w,ws,tickets=p
  out=torch.empty((128,2304),device=x.device,dtype=torch.bfloat16)
  ext.tsr_run(x,w,out,ws,tickets,0)
  return out
 return _tsr_prior_rq_gemm(state,name,x,T)
_OL_TRANSFER_CUDA=(
r"""#include<cuda.h>
#include<cuda_runtime.h>
#include<cuda_bf16.h>
#include<stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void*p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void*map,int row,int kb,uint32_t b,uint64_t p) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
OD void ol_mma128(float*a,uint64_t w,uint64_t x) {
asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
const uint8_t*w,__nv_bfloat16*out,int m) {
constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
constexpr int WAIT=(BN==128&&BK==64&&ST==9&&PIPE==3&&PACK==1&&HINT==1&&TW==1)?3:1;
constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
extern __shared__ __align__(1024) uint8_t sm[];
uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
uint64_t pw,px;
if constexpr(HINT) {
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
} else {
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
}
auto load=[&](int i) {
int s=i%ST;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
if constexpr(PACK==1) {
const uint8_t*src=w+((long)nt*IT+i)*AB;
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
} else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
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
for(int i=0;i<ST&&i<IT;i++) load(i);
}
__syncthreads();
if((PIPE&2)&&tid>=CT) {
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
""" +
CUDA_TPL_104 +
r"""asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int kk=0;kk<BK/16;kk++) {
uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(TW==1?0:(tid/128)*BN*128)+(kk%4)*32);
if constexpr(BN==128) ol_mma128(a,aw,ax);
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(WAIT) : "memory");
else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
""" +
CUDA_TPL_104 +
r"""int done=i-((PIPE&1)?WAIT:0);
if(done>=0&&done+ST<IT&&tid%128==0) {
if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
else load(done+ST);
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
""" +
CUDA_TPL_104 +
r"""asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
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
if(mt*T+token<m)*(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
}
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap*tm,const void*ptr,int rows,int box,int bk,bool tiled=false) {
static OLEncode encode=nullptr;
if(!encode) {
cudaDriverEntryPointQueryResult q;
auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
if(rc!=cudaSuccess||!encode) return-100;
}
uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
constexpr int T=BN*TW,R=PACK==2?32:64;
constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
static bool configured_olwait3=false;
if(!configured_olwait3) {
int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
configured_olwait3=true;
}
if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
CUtensorMap tw,tx;
int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
switch(id) {case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query);
case 1: return ol_launch_t<128,64,5,3,1,1,2>(x,w,out,m,stream,query);
case 2: return ol_launch_t<128,64,8,3,1,1,1>(x,w,out,m,stream,query);
case 3: return ol_launch_t<128,64,9,3,1,1,1>(x,w,out,m,stream,query); default:return-99;}
}
"""
)
import triton.experimental.gluon as glx
import triton.experimental.gluon.language as gl
from triton.language.extra.cuda import gdc_wait,gdc_launch_dependents
@glx.jit
def _transfer_padded_boundary(Branch,Stream,PostW,PreW,Alpha,Beta,Out,NewStream,
                    H:gl.constexpr,F:gl.constexpr,LD:gl.constexpr,NW:gl.constexpr):
    gdc_wait()
    gdc_launch_dependents()
    row=gl.program_id(0)
    c=gl.arange(0,H,layout=gl.BlockedLayout([4],[32],[NW],[0]))
    b=gl.load(Branch+row*LD+c,c<F,0).to(gl.float32)
    w=gl.load(PostW+c).to(gl.float32)
    b=(b*w).to(gl.bfloat16).to(gl.float32)
    r=gl.rsqrt(gl.sum(b*b,0)/H+1e-8)
    b=(b*r).to(gl.bfloat16).to(gl.float32)
    a=gl.load(Alpha+c); beta=gl.load(Beta+c); s=gl.load(Stream+row*H+c)
    ns=a*s+beta*b
    gl.store(NewStream+row*H+c,ns)
    r=gl.rsqrt(gl.sum(ns*ns,0)/H+1e-5)
    w=gl.load(PreW+c).to(gl.float32)
    gl.store(Out+row*H+c,ns*r*w)
RQ_USE.add(('qkv',32))
import hashlib as _transfer_hashlib
_transfer_prepare=prepare
_transfer_dense=dense
_transfer_bfp=_bfp_gemm
_transfer_rq=_rq_gemm
_transfer_boundary=_graft_boundary
_ol_transfer_mod=None
def prepare(weights):
 global _ol_transfer_mod
 import threading
 from torch.utils.cpp_extension import load_inline
 def build():
  global _ol_transfer_mod
  try:
   _ol_transfer_mod=load_inline('decode_ol128_'+_transfer_hashlib.sha256(_OL_TRANSFER_CUDA.encode()).hexdigest()[:16],cpp_sources='#include <stdint.h>\n#include <pybind11/pybind11.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n',cuda_sources=_OL_TRANSFER_CUDA,functions=['ol_launch'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a'],no_implicit_headers=True,with_pytorch_error_handling=False)
  except Exception as ex:
   print('[ol transfer] build fallback',type(ex).__name__,str(ex)[:120],flush=True)
 thread=threading.Thread(target=build,daemon=True);thread.start()
 state=_transfer_prepare(weights)
 try:
  thread.join(timeout=90)
  w=weights['o']
  if _ol_transfer_mod is None or tuple(w.shape)!=(8192,1024) or w.dtype!=torch.bfloat16:return state
  columns=torch.arange(64,device=w.device)[None,:]^(torch.arange(64,device=w.device)[:,None]&7)*8
  tiled=w.reshape(128,64,16,64).permute(0,2,1,3)
  packed=tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()
  assert torch.equal(packed.gather(-1,columns.expand(128,16,64,64)).permute(0,2,1,3).reshape_as(w).view(torch.int16),w.view(torch.int16))
  def run(x,out):
   return _ol_transfer_mod.ol_launch(3,x.data_ptr(),packed.data_ptr(),out.data_ptr(),128,torch.cuda.current_stream().cuda_stream,0)
  gen=torch.Generator(device=w.device).manual_seed(1281024)
  ok,msg=_CHEN['_rqval'](run,w,128,8192,gen,0.004)
  assert ok,msg
  state['ol128_transfer']=packed
  print('[ol transfer] exact inverse and all1024 columns passed',flush=True)
 except Exception as ex:
  state.pop('ol128_transfer',None)
  print('[ol transfer] retained library fallback',type(ex).__name__,str(ex)[:120],flush=True)
 return state
def _rq_gemm(state,name,x,T):
 p=state.get('chen_rq',{}).get((name,T))if state is not None else None
 if name=='un' and T==128 and p is not None and p.get('outpad')==64:
  out=torch.empty((128,p['n']+64),device=x.device,dtype=torch.bfloat16)[:,:p['n']]
  if _CHEN['_rqcall'](state['chen_st'],p,x.contiguous(),out)!=0:raise RuntimeError('unpool128 launch')
  return out
 return _transfer_rq(state,name,x,T)
def _bfp_gemm(state,name,x,T,N,K):
 if name=='qkv' and (T,N,K)==(32,2304,8192):
  out=_rq_gemm(state,name,x,T)
  if out is not None:return out
 return _transfer_bfp(state,name,x,T,N,K)
def dense(x,w,T,state=None,name=None):
 if name=='o' and T==128 and state is not None and 'ol128_transfer' in state:
  out=torch.empty((128,8192),device=x.device,dtype=torch.bfloat16)
  rc=_ol_transfer_mod.ol_launch(3,x.data_ptr(),state['ol128_transfer'].data_ptr(),out.data_ptr(),128,torch.cuda.current_stream().cuda_stream,0)
  if rc:raise RuntimeError('O128 launch')
  return out.view(1,128,8192),1
 return _transfer_dense(x,w,T,state,name)
def _graft_boundary(P,S,T,stream,state,post,s_out,h_out,nu=HIDDEN,router_out=None):
 if T==128 and post and S==1 and P.stride(-2)==8256:
  br=P.view(T,-1);g=state['graft']
  _transfer_padded_boundary[T,](br,stream,g['post2'],g['pre2'],g['alpha2'],g['beta2'],h_out,s_out,HIDDEN,br.shape[1],br.stride(0),32,num_warps=32,launch_pdl=True)
  return True
 return _transfer_boundary(P,S,T,stream,state,post,s_out,h_out,nu,router_out)
import hashlib as _wgs_hash
assert _wgs_hash.sha256(_CX18_INDEXED_CUDA.encode()).hexdigest()=="accbd3a5a5527269e1288b0f2cb3e5a4c650eadc3eb61e474c91892c39bcb47f"
for _wgs_old,_wgs_new in (
(r"""constexpr int NTL=NT+(OKC_WGS ? 64 : OKC_WS ? 32 : 0);""",r"""constexpr int NTL=NT+128;"""),
(r"""if (tid>=NT) {
if (tid<NT+32) wgs_wproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
return;
}
""",r"""if (tid>=NT) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
if (tid<NT+32) wgs_wproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
else if(tid<NT+64) wgs_xproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
else {WS_JOIN();}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
"""),
(r"""asm volatile("fence.acq_rel.gpu;\n" ::: "memory");""",r"""// The leader acquire is distributed by the preceding128-thread named barrier.
asm volatile("" ::: "memory");"""),
):
 assert _CX18_INDEXED_CUDA.count(_wgs_old)==1
 _CX18_INDEXED_CUDA=_CX18_INDEXED_CUDA.replace(_wgs_old,_wgs_new)
assert _wgs_hash.sha256(_CX18_INDEXED_CUDA.encode()).hexdigest()=="9262ed12ed839f318dcb2a6bdf17b75c47a4032f92015375044fc81aba06f2d4"
import hashlib as _home_hash
import time as _home_time
import statistics as _home_stats
import random as _home_random
import threading as _home_threads
_HOME_PRODUCER=r"""__device__ void wgs_wproducer(const Params&p,Smem&S,unsigned char*ring) {
WS_JOIN();
if ((threadIdx.x&31)!=0) return;
int ws=0,n=0;
uint32_t wph=0;
unsigned hardware_sm;
asm volatile("mov.u32 %0, %%smid;" : "=r"(hardware_sm));
const unsigned domain=(unsigned)__ldg(p.home_domain+hardware_sm) ^ (unsigned)p.home_flip;

#pragma unroll 1
for (int pb=0; pb<2; ++pb) {
const int g0=S.wgr[2*pb],g1=S.wgr[2*pb+1],sp=wgs_split(pb,g0,g1);
const int ubl=pb ? 4 : 5;
const unsigned char*base=p.home_image[2*pb+domain];
const unsigned char*orientation=p.home_orientation[2*pb+domain];
const unsigned*descriptor=p.home_offsets[2*pb+domain];
asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;\n" :: "l"(descriptor) : "memory");
unsigned cached_page=~0u,cached_orientation=0u;
#pragma unroll 1
for (int i=0,gs=sp; i<g1-g0; ++i,++gs,++n) {
if (gs==g1) gs=g0;
const int u=gs>>4,st=gs&15;
const int j=u>>ubl,ub=u&((1<<ubl)-1);
// Read immutable backing metadata before the potentially blocking empty wait.
// A stage can cross one 2 MiB region; read both orientations when necessary.
const unsigned record=(unsigned)(((S.jE[j]<<ubl)+ub)*16+st);
const unsigned page=record>>4;
const unsigned orientation0=page==cached_page ? cached_orientation : (unsigned)__ldg(orientation+page);
cached_page=page;
cached_orientation=orientation0;
if (n>=WGS_NS) wgs_wait(S.bars+BW_E+ws,wph ^ 1,1000+gs);
if (n>=2&&p.M<=64) { const int pn=n-2; wgs_wait(S.bars+BW_F+pn % WGS_NS,(uint32_t)(pn / WGS_NS)&1u,5000+gs); }
uint64_t*bar=S.bars+BW_F+ws;
static_assert(WGS_STG==35840,"private home layout is the exact SC6 format");
// A fixed four-dimensional affine tensor map reads four8KiB intervals.
// Global dims[256,32,2,records*4], strides[256,16384,32768],
// box[256,32,2,4], element strides[1,1,1,2] =>32768 packed bytes.
const unsigned select=domain^orientation0^1u^(__popc(record&5u)&1u);
const int coordinate=(int)(record*4u+select);
const unsigned char*stage_base=base+((size_t)record<<17);
const unsigned tail_offset=(11u^(select<<3))*4096u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(WGS_STG) : "memory");
asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1, {0,0,0,%2}], [%3]" L2H_OPERAND ";\n"
 ::"r"(smem_u32(ring+ws*UNIT_BYTES)),"l"(descriptor),"r"(coordinate),"r"(smem_u32(bar)) L2H_ARG : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
 ::"r"(smem_u32(ring+ws*UNIT_BYTES+32768u)),"l"(stage_base+tail_offset),"r"(3072u),"r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws==WGS_NS) { ws=0; wph ^= 1; }
}
}
}
"""
_HOME_FIELDS=r"""// Private locality experiment: appended ABI leaves every original field in place.
const unsigned char* home_image[4];
const unsigned char* home_orientation[4];
const unsigned char* home_domain;
int home_flip;
const unsigned* home_offsets[4];
"""
_HOME_HOST=r"""TORCH_CHECK(w.size()>=27,"private home images and metadata missing");
for(int i=0;i<4;++i) {
 p.home_image[i]=(const unsigned char*)w[14+i].data_ptr();
 p.home_orientation[i]=(const unsigned char*)w[18+i].data_ptr();
}
p.home_domain=(const unsigned char*)w[22].data_ptr();
p.home_flip=g_home_flip;
for(int i=0;i<4;++i)p.home_offsets[i]=(const unsigned*)w[23+i].data_ptr();
"""
_HOME_MAP=r"""#include <cuda.h>
#include <cstring>

__global__ void publish_home_map(CUtensorMap map, unsigned long long* out) {
    if (threadIdx.x == 0) {
        const unsigned long long* src=reinterpret_cast<const unsigned long long*>(&map);
        #pragma unroll
        for(int i=0;i<16;++i)out[i]=src[i];
        asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
    }
}
torch::Tensor okc_make_map(torch::Tensor image) {
    TORCH_CHECK(image.is_cuda()&&image.scalar_type()==torch::kUInt8&&image.is_contiguous());
    TORCH_CHECK(image.numel()%131072==0&&(uintptr_t)image.data_ptr()%16==0);
    const uint64_t records=image.numel()/131072;
    CUtensorMap map{};
    uint64_t dims[4]={256,32,2,records*4};
    uint64_t strides[3]={256,16384,32768};
    uint32_t box[4]={256,32,2,4},step[4]={1,1,1,2};
    CUresult rc=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,4,
        (unsigned char*)image.data_ptr()+4096,dims,strides,box,step,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc==CUDA_SUCCESS,"cuTensorMapEncodeTiled returned ",(int)rc);
    auto out=torch::empty({128},image.options());
    publish_home_map<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(map,(unsigned long long*)out.data_ptr());
    TORCH_CHECK(cudaGetLastError()==cudaSuccess);
    return out;
}
"""
_HOME_HARDWARE=r"""// Weight-only preparation helper. No GPU clocks or workload inputs.
// CUDA events in the host harness time a complete dependent-load chain.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cooperative_groups.h>
#include <memory>

static void driver_check(CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(rc, &message);
    TORCH_CHECK(false, "weight image: ", message ? message : "CUDA driver error");
}
struct ImageOwner {
    CUcontext context = nullptr;
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle = 0;
    size_t bytes = 0;
    bool mapped = false;
    ~ImageOwner() noexcept {
        // State owns this tensor through its last graph replay. Synchronization
        // here also protects uses on nondefault streams before physical release.
        // Destruction after CUDA teardown is harmless: the context owns cleanup.
        if (!context || cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
        cuCtxSynchronize();
        if (mapped) cuMemUnmap(address, bytes);
        if (handle) cuMemRelease(handle);
        if (address) cuMemAddressFree(address, bytes);
        CUcontext previous = nullptr;
        cuCtxPopCurrent(&previous);
    }
};
torch::Tensor allocate_image(int64_t bytes) {
    int device = 0;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess);
    auto owner = std::make_shared<ImageOwner>();
    driver_check(cuCtxGetCurrent(&owner->context));
    TORCH_CHECK(owner->context != nullptr);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    driver_check(cuMemGetAllocationGranularity(&granularity, &prop,
                                             CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    TORCH_CHECK(bytes > 0 && bytes % (2 * 1024 * 1024) == 0 && bytes % granularity == 0);
    owner->bytes = bytes;
    driver_check(cuMemAddressReserve(&owner->address, bytes, 2 * 1024 * 1024, 0, 0));
    driver_check(cuMemCreate(&owner->handle, bytes, &prop, 0));
    driver_check(cuMemMap(owner->address, bytes, 0, owner->handle, 0));
    owner->mapped = true;
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    driver_check(cuMemSetAccess(owner->address, bytes, &access, 1));
    return torch::from_blob(reinterpret_cast<void*>(owner->address), {bytes},
        [owner](void*) {}, torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kUInt8));
}

__global__ void census_kernel(int* seen) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x == 0) atomicAdd(seen + sm, 1);
    cooperative_groups::this_grid().sync();
}
__global__ void chain_kernel(const unsigned char* image, unsigned region,
                             unsigned root, unsigned steps, unsigned target,
                             unsigned* result) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    cooperative_groups::this_grid().sync();
    if (sm == target && threadIdx.x == 0) {
        const unsigned char* base = image + (static_cast<size_t>(region) << 21);
        unsigned next = root;
        #pragma unroll 1
        for (unsigned i = 0; i < steps; ++i) {
            const unsigned char* address = base + next;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(next) : "l"(address) : "memory");
        }
        result[0] = next;
        result[1] = sm;
        result[2] = 1;
    }
    cooperative_groups::this_grid().sync();
}
static int sm_count() {
    int device = 0;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess);
    cudaDeviceProp p{};
    TORCH_CHECK(cudaGetDeviceProperties(&p, device) == cudaSuccess);
    return p.multiProcessorCount;
}
void census(torch::Tensor seen) {
    TORCH_CHECK(seen.is_cuda() && seen.scalar_type() == torch::kInt32 && seen.numel() >= 256);
    TORCH_CHECK(cudaFuncSetAttribute(census_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072) == cudaSuccess);
    int* ptr = seen.data_ptr<int>();
    void* args[] = {&ptr};
    const auto error = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(census_kernel),
        dim3(sm_count()), dim3(32), args, 131072, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
void chain(torch::Tensor image, int64_t region64, int64_t root64,
           int64_t steps64, int64_t target64, torch::Tensor result) {
    TORCH_CHECK(image.is_cuda() && image.is_contiguous() && image.scalar_type() == torch::kUInt8);
    TORCH_CHECK(region64 >= 0 && (region64 + 1) * (1ll << 21) <= image.numel());
    TORCH_CHECK(root64 >= 0 && root64 < (1 << 21) && root64 % 4096 == 0);
    TORCH_CHECK(steps64 == 256 && target64 >= 0 && target64 < 256);
    TORCH_CHECK(result.is_cuda() && result.scalar_type() == torch::kInt32 && result.numel() >= 3);
    TORCH_CHECK(cudaFuncSetAttribute(chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072) == cudaSuccess);
    const unsigned char* ptr = reinterpret_cast<const unsigned char*>(image.data_ptr());
    unsigned region = region64, root = root64, steps = steps64, target = target64;
    unsigned* out = reinterpret_cast<unsigned*>(result.data_ptr());
    void* args[] = {&ptr, &region, &root, &steps, &target, &out};
    const auto error = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(chain_kernel),
        dim3(sm_count()), dim3(32), args, 131072, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
"""
def _home_native_source():
 s=_CX18_INDEXED_CUDA
 assert _home_hash.sha256(s.encode()).hexdigest()=="9262ed12ed839f318dcb2a6bdf17b75c47a4032f92015375044fc81aba06f2d4"
 a=s.index('__device__ void wgs_wproducer');b=s.index('constexpr int WGS_XROWS',a)
 s=s[:a]+_HOME_PRODUCER+s[b:]
 a=s.index('};',s.index('struct Params'))
 s=s[:a]+_HOME_FIELDS+s[a:]
 a=s.index('okc::Params p;',s.index('void okc_run'))+len('okc::Params p;')
 s=s[:a]+'\n'+_HOME_HOST+s[a:]
 s=s.replace('p.home_flip=g_home_flip;','p.home_flip=0;')
 return s+'\n'+_HOME_MAP+'\n'+_HOME_HARDWARE
@triton.jit
def _home_chain_init(X,N:tl.constexpr):
 i=tl.program_id(0)*256+tl.arange(0,256);page=i&511;region=i>>9
 cls=(page^(page>>1)^(page>>3)^(page>>5)^(page>>7))&1
 even=((((page>>1)+1)&255)<<1)
 parity=(even^(even>>1)^(even>>3)^(even>>5)^(even>>7))&1
 next_page=even+(parity^cls)
 tl.store(X+region*524288+page*1024,next_page*4096,i<N)
@triton.jit
def _home_flush_read(X,Y,N:tl.constexpr):
 i=tl.program_id(0)*4096+tl.arange(0,4096)
 v=tl.load(X+i,i<N,0).to(tl.int32);tl.store(Y+tl.program_id(0),tl.sum(v,0))
def _home_region_orientation(groups,ix,region,measure,report):
 """Retry only an unclassified region, preserving both independent holdouts."""
 attempts=[]
 for trials in (2,4,6):
  retry=trials!=2
  if retry:
   started=_home_time.monotonic()
   deadline=started+4.0-report.get('retry_elapsed_s',0.0)
  sets=[];samples=0
  try:
   for part,indices in enumerate(((3,23),(13,47))):
    raw=[]
    for trial in range(trials):
     targets=[(g,groups[g][k])for g in (0,1)for k in indices]
     seed=7200+ix*10000+region*4+part*2+trial
     if retry:seed=740000001+ix*1000003+region*1009+part*101+trials*100000000+trial
     _home_random.Random(seed).shuffle(targets);rr={}
     for i,(g,sm)in enumerate(targets):
      order=(0,1)if(i+trial+region)%2==0 else(1,0);rr[sm]={}
      for cls in order:
       if retry:assert _home_time.monotonic()<deadline,'physical-region retry time budget'
       rr[sm][cls]=measure(sm,cls);samples+=1
     raw.append(rr)
    score=[_home_stats.median(r[sm][1]-r[sm][0]for r in raw for sm in groups[g]if sm in r)for g in (0,1)]
    sets.append({'score_us':score,'orientation':int(score[0]<score[1]),'raw':raw})
  except Exception as exc:
   attempts.append({'trials':trials,'sets':sets,'accepted':False,'completed_measurements':samples,'error':str(exc)})
   print('[home region retry]',ix,region,attempts[-1],flush=True)
   raise
  finally:
   if retry:report['retry_elapsed_s']=report.get('retry_elapsed_s',0.0)+_home_time.monotonic()-started
  accepted=sets[0]['orientation']==sets[1]['orientation'] and all(min(abs(v)for v in x['score_us'])>5.0 and x['score_us'][0]*x['score_us'][1]<0 for x in sets)
  attempt={'trials':trials,'sets':sets,'accepted':accepted,'completed_measurements':samples};attempts.append(attempt)
  if trials==2 and not accepted:
   report.setdefault('region_retries',[]).append({'image':ix,'region':region,'attempts':attempts})
  if retry or not accepted:print('[home region retry]',ix,region,attempt,flush=True)
  if accepted:return [{k:v for k,v in x.items()if k!='raw'}for x in sets]
 raise AssertionError('weak physical-region event distinction after bounded resampling')
def _home_classify(images,result,helper):
 begin=_home_time.monotonic()
 for image in images:
  assert image.is_cuda and image.dtype==torch.uint8 and image.is_contiguous()
  assert image.numel()%(2**21)==0 and image.data_ptr()%(2**21)==0
 calibration=helper.allocate_image(128*1024*1024)
 for image in [calibration]+list(images):
  _home_chain_init[(image.numel()//4096//256,)](image.view(torch.int32),image.numel()//4096)
 seen=torch.zeros(256,device='cuda',dtype=torch.int32);helper.census(seen);torch.cuda.synchronize();counts=seen.cpu().tolist();sms=[s for s,v in enumerate(counts)if v]
 assert len(sms)==132 and all(counts[s]==1 for s in sms),'unexpected physical SM census'
 eviction=torch.empty(1024**3,device='cuda',dtype=torch.uint8);eviction.zero_();sums=torch.empty(eviction.numel()//4096,device='cuda',dtype=torch.int32)
 output=torch.zeros(3,device='cuda',dtype=torch.int32);e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
 report={'event_only':True,'physical_sms':sms,'images':[],'checks':0,'confidence_min_gap_us':5.0,'per_SM_flush_bytes':eviction.numel()}
 result['classification']=report
 for cls in(0,1):helper.chain(calibration,0,cls*4096,256,sms[0],output)
 torch.cuda.synchronize()
 def measure(image,region,sm,cls):
  output.zero_();_home_flush_read[(eviction.numel()//4096,)](eviction,sums,eviction.numel())
  e0.record();helper.chain(image,region,cls*4096,256,sm,output);e1.record();e1.synchronize()
  us=1000*e0.elapsed_time(e1);assert output.cpu().tolist()==[cls*4096,sm,1],('event chain completion',region,sm,cls)
  report['checks']+=1;return us
 calibration_records=[]
 for trial in range(3):
  targets=sms.copy();_home_random.Random(7100+trial).shuffle(targets);record={}
  for i,sm in enumerate(targets):
   order=(0,1)if(i+trial)%2==0 else(1,0);record[sm]={c:measure(calibration,0,sm,c)for c in order}
  calibration_records.append(record)
 signs={sm:_home_stats.median(r[sm][0]-r[sm][1]for r in calibration_records)for sm in sms}
 assert min(abs(v)for v in signs.values())>5.0,'weak SM event distinction'
 groups=[[sm for sm in sms if int(signs[sm]>0)==g]for g in(0,1)]
 assert all(60<=len(g)<=72 for g in groups),'unexpected SM domains'
 domain=torch.zeros(256,device='cuda',dtype=torch.uint8)
 for g in(0,1):domain[torch.tensor(groups[g],device='cuda')]=g
 report.update(groups=groups,sm_gap_us=signs,domain_calibration_elapsed_s=_home_time.monotonic()-begin)
 orientations=[]
 for ix,image in enumerate(images):
  start=_home_time.monotonic();regions=image.numel()//(2**21);values=[];records=[]
  for region in range(regions):
   sets=_home_region_orientation(groups,ix,region,lambda sm,cls:measure(image,region,sm,cls),report)
   records.append({'region':region,'sets':sets})
   values.append(sets[0]['orientation'])
  orientations.append(torch.tensor(values,device='cuda',dtype=torch.uint8))
  report['images'].append({'index':ix,'bytes':image.numel(),'address':image.data_ptr(),'orientation':values,'regions':records,'independent_holdout_fit':1.0,'elapsed_s':_home_time.monotonic()-start})
 report['elapsed_s']=_home_time.monotonic()-begin
 return domain,orientations
import triton,triton.language as tl
@triton.jit
def _home_transform(S,D,O,DOMAIN:tl.constexpr,INVERSE:tl.constexpr):
 id=tl.program_id(0);rec=id//5;q=id%5;i=tl.arange(0,2048)
 orient=tl.load(O+(rec>>4)).to(tl.int32)
 select=DOMAIN^orient^1^((rec^(rec>>2))&1)
 off=tl.where(q<4,1024+select*8192+(q//2)*16384+(q%2)*4096,(11^(select<<3))*1024)
 compact=rec.to(tl.int64)*8960+q*2048+i
 expanded=rec.to(tl.int64)*32768+off+i
 mask=(q<4)|(i<768)
 if INVERSE:
  v=tl.load(D+expanded,mask,0);tl.store(S+compact,v,mask)
 else:
  v=tl.load(S+compact,mask,0);tl.store(D+expanded,v,mask)
_home_previous_prepare=prepare
class _HomeNode:
 def __init__(self,original,ext,bank):self.original,self.ext,self.bank=original,ext,bank
 def okc_set_pdl(self,on):
  self.original.okc_set_pdl(on);self.ext.okc_set_pdl(on)
 def okc_run(self,ignored,scratch,x,*args):
  if x.shape[0]==256:return self.ext.okc_run(self.bank,scratch,x,*args)
  return self.original.okc_run(ignored,scratch,x,*args)
 def __getattr__(self,name):return getattr(self.original,name)
def prepare(weights):
 started=_home_time.monotonic();built={}
 def build():
  try:
   from torch.utils.cpp_extension import load_inline
   src=_home_native_source();built['source_sha256']=_home_hash.sha256(src.encode()).hexdigest()
   cpp='void okc_run(std::vector<torch::Tensor>,std::vector<torch::Tensor>,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t); void okc_set_pdl(int64_t); torch::Tensor okc_make_map(torch::Tensor); torch::Tensor allocate_image(int64_t); void census(torch::Tensor); void chain(torch::Tensor,int64_t,int64_t,int64_t,int64_t,torch::Tensor);'
   built['ext']=load_inline('codex_weight_home_'+built['source_sha256'][:16],cpp_sources=cpp,cuda_sources=src,functions=['okc_run','okc_set_pdl','okc_make_map','allocate_image','census','chain'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','-DOKC_NS=3','-DOKC_FNST=4','-DOKC_NSF=3','-DOKC_DQ7=1','-DOKC_NW=16','-DOKC_FAST1=0','-DOKC_EPI4=0','-DOKC_WGS=1','-DOKC_PRMTSC=1','-DOKC_SC6W=1'],extra_ldflags=['-lcuda'],verbose=False)
  except Exception as ex:built['error']=str(ex)
 thread=_home_threads.Thread(target=build,daemon=True);thread.start()
 state=_home_previous_prepare(weights)
 try:
  device=weights['w13'].device;prop=torch.cuda.get_device_properties(device)
  assert prop.major==9 and prop.multi_processor_count==132 and 'H200' in prop.name
  original=state.get('cx18_node');assert original is not None and len(original.bank)==14 and _MA_SC6W
  assert _MA_ALT_SRCS['codex_wgs_x18']==_CX18_INDEXED_CUDA
  thread.join(max(0.,240.-(_home_time.monotonic()-started)))
  assert 'ext' in built and _home_time.monotonic()-started<245.,built.get('error','insufficient preparation time')
  ext=built['ext'];images=[]
  for src in original.bank[12:14]:
   assert src.is_contiguous() and src.dtype==torch.uint8 and src.numel()%35840==0
   images.append(ext.allocate_image(src.numel()//35840*131072))
  report={'native_sha256':built['source_sha256']};domains,orient=_home_classify(images,report,ext);maps=[]
  for ix,image in enumerate(images):
   src=original.bank[12+ix];records=src.numel()//35840
   for domain in(0,1):_home_transform[(records*5,)](src.view(torch.int32),image.view(torch.int32),orient[ix],domain,False)
   for domain in(0,1):
    recovered=torch.empty_like(src)
    _home_transform[(records*5,)](recovered.view(torch.int32),image.view(torch.int32),orient[ix],domain,True)
    assert torch.equal(src,recovered),'lossless placement inverse failed'
    del recovered
   maps.append(ext.okc_make_map(image))
  torch.cuda.synchronize()
  same=lambda x:[x[0],x[0],x[1],x[1]]
  bank=list(original.bank)+same(images)+same(orient)+[domains]+same(maps)
  state['cx18_node']=_HomeNode(original,ext,bank)
  report['prepare_total_s']=_home_time.monotonic()-started;report['physical_span_bytes']=sum(x.numel()for x in images)
  state['home_weight_proof']=report
  print('[weight home] M256 exact two-transfer images ready',report['prepare_total_s'],flush=True)
 except Exception as ex:
  state['home_weight_error']=str(ex)
  print('[weight home] retained original node:',str(ex)[:180],flush=True)
 return state
def _codex_t8_two_helpers_source(src):
 import re
 def one(pattern,replacement,text):
  text,n=re.subn(pattern,replacement,text)
  assert n==1,(pattern,n)
  return text
 src=one(r'(constexpr\s+int\s+NTL\s*=\s*NT\s*\+\s*\(\s*OKC_WGS\s*\?\s*64\s*:\s*OKC_WS\s*\?\s*)32(\s*:\s*0\s*\)\s*;)',r'\g<1>64\2',src)
 begin=re.search(r'__device__\s+void\s+ws_helper\s*\(',src)
 assert begin
 end=re.search(r'template\s*<\s*bool\s+BIG\s*,\s*bool\s+PB\s*>',src[begin.start():])
 assert end
 a,z=begin.start(),begin.start()+end.start()
 body=src[a:z]
 body=one(r'(const\s+int\s+lane\s*=\s*TIDX\s*&\s*31\s*;)',r'\1\nconst int helper=(TIDX-NT)>>5;',body)
 body=one(r'if\s*\(\s*lane\s*==\s*0\s*\)(\s*for\s*\(\s*int\s+q\s*=\s*S\.preissued\s*;)',r'if(helper==0 && lane==0)\1',body)
 body=one(r'for\s*\(\s*int\s+q\s*=\s*0\s*;\s*q\s*<\s*Nh\s*;\s*\+\+q\s*\)',r'for(int q=helper;q<Nh;q+=2)',body)
 body=one(r'if\s*\(\s*q\s*==\s*nA\s*-\s*1\s*\)',r'if(q+2>=nA)',body)
 body=one(r'atomicAdd\s*\(\s*p\.doneA\s*\+\s*jj\s*,\s*b\s*-\s*a\s*\)\s*;',r'''// Publish only units completed by this helper's alternating ticket stream.
const int first=a+((helper-(a-a0))&1);
const int owned=first<b?1+(b-1-first)/2:0;
if(owned)atomicAdd(p.doneA+jj,owned);''',body)
 return src[:a]+body+src[z:]
_MA_ALT_SRCS['codex_t8_two_helpers']=_codex_t8_two_helpers_source(_MA_ALT_SRCS['moe_helper0'])
MOE_TINY2_DEFINES=tuple(d for d in MOE_TINY2_DEFINES if not d.startswith('@'))+('@codex_t8_two_helpers',)
def _t16_home_source():
 s=_o16_BIND_CUDA
 assert _home_hash.sha256(s.encode()).hexdigest()=='1ca35f48dafa03d335031fa1c0f4725d05624344a7fe23c4c92c40a697e12a37'
 for before,after,count in [('constexpr int kSlabBytes=kStepsPerSlab*kStepBytes;', 'constexpr int kSlabBytes=16*8192;\nconstexpr int kHomeStepBytes=2048;\n__device__ __forceinline__ const uint8_t* home_unit(const uint8_t*p,const uint8_t*meta,unsigned domain) {\nconst unsigned region=(unsigned)((uintptr_t)p>>21);\nconst unsigned orientation=__ldg(meta+(region&1023u));\nconst unsigned parity=__popc((unsigned)((uintptr_t)p>>12)&0xABu)&1u;\nreturn p+((parity^orientation^domain)*4096u);\n}\n__device__ __forceinline__ const uint8_t* home_piece(const uint8_t*p,unsigned piece) {\n// Each unit is aligned to its full32/64KiB extent. No unit crosses2MiB.\nconst uintptr_t a=(uintptr_t)p+(uintptr_t)piece*8192u;\nreturn (const uint8_t*)(a^((uintptr_t)((piece^(piece>>2))&1u)<<12));\n}', 1), ('ring_issue_n(rg,s,cur.sp0+p*(kPS*kStepBytes),kPieceBytes)', 'ring_issue_n(rg,s,home_piece(cur.sp0,p),kPieceBytes)', 1), ('ring_issue_n(rg,s,q0+(p-kPieces)*(kPS*kStepBytes),kPieceBytes)', 'ring_issue_n(rg,s,home_piece(q0,p-kPieces),kPieceBytes)', 1), ('const bool svc=(warp==8);', 'const bool svc=(warp==8);\nunsigned physical_sm;asm volatile("mov.u32 %0, %%smid;":"=r"(physical_sm));\nconst unsigned home_domain=__ldg(cls13+1024+physical_sm);', 1), ('(size_t)q*steps*kStepBytes', '(size_t)q*steps*kHomeStepBytes', 2), ('(size_t)q*kSteps*kStepBytes', '(size_t)q*kSteps*kHomeStepBytes', 2), ('p1=p0;', 'p0=home_unit(p0,F.k2u ? cls2 : cls13,home_domain);\np1=p0;', 1), ('s_wp[b][w]=reinterpret_cast<unsigned long long>(ebase+(size_t)slab*kSlabBytes+(size_t)q*steps*kHomeStepBytes);', 's_wp[b][w]=reinterpret_cast<unsigned long long>(home_unit(ebase+(size_t)slab*kSlabBytes+(size_t)q*steps*kHomeStepBytes,F.k2u ? cls2 : cls13,home_domain));', 1), ('(size_t)(cs1_wq&1)*kSteps*kStepBytes', '(size_t)(cs1_wq&1)*kSteps*kHomeStepBytes', 1), ('const uint8_t*cs1_p0=wbase+', 'const uint8_t*cs1_even=wbase+', 1), ('#pragma unroll\nfor (int k=0; k<kR; ++k) ring_issue_n(rg,(uint32_t)k,cs1_p0+k*(kPS*kStepBytes),kScNib+128u+64u);', 'const uint8_t*cs1_p0=home_unit(cs1_even,cls13,home_domain);\n#pragma unroll\nfor (int k=0; k<kR; ++k) ring_issue_n(rg,(uint32_t)k,home_piece(cs1_p0,k),kScNib+128u+64u);', 1), ('ring_issue_n(rg,(uint32_t)k,cur.sp0+k*(kPS*kStepBytes),kScNib+128u+64u)', 'ring_issue_n(rg,(uint32_t)k,home_piece(cur.sp0,k),kScNib+128u+64u)', 1)]:
  assert s.count(before)==count
  s=s.replace(before,after)
 assert _home_hash.sha256(s.encode()).hexdigest()=='16e4ee2beb6c86b17c58be0b5271f56212456c305b8bc3187435145d0e015c29'
 a=s.index('void route_cta128_nb');b=s.index('__device__ __forceinline__ float silu_f32',a)
 t=s[a:b]
 before='const unsigned bal=__ballot_sync(0xffffffffu,c>0);\nconst int gi=__popc(bal&((1u<<lane)-1u));'
 after='const unsigned bal=__ballot_sync(0xffffffffu,c>0);\nconst unsigned heavy=__ballot_sync(0xffffffffu,c>8);\nconst unsigned light=bal&~heavy;\nconst unsigned below=(1u<<lane)-1u;\nconst int gi=(c>8) ? __popc(heavy&below) : (__popc(heavy)+__popc(light&below));'
 assert t.count(before)==1
 s=s[:a]+t.replace(before,after)+s[b:]
 assert _home_hash.sha256(s.encode()).hexdigest()=='3607f92447d6db04cf45caec8cc1d81310c0a26a71cd0c6696fd711381ac6906'
 return s
@triton.jit
def _t16_home_pack(S,D):
 r=tl.program_id(0);i=tl.arange(0,4096)
 x=tl.load(S+r*2304+i,i<2240,0)
 tl.store(D+r*8192+i,x,i<2240)
 tl.store(D+r*8192+4096+i,x,i<2240)
class _T16HomeExt:
 def __init__(self,original,ext,images,metadata):
  self.original,self.ext,self.images,self.metadata=original,ext,images,metadata
 def okc_moe_fused(self,*args):
  if args[2].shape[0]!=16:return self.original.okc_moe_fused(*args)
  args=list(args);args[0]=self.images[0].view(32,-1);args[4]=self.images[1].view(32,-1)
  args[20],args[21]=self.metadata
  return self.ext.okc_moe_fused(*args)
 def okc_gate_fb(self,reset):
  return [a+b for a,b in zip(self.original.okc_gate_fb(reset),self.ext.okc_gate_fb(reset))]
 def __getattr__(self,name):return getattr(self.original,name)
_t16_home_previous_prepare=prepare
def prepare(weights):
 started=_home_time.monotonic();built={}
 def build():
  try:
   src=_t16_home_source()
   built['ext']=_o16_okc_load_inline(name='okc_c66i_moebind_r20',cpp_sources=[_o16_BIND_CPP],cuda_sources=[src],functions=['okc_moe_fused','okc_finalize_poll','okc_gate_fb'],with_cuda=True,extra_cflags=['-std=c++20','-O3'],extra_cuda_cflags=['-std=c++20','-O3','-gencode','arch=compute_90a,code=sm_90a','-Xptxas=-v'],verbose=False)
  except Exception as ex:built['error']=str(ex)
 thread=_home_threads.Thread(target=build,daemon=True);thread.start()
 state=_t16_home_previous_prepare(weights)
 try:
  o=state['ours'];assert o['ok'] and state.get('home_weight_proof')
  thread.join(max(0.,230.-(_home_time.monotonic()-started)))
  assert 'ext' in built and _home_time.monotonic()-started<235.,built.get('error','T16 preparation time guard')
  helper=state['cx18_node'].ext;bank=o['bank'];images=[]
  for key in('w13_sc','w2_sc'):
   src=bank[key];assert src.dtype==torch.uint8 and src.is_contiguous() and src.numel()%2304==0
   images.append(helper.allocate_image(src.numel()//2304*8192))
  assert [x.numel()//2**21 for x in images]==[1024,512]
  report={};domains,orient=_home_classify(images,report,helper);metadata=[]
  for key,mkey,dst,ori in zip(('w13_sc','w2_sc'),('c13','c2'),images,orient):
   src=bank[key];_t16_home_pack[(src.numel()//2304,)](src,dst)
   a=src.view(-1,2304)[:,:2240];b=dst.view(-1,8192)
   assert torch.equal(a,b[:,:2240]) and torch.equal(a,b[:,4096:6336]),'T16 exact placement inverse'
   table=torch.zeros_like(bank[mkey]).flatten();assert table.numel()>=1280
   indices=(torch.arange(len(ori),device=src.device)+(dst.data_ptr()>>21))&1023
   assert len(torch.unique(indices))==len(ori)
   table[indices]=ori;table[1024:1280]=domains;metadata.append(table)
  proxy=_T16HomeExt(o['ext'],built['ext'],images,metadata)
  gen=torch.Generator(device=weights['w13'].device).manual_seed(202611053811)
  x=torch.randn((16,4096),generator=gen,device=weights['w13'].device,dtype=torch.bfloat16)
  ids=(torch.arange(128,device=x.device,dtype=torch.int32)%32).view(16,8)
  tw=torch.full((16,8),.125,device=x.device);local=torch.zeros(1,device=x.device,dtype=torch.int32)
  ref=_o16_experts16(x,tw,ids,local,o,o['ws16']).clone()
  test=dict(o);test['ext']=proxy
  for replay in range(2):
   got=_o16_experts16(x,tw,ids,local,test,o['ws16'])
   assert torch.equal(ref,got),'T16 native placement check'
   assert all(not bool(o[k].any())for k in('moe_unit_ctr','exp_ctr','fin_ctr'))
   assert not any(proxy.okc_gate_fb(0))
  assert _home_time.monotonic()-started<275.,'T16 completed too near preparation limit'
  o['ext']=proxy;report['prepare_total_s']=_home_time.monotonic()-started
  report['native_sha256']='16e4ee2beb6c86b17c58be0b5271f56212456c305b8bc3187435145d0e015c29';report['physical_span_bytes']=sum(x.numel()for x in images)
  state['t16_home_proof']=report
  print('[T16 weight home] exact descriptor images ready',report['prepare_total_s'],flush=True)
 except Exception as ex:
  state['t16_home_error']=str(ex)
  print('[T16 weight home] retained original node:',str(ex)[:180],flush=True)
 return state
assert __import__("hashlib").sha256(ATT7_CUDA_SRC.encode()).hexdigest()=='6457fc299e9d5359a6009767f7d10c68ca1a662f03aa0177934184cbdd12e4a4'
ATT7_CUDA_SRC=ATT7_CUDA_SRC.replace(r"""// The permitted query representation is E4M3, rounded directly after FP32
// normalization and RoPE. FP16 is only a lossless tensor operand carrier.
const uint32_t q0=e4m3x4f(x[0],x[1],x[2],x[3]);
const uint32_t q1=e4m3x4f(x[4],x[5],x[6],x[7]);
qwp[0]=cvt2(q0); qwp[1]=cvt2h(q0);
qwp[2]=cvt2(q1); qwp[3]=cvt2h(q1);""",r"""// Keep a whole query head in BF16 when its values have an exact FP16
// representation. FP16 is only the lossless MMA operand carrier. Otherwise
// retain the existing permitted direct E4M3 rounding for the entire head.
uint32_t qb[4];
bool lane_exact=true;
#pragma unroll
for(int e=0;e<4;++e) {
  const __nv_bfloat162 br=__floats2bfloat162_rn(x[2*e],x[2*e+1]);
  qb[e]=*reinterpret_cast<const uint32_t*>(&br);
  const unsigned lo=qb[e]&0x7fffu,hi=(qb[e]>>16)&0x7fffu;
  lane_exact=lane_exact&&((lo==0)||(lo>=0x3700u&&lo<=0x477fu))
                       &&((hi==0)||(hi>=0x3700u&&hi<=0x477fu));
}
const unsigned head_mask=0xffu<<(unsigned(threadIdx.x)&24u);
const bool head_exact=(__ballot_sync(0xffffffffu,lane_exact)&head_mask)==head_mask;
if(head_exact) {
  #pragma unroll
  for(int e=0;e<4;++e)
    qwp[e]=pack_h2(__uint_as_float(qb[e]<<16),__uint_as_float(qb[e]&0xffff0000u));
} else {
  const uint32_t q0=e4m3x4f(x[0],x[1],x[2],x[3]);
  const uint32_t q1=e4m3x4f(x[4],x[5],x[6],x[7]);
  qwp[0]=cvt2(q0); qwp[1]=cvt2h(q0);
  qwp[2]=cvt2(q1); qwp[3]=cvt2h(q1);
}""",1)
assert __import__("hashlib").sha256(ATT7_CUDA_SRC.encode()).hexdigest()=='0618f1f2875746149556c576e903c68136e0c3e3ab74dce7575a5501c9896a94'
def _codex_w2_fp32_source(src):
 import re
 a=src.index('void skinny_ring_ws(')
 b=src.index('template<bool BIG,bool PB>',a)
 segment=src[a:b]
 pattern=r'codex_bf16\(\((h\s*\?\s*sm\.[yw]\s*:\s*sm\.[xz])\)\s*\*\s*gsc\)\s*\*\s*(nw[01])'
 segment,n=re.subn(pattern,r'((\1)*gsc)*\2',segment)
 assert n==4,('W2 completion sites',n)
 return src[:a]+segment+src[b:]
_codex_w2_parent_prepare=prepare
def prepare(weights):
 import threading,time
 start=time.monotonic()
 sfx=tuple(_MA_SFX_IF_PRMT)if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'],weights['w2_sf'])else()
 source=_codex_w2_fp32_source(_MA_ALT_SRCS['moe_helper0'])
 _MA_ALT_SRCS['codex_t1_w2_fp32']=source
 defines=tuple(d for d in MOE_TINY_DEFINES if not d.startswith('@'))+('@codex_t1_w2_fp32',)+sfx
 built={}
 def build():
  try:
   with torch.cuda.device(weights['qkv_gate'].device):
    built['ext']=_ma_ext(defines)
  except Exception as exc:
   built['error']=str(exc)
 thread=threading.Thread(target=build,daemon=True)
 thread.start()
 state=_codex_w2_parent_prepare(weights)
 thread.join(max(0.,280.-(time.monotonic()-start)))
 if 'ext'in built and tuple(state['ma_sfx'])==sfx:
  state['codex_t1_w2_fp32']=built['ext']
 else:
  state['codex_t1_w2_fp32_error']=built.get('error','build deadline or scale specialization mismatch')
 return state
_QFO_ACTIVE=False
_QFO_ENABLED=True
_QFO_BUILT={}
def _qfo_source():
 s=_CHEN['_rqsrc']([_CHEN['RQV'][0]])
 for a,b,n in (
  ('__global__ void __launch_bounds__((FL&1024) ? 256 : 384,(FL&3072) ? 2 : 1) rq','__global__ void __launch_bounds__(640,1) rq',1),
  ('constexpr int MREG=H2 ? 128 : (F2 ? 96 : 232);','constexpr int MREG=128;',1),
  ('setmaxnreg.dec.sync.aligned.u32 40;','setmaxnreg.dec.sync.aligned.u32 32;',1),
  ('cp.async.bulk.wait_group.read 0;','cp.async.bulk.wait_group 0;',3),
  ('if (p.m<1||p.m>NT||KS<1||p.KC / KS<GS||KS>64) return-4;','if(p.m!=32||p.N!=2304||p.K!=8192||NT!=32||KS!=7)return-54;\nif (p.m<1||p.m>NT||KS<1||p.KC / KS<GS||KS>64) return-4;',1),
  ('#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\nRqP p=pin;','#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\nasm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\nRqP p=pin;',1)):
  assert s.count(a)==n
  s=s.replace(a,b)
 assert __import__('hashlib').sha256(s.encode()).hexdigest()=='3e38335a84b8ed3e0519d66628de7826bb78c3b305428a696bc626fb3301995b'
 assert s.count('k<<<dim3(p.NB*((FL&16) ? 2 : 1),KS),dim3((FL&1024) ? 256 : 384),C::SMEM,at::cuda::getCurrentCUDAStream()>>>(p,tx,to);')==1
 s=s.replace('k<<<dim3(p.NB*((FL&16) ? 2 : 1),KS),dim3((FL&1024) ? 256 : 384),C::SMEM,at::cuda::getCurrentCUDAStream()>>>(p,tx,to);','cudaLaunchConfig_t cfg={};\ncfg.gridDim=dim3(p.NB*((FL&16) ? 2 : 1),KS);\ncfg.blockDim=dim3((FL&1024) ? 256 : 384);\ncfg.dynamicSmemBytes=C::SMEM;\ncfg.stream=at::cuda::getCurrentCUDAStream();\ncudaLaunchAttribute attr={};\nattr.id=cudaLaunchAttributePreferredSharedMemoryCarveout;\nattr.val.sharedMemCarveout=70;\ncfg.attrs=&attr;cfg.numAttrs=1;\ncudaLaunchKernelEx(&cfg,k,p,tx,to);')
 assert __import__('hashlib').sha256(s.encode()).hexdigest()=='67cedc58b81f2311213047c5f455a72525cec30d31c871aead2349ae2c9bc920'
 return s
def _qfo_attention_source():
 s=ATT7_CUDA_SRC
 for a,b in (
  ('static constexpr int BASEREGS=(65536 / (MINB*NTX)) / 8*8>255 ? 248 : (65536 / (MINB*NTX)) / 8*8;','static constexpr int BASEREGS=(L==1 && F) ? 112 : ((65536 / (MINB*NTX)) / 8*8>255 ? 248 : (65536 / (MINB*NTX)) / 8*8);'),
  ('__global__ void __launch_bounds__(Cfg<L,FLAT>::NTX,Cfg<L,FLAT>::MINB) attn_kernel','__global__ void __maxnreg__((L==1 && FLAT) ? 112 : 128) attn_kernel')):
  assert s.count(a)==1
  s=s.replace(a,b)
 assert __import__('hashlib').sha256(s.encode()).hexdigest()=='de54f8e92dbb9417520122fde9252f8094f71fa53a7f91271bccb8e7edadf1c0'
 assert s.count('if (cl||pdl) {')==1
 s=s.replace('if (cl||pdl) {','if (cl||pdl||(L==1&&p.flat)) {')
 assert s.count('cudaLaunchAttribute attr[2];')==1
 s=s.replace('cudaLaunchAttribute attr[2];','cudaLaunchAttribute attr[3];')
 assert s.count('cfg.attrs=attr;\ncfg.numAttrs=na;')==1
 s=s.replace('cfg.attrs=attr;\ncfg.numAttrs=na;','if constexpr(L==1) if(p.flat) {\nattr[na].id=cudaLaunchAttributePreferredSharedMemoryCarveout;\nattr[na].val.sharedMemCarveout=70;\n++na;\n}\ncfg.attrs=attr;\ncfg.numAttrs=na;')
 assert __import__('hashlib').sha256(s.encode()).hexdigest()=='a78fd33174b3c81b2f34d9d1a50f30c1fee1d41135a10acb9ee996a7a4ff6611'
 return s
def _qfo_build():
 try:
  from torch.utils.cpp_extension import load_inline
  flags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr']
  _QFO_BUILT['producer']=load_inline('codex_qfo_rq_67cedc58b81f',cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);',cuda_sources=_qfo_source(),functions=['rqrun'],extra_cuda_cflags=flags+['-std=c++20'],verbose=False)
  _QFO_BUILT['attention']=load_inline('codex_qfo_att_a78fd33174b3',cpp_sources=ATT7_CPP_SRC,cuda_sources=_qfo_attention_source(),functions=['run'],extra_cuda_cflags=flags+['-DOKC_QDIRECT=1','-DOKC_PK2=1','-DOKC_W0ENABLE=0','-DOKC_SM90=1'],verbose=False)
 except Exception as e:
  _QFO_BUILT['error']=str(e)
class _QfoProjection:
 def __init__(self,old,new):self.old,self.new=old,new
 def rqrun(self,*args):
  if _QFO_ACTIVE:
   assert args[2].shape==(32,8192)
   return self.new.rqrun(0,*args[1:])
  return self.old.rqrun(*args)
 def __getattr__(self,key):return getattr(self.old,key)
class _QfoAttention:
 def __init__(self,old,new):self.old,self.new=old,new
 def run(self,*args):
  if _QFO_ACTIVE:
   assert args[13]==32 and args[14]==1 and args[18]==0
   return self.new.run(*args)
  return self.old.run(*args)
 def __getattr__(self,key):return getattr(self.old,key)
_qfo_previous_prepare=prepare
def prepare(weights):
 global _ATT7
 import threading,time
 start=time.monotonic()
 thread=threading.Thread(target=_qfo_build,daemon=True);thread.start()
 state=_qfo_previous_prepare(weights)
 thread.join(max(0.,285.-(time.monotonic()-start)))
 if 'attention' in _QFO_BUILT and ('qkv',32) in state.get('chen_rq',{}):
  route=state['chen_rq'][('qkv',32)]
  route['mod']=_QfoProjection(route.get('mod',_CHEN['_rqmod'][0]),_QFO_BUILT['producer'])
  _ATT7=_QfoAttention(_att7(),_QFO_BUILT['attention'])
  state['qkv_full_overlap']=True
 else:
  state['qkv_full_overlap_error']=_QFO_BUILT.get('error','preparation deadline or unsupported weights')
 return state
_qfo_previous_kernel=kernel_fn
def kernel_fn(data,state):
 global _QFO_ACTIVE
 cfg=data['config']
 _QFO_ACTIVE=bool(_QFO_ENABLED and state.get('qkv_full_overlap') and cfg['batch']==32 and cfg.get('q_len',1)==1 and cfg['window']==0)
 try:
  return _qfo_previous_kernel(data,state)
 finally:
  _QFO_ACTIVE=False
_cgu_prepare=prepare
_cgu_dense=dense
def prepare(weights):
 state=_cgu_prepare(weights)
 if 'ext' not in _CODEX_CG_BUILD:return state
 try:
  w=state['unpool_slice']
  if w.shape!=(1024,4096)or w.dtype!=torch.bfloat16:return state
  p=_codex_cg_pack(w,2)
  if p is None:return state
  c=p['C'].view(1024,512,4).int()
  code=torch.cat((c&15,c>>4),2).reshape(1024,4096)
  bits=(((code&8)<<4)|((p['base4']&255)+(code&7)))<<8|p['L'].int()
  tab=p['tab'];nc,pm=tab.shape[:2]
  pos=torch.arange(pm,device=w.device)[None,:]
  live=(pos>0)&(pos<=tab[:,0,0,None]);e=tab[live]
  ct=torch.arange(nc,device=w.device)[:,None].expand(nc,pm)[live]
  bits[ct*2+(e[:,0]>>16),e[:,0]&65535]=e[:,1]
  assert torch.equal(bits,w.view(torch.int16).int()&65535)
  p['ext']=_CODEX_CG_BUILD['ext'];state['cg_unpool']=p
 except Exception as ex:
  state.pop('cg_unpool',None)
  print('[cg unpool] retained fallback',type(ex).__name__,str(ex)[:120],flush=True)
 return state
def dense(x,w,T,state=None,name=None):
 p=state.get('cg_unpool')if state is not None else None
 if name=='un'and T==1 and p is not None and x.shape==(1,4096)and x.dtype==torch.bfloat16 and x.is_contiguous()and w.shape==(1024,4096):
  y=torch.empty((1,1024),device=x.device,dtype=torch.bfloat16)
  p['ext'].run(p['L'],p['C'],x,p['tab'],p['pmax'],y,p['base4'],True)
  return y.view(1,1,1024),1
 return _cgu_dense(x,w,T,state,name)
_T8R_EXT=None
def _t8r_source():
 s=_gle_source()
 edits=(
  ('int fnrec; };','int fnrec; const float* w16s; };'),
  ('          mbar_expect_tx(full0 + 8 * slot, 8 * 2048 + M * 2048);\n          for (int r = 0; r < 8; ++r)\n            bulk_g2s(s0 + r * 2048, reinterpret_cast<const uint8_t*>(ep.w32 + (size_t)(rt * 8 + r) * 8192 + kb), 2048, full0 + 8 * slot);',
   '''          if(ilv && ep.w16s){
            mbar_expect_tx(full0+8*slot,16384+M*2048);
            bulk_g2s(s0,reinterpret_cast<const uint8_t*>(ep.w16s+((size_t)(st/PER)*gridDim.x+cta)*4096),16384,full0+8*slot);
          }else{
            mbar_expect_tx(full0+8*slot,16384+M*2048);
            for(int r=0;r<8;++r)
              bulk_g2s(s0+r*2048,reinterpret_cast<const uint8_t*>(ep.w32+(size_t)(rt*8+r)*8192+kb),2048,full0+8*slot);
          }'''),
  ('    __shared__ int s_rlast;\nif (tid==0) {',
   '    __shared__ int s_rlast;\nif(ep.fpr){if(tid==0)s_rlast=0;}else if(tid==0){'),
  ('int64_t M, at::Tensor x32, at::Tensor w32, int64_t wpf) {',
   'int64_t M, at::Tensor x32, at::Tensor w32, int64_t wpf, at::Tensor w16s) {'),
  ('  g_gle.x32 = x32.data_ptr<float>(); g_gle.w32 = w32.data_ptr<float>(); g_gle.fpr = 1; g_gle.ilv = (int)wpf;',
   '''  g_gle.x32 = x32.data_ptr<float>(); g_gle.w32 = w32.data_ptr<float>(); g_gle.fpr = 1; g_gle.ilv = (int)wpf;
  TORCH_CHECK(M==8 && wpf==1 && w16s.is_cuda() && w16s.scalar_type()==at::kFloat && w16s.is_contiguous() && w16s.numel()==4*128*4096,"T8 router record");
  g_gle.w16s=w16s.data_ptr<float>();'''))
 for a,b in edits:
  assert s.count(a)==1,a[:80]
  s=s.replace(a,b,1)
 return s
def _t8r_ext():
 global _T8R_EXT
 if _T8R_EXT is None:
  s=_t8r_source();tag=_hashlib.md5(s.encode()).hexdigest()[:12]
  s=s.replace('sk2_kernel','sk2_kernel_t8r'+tag).replace('launch_sk2','launch_sk2_t8r'+tag).replace('void sk2(','void sk2_t8r'+tag+'(').replace('  sk2(Ws,','  sk2_t8r'+tag+'(Ws,').replace('void sk2f(','void sk2f_t8r'+tag+'(').replace('  sk2f(Ws,','  sk2f_t8r'+tag+'(Ws,')
  cpp='''#include <torch/extension.h>
void gle_pr(torch::Tensor Ws,torch::Tensor Wsr,torch::Tensor x,torch::Tensor out,torch::Tensor outr,torch::Tensor ptab,int64_t pmax,int64_t base4,torch::Tensor part,torch::Tensor rcnt,int64_t M,torch::Tensor x32,torch::Tensor w32,int64_t wpf,torch::Tensor w16s);
void sk2_set_pdl(int64_t n);
'''
  _T8R_EXT=load_inline('gle_t8r_'+tag,cpp,cuda_sources=s,functions=['gle_pr','sk2_set_pdl'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],verbose=False)
 return _T8R_EXT
_t8r_prior_prepare=prepare
def prepare(weights):
 st=_t8r_prior_prepare(weights)
 try:
  w=st.get('router_fp32');bst=st.get('bfp')
  if not isinstance(bst,dict) or not isinstance(w,torch.Tensor):return st
  if not(w.is_cuda and w.dtype==torch.float32 and w.shape==(256,8192) and w.is_contiguous()):return st
  ext=_t8r_ext()
  rec=w.view(32,8,4,4,512).permute(3,0,2,1,4).contiguous().view(4,128,4096)
  back=rec.view(4,32,4,8,512).permute(1,3,2,0,4).reshape(256,8192)
  assert torch.equal(back.view(torch.int32),w.view(torch.int32))
  st['t8_router_record']=(ext,rec)
  print('[T8 router] exact stage-major record admitted',flush=True)
 except Exception as ex:
  st.pop('t8_router_record',None)
  print('[T8 router] retained fallback',type(ex).__name__,str(ex)[:160],flush=True)
 return st
_t8r_prior_frt=_gle_frt
def _gle_frt(xb,x32,state):
 p=state.get('t8_router_record')
 if p is None or xb.shape[0]!=8 or GLE_ILV!=1:return _t8r_prior_frt(xb,x32,state)
 bst=state['bfp'];ext,rec=p;m=8;dev=xb.device
 if 'fused_part' not in bst:
  bst['fused_part']=torch.empty(32*4*32*8,dtype=torch.float32,device=dev)
  bst['fused_cnt']=torch.zeros(32,dtype=torch.int32,device=dev)
 _,stream,tab,pmax,base4,_=bst['sk2']['pooler']
 pooled=torch.empty((m,4096),device=dev,dtype=torch.bfloat16)
 logits=torch.empty((m,256),device=dev,dtype=torch.float32)
 _bfp_pdl(m,'pool');ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.gle_pr(stream,bst['sk2']['router'][1],xb,pooled,logits,tab,pmax,base4,bst['fused_part'],bst['fused_cnt'],m,x32,state['router_fp32'],int(GLE_ILV),rec)
 return pooled,bst['fused_part']
_B2_FOUR_HELPER=r"""// Four sufficient statistics, published in one cluster exchange.
// All ranks reduce the same rank/warp order. Each statistic is warp-uniform.
template<int NW> __device__ __forceinline__ void cluster_four(float (&q)[4],float4* sm,
    cg::cluster_group cluster,int rank) {
  constexpr int WPC=NW/8;
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
#pragma unroll
  for(int k=0;k<4;k++) q[k]=butterfly(q[k],16);
  if(lane==0 && warp<WPC) {
    const float4 v=make_float4(q[0],q[1],q[2],q[3]);
#pragma unroll
    for(int dst=0;dst<8;dst++) {
      float4* p=cluster.map_shared_rank(sm,dst);
      p[rank*WPC+warp]=v;
    }
  }
  cluster.sync();
  const float4 v=sm[lane&(NW-1)];
  q[0]=butterfly(v.x,NW/2);q[1]=butterfly(v.y,NW/2);
  q[2]=butterfly(v.z,NW/2);q[3]=butterfly(v.w,NW/2);
}
"""
_B2_FOUR_PREFIX=r"""float r2;
if constexpr(POST && !SLICED && !ROUTER) {
  float base[N],v[N];
#pragma unroll
  for(int k=0;k<N;k++) {base[k]=gm(alpha[k],s[k]);v[k]=gm(beta[k],b[k]);}
  float cross[N/2];
#pragma unroll
  for(int k=0;k<N/2;k++) cross[k]=gf(base[2*k],v[2*k],gm(base[2*k+1],v[2*k+1]));
#pragma unroll
  for(int width=N/2;width>1;width/=2) {
#pragma unroll
    for(int k=0;k<width/2;k++) cross[k]=ga(cross[2*k],cross[2*k+1]);
  }
  float q[4]={local_squares(b),local_squares(base),cross[0],local_squares(v)};
  __shared__ float4 four[NW];
  cluster_four<NW>(q,four,cluster,rank);
  const float r1=gr(q[0],1.e-8f);
#pragma unroll
  for(int k=0;k<N;k++) ns[k]=gf(beta[k],gm(b[k],r1),base[k]);
  const float c=gm(2.f*r1,q[2]);
  const float v2=gm(gm(r1,r1),q[3]);
  const float total=ga(ga(q[1],c),v2);
  const float magnitude=ga(ga(q[1],fabsf(c)),v2);
  // The boolean and all operands are identical in every warp and cluster rank.
  // NaN/overflow, exact zero and near-cancellation take the direct reduction.
  const bool stable=(total>0.001f*magnitude) && isfinite(total) && isfinite(magnitude);
  r2=gr(stable ? total : cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
#pragma unroll
  for(int r=0;r<repeats;r++) {
    const int col=logical*V+r*logical_threads*V;
    if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
  }
} else {
"""
_b2a=_GRAFT_GLUE_CUDA.index('float r1=gr(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);')
_b2z=_GRAFT_GLUE_CUDA.index('#pragma unroll\nfor(int r=0;r<repeats;r++) {\nint col=logical*V+r*logical_threads*V;\nfloat h[V];', _b2a)
_GRAFT_GLUE_CUDA=(_GRAFT_GLUE_CUDA[:_b2a] + _B2_FOUR_PREFIX + _GRAFT_GLUE_CUDA[_b2a:_b2z].replace("float r2=", "r2=") + "\n}\n" + _GRAFT_GLUE_CUDA[_b2z:])
_GRAFT_GLUE_CUDA=_GRAFT_GLUE_CUDA.replace('template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>', _B2_FOUR_HELPER + 'template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>', 1)
del _b2a, _b2z, _B2_FOUR_HELPER, _B2_FOUR_PREFIX
def _un128_weight_pdl_source():
    s = _CHEN['_rqsrc']([_CHEN['RQV'][1]])
    assert __import__('hashlib').sha256(s.encode()).hexdigest() == '54ee3422ec98af30624e95ec648bd08f22a9a78ff242b3698604cf23de970d64'
    assert '1519657155' in s
    s = s.replace('constexpr bool EARLY=(FL&32)!=0&&PRB==0;', 'constexpr bool EARLY=true;\nstatic_assert(NT==128&&ST==6&&GS==1&&MS==1&&FL==1519657155,"UN128 weight-prefill scope");', 1)
    start = s.index('if (EARLY) {', s.index('if (tid==(EARLY'))
    end = s.index('if (tid==(PW+2)*32&&XON)', start)
    part = s[start:end]
    x = 'for (int j=0; j<n; j++) {\nif (HINT) rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,px);\nelse rq_tile(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot);\n}'
    assert part.count(x) == 1
    part = part.replace(x, '// X contribution is issued only after the full predecessor wait.')
    part += '// All predecessor-produced activation reads remain after this full wait.\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nif(tid==PW*32) {\n uint64_t px=0;\n if(HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n for(int s=0;s<MS*ST&&s<KCS;s+=MS) {\n  const int n=(KCS-s<MS)?KCS-s:MS,slot=(s/MS)%ST;\n  for(int j=0;j<n;++j) {\n   if(HINT) rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,px);\n   else rq_tile(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot);\n  }\n }\n}\n'
    s = s[:start] + part + s[end:]
    assert s.count('cp.async.bulk.wait_group.read 0') == 3
    s = s.replace('cp.async.bulk.wait_group.read 0', 'cp.async.bulk.wait_group 0')
    s = s.replace('torch::Tensor out,int KS,int info) {', 'torch::Tensor out,int KS,int info,bool pdl) {', 1)
    launch = 'k<<<dim3(p.NB*((FL&16) ? 2 : 1),KS),dim3((FL&1024) ? 256 : 384),C::SMEM,at::cuda::getCurrentCUDAStream()>>>(p,tx,to);'
    assert s.count(launch) == 1
    s = s.replace(launch, 'cudaLaunchConfig_t cfg={};\ncfg.gridDim=dim3(p.NB*((FL&16)?2:1),KS);cfg.blockDim=dim3((FL&1024)?256:384);\ncfg.dynamicSmemBytes=C::SMEM;cfg.stream=at::cuda::getCurrentCUDAStream();\ncudaLaunchAttribute attr[1];\nif(pdl){attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;}\ncudaError_t launch=cudaLaunchKernelEx(&cfg,k,p,tx,to);\nif(launch!=cudaSuccess)return(int)launch;')
    call = 'case 0: return rq_go<128, 6, 1, 0, 0, 0, 1519657155, 1>(p, x, out, (int)KS, (int)info);'
    assert s.count(call) == 1
    s = s.replace(call, 'case 0: case 1: return rq_go<128, 6, 1, 0, 0, 0, 1519657155, 1>(p, x, out, (int)KS, (int)info,v==0);')
    assert __import__('hashlib').sha256(s.encode()).hexdigest() == '45d05eb879c44051944840509e71863a1d68309af5d22a70fbdb55f44fe6145f'
    return s
_UN128_PDL={}
def _un128_pdl_build():
 try:
  from torch.utils.cpp_extension import load_inline
  _UN128_PDL['ext']=load_inline('codex_un128_weightpdl_45d05eb879c44051',cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);',cuda_sources=_un128_weight_pdl_source(),functions=['rqrun'],extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--expt-relaxed-constexpr'])
 except Exception as ex:_UN128_PDL['error']=str(ex)
class _Un128WeightPdl:
 def __init__(self,old,new):self.old,self.new=old,new
 def rqrun(self,*a):
  if tuple(a[2].shape)==(128,4096) and tuple(a[3].shape)==(128,8192) and a[3].stride(0)==8256 and a[7]==2:return self.new.rqrun(0,*a[1:])
  return self.old.rqrun(*a)
 def __getattr__(self,k):return getattr(self.old,k)
_un128_pdl_prepare=prepare
def prepare(weights):
 import threading,time
 start=time.monotonic()
 thread=threading.Thread(target=_un128_pdl_build,daemon=True);thread.start()
 state=_un128_pdl_prepare(weights)
 thread.join(max(0.,285.-(time.monotonic()-start)))
 p=state.get('chen_rq',{}).get(('un',128))
 if 'ext' in _UN128_PDL and p is not None and (p['i'],p['n'],p['KS'],p.get('outpad'))==(1,8192,2,64):
  p['mod']=_Un128WeightPdl(p.get('mod',_CHEN['_rqmod'][0]),_UN128_PDL['ext'])
  state['un128_weight_pdl']=True
 return state
@triton.jit
def _r7_okc_post_norm_kernel(y_ptr,w_ptr,s_ptr,ids_ptr,ls_ptr,out_ptr,eps,local_count,TOPK:tl.constexpr,H:tl.constexpr,BLOCK_H:tl.constexpr):
    FAST:tl.constexpr=H==4096 and TOPK==8 and BLOCK_H==4096
    if FAST:
        tl.extra.cuda.gdc_launch_dependents()
    tok=tl.program_id(0)
    offs_k=tl.arange(0,TOPK)
    offs_h=tl.arange(0,BLOCK_H)
    hmask=offs_h<H
    if FAST:
        hi=tl.arange(0,BLOCK_H//2)
        packed=tl.load(w_ptr.to(tl.pointer_type(tl.uint32))+hi,mask=hi<H//2,other=0)
        packed=tl.inline_asm_elementwise(
            'griddepcontrol.wait; mov.b32 $0,$4; mov.b32 $1,$5; mov.b32 $2,$6; mov.b32 $3,$7;',
            constraints='=r,=r,=r,=r,r,r,r,r,~{memory}',args=[packed],dtype=tl.uint32,
            is_pure=False,pack=4)
        lo=(packed&65535).to(tl.uint16)
        up=(packed>>16).to(tl.uint16)
        w=tl.interleave(lo,up).to(tl.bfloat16,bitcast=True).to(tl.float32)
    else:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows=tok*TOPK+offs_k
    local_start=tl.load(ls_ptr)
    ids=tl.load(ids_ptr+rows)-local_start
    live=(ids>=0)&(ids<local_count)
    x=tl.load(y_ptr+rows[:,None]*H+offs_h[None,:],mask=live[:,None]&hmask[None,:],other=0.0).to(tl.float32)
    if not FAST:
        w=tl.load(w_ptr+offs_h,mask=hmask,other=0.0).to(tl.float32)
    yv=x*w[None,:]
    var=tl.sum(yv*yv,axis=1)/H
    s=tl.load(s_ptr+rows).to(tl.float32)
    scale=tl.where(live,s*tl.rsqrt(var+eps),0.0)
    acc=tl.sum(yv*scale[:,None],axis=0)
    tl.store(out_ptr+tok*H+offs_h,acc.to(out_ptr.dtype.element_ty),mask=hmask)
