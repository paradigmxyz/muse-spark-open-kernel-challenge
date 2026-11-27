#include <sgl_kernel/warp.cuh>
namespace sglang{
using u32 = uint32_t;
using u64 = uint64_t;
namespace verify_attention{
constexpr int kQLen=8;
constexpr int kBlockKeys=64;
constexpr int kConsumers=256,kThreads=kConsumers+128,kStages=4,kPageLead=3,kPageRing=8,kVtBufs=2,
              kStageBytes=kBlockKeys*128,kVtBytes=kBlockKeys*64,kRowsPerCta=128,kMaxBatch=128,
              kPlanPerLane=kMaxBatch/32,kMinSplitKeys=128,kMaxSplits=80,kTreeBytes=2*kQLen,
              kSmemBytes=2*kStages*kStageBytes+kVtBufs*2*kVtBytes+kPageRing*kBlockKeys*4+2*kStages*8;
constexpr float kPOff=8.f;
struct Params{
  const uint8_t*__restrict__ q;
  const uint8_t*__restrict__ k_cache;
  const uint8_t*__restrict__ v_cache;
  const int*__restrict__ page_table;
  const int*__restrict__ seqlens;
  const float*__restrict__ k_scale;
  const float*__restrict__ v_scale;
  float*__restrict__ mid_o;
  float*__restrict__ mid_lse;
  int*__restrict__ plan;
  float scale_log2;
  int64_t page_stride;
  int batch,num_q_heads,num_kv_heads,ctas,page_shift,window_left;
  int early_gather;
  const uint8_t*__restrict__ tree_mask;
};
SGL_DEVICE u32 smem_u32(const void*p){
  return(u32)__cvta_generic_to_shared(p);
}
SGL_DEVICE void cp_async16(u32 dst,const void*src,int src_bytes){
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(src_bytes));
}
SGL_DEVICE void cp_commit(){
  asm volatile("cp.async.commit_group;"::);
}
template<int N>SGL_DEVICE void cp_wait(){
  asm volatile("cp.async.wait_group %0;"::"n"(N));
}
SGL_DEVICE void mbar_init(u32 bar,int count){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");
}
SGL_DEVICE void mbar_wait(u32 bar,int parity){
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"::"r"(bar),"r"(parity):"memory");
}
SGL_DEVICE void cp_async_mbar_arrive(u32 bar){
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(bar):"memory");
}
SGL_DEVICE void fence_proxy_async(){
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
}
SGL_DEVICE void wgmma_fence(){
  asm volatile("wgmma.fence.sync.aligned;":::"memory");
}
SGL_DEVICE void wgmma_commit(){
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
}
SGL_DEVICE void wgmma_wait_all(){
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
}
SGL_DEVICE u64 make_desc(u32 addr,u32 lbo,u32 sbo,u64 layout){
  return(u64)((addr&0x3FFFF)>>4)|((u64)(lbo>>4)<<16)|((u64)(sbo>>4)<<32)|(layout<<62);
}
SGL_DEVICE u64 join_desc(u32 lo,u32 hi){
  u64 r;
  asm("mov.b64 %0, {%1, %2};":"=l"(r):"r"(lo),"r"(hi));
  return r;
}
#define VA_WGMMA                                                                                                 \
  "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
#define VA_D4(c, i) c(d[i]), c(d[i + 1]), c(d[i + 2]), c(d[i + 3])
#define VA_D32(c) VA_D4(c, 0), VA_D4(c, 4), VA_D4(c, 8), VA_D4(c, 12), VA_D4(c, 16), VA_D4(c, 20), VA_D4(c, 24), VA_D4(c, 28)
SGL_DEVICE void wgmma_m64n64k32(float*d,const u32*a,u64 desc){
  asm volatile("{\n" VA_WGMMA "{%32,%33,%34,%35}, %36, 1, 1, 1;\n}\n":VA_D32("+f"):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
SGL_DEVICE void wgmma_qk_m64n64k64(float*d,const u32(&a)[2][4],u64 desc0,u64 desc1){
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n" VA_WGMMA "{%32,%33,%34,%35}, %40, p, 1, 1;\n"
               "setp.ne.b32 p, 1, 0;\n" VA_WGMMA "{%36,%37,%38,%39}, %41, p, 1, 1;\n}\n":VA_D32("=f")
               :"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"l"(desc0),"l"(desc1):"memory");
}
SGL_DEVICE void pin(float(&r)[32]){
#pragma unroll
  for(int i=0;i<32;++i)
    asm volatile("":"+f"(r[i])::"memory");
}
SGL_DEVICE void pin(u32(&r)[2][4]){
#pragma unroll
  for(int i=0;i<2;++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("" : "+r"(r[i][j])::"memory");
}
SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
SGL_DEVICE u32 to_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return (u32)lo | ((u32)hi << 16);
}
SGL_DEVICE int visible_keys(const Params& p, int len) {
  len = max(len, 0);
  return p.window_left < 0 ? len : min(len, p.window_left + kQLen);
}
struct Split {
  int request, index, count, keys;
};
SGL_DEVICE bool plan_split(const Params& p, Split& out) {
  const int lane = threadIdx.x & 31, id = blockIdx.x;
  int keys[kPlanPerLane],count[kPlanPerLane];
  int lane_keys=0;
#pragma unroll
  for(int r=0;r<kPlanPerLane;++r){
    const int b=lane*kPlanPerLane+r;
    keys[r]=b<p.batch?visible_keys(p,p.seqlens[b]):0;
    lane_keys+=keys[r];
  }
  const int keys_upto=device::warp::inclusive_sum(lane_keys,lane);
  const int64_t total=__shfl_sync(0xffffffffu,keys_upto,31),extra=p.ctas-p.batch;
  const auto share=[&](int upto){return total?(int)(((int64_t)upto*extra+total/2)/total):0;};
  int upto=keys_upto-lane_keys,share_below=share(upto),lane_cnt=0;
#pragma unroll
  for(int r=0;r<kPlanPerLane;++r){
    upto+=keys[r];
    const int share_upto=share(upto);
    const int bound=max(1,min((keys[r]+kMinSplitKeys-1)/kMinSplitKeys,kMaxSplits));
    count[r]=lane*kPlanPerLane+r<p.batch?min(share_upto-share_below+1,bound):0;
    share_below=share_upto;
    lane_cnt+=count[r];
  }
  int first=device::warp::inclusive_sum(lane_cnt,lane)-lane_cnt;
  const bool write_plan=id==0&&blockIdx.z==0&&threadIdx.x<32;
  bool mine=false;
#pragma unroll
  for(int r=0;r<kPlanPerLane;++r){
    const int b=lane*kPlanPerLane+r;
    if(id>=first&&id<first+count[r]){
      mine=true;
      out={b,id-first,count[r],keys[r]};
    }
    if(write_plan&&b<p.batch){
      p.plan[2*b]=first;
      p.plan[2*b+1]=count[r];
    }
    first+=count[r];
  }
  const u32 owner=__ballot_sync(0xffffffffu,mine);
  if(!owner)return false;
  const int src=__ffs(owner)-1;
  out.request=__shfl_sync(0xffffffffu,out.request,src);
  out.index=__shfl_sync(0xffffffffu,out.index,src);
  out.count=__shfl_sync(0xffffffffu,out.count,src);
  out.keys=__shfl_sync(0xffffffffu,out.keys,src);
  return true;
}
template<bool kUsePDL,bool kTree>__global__ void __launch_bounds__(kThreads,2)verify_attention_kernel(const __grid_constant__ Params p){
  extern __shared__ __align__(1024)uint8_t smem[];
  const u32 k_ring=smem_u32(smem),v_ring=k_ring+kStages*kStageBytes;
  uint8_t*vt_smem=smem+2*kStages*kStageBytes;
  int*page_ring=(int*)(vt_smem+kVtBufs*2*kVtBytes);
  const u32 full_bar=smem_u32(page_ring+kPageRing*kBlockKeys),empty_bar=full_bar+kStages*8;
  uint8_t*tree_rows=smem+kSmemBytes;
  if(!p.early_gather)device::PDLWaitPrimary<kUsePDL>();
  Split split{};
  if(!plan_split(p,split))return;
  const int tid=threadIdx.x,lane=tid&31,warp=(tid>>5)&3,g=lane>>2,t4=lane&3;
  const int head_local=__shfl_sync(0xffffffffu,tid>>7,0),kv_head=2*blockIdx.z+head_local;
  const int b=split.request,total=max(p.seqlens[b],0),seq=total-kQLen,lo=total-split.keys;
  const int chunk=((split.keys+split.count-1)/split.count+kBlockKeys-1)/kBlockKeys*kBlockKeys;
  const int start=lo+split.index*chunk,end=min(start+chunk,total);
  const int tiles=end>start?(end-start+kBlockKeys-1)/kBlockKeys:0;
  const int ntiles=kTree?__shfl_sync(0xffffffffu,tiles,0):tiles;
  const int page_mask=(1<<p.page_shift)-1;
  const int*pages=p.page_table+(int64_t)b*p.page_stride;
  const u32 row_bytes=(u32)p.num_kv_heads*64;
  const int kv_off=blockIdx.z*128+(tid&7)*16;
  const int ptid=tid-kConsumers;
  const auto issue_pages=[&](int i){
    const int t0=start+i*kBlockKeys;
    int*slot=page_ring+(i&(kPageRing-1))*kBlockKeys;
    if(ptid>=kBlockKeys||t0>=end)return;
    const int e0=t0>>p.page_shift,e1=(min(t0+kBlockKeys,end)-1)>>p.page_shift;
    if(e0+ptid<=e1)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"::"r"(smem_u32(slot+ptid)),"l"(pages+e0+ptid));
  };
  const int row_k=ptid>>3;
  const u32 row_dst=(u32)(row_k*128+(((ptid&7)^(row_k&7))<<4));
  const uint8_t*k_src=p.k_cache+kv_off,*v_src=p.v_cache+kv_off;
  const auto issue_kv=[&](int i){
    const int t0=start+i*kBlockKeys,e0=t0>>p.page_shift;
    const int*slot=page_ring+(i&(kPageRing-1))*kBlockKeys;
    const u32 kd=k_ring+(i%kStages)*kStageBytes+row_dst;
    const u32 vd=v_ring+(i%kStages)*kStageBytes+row_dst;
#pragma unroll
    for(int u=0;u<4;++u){
      const int t=t0+row_k+16*u;
      const bool ok=t<end;
      const int row=ok?(slot[(t>>p.page_shift)-e0]<<p.page_shift)+(t&page_mask):0;
      const u64 off=(u64)(u32)row*row_bytes;
      cp_async16(kd+u*16*128,k_src+off,ok?16:0);
      cp_async16(vd+u*16*128,v_src+off,ok?16:0);
    }
  };
  if(tid==0){
#pragma unroll
    for(int i=0;i<kStages;++i){
      mbar_init(full_bar+8*i,128);
      mbar_init(empty_bar+8*i,kConsumers/32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
  if(kTree&&tid<kQLen){
    const uint8_t*paths=p.tree_mask+b*kQLen;
    const u32 path=paths[tid];
    const int depth=__popc(path)-1;
    u32 block=0;
#pragma unroll
    for(int j=0;j<kQLen;++j){
      const bool in_window=p.window_left<0||depth-(__popc(paths[j])-1)<=p.window_left;
      if((path>>j&1)&&in_window)block|=1u<<j;
    }
    tree_rows[2*tid]=block;
    tree_rows[2*tid+1]=depth;
  }
  __syncthreads();
  if(tid>=kConsumers){
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
#pragma unroll
    for(int i=0;i<kStages-1+kPageLead;++i)issue_pages(i);
    cp_commit();
    cp_wait<0>();
    asm volatile("bar.sync 3, 128;":::"memory");
    for(int j=0;j<ntiles;++j){
      if(j>=1){
        cp_wait<kStages-2+kPageLead>();
        asm volatile("bar.sync 3, 128;":::"memory");
      }
      if(j>=kStages)mbar_wait(empty_bar+8*(j%kStages),(j/kStages-1)&1);
      if(start+(j+1)*kBlockKeys>seq)device::PDLWaitPrimary<kUsePDL>();
      issue_kv(j);
      cp_async_mbar_arrive(full_bar+8*(j%kStages));
      if(j+kStages-1+kPageLead<ntiles)issue_pages(j+kStages-1+kPageLead);
      cp_commit();
    }
    cp_wait<0>();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;":::"memory");
  u32 tr_src,tr_dst,tr_perm0,tr_perm1;
  {
    const int matrix=lane>>3,r=lane&7;
    const int key=16*warp+r,chunk16=4*head_local+matrix,dim0=16*matrix+2*r;
    tr_src=v_ring+key*128+((chunk16^(key&7))<<4);
    tr_dst=smem_u32(vt_smem)+head_local*kVtBytes+dim0*64+((warp^((dim0>>1)&3))<<4)+64u*((r>>2)&1);
    tr_perm0=(lane>>4)?0x7531u:0x6420u;
    tr_perm1=tr_perm0^0x1111u;
  }
  const auto transpose_v=[&](int i){
    u32 ra[4],rb[4];
    const u32 src=tr_src+(i%kStages)*kStageBytes;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(ra[0]),"=r"(ra[1]),"=r"(ra[2]),"=r"(ra[3]):"r"(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+1024];":"=r"(rb[0]),"=r"(rb[1]),"=r"(rb[2]),"=r"(rb[3]):"r"(src));
    u32 even[4],odd[4];
#pragma unroll
    for(int dg=0;dg<4;++dg){
      even[dg]=__byte_perm(ra[dg],rb[dg],tr_perm0);
      odd[dg]=__byte_perm(ra[dg],rb[dg],tr_perm1);
    }
    const u32 dst=tr_dst+(i%kVtBufs)*2*kVtBytes;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"::"r"(dst),"r"(even[0]),"r"(even[1]),"r"(even[2]),"r"(even[3]):"memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"::"r"(dst^64u),"r"(odd[0]),"r"(odd[1]),"r"(odd[2]),"r"(odd[3]):"memory");
  };
  device::PDLWaitPrimary<kUsePDL>();
  u32 qa[2][4];
  {
    const int q_head=kv_head*8+2*warp;
    const uint8_t*q0=p.q+((int64_t)(b*kQLen+g)*p.num_q_heads+q_head)*64+4*t4;
#pragma unroll
    for(int ks=0;ks<2;++ks)
#pragma unroll
      for(int n=0;n<4;++n)qa[ks][n]=*(const u32*)(q0+ks*32+(n&1)*64+(n>>1)*16);
  }
  const float sc=p.scale_log2*p.k_scale[0];
  const int first_key=p.window_left<0?0:seq+(kTree?kQLen-1:g)-p.window_left-start;
  const int last_key=min(end-1,kTree?seq-1:seq+g)-start;
  float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;
  float o[32],s[32];
  u32 pa[2][4];
#pragma unroll
  for(int n=0;n<32;++n)o[n]=0.f;
  const u64 k_desc = make_desc(k_ring + 64 * head_local, 16, 1024, 1);
  const u32 kd_lo=(u32)k_desc,kd_hi=(u32)(k_desc>>32);
  const u64 vt_desc=make_desc(smem_u32(vt_smem)+head_local*kVtBytes,16,512,2);
  const u32 vd_lo=(u32)vt_desc,vd_hi=(u32)(vt_desc>>32);
  if(ntiles>0){
    mbar_wait(full_bar,0);
    fence_proxy_async();
    transpose_v(0);
  }
  const auto step=[&](int i){
    if(i+1<ntiles)mbar_wait(full_bar+8*((i+1)%kStages),((i+1)/kStages)&1);
    wgmma_wait_all();
    pin(pa);
    pin(o);
    fence_proxy_async();
    asm volatile("bar.sync %0, 128;"::"r"(1+head_local):"memory");
    const u32 kd=kd_lo+(u32)((i%kStages)*(kStageBytes>>4));
    wgmma_fence();
    wgmma_qk_m64n64k64(s,qa,join_desc(kd,kd_hi),join_desc(kd+2,kd_hi));
    wgmma_commit();
    if(i+1<ntiles)transpose_v(i+1);
    wgmma_wait_all();
    pin(s);
    __syncwarp();
    if(lane==0)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(empty_bar+8*(i%kStages)):"memory");
    const int t0=i*kBlockKeys;
    if(t0+kBlockKeys-1>last_key||t0<first_key){
      const u32 block=kTree?tree_rows[2*g]:0;
      const int first=kTree?first_key-(kQLen-1)+tree_rows[2*g+1]:first_key;
#pragma unroll
      for(int j=0;j<8;++j)
#pragma unroll
        for(int e=0;e<2;++e){
          const int key=t0+8*j+2*t4+e;
          const u32 row=key-last_key-1;
          const bool on_path=kTree&&(row<kQLen)&(block>>(row&7));
          if((key>last_key&&!on_path)||key<first)s[4*j+e]=s[4*j+2+e]=-INFINITY;
        }
    }
    float mx0=m0,mx1=m1;
#pragma unroll
    for(int j=0;j<8;++j){
      mx0=fmaxf(mx0,fmaxf(s[4*j],s[4*j+1]));
      mx1=fmaxf(mx1,fmaxf(s[4*j+2],s[4*j+3]));
    }
    mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,1));
    mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,2));
    mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,1));
    mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,2));
    const float a0=ex2((m0-mx0)*sc),a1=ex2((m1-mx1)*sc);
    m0=mx0;
    m1=mx1;
    const float bias0=mx0*sc-kPOff,bias1=mx1*sc-kPOff;
    l0*=a0;
    l1*=a1;
#pragma unroll
    for(int j=0;j<8;++j){
#pragma unroll
      for(int e=0;e<4;++e)s[4*j+e]=ex2(fmaf(s[4*j+e],sc,e&2?-bias1:-bias0));
      l0+=s[4*j];
      l0+=s[4*j+1];
      l1+=s[4*j+2];
      l1+=s[4*j+3];
    }
#pragma unroll
    for(int kk=0;kk<2;++kk)
#pragma unroll
      for(int hi=0;hi<2;++hi){
        const int j0=4*kk+2*hi,j1=j0+1;
        pa[kk][2*hi]=to_e4m3x4(s[4*j0],s[4*j0+1],s[4*j1],s[4*j1+1]);
        pa[kk][2*hi+1]=to_e4m3x4(s[4*j0+2],s[4*j0+3],s[4*j1+2],s[4*j1+3]);
      }
#pragma unroll
    for(int n=0;n<32;++n)o[n]*=n&2?a1:a0;
    const u32 vd=vd_lo+(u32)((i%kVtBufs)*2*(kVtBytes>>4));
    wgmma_fence();
    wgmma_m64n64k32(o,pa[0],join_desc(vd,vd_hi));
    wgmma_m64n64k32(o,pa[1],join_desc(vd+2,vd_hi));
    wgmma_commit();
  };
  for(int i=0;i<ntiles;i+=2){
    step(i);
    if(i+1<ntiles)step(i+1);
  }
  wgmma_wait_all();
  pin(pa);
  pin(o);
  device::PDLTriggerSecondary<kUsePDL>();
  l0+=__shfl_xor_sync(0xffffffffu,l0,2);
  l0+=__shfl_xor_sync(0xffffffffu,l0,1);
  l1+=__shfl_xor_sync(0xffffffffu,l1,2);
  l1+=__shfl_xor_sync(0xffffffffu,l1,1);
  const float vs=p.v_scale[0];
  const float r0=l0>0.f?(1.f/l0)*vs:0.f,r1=l1>0.f?(1.f/l1)*vs:0.f;
  const int64_t row0=((int64_t)blockIdx.z*p.ctas+blockIdx.x)*kRowsPerCta+(head_local*8+2*warp)*8+g,row1=row0+8;
#pragma unroll
  for(int n=0;n<8;++n){
    *(float2*)(p.mid_o+row0*64+8*n+2*t4)=make_float2(o[4*n]*r0,o[4*n+1]*r0);
    *(float2*)(p.mid_o+row1*64+8*n+2*t4)=make_float2(o[4*n+2]*r1,o[4*n+3]*r1);
  }
  if(t4==0){
    p.mid_lse[row0]=l0>0.f?m0*sc+__log2f(l0)-kPOff:-1e30f;
    p.mid_lse[row1]=l1>0.f?m1*sc+__log2f(l1)-kPOff:-1e30f;
  }
}
}
template<bool kUsePDL>struct VerifyAttention{
  using TV=const tvm::ffi::TensorView;
  static void run(TV q,TV k_cache,TV v_cache,TV page_table,TV cache_seqlens,TV k_scale,TV v_scale,TV mid_o,
                  TV mid_lse,TV plan,double scale_log2,int64_t ctas,int64_t window_left,int64_t early_gather,
                  const tvm::ffi::Optional<tvm::ffi::TensorView>tree_mask){
    namespace va=verify_attention;
    const int64_t hkv=k_cache.size(2);
    const auto params=va::Params{
        .q=(const uint8_t*)q.data_ptr(),.k_cache=(const uint8_t*)k_cache.data_ptr(),.v_cache=(const uint8_t*)v_cache.data_ptr(),
        .page_table=(const int*)page_table.data_ptr(),.seqlens=(const int*)cache_seqlens.data_ptr(),.k_scale=(const float*)k_scale.data_ptr(),
        .v_scale=(const float*)v_scale.data_ptr(),.mid_o=(float*)mid_o.data_ptr(),.mid_lse=(float*)mid_lse.data_ptr(),.plan=(int*)plan.data_ptr(),
        .scale_log2=(float)scale_log2,.page_stride=page_table.stride(0),.batch=(int)cache_seqlens.size(0),.num_q_heads=(int)q.size(1),.num_kv_heads=(int)hkv,
        .ctas=(int)ctas,.page_shift=__builtin_ctzll(k_cache.size(1)),.window_left=(int)window_left,.early_gather=early_gather!=0,
        .tree_mask=tree_mask.has_value()?(const uint8_t*)tree_mask.value().data_ptr():nullptr,};
    const auto kernel=params.tree_mask?va::verify_attention_kernel<kUsePDL,true>:va::verify_attention_kernel<kUsePDL,false>;
    const int smem_bytes=va::kSmemBytes+(params.tree_mask?va::kTreeBytes:0);
    cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_bytes);
    host::LaunchKernel(dim3(ctas,1,hkv/2),va::kThreads,q.device(),smem_bytes).enable_pdl(kUsePDL)(kernel,params);
  }
};
}
