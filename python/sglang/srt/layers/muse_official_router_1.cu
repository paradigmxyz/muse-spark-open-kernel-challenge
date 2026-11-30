// Extracted from muse_official_router.py; original attributions and license notices remain there.


#include <cuda_runtime.h>
#include <algorithm>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace router_wgmma32 {
struct BP { void* out; int m, N, K, KC, NH; float* ws; int* cnt; };

__device__ __forceinline__ uint64_t bdesc(uint32_t s) {
  return (uint64_t)((s & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void bwait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P;\nWT: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra WT;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void barr(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void btma(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void wb32(float* d, uint64_t da, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(sd));
}

static PFN_cuTensorMapEncodeTiled_v12000 g_benc = nullptr;
static bool bmap(CUtensorMap* m, const void* p, int K, int rows, int box) {
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t bx[2] = {64, (cuuint32_t)box}, es[2] = {1, 1};
  return g_benc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// Read a 32-row hi/lo tile from [4,128,2,64,64] without another weight bank.
static bool common_weight_map(CUtensorMap* map, const void* pointer) {
  cuuint64_t dims[5]={64,64,2,128,4};
  cuuint64_t strides[4]={128,8192,16384,2097152};
  cuuint32_t box[5]={64,32,2,1,1}, element_strides[5]={1,1,1,1,1};
  return g_benc(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,5,const_cast<void*>(pointer),
                dims,strides,box,element_strides,CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}
__device__ __forceinline__ void common_weight_tile(
    uint32_t dst,const CUtensorMap* map,int kt,int nt,uint32_t bar,uint64_t policy) {
  const int row=(nt&1)*32, tile=nt/2;
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1, {%2,%3,%2,%4,%5}], [%6], %7;"
               ::"r"(dst),"l"(map),"r"(0),"r"(row),"r"(kt),"r"(tile),"r"(bar),"l"(policy):"memory");
}
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 routertail_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}

template<int QS,int S>
__global__ __launch_bounds__(160) void kernel(const __grid_constant__ CUtensorMap wm,const __grid_constant__ CUtensorMap xm,float* out,int m) {
 constexpr int SBA=12288, RED=(QS*SBA+QS*16+127)&~127, OWN=64;
 extern __shared__ __align__(1024) unsigned char mem[];
 uint32_t sb=(uint32_t)__cvta_generic_to_shared(mem),full=sb+QS*SBA,empty=full+QS*8;
 float4* recv=(float4*)(mem+RED);float* part=(float*)mem;
 uint32_t rb=sb+RED+S*OWN*16;
 int tid=threadIdx.x,rank=blockIdx.x%S,ntile=blockIdx.x/S,tile=blockIdx.y;
 int lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
 if(tid==0){
  for(int s=0;s<QS;s++){
   routertail_init(full+s*8,1);routertail_init(empty+s*8,1);
  }
  if(rank<4){routertail_init(rb,1);routertail_expect(rb,S*OWN*16);}
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
 }
 __syncthreads();
 asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
 constexpr int NK=128/S;
 float d[16];
 if(tid==128){
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  for(int c=0;c<NK;c++){
   int s=c%QS;
   if(c>=QS)bwait(empty+s*8,((c/QS)-1)&1);
   uint32_t bar=full+s*8,dst=sb+s*SBA;
   routertail_expect(bar,SBA);
   common_weight_tile(dst,&wm,rank*NK+c,ntile,bar,pw);
   btma(dst+8192,&xm,(rank*NK+c)*64,tile*32,bar,px);
  }
 } else if(tid<128){
  for(int c=0;c<NK;c++){
   int s=c%QS;bwait(full+s*8,(c/QS)&1);
   asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
   for(int j=0;j<4;j++)wb32(d,bdesc(sb+s*SBA)+2*j,bdesc(sb+s*SBA+8192)+2*j,(c|j)!=0);
   asm volatile("wgmma.commit_group.sync.aligned;wgmma.wait_group.sync.aligned 1;":::"memory");
   if(c>0&&tid==0)barr(empty+((c-1)%QS)*8);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
 }

 __syncthreads();
 if(tid<128){
  int r=warp*16+g;
#pragma unroll
  for(int i=0;i<4;i++){
   part[r*32+8*i+2*t]=d[4*i];part[r*32+8*i+2*t+1]=d[4*i+1];
   part[(r+8)*32+8*i+2*t]=d[4*i+2];part[(r+8)*32+8*i+2*t+1]=d[4*i+3];
  }
 }
 __syncthreads();
 asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
 if(tid<128){
#pragma unroll
  for(int it=0;it<2;it++){
   int v=tid+it*128,r=v/8,tk=(v%8)*4,owner=v/OWN,local=v%OWN;
   float4 hi=*((float4*)(part+r*32+tk)),lo=*((float4*)(part+(r+32)*32+tk));
   routertail_add(hi,lo);
   routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),owner),hi,routertail_map(rb,owner));
  }
 }
 if(rank<4&&tid<OWN){
  routertail_wait(rb,0);
  float4 v=make_float4(0,0,0,0);
#pragma unroll
  for(int r=0;r<S;r++)routertail_add(v,recv[r*OWN+tid]);
  int idx=rank*OWN+tid,n=ntile*32+idx/8,tk=tile*32+(idx%8)*4;
  if(tk<m)out[tk*256+n]=v.x;
  if(tk+1<m)out[(tk+1)*256+n]=v.y;
  if(tk+2<m)out[(tk+2)*256+n]=v.z;
  if(tk+3<m)out[(tk+3)*256+n]=v.w;
 }
}
template<int QS,int S>
int64_t launch(const void* w,const void* x,void* out,int m,cudaStream_t st,int query){
 constexpr int RED=(QS*12288+QS*16+127)&~127,SM=RED+S*64*16+16;
 auto k=kernel<QS,S>;
 cudaError_t e=cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);if(e)return -(1000+(int)e);
 e=cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e)return -(2000+(int)e);
 if(query){cudaFuncAttributes a;e=cudaFuncGetAttributes(&a,k);if(e)return -(3000+(int)e);return a.numRegs*10000+a.localSizeBytes;}
 if(!g_benc){cudaDriverEntryPointQueryResult q;if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&g_benc,12000,cudaEnableDefault,&q)!=cudaSuccess||!g_benc)return -3;}
 CUtensorMap wm,xm;
 if(!common_weight_map(&wm,w)||!bmap(&xm,x,8192,m,32))return -4;
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(8*S,(m+31)/32,1);cfg.blockDim=dim3(160,1,1);cfg.dynamicSmemBytes=SM;cfg.stream=st;cfg.attrs=&attr;cfg.numAttrs=1;
 e=cudaLaunchKernelEx(&cfg,k,wm,xm,(float*)out,m);return (int)e;
}
int64_t dispatch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query){
if(id==0)return launch<12,8>((void*)w,(void*)x,(void*)out,m,(cudaStream_t)stream,query);
return -99;
}
}
int64_t rw32_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query){return router_wgmma32::dispatch(id,w,x,out,m,stream,query);}
