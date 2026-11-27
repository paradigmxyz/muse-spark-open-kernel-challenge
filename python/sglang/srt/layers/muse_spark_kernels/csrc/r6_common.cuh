using u8=uint8_t;using u32=uint32_t;using u64=uint64_t;using bf16=__nv_bfloat16;using bf162=__nv_bfloat162;using torch::Tensor;
#define DEV __device__ __forceinline__
#define PTR(T,p) reinterpret_cast<T*>(p)
#define UNROLL _Pragma("unroll")
#define NO_UNROLL _Pragma("unroll 1")
#define FOR(i,n) for(int i=0;i<(n);++i)
#define UFOR(i,n) UNROLL FOR(i,n)
constexpr u32 FULL=0xffffffffu;
#define SHFL(...) __shfl_sync(FULL,__VA_ARGS__)
#define SHFL_XOR(...) __shfl_xor_sync(FULL,__VA_ARGS__)
#define SHFL_UP(...) __shfl_up_sync(FULL,__VA_ARGS__)
#define BALLOT(...) __ballot_sync(FULL,__VA_ARGS__)
#define ASM(...) asm volatile(__VA_ARGS__)
DEV u32 su32(const void*p){return(u32)__cvta_generic_to_shared(p);}
DEV void mbar_init(u32 bar,u32 count){ASM("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(bar),"r"(count):"memory");}
DEV void mbar_expect_tx(u32 bar,u32 bytes){ASM("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(bytes):"memory");}
DEV void mbar_arrive(u32 bar){ASM("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(bar):"memory");}
DEV void cp_async_mbar_arrive(u32 bar){ASM("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(bar):"memory");}
DEV u32 mbar_try(u32 bar,u32 ph){u32 ok;ASM("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;\nselp.u32 %0,1,0,p;\n}\n"
:"=r"(ok):"r"(bar),"r"(ph):"memory");return ok;}
DEV void mbar_wait(u32 bar,u32 ph){if(mbar_try(bar,ph))return;while(!mbar_try(bar,ph)){}}
DEV void mbar_wait_c(u32 bar,u32 ph){while(!mbar_try(bar,ph)){}}
DEV bool elect1(){u32 pr;ASM("{\n.reg .pred P;\nelect.sync _|P,0xffffffff;\nselp.u32 %0,1,0,P;\n}\n":"=r"(pr));return pr!=0;}
template<typename T>DEV T ld_acquire(const T*p){T v;ASM("ld.acquire.gpu.global.b32 %0,[%1];":"=r"(v):"l"(p):"memory");return v;}
DEV void named_bar(int id,int n){ASM("bar.sync %0,%1;"::"r"(id),"r"(n):"memory");}
DEV void bar_arrive(int id,int n){ASM("bar.arrive %0,%1;"::"r"(id),"r"(n):"memory");}
template<int R>DEV void setmaxnreg_inc(){ASM("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(R));}
template<int R>DEV void setmaxnreg_dec(){ASM("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(R));}
DEV u64 pol_first(){u64 p;ASM("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p));return p;}
DEV u64 pol_evict_normal(){u64 p;ASM("createpolicy.fractional.L2::evict_normal.b64 %0,1.0;":"=l"(p));return p;}
DEV void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar){ASM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}
DEV void bulk_hint(u32 dst,const void*src,u32 bytes,u32 bar,u64 pol){
ASM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}
template<int SBO,int SW>DEV u64 desc_sw(u32 addr){return(u64)((addr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(SBO>>4)<<32)|((u64)SW<<62);}
DEV void wg_fence(){ASM("wgmma.fence.sync.aligned;":::"memory");}
DEV void wg_commit(){ASM("wgmma.commit_group.sync.aligned;":::"memory");}
template<int K>DEV void wg_wait(){ASM("wgmma.wait_group.sync.aligned %0;"::"n"(K):"memory");}
DEV void fence_async(){ASM("fence.proxy.async.shared::cta;":::"memory");}
DEV void pdl_wait(){ASM("griddepcontrol.wait;":::"memory");}
DEV void pdl_launch(){ASM("griddepcontrol.launch_dependents;":::"memory");}
DEV void mbar_init_fence(){ASM("fence.mbarrier_init.release.cluster;":::"memory");}
DEV uint4 lds128(u32 a){uint4 v;ASM("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}
DEV uint2 lds64(u32 a){uint2 v;ASM("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"r"(a):"memory");return v;}
DEV void ldsm4(u32 addr,u32*r){ASM("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
:"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr):"memory");}
DEV u32 lds32(u32 a){u32 v;ASM("ld.shared.b32 %0,[%1];":"=r"(v):"r"(a):"memory");return v;}
DEV float bf_lo(u32 x){return __uint_as_float(x<<16);}
DEV float bf_hi(u32 x){return __uint_as_float(x&0xFFFF0000u);}
DEV u32 hmul2(u32 a,u32 b){u32 d;asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(d):"r"(a),"r"(b));return d;}
DEV u32 bc_lo(u32 v){u32 d;asm("{\n.reg .b16 l,h;\nmov.b32 {l,h},%1;\nmov.b32 %0,{l,l};\n}":"=r"(d):"r"(v));return d;}
DEV u32 bc_hi(u32 v){u32 d;asm("{\n.reg .b16 l,h;\nmov.b32 {l,h},%1;\nmov.b32 %0,{h,h};\n}":"=r"(d):"r"(v));return d;}
DEV u32 pack_bf2(float lo,float hi){const auto h=__floats2bfloat162_rn(lo,hi);return*(const u32*)&h;}
DEV void mma16816(float*c,const u32*a,u32 b0,u32 b1){ASM("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
"{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
DEV float silu_mul(float g,float u){return __fdividef(g,1.f+__expf(-g))*u;}
#ifdef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
template<int N,class A>DEV void wgmma(float*d,A a,u64 b){
using namespace cute::SM90::GMMA;
using T=cute::bfloat16_t;
using Shape=cute::Shape<cute::_64,cute::Int<N>,cute::_16>;[&]<size_t...I>(std::index_sequence<I...>){
if constexpr(std::is_pointer_v<A>)rs_op_selector<T,T,float,Shape>().fma(a[0],a[1],a[2],a[3],b,d[I]...);else ss_op_selector<T,T,float,Shape>().fma(a,b,d[I]...);
}(std::make_index_sequence<N/2>{});}
#endif
template<typename K,typename...A>
static cudaError_t launch_pdl(K kernel,dim3 grid,dim3 block,size_t smem,cudaStream_t st,A&&...args){cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
const cudaLaunchConfig_t cfg={grid,block,smem,st,at,1};return cudaLaunchKernelEx(&cfg,kernel,std::forward<A>(args)...);}
