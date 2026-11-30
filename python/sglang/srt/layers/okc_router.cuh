// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 gauravjain14; vjeux; alygg77; Nathen Fernandes. See okc_router.py.
typedef unsigned long long u64;
typedef unsigned int u32;
__device__ __forceinline__ u64 gtime(){u64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ __forceinline__ u32 smem_u32(const void*p){return(u32)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void mbar_init(u32 b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n));}
__device__ __forceinline__ void mbar_expect(u32 b,u32 bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(bytes):"memory");
}
__device__ __forceinline__ void mbar_arrive(u32 b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}
__device__ __forceinline__ void mbar_wait(u32 b,int ph){
asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
::"r"(b),"r"(ph):"memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");
}
__device__ __forceinline__ u64 mkdesc(u32 saddr){
return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);
}
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64)TMap{u64 d[16];};
struct __align__(64)P{TMap tmx;const unsigned char*wp;float*out;int*zcnt;u64*trc;int M;int ntt;int pad0;int pad1;
unsigned char perm[136];};
__device__ __forceinline__ void tma2d(u32 dst,const void*tm,int c0,int c1,u32 bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
::"r"(dst),"l"(tm),"r"(c0),"r"(c1),"r"(bar):"memory");
}
__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}
__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");}
__device__ __forceinline__ void red4(float*a,float x,float y,float z,float w){
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(a),"f"(x),"f"(y),"f"(z),"f"(w):"memory");
}
WGMMA128
template<int S,int NS,class WA>
__device__ __forceinline__ void r4_body(const P&p){
constexpr int R=64,ZC=4;
constexpr int NRT=256/R,NKB=128/S,TOK=64;
constexpr u32 XB=TOK*128,WB=2*R*128,SB=XB+WB;
constexpr int NPRO=NS<NKB?NS:NKB;
constexpr int NJ=R/8;
extern __shared__ __align__(1024)unsigned char sm_raw[];
const u32 base=(smem_u32(sm_raw)+1023u)&~1023u;
const u32 full=base,empty=base+8*NS,zbar=base+16*NS,rbar=zbar+8;
const u32 ring=base+1024;
const u32 ebuf=ring;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int ncomp=(int)gridDim.x-ZC;
const int cb=(int)blockIdx.x-ZC;
if(cb<0){
const int n4=p.M*64,per=(n4+ZC-1)/ZC;
const int z0=(int)blockIdx.x*per,z1=min(n4,z0+per);
for(int i=z0+tid;i<z1;i+=blockDim.x)reinterpret_cast<float4*>(p.out)[i]=make_float4(0.f,0.f,0.f,0.f);
__syncthreads();
if(tid==0)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(p.zcnt):"memory");
return;
}
const int ntt=p.ntt;
const int rt=cb%NRT,tt=(cb/NRT)%ntt,sp=cb/(NRT*ntt);
const int kb0=sp*NKB;
const unsigned char*wsrc=WA::get(p)+((size_t)rt*128+kb0)*WB;
if(tid==0){
mbar_init(full,1);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
mbar_expect(full,SB);
bulk_g2s(ring+XB,wsrc,WB,full);
tma2d(ring,&p.tmx,kb0*64,tt*TOK,full);
#pragma unroll 1
for(int s=1;s<NS;++s)mbar_init(full+8*s,1);
#pragma unroll 1
for(int s=0;s<NS;++s)mbar_init(empty+8*s,1);
mbar_init(zbar,1);
mbar_init(rbar,1);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
#pragma unroll 1
for(int s=1;s<NPRO;++s){
mbar_expect(full+8*s,SB);
bulk_g2s(ring+s*SB+XB,wsrc+(size_t)s*WB,WB,full+8*s);
tma2d(ring+s*SB,&p.tmx,(kb0+s)*64,tt*TOK,full+8*s);
}
}
__syncthreads();
if(warp==4){
if(lane==0&&NKB>NS){
#pragma unroll 1
for(int i=NS;i<NKB;++i){
const int s=i%NS;
mbar_wait(empty+8*s,((i/NS)-1)&1);
mbar_expect(full+8*s,SB);
bulk_g2s(ring+s*SB+XB,wsrc+(size_t)i*WB,WB,full+8*s);
tma2d(ring+s*SB,&p.tmx,(kb0+i)*64,tt*TOK,full+8*s);
}
}
return;
}
if(warp==5){
if(lane==0){
int v;
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;":"=r"(v):"l"(p.zcnt+256):"memory");
const int target=(v/ncomp+1)*ZC;
const u64 tz=gtime();
for(;;){
int a;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(a):"l"(p.zcnt):"memory");
if(a-target>=0)break;
if(gtime()-tz>200000000ull)__trap();
__nanosleep(32);
}
mbar_arrive(zbar);
}
return;
}
const int g=warp>>2,ct=tid&127,wq=warp&3;
float d[R];
#pragma unroll
for(int i=0;i<R;++i)d[i]=0.f;
#pragma unroll 1
for(int i=0;i<NKB;++i){
const int s=i%NS;
mbar_wait(full+8*s,(i/NS)&1);
wg_fence();
const u32 a=ring+s*SB+g*8192,b=ring+s*SB+XB;
#pragma unroll
for(int k16=0;k16<4;++k16)wg_ss_n128(d,mkdesc(a+32*k16),mkdesc(b+32*k16));
wg_commit();
wg_wait<1>();
if(i>0&&ct==0)mbar_arrive(empty+8*((i-1)%NS));
}
wg_wait<0>();
#pragma unroll
for(int i=0;i<R;++i)asm volatile("":"+f"(d[i])::"memory");
#pragma unroll
for(int j=0;j<NJ;++j)
#pragma unroll
for(int e=0;e<4;++e)d[4*j+e]+=d[4*(j+NJ)+e];
constexpr int TP=R+4;
const u32 T=ebuf+(u32)g*(64*TP*4);
const int rl=16*wq+(lane>>2),q=lane&3;
#pragma unroll
for(int j=0;j<NJ;++j){
const int cl=8*j+2*q;
asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(T+(rl*TP+cl)*4),"f"(d[4*j]),"f"(d[4*j+1]):"memory");
asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(T+((rl+8)*TP+cl)*4),"f"(d[4*j+2]),"f"(d[4*j+3]):"memory");
}
asm volatile("bar.sync %0, 128;"::"r"(1+g):"memory");
mbar_wait(zbar,0);
constexpr int C4=R/4;
#pragma unroll 4
for(int idx=ct;idx<64*C4;idx+=128){
const int tk=(idx/C4)&63,c4=idx%C4;
const int tok=tt*TOK+64*g+tk;
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(T+(tk*TP+4*c4)*4));
if(tok<p.M)red4(p.out+(size_t)tok*256+rt*R+4*c4,v.x,v.y,v.z,v.w);
}
}
struct WA{static __device__ __forceinline__ const unsigned char*get(const P&p){u64 v;u32 z;
asm("mov.u64 %0, WEIGHT_ADDR;":"=l"(v));asm("mov.u32 %0, %%dynamic_smem_size;":"=r"(z));
return(const unsigned char*)(v+(z>>31));}};
extern "C" __global__ void __launch_bounds__(192,1)router_64(const __grid_constant__ P p){r4_body<32,8,WA>(p);}
extern "C" __global__ void __launch_bounds__(192,1)router_128(const __grid_constant__ P p){r4_body<16,8,WA>(p);}
extern "C" __global__ void __launch_bounds__(192,1)router_256(const __grid_constant__ P p){r4_body<8,8,WA>(p);}
