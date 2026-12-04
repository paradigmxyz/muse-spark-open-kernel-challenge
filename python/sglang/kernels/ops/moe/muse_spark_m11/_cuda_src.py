# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0
# SPDX-SnippetCopyrightText: Copyright the okc-kernels authors (gauravjain14)
# SPDX-SnippetComment: CUDA source of muse_moe_w4a16/11_cold_start_end_chain_item_loop/build.py (build i4, md5 of the
#   judged file 9d788621) from gauravjain14/muse-okc-submissions (https://github.com/gauravjain14/muse-okc-submissions),
#   commit 30a2bcf, licensed under the Apache License, Version 2.0. Changes: (1) removal: preprocessor branches of
#   the baked switches and of the host flags (fast 6-bit scales on, 5-bit off) resolved, declarations no launched
#   kernel reaches dropped, if-constexpr branches constant over the launched instantiations discarded, comments
#   dropped, one-space indentation (serving/tools/trim_gauravjain14_m11.py --gm-base); (2) one weight layout: the
#   WBLK and base-array reads re-addressed into the wc13_6 / wc2_6 blocks (lw_off, ls_off, wblk_g2s) and K splits
#   at most 2-way (serving/tools/port_gm_layout.py; checked by serving/tools/prove_gm_layout.py); (3) stock
#   arithmetic boundaries: the gate / up accumulators are rounded as Marlin's NVFP4 epilogue rounds them (BF16, then
#   x BF16 global scale, BF16) and SwiGLU is SGLang's silu_and_mul (fast-math SiLU in FP32, one BF16 rounding); split-K
#   down-projection sums are rounded to BF16 before the post-expert norm, like the one-split path and Marlin; GEMM2
#   items wait for every CTA's zeroing of the split-K partials; experts are combined in routing-slot order; (4) V5:
#   with MOE_S8 (host-prepended) the stage scales are 8-bit E4M3 bytes (his 8-bit order, layout blocks of his wc13 /
#   wc2, 36864 B) decoded into the S6O registers by s8o_bf / ds_r8: (byte << 4) + 0x7400 = scale x 2^112 as S6O's.
"""CUDA source of the milestone-11 NVFP4 expert kernels on one weight layout (moe_<RW>_<NT>_<KS2>_<NS>_<MW> for 2..512 tokens)."""

CUDA_SRC = r"""#ifdef MOE_S8
#define MOE_S8V true
#else
#define MOE_S8V false
#endif
#define MOE_LBLK (MOE_S8V?36864:35840)
#define MOE_IL_M 2
#define MOE_IL_K 53248
#define SU_EP
#define SU_EPN 1
#define SU_EPPM 2
#define MOE_FT_PARM 1
#define MOE_FT_CFG 4
#define MOE_HELP_ED
#define MOE_HELP_KM 2
#define MOE_W0_RA_M 2
#define MOE_W0_ET_M 2
#define MOE_E2_KSXNT2 2
#define MOE_LATE9 1500
#define MOE_LATE9_CFG 1
#define MOE_END_RO
#define MOE_CGS_ROK 514
#define MOE_S5R
#undef MOE_S5R
#define MOE_E2_SPLF
#define MOE_E2_KSXNT1 2
#define MOE_SPLW (KW>1?0.75f:1.0f)
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
#define MOE_IT2_XS
#define MOE_IT_XS
#define MOE_WGSN_NT 4
#define MOE_KSX8 2
#define MOE_SPLW8 0.6f
#define MOE_GCP
#define MOE_GCP_NT 8
#define MOE_S6O
#define MOE_WPS_ESUS 200
#define MOE_WPS_SSUS 200
#define MOE_PREG 72
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define MOE_IT_BSTV false
#define MOE_IT_BFV false
#define MOE_IT_XSV true
#define MOE_IT_XSBV false
#define MOE_IT_XSF_M 3
#define MOE_CGS_DZ_M 0
#define MOE_CGS_DZF 0
#define CDZK ((((MOE_CGS_DZ_M)&1)&&ITX)||(((MOE_CGS_DZ_M)&2)&&IT2X))
#define MOE_IT2_BSTV false
#define MOE_IT2_BFV false
#define MOE_IT2_XSV true
#define MOE_IT2_XSBV false
#define MOE_IT2_S6EV true
#define IT2K (AEPI&&KW==1&&NT==4&&MW==1)
#define IT2X (IT2K&&MOE_IT2_XSV&&!MOE_XB0V&&HASWG&&WGMIN==3&&MOE_WPA_BUFB>0)
#define IT2XOFF (WB+SB+8*XP)
#define ITE ((ITK||(MOE_IT2_S6EV&&IT2K))&&!MOE_XB0V&&MW<=8&&MOE_WPA_BUFB>0)
#define W0KB (SEPIC?(NT==1?1:2):(IT2K?4:((ITK&&MW==4)?8:((ITK&&MW==8)?16:0))))
#undef MOE_W0_S6E_M
#define MOE_W0_S6E_M 0
#define W0SEK (SEPIC&&S6&&MOE_S6OV&&((MOE_W0_S6E_M)&W0KB))
#undef MOE_W0_SA_M
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#define W0SA(site) (((MOE_W0_SA_M)&W0KB)&&((MOE_W0_SA_S)&(site)))
#define W0ETK ((MOE_W0_ET_M)&W0KB)
#define MOE_W0_ETF 0
#define MOE_W0_RW 0
#define W0TS(k,q) do{}while(0)
#define W0TSV(k,q,v) do{}while(0)
#define MOE_W0_RAV ((MOE_W0_RA_M)&W0KB)
#define W0SXK false
#undef MOE_W0_CS_M
#define MOE_W0_CS_M 0
#define W0CSK (AEPI&&!SEPIC&&((MOE_W0_CS_M)&W0KB))
#undef MOE_W0_QM_M
#define MOE_W0_QM_M 0
#define W0QMK (AEPI&&!SEPIC&&((MOE_W0_QM_M)&W0KB))
#undef MOE_W0_HP_M
#define MOE_W0_HP_M 0
#define MOE_W0_HPF 0
#define W0RHK false
#undef MOE_W0_EB_M
#define MOE_W0_EB_M 0
#define MOE_W0_EBF 0
#define W0EBK (SEPIC&&((MOE_W0_EB_M)&W0KB))
#define W0EBT() do{if constexpr(W0EBK){const u32 eba=smem_addr(&aq_full[2+q_epi%SEPN]),ebp=((q_epi/SEPN)&1)^1;w0eb=((MOE_W0_EBF)&1)?mbar_test(eba,ebp):mbar_try(eba,ebp);}}while(0)
#define MOE_W0_HPK 0
#define W0HPK ((MOE_W0_HP_M)&W0KB)
#define W0HPT() do{if constexpr(W0HPK){w0hp=((MOE_W0_HPF)&1)?mbar_test(smem_addr(&bars[it%NS]),(it/NS)&1):mbar_try(smem_addr(&bars[it%NS]),(it/NS)&1);if constexpr(((MOE_W0_HPK)&1)!=0){u32 hpt=w0hp?1u:0u;asm volatile("":"+r"(hpt));w0hp=hpt;}}}while(0)
#define W0CSR (ST1%NS)
#define W0CSV(i,w) (((w)+W0CSR-1+(i)*W0CSR+2*NS)%NS)
#define W0CSSK false
struct __align__(16)StageInfo{int item,phase,tile,rb,ks,st,last,n,p0,e,pad0,pad1;};
DEVI u32 smem_addr(const void*p){
u32 r;
asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }":"=r"(r):"l"(p));
return r;
}
template<bool C>DEVI u32 w0_sa(const void*p){
if constexpr(C)return(u32)__cvta_generic_to_shared(p);
else return smem_addr(p);
}
DEVI float u2f(u32 x){float f;asm("mov.b32 %0, %1;":"=f"(f):"r"(x));return f;}
DEVI void mbar_init(u32 bar,u32 count){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");
}
DEVI void mbar_arrive_tx(u32 bar,u32 bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");
}
DEVI void mbar_arrive(u32 bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}
DEVI void mbar_arrive_n(u32 bar,u32 n){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(n):"memory");}
DEVI bool mbar_test(u32 bar,u32 parity){
u32 ok;
asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
:"=r"(ok):"r"(bar),"r"(parity):"memory");
return ok!=0;
}
DEVI bool mbar_try(u32 bar,u32 parity){
u32 ok;
asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
:"=r"(ok):"r"(bar),"r"(parity):"memory");
return ok!=0;
}
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar,u32 parity){
u32 ok;
asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
:"=r"(ok):"r"(bar),"r"(parity),"n"(MOE_SUSPEND):"memory");
return ok!=0;
}
DEVI void mbar_wait(u32 bar,u32 parity){while(!mbar_try(bar,parity)){}}
DEVI void mbar_sleep(u32 bar,u32 parity){
while(!mbar_try_s(bar,parity)){}
}
template<int HINT>DEVI void mbar_sleep_h(u32 bar,u32 parity){
u32 ok=0;
while(!ok)
asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
:"=r"(ok):"r"(bar),"r"(parity),"n"(HINT):"memory");
}
DEVI void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar,u64 pol){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
}
DEVI size_t lw_off(size_t b){return(b>>4)*MOE_LBLK+(b&15)*2048;}
DEVI size_t ls_off(size_t b){return(b>>4)*MOE_LBLK+32768+(b&15)*(MOE_S8V?256:192);}
DEVI void wblk_g2s(u32 dst,const unsigned char*le,int nrg,int rb,int q,u32 bar,u64 pol){
#pragma unroll
for(int kw=0;kw<2;++kw){
const size_t b=(size_t)(2*q+kw)*nrg+rb*8;
bulk_g2s(dst+kw*16384,le+lw_off(b),16384,bar,pol);
bulk_g2s(dst+32768+kw*(MOE_S8V?2048:1536),le+ls_off(b),MOE_S8V?2048:1536,bar,pol);
}
}
DEVI void prefetch_l2(const void*src,u32 bytes){
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(src),"r"(bytes):"memory");
}
DEVI u64 policy_evict_first(){u64 p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));return p;}
DEVI u64 policy_evict_last(){u64 p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(p));return p;}
DEVI int ld_acquire(const int*p){
int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;
}
DEVI int ld_relaxed(const int*p){
int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;
}
#define MOE_ACQ_CLOSE(ptr) (void)ld_acquire(ptr)
#define MOE_ACQ_CLOSE4(ptr) (void)ld_acquire(ptr)
DEVI void red_release_add(int*p,int v){
asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");
}
DEVI u32 gtimer(){u32 t;asm volatile("mov.u32 %0, %globaltimer_lo;":"=r"(t));return t;}
#define FTS(k) do{}while(0)
#define FTV(k,v) do{}while(0)
#define FTKB (RW==4?(NT==1?1:(NT==2?2:0)):((RW==8&&NT==4&&MW==1)?4:0))
#define FTON (((MOE_FT_CFG)&FTKB)!=0)
#define FT_GSDV FTON
#define FT_INITV false
#define FT_PARV ((((MOE_FT_PARM)&FTKB)!=0)&&PARV)
#define MOE_FT_PARDM 0
#define FT_PARDV ((((MOE_FT_PARDM)&FTKB)!=0)&&PARV&&!EARLY&&!FT_PARV)
#define SU_EPM 3
#define SUEPV ((((SU_EPM)&FTKB)!=0)&&EARLY&&WBLKC)
#define SUEPPV (SUEPV&&(((SU_EPPM)&FTKB)!=0))
#define MOE_TR(half,code,item)
#define MOE_TRI(item) (item)
#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id,int n){asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(n):"memory");}
DEVI void nb_sync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}
template<bool B,class T,class F>struct wpn_cond{using type=T;};
template<class T,class F>struct wpn_cond<false,T,F>{using type=F;};
#define MOE_WPN_L4V false
#define MOE_WPN_L3MV false
DEVI bool elect_one(){
u32 p;
asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }":"=r"(p));
return p!=0;
}
#define E2C(k) do{}while(0)
#define E2CV(k,v) do{}while(0)
#define E2TM(tile,k) do{}while(0)
#define E2TA(tile,k) do{}while(0)
#define E2U(base,u,k,v) do{}while(0)
DEVI void consumer_sync(){asm volatile("bar.sync 1, 256;":::"memory");}
DEVI void group_sync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}
DEVI u32 bmul2(u32 a,u32 b){u32 d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}
DEVI u16 f2bf(float f){u16 r;asm("cvt.rn.bf16.f32 %0, %1;":"=h"(r):"f"(f));return r;}
#define MOE_WPA_BUFB ((AEPI&&KW==1&&RW==8&&!F16R&&!F16MSV)?(NT==4?(MW==1?16384:(MW==2?15360:(MW<=4?13312:0))):((NT==8&&MW<=8)?13312:0)):0)
#define MOE_F32T ((MOE_WPA_BUFB-16)/((RB+4)*4))
#define MOE_WPA_EB 15
#define MOE_WET(k) do{}while(0)
#define MOE_WPA_GSCR (64*1040)
#define MOE_TMGW mbar_sleep
#define MOE_TMGV (MW>=4)
#define MOE_CGS_TMK 0
#define TMKB(b) (IT2K&&(((MOE_CGS_TMK)>>(b))&1))
DEVI void mma16816(float*c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1){
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__constant__ u32 c_s16=16u;
template<int K,bool IM=false>DEVI u32 scale_of(u32 w){
u32 x;
asm("prmt.b32 %0, %1, 0, %2;":"=r"(x):"r"(w),"n"(0x4040|(K<<8)|K));
return x*(IM?c_s16:16u)+0x77007700u;
}
__constant__ u32 c_m6=0x00100010u;
template<int IDX>DEVI u32 scale6(u32 w0,u32 w1,u32 w2){
constexpr int o=6*IDX,wi=o/32,sh=o%32;
const u32 lo=wi==0?w0:wi==1?w1:w2;
u32 f;
if constexpr(sh<=26){
f=(lo>>sh)&63u;
}else{
const u32 hi=wi==0?w1:w2;
f=__funnelshift_r(lo,hi,sh)&63u;
}
return f*c_m6+0x7B007B00u;
}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x,u32 r){u32 d;asm("shf.l.wrap.b32 %0, %1, %1, %2;":"=r"(d):"r"(x),"r"(r));return d;}
__constant__ u32 c_shl[2]={16u,64u};
DEVI void dequant(u32 q,u32 sg,u32 sg8,u32&a0,u32&a1,u32&a2,u32&a3){
u32 o0=q&M_BF;
u32 o1=(q*c_shl[0])&M_BF;
u32 o2=rotl(q,10)&M_BF;
u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
a0=bmul2(o0,sg);
a1=bmul2(o1,sg8);
a2=bmul2(o2,sg);
a3=bmul2(o3,sg8);
}
template<int H>DEVI u32 bmul2s(u32 a,u32 b){
u32 d;
if constexpr(H==0)asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));
else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));
return d;
}
#define MOE_DQO(...) do{if constexpr(S6V&&MOE_S6OV)dequant_o4(__VA_ARGS__);else dequant(__VA_ARGS__);}while(0)
#define MOE_DQHO(...) do{if constexpr(S6V&&MOE_S6OV)dequant_ho4(__VA_ARGS__);else dequant_h(__VA_ARGS__);}while(0)
#define MOE_DQKO(...) do{if constexpr(S6V&&MOE_S6OV)dequant_ho4(__VA_ARGS__);else MOE_DQK(__VA_ARGS__);}while(0)
DEVI u64 wg_desc(u32 saddr){
return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);
}
DEVI void wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}
DEVI void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
template<int N>DEVI void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");}
template<int NT>DEVI void wgmma_n8(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n16(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n24(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n32(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n40(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n48(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),
"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n56(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),
"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
template<int NT>DEVI void wgmma_n64(float(&acc)[NT][4],const u32*a,u64 desc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
:"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),
"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]),"+f"(acc[7][0]),"+f"(acc[7][1]),"+f"(acc[7][2]),"+f"(acc[7][3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}
#define MOE_SCH scale_of_t
#define MOE_DQF dequant
#define MOE_DQK dequant
template<int K>DEVI u32 scale_of_t(u32 w){return scale_of<K,false>(w);}
template<int NT>DEVI void wgh_n24(u32(&d)[NT][2],const u32*a,u64 desc);
template<int NT>DEVI void wgh_n32(u32(&d)[NT][2],const u32*a,u64 desc);
template<int NT>DEVI void wgh_n40(u32(&d)[NT][2],const u32*a,u64 desc);
template<int NT>DEVI void wgh_n48(u32(&d)[NT][2],const u32*a,u64 desc);
template<int NT>DEVI void wgh_n56(u32(&d)[NT][2],const u32*a,u64 desc);
template<int NT>DEVI void wgh_n64(u32(&d)[NT][2],const u32*a,u64 desc);
__constant__ u32 c_h16[3]={4u,64u,512u};
DEVI u32 hmul2(u32 a,u32 b){u32 d;asm("mul.rn.f16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}
DEVI void dec16(u32 q,u32&o0,u32&o1,u32&o2,u32&o3){
const u32 q4=q*c_h16[0],q64=q*c_h16[1],q512=q*c_h16[2];
const u32 r13=rotl(q,13);
o0=(q&0x8C008C00u)|(q4&0x02000200u);
o1=(r13&0x0A000A00u)|(q4&0x84008400u);
o2=q64&0x8E008E00u;
o3=q512&0x8E008E00u;
}
DEVI void dequant_h(u32 q,u32 sg,u32 sg8,u32&a0,u32&a1,u32&a2,u32&a3){
u32 o0,o1,o2,o3;
dec16(q,o0,o1,o2,o3);
a0=hmul2(o0,sg);a1=hmul2(o1,sg8);a2=hmul2(o2,sg);a3=hmul2(o3,sg8);
}
__constant__ u32 c_h128=128u;
template<int K>DEVI u32 scale_of_h(u32 w){
u32 x;
asm("prmt.b32 %0, %1, 0, %2;":"=r"(x):"r"(w),"n"(0x4040|(K<<8)|K));
return x*c_h128+0x3C003C00u;
}
template<int H>DEVI u32 hmul2s(u32 a,u32 b){
u32 d;
if constexpr(H==0)asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.f16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));
else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.f16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));
return d;
}
__constant__ u32 c_m6h[8]={0x00800080u,0x00400040u,0x00200020u,0x00100010u,0x00080008u,0x00040004u,0x00020002u,0x00010001u};
template<int IDX>DEVI u32 scale6h(u32 w0,u32 w1,u32 w2);
__constant__ u32 c_s6o[7]={16u,256u,64u,8u,128u,2048u,512u};
__constant__ u32 c_s6oc[2]={0x78007800u,0x40004000u};
DEVI void s6o_bf(u32 w0,u32 w1,u32 w2,u32(&R)[8]){
constexpr u32 M6=0x03F003F0u,NB=0x00F000F0u;
const u32 C=c_s6oc[0];
R[0]=(w0&M6)|C;
R[4]=((w0>>6)&M6)|C;
R[1]=(w1&M6)|C;
R[5]=((w1>>6)&M6)|C;
R[2]=(w2&M6)|C;
R[6]=((w2>>6)&M6)|C;
const u32 vg=((w0*c_s6o[0])&NB)|((w2*c_s6o[1])&~NB);
R[3]=(vg&M6)|C;
const u32 vh=((w1*c_s6o[0])&NB)|((w2*c_s6o[2])&~NB);
R[7]=(vh&M6)|C;
}
DEVI void s6o_h(u32 w0,u32 w1,u32 w2,u32(&R)[8]);
template<int H>DEVI u32 s8_pair(u32 w){
u32 x;
asm("prmt.b32 %0, %1, 0, %2;":"=r"(x):"r"(w),"n"(H?0x4342:0x4140));
return x*16u+0x74007400u;
}
DEVI void s8o_bf(uint2 sv0,uint2 sv1,u32(&R)[8]){
R[0]=s8_pair<0>(sv0.x);R[1]=s8_pair<1>(sv0.x);R[2]=s8_pair<0>(sv0.y);R[3]=s8_pair<1>(sv0.y);
R[4]=s8_pair<0>(sv1.x);R[5]=s8_pair<1>(sv1.x);R[6]=s8_pair<0>(sv1.y);R[7]=s8_pair<1>(sv1.y);
}
DEVI u32 ds_r8(uint2 sv0,uint2 sv1,int rg,int kk){
const uint2 v=rg?sv1:sv0;
const u32 w=kk<2?v.x:v.y;
return(kk&1)?s8_pair<1>(w):s8_pair<0>(w);
}
DEVI void dequant_o(u32 q,u32 R,u32&a0,u32&a1,u32&a2,u32&a3){
const u32 o0=q&M_BF;
const u32 o1=(q*c_shl[0])&M_BF;
const u32 o2=rotl(q,10)&M_BF;
const u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
a0=bmul2s<0>(o0,R);a1=bmul2s<1>(o1,R);a2=bmul2s<0>(o2,R);a3=bmul2s<1>(o3,R);
}
DEVI void dequant_ho(u32 q,u32 R,u32&a0,u32&a1,u32&a2,u32&a3){
u32 o0,o1,o2,o3;
dec16(q,o0,o1,o2,o3);
a0=hmul2s<0>(o0,R);a1=hmul2s<1>(o1,R);a2=hmul2s<0>(o2,R);a3=hmul2s<1>(o3,R);
}
#define MOE_S6OV true
DEVI void dequant_o4(u32 q,u32 R,u32,u32&a0,u32&a1,u32&a2,u32&a3){dequant_o(q,R,a0,a1,a2,a3);}
DEVI void dequant_ho4(u32 q,u32 R,u32,u32&a0,u32&a1,u32&a2,u32&a3){dequant_ho(q,R,a0,a1,a2,a3);}
DEVI void mma16816h(u32*c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1){
asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
:"+r"(c[0]),"+r"(c[1]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int KK,int NT>DEVI void cdz_zero(float(&acc)[2][NT][4]){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<KK&&b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;
if constexpr(((MOE_CGS_DZF)&128)!=0){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<KK&&b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)asm volatile("":"+f"(acc[a][b][c]));
}
}
template<int B0,int NT>DEVI void cdz_undef(float(&acc)[2][NT][4]){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=B0;b<NT;++b){
if constexpr(((MOE_CGS_DZF)&16)!=0){
float u[4];
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=u[c];
}else if constexpr(((MOE_CGS_DZF)&2)!=0){
asm volatile("":"=f"(acc[a][b][0]),"=f"(acc[a][b][1]),"=f"(acc[a][b][2]),"=f"(acc[a][b][3]));
}else{
#pragma unroll
for(int c=0;c<4;++c)asm volatile("":"=f"(acc[a][b][c]));
}
}
}
template<int NT>DEVI void pin_acc(float(&acc)[2][NT][4]){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)asm volatile("":"+f"(acc[a][b][c])::"memory");
}
__host__ __device__ constexpr int wgs_gs(int mask,int t){int g=0;for(int i=0;i<t;++i)if((mask>>i)&1)g=i+1;return g;}
template<int JJ>DEVI u32 wgs_q(const uint4&q){
if constexpr(JJ==0)return q.x;else if constexpr(JJ==1)return q.y;else if constexpr(JJ==2)return q.z;else return q.w;
}
template<int NT,int NTL>
DEVI void wgs_mma(float(&acc)[NT][4],const u32*a,u64 d){
if constexpr(NTL==1)wgmma_n8<NT>(acc,a,d);
else if constexpr(NTL==2)wgmma_n16<NT>(acc,a,d);
else if constexpr(NTL==3)wgmma_n24<NT>(acc,a,d);
else if constexpr(NTL==4)wgmma_n32<NT>(acc,a,d);
else if constexpr(NTL==5)wgmma_n40<NT>(acc,a,d);
else if constexpr(NTL==6)wgmma_n48<NT>(acc,a,d);
else if constexpr(NTL==7)wgmma_n56<NT>(acc,a,d);
else wgmma_n64<NT>(acc,a,d);
}
#define MOE_WGSM_WAIT 1
template<int NT,int NTL,int U,int T1>
DEVI void wgs_issue(float(&acc)[2][NT][4],u32(&A)[16][2][4],u32 xaddr,int T){
if constexpr(U<=T1){
const u64 d=wg_desc(xaddr+(U>>2)*T*128)+2*(U&3);
wgs_mma<NT,NTL>(acc[0],A[U][0],d);
wgs_mma<NT,NTL>(acc[1],A[U][1],d);
wgs_issue<NT,NTL,U+1,T1>(acc,A,xaddr,T);
}
}
template<int NT,int NTL,bool S6V,int MASK,int TS,int TE=16>
DEVI void wgs_step(float(&acc)[2][NT][4],u32(&A)[16][2][4],const uint4(&qw)[2][4],const u32(&R6)[8],
uint2 sv0,uint2 sv1,u32 s6w0,u32 s6w1,u32 s6w2,u32 xaddr,int T){
if constexpr(TS<TE){
constexpr int kk=TS>>2,jj=TS&3;
constexpr bool SIM=NTL==1;
u32 sg0,sg80,sg1,sg81;
if constexpr(S6V){
if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}
else{sg0=scale6<2*kk>(s6w0,s6w1,s6w2);sg80=scale6<2*kk+1>(s6w0,s6w1,s6w2);sg1=scale6<8+2*kk>(s6w0,s6w1,s6w2);sg81=scale6<9+2*kk>(s6w0,s6w1,s6w2);}
}else{
const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
if constexpr(kk&1){sg0=scale_of<2,SIM>(sw0);sg80=scale_of<3,SIM>(sw0);sg1=scale_of<2,SIM>(sw1);sg81=scale_of<3,SIM>(sw1);}
else{sg0=scale_of<0,SIM>(sw0);sg80=scale_of<1,SIM>(sw0);sg1=scale_of<0,SIM>(sw1);sg81=scale_of<1,SIM>(sw1);}
}
MOE_DQO(wgs_q<jj>(qw[0][kk]),sg0,sg80,A[TS][0][0],A[TS][0][1],A[TS][0][2],A[TS][0][3]);
MOE_DQO(wgs_q<jj>(qw[1][kk]),sg1,sg81,A[TS][1][0],A[TS][1][1],A[TS][1][2],A[TS][1][3]);
if constexpr((MASK>>TS)&1){
wg_fence();
wgs_issue<NT,NTL,wgs_gs(MASK,TS),TS>(acc,A,xaddr,T);
wg_commit();
if constexpr(TS<15)wg_wait<MOE_WGSM_WAIT>();
}
wgs_step<NT,NTL,S6V,MASK,TS+1,TE>(acc,A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2,xaddr,T);
}
}
template<int NTL,bool S6V,int TS,int TE>
DEVI void wgs_dec(u32(&A)[16][2][4],const uint4(&qw)[2][4],const u32(&R6)[8],uint2 sv0,uint2 sv1,u32 s6w0,u32 s6w1,u32 s6w2){
if constexpr(TS<TE){
constexpr int kk=TS>>2,jj=TS&3;
constexpr bool SIM=NTL==1;
u32 sg0,sg80,sg1,sg81;
if constexpr(S6V){
if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}
else{sg0=scale6<2*kk>(s6w0,s6w1,s6w2);sg80=scale6<2*kk+1>(s6w0,s6w1,s6w2);sg1=scale6<8+2*kk>(s6w0,s6w1,s6w2);sg81=scale6<9+2*kk>(s6w0,s6w1,s6w2);}
}else{
const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
if constexpr(kk&1){sg0=scale_of<2,SIM>(sw0);sg80=scale_of<3,SIM>(sw0);sg1=scale_of<2,SIM>(sw1);sg81=scale_of<3,SIM>(sw1);}
else{sg0=scale_of<0,SIM>(sw0);sg80=scale_of<1,SIM>(sw0);sg1=scale_of<0,SIM>(sw1);sg81=scale_of<1,SIM>(sw1);}
}
MOE_DQO(wgs_q<jj>(qw[0][kk]),sg0,sg80,A[TS][0][0],A[TS][0][1],A[TS][0][2],A[TS][0][3]);
MOE_DQO(wgs_q<jj>(qw[1][kk]),sg1,sg81,A[TS][1][0],A[TS][1][1],A[TS][1][2],A[TS][1][3]);
wgs_dec<NTL,S6V,TS+1,TE>(A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2);
}
}
template<bool S6V>
DEVI void wgs_r6(u32(&R6)[8],uint2 sv0,uint2 sv1,u32 s6w0,u32 s6w1,u32 s6w2){
if constexpr(S6V&&MOE_S6OV&&MOE_S8V)s8o_bf(sv0,sv1,R6);
else if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);
else{
#pragma unroll
for(int i=0;i<8;++i)R6[i]=0u;
}
}
template<int NT,int NTL,bool S6V,int MASK,int P>
DEVI void wgs_body(float(&acc)[2][NT][4],u32(&A)[16][2][4],const uint4(&qw)[2][4],const u32(&R6)[8],
uint2 sv0,uint2 sv1,u32 s6w0,u32 s6w1,u32 s6w2,u32 xaddr,int T){
static_assert(P==0||(MASK&((1<<(P-1))-1))==0,"MOE_WGSN_PRE: no group may close before step P - 1");
if constexpr(P>0&&((MASK>>(P-1))&1)){
wg_fence();
wgs_issue<NT,NTL,0,P-1>(acc,A,xaddr,T);
wg_commit();
wg_wait<MOE_WGSM_WAIT>();
}
wgs_step<NT,NTL,S6V,MASK,P,16>(acc,A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2,xaddr,T);
}
template<int NT,int NTL,bool S6V,int MASK>
DEVI void stage_compute_wgs(float(&acc)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,
u32 xaddr,int T){
static_assert((MASK>>15)&1,"the last step closes a group");
uint4 qw[2][4];
#pragma unroll
for(int kk=0;kk<4;++kk){
qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
}
uint2 sv0=make_uint2(0u,0u),sv1=make_uint2(0u,0u);
u32 s6w0=0,s6w1=0,s6w2=0;
if constexpr(S6V){
if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}
}else{
sv0=*reinterpret_cast<const uint2*>(sclb);
sv1=*reinterpret_cast<const uint2*>(sclb+256);
}
u32 R6[8];
if constexpr(S6V&&MOE_S6OV&&MOE_S8V)s8o_bf(sv0,sv1,R6);
else if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);
else{
#pragma unroll
for(int i=0;i<8;++i)R6[i]=0u;
}
u32 A[16][2][4];
wgs_step<NT,NTL,S6V,MASK,0>(acc,A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2,xaddr,T);
wg_wait<0>();
pin_acc<NT>(acc);
}
#define MOE_WGSMM 0x8888
#define MOE_WGSMM8 MOE_WGSMM
template<int NT,int NTL,bool S6V=false,bool SPL=false>
DEVI void stage_compute_wg(float(&acc)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,
u32 xaddr,int T){
constexpr bool S5=false;
if constexpr(SPL){stage_compute_wgs<NT,NTL,S6V,(NT>=8?MOE_WGSMM8:MOE_WGSMM)>(acc,wbase,sclb,xaddr,T);return;}
uint4 qw[2][4];
#pragma unroll
for(int kk=0;kk<4;++kk){
qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
}
uint2 sv0,sv1;
u32 s6w0=0,s6w1=0,s6w2=0;
if constexpr(S6V){
if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}
}else{
sv0=*reinterpret_cast<const uint2*>(sclb);
sv1=*reinterpret_cast<const uint2*>(sclb+256);
}
u32 R6[8];
if constexpr(S6V&&MOE_S6OV&&MOE_S8V)s8o_bf(sv0,sv1,R6);
else if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);
u32 A[2][2][4][4];
#pragma unroll
for(int kk=0;kk<4;++kk){
const uint4 q0=qw[0][kk],q1=qw[1][kk];
constexpr bool SIM=NTL==1;
u32 sg0,sg80,sg1,sg81;
if constexpr(S6V){
if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}
else if(kk==0){sg0=scale6<0>(s6w0,s6w1,s6w2);sg80=scale6<1>(s6w0,s6w1,s6w2);sg1=scale6<8>(s6w0,s6w1,s6w2);sg81=scale6<9>(s6w0,s6w1,s6w2);}
else if(kk==1){sg0=scale6<2>(s6w0,s6w1,s6w2);sg80=scale6<3>(s6w0,s6w1,s6w2);sg1=scale6<10>(s6w0,s6w1,s6w2);sg81=scale6<11>(s6w0,s6w1,s6w2);}
else if(kk==2){sg0=scale6<4>(s6w0,s6w1,s6w2);sg80=scale6<5>(s6w0,s6w1,s6w2);sg1=scale6<12>(s6w0,s6w1,s6w2);sg81=scale6<13>(s6w0,s6w1,s6w2);}
else{sg0=scale6<6>(s6w0,s6w1,s6w2);sg80=scale6<7>(s6w0,s6w1,s6w2);sg1=scale6<14>(s6w0,s6w1,s6w2);sg81=scale6<15>(s6w0,s6w1,s6w2);}
}else{
const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
sg0=(kk&1)?scale_of<2,SIM>(sw0):scale_of<0,SIM>(sw0);
sg80=(kk&1)?scale_of<3,SIM>(sw0):scale_of<1,SIM>(sw0);
sg1=(kk&1)?scale_of<2,SIM>(sw1):scale_of<0,SIM>(sw1);
sg81=(kk&1)?scale_of<3,SIM>(sw1):scale_of<1,SIM>(sw1);
}
u32(&Ab)[2][4][4]=A[kk&1];
MOE_DQO(q0.x,sg0,sg80,Ab[0][0][0],Ab[0][0][1],Ab[0][0][2],Ab[0][0][3]);
MOE_DQO(q0.y,sg0,sg80,Ab[0][1][0],Ab[0][1][1],Ab[0][1][2],Ab[0][1][3]);
MOE_DQO(q0.z,sg0,sg80,Ab[0][2][0],Ab[0][2][1],Ab[0][2][2],Ab[0][2][3]);
MOE_DQO(q0.w,sg0,sg80,Ab[0][3][0],Ab[0][3][1],Ab[0][3][2],Ab[0][3][3]);
MOE_DQO(q1.x,sg1,sg81,Ab[1][0][0],Ab[1][0][1],Ab[1][0][2],Ab[1][0][3]);
MOE_DQO(q1.y,sg1,sg81,Ab[1][1][0],Ab[1][1][1],Ab[1][1][2],Ab[1][1][3]);
MOE_DQO(q1.z,sg1,sg81,Ab[1][2][0],Ab[1][2][1],Ab[1][2][2],Ab[1][2][3]);
MOE_DQO(q1.w,sg1,sg81,Ab[1][3][0],Ab[1][3][1],Ab[1][3][2],Ab[1][3][3]);
wg_fence();
const u64 d0=wg_desc(xaddr+kk*T*128);
#define MOE_WGDJ (d0+2*jj)
#pragma unroll
for(int jj=0;jj<4;++jj){
#pragma unroll
for(int r=0;r<2;++r){
if constexpr(NTL==1)wgmma_n8<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==2)wgmma_n16<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==3)wgmma_n24<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==4)wgmma_n32<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==5)wgmma_n40<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==6)wgmma_n48<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else if constexpr(NTL==7)wgmma_n56<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
else wgmma_n64<NT>(acc[r],Ab[r][jj],MOE_WGDJ);
}
}
wg_commit();
wg_wait<1>();
}
#undef MOE_WGDJ
wg_wait<0>();
pin_acc<NT>(acc);
}
template<int NT,int NTL,bool S6V=false>
DEVI void stage_compute_wgh(u32(&hacc)[2][NT][2],const unsigned char*wbase,const unsigned char*sclb,
u32 xaddr,int T);
template<bool S6V>
DEVI void wg_load(uint4(&qw)[2][4],uint2&sv0,uint2&sv1,u32&s6w0,u32&s6w1,u32&s6w2,
const unsigned char*wbase,const unsigned char*sclb){
#pragma unroll
for(int kk=0;kk<4;++kk){
qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
}
if constexpr(S6V){
if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}
}else{
sv0=*reinterpret_cast<const uint2*>(sclb);
sv1=*reinterpret_cast<const uint2*>(sclb+256);
}
}
template<int kk,bool S6V>
DEVI void wg_dec(u32(&Ab)[2][4][4],const uint4(&qw)[2][4],uint2 sv0,uint2 sv1,u32 s6w0,u32 s6w1,u32 s6w2){
static_assert(!(S6V&&MOE_S6OV),"MOE_S6O: the MOE_WGX path keeps the scale6 layout");
static_assert(!(S6V&&MOE_S8V),"MOE_S8: the MOE_WGX path is not launched");
const uint4 q0=qw[0][kk],q1=qw[1][kk];
u32 sg0,sg80,sg1,sg81;
if constexpr(S6V){
sg0=scale6<2*kk>(s6w0,s6w1,s6w2);sg80=scale6<2*kk+1>(s6w0,s6w1,s6w2);
sg1=scale6<8+2*kk>(s6w0,s6w1,s6w2);sg81=scale6<9+2*kk>(s6w0,s6w1,s6w2);
}else{
const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
sg0=(kk&1)?scale_of<2>(sw0):scale_of<0>(sw0);
sg80=(kk&1)?scale_of<3>(sw0):scale_of<1>(sw0);
sg1=(kk&1)?scale_of<2>(sw1):scale_of<0>(sw1);
sg81=(kk&1)?scale_of<3>(sw1):scale_of<1>(sw1);
}
dequant(q0.x,sg0,sg80,Ab[0][0][0],Ab[0][0][1],Ab[0][0][2],Ab[0][0][3]);
dequant(q0.y,sg0,sg80,Ab[0][1][0],Ab[0][1][1],Ab[0][1][2],Ab[0][1][3]);
dequant(q0.z,sg0,sg80,Ab[0][2][0],Ab[0][2][1],Ab[0][2][2],Ab[0][2][3]);
dequant(q0.w,sg0,sg80,Ab[0][3][0],Ab[0][3][1],Ab[0][3][2],Ab[0][3][3]);
dequant(q1.x,sg1,sg81,Ab[1][0][0],Ab[1][0][1],Ab[1][0][2],Ab[1][0][3]);
dequant(q1.y,sg1,sg81,Ab[1][1][0],Ab[1][1][1],Ab[1][1][2],Ab[1][1][3]);
dequant(q1.z,sg1,sg81,Ab[1][2][0],Ab[1][2][1],Ab[1][2][2],Ab[1][2][3]);
dequant(q1.w,sg1,sg81,Ab[1][3][0],Ab[1][3][1],Ab[1][3][2],Ab[1][3][3]);
}
template<int NT,int NTL>
DEVI void wg_issue(float(&acc)[2][NT][4],u32(&Ab)[2][4][4],u64 d0){
wg_fence();
#pragma unroll
for(int jj=0;jj<4;++jj){
#pragma unroll
for(int r=0;r<2;++r){
if constexpr(NTL==2)wgmma_n16<NT>(acc[r],Ab[r][jj],d0+2*jj);
else if constexpr(NTL==3)wgmma_n24<NT>(acc[r],Ab[r][jj],d0+2*jj);
else if constexpr(NTL==4)wgmma_n32<NT>(acc[r],Ab[r][jj],d0+2*jj);
else if constexpr(NTL==5)wgmma_n40<NT>(acc[r],Ab[r][jj],d0+2*jj);
else if constexpr(NTL==6)wgmma_n48<NT>(acc[r],Ab[r][jj],d0+2*jj);
else if constexpr(NTL==7)wgmma_n56<NT>(acc[r],Ab[r][jj],d0+2*jj);
else wgmma_n64<NT>(acc[r],Ab[r][jj],d0+2*jj);
}
}
wg_commit();
}
template<int NT,int NTL,bool S6V,int NS,int STAGE,int XOFF>
DEVI void item_compute_wg(float(&acc)[2][NT][4],const unsigned char*stages,u64*bars,int&s,u32&ph,
int nst,u32 woff,u32 soff,int T,int lane){
uint4 qw[2][4];
uint2 sv0=make_uint2(0u,0u),sv1=make_uint2(0u,0u);
u32 s6w0=0,s6w1=0,s6w2=0;
u32 A[2][2][4][4];
const unsigned char*sbase=stages+s*STAGE;
wg_load<S6V>(qw,sv0,sv1,s6w0,s6w1,s6w2,sbase+woff,sbase+soff);
int sp=s;
wg_dec<0,S6V>(A[0],qw,sv0,sv1,s6w0,s6w1,s6w2);
#pragma unroll 1
for(int st=0;st<nst;++st){
const u32 xaddr=smem_addr(sbase+XOFF);
wg_issue<NT,NTL>(acc,A[0],wg_desc(xaddr));
wg_dec<1,S6V>(A[1],qw,sv0,sv1,s6w0,s6w1,s6w2);
wg_issue<NT,NTL>(acc,A[1],wg_desc(xaddr+1*T*128));
wg_wait<1>();
wg_dec<2,S6V>(A[0],qw,sv0,sv1,s6w0,s6w1,s6w2);
wg_issue<NT,NTL>(acc,A[0],wg_desc(xaddr+2*T*128));
wg_wait<1>();
wg_dec<3,S6V>(A[1],qw,sv0,sv1,s6w0,s6w1,s6w2);
wg_issue<NT,NTL>(acc,A[1],wg_desc(xaddr+3*T*128));
const bool more=st+1<nst;
if(more){
sp=s;
if(++s==NS){s=0;ph^=1;}
mbar_wait(smem_addr(&bars[s]),ph);
sbase=stages+s*STAGE;
wg_load<S6V>(qw,sv0,sv1,s6w0,s6w1,s6w2,sbase+woff,sbase+soff);
}
wg_wait<1>();
if(more)wg_dec<0,S6V>(A[0],qw,sv0,sv1,s6w0,s6w1,s6w2);
wg_wait<0>();
if(more){
__syncwarp();
if(lane==0)mbar_arrive(smem_addr(&bars[NS+sp]));
}
}
wg_wait<0>();
pin_acc<NT>(acc);
}
template<int kk>
DEVI void wgh_dec(u32(&Ab)[2][4][4],const uint4(&qw)[2][4],uint2 sv0,uint2 sv1);
template<int NT,int NTL>
DEVI void wgh_issue(u32(&hacc)[2][NT][2],u32(&Ab)[2][4][4],u64 d0);
template<int NT,int NTL,int U,int NS,int STAGE,int XOFF>
DEVI void item_compute_wgh(u32(&hacc)[2][NT][2],const unsigned char*stages,u64*bars,int&s,u32&ph,
int nst,u32 woff,u32 soff,int T,int lane);
template<int NT,int NTL,bool S6V=false,bool ZP=false>
DEVI void stage_compute(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,
const unsigned char*xbase,int XP,const unsigned char*xlast=nullptr){
uint4 qw[2][4];
#pragma unroll
for(int kk=0;kk<4;++kk){
qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
}
uint2 sv0,sv1;
u32 s6w0=0,s6w1=0,s6w2=0;
if constexpr(S6V){
if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}
}else{
sv0=*reinterpret_cast<const uint2*>(sclb);
sv1=*reinterpret_cast<const uint2*>(sclb+256);
}
u32 R6[8];
if constexpr(S6V&&MOE_S6OV&&MOE_S8V)s8o_bf(sv0,sv1,R6);
else if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);
uint4 bx[2][NTL][2];
#pragma unroll
for(int nt=0;nt<NTL;++nt){
const unsigned char*xp=(ZP&&nt==NTL-1)?xlast:xbase+nt*8*XP;
bx[0][nt][0]=*reinterpret_cast<const uint4*>(xp);
bx[0][nt][1]=*reinterpret_cast<const uint4*>(xp+16);
}
#pragma unroll
for(int kk=0;kk<4;++kk){
if(kk<3){
#pragma unroll
for(int nt=0;nt<NTL;++nt){
const unsigned char*xp=((ZP&&nt==NTL-1)?xlast:xbase+nt*8*XP)+(kk+1)*128;
bx[(kk+1)&1][nt][0]=*reinterpret_cast<const uint4*>(xp);
bx[(kk+1)&1][nt][1]=*reinterpret_cast<const uint4*>(xp+16);
}
}
const uint4 q0=qw[0][kk],q1=qw[1][kk];
constexpr bool SIM=NTL==1;
u32 sg0,sg80,sg1,sg81;
if constexpr(S6V){
if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}
else if(kk==0){sg0=scale6<0>(s6w0,s6w1,s6w2);sg80=scale6<1>(s6w0,s6w1,s6w2);sg1=scale6<8>(s6w0,s6w1,s6w2);sg81=scale6<9>(s6w0,s6w1,s6w2);}
else if(kk==1){sg0=scale6<2>(s6w0,s6w1,s6w2);sg80=scale6<3>(s6w0,s6w1,s6w2);sg1=scale6<10>(s6w0,s6w1,s6w2);sg81=scale6<11>(s6w0,s6w1,s6w2);}
else if(kk==2){sg0=scale6<4>(s6w0,s6w1,s6w2);sg80=scale6<5>(s6w0,s6w1,s6w2);sg1=scale6<12>(s6w0,s6w1,s6w2);sg81=scale6<13>(s6w0,s6w1,s6w2);}
else{sg0=scale6<6>(s6w0,s6w1,s6w2);sg80=scale6<7>(s6w0,s6w1,s6w2);sg1=scale6<14>(s6w0,s6w1,s6w2);sg81=scale6<15>(s6w0,s6w1,s6w2);}
}else{
const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
sg0=(kk&1)?scale_of<2,SIM>(sw0):scale_of<0,SIM>(sw0);
sg80=(kk&1)?scale_of<3,SIM>(sw0):scale_of<1,SIM>(sw0);
sg1=(kk&1)?scale_of<2,SIM>(sw1):scale_of<0,SIM>(sw1);
sg81=(kk&1)?scale_of<3,SIM>(sw1):scale_of<1,SIM>(sw1);
}
u32 A[2][4][4];
#define MOE_DQB(...) do{if constexpr(S6V&&MOE_S6OV)dequant_o4(__VA_ARGS__);else dequant(__VA_ARGS__);}while(0)
MOE_DQB(q0.x,sg0,sg80,A[0][0][0],A[0][0][1],A[0][0][2],A[0][0][3]);
MOE_DQB(q0.y,sg0,sg80,A[0][1][0],A[0][1][1],A[0][1][2],A[0][1][3]);
MOE_DQB(q0.z,sg0,sg80,A[0][2][0],A[0][2][1],A[0][2][2],A[0][2][3]);
MOE_DQB(q0.w,sg0,sg80,A[0][3][0],A[0][3][1],A[0][3][2],A[0][3][3]);
MOE_DQB(q1.x,sg1,sg81,A[1][0][0],A[1][0][1],A[1][0][2],A[1][0][3]);
MOE_DQB(q1.y,sg1,sg81,A[1][1][0],A[1][1][1],A[1][1][2],A[1][1][3]);
MOE_DQB(q1.z,sg1,sg81,A[1][2][0],A[1][2][1],A[1][2][2],A[1][2][3]);
MOE_DQB(q1.w,sg1,sg81,A[1][3][0],A[1][3][1],A[1][3][2],A[1][3][3]);
#pragma unroll
for(int nt=0;nt<NTL;++nt){
const uint4 b0=bx[kk&1][nt][0],b1=bx[kk&1][nt][1];
const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)
mma16816(acc[r][nt],A[r][jj][0],A[r][jj][1],A[r][jj][2],A[r][jj][3],B[2*jj],B[2*jj+1]);
}
}
}
DEVI u32 ds_wd(const uint4&q,int j){return j==0?q.x:(j==1?q.y:(j==2?q.z:q.w));}
DEVI void ds_ints(u32 q,u32(&o)[4],int dord){
if(dord==1||dord==3){
o[3]=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
o[0]=q&M_BF;o[1]=(q*c_shl[0])&M_BF;o[2]=rotl(q,10)&M_BF;
}else if(dord==4){
const u32 t=q*c_shl[1],u=rotl(q,14);
o[0]=q&M_BF;o[1]=(q*c_shl[0])&M_BF;o[2]=rotl(q,10)&M_BF;
o[3]=(t&0x80C080C0u)|(u&0x01000100u);
}else{
o[0]=q&M_BF;o[1]=(q*c_shl[0])&M_BF;o[2]=rotl(q,10)&M_BF;
o[3]=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
}
}
DEVI void ds_muls(const u32(&o)[4],u32 R,u32*a,int dord){
if(dord==1||dord==3){a[3]=bmul2s<1>(o[3],R);a[0]=bmul2s<0>(o[0],R);a[1]=bmul2s<1>(o[1],R);a[2]=bmul2s<0>(o[2],R);}
else if(dord==5){a[3]=bmul2s<1>(o[3],R);a[2]=bmul2s<0>(o[2],R);a[1]=bmul2s<1>(o[1],R);a[0]=bmul2s<0>(o[0],R);}
else{a[0]=bmul2s<0>(o[0],R);a[1]=bmul2s<1>(o[1],R);a[2]=bmul2s<0>(o[2],R);a[3]=bmul2s<1>(o[3],R);}
}
DEVI void ds_dec(u32 q,u32 R,u32*a,int dord){
if(dord==2){
const u32 o0=q&M_BF;a[0]=bmul2s<0>(o0,R);
const u32 o1=(q*c_shl[0])&M_BF;a[1]=bmul2s<1>(o1,R);
const u32 o2=rotl(q,10)&M_BF;a[2]=bmul2s<0>(o2,R);
const u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);a[3]=bmul2s<1>(o3,R);
}else if(dord==3){
const u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);a[3]=bmul2s<1>(o3,R);
const u32 o0=q&M_BF;a[0]=bmul2s<0>(o0,R);
const u32 o1=(q*c_shl[0])&M_BF;a[1]=bmul2s<1>(o1,R);
const u32 o2=rotl(q,10)&M_BF;a[2]=bmul2s<0>(o2,R);
}else{
u32 o[4];
ds_ints(q,o,dord);
ds_muls(o,R,a,dord);
}
}
DEVI u32 ds_r6(u32 w0,u32 w1,u32 w2,int rg,int kk){
constexpr u32 M6=0x03F003F0u,NB=0x00F000F0u;
const u32 C=c_s6oc[0];
if(kk<3){const u32 w=kk==0?w0:(kk==1?w1:w2);return(rg?((w>>6)&M6):(w&M6))|C;}
if(rg==0){const u32 vg=((w0*c_s6o[0])&NB)|((w2*c_s6o[1])&~NB);return(vg&M6)|C;}
const u32 vh=((w1*c_s6o[0])&NB)|((w2*c_s6o[2])&~NB);
return(vh&M6)|C;
}
template<int NTL>struct DsCarry{u32 A[2][4][4];uint4 b[NTL][2];};
template<int NTL>DEVI void ds_czero(DsCarry<NTL>&c){
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int e=0;e<4;++e)c.A[r][j][e]=0u;
#pragma unroll
for(int n=0;n<NTL;++n){c.b[n][0]=make_uint4(0u,0u,0u,0u);c.b[n][1]=make_uint4(0u,0u,0u,0u);}
}
template<int MO,int SPL,int DEF,int NT,int NTL>
DEVI void ds_cmma(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const DsCarry<NTL>&c){
constexpr int J0=DEF==2?2:0;
auto m1=[&](int r,int jj,int nt){
const uint4 b0=c.b[nt][0],b1=c.b[nt][1];
const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
if(SPL&&(jj&1))mma16816(acc2[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);
else mma16816(acc[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);
};
if(MO==0||MO==1){
#pragma unroll
for(int nt=0;nt<NTL;++nt)
#pragma unroll
for(int jj=J0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)m1(r,jj,nt);
}else{
#pragma unroll
for(int jj=J0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int nt=0;nt<NTL;++nt)m1(r,jj,nt);
}
}
template<int ORD,int DORD,int SCL,int WLD,int XLD,int MO,int SPL,int DEF,int NT,int NTL>
DEVI void stage_ds(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,
const unsigned char*xbase,int XP,DsCarry<NTL>&cr){
constexpr bool S5=false;
uint4 qw[2][4];
u32 s6w0=0,s6w1=0,s6w2=0;
uint2 sv0=make_uint2(0u,0u),sv1=make_uint2(0u,0u);
if(SCL==2&&!S5){if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}}
#pragma unroll
for(int kk=0;kk<4;++kk)
if(WLD==0||kk<WLD){
qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
}
u32 R6[8];
{
if(SCL!=2){if constexpr(MOE_S8V){sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}else{s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}}
if(SCL!=1){if constexpr(MOE_S8V)s8o_bf(sv0,sv1,R6);else s6o_bf(s6w0,s6w1,s6w2,R6);}
}
uint4 bx[4][NTL][2];
constexpr int XA=XLD==1?4:(XLD==2?2:(XLD==3?0:1));
#pragma unroll
for(int c=0;c<XA;++c)
#pragma unroll
for(int nt=0;nt<NTL;++nt){
bx[c][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+c*128);
bx[c][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+c*128+16);
}
if(DEF)ds_cmma<MO,SPL,DEF,NT,NTL>(acc,acc2,cr);
u32 A[4][2][4][4];
u32 Rc[4][2];
auto rsel=[&](int kk,int rg)->u32{return SCL==1?Rc[kk][rg]:R6[rg*4+kk];};
auto mma1=[&](int kk,int rg,int jj,int nt){
if(DEF&&kk==3&&jj>=(DEF==2?2:0))return;
const uint4 b0=bx[kk][nt][0],b1=bx[kk][nt][1];
const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
if(SPL&&(jj&1))mma16816(acc2[rg][nt],A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);
else mma16816(acc[rg][nt],A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);
};
auto mmaw=[&](int kk,int rg,int jj){
#pragma unroll
for(int nt=0;nt<NTL;++nt)mma1(kk,rg,jj,nt);
};
auto mmas=[&](int kk){
if(MO==0){
#pragma unroll
for(int nt=0;nt<NTL;++nt)
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)mma1(kk,r,jj,nt);
}else if(MO==1){
#pragma unroll
for(int nt=0;nt<NTL;++nt)
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int jj=0;jj<4;++jj)mma1(kk,r,jj,nt);
}else if(MO==2){
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int nt=0;nt<NTL;++nt)
#pragma unroll
for(int r=0;r<2;++r)mma1(kk,r,jj,nt);
}else{
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int nt=0;nt<NTL;++nt)mma1(kk,r,jj,nt);
}
};
auto dec=[&](int kk,int rg,int jj){ds_dec(ds_wd(qw[rg][kk],jj),rsel(kk,rg),A[kk][rg][jj],DORD);};
auto decall=[&](int kk){
if(ORD==7){
#pragma unroll
for(int jj=0;jj<4;++jj)
#pragma unroll
for(int r=0;r<2;++r)dec(kk,r,jj);
}else{
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int jj=0;jj<4;++jj)dec(kk,r,jj);
}
};
auto pre=[&](int kk){
if(WLD>0&&kk+WLD<4){
qw[0][kk+WLD]=*reinterpret_cast<const uint4*>(wbase+(kk+WLD)*512);
qw[1][kk+WLD]=*reinterpret_cast<const uint4*>(wbase+2048+(kk+WLD)*512);
}
const int xn=XLD==0?kk+1:(XLD==2?kk+2:(XLD==3?kk:99));
if(xn<4){
#pragma unroll
for(int nt=0;nt<NTL;++nt){
bx[xn][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128);
bx[xn][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128+16);
}
}
};
auto scl=[&](int kk){if(SCL==1){if constexpr(MOE_S8V){Rc[kk][0]=ds_r8(sv0,sv1,0,kk);Rc[kk][1]=ds_r8(sv0,sv1,1,kk);}
else{Rc[kk][0]=ds_r6(s6w0,s6w1,s6w2,0,kk);Rc[kk][1]=ds_r6(s6w0,s6w1,s6w2,1,kk);}}};
constexpr int LAG=ORD==5?1:(ORD==6?2:(ORD==9?4:0));
if(ORD==4||ORD==8){scl(0);decall(0);}
#pragma unroll
for(int kk=0;kk<4;++kk){
pre(kk);
if(ORD==0||ORD==7){scl(kk);decall(kk);mmas(kk);}
else if(ORD==1){
scl(kk);
#pragma unroll
for(int jj=0;jj<4;++jj){dec(kk,0,jj);dec(kk,1,jj);mmaw(kk,0,jj);mmaw(kk,1,jj);}
}else if(ORD==2){
scl(kk);
#pragma unroll
for(int r=0;r<2;++r){
#pragma unroll
for(int jj=0;jj<4;++jj)dec(kk,r,jj);
#pragma unroll
for(int nt=0;nt<NTL;++nt)
#pragma unroll
for(int jj=0;jj<4;++jj)mma1(kk,r,jj,nt);
}
}else if(ORD==3){
scl(kk);
u32 o[2][4][4];
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int jj=0;jj<4;++jj)ds_ints(ds_wd(qw[r][kk],jj),o[r][jj],DORD);
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int jj=0;jj<4;++jj)ds_muls(o[r][jj],rsel(kk,r),A[kk][r][jj],DORD);
mmas(kk);
}else if(ORD==4){
if(kk<3){scl(kk+1);decall(kk+1);}
mmas(kk);
}else if(ORD==8){
if(kk<3)scl(kk+1);
#pragma unroll
for(int i=0;i<8;++i){
if(kk<3)dec(kk+1,i&1,i>>1);
mmaw(kk,i&1,i>>1);
}
}else{
scl(kk);
#pragma unroll
for(int i=0;i<8+LAG;++i){
if(i<8)dec(kk,i&1,i>>1);
if(i>=LAG)mmaw(kk,(i-LAG)&1,(i-LAG)>>1);
}
}
}
if(DEF){
#pragma unroll
for(int r=0;r<2;++r)
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int e=0;e<4;++e)cr.A[r][j][e]=A[3][r][j][e];
#pragma unroll
for(int n=0;n<NTL;++n){cr.b[n][0]=bx[3][n][0];cr.b[n][1]=bx[3][n][1];}
}
}
#define MOE_DS41 100000002
#define MOE_DS42 100000012
#define MOE_DS81 100000002
#define MOE_DS82 100000012
#define MOE_DS42M1 100000012
#define MOE_DS41M1 0
__host__ __device__ constexpr int ds_code(int rw,int kw,int nt,int k,int mw){
return(rw!=8||kw!=1)?0:(mw==1?(nt==4?(k==1?MOE_DS41M1:(k==2?MOE_DS42M1:0)):0)
:(nt==4?(k==1?MOE_DS41:(k==2?MOE_DS42:0)):(nt==8?(k==1?MOE_DS81:(k==2?MOE_DS82:0)):0)));
}
__host__ __device__ constexpr int ds_def(int c){return c>=100000000?c%10:0;}
template<int C,int NT,int NTL>
DEVI void stage_ds_c(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,
const unsigned char*xbase,int XP,DsCarry<NTL>&cr){
static_assert(C>=100000000&&C<200000000,"MOE_DS*: 1<ORD><DORD><SCL><WLD><XLD><MO><SPL><DEF>");
stage_ds<(C/10000000)%10,(C/1000000)%10,(C/100000)%10,(C/10000)%10,(C/1000)%10,(C/100)%10,
(C/10)%10,C%10,NT,NTL>(acc,acc2,wbase,sclb,xbase,XP,cr);
}
template<int C,int NT,int NTL>
DEVI void ds_flush(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const DsCarry<NTL>&cr){
if constexpr(C!=0&&ds_def(C)!=0)ds_cmma<(C/100)%10,(C/10)%10,C%10,NT,NTL>(acc,acc2,cr);
if constexpr(C!=0&&(C/10)%10!=0){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NTL;++b)
#pragma unroll
for(int c=0;c<4;++c){acc[a][b][c]+=acc2[a][b][c];acc2[a][b][c]=0.f;}
}
}
template<int NT,int NTL,bool S6V=false,bool ZP=false>
DEVI void stage_compute_h(u32(&hacc)[2][NT][2],const unsigned char*wbase,const unsigned char*sclb,
const unsigned char*xbase,int XP,const unsigned char*xlast=nullptr);
#ifndef MOE_DEC_W1R
#define MOE_DEC_W1R 0
#endif
DEVI void decode_item2(int item,int ntiles,int tsplit,int NRB1,int NRB2,int KS2,int KSX,
int&phase,int&tile,int&rb,int&ks,int&kss,const int4*tiles=nullptr){
#if MOE_DEC_W1R
if(tiles){
const int n1=ntiles*NRB1,na=tsplit*NRB2*KS2;
phase=item<n1?1:2;
int j=item,lo=0,hi=ntiles,nrb=NRB1;
kss=1;
if(phase==2){j-=n1;nrb=NRB2;kss=KS2;hi=tsplit;
if(j>=na){j-=na;lo=tsplit;hi=ntiles;kss=KSX;}}
int t=lo+j/(nrb*kss),a=t,z=t+1;
while(a>lo&&tiles[a-1].x==tiles[t].x)--a;
while(z<hi&&tiles[z].x==tiles[t].x)++z;
j-=(a-lo)*nrb*kss;
tile=a+j%(z-a);j/=z-a;rb=j/kss;ks=j%kss;
return;
}
#endif
const int n1=ntiles*NRB1;
if(item<n1){phase=1;tile=item/NRB1;rb=item-tile*NRB1;ks=0;kss=1;return;}
phase=2;
int j=item-n1;
const int na=tsplit*NRB2*KS2;
if(j<na){kss=KS2;tile=j/(NRB2*KS2);j-=tile*NRB2*KS2;rb=j/KS2;ks=j-rb*KS2;}
else{kss=KSX;j-=na;const int t2=j/(NRB2*KSX);j-=t2*NRB2*KSX;tile=tsplit+t2;rb=j/KSX;ks=j-rb*KSX;}
}
struct Params{
const u16*x;const int*ids;const float*topk_w;int M;int local_start;
const u32*w13;const unsigned char*s13;const float*gs13;
const u32*w2;const unsigned char*s2;const float*gs2;const float*nw1;
u16*inter;float*ypart;u16*out;int*ctr;int pmax;
u16*xs;
float*ssq;
const unsigned char*tmap;
u16*yh;
const unsigned char*wc13;const unsigned char*wc2;
const unsigned char*wc13h;const unsigned char*wc2h;
const u32*w13h;const u32*w2h;
const unsigned char*wb13;const unsigned char*wb2;
};
#define WARM_P(f) asm volatile(""::"l"((u64)(f)))
DEVI void st_bf4(u16*p,float4 v){
const u32 lo=(u32)f2bf(v.x)|((u32)f2bf(v.y)<<16),hi=(u32)f2bf(v.z)|((u32)f2bf(v.w)<<16);
*reinterpret_cast<uint2*>(p)=make_uint2(lo,hi);
}
DEVI float4 ld_bf4(const u16*p){
const uint2 u=__ldcg(reinterpret_cast<const uint2*>(p));
return make_float4(u2f(u.x<<16),u2f(u.x&0xFFFF0000u),u2f(u.y<<16),u2f(u.y&0xFFFF0000u));
}
DEVI float4 bf_round4(float4 v){
return make_float4(u2f((u32)f2bf(v.x)<<16),u2f((u32)f2bf(v.y)<<16),u2f((u32)f2bf(v.z)<<16),u2f((u32)f2bf(v.w)<<16));
}
DEVI float bf_round(float x){return u2f((u32)f2bf(x)<<16);}
DEVI u32 mrl_silu_mul(float g,float u,float pw,float gsb){
g=bf_round(bf_round(g*pw)*gsb);
u=bf_round(bf_round(u*pw)*gsb);
float e,d,s,r;
asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;":"=f"(e):"f"(g));
asm("ex2.approx.ftz.f32 %0, %0;":"+f"(e));
asm("add.ftz.f32 %0, %1, 0f3F800000;":"=f"(d):"f"(e));
asm("div.full.ftz.f32 %0, %1, %2;":"=f"(s):"f"(g),"f"(d));
asm("mul.ftz.f32 %0, %1, %2;":"=f"(r):"f"(s),"f"(u));
return(u32)f2bf(r);
}
DEVI u32 mrl_swiglu2(float g0,float g1,float u0,float u1,float pw,float gsb){
return mrl_silu_mul(g0,u0,pw,gsb)|(mrl_silu_mul(g1,u1,pw,gsb)<<16);
}
#define MOE_CREG 216
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#define MOE_WGMIN 3
#define MOE_XB0V false
#define MOE_NOC false
__device__ __noinline__ void wp32_fst(const u32*bm,const u32*w13,const unsigned char*s13,const u16*x,int M,
unsigned char*info,u32 st0,u32 b0,int item,int nrb1,int ns,int stage,
int wb,int sb,int srg,int rgs,int xp,int cmax,int dry
){
const int lane=threadIdx.x&31;
#define WP32_ST(k) do{}while(0)
if(!dry)WP32_ST(0);
const bool live=dry==0;
const u32 bml=bm[lane];
constexpr int st_lo=0;
const int c=__popc(bml);
const int tile0=item/nrb1,rb0=item-tile0*nrb1;
int key=c>0?(c<<5)|(31-lane):-1;
int p0=0,mx=-1;
#pragma unroll 1
for(int k=0;k<=tile0;++k){
mx=__reduce_max_sync(0xffffffffu,key);
if(mx<0)break;
if(k<tile0){p0+=mx>>5;if(lane==31-(mx&31))key=-1;}
}
if(live)WP32_ST(1);
if(live&&(mx<0||(mx>>5)>cmax))return;
const int e0=31-(mx&31);
const u32 bme=__shfl_sync(0xffffffffu,bml,e0);
const int n=__popc(bme);
const int r=(live&&lane<M&&((bme>>lane)&1u))?__popc(bme&((1u<<lane)-1u)):-1;
const u32 xbytes=n*512;
const u64 polw=policy_evict_first(),polx=policy_evict_last();
const unsigned char*wsrc=reinterpret_cast<const unsigned char*>(w13)+(size_t)e0*(512*MOE_LBLK);
const unsigned char*ssrc=s13+(size_t)e0*(512*MOE_LBLK);
#pragma unroll 1
for(int st=st_lo;st<ns;++st){
const u32 full=b0+st*8;
if(lane==0&&live){
int4*fi=reinterpret_cast<int4*>(info+st*48);
fi[0]=make_int4(item,1,tile0,rb0);
fi[1]=make_int4(0,st,0,n);
fi[2]=make_int4(p0,e0,0,0);
mbar_arrive_tx(full,wb+sb+xbytes);
bulk_g2s(st0+st*stage,wsrc+lw_off((size_t)st*512+rb0*rgs),rgs*2048,full,polw);
bulk_g2s(st0+st*stage+wb,ssrc+ls_off((size_t)st*512+rb0*rgs),rgs*srg,full,polw);
}
if(st==0&&live)WP32_ST(2);
__syncwarp();
if(r>=0)bulk_g2s(st0+st*stage+wb+sb+r*xp,x+(size_t)lane*4096+st*256,512,full,polx);
if(st==0&&live)WP32_ST(3);
}
__syncwarp();
if(live)WP32_ST(4);
#undef WP32_ST
}
template<int RW,int NT,int KS2,int NS,int MW>
__device__ __forceinline__ void moe_body(const Params&P){
constexpr int KW=8/RW;
constexpr bool WG4=true;
#define MOE_WARM_ALL 0
constexpr bool WARM=NT>=MOE_GATHER_MIN0||MOE_WARM_ALL;
constexpr bool DEPI=KW==1&&NT<=2;
#define MOE_WSC_NT 4
constexpr bool WSC=KW==1&&NT>=MOE_WSC_NT&&!(NT==4&&MW==1&&MOE_WSC_NT==4&&!MOE_WPN_L3MV);
#define MOE_AEPI_NT 4
#define MOE_AEPI_KW2 0
constexpr bool AEPI=(KW==1||(KW==2&&MOE_AEPI_KW2))&&NT>=MOE_AEPI_NT&&!DEPI;
constexpr bool ITK=AEPI&&KW==1&&NT==8;
constexpr bool FSWC=AEPI;
#define MOE_GATHER_MIN 4
constexpr bool XW=false;
constexpr int RB=32*RW;
constexpr int RGS=RB/16;
constexpr int KST=256*KW;
constexpr int T=8*NT;
constexpr int XP=KST*2+16;
constexpr int WB=RGS*2048*KW;
#define MOE_WGMIN4 3
constexpr int WGMIN=(KW==1&&NT>=8)?MOE_WGMIN:((KW==1&&NT==4&&WG4)?MOE_WGMIN4:99);
constexpr bool HASWG=WGMIN<99;
#define MOE_WGS_MW 4
constexpr bool WGSPL=false;
constexpr bool F16V=false;
constexpr int WGPU=1;
constexpr bool F16R=false;
constexpr bool F16MSV=false;
constexpr bool S6=KW==2||(KW==1&&NT>=4);
constexpr int SRG=S6&&!MOE_S8V?192:256;
constexpr int SB=RGS*SRG*KW;
constexpr bool ZPV=false;
static_assert(!HASWG||(WGMIN>=2&&WGMIN<=5),"token groups 5..8 need wgmma");
constexpr int XB=HASWG?(T*XP>T*512?T*XP:T*512):T*XP;
constexpr int STAGE=HASWG?(WB+SB+XB+1023)/1024*1024:(WB+SB+XB+127)/128*128;
constexpr bool ITX=ITK&&MOE_IT_XSV&&!MOE_XB0V&&MW<=8&&HASWG&&WGMIN==3;
constexpr int ITXOFF=WB+SB+16*XP;
static_assert(!ITX||(ITXOFF%128==0&&ITXOFF+16*(RB+4)*4<=STAGE),"MOE_IT_XS: the staging past row 16 must fit");
static_assert(!IT2X||(IT2XOFF%128==0&&IT2XOFF+8*(RB+4)*4<=STAGE),"MOE_IT2_XS: the staging past row 8 must fit");
constexpr int RED=(KW-1)*RW*1024*NT;
constexpr int NRB1=8192/RB,NRB2=4096/RB;
constexpr int ST1=16/KW;
constexpr int ST2=16/(KW*KS2);
constexpr int MAXP=MW*32*8;
constexpr int MAXT=32+MAXP/T;
constexpr int WP=RGS*2048/4096>0?RGS*2048/4096:1;
constexpr int WPB=RGS*2048/WP;
static_assert(ST2>=1,"k split");
#define MOE_KSX1 2
#define MOE_WP32_DEPN (512/RB)
#define MOE_KSX2 MOE_KSX1
constexpr int KSXK2C=KW!=2?0:(NT==1?MOE_E2_KSXNT1:MOE_E2_KSXNT2);
constexpr int KSX=KW==1?(NT>=8?MOE_KSX8:(NT<=2?MOE_KSX2:MOE_KSX1)):(KSXK2C>KS2?KSXK2C:KS2);
constexpr int KSM=KSX>KS2?KSX:KS2;
#define MOE_WZ_KSXR 31
#define MOE_KSXP (((MOE_WZ_KSXR)&1)?KSX:KS2)
#define MOE_KSXC (((MOE_WZ_KSXR)>>1)&1?KSX:KS2)
#define MOE_KSXE (((MOE_WZ_KSXR)>>2)&1?KSX:KS2)
#define MOE_KSXM (((MOE_WZ_KSXR)>>3)&1?KSX:KS2)
constexpr bool TILEDONE=KW<=2;
constexpr bool HSPLC=false;
constexpr bool HSPLP=HSPLC;
constexpr bool HSPLQ=HSPLC;
constexpr bool HSPLW=HSPLC;
#define MOE_SSQ_NT 1
constexpr bool SSQ=(NT<=MOE_SSQ_NT||(KW==2&&NT<=2))&&KS2==1;
constexpr bool WBLKC=KW==2&&RW==4&&MW==1&&!HSPLC;
#define MOE_WPS_SEPI_MASK 3
constexpr bool SEPIC=KW==2&&RW==4&&NT<=2&&MW==1&&!HSPLC&&!AEPI&&SSQ&&!MOE_XB0V&&((MOE_WPS_SEPI_MASK>>(NT-1))&1);
#undef NBC
#define NBC (AEPI&&KW==1&&!XW&&!SEPIC&&!DEPI&&!MOE_XB0V&&NS<=4&&!(NT==4&&MW==1))
#undef LEANC
#define LEANC (AEPI&&KW==1&&NT>=MOE_GATHER_MIN&&!XW&&!HSPLP&&!MOE_XB0V&&!(NT==4&&MW==1&&!MOE_WPN_L3MV))
#undef LEAN3C
#define LEAN3C (LEANC&&WSC&&(NBC||(MOE_WPN_L3MV&&NT==4&&MW==1)))
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
#undef MOE_L2_CLDV
#define MOE_L2_CLDV (KW==1&&NT>=4&&MW>=MOE_L2_CLMW&&LEAN3C&&!MOE_PNEXT&&MOE_PD==0)
constexpr int SEPN=NT==1?2:1;
constexpr int SEPSP=NT==1?RB+4:RB;
constexpr int SEPB=NT==1?(KW*T*(RB+4)*4+48+127)/128*128:0;
constexpr int SEPR=NT==1?KW*T*(RB+4)*4:-256;
constexpr int NSIG=4;
extern __shared__ __align__(128)unsigned char smem[];
static_assert(NS<=5,"the header holds at most 5 ring stages");
static_assert(NS<=4||!AEPI,"5 ring stages: no asynchronous-epilogue queue in the header");
constexpr bool H5=NS==5;
u64*bars=reinterpret_cast<u64*>(smem);
u64*epi=reinterpret_cast<u64*>(smem+(H5?80:64));
u64*sfree=reinterpret_cast<u64*>(smem+(H5?112:96));
StageInfo*info=reinterpret_cast<StageInfo*>(smem+(H5?144:128));
int2*sinfo=reinterpret_cast<int2*>(smem+(H5?384:320));
int*scal=reinterpret_cast<int*>(smem+(H5?416:352));
int*ftile=reinterpret_cast<int*>(smem+(H5?480:416));
int*off=reinterpret_cast<int*>(smem+(H5?608:544));
u64*rdy=reinterpret_cast<u64*>(smem+(H5?736:672));
u64*rtd=reinterpret_cast<u64*>(smem+(H5?744:688));
u64*plr=reinterpret_cast<u64*>(smem+(H5?760:752));
u64*eis=reinterpret_cast<u64*>(smem+(H5?752:696));
float*gsm=reinterpret_cast<float*>(smem+768);
u64*aq_full=reinterpret_cast<u64*>(smem+704);
int*aq_slot=reinterpret_cast<int*>(smem+736);
u64*xq=aq_full;
u32*bm=reinterpret_cast<u32*>(smem+1024);
int*wpre=reinterpret_cast<int*>(bm+32*MW);
int4*tiles=reinterpret_cast<int4*>(wpre+32*MW);
u16*pair_tok=reinterpret_cast<u16*>(tiles+MAXT);
signed char*lid=reinterpret_cast<signed char*>(pair_tok+MAXP);
constexpr int ROUTE_BYTES=(32*MW*8+MAXT*16+MAXP*3+127)/128*128;
constexpr int RPAD=(KW-1)*RW*1024*NT;
unsigned char*stages=smem+(1024+ROUTE_BYTES+(2*RPAD+127)/128*128+1023)/1024*1024;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int M=P.M;
#define HKMV (RW==8&&NT==8&&((MW==4&&((MOE_HELP_KM)&1))||(MW==8&&((MOE_HELP_KM)&2))))
if(tid==0)MOE_TR(0,0,0);
if(tid==0)FTS(0);
if(tid==0)E2C(0);
unsigned char*zbase=stages+NS*STAGE;
#define PRB(k) do{}while(0)
constexpr bool EARLY=(NT==1||(NT==2&&KW==2))&&MW==1;
constexpr bool PARV=true;
#define MOE_PAR_OFF 65536
constexpr int PAR_OFF=MOE_PAR_OFF,PAR_WORD=MOE_PAR_OFF+16384;
int par_r=0;
int ft_paro=0;
if(PARV&&tid==0)par_r=__ldcg(P.ctr+PAR_WORD);
#define MOE_E2_KRSV (SEPIC&&KSX>KS2&&PARV)
#define MOE_E2_KRS_NORV false
#define MOE_E2_KRS_NOEV false
int ypar_r=0;
if(MOE_E2_KRSV&&tid==0)ypar_r=__ldcg(P.ctr+PAR_WORD+1);
int*CB=P.ctr;
int4 hv0=make_int4(0,0,0,0),hv1=hv0;
{
const int t=(SUEPV&&warp==8)?lane:warp*32+lane;
if(t<M&&(warp<8||!EARLY||(SUEPV&&warp==8))){hv0=reinterpret_cast<const int4*>(P.ids)[t*2];hv1=reinterpret_cast<const int4*>(P.ids)[t*2+1];}
}
const float hgs=tid<64?(tid<32?P.gs13[tid]:P.gs2[tid-32])*(FT_GSDV?1.f:256.f):0.f;
for(int i=tid;i<32*MW;i+=blockDim.x)bm[i]=0u;
if(tid==((KW==1||FT_INITV||SUEPV)?352:0)){
for(int s=0;s<NS;++s){
mbar_init(smem_addr(&bars[s]),1);
mbar_init(smem_addr(&bars[NS+s]),8);
}
for(int s=0;s<NSIG;++s){
mbar_init(smem_addr(&epi[s]),8);
mbar_init(smem_addr(&sfree[s]),1);
}
if constexpr(AEPI)
for(int s=0;s<NS;++s)mbar_init(smem_addr(&aq_full[s]),8);
if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V)mbar_init(smem_addr(stages+NS*STAGE+(ZPV?1024:0)+MOE_WPA_BUFB-16),1);
if constexpr(SEPIC){
mbar_init(smem_addr(&aq_full[0]),8);mbar_init(smem_addr(&aq_full[1]),8);
mbar_init(smem_addr(&aq_full[2]),2);mbar_init(smem_addr(&aq_full[3]),2);
}
mbar_init(smem_addr(rdy),1);
mbar_init(smem_addr(rtd),1);
mbar_init(smem_addr(eis),1);
mbar_init(smem_addr(plr),1);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
asm volatile("fence.proxy.async.shared::cta;":::"memory");
}
__syncthreads();
if(tid==0)FTS(1);
if constexpr(SUEPV&&!SUEPPV){
if(warp==8){
static_assert(!SUEPV||(RW==4&&(NT==1||NT==2)),"SU_EP: the bs 2-8 / 9-16 configs (M <= T)");
u32 em=0;
if(lane<M){
const int ev[8]={hv0.x,hv0.y,hv0.z,hv0.w,hv1.x,hv1.y,hv1.z,hv1.w};
#pragma unroll
for(int j=0;j<8;++j){
const int e=ev[j]-P.local_start;
em|=(unsigned)e<32u?1u<<e:0u;
}
}
const u32 act=__reduce_or_sync(0xffffffffu,em);
if(lane==0)FTS(25);
const int sitem=(int)blockIdx.x;
if(sitem<NRB1*__popc(act)){
const int tile=sitem/NRB1,rb=sitem-tile*NRB1;
const u32 own=__ballot_sync(0xffffffffu,((act>>lane)&1u)&&__popc(act&((1u<<lane)-1u))==tile);
const int e=__ffs(own)-1;
const u32 bme=__ballot_sync(0xffffffffu,(em>>e)&1u);
const int n=__popc(bme);
const int p0=(int)__reduce_add_sync(0xffffffffu,(u32)__popc(em&((1u<<e)-1u)));
const int r=((bme>>lane)&1u)?__popc(bme&((1u<<lane)-1u)):-1;
if(lane==0)FTS(26);
const u64 spol_w=policy_evict_first();
const u64 spol_x=policy_evict_last();
const u32 sstage0=smem_addr(stages),sbars0=smem_addr(bars);
constexpr int SUE=(NS<ST1?NS:ST1)<(SU_EPN)?(NS<ST1?NS:ST1):(SU_EPN);
for(int st=0;st<SUE;++st){
const u32 full=sbars0+st*8;
if(lane==0){
int4*fi=reinterpret_cast<int4*>(&info[st]);
fi[0]=make_int4(sitem,1,tile,rb);
fi[1]=make_int4(0,st,st==ST1-1,n);
fi[2]=make_int4(p0,e,0,0);
mbar_arrive_tx(full,WB+SB+n*KST*2);
wblk_g2s(sstage0+st*STAGE,P.wc13+(size_t)e*(512*MOE_LBLK),512,rb,st,full,spol_w);
}
__syncwarp();
if(r>=0)
bulk_g2s(sstage0+st*STAGE+WB+SB+r*XP,P.x+(size_t)lane*4096+st*KW*256,KST*2,full,spol_x);
}
}
__syncwarp();
if(lane==0){mbar_arrive(smem_addr(eis));FTS(29);}
}
}
if(warp<8||!EARLY){
for(int t0=warp*32;t0<MW*32;t0+=(EARLY?8:12)*32){
const int t=t0+lane;
u32 em=0;
if(t<M){
int4 v0=hv0,v1=hv1;
if(t0!=warp*32){v0=reinterpret_cast<const int4*>(P.ids)[t*2];v1=reinterpret_cast<const int4*>(P.ids)[t*2+1];}
const int ev[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
#pragma unroll
for(int j=0;j<8;++j){
const int e=ev[j]-P.local_start;
const bool loc=(unsigned)e<32u;
lid[t*8+j]=loc?(signed char)e:(signed char)-1;
em|=loc?1u<<e:0u;
}
}
u32 mine=0;
#pragma unroll
for(int e=0;e<32;++e){
const u32 b=__ballot_sync(0xffffffffu,(em>>e)&1u);
if(lane==e)mine=b;
}
bm[lane*MW+(t0>>5)]=mine;
}
if(tid<64)gsm[tid]=FT_GSDV?hgs*256.f:hgs;
if(PARV&&tid==0)scal[14]=par_r;
if(MOE_E2_KRSV&&tid==0)scal[11]=ypar_r;
if constexpr(EARLY)consumer_sync();else __syncthreads();
if(tid==0)FTS(2);
{
const int par=scal[14];
CB=P.ctr+par*PAR_OFF;
int*OB=P.ctr+(1-par)*PAR_OFF;
for(int i=blockIdx.x*(EARLY?256:(int)blockDim.x)+tid;i<8192+256;i+=(int)gridDim.x*(EARLY?256:(int)blockDim.x))OB[i]=0;
if(!FT_PARV&&(EARLY?tid==32:(warp==9&&lane==0))){
if(atomicAdd(CB+6,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD,1-par);
FTS(34);
}
if(FT_PARDV&&warp==9&&lane==0)ft_paro=atomicAdd(CB+6,1);
if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NORV){
if(!FT_PARV&&(EARLY?tid==33:(warp==9&&lane==1))){
if(atomicAdd(CB+7,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD+1,1-scal[11]);
}
}
}
if(tid==0)MOE_TR(0,10,0);
if(tid==0)FTS(33);
#define MOE_FSTV (NT>=MOE_GATHER_MIN&&KW==1&&NT==4&&MW==1&&!NBC&&!EARLY)
#define MOE_FSTDV false
if constexpr(MOE_FSTV&&!MOE_FSTDV){
static_assert(!MOE_FSTV||(KST==256&&sizeof(StageInfo)==48&&ST1>NS),"wp32_fst: one-k-warp stages, 48-byte records");
if(warp==8){
asm volatile("bar.arrive 2, 384;":::"memory");
if(lane==0)MOE_TR(1,40,0);
if(lane==0)FTS(25);
wp32_fst(bm,reinterpret_cast<const u32*>(P.wc13),P.wc13,P.x,M,reinterpret_cast<unsigned char*>(info),smem_addr(stages),smem_addr(bars),
(int)blockIdx.x,NRB1,NS,STAGE,WB,SB,SRG,RGS,XP,HASWG?8*(WGMIN-1):32,
0
);
if(lane==0)MOE_TR(1,41,0);
if(lane==0)FTS(29);
}
}
if(warp==0){
int c=0;
for(int w=0;w<MW;++w){
wpre[lane*MW+w]=c;
c+=__popc(bm[lane*MW+w]);
}
const int nt=(c+T-1)/T;
int rank=lane;
if constexpr(NT>1&&!EARLY){
{
u32 gtm=0u,eqm=0xffffffffu;
#pragma unroll
for(int b=9;b>=0;--b){
const bool one=(c>>b)&1;
const u32 B=__ballot_sync(0xffffffffu,one);
if(one)eqm&=B;else{gtm|=eqm&B;eqm&=~B;}
}
rank=__popc(gtm)+__popc(eqm&((1u<<lane)-1u));
}
#define MOE_WPMIX_K 5
#define MOE_WPMIX_NT 8
#define MOE_WPMIX_MW 8
if constexpr(NT>=MOE_WPMIX_NT&&MW<=MOE_WPMIX_MW){
const int nz=__popc(__ballot_sync(0xffffffffu,c>0));
{
const int m=nz-min((int)(MOE_WPMIX_K),nz);
if(rank<m)rank=rank<(m+1)/2?2*rank:2*(m-1-rank)+1;
}
}
}
int2*rk=reinterpret_cast<int2*>(tiles);
rk[rank]=make_int2(c,nt);
__syncwarp();
const int2 mine=rk[lane];
int sc=mine.x,st=mine.y;
#pragma unroll
for(int d=1;d<32;d<<=1){
const int a=__shfl_up_sync(0xffffffffu,sc,d),b=__shfl_up_sync(0xffffffffu,st,d);
if(lane>=d){sc+=a;st+=b;}
}
__syncwarp();
rk[lane]=make_int2(sc-mine.x,st-mine.y);
__syncwarp();
const int2 ex=rk[rank];
const int o=ex.x,to=ex.y;
__syncwarp();
ftile[lane]=to;
off[lane]=o;
for(int k=0;k<nt;++k)tiles[to+k]=make_int4(lane,o+k*T,min(T,c-k*T),MOE_E2_KRSV?o+k*T+scal[11]*MAXP:0);
int tot_t=nt,tot_p=c;
for(int s=16;s>0;s>>=1){
tot_t+=__shfl_xor_sync(0xffffffffu,tot_t,s);
tot_p+=__shfl_xor_sync(0xffffffffu,tot_p,s);
}
__syncwarp();
if(lane==0){
const int nspl=KSX>KS2?min(tot_t,(int)ceilf((NT>=8?MOE_SPLW8:MOE_SPLW)*gridDim.x/(NRB2*KS2))):0;
const int tsplit=tot_t-nspl;
scal[0]=tot_t;
scal[1]=NRB1*tot_t;
scal[2]=NRB1*tot_t+NRB2*KS2*tsplit+NRB2*KSX*nspl;
scal[3]=tot_p;
scal[4]=tsplit;
scal[5]=nspl>0?tiles[tsplit].y:tot_p;
if(MOE_E2_KRSV&&!MOE_E2_KRS_NORV&&blockIdx.x==0){
P.ctr[PAR_WORD+2+2*scal[11]]=scal[5];
P.ctr[PAR_WORD+3+2*scal[11]]=tot_p;
}
}
}
if constexpr(MOE_FSTV&&!MOE_FSTDV){if(warp!=8)asm volatile("bar.sync 2, 384;":::"memory");}else
if constexpr(EARLY)consumer_sync();else __syncthreads();
if(tid==0)mbar_arrive(smem_addr(rtd));
}
if(tid==0)MOE_TR(0,11,0);
if(tid==0)FTS(3);
constexpr bool GATHER=NT>=MOE_GATHER_MIN;
#define MOE_XDIR_MW 16
#define MOE_XDIRV (GATHER&&KW==1&&NT==4&&MW<=MOE_XDIR_MW)
#define MOE_XRELV (GATHER&&KW==1&&NT==4)
#define MOE_RT_WRELV (MOE_XRELV&&MW>1)
#define MOE_KREDV (AEPI&&!SSQ&&!SEPIC&&KW==1&&KS2==1&&KSX>KS2&&GATHER&&!GOFF)
#define MOE_KSMC (MOE_KREDV?1:KSM)
constexpr bool GOFF=false;
constexpr bool GCP=GATHER&&!GOFF&&NT>=MOE_GCP_NT;
if(warp<8){
if constexpr(KW==1){
#pragma unroll 1
for(int i0=tid;i0<M*8;i0+=1024){
int ev[4],pv[4];
#pragma unroll
for(int u=0;u<4;++u)ev[u]=i0+256*u<M*8?(int)lid[i0+256*u]:-1;
#pragma unroll
for(int u=0;u<4;++u){
const int t=(i0+256*u)>>3;
pv[u]=0;
if(ev[u]>=0){
const u32 word=bm[ev[u]*MW+(t>>5)];
pv[u]=off[ev[u]]+wpre[ev[u]*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
}
}
#pragma unroll
for(int u=0;u<4;++u)
if(ev[u]>=0)pair_tok[pv[u]]=(u16)((i0+256*u)>>3);
}
}else
for(int i=tid;i<M*8;i+=256){
const int e=lid[i];
if(e>=0){
const int t=i>>3;
const u32 word=bm[e*MW+(t>>5)];
const int p=off[e]+wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
pair_tok[p]=(u16)t;
}
}
consumer_sync();
if(tid==0)MOE_TR(0,12,0);
if(tid==0)FTS(4);
if(tid==0)PRB(1);
if constexpr(GOFF||GCP){
if(tid==0)mbar_arrive(smem_addr(plr));
}else if constexpr(GATHER){
if(MOE_XDIRV&&tid==0)mbar_arrive(smem_addr(plr));
if constexpr(MOE_KREDV){
const int nz=(scal[3]-scal[5])*1024;
const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
float4*yz=reinterpret_cast<float4*>(P.ypart+(size_t)scal[5]*4096);
for(int i=zb+tid;i<ze;i+=256)yz[i]=make_float4(0.f,0.f,0.f,0.f);
}
const int np_all=scal[3];
const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;
const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;
int tile=0;
for(int pg=pb;pg<pe;pg+=4){
uint4 val[4][2];
int tl[4],ri[4];
bool wg[4];
#pragma unroll
for(int r=0;r<4;++r){
const int p=pg+r;
tl[r]=0;ri[r]=0;wg[r]=false;
if(p<pe){
while(tile+1<scal[0]&&tiles[tile+1].y<=p)++tile;
tl[r]=tile;ri[r]=p-tiles[tile].y;
wg[r]=HASWG&&(tiles[tile].z+7)/8>=WGMIN;
const u16*srow=P.x+(size_t)pair_tok[p]*4096;
#pragma unroll
for(int h=0;h<2;++h){
const int ch=tid+256*h;
if(wg[r]){
const int c64=ch>>3,pc=ch&7,lc=pc^(ri[r]&7);
u32 v[4];
#pragma unroll
for(int e2=0;e2<4;++e2){
const int qp=lc*8+e2*2;
const int jj=qp>>4,pp=qp&15;
const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);
v[e2]=__ldg(reinterpret_cast<const unsigned int*>(srow+k));
}
val[r][h]=make_uint4(v[0],v[1],v[2],v[3]);
}else{
val[r][h]=__ldg(reinterpret_cast<const uint4*>(srow)+ch);
}
}
}
}
#pragma unroll
for(int r=0;r<4;++r){
if(pg+r<pe){
#pragma unroll
for(int h=0;h<2;++h){
const int ch=tid+256*h;
if(wg[r]){
const int c64=ch>>3,pc=ch&7;
u16*dtile=P.xs+(size_t)tl[r]*(16/KW)*T*XP/2;
uint4 vv=val[r][h];
*reinterpret_cast<uint4*>(dtile+((size_t)c64*T+ri[r])*64+pc*8)=vv;
}else{
unsigned char*dst=reinterpret_cast<unsigned char*>(P.xs)+((size_t)tl[r]*(16/KW)*T+ri[r])*XP;
const int st=ch/(KST/8),w=ch-st*(KST/8);
uint4 vv=val[r][h];
*reinterpret_cast<uint4*>(dst+(size_t)st*T*XP+w*16)=vv;
}
}
}
}
}
consumer_sync();
if(tid==0)MOE_TR(0,13,0);
if(tid==0)FTS(35);
if(tid==0)PRB(8);
if(!MOE_XRELV&&tid==0)red_release_add(CB+3,1);
}
if(tid==0)mbar_arrive(smem_addr(rdy));
}
int ntiles=0,n1=0,total=0,tsplit=0,psplit=0;
if constexpr(MOE_FSTV&&!MOE_FSTDV){if(warp==8){if(lane==0)mbar_sleep(smem_addr(rtd),0);__syncwarp();if(lane==0)MOE_TR(1,42,0);}}
if(warp<8||!EARLY){ntiles=scal[0];n1=scal[1];total=scal[2];tsplit=scal[4];psplit=scal[5];}
int*head=CB;
int*done2=CB+1;
int*cnt1=CB+8;
int*cnt2=CB+8192;
if(warp>=8){
if constexpr(SUEPPV){
if(warp==8){
static_assert(!SUEPV||(RW==4&&(NT==1||NT==2)),"SU_EP: the bs 2-8 / 9-16 configs (M <= T)");
u32 em=0;
if(lane<M){
const int ev[8]={hv0.x,hv0.y,hv0.z,hv0.w,hv1.x,hv1.y,hv1.z,hv1.w};
#pragma unroll
for(int j=0;j<8;++j){
const int e=ev[j]-P.local_start;
em|=(unsigned)e<32u?1u<<e:0u;
}
}
const u32 act=__reduce_or_sync(0xffffffffu,em);
if(lane==0)FTS(25);
const int sitem=(int)blockIdx.x;
if(sitem<NRB1*__popc(act)){
const int tile=sitem/NRB1,rb=sitem-tile*NRB1;
const u32 own=__ballot_sync(0xffffffffu,((act>>lane)&1u)&&__popc(act&((1u<<lane)-1u))==tile);
const int e=__ffs(own)-1;
const u32 bme=__ballot_sync(0xffffffffu,(em>>e)&1u);
const int n=__popc(bme);
const int p0=(int)__reduce_add_sync(0xffffffffu,(u32)__popc(em&((1u<<e)-1u)));
const int r=((bme>>lane)&1u)?__popc(bme&((1u<<lane)-1u)):-1;
if(lane==0)FTS(26);
const u64 spol_w=policy_evict_first();
const u64 spol_x=policy_evict_last();
const u32 sstage0=smem_addr(stages),sbars0=smem_addr(bars);
constexpr int SUE=(NS<ST1?NS:ST1)<(SU_EPN)?(NS<ST1?NS:ST1):(SU_EPN);
for(int st=0;st<SUE;++st){
const u32 full=sbars0+st*8;
if(lane==0){
int4*fi=reinterpret_cast<int4*>(&info[st]);
fi[0]=make_int4(sitem,1,tile,rb);
fi[1]=make_int4(0,st,st==ST1-1,n);
fi[2]=make_int4(p0,e,0,0);
mbar_arrive_tx(full,WB+SB+n*KST*2);
wblk_g2s(sstage0+st*STAGE,P.wc13+(size_t)e*(512*MOE_LBLK),512,rb,st,full,spol_w);
}
__syncwarp();
if(r>=0)
bulk_g2s(sstage0+st*STAGE+WB+SB+r*XP,P.x+(size_t)lane*4096+st*KW*256,KST*2,full,spol_x);
}
}
__syncwarp();
if(lane==0){mbar_arrive(smem_addr(eis));FTS(29);}
}
}
asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG)";":::"memory");
if(lane==0)FTS(20+warp-8);
{
constexpr int L9B=RW==2?16:(RW==4?(NT==1?1:2):(NT==4?4:8));
if((MOE_LATE9_CFG&L9B)&&warp>=9){const u32 t0=gtimer();while((int)(gtimer()-t0)<(MOE_LATE9)){}}
}
if(warp==8&&lane==0)MOE_TR(1,43,0);
if constexpr(GCP){
if(warp>=9){
constexpr int RPS=XB/8192,CAP=RPS*(NS-1);
static_assert(CAP>=1,"MOE_GCP: no room for a gathered row in the ring's x regions");
const int gt=tid-288;
if(lane==0)mbar_sleep(smem_addr(plr),0);
__syncwarp();
#define WZG(k) do{}while(0)
WZG(0);
const int np_all=scal[3];
const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;
const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;
const int ntl_all=scal[0];
int tile=0;
for(int q0=pb;q0<pe;q0+=CAP){
const int nr=min(CAP,pe-q0);
for(int i=gt;i<nr*512;i+=96){
const int r=i>>9,ch=i&511;
const u32 dst=smem_addr(stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192+ch*16);
const u16*src=P.x+(size_t)pair_tok[q0+r]*4096+ch*8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
}
asm volatile("cp.async.commit_group;":::"memory");
asm volatile("cp.async.wait_group 0;":::"memory");
group_sync(3,96);
if(q0==pb)WZG(1);
for(int r=0;r<nr;++r){
const int p=q0+r;
while(tile+1<ntl_all&&tiles[tile+1].y<=p)++tile;
const int ri=p-tiles[tile].y;
const bool wg=HASWG&&(tiles[tile].z+7)/8>=WGMIN;
const unsigned char*srow=stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192;
for(int ch=gt;ch<512;ch+=96){
if(wg){
const int c64=ch>>3,pc=ch&7,lc=pc^(ri&7);
u32 v[4];
#pragma unroll
for(int e2=0;e2<4;++e2){
const int qp=lc*8+e2*2;
const int jj=qp>>4,pp=qp&15;
const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);
v[e2]=*reinterpret_cast<const u32*>(srow+k*2);
}
u16*dtile=P.xs+(size_t)tile*(16/KW)*T*XP/2;
*reinterpret_cast<uint4*>(dtile+((size_t)c64*T+ri)*64+pc*8)=make_uint4(v[0],v[1],v[2],v[3]);
}else{
unsigned char*dst=reinterpret_cast<unsigned char*>(P.xs)+((size_t)tile*(16/KW)*T+ri)*XP;
const int st=ch/(KST/8),w=ch-st*(KST/8);
uint4 vv=*reinterpret_cast<const uint4*>(srow+ch*16);
*reinterpret_cast<uint4*>(dst+(size_t)st*T*XP+w*16)=vv;
}
}
}
group_sync(3,96);
if(q0==pb)WZG(2);
}
if constexpr(MOE_KREDV&&(((MOE_WZ_KSXR)>>4)&1)){
const int nz=(scal[3]-scal[5])*1024;
const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
float4*yz=reinterpret_cast<float4*>(P.ypart+(size_t)scal[5]*4096);
for(int i=zb+gt;i<ze;i+=96)yz[i]=make_float4(0.f,0.f,0.f,0.f);
group_sync(3,96);
}
asm volatile("fence.proxy.async.shared::cta;":::"memory");
if(gt==0){
PRB(8);red_release_add(CB+3,1);
WZG(3);
}
}
}
if(warp>=10){
{
const int et=tid-320;
int e2yp=0;
auto epi_stores=[&](const StageInfo&f,const float*stg,int t0,int nthr){
constexpr int SP=SEPIC?SEPSP:RB+4;
const int ntl=(f.n+7)>>3;
const int nn=f.n;
if(f.phase==1){
const float gpw=256.f*(W0SEK?64.f:1.f),gsb=gsm[f.e]*(1.f/256.f);
auto swiglu2=[&](int tok,int row)->u32{
float g0=0.f,g1=0.f,u0=0.f,u1=0.f;
constexpr int K2A=(FSWC&&KW==1)?1:0;
#pragma unroll
for(int k2=K2A;k2<KW;++k2){
const float*r=stg+(k2*T+tok)*SP+row;
const float2 gv=*reinterpret_cast<const float2*>(r),uv=*reinterpret_cast<const float2*>(r+8);
g0+=gv.x;g1+=gv.y;u0+=uv.x;u1+=uv.y;
}
if constexpr(FSWC&&KW==1){
const float*rr=stg+tok*SP+row;
const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);
g0=gv.x;g1=gv.y;u0=uv.x;u1=uv.y;
}
return mrl_swiglu2(g0,g1,u0,u1,gpw,gsb);
};
if(HASWG&&ntl>=WGMIN){
u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
const int nr=ZPV?(nn+7)&~7:nn;
const int pc=t0&7,rst=nthr>>3;
int c64l=(t0>>3)/nr,tok=(t0>>3)-((t0>>3)/nr)*nr;
for(;c64l<RB/128;tok+=rst,c64l+=tok>=nr?1:0,tok-=tok>=nr?nr:0){
const int lc=pc^(tok&7);
u32 h[4]={0u,0u,0u,0u};
if(!ZPV||tok<nn){
#pragma unroll
for(int e2=0;e2<4;++e2){
const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);
h[e2]=swiglu2(tok,16*(il>>3)+(il&7));
}
}
const int c64g=(RB/128)*f.rb+c64l;
*reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);
}
}else{
for(int o=t0;o<nn*(RB/16);o+=nthr){
const int tok=o/(RB/16),j8=o-tok*(RB/16);
u32 h[4];
#pragma unroll
for(int q=0;q<4;++q)h[q]=swiglu2(tok,16*j8+2*q);
const int ig=(RB/2)*f.rb+8*j8;
*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+
(((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=make_uint4(h[0],h[1],h[2],h[3]);
}
}
}else{
const float gsc=gsm[32+f.e]*(W0SEK?64.f:1.f);
float*yb=P.ypart+(size_t)f.ks*P.pmax*4096+(size_t)f.p0*4096+f.rb*RB;
if constexpr(SSQ){
const bool full_k=(f.tile>=tsplit?MOE_KSXE:KS2)==1;
const int lim=nn*(RB/4);
for(int o0=0;o0<lim;o0+=nthr){
const int o=o0+t0;
const bool live=o<lim;
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float sq=0.f;
if(live){
float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
for(int k2=1;k2<KW;++k2){
const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
v.x+=w.x;v.y+=w.y;v.z+=w.z;v.w+=w.w;
}
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(full_k){
v=bf_round4(v);
st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
}else{
if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NOEV)
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
::"l"(P.ypart+((size_t)e2yp*MAXP+f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
else
*reinterpret_cast<float4*>(yb+(size_t)tok*4096+4*r4)=v;
}
if(full_k){
const float4 w=NT==2?__ldg(reinterpret_cast<const float4*>(P.nw1+f.rb*RB+4*r4))
:*reinterpret_cast<const float4*>(P.nw1+f.rb*RB+4*r4);
const float a=v.x*w.x,b=v.y*w.y,c=v.z*w.z,d=v.w*w.w;
sq=a*a+b*b+c*c+d*d;
}
}
if(full_k){
#pragma unroll
for(int s2=8;s2>0;s2>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,s2);
if(live&&(lane&15)==0)P.ssq[(size_t)(f.p0+tok)*64+(f.rb*RB+4*r4)/64]=sq;
}
}
}else{
const bool full_k=(f.tile>=tsplit?MOE_KSXE:KS2)==1;
if(full_k){
for(int o=t0;o<nn*(RB/4);o+=nthr){
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
for(int k2=1;k2<KW;++k2){
const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
v.x+=w.x;v.y+=w.y;v.z+=w.z;v.w+=w.w;
}
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
}
}else
for(int o=t0;o<nn*(RB/4);o+=nthr){
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
for(int k2=1;k2<KW;++k2){
const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
v.x+=w.x;v.y+=w.y;v.z+=w.z;v.w+=w.w;
}
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(full_k)st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
else if(MOE_KREDV)
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
::"l"(P.ypart+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
else*reinterpret_cast<float4*>(yb+(size_t)tok*4096+4*r4)=v;
}
}
}
};
if constexpr(SEPIC){
if constexpr(EARLY&&KSX>KS2){
if(lane==0)mbar_sleep(smem_addr(rtd),0);
__syncwarp();
tsplit=scal[4];
}
if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NOEV){
e2yp=scal[11];
const int r0=__ldcg(P.ctr+PAR_WORD+2+2*(1-e2yp)),r1=__ldcg(P.ctr+PAR_WORD+3+2*(1-e2yp));
if(r1>r0){
float4*z=reinterpret_cast<float4*>(P.ypart+((size_t)(1-e2yp)*MAXP+r0)*4096);
const int nz=(r1-r0)*1024;
const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
for(int i=zb+et;i<ze;i+=64)z[i]=make_float4(0.f,0.f,0.f,0.f);
}
}
unsigned char*sepi0=NT==1?stages+NS*STAGE+16384:stages-16384;
for(int qe=0;;++qe){
const int b=qe%SEPN;
const unsigned char*sb=sepi0+b*SEPB;
mbar_sleep_h<MOE_WPS_ESUS>(smem_addr(&aq_full[b]),(qe/SEPN)&1);
const StageInfo f=W0RHK?reinterpret_cast<const StageInfo*>(stages-1024)[qe&3]:*reinterpret_cast<const StageInfo*>(sb+SEPR);
const int j=qe%NSIG;
if(f.item>=0){
epi_stores(f,reinterpret_cast<const float*>(sb),et,64);
__syncwarp();
if(lane==0)mbar_arrive(smem_addr(&aq_full[2+b]));
if(et==0){
mbar_sleep(smem_addr(&sfree[j]),((qe/NSIG)&1)^1);
sinfo[j]=make_int2(f.phase,f.phase==1?f.tile*16+f.rb*RB/512:f.tile);
}
}else if(et==0){
mbar_sleep(smem_addr(&sfree[j]),((qe/NSIG)&1)^1);
sinfo[j]=make_int2(-1,0);
}
__syncwarp();
if(lane==0)mbar_arrive_n(smem_addr(&epi[j]),4);
if(f.item<0)break;
}
if(lane==0)E2C(8+warp-10);
return;
}
int q_sig=0;
u32 tmc_ph=0u;
for(int qe=0;;++qe){
mbar_sleep(smem_addr(&aq_full[qe%NS]),(qe/NS)&1);
const int sl=aq_slot[qe%NS];
const int j=q_sig%NSIG;
if(sl>=0){
const StageInfo f=info[sl];
if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V){
unsigned char*const wbuf=stages+NS*STAGE+(ZPV?1024:0);
constexpr int SP=RB+4;
const float*const stg=reinterpret_cast<const float*>(stages+sl*STAGE+(ITX&&f.n<=16?ITXOFF:0)+(IT2X&&f.n<=8?IT2XOFF:0));
auto wpa_g1=[&](const StageInfo&f,const float*src,int tlo,int thi){
const int nn=f.n,ntl=(nn+7)>>3;
if constexpr(HKMV){
const float gpw=256.f*(ITE?64.f:1.f),gsb=gsm[f.e]*(1.f/256.f);
auto sw2=[&](const float*rr)->u32{
const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);
return mrl_swiglu2(gv.x,gv.y,uv.x,uv.y,gpw,gsb);
};
if(HASWG&&ntl>=WGMIN){
static_assert(RB/128==2,"MOE_HELP_ED: two 64-k chunks per item");
u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
const int nr=ZPV?(nn+7)&~7:nn;
const int th=min(thi,nr);
const int pc=et&7,tk0=tlo+(et>>3);
const int lc=pc^(tk0&7);
const int rb0=16*(lc>>2)+((2*lc)&7);
#pragma unroll 1
for(int c64l=0;c64l<2;++c64l){
const float*s=src+tk0*SP+128*c64l+rb0;
uint4*d=reinterpret_cast<uint4*>(dt+((size_t)((RB/128)*f.rb+c64l)*T+tk0)*64+pc*8);
for(int tok=tk0;tok<th;tok+=8,s+=8*SP,d+=64){
u32 h[4]={0u,0u,0u,0u};
if(!ZPV||tok<nn){
#pragma unroll
for(int e2=0;e2<4;++e2)h[e2]=sw2(s+32*e2);
}
*d=make_uint4(h[0],h[1],h[2],h[3]);
}
}
}else{
static_assert(RB/16==16,"MOE_HELP_ED: 16 groups of 8 intermediates per item row");
const int te=min(thi,nn);
const int j8=et&15,tk0=tlo+(et>>4);
const int ig=(RB/2)*f.rb+8*j8;
const float*s=src+tk0*SP+16*j8;
unsigned char*d=reinterpret_cast<unsigned char*>(P.inter)+(((size_t)f.tile*(16/KW)+ig/KST)*T+tk0)*XP+(ig%KST)*2;
for(int tok=tk0;tok<te;tok+=4,s+=4*SP,d+=4*XP){
u32 h[4];
#pragma unroll
for(int q=0;q<4;++q)h[q]=sw2(s+2*q);
*reinterpret_cast<uint4*>(d)=make_uint4(h[0],h[1],h[2],h[3]);
}
}
return;
}
const float gpw=256.f*(ITE?64.f:1.f),gsb=gsm[f.e]*(1.f/256.f);
auto ld2=[&](int tok,int row)->u32{
const float*rr=src+tok*SP+row;
const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);
return mrl_swiglu2(gv.x,gv.y,uv.x,uv.y,gpw,gsb);
};
if(HASWG&&ntl>=WGMIN){
u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
const int nr=ZPV?(nn+7)&~7:nn;
const int len=min(thi,nr)-tlo;
const int pc=et&7;
for(int o=et;o<len*(RB/16);o+=64){
const int rest=o>>3,c64l=rest>=len?1:0,tok=tlo+rest-(c64l?len:0);
const int lc=pc^(tok&7);
u32 h[4]={0u,0u,0u,0u};
if(!ZPV||tok<nn){
#pragma unroll
for(int e2=0;e2<4;++e2){
const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);
h[e2]=ld2(tok,16*(il>>3)+(il&7));
}
}
const int c64g=(RB/128)*f.rb+c64l;
*reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);
}
}else{
const int te=min(thi,nn);
for(int o=et+tlo*(RB/16);o<te*(RB/16);o+=64){
const int tok=o/(RB/16),j8=o-tok*(RB/16);
u32 h[4];
#pragma unroll
for(int q=0;q<4;++q)h[q]=ld2(tok,16*j8+2*q);
const int ig=(RB/2)*f.rb+8*j8;
*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+
(((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=make_uint4(h[0],h[1],h[2],h[3]);
}
}
};
auto wpa_g2=[&](const StageInfo&f,const float*src,int tlo,int thi){
const float gsc=gsm[32+f.e]*(ITE?64.f:1.f);
const bool full_k=(f.tile>=tsplit?MOE_KSXE:KS2)==1;
float*yb=P.ypart+(size_t)f.ks*P.pmax*4096+(size_t)f.p0*4096+f.rb*RB;
const int te=min(thi,f.n);
if constexpr(HKMV){
static_assert(RB/4==64,"MOE_HELP_ED: one float4 column per epilogue thread");
const float*s=src+tlo*SP+4*et;
if(full_k){
u16*d=P.yh+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et;
for(int tok=tlo;tok<te;++tok,s+=SP,d+=4096){
float4 v=*reinterpret_cast<const float4*>(s);
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
const u32 lo=(u32)f2bf(v.x)|((u32)f2bf(v.y)<<16),hi=(u32)f2bf(v.z)|((u32)f2bf(v.w)<<16);
asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(d),"r"(lo),"r"(hi):"memory");
}
}else{
float*yr=MOE_KREDV?P.ypart+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et:yb+(size_t)tlo*4096+4*et;
for(int tok=tlo;tok<te;++tok,s+=SP,yr+=4096){
float4 v=*reinterpret_cast<const float4*>(s);
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(false){}
else if(MOE_KREDV)
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
::"l"(yr),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
else*reinterpret_cast<float4*>(yr)=v;
}
}
return;
}
if(full_k){
for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*r4);
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
}
}else
for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*r4);
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(false){}
else if(MOE_KREDV)
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
::"l"(P.ypart+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
else*reinterpret_cast<float4*>(yb+(size_t)tok*4096+4*r4)=v;
}
};
int nn=f.n;
const int nb=min(nn,(int)(MOE_F32T));
const u32 bytes=(u32)(nb*(SP*4));
const u32 cb=smem_addr(wbuf+MOE_WPA_BUFB-16);
group_sync(MOE_WPA_EB,64);
constexpr bool itgc=false;
[[maybe_unused]]float*gscr=reinterpret_cast<float*>(const_cast<u32*>(P.w2h))+(size_t)blockIdx.x*(MOE_WPA_GSCR/4);
constexpr int eld=0;
if(et==eld&&!itgc){
mbar_arrive_tx(cb,bytes);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(smem_addr(wbuf)),"r"(smem_addr(stg)),"r"(bytes),"r"(cb):"memory");
if(MOE_TMGV&&nn>nb){
if(TMKB(6)&&nn-nb<=nb){
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
::"l"(gscr),"r"(smem_addr(stg+nb*SP)),"r"((u32)((nn-nb)*(SP*4))):"memory");
}else
for(int t0=nb;t0<nn;t0+=nb){
const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
::"l"(gscr+(size_t)(t0-nb)*SP),"r"(smem_addr(stg+t0*SP)),"r"(cbytes):"memory");
}
asm volatile("cp.async.bulk.commit_group;":::"memory");
asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
}
}
if constexpr(MOE_TMGV){
if(nn>nb)group_sync(MOE_WPA_EB,64);
}else{
if(nn>nb){
if(f.phase==1)wpa_g1(f,stg,nb,1<<20);
else wpa_g2(f,stg,nb,1<<20);
}
}
if(!itgc){
mbar_wait(cb,tmc_ph);
tmc_ph^=1u;
}
MOE_WET(2);
__syncwarp();
if constexpr(NBC)nb_arrive(MOE_WPN_NBID+sl,96);
else if(lane==0)mbar_arrive_n(smem_addr(&bars[NS+sl]),4);
MOE_WET(3);
const float*cpy=reinterpret_cast<const float*>(wbuf);
{
if(f.phase==1)wpa_g1(f,cpy,0,nb);
else wpa_g2(f,cpy,0,nb);
}
if constexpr(MOE_TMGV&&!TMKB(0))
if(nn>nb){
if(et==eld)asm volatile("cp.async.bulk.wait_group 0;":::"memory");
for(int t0=nb;t0<nn;t0+=nb){
const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));
group_sync(MOE_WPA_EB,64);
if(et==eld){
mbar_arrive_tx(cb,cbytes);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(smem_addr(wbuf)),"l"(gscr+(size_t)(t0-nb)*SP),"r"(cbytes),"r"(cb):"memory");
}
MOE_TMGW(cb,tmc_ph);
tmc_ph^=1u;
const float*ck=cpy-(size_t)t0*SP;
if(f.phase==1)wpa_g1(f,ck,t0,t0+nb);
else wpa_g2(f,ck,t0,t0+nb);
}
}
}else
{
epi_stores(f,reinterpret_cast<const float*>(stages+(MOE_XB0V?0:sl)*STAGE),et,64);
MOE_WET(2);
__syncwarp();
if constexpr(NBC)nb_arrive(MOE_WPN_NBID+sl,96);
else if(lane==0)mbar_arrive_n(smem_addr(&bars[NS+sl]),4);
MOE_WET(3);
}
MOE_WET(4);
if(et==0){
mbar_sleep(smem_addr(&sfree[j]),((q_sig/NSIG)&1)^1);
sinfo[j]=make_int2(f.phase,f.phase==1?f.tile*16+f.rb*RB/512:f.tile);
}
}else if(et==0){
mbar_sleep(smem_addr(&sfree[j]),((q_sig/NSIG)&1)^1);
sinfo[j]=make_int2(-1,0);
}
__syncwarp();
if(lane==0)mbar_arrive_n(smem_addr(&epi[j]),4);
++q_sig;
if(sl<0)break;
}
if(et==0)PRB(7);
}
return;
}
if(warp==8){
u64 pol_w=policy_evict_first();
const u64 pol_x=policy_evict_last();
const u32 stage0=smem_addr(stages),bars0=smem_addr(bars);
int it=0;
int item=0;
bool gathered=false,routed=false;
int gtile=-1;
item=(MOE_DEC_W1R?2:1)*blockIdx.x;
int early=0;
if(lane==0)FTS(24);
if(lane==0)MOE_TR(1,44,0);
int nb_le=-1000;
u32 nb_held=0;
if constexpr(EARLY){
if(lane==0)mbar_sleep(smem_addr(rtd),0);
__syncwarp();
if(lane==0)FTS(30);
ntiles=scal[0];n1=scal[1];total=scal[2];tsplit=scal[4];psplit=scal[5];
if constexpr(SUEPV){
constexpr int SUE=(NS<ST1?NS:ST1)<(SU_EPN)?(NS<ST1?NS:ST1):(SU_EPN);
early=item<n1?SUE:0;
}
{
CB=P.ctr+scal[14]*PAR_OFF;
head=CB;done2=CB+1;cnt1=CB+8;cnt2=CB+8192;
}
}
#define MOE_PD 0
auto item_src=[&](int itm,const unsigned char*&w,const unsigned char*&sc,int&nrg,int&rbo,int&kc,int&ns){
int ph2,tl2,ks2,kss2;
decode_item2(itm,ntiles,tsplit,NRB1,NRB2,KS2,KSX,ph2,tl2,rbo,ks2,kss2,tiles);
if(ph2==1){kc=0;ns=ST1;}
else{kc=ks2*(16/kss2);ns=16/(KW*kss2);}
const int e2=tiles[tl2].x;
nrg=ph2==1?512:256;
w=reinterpret_cast<const unsigned char*>(ph2==1?P.w13+(size_t)e2*(8192*512):P.w2+(size_t)e2*(4096*512));
sc=ph2==1?P.s13+(size_t)e2*(8192*256):P.s2+(size_t)e2*(4096*256);
};
auto prefetch_stage=[&](const unsigned char*w,const unsigned char*sc,int nrg,int rbo,int kc0){
for(int pc=lane;pc<KW*2;pc+=32){
const int kw=pc>>1;
const size_t blk=(size_t)(kc0+kw)*nrg+rbo*RGS;
if(pc&1)prefetch_l2(sc+blk*256,RGS*256);
else prefetch_l2(w+blk*2048,RGS*2048);
}
};
if constexpr(WARM){
if(item<total&&early==0){
int ph2,tl2,rb2,ks2,kss2;
decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,MOE_KSXP,ph2,tl2,rb2,ks2,kss2,tiles);
if(lane==0){
int4*fi=reinterpret_cast<int4*>(&info[0]);
fi[0]=make_int4(-2,1,tl2,0);
fi[1]=make_int4(0,0,1,tiles[tl2].z);
fi[2]=make_int4(0,0,0,0);
mbar_arrive(smem_addr(&bars[0]));
}
__syncwarp();
it=1;
}
}
#define MOE_PNEXT 0
int pn_item=-1,pn_pack=0;
for(;;){
if(item>=total){
const int s=it%NS;
const u32 ph=(it/NS)&1;
if constexpr(NBC){
if(it>=NS)nb_sync(MOE_WPN_NBID+s,(LEANC?it-NS==nb_le:(nb_held>>s)&1)?96:288);
}
if(lane==0){
if constexpr(!NBC)mbar_sleep(smem_addr(&bars[NS+s]),ph^1);
info[s].item=-1;
mbar_arrive(smem_addr(&bars[s]));
PRB(6);
}
break;
}
int next;
#define MOE_L2_CLAIM() if(MOE_DEC_W1R&&!(item&1)){next=item+1-2*(int)gridDim.x;}else asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], %3; }"\
:"=r"(next):"r"(lane),"l"(head),"r"(MOE_DEC_W1R?2:1):"memory")
if constexpr(!MOE_L2_CLDV){
if constexpr(MOE_DEC_W1R){MOE_L2_CLAIM();}
else if constexpr(KW==2){
asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
:"=r"(next):"r"(lane),"l"(head):"memory");
}else
asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
:"=r"(next):"r"(lane),"l"(head):"memory");
}
int phase,tile,rb,ks,kss;
int hh=0;
if(MOE_PNEXT&&pn_item==item){
phase=(pn_pack&1)+1;tile=(pn_pack>>1)&1023;rb=(pn_pack>>11)&127;ks=(pn_pack>>18)&63;kss=pn_pack>>24;
}else{
decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,MOE_KSXP,phase,tile,rb,ks,kss,tiles);
}
if constexpr(MOE_KREDV){
if(phase==2&&!gathered){
if(lane==0){
while(ld_acquire(CB+3)<(int)gridDim.x){}
asm volatile("fence.proxy.async.global;":::"memory");
}
__syncwarp();
gathered=true;
}
}
const int nst=phase==1?ST1:(HSPLP&&hh?4:(kss==MOE_KSXP?16/(KW*MOE_KSXP):16/(KW*KS2)));
int ccl=MOE_L2_CLDV&&nst>=MOE_L2_CLMIN?nst-1-(MOE_L2_CLD):0;
if constexpr(MOE_L2_CLDV){if(ccl<=0){MOE_L2_CLAIM();ccl=1<<20;}}
const int4 tl=tiles[tile];
const int e=tl.x,p0=tl.y,n=tl.z;
#if MOE_DEC_W1R
pol_w=(tile+1<(phase==1?ntiles:(kss==KS2?tsplit:ntiles))&&tiles[tile+1].x==e)
?policy_evict_last():policy_evict_first();
#endif
const int nrg_tot=phase==1?512:256;
const bool f16t=F16R&&HASWG&&(F16MSV||(n+7)/8>=WGMIN);
static_assert(SRG==(MOE_S8V?256:192)&&!HSPLP,"single layout: S6O (MOE_S8: 8-bit) scales, whole 128 / 256-row blocks");
const unsigned char*wsrc=phase==1?P.wc13+(size_t)e*(512*MOE_LBLK):P.wc2+(size_t)e*(256*MOE_LBLK);
const unsigned char*ssrc=wsrc;
const int kc_item=phase==1?0:ks*(kss==MOE_KSXP?16/MOE_KSXP:16/KS2);
const u16*xrow0=nullptr;
const u16*xrow1=nullptr;
bool nx_known=false;
const unsigned char*nw=nullptr;
const unsigned char*nsc=nullptr;
int nnrg=0,nrbo=0,nkc=0,nns=0;
u32 rmask=0;
const int pkw=lane>>1;
const bool pscl=lane&1;
const int crg=HSPLP&&hh?RGS/2:RGS,ckw=HSPLP&&hh?4:KW,crb=rb*RGS+(HSPLP&&hh?(hh-1)*(RGS/2):0);
const unsigned char*csrc=pscl?ssrc+ls_off((size_t)(kc_item+pkw)*nrg_tot+crb)
:wsrc+lw_off((size_t)(kc_item+pkw)*nrg_tot+crb);
typename wpn_cond<LEANC,u32,size_t>::type cstep=(typename wpn_cond<LEANC,u32,size_t>::type)ckw*(nrg_tot>>4)*MOE_LBLK;
u32 cdst=pscl?WB+pkw*crg*SRG:pkw*crg*2048;
u32 cbytes=pscl?crg*SRG:crg*2048;
#undef LX0
#define LX0 (WSC?1:2)
u32 ltx=0;
int lnl=0;
u32 lrdy=0;
if constexpr(LEANC){
const bool wgl=HASWG&&(n+7)/8>=WGMIN;
lnl=LX0+(wgl?4:1);
ltx=WB+SB+(wgl?4*((n+7)&~7)*128:n*XP);
if(LEAN3C){
}else if(lane>=LX0){
const int c=(lane-LX0)&3;
const unsigned char*xb=reinterpret_cast<const unsigned char*>(phase==2?P.inter:P.xs)+(size_t)tile*(16/KW)*T*XP;
if(wgl){
csrc=xb+((size_t)(kc_item*4+c)*T)*128;
cstep=KW*4*T*128;cdst=WB+SB+c*T*128;cbytes=((n+7)&~7)*128;
}else{
csrc=xb+(size_t)(kc_item/KW)*T*XP;
cstep=T*XP;cdst=WB+SB;cbytes=n*XP;
}
}else if constexpr(WSC){
const int nrx=phase==1?32:16;
csrc=(phase==1?P.wc13:P.wc2)+((size_t)(e*16+kc_item)*nrx+rb)*(WB+SB);
cstep=KW*nrx*(WB+SB);cdst=0;cbytes=WB+SB;
}
}
const bool xdir=MOE_XDIRV&&item==(int)blockIdx.x&&phase==1&&!(HASWG&&(n+7)/8>=WGMIN);
if(xdir){
if(lane==0)mbar_sleep(smem_addr(plr),0);
__syncwarp();
if(lane<n)xrow0=P.x+(size_t)pair_tok[p0+lane]*4096;
}
if constexpr(LEANC)lrdy=phase==1&&gathered&&!xdir?0xffffffffu:0u;
int st_first=0;
if(MOE_FSTV&&MOE_XDIRV&&item==(int)blockIdx.x&&phase==1){
if(xdir){st_first=NS;it+=NS;csrc+=NS*cstep;}
}
for(int st=st_first;st<nst;++st,++it){
if constexpr(MOE_L2_CLDV){if(st>=ccl){MOE_L2_CLAIM();ccl=1<<20;}}
u32 nb_was=0;
if constexpr(NBC&&LEANC){
static_assert(!LEANC||(ST1>=NS&&16/(KW*MOE_KSXP)>=NS&&16/(KW*KS2)>=NS),"LEAN: items of >= NS stages");
nb_was=it-NS==nb_le;
if(st==nst-1)nb_le=it;
}else
if constexpr(NBC){
const int sh=it%NS;
nb_was=(nb_held>>sh)&1;
nb_held=(nb_held&~(1u<<sh))|((st==nst-1?1u:0u)<<sh);
}
if(it<early){
if constexpr(GATHER){
if(!gathered){
if(lane==0){
while(ld_acquire(CB+3)<(int)gridDim.x){}
asm volatile("fence.proxy.async.global;":::"memory");
}
__syncwarp();
gathered=true;
}
const int se=it%NS;
const u32 fulle=bars0+se*8,sbe=stage0+se*STAGE;
const unsigned char*xre=reinterpret_cast<const unsigned char*>(P.xs)+(size_t)tile*(16/KW)*T*XP;
if(HASWG&&(n+7)/8>=WGMIN){
if(lane<4)
bulk_g2s(sbe+WB+SB+lane*T*128,xre+((size_t)(st*KW*4+lane)*T)*128,((n+7)&~7)*128,fulle,pol_x);
}else if(lane==0){
bulk_g2s(sbe+WB+SB,xre+(size_t)st*T*XP,n*XP,fulle,pol_x);
}
}
csrc+=cstep;
continue;
}
if(MOE_PNEXT&&st==nst/2){
const int nxt=(MOE_DEC_W1R?2:1)*(int)gridDim.x+__shfl_sync(0xffffffffu,next,0);
pn_item=nxt;
if(nxt<total){
int p2,t2,r2,k2,q2;
{
decode_item2(nxt,ntiles,tsplit,NRB1,NRB2,KS2,KSX,p2,t2,r2,k2,q2,tiles);
}
pn_pack=(p2-1)|(t2<<1)|(r2<<11)|(k2<<18)|(q2<<24);
}
}
const int s=it%NS;
const u32 ph=(it/NS)&1;
unsigned char*sbase=stages+s*STAGE;
const u32 full=bars0+s*8;
const int kc0=kc_item+st*(HSPLP&&hh?4:KW);
if constexpr(LEAN3C){
const u32 lrest3=((1u<<(nst-st))-1u)<<kc0;
if((lrdy&lrest3)==lrest3){
const bool wgl=HASWG&&(n+7)/8>=WGMIN;
const int nrx=phase==1?32:16;
const unsigned char*wq=(phase==1?P.wc13:P.wc2)+((size_t)(e*16+kc0)*nrx+rb)*(WB+SB);
const u32 wqs=KW*nrx*(WB+SB);
const unsigned char*xbq=reinterpret_cast<const unsigned char*>(phase==2?P.inter:P.xs)+(size_t)tile*(16/KW)*T*XP;
const unsigned char*xq=wgl?xbq+((size_t)(kc0*4)*T)*128:xbq+(size_t)(kc0/KW)*T*XP;
const u32 xqs=wgl?KW*4*T*128:T*XP;
const u32 xqb=wgl?((n+7)&~7)*128:n*XP;
const u32 ltx3=WB+SB+(wgl?4*xqb:xqb);
int sl=s,stl=st;
u32 fl=full;
u32 ph3=ph;
for(;;){
const int l4e=MOE_L2_CLDV&&ccl<nst-1?ccl:nst-1;
if((MOE_WPN_L4V||NT>=8)&&stl>=NS&&stl<l4e){
for(;;){
asm volatile("bar.sync %0, 288;"::"r"(MOE_WPN_NBID+sl):"memory");
if(elect_one()){
mbar_arrive_tx(fl,ltx3);
const u32 sd=stage0+sl*STAGE;
bulk_g2s(sd,wq,WB+SB,fl,pol_w);
if(wgl){
#pragma unroll
for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);
}else{
bulk_g2s(sd+WB+SB,xq,xqb,fl,pol_x);
}
}
__syncwarp();
wq+=wqs;xq+=xqs;
++it;++stl;
if(++sl==NS)sl=0;
fl=bars0+sl*8;
if(stl==l4e)break;
}
nb_was=0;
nb_le=it;
}
if constexpr(MOE_L2_CLDV){if(stl>=ccl){MOE_L2_CLAIM();ccl=1<<20;}}
if constexpr(NBC){if(it>=NS)nb_sync(MOE_WPN_NBID+sl,nb_was?96:288);}
else{if(lane==0)mbar_sleep(bars0+(NS+sl)*8,ph3^1);__syncwarp();}
if(elect_one()){
if(stl==0||stl==nst-1){
int4*fi=reinterpret_cast<int4*>(&info[sl]);
fi[0]=make_int4(item,phase,tile,rb);
fi[1]=make_int4(ks,stl,stl==nst-1,n);
fi[2]=make_int4(p0,e,hh,0);
}
mbar_arrive_tx(fl,ltx3);
const u32 sd=stage0+sl*STAGE;
bulk_g2s(sd,wq,WB+SB,fl,pol_w);
if(wgl){
#pragma unroll
for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);
}else{
bulk_g2s(sd+WB+SB,xq,xqb,fl,pol_x);
}
}
__syncwarp();
wq+=wqs;xq+=xqs;
++it;
if(++stl==nst)break;
if(++sl==NS){sl=0;ph3^=1;}
fl=bars0+sl*8;
nb_was=it-NS==nb_le;
if(stl==nst-1)nb_le=it;
}
st=nst-1;--it;
continue;
}
}else if constexpr(LEANC){
if((lrdy>>kc0)&1){
if constexpr(NBC){
if(it>=NS)nb_sync(MOE_WPN_NBID+s,nb_was?96:288);
}
if(lane==0){
if constexpr(!NBC)mbar_sleep(smem_addr(&bars[NS+s]),ph^1);
if(st==0||st==nst-1){
int4*fi=reinterpret_cast<int4*>(&info[s]);
fi[0]=make_int4(item,phase,tile,rb);
fi[1]=make_int4(ks,st,st==nst-1,n);
fi[2]=make_int4(p0,e,hh,0);
}
mbar_arrive_tx(full,ltx);
}
__syncwarp();
if(lane<LX0)bulk_g2s(stage0+s*STAGE+cdst,csrc,cbytes,full,pol_w);
else if(lane<lnl)bulk_g2s(stage0+s*STAGE+cdst,csrc,cbytes,full,pol_x);
csrc+=cstep;
continue;
}
}
if constexpr(NBC){
if(it>=NS)nb_sync(MOE_WPN_NBID+s,nb_was?96:288);
}
if(lane==0){
if constexpr(!NBC)mbar_sleep(smem_addr(&bars[NS+s]),ph^1);
if(MOE_RT_WRELV&&it==0)mbar_sleep(smem_addr(eis),0);
{
int4*fi=reinterpret_cast<int4*>(&info[s]);
fi[0]=make_int4(item,phase,tile,rb);
fi[1]=make_int4(ks,st,st==nst-1,n);
fi[2]=make_int4(p0,e,hh,0);
}
const bool wgt=HASWG&&(n+7)/8>=WGMIN;
mbar_arrive_tx(full,WB+SB+(wgt?4*((n+7)&~7)*128:(phase==2||(GATHER&&!xdir)?n*XP*(HSPLP&&hh?2:1):n*KST*2)));
}
__syncwarp();
if constexpr(WSC){
static_assert(!WSC||(WB==32768&&(SB==4096||SB==3072)&&RGS==16),"combined stage blocks: 16 row groups, one k chunk");
if(lane==0)
bulk_g2s(stage0+s*STAGE,(phase==1?(F16R&&(F16MSV||(n+7)/8>=WGMIN)?P.wc13h:P.wc13)+((size_t)(e*16+kc0)*32+rb)*(WB+SB)
:(F16R&&(F16MSV||(n+7)/8>=WGMIN)?P.wc2h:P.wc2)+((size_t)(e*16+kc0)*16+rb)*(WB+SB)),WB+SB,full,pol_w);
if constexpr(LEANC)csrc+=cstep;
}else{
if constexpr(WBLKC){
if(lane==0)
wblk_g2s(stage0+s*STAGE,phase==1?P.wc13+(size_t)e*(512*MOE_LBLK):P.wc2+(size_t)e*(256*MOE_LBLK),nrg_tot,rb,kc0/KW,full,pol_w);
}else
if(lane<ckw*2)bulk_g2s(stage0+s*STAGE+cdst,csrc,cbytes,full,pol_w);
csrc+=cstep;
}
if(phase==2){
u32 need=((1u<<(HSPLP&&hh?4:KW))-1u)<<kc0;
if((rmask&need)!=need){
const bool ok=lane<16&&ld_acquire(&cnt1[tile*16+lane])>=MOE_WP32_DEPN;
rmask=__ballot_sync(0xffffffffu,ok);
if constexpr(LEANC)lrdy=rmask;
if(lane==0)asm volatile("fence.proxy.async.global;":::"memory");
}
if(lane==0&&(rmask&need)!=need){
MOE_TR(1,6,item);
for(int kw=0;kw<(HSPLP&&hh?4:KW);++kw)
while(ld_acquire(&cnt1[tile*16+kc0+kw])<MOE_WP32_DEPN){}
MOE_TR(1,7,item);
asm volatile("fence.proxy.async.global;":::"memory");
}
__syncwarp();
}
if(xdir){
if(xrow0)bulk_g2s(smem_addr(sbase+WB+SB+lane*XP),xrow0+kc0*256,KST*2,full,pol_x);
}else
if(phase==2||GATHER){
bool xdef=false;
if(phase==1&&!gathered){
if(lane==0){
MOE_TR(1,25,item);
while(ld_acquire(CB+3)<(int)gridDim.x){}
asm volatile("fence.proxy.async.global;":::"memory");
PRB(9);
MOE_TR(1,26,item);
}
__syncwarp();
gathered=true;
if constexpr(LEANC)lrdy=0xffffffffu;
}
const unsigned char*xreg=reinterpret_cast<const unsigned char*>(phase==2?P.inter:P.xs)+
(size_t)tile*(16/KW)*T*XP;
if(xdef){
}else if(HASWG&&(n+7)/8>=WGMIN){
if(lane<4)
bulk_g2s(smem_addr(sbase+WB+SB+lane*T*128),xreg+((size_t)(kc0*4+lane)*T)*128,
((n+7)&~7)*128,full,pol_x);
}else if(HSPLP&&hh){
if(lane<2)bulk_g2s(smem_addr(sbase+WB+SB+lane*T*XP),xreg+(size_t)(kc0/KW+lane)*T*XP,n*XP,full,pol_x);
}else if(lane==0){
bulk_g2s(smem_addr(sbase+WB+SB),xreg+(size_t)(kc0/KW)*T*XP,n*XP,full,pol_x);
}
}else{
if(st==0||(early>0&&it==early)){
if(!routed){
if(lane==0)mbar_sleep(smem_addr(rdy),0);
__syncwarp();
routed=true;
}
if(lane<n)xrow0=P.x+(size_t)pair_tok[p0+lane]*4096;
if(lane+32<n)xrow1=P.x+(size_t)pair_tok[p0+lane+32]*4096;
}
if(xrow0)bulk_g2s(smem_addr(sbase+WB+SB+lane*XP),xrow0+kc0*256,KST*2,full,pol_x);
if(xrow1)bulk_g2s(smem_addr(sbase+WB+SB+(lane+32)*XP),xrow1+kc0*256,KST*2,full,pol_x);
}
}
if constexpr(MOE_L2_CLDV){if(ccl<(1<<20))MOE_L2_CLAIM();}
item=MOE_PNEXT?pn_item:(MOE_DEC_W1R?2:1)*(int)gridDim.x+__shfl_sync(0xffffffffu,next,0);
}
return;
}
if(warp==9){
if constexpr(EARLY&&PARV){
if(lane==0)mbar_sleep(smem_addr(rtd),0);
__syncwarp();
CB=P.ctr+scal[14]*PAR_OFF;
done2=CB+1;cnt1=CB+8;cnt2=CB+8192;
}
if constexpr(MOE_XRELV){
if(lane==0){mbar_sleep(smem_addr(rdy),0);red_release_add(CB+3,1);
if(MOE_RT_WRELV)mbar_arrive(smem_addr(eis));
FTS(36);
}
}
if constexpr(FT_PARV){
if(lane==0){if(atomicAdd(CB+6,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD,1-scal[14]);FTS(34);}
if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NORV){
if(lane==1){if(atomicAdd(CB+7,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD+1,1-scal[11]);}
}
}
if(lane==0){
for(int q=0;;++q){
const int j=q%NSIG;
mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]),(q/NSIG)&1);
const int2 si=sinfo[j];
mbar_arrive(smem_addr(&sfree[j]));
if(si.x<0)break;
red_release_add(si.x==1?&cnt1[si.y]:(TILEDONE?&cnt2[si.y]:done2),HSPLW&&TILEDONE&&si.x>=2?(si.x==3?1:2):1);
}
E2C(10);
}
return;
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG)";":::"memory");
if(tid==0)FTS(5);
if(tid==0)MOE_TR(0,15,0);
if constexpr(EARLY)mbar_wait(smem_addr(eis),0);
if(tid==0)FTS(6);
const int kw=warp%KW,rw=warp/KW;
int q_item=0,q_epi=0;
int q_em=0;
auto post_signal=[&](int phase,int tile,int rb){
const int j=q_item%NSIG;
if(warp==0&&lane==0){
mbar_wait(smem_addr(&sfree[j]),((q_item/NSIG)&1)^1);
sinfo[j]=make_int2(phase,phase==1?tile*16+rb*RB/512:tile);
}
__syncwarp();
if(lane==0)mbar_arrive(smem_addr(&epi[j]));
++q_item;
};
const int g=lane>>2,tig=lane&3;
#define MOE_WOFF ((kw*RGS+rw*2)*2048+lane*16)
#define MOE_SOFF (WB+(kw*RGS+rw*2)*SRG+lane*(S6&&!MOE_S8V?12:8))
#define MOE_XOFF (WB+SB+g*XP+kw*512+tig*32)
#define MOE_S5BR(K)
#define MOE_S5DS(K)
#define MOE_S5WG(K)
float acc[2][NT][4],acc2[2][NT][4];
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}
u32 hacc[2][NT][2];
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b){hacc[a][b][0]=0u;hacc[a][b][1]=0u;}
constexpr bool NW1G=SSQ&&NT==2&&KW==2&&2*RPAD>=16384&&!SEPIC;
if constexpr((SSQ&&NT==1)||NW1G){
float4*nw1s4=reinterpret_cast<float4*>(NW1G?stages-16384:stages+NS*STAGE);
for(int i=tid;i<1024;i+=256)nw1s4[i]=reinterpret_cast<const float4*>(P.nw1)[i];
}
if(tid==0)FTS(7);
int it=0;
bool w0eb=false;
typename wpn_cond<((MOE_W0_HPK)&4)!=0,u32,bool>::type w0hp=0;
#define MOE_WTR0(st)
#define MOE_WTR1(st)
#define ILK (ITX&&!MOE_XB0V&&NBC&&!F16V&&!CDZK&&!W0CSK&&!W0QMK&&!SEPIC&&((((MOE_IL_M)>>(MW/8))&1)!=0))
#define ILB(b) ((((MOE_IL_K)>>(b))&1)!=0)
if constexpr(ILK){
static_assert(!ILK||(KW==1&&NT==8&&AEPI&&HASWG&&WGMIN==3&&!WGSPL&&MOE_WPA_BUFB>0&&ITE),"IL: the (8,8,1) MW 4 / 8 kernels");
#define IL_WOFF MOE_WOFF
#define IL_SOFF MOE_SOFF
#define IL_XOFF MOE_XOFF
int s=0,qm=0;
u32 ph=0;
StageInfo f;
constexpr u32 il_t=0;
mbar_wait(smem_addr(&bars[0]),0);
f=info[0];
int nst=(WARM&&f.item==-2)?1:(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)));
#define IL_STAGES(K) \
DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr;\
if constexpr((K)<100)ds_czero(ds_cr);\
for(int st=0;st<nst;++st){\
if(st>0){\
nb_arrive(MOE_WPN_NBID+s,288);\
if(++s==NS){s=0;ph^=1;}\
mbar_wait(smem_addr(&bars[s]),ph);\
}\
const unsigned char*sbase=stages+s*STAGE;\
const unsigned char*wbase=sbase+IL_WOFF;\
const unsigned char*sclb=sbase+IL_SOFF;\
if constexpr((K)>=100)stage_compute_wg<NT,(K)-100,S6,WGSPL>(acc,wbase,sclb,smem_addr(sbase+WB+SB),T);\
else stage_ds_c<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,wbase,sclb,sbase+IL_XOFF,XP,ds_cr);\
__syncwarp();\
}\
if constexpr((K)<100)ds_flush<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,ds_cr);
#define IL_ZERO(KN) \
_Pragma("unroll")for(int a=0;a<2;++a)\
_Pragma("unroll")for(int b=0;b<(ILB(10)?(KN):NT);++b)\
_Pragma("unroll")for(int c=0;c<4;++c)acc[a][b][c]=0.f;
#define IL_END(KN) \
{\
constexpr int SP=RB+4;\
float*stg=reinterpret_cast<float*>(stages+s*STAGE+((KN)<=2?ITXOFF:0))+(ILB(13)?il_t:0);\
if constexpr((KN)>2)consumer_sync();\
_Pragma("unroll")for(int b=0;b<(KN);++b)\
_Pragma("unroll")for(int a=0;a<2;++a)\
_Pragma("unroll")for(int c=0;c<4;++c)\
stg[ILB(13)?(b*8+(c&1))*SP+16*a+8*(c>>1):(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];\
asm volatile("fence.proxy.async.shared::cta;":::"memory");\
__syncwarp();\
if(warp==0&&lane==0)aq_slot[qm]=s;\
if(lane==0)mbar_arrive(w0_sa<ILB(9)>(&aq_full[qm]));\
if constexpr(ILB(1))qm=qm==NS-1?0:qm+1;\
else{if(++qm==NS)qm=0;}\
}
#define IL_NST() (f.phase==1?ST1:(f.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)))
#define IL_SAME(KN) (ILB(6)?(f.item>=0&&(unsigned)(f.n-8*((KN)-1)-1)<8u):(f.item>=0&&((f.n+7)>>3)==(KN)))
#define IL_NEXT() \
if(++s==NS){s=0;ph^=1;}\
mbar_wait(smem_addr(&bars[s]),ph);\
f=info[s];
#define IL_PATH(K) \
{\
constexpr int KN=(K)>=100?(K)-100:(K);\
constexpr bool LOOP=!((K)>=100&&ILB(3))&&!ILB(11);\
if constexpr(ILB(2)){IL_ZERO(KN)}\
bool wm=warm;\
for(;;){\
IL_STAGES(K)\
if(wm){\
_Pragma("unroll")for(int a=0;a<2;++a)\
_Pragma("unroll")for(int b=0;b<NT;++b)\
_Pragma("unroll")for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}\
__syncwarp();\
IL_NEXT()\
}else if constexpr(ILB(12)){\
int sn=s+1;\
u32 phn=ph;\
if(sn==NS){sn=0;phn^=1;}\
StageInfo fn;\
bool rd=true;\
if constexpr(ILB(14))rd=mbar_test(smem_addr(&bars[sn]),phn);\
else mbar_wait(smem_addr(&bars[sn]),phn);\
if(rd)fn=info[sn];\
IL_END(KN)\
IL_ZERO(KN)\
if constexpr(ILB(14)){if(!rd){mbar_wait(smem_addr(&bars[sn]),phn);fn=info[sn];}}\
s=sn;ph=phn;f=fn;\
}else{\
IL_END(KN)\
if constexpr(ILB(8)){IL_NEXT()IL_ZERO(KN)}else{IL_ZERO(KN)IL_NEXT()}\
}\
wm=false;\
if constexpr(!LOOP)break;\
else{\
if constexpr(ILB(7)||ILB(15))nst=IL_NST();\
if constexpr(ILB(16)){if(f.item<0)goto il_end;}\
const bool stay=IL_SAME(KN);\
if(ILB(4)?!__builtin_expect(stay,1):!stay)break;\
if constexpr(!ILB(7)&&!ILB(15))nst=IL_NST();\
}\
}\
}
for(;;){
const bool warm=WARM&&f.item==-2;
if(!ILB(16)&&f.item<0&&!warm){
__syncwarp();
if(warp==0&&lane==0)aq_slot[qm]=-1;
if(lane==0)mbar_arrive(smem_addr(&aq_full[qm]));
break;
}
if(warm)nb_arrive(MOE_WPN_NBID+s,288);
const int ntl=(f.n+7)>>3;
if(ntl>=WGMIN){
switch(ntl){
case 3:IL_PATH(103)break;
case 4:IL_PATH(104)break;
case 5:IL_PATH(105)break;
case 6:IL_PATH(106)break;
case 7:IL_PATH(107)break;
default:IL_PATH(108)break;
}
}else{
switch(ntl){
case 1:IL_PATH(1)break;
default:IL_PATH(2)break;
}
}
}
il_end:
#undef IL_STAGES
#undef IL_ZERO
#undef IL_END
#undef IL_NST
#undef IL_SAME
#undef IL_NEXT
#undef IL_PATH
#undef IL_WOFF
#undef IL_SOFF
#undef IL_XOFF
}else
for(;;){
int s,ntl;
u32 ph;
StageInfo f;
{
s=it%NS;
ph=(it/NS)&1;
{
if(!(W0HPK&&w0hp))mbar_wait(w0_sa<W0SA(2)>(&bars[s]),ph);
}
W0TS(5,q_epi);
f=info[s];
const bool warm=WARM&&f.item==-2;
if(f.item<0&&!warm){
if constexpr(SEPIC){
const int b=q_epi%SEPN;
unsigned char*sb=(NT==1?stages+NS*STAGE+16384:stages-16384)+b*SEPB;
mbar_wait(smem_addr(&aq_full[2+b]),((q_epi/SEPN)&1)^1);
if(warp==0&&lane==0)(W0RHK?reinterpret_cast<StageInfo*>(stages-1024)+(q_epi&3):reinterpret_cast<StageInfo*>(sb+SEPR))->item=-1;
__syncwarp();
if(lane==0)mbar_arrive(smem_addr(&aq_full[b]));
}else
if constexpr(AEPI){
__syncwarp();
if(warp==0&&lane==0)aq_slot[q_epi%NS]=-1;
if(lane==0)mbar_arrive(smem_addr(&aq_full[q_epi%NS]));
}else{
post_signal(-1,0,0);
}
break;
}
if constexpr(NBC){if(warm)nb_arrive(MOE_WPN_NBID+s,288);}
else if(warm&&lane==0)mbar_arrive(smem_addr(&bars[NS+s]));
ntl=(f.n+7)>>3;
const bool zpl=ZPV&&g>=f.n-8*(ntl-1);
if(tid==0)MOE_TR(0,1,MOE_TRI(f.item));
const int nst=warm?1:(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)));
#define MOE_T(x)
#define MOE_WGXV false
#define MOE_BOT1V false
#define MOE_WGSNV true
#define MOE_WGSN_M 0x8888
#define MOE_WGSN_PRE 0
#define MOE_RUN_ITEM_WGS(K) \
{\
const unsigned char*sbase=stages+s*STAGE;\
uint4 qw[2][4];\
uint2 sv0=make_uint2(0u,0u),sv1=make_uint2(0u,0u);\
u32 s6w0=0,s6w1=0,s6w2=0;\
u32 R6[8];\
u32 A[16][2][4];\
wg_load<S6>(qw,sv0,sv1,s6w0,s6w1,s6w2,sbase+MOE_WOFF,sbase+MOE_SOFF);\
wgs_r6<S6>(R6,sv0,sv1,s6w0,s6w1,s6w2);\
wgs_dec<(K)-100,S6,0,MOE_WGSN_PRE>(A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2);\
for(int st=0;st<nst;++st){\
MOE_T(const u32 tc0=ctimer();if(st==0)c_istart+=tc0-tis;u32 twn=0;)\
wgs_body<NT,(K)-100,S6,MOE_WGSN_M,MOE_WGSN_PRE>(acc,A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2,smem_addr(sbase+WB+SB),T);\
if(st+1<nst){\
const int sp=s;\
if(++s==NS){s=0;ph^=1;}\
MOE_T(const u32 tw1=ctimer();)\
mbar_wait(smem_addr(&bars[s]),ph);\
MOE_T(twn=ctimer()-tw1;c_wait+=twn;)\
sbase=stages+s*STAGE;\
wg_load<S6>(qw,sv0,sv1,s6w0,s6w1,s6w2,sbase+MOE_WOFF,sbase+MOE_SOFF);\
wgs_r6<S6>(R6,sv0,sv1,s6w0,s6w1,s6w2);\
wgs_dec<(K)-100,S6,0,MOE_WGSN_PRE>(A,qw,R6,sv0,sv1,s6w0,s6w1,s6w2);\
wg_wait<0>();\
__syncwarp();\
if constexpr(NBC)nb_arrive(MOE_WPN_NBID+sp,288);\
else if(lane==0)mbar_arrive(smem_addr(&bars[NS+sp]));\
}else{\
wg_wait<0>();\
__syncwarp();\
}\
pin_acc<NT>(acc);\
MOE_T(c_comp+=ctimer()-tc0-twn;c_stages+=1;if(lane==0)wcomp+=ctimer()-tc0-twn;if(st==0)c_first+=ctimer()-tc0-twn;)\
}\
}
#define MOE_DSKV(K) ((K)<100&&ds_code(RW,KW,NT,(K),MW)!=0&&S6&&MOE_S6OV&&!ZPV&&!MOE_XB0V&&!F16MSV)
#define MOE_RUN_ITEM(K) \
if constexpr(CDZK&&!((MOE_CGS_DZF)&(8|64)))cdz_zero<((K)>=100?(K)-100:(K)),NT>(acc);\
if constexpr(NT==1||((K)==1&&MOE_BOT1V)){MOE_RUN_ITEM_BOT(K)}\
else if constexpr((K)>=100&&MOE_WGSNV&&HASWG&&MW>=MOE_WGS_MW&&NT<=MOE_WGSN_NT&&!F16V&&!MOE_NOC&&!MOE_XB0V){MOE_RUN_ITEM_WGS(K)}\
else if constexpr((K)>=100&&MOE_WGXV&&!MOE_NOC&&!MOE_XB0V){\
item_compute_wg<NT,(K)-100,S6,NS,STAGE,WB+SB>(acc,stages,bars,s,ph,nst,MOE_WOFF,MOE_SOFF,T,lane);\
}else if constexpr((K)>=100&&F16V&&WGPU>1&&!S6&&!MOE_NOC&&!MOE_XB0V){\
if(nst%WGPU==0){\
item_compute_wgh<NT,(K)-100,WGPU,NS,STAGE,WB+SB>(hacc,stages,bars,s,ph,nst,MOE_WOFF,MOE_SOFF,T,lane);\
}else{MOE_RUN_ITEM_TOP(K)}\
}else{MOE_RUN_ITEM_TOP(K)}
#define MOE_RUN_ITEM_BOT(K) \
DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr;\
static_assert(!(MOE_DSKV(K)&&ds_def(ds_code(RW,KW,NT,(K),MW))!=0),"MOE_DS DEF: not with MOE_BOT1");\
for(int st=0;;){\
MOE_T(const u32 tc0=ctimer();)\
MOE_WTR0(st)\
const unsigned char*sbase=stages+s*STAGE;\
const unsigned char*wbase=sbase+MOE_WOFF;\
const unsigned char*sclb=sbase+MOE_SOFF;\
if constexpr(MOE_NOC){\
}else if constexpr((K)>=100){\
if constexpr(HASWG&&F16V)stage_compute_wgh<NT,(K)-100,S6>(hacc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);\
MOE_S5WG(K)\
else if constexpr(HASWG)stage_compute_wg<NT,(K)-100,S6,WGSPL>(acc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);\
}else{\
if constexpr(F16MSV)stage_compute_h<NT,(K),S6,ZPV&&!MOE_XB0V>(hacc,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);\
MOE_S5DS(K)\
else if constexpr(MOE_DSKV(K))stage_ds_c<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,wbase,sclb,sbase+MOE_XOFF,XP,ds_cr);\
MOE_S5BR(K)\
else stage_compute<NT,(K),S6,ZPV&&!MOE_XB0V>(acc,acc2,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);\
}\
__syncwarp();\
MOE_WTR1(st)\
MOE_T(c_comp+=ctimer()-tc0;c_stages+=1;if(lane==0)wcomp+=ctimer()-tc0;)\
if(++st==nst)break;\
if constexpr(NBC)nb_arrive(MOE_WPN_NBID+s,288);\
else if(lane==0)mbar_arrive(smem_addr(&bars[NS+s]));\
if(++s==NS){s=0;ph^=1;}\
MOE_T(tw0=ctimer();)\
mbar_wait(smem_addr(&bars[s]),ph);\
MOE_T(c_wait+=ctimer()-tw0;)\
}
#define MOE_RUN_ITEM_TOP(K) \
DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr;\
if constexpr(MOE_DSKV(K)&&ds_def(ds_code(RW,KW,NT,(K),MW))!=0)ds_czero(ds_cr);\
for(int st=0;st<nst;++st){\
if(st>0){\
MOE_T(const u32 tr0=ctimer();)\
if constexpr(NBC)nb_arrive(MOE_WPN_NBID+s,288);\
else if(lane==0)mbar_arrive(smem_addr(&bars[NS+s]));\
if(++s==NS){s=0;ph^=1;}\
MOE_T(tw0=ctimer();c_rel+=tw0-tr0;)\
mbar_wait(smem_addr(&bars[s]),ph);\
MOE_T(c_wait+=ctimer()-tw0;)\
}\
MOE_T(const u32 tc0=ctimer();if(st==0)c_istart+=tc0-tis;)\
MOE_WTR0(st)\
const unsigned char*sbase=stages+s*STAGE;\
const unsigned char*wbase=sbase+MOE_WOFF;\
const unsigned char*sclb=sbase+MOE_SOFF;\
if constexpr(MOE_NOC){\
}else if constexpr((K)>=100){\
if constexpr(HASWG&&F16V)stage_compute_wgh<NT,(K)-100,S6>(hacc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);\
MOE_S5WG(K)\
else if constexpr(HASWG)stage_compute_wg<NT,(K)-100,S6,WGSPL>(acc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);\
}else{\
if constexpr(F16MSV)stage_compute_h<NT,(K),S6,ZPV&&!MOE_XB0V>(hacc,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);\
MOE_S5DS(K)\
else if constexpr(MOE_DSKV(K))stage_ds_c<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,wbase,sclb,sbase+MOE_XOFF,XP,ds_cr);\
MOE_S5BR(K)\
else stage_compute<NT,(K),S6,ZPV&&!MOE_XB0V>(acc,acc2,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);\
}\
__syncwarp();\
MOE_WTR1(st)\
MOE_T(c_comp+=ctimer()-tc0;c_stages+=1;if(lane==0)wcomp+=ctimer()-tc0;if(st==0)c_first+=ctimer()-tc0;)\
}\
if constexpr(MOE_DSKV(K))ds_flush<ds_code(RW,KW,NT,(K),MW),NT,((K)>=1&&(K)<=4)?(K):1>(acc,acc2,ds_cr);
#define CDZ_CASE(K) if constexpr(CDZK&&((MOE_CGS_DZF)&64)&&!((MOE_CGS_DZF)&8))cdz_zero<((K)>=100?(K)-100:(K)),NT>(acc);
if(!warm)W0TS(6,q_epi);
{if(!warm)W0EBT();}
if(HASWG&&ntl>=WGMIN){
if constexpr(HASWG){
switch(ntl){
case 2:break;
case 3:
if constexpr(WGMIN<=3){CDZ_CASE(103)MOE_RUN_ITEM(103)}break;
case 4:if constexpr(WGMIN<=4){CDZ_CASE(104)MOE_RUN_ITEM(104)}break;
case 5:if constexpr(NT>=5){CDZ_CASE(105)MOE_RUN_ITEM(105)}break;
case 6:if constexpr(NT>=6){CDZ_CASE(106)MOE_RUN_ITEM(106)}break;
case 7:if constexpr(NT>=7){CDZ_CASE(107)MOE_RUN_ITEM(107)}break;
default:if constexpr(NT>=8){CDZ_CASE(108)MOE_RUN_ITEM(108)}break;
}
}
}else{
#define MOE_DEAD_ABOVE(K) \
if constexpr((K)<NT&&CDZK){\
if constexpr((MOE_CGS_DZF)&4)cdz_undef<((K)<NT?(K):0),NT>(acc);\
_Pragma("unroll")for(int a=0;a<2;++a)\
_Pragma("unroll")for(int b=(K);b<NT;++b)\
_Pragma("unroll")for(int c=0;c<4;++c)acc2[a][b][c]=0.f;\
}else if constexpr((K)<NT){\
_Pragma("unroll")for(int a=0;a<2;++a)\
_Pragma("unroll")for(int b=(K);b<NT;++b)\
_Pragma("unroll")for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}\
}
switch(ntl){
case 1:CDZ_CASE(1)MOE_RUN_ITEM(1)MOE_DEAD_ABOVE(1)break;
case 2:if constexpr(NT>=2){CDZ_CASE(2)MOE_RUN_ITEM(2)MOE_DEAD_ABOVE(2)}break;
case 3:break;
default:break;
}
#undef CDZ_CASE
#undef MOE_DEAD_ABOVE
}
#undef MOE_RUN_ITEM
#undef MOE_RUN_ITEM_BOT
#undef MOE_RUN_ITEM_TOP
#undef MOE_RUN_ITEM_WGS
#undef MOE_DSKV
it+=nst;
if(!warm){W0TS(0,q_epi);W0TSV(7,q_epi,f.phase|(ntl<<8)|(f.n<<16));}
if constexpr(S6&&MOE_S6OV&&!ITE&&!W0SEK&&!W0SXK){
if(!(F16MSV||(F16V&&ntl>=WGMIN))){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]*=64.f;
}
}
if(warm){
if(tid==0)MOE_TR(0,16,0);
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}
__syncwarp();
continue;
}
}
if(tid==0)MOE_TR(0,2,MOE_TRI(f.item));
if constexpr(SEPIC){
const int b=q_epi%SEPN;
unsigned char*sb=(NT==1?stages+NS*STAGE+16384:stages-16384)+b*SEPB;
if constexpr(W0ETK){
const u32 wb=w0_sa<W0SA(1)>(&aq_full[2+b]);
const u32 wp=((q_epi/SEPN)&1)^1;
bool fr=((MOE_W0_ETF)&1)?mbar_test(wb,wp):mbar_try(wb,wp);
{
__syncwarp();
if(lane==0)mbar_arrive(w0_sa<W0SA(1)>(&bars[NS+s]));
}
if(!fr)mbar_wait(wb,wp);
}else{
__syncwarp();
if(lane==0)mbar_arrive(w0_sa<W0SA(1)>(&bars[NS+s]));
W0TS(1,q_epi);
if(!(W0EBK&&w0eb))mbar_wait(w0_sa<W0SA(1)>(&aq_full[2+b]),((q_epi/SEPN)&1)^1);
}
W0TS(2,q_epi);
W0HPT();
{
float*stg=reinterpret_cast<float*>(sb);
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b2=0;b2<NT;++b2)
if(b2==0||b2<ntl)
#pragma unroll
for(int c=0;c<4;++c)
stg[(kw*T+b2*8+2*tig+(c&1))*SEPSP+16*(2*rw+a)+g+8*(c>>1)]=W0SXK?acc[a][b2][c]*64.f:acc[a][b2][c];
}
if(warp==(MOE_W0_RW)&&lane==0){
if constexpr(MOE_W0_RAV){
const u32 ra=(u32)__cvta_generic_to_shared(sb+SEPR);
const int4*fp=reinterpret_cast<const int4*>(&f);
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[0].x),"r"(fp[0].y),"r"(fp[0].z),"r"(fp[0].w):"memory");
asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[1].x),"r"(fp[1].y),"r"(fp[1].z),"r"(fp[1].w):"memory");
asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[2].x),"r"(fp[2].y),"r"(fp[2].z),"r"(fp[2].w):"memory");
}else*reinterpret_cast<StageInfo*>(sb+SEPR)=f;
}
W0TS(3,q_epi);
__syncwarp();
if(lane==0)mbar_arrive(w0_sa<W0SA(1)>(&aq_full[b]));
W0TS(4,q_epi);
++q_epi;
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b2=0;b2<NT;++b2)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b2][c]=0.f;
if(tid==0)MOE_TR(0,3,MOE_TRI(f.item));
continue;
}
{
{
constexpr int SP=RB+4;
static_assert(MOE_XB0V||KW*T*SP*4<=STAGE,"epilogue staging must fit in one stage slot");
const bool itxs=ITX&&ntl<=2;
const bool it2xs=IT2X&&ntl==1;
float*stg=reinterpret_cast<float*>(stages+(MOE_XB0V?0:(W0CSSK?NS-1:s))*STAGE+(itxs?ITXOFF:0)+(it2xs?IT2XOFF:0));
W0TS(1,q_epi);
{if(MOE_IT_XSBV||(IT2K&&MOE_IT2_XSBV)||!(itxs||it2xs))consumer_sync();}
if constexpr((ITX&&(MOE_IT_XSF_M&1))||(IT2X&&(MOE_IT_XSF_M&2))){
constexpr int XG=ITX?2:1;
#pragma unroll
for(int b=0;b<XG;++b)
if(b<ntl)
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int c=0;c<4;++c)
stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
if(!(itxs||it2xs)){
#pragma unroll
for(int b=XG;b<NT;++b)
if(b<ntl)
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int c=0;c<4;++c)
stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
}
}else
if(!((ITK&&MOE_IT_BSTV)||(IT2K&&MOE_IT2_BSTV))||P.M<0)
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
if(NT==1||b<ntl)
#pragma unroll
for(int c=0;c<4;++c)
stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
if constexpr(AEPI){
W0TS(2,q_epi);
W0HPT();
if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V&&!(ITK&&MOE_IT_BFV)&&!(IT2K&&MOE_IT2_BFV))asm volatile("fence.proxy.async.shared::cta;":::"memory");
W0TS(3,q_epi);
__syncwarp();
if(warp==0&&lane==0)aq_slot[q_epi%NS]=s;
if(lane==0)mbar_arrive(w0_sa<W0SA(4)>(&aq_full[W0QMK?q_em:q_epi%NS]));
W0TS(4,q_epi);
++q_epi;
}else{
consumer_sync();
const int nn=f.n;
if(f.phase==1){
const float gsb=gsm[f.e]*(1.f/256.f);
auto swiglu2=[&](int tok,int row)->u32{
float g0=0.f,g1=0.f,u0=0.f,u1=0.f;
#pragma unroll
for(int k2=0;k2<KW;++k2){
const float*r=stg+(k2*T+tok)*SP+row;
const float2 gv=*reinterpret_cast<const float2*>(r),uv=*reinterpret_cast<const float2*>(r+8);
g0+=gv.x;g1+=gv.y;u0+=uv.x;u1+=uv.y;
}
return mrl_swiglu2(g0,g1,u0,u1,256.f,gsb);
};
if(HASWG&&ntl>=WGMIN){
u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
const int nr=ZPV?(nn+7)&~7:nn;
for(int o=tid;o<nr*(RB/16);o+=256){
const int pc=o&7,rest=o>>3;
const int c64l=rest/nr,tok=rest-c64l*nr;
const int lc=pc^(tok&7);
u32 h[4]={0u,0u,0u,0u};
if(!ZPV||tok<nn){
#pragma unroll
for(int e2=0;e2<4;++e2){
const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);
h[e2]=swiglu2(tok,16*(il>>3)+(il&7));
}
}
const int c64g=(RB/128)*f.rb+c64l;
*reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);
}
}else{
for(int o=tid;o<nn*(RB/16);o+=256){
const int tok=o/(RB/16),j8=o-tok*(RB/16);
u32 h[4];
#pragma unroll
for(int q=0;q<4;++q)h[q]=swiglu2(tok,16*j8+2*q);
const int ig=(RB/2)*f.rb+8*j8;
*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+
(((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=make_uint4(h[0],h[1],h[2],h[3]);
}
}
}else{
const float gsc=gsm[32+f.e];
float*yb=P.ypart+(size_t)f.ks*P.pmax*4096+(size_t)f.p0*4096+f.rb*RB;
if constexpr(SSQ){
const bool full_k=(f.tile>=tsplit?KSX:KS2)==1;
const int lim=nn*(RB/4);
for(int o0=0;o0<lim;o0+=256){
const int o=o0+tid;
const bool live=o<lim;
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float sq=0.f;
if(live){
float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
for(int k2=1;k2<KW;++k2){
const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
v.x+=w.x;v.y+=w.y;v.z+=w.z;v.w+=w.w;
}
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(full_k){
v=bf_round4(v);
st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
}else{
*reinterpret_cast<float4*>(yb+(size_t)tok*4096+4*r4)=v;
}
if(full_k){
const float4 w=*reinterpret_cast<const float4*>((NT==1?reinterpret_cast<const float*>(stages+NS*STAGE):NW1G?reinterpret_cast<const float*>(stages-16384):P.nw1)+f.rb*RB+4*r4);
const float a=v.x*w.x,b=v.y*w.y,c=v.z*w.z,d=v.w*w.w;
sq=a*a+b*b+c*c+d*d;
}
}
if(full_k){
#pragma unroll
for(int s2=8;s2>0;s2>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,s2);
if(live&&(lane&15)==0)P.ssq[(size_t)(f.p0+tok)*64+(f.rb*RB+4*r4)/64]=sq;
}
}
}else{
const bool full_k=(f.tile>=tsplit?KSX:KS2)==1;
for(int o=tid;o<nn*(RB/4);o+=256){
const int tok=o/(RB/4),r4=o-tok*(RB/4);
float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
for(int k2=1;k2<KW;++k2){
const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
v.x+=w.x;v.y+=w.y;v.z+=w.z;v.w+=w.w;
}
v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;
if(full_k)st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
else*reinterpret_cast<float4*>(yb+(size_t)tok*4096+4*r4)=v;
}
}
}
}
}
if constexpr(!AEPI){
__syncwarp();
if(lane==0)mbar_arrive(smem_addr(&bars[NS+s]));
}
}
if constexpr(!AEPI)post_signal(f.phase,f.tile,f.rb);
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;
if(tid==0)MOE_TR(0,3,MOE_TRI(f.item));
}
{
float*rbuf=reinterpret_cast<float*>(stages+(AEPI?(MOE_XB0V?0:(NS-1)*STAGE)+(KW*T*(RB+4)*4+127)/128*128:0));
static_assert(MOE_XB0V||!AEPI||(KW*T*(RB+4)*4+127)/128*128+256<=STAGE,"combine scratch past the staging bytes");
if(tid==0)MOE_TR(0,8,0);
if(tid==0)E2C(4);
auto token_fast=[&](int t)->bool{
bool fast=true;
#pragma unroll
for(int sl=0;sl<8;++sl){
const int e=lid[t*8+sl];
if(e>=0){
const u32 word=bm[e*MW+(t>>5)];
const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
const int tl=ftile[e]+pr/T;
fast=fast&&(tl>=tsplit?MOE_KSXM:KS2)==1;
}
}
return fast;
};
constexpr bool DYN=!SSQ;
auto claim=[&](int*ctr_word,int static_first,int static_step,int&prev)->int{
if constexpr(!DYN){prev=prev<0?static_first:prev+static_step;return prev;}
if(tid==0)scal[8]=atomicAdd(ctr_word,1);
consumer_sync();
const int v=scal[8];
consumer_sync();
return v;
};
#define MOE_END_RO_MW 1
#define MOE_END_ROV false
#define MOE_E2_SPLFV (KSX>KS2)
int tprev=-1;
if constexpr(!(SSQ&&MOE_E2_SPLFV)){
float4 w4s[4];
#pragma unroll
for(int k=0;k<4;++k)w4s[k]=*reinterpret_cast<const float4*>(P.nw1+(tid+256*k)*4);
#define MOE_E2_KN1 0
#define MOE_E2_KN4 0
#define MOE_E2_KN8 0
#define MOE_KN (KW!=1||SSQ?0:MW==1?(MOE_E2_KN1):MW==4?(MOE_E2_KN4):MW==8?(MOE_E2_KN8):0)
#define MOE_KNB(b) ((((MOE_KN)>>(b))&1)!=0)
int*cbl=CB;
int*const cnt2l=cbl+8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
int ci=SSQ?blockIdx.x:claim(MOE_CBL+4,blockIdx.x,gridDim.x,tprev);
for(int epar=0;ci<M;epar^=1){
const int t=ci;
if constexpr(SSQ){if(token_fast(t)){ci+=(int)gridDim.x;continue;}}
int plist[8];
float wl[8];
(void)plist;(void)wl;
int np,pl=0,tlq=-1;
float wq=0.f;
{
const int e=lane<8?(int)lid[t*8+lane]:-1;
const u32 vm=__ballot_sync(0xffffffffu,e>=0);
np=__popc(vm);
int pv=0,tv=-1;
float wv=0.f;
if(e>=0){
const u32 word=bm[e*MW+(t>>5)];
const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
pv=off[e]+pr;
wv=P.topk_w[t*8+lane];
tv=ftile[e]+pr/T;
}
const int src=lane<np?(int)__fns(vm,0,lane+1):0;
pl=__shfl_sync(0xffffffffu,pv,src);
wq=__shfl_sync(0xffffffffu,wv,src);
tlq=__shfl_sync(0xffffffffu,tv,src);
if(lane>=np)tlq=-1;
}
if(TILEDONE&&!MOE_END_ROV&&warp==0&&tlq>=0){
const int want=NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);
while(ld_relaxed(&MOE_CNT2L[tlq])<want){}
(void)ld_acquire(&MOE_CNT2L[tlq]);
}
if constexpr(TILEDONE&&!MOE_END_ROV)consumer_sync();
int enxt=M;
if(!SSQ&&DYN&&!MOE_END_ROV&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);
float accv[16];
if constexpr(!(MOE_END_ROV&&((MOE_CGS_ROK)&256)))
#pragma unroll
for(int k=0;k<16;++k)accv[k]=0.f;
if constexpr(MOE_END_ROV){
#define MOE_END_ROK 0
static_assert(!MOE_END_ROV||(KW==1&&KS2==1),"MOE_END_RO: one-k-warp full-k configs");
u32 left=(1u<<np)-1u;
int rnd=0;
if(np==0&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);
int lnr=lane;
const int*pap=MOE_CNT2L;
const u32 mbit=1u<<lnr;
const int want0=NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);
int tidr=tid;
for(;;){
if(warp==0){
const bool mine=((MOE_END_ROK)&4)?(left&mbit)!=0u:((left>>lnr)&1u)!=0u;
const int want=((MOE_END_ROK)&8)?want0:NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);
const int*pa=((MOE_END_ROK)&2)?pap:&MOE_CNT2L[tlq];
u32 rm;
do{
rm=__ballot_sync(0xffffffffu,mine&&ld_relaxed(pa)>=want);
}while(rm==0u&&(((MOE_CGS_ROK)&512)==0||left!=0u));
if(((MOE_END_ROK)&4)?(rm&mbit)!=0u:((rm>>lnr)&1u)!=0u)(void)ld_acquire(pa);
if(lane==0)scal[15]=(int)rm;
}
consumer_sync();
u32 rmask=(u32)scal[15];
left&=~rmask;
if(left==0u&&(((MOE_CGS_ROK)&512)==0||rmask!=0u)&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);
u32 mq=rmask;
while(mq!=0u){
int qv[2];
qv[0]=__ffs(mq)-1;
mq&=mq-1u;
qv[1]=mq!=0u?__ffs(mq)-1:-1;
if(mq!=0u)mq&=mq-1u;
float v[2][16];
float ss[2];
#pragma unroll
for(int gq=0;gq<2;++gq){
ss[gq]=0.f;
const bool live=qv[gq]>=0;
const int p=__shfl_sync(0xffffffffu,pl,live?qv[gq]:0);
const int kp=p>=MOE_PSPL?MOE_KSXM:KS2;
#pragma unroll
for(int k=0;k<4;++k){
const int n=(tidr+256*k)*4;
float4 y=make_float4(0.f,0.f,0.f,0.f);
if(live&&kp==1)y=ld_bf4(P.yh+(size_t)p*4096+n);
#pragma unroll
for(int k2=0;k2<(((MOE_WZ_KSXR)>>3)&1?MOE_KSMC:1);++k2)
if(live&&kp>1&&k2<kp){
const float4 u=__ldcg(reinterpret_cast<const float4*>(P.ypart+((size_t)k2*P.pmax+p)*4096+n));
y.x+=u.x;y.y+=u.y;y.z+=u.z;y.w+=u.w;
}
if(live&&kp>1)y=bf_round4(y);
const float4 w=((MOE_CGS_ROK)&2)?*reinterpret_cast<const float4*>(P.nw1+n):w4s[k];
v[gq][4*k+0]=y.x*w.x;v[gq][4*k+1]=y.y*w.y;v[gq][4*k+2]=y.z*w.z;v[gq][4*k+3]=y.w*w.w;
ss[gq]+=v[gq][4*k]*v[gq][4*k]+v[gq][4*k+1]*v[gq][4*k+1]+
v[gq][4*k+2]*v[gq][4*k+2]+v[gq][4*k+3]*v[gq][4*k+3];
}
}
{
#pragma unroll
for(int s2=16;s2>0;s2>>=1)
#pragma unroll
for(int gq=0;gq<2;++gq)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);
}
if(lane==0)
#pragma unroll
for(int gq=0;gq<2;++gq)rbuf[(rnd&1)*32+gq*8+warp]=ss[gq];
consumer_sync();
#pragma unroll
for(int gq=0;gq<2;++gq){
if(qv[gq]>=0){
float tot=0.f;
{
#pragma unroll
for(int w=0;w<8;++w)tot+=rbuf[(rnd&1)*32+gq*8+w];
}
const float gw=__shfl_sync(0xffffffffu,wq,qv[gq]);
float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*gw;
#pragma unroll
for(int k=0;k<16;++k)accv[k]+=r*v[gq][k];
}
}
++rnd;
}
{if(left==0u)break;}
}
}else
{
constexpr int CG=(KSM>2||KW==1)?2:4;
int rnd=0;
for(int q0=0;q0<np;q0+=CG,++rnd){
float v[CG][16];
float ss[CG];
int tidn=tid;
#pragma unroll
for(int gq=0;gq<CG;++gq){
ss[gq]=0.f;
const int p=__shfl_sync(0xffffffffu,pl,(q0+gq)&31);
const bool live=q0+gq<np;
const int kp=p>=MOE_PSPL?MOE_KSXM:KS2;
#pragma unroll
for(int k=0;k<4;++k){
const int n=(tidn+256*k)*4;
float4 y=make_float4(0.f,0.f,0.f,0.f);
if(live&&kp==1)y=ld_bf4(P.yh+(size_t)p*4096+n);
#pragma unroll
for(int k2=0;k2<(((MOE_WZ_KSXR)>>3)&1?MOE_KSMC:1);++k2)
if(live&&kp>1&&k2<kp){
const float4 u=__ldcg(reinterpret_cast<const float4*>(P.ypart+((size_t)k2*P.pmax+p)*4096+n));
y.x+=u.x;y.y+=u.y;y.z+=u.z;y.w+=u.w;
}
if(live&&kp>1)y=bf_round4(y);
const float4 w=w4s[k];
v[gq][4*k+0]=y.x*w.x;v[gq][4*k+1]=y.y*w.y;v[gq][4*k+2]=y.z*w.z;v[gq][4*k+3]=y.w*w.w;
ss[gq]+=v[gq][4*k]*v[gq][4*k]+v[gq][4*k+1]*v[gq][4*k+1]+
v[gq][4*k+2]*v[gq][4*k+2]+v[gq][4*k+3]*v[gq][4*k+3];
}
}
{
#pragma unroll
for(int s2=16;s2>0;s2>>=1)
#pragma unroll
for(int gq=0;gq<CG;++gq)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);
}
if(lane==0)
#pragma unroll
for(int gq=0;gq<CG;++gq)rbuf[(rnd&1)*32+gq*8+warp]=ss[gq];
consumer_sync();
#pragma unroll
for(int gq=0;gq<CG;++gq){
if(q0+gq<np){
float tot=0.f;
{
#pragma unroll
for(int w=0;w<8;++w)tot+=rbuf[(rnd&1)*32+gq*8+w];
}
const float gw=__shfl_sync(0xffffffffu,wq,(q0+gq)&31);
float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*gw;
#pragma unroll
for(int k=0;k<16;++k)accv[k]+=r*v[gq][k];
}
}
}
}
#pragma unroll
for(int k=0;k<4;++k){
const int n=(tid+256*k)*4;
const u32 lo=(u32)f2bf(accv[4*k])|((u32)f2bf(accv[4*k+1])<<16);
const u32 hi=(u32)f2bf(accv[4*k+2])|((u32)f2bf(accv[4*k+3])<<16);
*reinterpret_cast<uint2*>(P.out+(size_t)t*4096+n)=make_uint2(lo,hi);
}
if constexpr(SSQ||!DYN){
ci+=(int)gridDim.x;
}else{
if(tid==0)scal[12+epar]=enxt;
consumer_sync();
ci=scal[12+epar];
}
}
}
if constexpr(SSQ){
int uprev=-1;
for(int u=claim(CB+5,blockIdx.x,gridDim.x,uprev);u<M*4;u=claim(CB+5,blockIdx.x,gridDim.x,uprev)){
const int t=u>>2,c=u&3;
int pp[8];
float ww[8];
int tl_l=-1;
{
#pragma unroll
for(int sl=0;sl<8;++sl){
const int e=lid[t*8+sl];
pp[sl]=-1;
ww[sl]=0.f;
if(e>=0){
const u32 word=bm[e*MW+(t>>5)];
const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
const int tls=ftile[e]+pr/T;
if(tls<tsplit){
pp[sl]=off[e]+pr;
ww[sl]=P.topk_w[t*8+sl];
}
if(lane==sl)tl_l=tls;
}
}
}
int ns=0,spl_p=0;
float spl_w=0.f;
float4 wf[4];
{
const int e=lane<8?(int)lid[t*8+lane]:-1;
int pv=0,ok=0;
float wv=0.f;
if(e>=0){
const u32 word=bm[e*MW+(t>>5)];
const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
if(ftile[e]+pr/T>=tsplit){ok=1;pv=tiles[ftile[e]+pr/T].w+pr%T;wv=P.topk_w[t*8+lane];}
}
const u32 vm=__ballot_sync(0xffffffffu,ok);
ns=__popc(vm);
const int src=lane<ns?(int)__fns(vm,0,lane+1):0;
spl_p=__shfl_sync(0xffffffffu,pv,src);
spl_w=__shfl_sync(0xffffffffu,wv,src);
#pragma unroll
for(int k=0;k<4;++k)wf[k]=*reinterpret_cast<const float4*>(P.nw1+k*1024+tid*4);
}
if(TILEDONE&&warp==0&&tl_l>=0){
const int want=NRB2*(tl_l>=tsplit?MOE_KSXM:KS2)*(HSPLW?2:1);
while(ld_relaxed(&cnt2[tl_l])<want){}
MOE_ACQ_CLOSE4(&cnt2[tl_l]);
}
consumer_sync();
const int n=c*1024+tid*4;
float4 ya[4],yb[4];
{
const int sp0=__shfl_sync(0xffffffffu,spl_p,0),sp1=__shfl_sync(0xffffffffu,spl_p,1);
#pragma unroll
for(int k=0;k<4;++k){
ya[k]=ns>0?__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)sp0*4096+k*1024+tid*4)):make_float4(0.f,0.f,0.f,0.f);
yb[k]=ns>1?__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)sp1*4096+k*1024+tid*4)):make_float4(0.f,0.f,0.f,0.f);
}
}
uint2 yv[8];
float sv[8],sv2[8];
#pragma unroll
for(int sl=0;sl<8;++sl){
yv[sl]=make_uint2(0u,0u);
sv[sl]=0.f;
sv2[sl]=0.f;
if(pp[sl]>=0){
yv[sl]=__ldcg(reinterpret_cast<const uint2*>(P.yh+(size_t)pp[sl]*4096+n));
sv[sl]=__ldcg(P.ssq+(size_t)pp[sl]*64+lane);
sv2[sl]=__ldcg(P.ssq+(size_t)pp[sl]*64+32+lane);
}
}
const float4 w=*reinterpret_cast<const float4*>(P.nw1+n);
#pragma unroll
for(int sl=0;sl<8;++sl)sv[sl]+=sv2[sl];
#pragma unroll
for(int s2=16;s2>0;s2>>=1)
#pragma unroll
for(int sl=0;sl<8;++sl)sv[sl]+=__shfl_xor_sync(0xffffffffu,sv[sl],s2);
float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int sl=0;sl<8;++sl){
if(pp[sl]>=0){
const float r=rsqrtf(sv[sl]*(1.f/4096.f)+1e-8f)*ww[sl];
a.x+=r*(u2f(yv[sl].x<<16)*w.x);a.y+=r*(u2f(yv[sl].x&0xFFFF0000u)*w.y);
a.z+=r*(u2f(yv[sl].y<<16)*w.z);a.w+=r*(u2f(yv[sl].y&0xFFFF0000u)*w.w);
}
}
{
if(ns>0){
static_assert(1024+8*256*16<=STAGE,"MOE_E2_SPLF scratch in ring slot 0");
float*rb2=reinterpret_cast<float*>(stages);
float4*yb4=reinterpret_cast<float4*>(stages+1024);
{
float ssa=0.f,ssb=0.f;
float4 yca=ya[0],ycb=yb[0];
#pragma unroll
for(int k=0;k<4;++k){
const float4 y=bf_round4(ya[k]),z=bf_round4(yb[k]);
if(k==c){yca=y;ycb=z;}
const float a0=y.x*wf[k].x,a1=y.y*wf[k].y,a2=y.z*wf[k].z,a3=y.w*wf[k].w;
ssa+=a0*a0+a1*a1+a2*a2+a3*a3;
const float b0=z.x*wf[k].x,b1=z.y*wf[k].y,b2=z.z*wf[k].z,b3=z.w*wf[k].w;
ssb+=b0*b0+b1*b1+b2*b2+b3*b3;
}
yb4[tid]=yca;
yb4[256+tid]=ycb;
#pragma unroll
for(int s2=16;s2>0;s2>>=1){ssa+=__shfl_xor_sync(0xffffffffu,ssa,s2);ssb+=__shfl_xor_sync(0xffffffffu,ssb,s2);}
if(lane==0){rb2[warp]=ssa;rb2[8+warp]=ssb;}
}
#pragma unroll 1
for(int q=2;q<ns;++q){
const int p=__shfl_sync(0xffffffffu,spl_p,q);
float4 yk[4];
#pragma unroll
for(int k=0;k<4;++k)yk[k]=__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)p*4096+k*1024+tid*4));
float ssp=0.f;
float4 yc=yk[0];
#pragma unroll
for(int k=0;k<4;++k){
const float4 y=bf_round4(yk[k]);
if(k==c)yc=y;
const float a0=y.x*wf[k].x,a1=y.y*wf[k].y,a2=y.z*wf[k].z,a3=y.w*wf[k].w;
ssp+=a0*a0+a1*a1+a2*a2+a3*a3;
}
yb4[q*256+tid]=yc;
#pragma unroll
for(int s2=16;s2>0;s2>>=1)ssp+=__shfl_xor_sync(0xffffffffu,ssp,s2);
if(lane==0)rb2[q*8+warp]=ssp;
}
consumer_sync();
#pragma unroll 1
for(int q=0;q<ns;++q){
float tot=0.f;
#pragma unroll
for(int w2=0;w2<8;++w2)tot+=rb2[q*8+w2];
const float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*__shfl_sync(0xffffffffu,spl_w,q);
const float4 y=yb4[q*256+tid];
a.x+=r*(y.x*w.x);a.y+=r*(y.y*w.y);a.z+=r*(y.z*w.z);a.w+=r*(y.w*w.w);
}
}
}
const u32 lo=(u32)f2bf(a.x)|((u32)f2bf(a.y)<<16);
const u32 hi=(u32)f2bf(a.z)|((u32)f2bf(a.w)<<16);
*reinterpret_cast<uint2*>(P.out+(size_t)t*4096+n)=make_uint2(lo,hi);
}
}
}
if(tid==0)MOE_TR(0,9,0);
if(tid==0)E2C(5);
if(tid==0)PRB(5);
if(tid==0)PRB(4);
if(tid==0)E2C(6);
}
#define TR1(k)
#define TRS1(k)
#define HWAIT(b,p) mbar_sleep_h<200>(b,p)
#define TRT(k)
#define TRE(k)
#define TRTV(k,v)
#define TRS2(k)
#define XT_CNT()
#define XT_REL()
#define XT_RS()
#define XT_WREL(q)
#define MOE_CLU_8 __cluster_dims__(1,1,1)
#define MOE_CLU_4
#define MOE_CLU_2
#define INST(RW,NT,KS2,NS,MW) \
extern"C" __global__ void __launch_bounds__(384,1)MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p){\
moe_body<RW,NT,KS2,NS,MW>(p);\
}
"""
# SPDX-SnippetEnd
