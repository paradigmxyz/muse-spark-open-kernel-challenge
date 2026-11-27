import ctypes
import torch
H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
MAX_M = 2048
NS_MAX = 4
CTR_WORDS = 16384
SMEM_MAX = 232448
CUDA_SRC = r"""#define MOE_IL_M 2
#define MOE_IL_K 53248
#define MOE_HELP_KM 2
#define MOE_WPMIX 1
#define MOE_W0_ET_M 2
#define MOE_E2_KSXNT2 2
#define MOE_CGS_ROK 514
#define MOE_E2_KSXNT1 4
#define MOE_SPLW (KW>1?0.75f:1.0f)
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
#define MOE_KSX8 4
#define MOE_SPLW8 0.6f
#define MOE_S6O
#define MOE_S6X
#define MOE_WPS_SEPI
#define MOE_WPS_SSUS 200
#define MOE_NW1S
#define MOE_PREG 72
#define MOE_PAR
typedef unsigned int u32;typedef unsigned short u16;typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define MOE_IT_BSV false
#define MOE_IT_BFV false
#define MOE_IT_XSV true
#define MOE_IT_XSBV false
#define MOE_IT_XSF_M 3
#define MOE_CGS_DZ_M 0
#define MOE_CGS_DZF 0
#define CDZK ((((MOE_CGS_DZ_M)&1)&&ITX)||(((MOE_CGS_DZ_M)&2)&&IT2X))
#define MOE_IT2_BSV false
#define MOE_IT2_BFV false
#define MOE_IT2_XSV true
#define MOE_IT2_XSBV false
#define MOE_IT2_S6EV true
#define IT2K (AEPI&&KW==1&&NT==4&&MW==1)
#define IT2X (IT2K&&MOE_IT2_XSV&&!MOE_XB0V&&HASWG&&WGMIN==3&&MOE_WPA_BUFB>0)
#define IT2XOFF (WB+SB+8*XP)
#define ITE ((ITK||(MOE_IT2_S6EV&&IT2K))&&!MOE_XB0V&&MW<=8&&MOE_WPA_BUFB>0&&S6&&MOE_S6OV)
#define W0KB (SEPIC?(NT==1?1:2):(IT2K?4:((ITK&&MW==4)?8:((ITK&&MW==8)?16:0))))
#define MOE_W0_S6E_M 0
#define W0SEK (SEPIC&&S6&&MOE_S6OV&&((MOE_W0_S6E_M)&W0KB))
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#define W0SA(site)(((MOE_W0_SA_M)&W0KB)&&((MOE_W0_SA_S)&(site)))
#define W0ETK ((MOE_W0_ET_M)&W0KB)
#define MOE_W0_ETF 0
#define W0SXK false
#define MOE_W0_CS_M 0
#define W0CSK (AEPI&&!SEPIC&&((MOE_W0_CS_M)&W0KB))
#define MOE_W0_QM_M 0
#define W0QMK (AEPI&&!SEPIC&&((MOE_W0_QM_M)&W0KB))
#define MOE_W0_HP_M 0
#define W0RHK false
#define MOE_W0_HPK 0
#define W0HPK ((MOE_W0_HP_M)&W0KB)
#define MOE_W0_CSW 2
#define W0CSR (ST1%NS)
#define W0CSV(i,w)(((w)+W0CSR-1+(i)*W0CSR+2*NS)%NS)
#define W0CSSK false
struct __align__(16)StageInfo{int item,phase,tile,rb,ks,st,last,n,p0,e,pad0,pad1;};DEVI u32 smem_addr(const void*p){u32 r;asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }":"=r"(r):"l"(p));return r;}template<bool C>DEVI u32 w0_sa(const void*p){if constexpr(C)return(u32)__cvta_generic_to_shared(p);else return smem_addr(p);}DEVI float u2f(u32 x){float f;
asm("mov.b32 %0, %1;":"=f"(f):"r"(x));return f;}DEVI void mbar_init(u32 bar,u32 count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}DEVI void mbar_arrive_tx(u32 bar,u32 bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}DEVI void mbar_arrive(u32 bar){asm volatile(
"mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}DEVI void mbar_arrive_n(u32 bar,u32 n){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(n):"memory");}DEVI bool mbar_test(u32 bar,u32 parity){u32 ok;asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),"r"(parity):
"memory");return ok!=0;}DEVI bool mbar_try(u32 bar,u32 parity){u32 ok;asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar,u32 parity){u32 ok;asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),"r"(parity),"n"(MOE_SUSPEND):"memory");return ok!=0;}DEVI void mbar_wait(u32 bar,u32 parity){while(!mbar_try(bar,parity)){}}DEVI void mbar_sleep(u32 bar,u32 parity){while(!mbar_try_s(bar,parity)){}}
template<int HINT>DEVI void mbar_sleep_h(u32 bar,u32 parity){u32 ok=0;while(!ok)asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),"r"(parity),"n"(HINT):"memory");}DEVI void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar,u64 pol){asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEVI u64 policy_evict_first(){u64 p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));return p;}DEVI u64 policy_evict_last(){u64 p;asm volatile(
"createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(p));return p;}DEVI int ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}DEVI int ld_relaxed(const int*p){int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}DEVI void red_release_add(int*p,int v){asm volatile(
"red.release.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");}
#define MOE_FT_CFG 7
#define FTKB (RW==4?(NT==1?1:(NT==2?2:0)):((RW==8&&NT==4&&MW==1)?4:0))
#define FTON (((MOE_FT_CFG)&FTKB)!=0)
#define FT_GSDV FTON
#define FT_INITV false
#define MOE_FT_PARM (MOE_FT_CFG)
#define FT_PARV ((((MOE_FT_PARM)&FTKB)!=0)&&PARV)
#define MOE_FT_PARDM 0
#define FT_PARDV ((((MOE_FT_PARDM)&FTKB)!=0)&&PARV&&!EARLY&&!FT_PARV)
#define SU_EPM 3
#define SUEPV ((((SU_EPM)&FTKB)!=0)&&EARLY&&WBLKC)
#define SU_EPPM 3
#define SUEPPV (SUEPV&&(((SU_EPPM)&FTKB)!=0))
#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id,int n){asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(n):"memory");}DEVI void nb_sync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}template<bool B,class T,class F>struct wpn_cond{using type=T;};
#define MOE_WPN_L4V false
#define MOE_WPN_L3MV false
DEVI bool elect_one(){u32 p;asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }":"=r"(p));return p!=0;}DEVI void consumer_sync(){asm volatile("bar.sync 1, 256;":::"memory");}DEVI void group_sync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}DEVI u32 bmul2(u32 a,u32 b){u32 d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),
"r"(b));return d;}DEVI u16 f2bf(float f){u16 r;asm("cvt.rn.bf16.f32 %0, %1;":"=h"(r):"f"(f));return r;}
#define MOE_WPA_BUFB ((AEPI&&KW==1&&RW==8&&!F16R&&!F16MSV)?(NT==4?(MW==1?16384:(MW==2?15360:(MW<=4?13312:0))):((NT==8&&MW<=8)?13312:0)):0)
#define MOE_F32T ((MOE_WPA_BUFB-16)/((RB+4)*4))
#define MOE_WPA_EB 15
#define MOE_WPA_GSCR (64*1040)
#define MOE_WPA_TMG
#define MOE_TMGW mbar_sleep
#define MOE_TMGV (MW>=4)
#define MOE_CGS_TMK 0
#define TMKB(b)(IT2K&&(((MOE_CGS_TMK)>>(b))&1))
DEVI void mma16816(float*c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__constant__ u32 c_s16=16u;
#ifdef MOE_FAST_SCALES
template<int K,bool IM=false>DEVI u32 scale_of(u32 w){u32 x;asm("prmt.b32 %0, %1, 0, %2;":"=r"(x):"r"(w),"n"(0x4040|(K<<8)|K));return x*(IM?c_s16:16u)+0x77007700u;}
#else
DEVI u32 scale_pair(u32 b);template<int K,bool IM=false>DEVI u32 scale_of(u32 w){return scale_pair((w>>(8*K))&0xFF);}
#endif
__constant__ u32 c_m6=0x00100010u;DEVI u32 scale_pair(u32 b){float f=u2f(((b&0x80u)<<24)|((b&0x7Fu)<<20));f=f*6.6461399789245794e35f;f=f*6.6461399789245794e35f;u32 r;asm("cvt.rn.bf16x2.f32 %0, %1, %1;":"=r"(r):"f"(f));return r;}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x,u32 r){u32 d;asm("shf.l.wrap.b32 %0, %1, %1, %2;":"=r"(d):"r"(x),"r"(r));return d;}__constant__ u32 c_shl[2]={16u,64u};__constant__ u32 c_rot[2]={1u<<10,1u<<14};__constant__ u32 c_roth[2]={1u<<10,1u<<14};DEVI void dequant(u32 q,u32 sg,u32 sg8,u32&a0,u32&a1,u32&a2,u32&a3){u32 o0=q&M_BF;u32 o1=(q*c_shl[0])&M_BF;u32 o2=rotl(q,10)&M_BF;u32 o3=((q*c_shl[1])&
0x80C080C0u)|(rotl(q,14)&0x01000100u);a0=bmul2(o0,sg);a1=bmul2(o1,sg8);a2=bmul2(o2,sg);a3=bmul2(o3,sg8);}template<int H>DEVI u32 bmul2s(u32 a,u32 b){u32 d;if constexpr(H==0)asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));else asm(
"{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(b));return d;}
#define MOE_DQO(...)do{if constexpr(S6V&&MOE_S6OV)dequant_o4(__VA_ARGS__);else dequant(__VA_ARGS__);}while(0)
DEVI u64 wg_desc(u32 saddr){return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);}DEVI void wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}DEVI void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}template<int N>DEVI void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");}template<
int NT>DEVI void wgmma_n8(float(&acc)[NT][4],const u32*a,u64 desc){}template<int NT>DEVI void wgmma_n24(float(&acc)[NT][4],const u32*a,u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),
"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int NT>DEVI void wgmma_n32(float(&acc)[NT][4],const u32*a,u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]):"r"(a[0]),"r"(a[1]),"r"(a[2
]),"r"(a[3]),"l"(desc));}template<int NT>DEVI void wgmma_n40(float(&acc)[NT][4],const u32*a,u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][
3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int NT>DEVI void wgmma_n48(float(&acc)[NT][4],const u32*a,
u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc
[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int NT>DEVI void wgmma_n56(float(&acc)[NT][4],const u32*a,u64 desc){asm
volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(
acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}template<int
NT>DEVI void wgmma_n64(float(&acc)[NT][4],const u32*a,u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),
"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][
2]),"+f"(acc[6][3]),"+f"(acc[7][0]),"+f"(acc[7][1]),"+f"(acc[7][2]),"+f"(acc[7][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}__constant__ u32 c_h16[3]={4u,64u,512u};__constant__ u32 c_h29=1u<<29;__constant__ u32 c_h128=128u;__constant__ u32 c_m6h[8]={0x00800080u,0x00400040u,0x00200020u,0x00100010u,0x00080008u,0x00040004u,0x00020002u,0x00010001u};__constant__ u32
c_s6o[7]={16u,256u,64u,8u,128u,2048u,512u};__constant__ u32 c_s6oc[2]={0x78007800u,0x40004000u};DEVI void s6o_bf(u32 w0,u32 w1,u32 w2,u32(&R)[8]){constexpr u32 M6=0x03F003F0u,NB=0x00F000F0u;const u32 C=c_s6oc[0];R[0]=(w0&M6)|C;R[4]=((w0>>6)&M6)|C;R[1]=(w1&M6)|C;R[5]=((w1>>6)&M6)|C;R[2]=(w2&M6)|C;R[6]=((w2>>6)&M6)|C;const u32 vg=((w0*c_s6o[0])&NB)|((w2*c_s6o[1])&~NB);R[3]=(vg&M6
)|C;const u32 vh=((w1*c_s6o[0])&NB)|((w2*c_s6o[2])&~NB);R[7]=(vh&M6)|C;}DEVI void dequant_o(u32 q,u32 R,u32&a0,u32&a1,u32&a2,u32&a3){const u32 o0=q&M_BF;const u32 o1=(q*c_shl[0])&M_BF;const u32 o2=rotl(q,10)&M_BF;const u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);a0=bmul2s<0>(o0,R);a1=bmul2s<1>(o1,R);a2=bmul2s<0>(o2,R);a3=bmul2s<1>(o3,R);}
#define MOE_S6OV true
DEVI void dequant_o4(u32 q,u32 R,u32,u32&a0,u32&a1,u32&a2,u32&a3){dequant_o(q,R,a0,a1,a2,a3);}template<int KK,int NT>DEVI void cdz_zero(float(&acc)[2][NT][4]){if constexpr(((MOE_CGS_DZF)&128)!=0){}}template<int NT>DEVI void pin_acc(float(&acc)[2][NT][4]){for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c)asm volatile("":"+f"(acc[a][b][c])::"memory");}template<int NT,
int NTL,bool S6V=false,bool SPL=false>DEVI void stage_compute_wg(float(&acc)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,u32 xaddr,int T){uint4 qw[2][4];for(int kk=0;kk<4;++kk){qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);}uint2 sv0,sv1;u32 s6w0=0,s6w1=0,s6w2=0;if constexpr(S6V){s6w0=*
reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}else{sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+256);}u32 R6[8];if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);u32 A[2][2][4][4];for(int kk=0;kk<4;++kk){const uint4 q0=qw[0][kk],q1=qw[1][kk];constexpr bool SIM=
NTL==1;u32 sg0,sg80,sg1,sg81;if constexpr(S6V){if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}}else{const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;sg0=(kk&1)?scale_of<2,SIM>(sw0):scale_of<0,SIM>(sw0);sg80=(kk&1)?scale_of<3,SIM>(sw0):scale_of<1,SIM>(sw0);sg1=(kk&1)?scale_of<2,SIM>(sw1):scale_of<0,SIM>(sw1);sg81=(kk&1)?scale_of<3,SIM>(sw1):scale_of<1,SIM>(sw1);}
u32(&Ab)[2][4][4]=A[kk&1];MOE_DQO(q0.x,sg0,sg80,Ab[0][0][0],Ab[0][0][1],Ab[0][0][2],Ab[0][0][3]);MOE_DQO(q0.y,sg0,sg80,Ab[0][1][0],Ab[0][1][1],Ab[0][1][2],Ab[0][1][3]);MOE_DQO(q0.z,sg0,sg80,Ab[0][2][0],Ab[0][2][1],Ab[0][2][2],Ab[0][2][3]);MOE_DQO(q0.w,sg0,sg80,Ab[0][3][0],Ab[0][3][1],Ab[0][3][2],Ab[0][3][3]);MOE_DQO(q1.x,sg1,sg81,Ab[1][0][0],Ab[1][0][1],Ab[1][0][2],Ab[1][0][3])
;MOE_DQO(q1.y,sg1,sg81,Ab[1][1][0],Ab[1][1][1],Ab[1][1][2],Ab[1][1][3]);MOE_DQO(q1.z,sg1,sg81,Ab[1][2][0],Ab[1][2][1],Ab[1][2][2],Ab[1][2][3]);MOE_DQO(q1.w,sg1,sg81,Ab[1][3][0],Ab[1][3][1],Ab[1][3][2],Ab[1][3][3]);wg_fence();const u64 d0=wg_desc(xaddr+kk*T*128);
#define MOE_WGDJ (d0+2*jj)
for(int jj=0;jj<4;++jj){for(int r=0;r<2;++r){if constexpr(NTL==1)wgmma_n8<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else if constexpr(NTL==3)wgmma_n24<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else if constexpr(NTL==4)wgmma_n32<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else if constexpr(NTL==5)wgmma_n40<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else if constexpr(NTL==6)wgmma_n48<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else if
constexpr(NTL==7)wgmma_n56<NT>(acc[r],Ab[r][jj],MOE_WGDJ);else wgmma_n64<NT>(acc[r],Ab[r][jj],MOE_WGDJ);}}wg_commit();wg_wait<1>();}wg_wait<0>();pin_acc<NT>(acc);}template<int NT,int NTL,bool S6V=false>DEVI void stage_compute_wgh(u32(&hacc)[2][NT][2],const unsigned char*wbase,const unsigned char*sclb,u32 xaddr,int T){for(int kk=0;kk<4;++kk){}if constexpr(S6V){}else{}for(int kk=
0;kk<4;++kk){if constexpr(S6V){}else{}for(int jj=0;jj<4;++jj){for(int r=0;r<2;++r){}}}}template<int NT,int NTL,bool S6V=false,bool ZP=false>DEVI void stage_compute(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,const unsigned char*xbase,int XP,const unsigned char*xlast=nullptr){uint4 qw[2][4];for(int kk=0;kk<4;++kk){qw[0][kk]=*
reinterpret_cast<const uint4*>(wbase+kk*512);qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);}uint2 sv0,sv1;u32 s6w0=0,s6w1=0,s6w2=0;if constexpr(S6V){s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}else{sv0=*reinterpret_cast<const uint2*>(sclb);sv1=*reinterpret_cast<const uint2*>(sclb+
256);}u32 R6[8];if constexpr(S6V&&MOE_S6OV)s6o_bf(s6w0,s6w1,s6w2,R6);uint4 bx[2][NTL][2];for(int nt=0;nt<NTL;++nt){const unsigned char*xp=(ZP&&nt==NTL-1)?xlast:xbase+nt*8*XP;bx[0][nt][0]=*reinterpret_cast<const uint4*>(xp);bx[0][nt][1]=*reinterpret_cast<const uint4*>(xp+16);}for(int kk=0;kk<4;++kk){if(kk<3){for(int nt=0;nt<NTL;++nt){const unsigned char*xp=((ZP&&nt==NTL-1)?xlast
:xbase+nt*8*XP)+(kk+1)*128;bx[(kk+1)&1][nt][0]=*reinterpret_cast<const uint4*>(xp);bx[(kk+1)&1][nt][1]=*reinterpret_cast<const uint4*>(xp+16);}}const uint4 q0=qw[0][kk],q1=qw[1][kk];constexpr bool SIM=NTL==1;u32 sg0,sg80,sg1,sg81;if constexpr(S6V){if constexpr(MOE_S6OV){sg0=sg80=R6[kk];sg1=sg81=R6[4+kk];}}else{const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;sg0=(kk&1)?
scale_of<2,SIM>(sw0):scale_of<0,SIM>(sw0);sg80=(kk&1)?scale_of<3,SIM>(sw0):scale_of<1,SIM>(sw0);sg1=(kk&1)?scale_of<2,SIM>(sw1):scale_of<0,SIM>(sw1);sg81=(kk&1)?scale_of<3,SIM>(sw1):scale_of<1,SIM>(sw1);}u32 A[2][4][4];
#define MOE_DQB(...)do{if constexpr(S6V&&MOE_S6OV)dequant_o4(__VA_ARGS__);else dequant(__VA_ARGS__);}while(0)
MOE_DQB(q0.x,sg0,sg80,A[0][0][0],A[0][0][1],A[0][0][2],A[0][0][3]);MOE_DQB(q0.y,sg0,sg80,A[0][1][0],A[0][1][1],A[0][1][2],A[0][1][3]);MOE_DQB(q0.z,sg0,sg80,A[0][2][0],A[0][2][1],A[0][2][2],A[0][2][3]);MOE_DQB(q0.w,sg0,sg80,A[0][3][0],A[0][3][1],A[0][3][2],A[0][3][3]);MOE_DQB(q1.x,sg1,sg81,A[1][0][0],A[1][0][1],A[1][0][2],A[1][0][3]);MOE_DQB(q1.y,sg1,sg81,A[1][1][0],A[1][1][1],A
[1][1][2],A[1][1][3]);MOE_DQB(q1.z,sg1,sg81,A[1][2][0],A[1][2][1],A[1][2][2],A[1][2][3]);MOE_DQB(q1.w,sg1,sg81,A[1][3][0],A[1][3][1],A[1][3][2],A[1][3][3]);for(int nt=0;nt<NTL;++nt){const uint4 b0=bx[kk&1][nt][0],b1=bx[kk&1][nt][1];const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};for(int jj=0;jj<4;++jj)for(int r=0;r<2;++r)mma16816(acc[r][nt],A[r][jj][0],A[r][jj][1],A[r]
[jj][2],A[r][jj][3],B[2*jj],B[2*jj+1]);}}}DEVI u32 ds_wd(const uint4&q,int j){return j==0?q.x:(j==1?q.y:(j==2?q.z:q.w));}DEVI void ds_ints(u32 q,u32(&o)[4],int dord){if(dord==1||dord==3){}else if(dord==4){}else{o[0]=q&M_BF;o[1]=(q*c_shl[0])&M_BF;o[2]=rotl(q,10)&M_BF;o[3]=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);}}DEVI void ds_muls(const u32(&o)[4],u32 R,u32*a,int
dord){if(dord==1||dord==3){}else{a[0]=bmul2s<0>(o[0],R);a[1]=bmul2s<1>(o[1],R);a[2]=bmul2s<0>(o[2],R);a[3]=bmul2s<1>(o[3],R);}}DEVI void ds_dec(u32 q,u32 R,u32*a,int dord){if(dord==2){}else if(dord==3){}else{u32 o[4];ds_ints(q,o,dord);ds_muls(o,R,a,dord);}}template<int NTL>struct DsCarry{u32 A[2][4][4];uint4 b[NTL][2];};template<int NTL>DEVI void ds_czero(DsCarry<NTL>&c){for(
int r=0;r<2;++r)for(int j=0;j<4;++j)for(int e=0;e<4;++e)c.A[r][j][e]=0u;for(int n=0;n<NTL;++n){c.b[n][0]=make_uint4(0u,0u,0u,0u);c.b[n][1]=make_uint4(0u,0u,0u,0u);}}template<int MO,int SPL,int DEF,int NT,int NTL>DEVI void ds_cmma(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const DsCarry<NTL>&c){constexpr int J0=DEF==2?2:0;auto m1=[&](int r,int jj,int nt){const uint4 b0=c.b[nt]
[0],b1=c.b[nt][1];const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};if(SPL&&(jj&1))mma16816(acc2[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);else mma16816(acc[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);};if(MO==0||MO==1){for(int nt=0;nt<NTL;++nt)for(int jj=J0;jj<4;++jj)for(int r=0;r<2;++r)m1(r,
jj,nt);}}template<int ORD,int DORD,int SCL,int WLD,int XLD,int MO,int SPL,int DEF,int NT,int NTL>DEVI void stage_ds(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,const unsigned char*xbase,int XP,DsCarry<NTL>&cr){uint4 qw[2][4];u32 s6w0=0,s6w1=0,s6w2=0;for(int kk=0;kk<4;++kk)if(WLD==0||kk<WLD){qw[0][kk]=*reinterpret_cast<const
uint4*>(wbase+kk*512);qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);}u32 R6[8];{if(SCL!=2){s6w0=*reinterpret_cast<const u32*>(sclb);s6w1=*reinterpret_cast<const u32*>(sclb+4);s6w2=*reinterpret_cast<const u32*>(sclb+8);}if(SCL!=1)s6o_bf(s6w0,s6w1,s6w2,R6);}uint4 bx[4][NTL][2];constexpr int XA=XLD==1?4:(XLD==2?2:(XLD==3?0:1));for(int c=0;c<XA;++c)for(int nt=0;nt<
NTL;++nt){bx[c][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+c*128);bx[c][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+c*128+16);}if(DEF)ds_cmma<MO,SPL,DEF,NT,NTL>(acc,acc2,cr);u32 A[4][2][4][4];u32 Rc[4][2];auto rsel=[&](int kk,int rg)->u32{return SCL==1?Rc[kk][rg]:R6[rg*4+kk];};auto mma1=[&](int kk,int rg,int jj,int nt){if(DEF&&kk==3&&jj>=(DEF==2?2:0))return;
const uint4 b0=bx[kk][nt][0],b1=bx[kk][nt][1];const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};if(SPL&&(jj&1))mma16816(acc2[rg][nt],A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);else mma16816(acc[rg][nt],A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);};auto mmaw=[&](int kk,int rg,int jj){};
auto mmas=[&](int kk){if(MO==0){for(int nt=0;nt<NTL;++nt)for(int jj=0;jj<4;++jj)for(int r=0;r<2;++r)mma1(kk,r,jj,nt);}else if(MO==1){}else if(MO==2){}};auto dec=[&](int kk,int rg,int jj){ds_dec(ds_wd(qw[rg][kk],jj),rsel(kk,rg),A[kk][rg][jj],DORD);};auto decall=[&](int kk){if(ORD==7){}else{for(int r=0;r<2;++r)for(int jj=0;jj<4;++jj)dec(kk,r,jj);}};auto pre=[&](int kk){const int
xn=XLD==0?kk+1:(XLD==2?kk+2:(XLD==3?kk:99));if(xn<4){for(int nt=0;nt<NTL;++nt){bx[xn][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128);bx[xn][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128+16);}}};auto scl=[&](int kk){if(SCL==1){}};for(int kk=0;kk<4;++kk){pre(kk);if(ORD==0||ORD==7){scl(kk);decall(kk);mmas(kk);}}if(DEF){for(int r=0;r<2;++r)for(int j=0;j<
4;++j)for(int e=0;e<4;++e)cr.A[r][j][e]=A[3][r][j][e];for(int n=0;n<NTL;++n){cr.b[n][0]=bx[3][n][0];cr.b[n][1]=bx[3][n][1];}}}
#define MOE_DS81 100000002
#define MOE_DS82 100000012
#define MOE_DS41 0
#define MOE_DS42 0
#define MOE_DS41M1 0
#define MOE_DS42M1 0
__host__ __device__ constexpr int ds_code(int rw,int kw,int nt,int k,int mw){return(rw!=8||kw!=1)?0:(mw==1?(nt==4?(k==1?MOE_DS41M1:(k==2?MOE_DS42M1:0)):0):(nt==4?(k==1?MOE_DS41:(k==2?MOE_DS42:0)):(nt==8?(k==1?MOE_DS81:(k==2?MOE_DS82:0)):0)));}__host__ __device__ constexpr int ds_def(int c){return c>=100000000?c%10:0;}template<int C,int NT,int NTL>DEVI void stage_ds_c(float(&acc
)[2][NT][4],float(&acc2)[2][NT][4],const unsigned char*wbase,const unsigned char*sclb,const unsigned char*xbase,int XP,DsCarry<NTL>&cr){stage_ds<(C/10000000)%10,(C/1000000)%10,(C/100000)%10,(C/10000)%10,(C/1000)%10,(C/100)%10,(C/10)%10,C%10,NT,NTL>(acc,acc2,wbase,sclb,xbase,XP,cr);}template<int C,int NT,int NTL>DEVI void ds_flush(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],
const DsCarry<NTL>&cr){if constexpr(C!=0&&ds_def(C)!=0)ds_cmma<(C/100)%10,(C/10)%10,C%10,NT,NTL>(acc,acc2,cr);if constexpr(C!=0&&(C/10)%10!=0){for(int a=0;a<2;++a)for(int b=0;b<NTL;++b)for(int c=0;c<4;++c){acc[a][b][c]+=acc2[a][b][c];acc2[a][b][c]=0.f;}}}template<int NT,int NTL,bool S6V=false,bool ZP=false>DEVI void stage_compute_h(u32(&hacc)[2][NT][2],const unsigned char*wbase
,const unsigned char*sclb,const unsigned char*xbase,int XP,const unsigned char*xlast=nullptr){for(int kk=0;kk<4;++kk){}if constexpr(S6V){}else{}for(int nt=0;nt<NTL;++nt){}for(int kk=0;kk<4;++kk){if(kk<3){for(int nt=0;nt<NTL;++nt){}}if constexpr(S6V){}else{}for(int nt=0;nt<NTL;++nt){}}}DEVI void decode_item2(int item,int ntiles,int tsplit,int NRB1,int NRB2,int KS2,int KSX,int&
phase,int&tile,int&rb,int&ks,int&kss){const int n1=ntiles*NRB1;if(item<n1){phase=1;tile=item/NRB1;rb=item-tile*NRB1;ks=0;kss=1;return;}phase=2;int j=item-n1;const int na=tsplit*NRB2*KS2;if(j<na){kss=KS2;tile=j/(NRB2*KS2);j-=tile*NRB2*KS2;rb=j/KS2;ks=j-rb*KS2;}else{kss=KSX;j-=na;const int t2=j/(NRB2*KSX);j-=t2*NRB2*KSX;tile=tsplit+t2;rb=j/KSX;ks=j-rb*KSX;}}struct Params{const
u16*x;const int*ids;const float*topk_w;int M;int local_start;const u32*w13;const unsigned char*s13;const float*gs13;const u32*w2;const unsigned char*s2;const float*gs2;const float*nw1;u16*inter;float*ypart;u16*out;int*ctr;int pmax;u16*xs;float*ssq;const unsigned char*tmap;u16*yh;const unsigned char*wc13;const unsigned char*wc2;const unsigned char*wc13h;const unsigned char*wc2h;
const u32*w13h;const u32*w2h;const unsigned char*wb13;const unsigned char*wb2;};DEVI void st_bf4(u16*p,float4 v){const u32 lo=(u32)f2bf(v.x)|((u32)f2bf(v.y)<<16),hi=(u32)f2bf(v.z)|((u32)f2bf(v.w)<<16);*reinterpret_cast<uint2*>(p)=make_uint2(lo,hi);}DEVI float4 ld_bf4(const u16*p){const uint2 u=__ldcg(reinterpret_cast<const uint2*>(p));return make_float4(u2f(u.x<<16),u2f(u.x&
0xFFFF0000u),u2f(u.y<<16),u2f(u.y&0xFFFF0000u));}
#define MOE_CREG 216
#define MOE_STR2(x)#x
#define MOE_STR(x)MOE_STR2(x)
#define MOE_WGMIN 3
#define MOE_XB0V false
#define MOE_NOC false
__device__ __noinline__ void wp32_fst(const u32*bm,const u32*w13,const unsigned char*s13,const u16*x,int M,unsigned char*info,u32 st0,u32 b0,int item,int nrb1,int ns,int stage,int wb,int sb,int srg,int rgs,int xp,int cmax,int dry){const int lane=threadIdx.x&31;const bool live=dry==0;const u32 bml=bm[lane];constexpr int st_lo=0;const int c=__popc(bml);const int tile0=item/nrb1,
rb0=item-tile0*nrb1;int p0=0,mx=-1;for(int k=0;k<=tile0;++k){}const int e0=31-(mx&31);const u32 bme=__shfl_sync(0xffffffffu,bml,e0);const int n=__popc(bme);for(int st=st_lo;st<ns;++st){if(lane==0&&live){}}}
#define MP_TOK(t)(MW==64?reinterpret_cast<const int*>(P.tmap)[t]:(int)(t))
template<int RW,int NT,int KS2,int NS,int MW>__device__ __forceinline__ void moe_body(const Params&P){constexpr int KW=8/RW;constexpr bool WG4=true;
#define MOE_WARM_ALL 0
constexpr bool WARM=NT>=MOE_GATHER_MIN0||MOE_WARM_ALL;constexpr bool DEPI=KW==1&&NT<=2;
#define MOE_WSC_NT 8
constexpr bool WSC=KW==1&&NT>=MOE_WSC_NT&&!(NT==4&&MW==1&&MOE_WSC_NT==4&&!MOE_WPN_L3MV);
#define MOE_AEPI_NT 4
#define MOE_AEPI_KW2 0
constexpr bool AEPI=(KW==1||(KW==2&&MOE_AEPI_KW2))&&NT>=MOE_AEPI_NT&&!DEPI;constexpr bool ITK=AEPI&&KW==1&&NT==8;constexpr bool FSWC=AEPI;
#define MOE_GATHER_MIN 4
constexpr bool XW=false;constexpr int RB=32*RW;constexpr int RGS=RB/16;constexpr int KST=256*KW;constexpr int T=8*NT;constexpr int XP=KST*2+16;constexpr int WB=RGS*2048*KW;
#define MOE_WGMIN4 3
constexpr int WGMIN=(KW==1&&NT>=8)?MOE_WGMIN:((KW==1&&NT==4&&WG4)?MOE_WGMIN4:99);constexpr bool HASWG=WGMIN<99;constexpr bool WGSPL=false;constexpr bool F16V=false;constexpr int WGPU=1;constexpr bool F16R=false;constexpr bool F16MSV=false;
#ifdef MOE_S6
constexpr bool S6=KW==2||(KW==1&&NT>=4);
#else
constexpr bool S6=false;
#endif
constexpr int SRG=S6?192:256;constexpr int SB=RGS*SRG*KW;constexpr bool ZPV=false;constexpr int XB=HASWG?(T*XP>T*512?T*XP:T*512):T*XP;constexpr int STAGE=HASWG?(WB+SB+XB+1023)/1024*1024:(WB+SB+XB+127)/128*128;constexpr bool ITX=ITK&&MOE_IT_XSV&&!MOE_XB0V&&MW<=8&&HASWG&&WGMIN==3;constexpr int ITXOFF=WB+SB+16*XP;constexpr int NRB1=8192/RB,NRB2=4096/RB;constexpr int ST1=16/KW;
constexpr int MAXP=MW*32*8;constexpr int MAXT=32+MAXP/T;
#define MOE_KSX1 4
#define MOE_WP32_DEPN (512/RB)
#define MOE_KSX2 MOE_KSX1
constexpr int KSXK2C=KW!=2?0:(NT==1?MOE_E2_KSXNT1:MOE_E2_KSXNT2);constexpr int KSX=KW==1?(NT>=8?MOE_KSX8:(NT<=2?MOE_KSX2:MOE_KSX1)):(KSXK2C>KS2?KSXK2C:KS2);constexpr int KSM=KSX>KS2?KSX:KS2;
#define MOE_WZ_KSXR 31
#define MOE_KSXP (((MOE_WZ_KSXR)&1)?KSX:KS2)
#define MOE_KSXC (((MOE_WZ_KSXR)>>1)&1?KSX:KS2)
#define MOE_KSXE (((MOE_WZ_KSXR)>>2)&1?KSX:KS2)
#define MOE_KSXM (((MOE_WZ_KSXR)>>3)&1?KSX:KS2)
constexpr bool TILEDONE=KW<=2;constexpr bool HSPLC=false;constexpr bool HSPLP=HSPLC;constexpr bool HSPLW=HSPLC;
#define MOE_SSQ_NT 1
constexpr bool SSQ=(NT<=MOE_SSQ_NT||(KW==2&&NT<=2))&&KS2==1;constexpr bool WBLKC=KW==2&&RW==4&&MW==1&&!HSPLC;
#define MOE_WPS_SEPI_MASK 3
constexpr bool SEPIC=KW==2&&RW==4&&NT<=2&&MW==1&&!HSPLC&&!AEPI&&SSQ&&!MOE_XB0V&&((MOE_WPS_SEPI_MASK>>(NT-1))&1);
#define NBC (AEPI&&KW==1&&!XW&&!SEPIC&&!DEPI&&!MOE_XB0V&&NS<=4&&!(NT==4&&MW==1))
#define LEANC (AEPI&&KW==1&&NT>=MOE_GATHER_MIN&&!XW&&!HSPLP&&!MOE_XB0V&&!(NT==4&&MW==1&&!MOE_WPN_L3MV))
#define LEAN3C (LEANC&&WSC&&(NBC||(MOE_WPN_L3MV&&NT==4&&MW==1)))
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
#define MOE_L2_CLDV (KW==1&&NT>=4&&MW>=MOE_L2_CLMW&&LEAN3C&&!MOE_PNEXT&&MOE_PD==0)
constexpr int SEPN=NT==1?2:1;constexpr int SEPSP=NT==1?RB+4:RB;constexpr int SEPB=NT==1?(KW*T*(RB+4)*4+48+127)/128*128:0;constexpr int NSIG=4;extern __shared__ __align__(128)unsigned char smem[];constexpr bool H5=NS==5;u64*bars=reinterpret_cast<u64*>(smem);u64*epi=reinterpret_cast<u64*>(smem+(H5?80:64));u64*sfree=reinterpret_cast<u64*>(smem+(H5?112:96));StageInfo*info=
reinterpret_cast<StageInfo*>(smem+(H5?144:128));int2*sinfo=reinterpret_cast<int2*>(smem+(H5?384:320));int*scal=reinterpret_cast<int*>(smem+(H5?416:352));int*ftile=reinterpret_cast<int*>(smem+(H5?480:416));int*off=reinterpret_cast<int*>(smem+(H5?608:544));u64*rdy=reinterpret_cast<u64*>(smem+(H5?736:672));u64*rtd=reinterpret_cast<u64*>(smem+(H5?744:688));u64*plr=reinterpret_cast<
u64*>(smem+(H5?760:752));u64*eis=reinterpret_cast<u64*>(smem+(H5?752:696));float*gsm=reinterpret_cast<float*>(smem+768);u64*aq_full=reinterpret_cast<u64*>(smem+704);int*aq_slot=reinterpret_cast<int*>(smem+736);u64*xq=aq_full;u32*bm=reinterpret_cast<u32*>(smem+1024);int*wpre=reinterpret_cast<int*>(bm+32*MW);int4*tiles=reinterpret_cast<int4*>(wpre+32*MW);u16*pair_tok=
reinterpret_cast<u16*>(tiles+MAXT);signed char*lid=reinterpret_cast<signed char*>(pair_tok+MAXP);constexpr int ROUTE_BYTES=(32*MW*8+MAXT*16+MAXP*3+127)/128*128;constexpr int RPAD=(KW-1)*RW*1024*NT;unsigned char*stages=smem+(1024+ROUTE_BYTES+(2*RPAD+127)/128*128+1023)/1024*1024;const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int M=P.M;
#define HKMV (RW==8&&NT==8&&((MW==4&&((MOE_HELP_KM)&1))||(MW==8&&((MOE_HELP_KM)&2))))
unsigned char*zbase=stages+NS*STAGE;
#define PRB(k)do{}while(0)
constexpr bool EARLY=(NT==1||(NT==2&&KW==2))&&MW==1;constexpr bool PARV=true;
#define MOE_PAR_OFF 65536
constexpr int PAR_OFF=MOE_PAR_OFF,PAR_WORD=MOE_PAR_OFF+16384;int par_r=0;if(PARV&&tid==0)par_r=__ldcg(P.ctr+PAR_WORD);
#define MOE_E2_KRSV (SEPIC&&KSX>KS2&&PARV)
#define MOE_E2_KRS_NORV false
#define MOE_E2_KRS_NOEV false
int*CB=P.ctr;int4 hv0=make_int4(0,0,0,0),hv1=hv0;{const int t=(SUEPV&&warp==8)?lane:warp*32+lane;if(t<M&&(warp<8||!EARLY||(SUEPV&&warp==8))){hv0=reinterpret_cast<const int4*>(P.ids)[t*2];hv1=reinterpret_cast<const int4*>(P.ids)[t*2+1];}}const float hgs=tid<64?(tid<32?P.gs13[tid]:P.gs2[tid-32])*(FT_GSDV?1.f:256.f):0.f;for(int i=tid;i<32*MW;i+=blockDim.x)bm[i]=0u;if(tid==((KW==1
||FT_INITV||SUEPV)?352:0)){for(int s=0;s<NS;++s){mbar_init(smem_addr(&bars[s]),1);mbar_init(smem_addr(&bars[NS+s]),8);}for(int s=0;s<NSIG;++s){mbar_init(smem_addr(&epi[s]),8);mbar_init(smem_addr(&sfree[s]),1);}for(int s=0;s<NS;++s)mbar_init(smem_addr(&aq_full[s]),8);if constexpr(W0CSK){static_assert(!W0CSK||(ST1%NS==W0CSR&&(16/(KW*KS2))%NS==W0CSR&&(16/(KW*KSX))%NS==W0CSR&&!
HSPLC),"MOE_W0_CS: every item's stage count must be the same mod NS");}if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V)mbar_init(smem_addr(stages+NS*STAGE+(ZPV?1024:0)+MOE_WPA_BUFB-16),1);if constexpr(SEPIC){}if constexpr(XW)for(int s=0;s<NS;++s)mbar_init(smem_addr(&xq[s]),1);mbar_init(smem_addr(rdy),1);mbar_init(smem_addr(rtd),1);mbar_init(smem_addr(eis),1);mbar_init(smem_addr(plr),1);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");asm volatile("fence.proxy.async.shared::cta;":::"memory");}__syncthreads();if constexpr(SUEPV&&!SUEPPV){}if(warp<8||!EARLY){for(int t0=warp*32;t0<MW*32;t0+=(EARLY?8:12)*32){const int t=t0+lane;u32 em=0;if(t<M){int4 v0=hv0,v1=hv1;if(t0!=warp*32){v0=reinterpret_cast<const int4*>(P.ids)[t*2];v1=reinterpret_cast<const
int4*>(P.ids)[t*2+1];}const int ev[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};for(int j=0;j<8;++j){const int e=ev[j]-P.local_start;const bool loc=(unsigned)e<32u;lid[t*8+j]=loc?(signed char)e:(signed char)-1;em|=loc?1u<<e:0u;}}u32 mine=0;for(int e=0;e<32;++e){const u32 b=__ballot_sync(0xffffffffu,(em>>e)&1u);if(lane==e)mine=b;}bm[lane*MW+(t0>>5)]=mine;}if(tid<64)gsm[tid]=
FT_GSDV?hgs*256.f:hgs;if(PARV&&tid==0)scal[14]=par_r;if constexpr(EARLY)consumer_sync();else __syncthreads();if constexpr(PARV){const int par=scal[14];CB=P.ctr+par*PAR_OFF;int*OB=P.ctr+(1-par)*PAR_OFF;for(int i=blockIdx.x*(EARLY?256:(int)blockDim.x)+tid;i<8192+256;i+=(int)gridDim.x*(EARLY?256:(int)blockDim.x))OB[i]=0;if(!FT_PARV&&(EARLY?tid==32:(warp==9&&lane==0))){if(atomicAdd
(CB+6,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD,1-par);}if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NORV){}}
#define MOE_FSTV (NT>=MOE_GATHER_MIN&&KW==1&&NT==4&&MW==1&&!NBC&&!EARLY)
#define MOE_FSTDV false
if constexpr(MOE_FSTV&&!MOE_FSTDV){}if(warp==0){int c=0;for(int w=0;w<MW;++w){wpre[lane*MW+w]=c;c+=__popc(bm[lane*MW+w]);}const int nt=(c+T-1)/T;int rank=lane;if constexpr(NT>1&&!EARLY){{u32 gtm=0u,eqm=0xffffffffu;for(int b=9;b>=0;--b){const bool one=(c>>b)&1;const u32 B=__ballot_sync(0xffffffffu,one);if(one)eqm&=B;else{gtm|=eqm&B;eqm&=~B;}}rank=__popc(gtm)+__popc(eqm&((1u<<
lane)-1u));}
#define MOE_WPMIX_K 5
#define MOE_WPMIX_NT 8
#define MOE_WPMIX_MW 8
if constexpr(NT>=MOE_WPMIX_NT&&MW<=MOE_WPMIX_MW){const int nz=__popc(__ballot_sync(0xffffffffu,c>0));if constexpr((MOE_WPMIX)==1){const int m=nz-min((int)(MOE_WPMIX_K),nz);if(rank<m)rank=rank<(m+1)/2?2*rank:2*(m-1-rank)+1;}}}int2*rk=reinterpret_cast<int2*>(tiles);rk[rank]=make_int2(c,nt);__syncwarp();const int2 mine=rk[lane];int sc=mine.x,st=mine.y;for(int d=1;d<32;d<<=1){const
int a=__shfl_up_sync(0xffffffffu,sc,d),b=__shfl_up_sync(0xffffffffu,st,d);if(lane>=d){sc+=a;st+=b;}}__syncwarp();rk[lane]=make_int2(sc-mine.x,st-mine.y);__syncwarp();const int2 ex=rk[rank];const int o=ex.x,to=ex.y;__syncwarp();ftile[lane]=to;off[lane]=o;for(int k=0;k<nt;++k)tiles[to+k]=make_int4(lane,o+k*T,min(T,c-k*T),MOE_E2_KRSV?o+k*T+scal[11]*MAXP:0);int tot_t=nt,tot_p=c;for
(int s=16;s>0;s>>=1){tot_t+=__shfl_xor_sync(0xffffffffu,tot_t,s);tot_p+=__shfl_xor_sync(0xffffffffu,tot_p,s);}__syncwarp();if(lane==0){
#if defined(MOE_SPLW8)
const int nspl=KSX>KS2?min(tot_t,(int)ceilf((NT>=8?MOE_SPLW8:MOE_SPLW)*gridDim.x/(NRB2*KS2))):0;
#endif
const int tsplit=tot_t-nspl;scal[0]=tot_t;scal[1]=NRB1*tot_t;scal[2]=NRB1*tot_t+NRB2*KS2*tsplit+NRB2*KSX*nspl;scal[3]=tot_p;scal[4]=tsplit;scal[5]=nspl>0?tiles[tsplit].y:tot_p;}}if constexpr(EARLY)consumer_sync();else __syncthreads();if(tid==0)mbar_arrive(smem_addr(rtd));}constexpr bool GATHER=NT>=MOE_GATHER_MIN;
#define MOE_XDIR_MW 16
#define MOE_XDIRV (GATHER&&KW==1&&NT==4&&MW<=MOE_XDIR_MW)
#define MOE_XRELV (GATHER&&KW==1&&NT==4)
#define MOE_KREDV (AEPI&&!SSQ&&!SEPIC&&KW==1&&KS2==1&&KSX>KS2&&GATHER&&!GOFF)
#define MOE_KSMC (MOE_KREDV?1:KSM)
constexpr bool GOFF=false;
#define MOE_GCP_NT 1
constexpr bool GCP=GATHER&&!GOFF&&NT>=MOE_GCP_NT;if(warp<8){if constexpr(KW==1){for(int i0=tid;i0<M*8;i0+=1024){int ev[4],pv[4];for(int u=0;u<4;++u)ev[u]=i0+256*u<M*8?(int)lid[i0+256*u]:-1;for(int u=0;u<4;++u){const int t=(i0+256*u)>>3;pv[u]=0;if(ev[u]>=0){const u32 word=bm[ev[u]*MW+(t>>5)];pv[u]=off[ev[u]]+wpre[ev[u]*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));}}for(int u=0;u<4;
++u)if(ev[u]>=0)pair_tok[pv[u]]=(u16)((i0+256*u)>>3);}}else for(int i=tid;i<M*8;i+=256){}consumer_sync();if constexpr(GOFF||GCP){if(tid==0)mbar_arrive(smem_addr(plr));if constexpr(MOE_KREDV){const int nz=(scal[3]-scal[5])*1024;}const int np_all=scal[3];const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;for(int pg=pb;pg<pe;
pg+=4){for(int r=0;r<4;++r){}for(int r=0;r<4;++r){}}if constexpr(ZPV&&HASWG){for(int t=blockIdx.x;t<scal[0];t+=gridDim.x){}}}if(tid==0)mbar_arrive(smem_addr(rdy));}int ntiles=0,n1=0,total=0,tsplit=0,psplit=0;if(warp<8||!EARLY){ntiles=scal[0];n1=scal[1];total=scal[2];tsplit=scal[4];psplit=scal[5];}int*head=CB;int*done2=CB+1;int*cnt1=CB+8;int*cnt2=CB+8192;if(warp>=8){if constexpr
(SUEPPV){}asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG)";":::"memory");{}if constexpr(GCP){if(warp>=9){constexpr int RPS=XB/8192,CAP=RPS*(NS-1);const int gt=tid-288;if(lane==0)mbar_sleep(smem_addr(plr),0);__syncwarp();const int np_all=scal[3];const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;const int
ntl_all=scal[0];int tile=0;for(int q0=pb;q0<pe;q0+=CAP){const int nr=min(CAP,pe-q0);for(int i=gt;i<nr*512;i+=96){const int r=i>>9,ch=i&511;const u32 dst=smem_addr(stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192+ch*16);const u16*src=P.x+(size_t)MP_TOK(pair_tok[q0+r])*4096+ch*8;asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");}asm volatile(
"cp.async.commit_group;":::"memory");asm volatile("cp.async.wait_group 0;":::"memory");group_sync(3,96);for(int r=0;r<nr;++r){const int p=q0+r;while(tile+1<ntl_all&&tiles[tile+1].y<=p)++tile;const int ri=p-tiles[tile].y;const bool wg=HASWG&&(tiles[tile].z+7)/8>=WGMIN;const unsigned char*srow=stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192;for(int ch=gt;ch<512;ch+=96){if(wg){const int
c64=ch>>3,pc=ch&7,lc=pc^(ri&7);u32 v[4];for(int e2=0;e2<4;++e2){const int qp=lc*8+e2*2;const int jj=qp>>4,pp=qp&15;const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);v[e2]=*reinterpret_cast<const u32*>(srow+k*2);}u16*dtile=P.xs+(size_t)tile*(16/KW)*T*XP/2;*reinterpret_cast<uint4*>(dtile+((size_t)c64*T+ri)*64+pc*8)=make_uint4(v[0],v[1],v[2],v[3]);}else{unsigned char*dst=
reinterpret_cast<unsigned char*>(P.xs)+((size_t)tile*(16/KW)*T+ri)*XP;const int st=ch/(KST/8),w=ch-st*(KST/8);uint4 vv=*reinterpret_cast<const uint4*>(srow+ch*16);*reinterpret_cast<uint4*>(dst+(size_t)st*T*XP+w*16)=vv;}}}group_sync(3,96);}if constexpr(MOE_KREDV&&(((MOE_WZ_KSXR)>>4)&1)){const int nz=(scal[3]-scal[5])*1024;const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((
int)blockIdx.x+1)/(int)gridDim.x;float4*yz=reinterpret_cast<float4*>(P.ypart+(size_t)scal[5]*4096);for(int i=zb+gt;i<ze;i+=96)yz[i]=make_float4(0.f,0.f,0.f,0.f);group_sync(3,96);}asm volatile("fence.proxy.async.shared::cta;":::"memory");if(gt==0){PRB(8);red_release_add(CB+3,1);}}}if(warp>=10){if constexpr(AEPI||SEPIC){const int et=tid-320;int e2yp=0;auto epi_stores=[&](const
StageInfo&f,const float*stg,int t0,int nthr){constexpr int SP=SEPIC?SEPSP:RB+4;const int ntl=(f.n+7)>>3;const int nn=f.n;if(f.phase==1){const float gsc=gsm[f.e]*(W0SEK?64.f:1.f);const float gke=-1.4426950408889634f*gsc;const float gs2=gsc*gsc;auto swiglu2=[&](int tok,int row)->u32{float g0=0.f,g1=0.f,u0=0.f,u1=0.f;constexpr int K2A=(FSWC&&KW==1)?1:0;for(int k2=K2A;k2<KW;++k2){
const float*r=stg+(k2*T+tok)*SP+row;}if constexpr(FSWC){float e0,e1,r0,r1;if constexpr(KW==1){const float*rr=stg+tok*SP+row;const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);g0=gv.x;g1=gv.y;u0=uv.x;u1=uv.y;}asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e0):"f"(g0*gke));asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e1):"f"(g1*gke));asm(
"rcp.approx.ftz.f32 %0, %1;":"=f"(r0):"f"(1.f+e0));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r1):"f"(1.f+e1));return(u32)f2bf((g0*u0)*(gs2*r0))|((u32)f2bf((g1*u1)*(gs2*r1))<<16);}};if(HASWG&&ntl>=WGMIN){u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;const int nr=ZPV?(nn+7)&~7:nn;const int pc=t0&7,rst=nthr>>3;int c64l=(t0>>3)/nr,tok=(t0>>3)-((t0>>3)/nr)*nr;for(;c64l<RB/128;tok+=rst,
c64l+=tok>=nr?1:0,tok-=tok>=nr?nr:0){const int lc=pc^(tok&7);u32 h[4]={0u,0u,0u,0u};if(!ZPV||tok<nn){for(int e2=0;e2<4;++e2){const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);h[e2]=swiglu2(tok,16*(il>>3)+(il&7));}}const int c64g=(RB/128)*f.rb+c64l;*reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);}}else{for(int o=t0;o<nn*(RB/16);o+=nthr){
const int tok=o/(RB/16),j8=o-tok*(RB/16);u32 h[4];for(int q=0;q<4;++q)h[q]=swiglu2(tok,16*j8+2*q);const int ig=(RB/2)*f.rb+8*j8;*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+(((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=make_uint4(h[0],h[1],h[2],h[3]);}}}else{const float gsc=gsm[32+f.e]*(W0SEK?64.f:1.f);if constexpr(SSQ){const int lim=nn*(RB/4);
for(int o0=0;o0<lim;o0+=nthr){const int o=o0+t0;}}else{const bool full_k=(f.tile>=tsplit?MOE_KSXE:KS2)==1;if(full_k){for(int o=t0;o<nn*(RB/4);o+=nthr){const int tok=o/(RB/4),r4=o-tok*(RB/4);float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);for(int k2=1;k2<KW;++k2){}v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);}}else for(int o=
t0;o<nn*(RB/4);o+=nthr){const int tok=o/(RB/4),r4=o-tok*(RB/4);float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);for(int k2=1;k2<KW;++k2){}v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;if(full_k)st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(P.ypart+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),
"f"(v.y),"f"(v.z),"f"(v.w):"memory");}}}};if constexpr(SEPIC){if constexpr(EARLY&&KSX>KS2){}if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NOEV){}unsigned char*sepi0=NT==1?stages+NS*STAGE+16384:stages-16384;for(int qe=0;;++qe){const int b=qe%SEPN;const unsigned char*sb=sepi0+b*SEPB;}}int q_sig=0;u32 tmc_ph=0u;for(int qe=0;;++qe){mbar_sleep(smem_addr(&aq_full[qe%NS]),(qe/NS)&1);const int
sl=aq_slot[qe%NS];const int j=q_sig%NSIG;if(sl>=0){const StageInfo f=info[sl];if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V){unsigned char*const wbuf=stages+NS*STAGE+(ZPV?1024:0);constexpr int SP=RB+4;const float*const stg=reinterpret_cast<const float*>(stages+sl*STAGE+(ITX&&f.n<=16?ITXOFF:0)+(IT2X&&f.n<=8?IT2XOFF:0));auto wpa_g1=[&](const StageInfo&f,const float*src,int tlo,int thi){
const int nn=f.n,ntl=(nn+7)>>3;if constexpr(HKMV){const float gsc=gsm[f.e]*(ITE?64.f:1.f);const float gke=-1.4426950408889634f*gsc;const float gs2=gsc*gsc;auto sw2=[&](const float*rr)->u32{const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);const float g0=gv.x,g1=gv.y,u0=uv.x,u1=uv.y;float e0,e1,r0,r1;asm("ex2.approx.ftz.f32 %0, %1;":
"=f"(e0):"f"(g0*gke));asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e1):"f"(g1*gke));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r0):"f"(1.f+e0));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r1):"f"(1.f+e1));return(u32)f2bf((g0*u0)*(gs2*r0))|((u32)f2bf((g1*u1)*(gs2*r1))<<16);};if(HASWG&&ntl>=WGMIN){u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;const int nr=ZPV?(nn+7)&~7:nn;const int th=min(thi,nr);
const int pc=et&7,tk0=tlo+(et>>3);const int lc=pc^(tk0&7);const int rb0=16*(lc>>2)+((2*lc)&7);
#pragma unroll 1
for(int c64l=0;c64l<2;++c64l){const float*s=src+tk0*SP+128*c64l+rb0;uint4*d=reinterpret_cast<uint4*>(dt+((size_t)((RB/128)*f.rb+c64l)*T+tk0)*64+pc*8);for(int tok=tk0;tok<th;tok+=8,s+=8*SP,d+=64){u32 h[4]={0u,0u,0u,0u};if(!ZPV||tok<nn){for(int e2=0;e2<4;++e2)h[e2]=sw2(s+32*e2);}*d=make_uint4(h[0],h[1],h[2],h[3]);}}}else{const int te=min(thi,nn);const int j8=et&15,tk0=tlo+(et>>4)
;const int ig=(RB/2)*f.rb+8*j8;const float*s=src+tk0*SP+16*j8;unsigned char*d=reinterpret_cast<unsigned char*>(P.inter)+(((size_t)f.tile*(16/KW)+ig/KST)*T+tk0)*XP+(ig%KST)*2;for(int tok=tk0;tok<te;tok+=4,s+=4*SP,d+=4*XP){u32 h[4];for(int q=0;q<4;++q)h[q]=sw2(s+2*q);*reinterpret_cast<uint4*>(d)=make_uint4(h[0],h[1],h[2],h[3]);}}return;}const float gsc=gsm[f.e]*(ITE?64.f:1.f);
const float gke=-1.4426950408889634f*gsc;const float gs2=gsc*gsc;auto ld2=[&](int tok,int row)->u32{const float*rr=src+tok*SP+row;const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);const float g0=gv.x,g1=gv.y,u0=uv.x,u1=uv.y;float e0,e1,r0,r1;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e0):"f"(g0*gke));asm("ex2.approx.ftz.f32 %0, %1;":"=f"(
e1):"f"(g1*gke));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r0):"f"(1.f+e0));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r1):"f"(1.f+e1));return(u32)f2bf((g0*u0)*(gs2*r0))|((u32)f2bf((g1*u1)*(gs2*r1))<<16);};if(HASWG&&ntl>=WGMIN){u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;const int nr=ZPV?(nn+7)&~7:nn;const int len=min(thi,nr)-tlo;const int pc=et&7;for(int o=et;o<len*(RB/16);o+=64){
const int rest=o>>3,c64l=rest>=len?1:0,tok=tlo+rest-(c64l?len:0);const int lc=pc^(tok&7);u32 h[4]={0u,0u,0u,0u};if(!ZPV||tok<nn){for(int e2=0;e2<4;++e2){const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);h[e2]=ld2(tok,16*(il>>3)+(il&7));}}const int c64g=(RB/128)*f.rb+c64l;*reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);}}else{const int te=
min(thi,nn);for(int o=et+tlo*(RB/16);o<te*(RB/16);o+=64){const int tok=o/(RB/16),j8=o-tok*(RB/16);u32 h[4];for(int q=0;q<4;++q)h[q]=ld2(tok,16*j8+2*q);const int ig=(RB/2)*f.rb+8*j8;*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+(((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=make_uint4(h[0],h[1],h[2],h[3]);}}};auto wpa_g2=[&](const StageInfo&f,const
float*src,int tlo,int thi){const float gsc=gsm[32+f.e]*(ITE?64.f:1.f);const bool full_k=(f.tile>=tsplit?MOE_KSXE:KS2)==1;float*yb=P.ypart+(size_t)f.ks*P.pmax*4096+(size_t)f.p0*4096+f.rb*RB;const int te=min(thi,f.n);if constexpr(HKMV){const float*s=src+tlo*SP+4*et;if(full_k){u16*d=P.yh+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et;for(int tok=tlo;tok<te;++tok,s+=SP,d+=4096){float4 v=*
reinterpret_cast<const float4*>(s);v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;const u32 lo=(u32)f2bf(v.x)|((u32)f2bf(v.y)<<16),hi=(u32)f2bf(v.z)|((u32)f2bf(v.w)<<16);asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(d),"r"(lo),"r"(hi):"memory");}}else{float*yr=MOE_KREDV?P.ypart+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et:yb+(size_t)tlo*4096+4*et;for(int tok=tlo;tok<te;++tok,s+=SP,yr+=4096
){float4 v=*reinterpret_cast<const float4*>(s);v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;if(false){}asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(yr),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}}return;}if(full_k){for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){const int tok=o/(RB/4),r4=o-tok*(RB/4);float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*
r4);v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);}}else for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){const int tok=o/(RB/4),r4=o-tok*(RB/4);float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*r4);v.x*=gsc;v.y*=gsc;v.z*=gsc;v.w*=gsc;if(false){}asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(P.ypart+(size_t
)(f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}};int nn=f.n;const int nb=min(nn,(int)(MOE_F32T));const u32 bytes=(u32)(nb*(SP*4));const u32 cb=smem_addr(wbuf+MOE_WPA_BUFB-16);group_sync(MOE_WPA_EB,64);constexpr bool itgc=false;[[maybe_unused]]float*gscr=reinterpret_cast<float*>(const_cast<u32*>(P.w2h))+(size_t)blockIdx.x*(MOE_WPA_GSCR/4);constexpr
int eld=0;if(et==eld&&!itgc){mbar_arrive_tx(cb,bytes);asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(smem_addr(wbuf)),"r"(smem_addr(stg)),"r"(bytes),"r"(cb):"memory");if(MOE_TMGV&&nn>nb){if(TMKB(6)&&nn-nb<=nb){}else if constexpr(TMKB(1)){for(int t0=nb;t0<nn;t0+=nb){const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));asm
volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"::"l"(gscr+(size_t)(t0-nb)*SP),"r"(smem_addr(stg+t0*SP)),"r"(cbytes):"memory");}}else for(int t0=nb;t0<nn;t0+=nb){const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"::"l"(gscr+(size_t)(t0-nb)*SP),"r"(smem_addr(stg+t0*SP)),"r"(cbytes):"memory"
);}asm volatile("cp.async.bulk.commit_group;":::"memory");asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}if constexpr(MOE_TMGV){if(nn>nb)group_sync(MOE_WPA_EB,64);if constexpr(TMKB(3)){}}else{if(nn>nb){if(f.phase==1)wpa_g1(f,stg,nb,1<<20);else wpa_g2(f,stg,nb,1<<20);}}if(!itgc){mbar_wait(cb,tmc_ph);tmc_ph^=1u;}__syncwarp();if constexpr(NBC)nb_arrive(MOE_WPN_NBID+
sl,96);const float*cpy=reinterpret_cast<const float*>(wbuf);if constexpr(MOE_TMGV&&TMKB(0)){for(int t0=0;;t0+=nb){const float*ck=cpy-(size_t)t0*SP;}}else{if(f.phase==1)wpa_g1(f,cpy,0,nb);else wpa_g2(f,cpy,0,nb);}if constexpr(MOE_TMGV&&!TMKB(0))if(nn>nb){if(et==eld)asm volatile("cp.async.bulk.wait_group 0;":::"memory");for(int t0=nb;t0<nn;t0+=nb){const u32 cbytes=(u32)(min(nb,nn
-t0)*(SP*4));group_sync(MOE_WPA_EB,64);if(et==eld){mbar_arrive_tx(cb,cbytes);asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(smem_addr(wbuf)),"l"(gscr+(size_t)(t0-nb)*SP),"r"(cbytes),"r"(cb):"memory");}if constexpr(TMKB(5))mbar_wait(cb,tmc_ph);else MOE_TMGW(cb,tmc_ph);tmc_ph^=1u;const float*ck=cpy-(size_t)t0*SP;if(f.
phase==1)wpa_g1(f,ck,t0,t0+nb);else wpa_g2(f,ck,t0,t0+nb);}}}else{epi_stores(f,reinterpret_cast<const float*>(stages+(MOE_XB0V?0:sl)*STAGE),et,64);__syncwarp();if constexpr(NBC)nb_arrive(MOE_WPN_NBID+sl,96);}if(et==0){mbar_sleep(smem_addr(&sfree[j]),((q_sig/NSIG)&1)^1);sinfo[j]=make_int2(f.phase,f.phase==1?f.tile*16+f.rb*RB/512:f.tile);}}else if(et==0){mbar_sleep(smem_addr(&
sfree[j]),((q_sig/NSIG)&1)^1);sinfo[j]=make_int2(-1,0);}__syncwarp();if(lane==0)mbar_arrive_n(smem_addr(&epi[j]),4);++q_sig;if(sl<0)break;}}return;}if(warp==8){if constexpr(MOE_FSTV&&MOE_FSTDV){wp32_fst(bm,P.w13,P.s13,P.x,M,reinterpret_cast<unsigned char*>(info),smem_addr(stages),smem_addr(bars),(int)blockIdx.x,NRB1,NS,STAGE,WB,SB,SRG,RGS,XP,HASWG?8*(WGMIN-1):32,0);}const u64
pol_w=policy_evict_first();const u64 pol_x=policy_evict_last();const u32 stage0=smem_addr(stages),bars0=smem_addr(bars);int it=0;int item=0;bool gathered=false,routed=false;item=blockIdx.x;int early=0;int nb_le=-1000;u32 nb_held=0;if constexpr(EARLY&&!GATHER&&!HASWG&&!SUEPV){u32 em=0;u32 mybm=0;{for(int e=0;e<32;++e){}}const int c=__popc(mybm),ntl=(c+T-1)/T;int sc=c,stt=ntl;for
(int d=1;d<32;d<<=1){}}if constexpr(EARLY&&!SUEPV){}if constexpr(EARLY){if constexpr(SUEPV){}if constexpr(PARV){}}
#define MOE_PD 0
auto item_src=[&](int itm,const unsigned char*&w,const unsigned char*&sc,int&nrg,int&rbo,int&kc,int&ns){int ph2,tl2,ks2,kss2;};auto prefetch_stage=[&](const unsigned char*w,const unsigned char*sc,int nrg,int rbo,int kc0){for(int pc=lane;pc<KW*2;pc+=32){const int kw=pc>>1;const size_t blk=(size_t)(kc0+kw)*nrg+rbo*RGS;}};if constexpr(WARM){if(item<total&&early==0){int ph2,tl2,rb2
,ks2,kss2;decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,MOE_KSXP,ph2,tl2,rb2,ks2,kss2);if(lane==0){int4*fi=reinterpret_cast<int4*>(&info[0]);fi[0]=make_int4(-2,1,tl2,0);fi[1]=make_int4(0,0,1,tiles[tl2].z);fi[2]=make_int4(0,0,0,0);if constexpr(W0CSK&&MOE_W0_CSW==2)for(int i=0;i<NS;++i)aq_slot[i]=W0CSV(i,1);mbar_arrive(smem_addr(&bars[0]));}__syncwarp();it=1;}}
#define MOE_PNEXT 0
int pn_item=-1,pn_pack=0;for(;;){if(item>=total){const int s=it%NS;if constexpr(NBC){if(it>=NS)nb_sync(MOE_WPN_NBID+s,(LEANC?it-NS==nb_le:(nb_held>>s)&1)?96:288);}if(lane==0){info[s].item=-1;mbar_arrive(smem_addr(&bars[s]));PRB(6);}break;}int next;
#define MOE_L2_CLAIM()asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }":"=r"(next):"r"(lane),"l"(head):"memory")
if constexpr(!MOE_L2_CLDV){if constexpr(KW==2){asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }":"=r"(next):"r"(lane),"l"(head):"memory");}else asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }":"=r"(next):"r"(lane),"l"(head):"memory");}int phase,tile,rb,ks,kss;int hh=0;if(MOE_PNEXT&&
pn_item==item){}else if constexpr(MOE_KSXP==KS2){}else{decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,MOE_KSXP,phase,tile,rb,ks,kss);}const int nst=phase==1?ST1:(HSPLP&&hh?4:(kss==MOE_KSXP?16/(KW*MOE_KSXP):16/(KW*KS2)));int ccl=MOE_L2_CLDV&&nst>=MOE_L2_CLMIN?nst-1-(MOE_L2_CLD):0;if constexpr(MOE_L2_CLDV){if(ccl<=0){MOE_L2_CLAIM();ccl=1<<20;}}const int4 tl=tiles[tile];const int e
=tl.x,p0=tl.y,n=tl.z;const int nrg_tot=phase==1?512:256;const bool f16t=F16R&&HASWG&&(F16MSV||(n+7)/8>=WGMIN);const unsigned char*wsrc=reinterpret_cast<const unsigned char*>(phase==1?(f16t?P.w13h:P.w13)+(size_t)e*(8192*512):(f16t?P.w2h:P.w2)+(size_t)e*(4096*512));const unsigned char*ssrc=phase==1?P.s13+(size_t)e*(8192*SRG):P.s2+(size_t)e*(4096*SRG);const int kc_item=phase==1?0:
ks*(kss==MOE_KSXP?16/MOE_KSXP:16/KS2);u32 rmask=0;const int pkw=lane>>1;const bool pscl=lane&1;const int crg=HSPLP&&hh?RGS/2:RGS,ckw=HSPLP&&hh?4:KW,crb=rb*RGS+(HSPLP&&hh?(hh-1)*(RGS/2):0);const unsigned char*csrc=pscl?ssrc+((size_t)(kc_item+pkw)*nrg_tot+crb)*SRG:wsrc+((size_t)(kc_item+pkw)*nrg_tot+crb)*2048;u32 lrdy=0;if constexpr(LEANC){if(LEAN3C){}}const bool xdir=MOE_XDIRV&&
item==(int)blockIdx.x&&phase==1&&!(HASWG&&(n+7)/8>=WGMIN);if constexpr(LEANC)lrdy=phase==1&&gathered&&!xdir?0xffffffffu:0u;int st_first=0;for(int st=st_first;st<nst;++st,++it){if constexpr(MOE_L2_CLDV){if(st>=ccl){MOE_L2_CLAIM();ccl=1<<20;}}u32 nb_was=0;if constexpr(NBC&&LEANC){nb_was=it-NS==nb_le;if(st==nst-1)nb_le=it;}else if constexpr(NBC){}if(it<early){if constexpr(GATHER){
if(!gathered){if(lane==0){while(ld_acquire(CB+3)<(int)gridDim.x){}asm volatile("fence.proxy.async.global;":::"memory");}__syncwarp();gathered=true;}const int se=it%NS;const u32 fulle=bars0+se*8,sbe=stage0+se*STAGE;const unsigned char*xre=reinterpret_cast<const unsigned char*>(P.xs)+(size_t)tile*(16/KW)*T*XP;if(HASWG&&(n+7)/8>=WGMIN){if(lane<4)bulk_g2s(sbe+WB+SB+lane*T*128,xre+(
(size_t)(st*KW*4+lane)*T)*128,((n+7)&~7)*128,fulle,pol_x);}else if(lane==0){bulk_g2s(sbe+WB+SB,xre+(size_t)st*T*XP,n*XP,fulle,pol_x);}}continue;}const int s=it%NS;const u32 ph=(it/NS)&1;unsigned char*sbase=stages+s*STAGE;const u32 full=bars0+s*8;const int kc0=kc_item+st*(HSPLP&&hh?4:KW);if constexpr(LEAN3C){const u32 lrest3=((1u<<(nst-st))-1u)<<kc0;if((lrdy&lrest3)==lrest3){
const bool wgl=HASWG&&(n+7)/8>=WGMIN;const int nrx=phase==1?32:16;const unsigned char*wq=(phase==1?P.wc13:P.wc2)+((size_t)(e*16+kc0)*nrx+rb)*(WB+SB);const u32 wqs=KW*nrx*(WB+SB);const unsigned char*xbq=reinterpret_cast<const unsigned char*>(phase==2?P.inter:P.xs)+(size_t)tile*(16/KW)*T*XP;const unsigned char*xq=wgl?xbq+((size_t)(kc0*4)*T)*128:xbq+(size_t)(kc0/KW)*T*XP;const u32
xqs=wgl?KW*4*T*128:T*XP;const u32 xqb=wgl?((n+7)&~7)*128:n*XP;const u32 ltx3=WB+SB+(wgl?4*xqb:xqb);int sl=s,stl=st;u32 fl=full;u32 ph3=ph;for(;;){const int l4e=MOE_L2_CLDV&&ccl<nst-1?ccl:nst-1;if((MOE_WPN_L4V||NT>=8)&&stl>=NS&&stl<l4e){for(;;){asm volatile("bar.sync %0, 288;"::"r"(MOE_WPN_NBID+sl):"memory");if(elect_one()){mbar_arrive_tx(fl,ltx3);const u32 sd=stage0+sl*STAGE;
bulk_g2s(sd,wq,WB+SB,fl,pol_w);if(wgl){for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);}else{bulk_g2s(sd+WB+SB,xq,xqb,fl,pol_x);}}__syncwarp();wq+=wqs;xq+=xqs;++it;++stl;if(++sl==NS)sl=0;fl=bars0+sl*8;if(stl==l4e)break;}nb_was=0;nb_le=it;}if constexpr(MOE_L2_CLDV){if(stl>=ccl){MOE_L2_CLAIM();ccl=1<<20;}}if constexpr(NBC){if(it>=NS)nb_sync(MOE_WPN_NBID+sl,
nb_was?96:288);}if(elect_one()){if(stl==0||stl==nst-1){int4*fi=reinterpret_cast<int4*>(&info[sl]);fi[0]=make_int4(item,phase,tile,rb);fi[1]=make_int4(ks,stl,stl==nst-1,n);fi[2]=make_int4(p0,e,hh,0);}mbar_arrive_tx(fl,ltx3);const u32 sd=stage0+sl*STAGE;bulk_g2s(sd,wq,WB+SB,fl,pol_w);if(wgl){for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);}else{bulk_g2s(sd+
WB+SB,xq,xqb,fl,pol_x);}}__syncwarp();wq+=wqs;xq+=xqs;++it;if(++stl==nst)break;if(++sl==NS){sl=0;ph3^=1;}fl=bars0+sl*8;nb_was=it-NS==nb_le;if(stl==nst-1)nb_le=it;}st=nst-1;--it;continue;}}if constexpr(NBC){if(it>=NS)nb_sync(MOE_WPN_NBID+s,nb_was?96:288);}if(lane==0){{int4*fi=reinterpret_cast<int4*>(&info[s]);fi[0]=make_int4(item,phase,tile,rb);fi[1]=make_int4(ks,st,st==nst-1,n)
;fi[2]=make_int4(p0,e,hh,0);}const bool wgt=HASWG&&(n+7)/8>=WGMIN;mbar_arrive_tx(full,WB+SB+(wgt?4*((n+7)&~7)*128:(phase==2||(GATHER&&!xdir)?n*XP*(HSPLP&&hh?2:1):n*KST*2)));}__syncwarp();if constexpr(WSC){if(lane==0)bulk_g2s(stage0+s*STAGE,(phase==1?(F16R&&(F16MSV||(n+7)/8>=WGMIN)?P.wc13h:P.wc13)+((size_t)(e*16+kc0)*32+rb)*(WB+SB):(F16R&&(F16MSV||(n+7)/8>=WGMIN)?P.wc2h:P.wc2)+(
(size_t)(e*16+kc0)*16+rb)*(WB+SB)),WB+SB,full,pol_w);}if(phase==2){u32 need=((1u<<(HSPLP&&hh?4:KW))-1u)<<kc0;if((rmask&need)!=need){const bool ok=lane<16&&ld_acquire(&cnt1[tile*16+lane])>=MOE_WP32_DEPN;rmask=__ballot_sync(0xffffffffu,ok);if constexpr(LEANC)lrdy=rmask;if(lane==0)asm volatile("fence.proxy.async.global;":::"memory");}if(lane==0&&(rmask&need)!=need){for(int kw=0;kw
<(HSPLP&&hh?4:KW);++kw)while(ld_acquire(&cnt1[tile*16+kc0+kw])<MOE_WP32_DEPN){}asm volatile("fence.proxy.async.global;":::"memory");}__syncwarp();}if(phase==2||GATHER){bool xdef=false;if(phase==1&&!gathered){if(lane==0){while(ld_acquire(CB+3)<(int)gridDim.x){}asm volatile("fence.proxy.async.global;":::"memory");}__syncwarp();gathered=true;if constexpr(LEANC)lrdy=0xffffffffu;}
const unsigned char*xreg=reinterpret_cast<const unsigned char*>(phase==2?P.inter:P.xs)+(size_t)tile*(16/KW)*T*XP;if(xdef){}else if(HASWG&&(n+7)/8>=WGMIN){if(lane<4)bulk_g2s(smem_addr(sbase+WB+SB+lane*T*128),xreg+((size_t)(kc0*4+lane)*T)*128,((n+7)&~7)*128,full,pol_x);}else if(lane==0){bulk_g2s(smem_addr(sbase+WB+SB),xreg+(size_t)(kc0/KW)*T*XP,n*XP,full,pol_x);}}if constexpr(XW)
{}}if constexpr(MOE_L2_CLDV){if(ccl<(1<<20))MOE_L2_CLAIM();}item=MOE_PNEXT?pn_item:(int)gridDim.x+__shfl_sync(0xffffffffu,next,0);}return;}if(warp==9){if constexpr(EARLY&&PARV){}if constexpr(MOE_XRELV){}if constexpr(FT_PARDV){}if constexpr(FT_PARV){if constexpr(MOE_E2_KRSV&&!MOE_E2_KRS_NORV){}}if(lane==0){for(int q=0;;++q){const int j=q%NSIG;mbar_sleep_h<MOE_WPS_SSUS>(smem_addr
(&epi[j]),(q/NSIG)&1);const int2 si=sinfo[j];mbar_arrive(smem_addr(&sfree[j]));if(si.x<0)break;red_release_add(si.x==1?&cnt1[si.y]:(TILEDONE?&cnt2[si.y]:done2),HSPLW&&TILEDONE&&si.x>=2?(si.x==3?1:2):1);}}}return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG)";":::"memory");const int kw=warp%KW,rw=warp/KW;int q_item=0,q_epi=0;int q_em=0;auto post_signal=[&](
int phase,int tile,int rb){};const int g=lane>>2,tig=lane&3;
#define MOE_WOFF ((kw*RGS+rw*2)*2048+lane*16)
#define MOE_SOFF (WB+(kw*RGS+rw*2)*SRG+lane*(S6?12:8))
#define MOE_XOFF (WB+SB+g*XP+kw*512+tig*32)
float acc[2][NT][4],acc2[2][NT][4];for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}u32 hacc[2][NT][2];for(int a=0;a<2;++a)for(int b=0;b<NT;++b){hacc[a][b][0]=0u;hacc[a][b][1]=0u;}constexpr bool NW1G=SSQ&&NT==2&&KW==2&&2*RPAD>=16384&&!SEPIC;if constexpr((SSQ&&NT==1)||NW1G){}int it=0;typename wpn_cond<((MOE_W0_HPK)&4)!=0,u32,bool>
::type w0hp=0;
#define ILK (ITX&&!MOE_XB0V&&NBC&&!F16V&&!CDZK&&!W0CSK&&!W0QMK&&!SEPIC&&S6&&MOE_S6OV&&((((MOE_IL_M)>>(MW/8))&1)!=0))
#define ILB(b)((((MOE_IL_K)>>(b))&1)!=0)
if constexpr(ILK){
#if((MOE_IL_K)&1)
#else
#define IL_WOFF MOE_WOFF
#define IL_SOFF MOE_SOFF
#define IL_XOFF MOE_XOFF
#endif
int s=0,qm=0;u32 ph=0;StageInfo f;
#if((MOE_IL_K)&8192)
#else
constexpr u32 il_t=0;
#endif
mbar_wait(smem_addr(&bars[0]),0);f=info[0];int nst=(WARM&&f.item==-2)?1:(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)));
#define IL_STAGES(K)DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr;if constexpr((K)<100)ds_czero(ds_cr);for(int st=0;st<nst;++st){if(st>0){nb_arrive(MOE_WPN_NBID+s,288);if(++s==NS){s=0;ph^=1;}mbar_wait(smem_addr(&bars[s]),ph);}const unsigned char*sbase=stages+s*STAGE;const unsigned char*wbase=sbase+IL_WOFF;const unsigned char*sclb=sbase+IL_SOFF;if constexpr((K)>=100)stage_compute_wg<NT \
,(K)-100,S6,WGSPL>(acc,wbase,sclb,smem_addr(sbase+WB+SB),T);else stage_ds_c<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,wbase,sclb,sbase+IL_XOFF,XP,ds_cr);__syncwarp();}if constexpr((K)<100)ds_flush<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,ds_cr);
#define IL_ZERO(KN)_Pragma("unroll")for(int a=0;a<2;++a)_Pragma("unroll")for(int b=0;b<(ILB(10)?(KN):NT);++b)_Pragma("unroll")for(int c=0;c<4;++c)acc[a][b][c]=0.f;
#define IL_END(KN){constexpr int SP=RB+4;float*stg=reinterpret_cast<float*>(stages+s*STAGE+((KN)<=2?ITXOFF:0))+(ILB(13)?il_t:0);if constexpr((KN)>2)consumer_sync();_Pragma("unroll")for(int b=0;b<(KN);++b)_Pragma("unroll")for(int a=0;a<2;++a)_Pragma("unroll")for(int c=0;c<4;++c)stg[ILB(13)?(b*8+(c&1))*SP+16*a+8*(c>>1):(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b] \
[c];asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncwarp();if(warp==0&&lane==0)aq_slot[qm]=s;if(lane==0)mbar_arrive(w0_sa<ILB(9)>(&aq_full[qm]));if constexpr(ILB(1))qm=qm==NS-1?0:qm+1;else{if(++qm==NS)qm=0;}}
#define IL_NST()(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)))
#define IL_SAME(KN)(ILB(6)?(f.item>=0&&(unsigned)(f.n-8*((KN)-1)-1)<8u):(f.item>=0&&((f.n+7)>>3)==(KN)))
#define IL_NEXT()if(++s==NS){s=0;ph^=1;}mbar_wait(smem_addr(&bars[s]),ph);f=info[s];
#define IL_PATH(K){constexpr int KN=(K)>=100?(K)-100:(K);constexpr bool LOOP=!((K)>=100&&ILB(3))&&!ILB(11);bool wm=warm;for(;;){IL_STAGES(K)if(wm){_Pragma("unroll")for(int a=0;a<2;++a)_Pragma("unroll")for(int b=0;b<NT;++b)_Pragma("unroll")for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}__syncwarp();IL_NEXT()}else if constexpr(ILB(12)){int sn=s+1;u32 phn=ph;if(sn==NS) \
{sn=0;phn^=1;}StageInfo fn;bool rd=true;if constexpr(ILB(14))rd=mbar_test(smem_addr(&bars[sn]),phn);if(rd)fn=info[sn];IL_END(KN)IL_ZERO(KN)if constexpr(ILB(14)){if(!rd){mbar_wait(smem_addr(&bars[sn]),phn);fn=info[sn];}}s=sn;ph=phn;f=fn;}wm=false;if constexpr(!LOOP)break;else{if constexpr(ILB(7)||ILB(15))nst=IL_NST();const bool stay=IL_SAME(KN);if(ILB(4)?!__builtin_expect(stay \
,1):!stay)break;}}}
for(;;){const bool warm=WARM&&f.item==-2;if(!ILB(16)&&f.item<0&&!warm){__syncwarp();if(warp==0&&lane==0)aq_slot[qm]=-1;if(lane==0)mbar_arrive(smem_addr(&aq_full[qm]));break;}if(warm)nb_arrive(MOE_WPN_NBID+s,288);const int ntl=(f.n+7)>>3;if constexpr(ILB(5)){switch(ntl){}}else if(ntl>=WGMIN){switch(ntl){case 3:IL_PATH(103)break;case 4:IL_PATH(104)break;case 5:IL_PATH(105)break;
case 6:IL_PATH(106)break;case 7:IL_PATH(107)break;default:IL_PATH(108)break;}}else{switch(ntl){case 1:IL_PATH(1)break;default:IL_PATH(2)break;}}}if constexpr(ILB(16)){}}else for(;;){int s,ntl;u32 ph;StageInfo f;if constexpr(true){s=it%NS;ph=(it/NS)&1;if constexpr(W0HPK&&((MOE_W0_HPK)&2)!=0){}else{if(!(W0HPK&&w0hp))mbar_wait(w0_sa<W0SA(2)>(&bars[s]),ph);}f=info[s];const bool
warm=WARM&&f.item==-2;if(f.item<0&&!warm){if constexpr(SEPIC){const int b=q_epi%SEPN;}else if constexpr(AEPI){__syncwarp();if(warp==0&&lane==0)aq_slot[q_epi%NS]=-1;if(lane==0)mbar_arrive(smem_addr(&aq_full[q_epi%NS]));}else{}break;}if constexpr(NBC){if(warm)nb_arrive(MOE_WPN_NBID+s,288);}ntl=(f.n+7)>>3;const bool zpl=ZPV&&g>=f.n-8*(ntl-1);const int nst=warm?1:(f.phase==1?ST1:(f
.tile>=tsplit?16/(KW*MOE_KSXC):16/(KW*KS2)));
#define MOE_WGXV false
#define MOE_DSKV(K)((K)<100&&ds_code(RW,KW,NT,(K),MW)!=0&&S6&&MOE_S6OV&&!ZPV&&!MOE_XB0V&&!F16MSV)
#define MOE_RUN_ITEM(K)else if constexpr((K)>=100&&MOE_WGXV&&!MOE_NOC&&!MOE_XB0V){if(nst%WGPU==0){}else{MOE_RUN_ITEM_TOP(K)}}else{MOE_RUN_ITEM_TOP(K)}
#define MOE_RUN_ITEM_TOP(K)DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr;if constexpr(MOE_DSKV(K)&&ds_def(ds_code(RW,KW,NT,(K),MW))!=0)ds_czero(ds_cr);for(int st=0;st<nst;++st){if(st>0){if constexpr(NBC)nb_arrive(MOE_WPN_NBID+s,288);if(++s==NS){s=0;ph^=1;}mbar_wait(smem_addr(&bars[s]),ph);}const unsigned char*sbase=stages+s*STAGE;const unsigned char*wbase=sbase+MOE_WOFF;const unsigned \
char*sclb=sbase+MOE_SOFF;if constexpr(MOE_NOC){}else if constexpr((K)>=100){if constexpr(HASWG&&F16V)stage_compute_wgh<NT,(K)-100,S6>(hacc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);else if constexpr(HASWG)stage_compute_wg<NT,(K)-100,S6,WGSPL>(acc,wbase,sclb,smem_addr((MOE_XB0V?stages:sbase)+WB+SB),T);}else{if constexpr(F16MSV)stage_compute_h<NT,(K),S6,ZPV&&! \
MOE_XB0V>(hacc,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);else if constexpr(MOE_DSKV(K))stage_ds_c<ds_code(RW,KW,NT,(K),MW),NT,(K)>(acc,acc2,wbase,sclb,sbase+MOE_XOFF,XP,ds_cr);else stage_compute<NT,(K),S6,ZPV&&!MOE_XB0V>(acc,acc2,wbase,sclb,(MOE_XB0V?stages-WB-SB-g*XP-kw*512-tig*32+WB+SB:sbase)+ \
MOE_XOFF,XP,zpl?zbase:sbase+MOE_XOFF+((K)-1)*8*XP);}__syncwarp();}if constexpr(MOE_DSKV(K))ds_flush<ds_code(RW,KW,NT,(K),MW),NT,((K)>=1&&(K)<=4)?(K):1>(acc,acc2,ds_cr);
if constexpr(CDZK&&((MOE_CGS_DZF)&(1|8))){if constexpr((MOE_CGS_DZF)&8){for(int b=0;b<NT;++b){}}else{}}
#define CDZ_CASE(K)if constexpr(CDZK&&((MOE_CGS_DZF)&64)&&!((MOE_CGS_DZF)&8))cdz_zero<((K)>=100?(K)-100:(K)),NT>(acc);
if constexpr(W0RHK){}if(HASWG&&ntl>=WGMIN){if constexpr(HASWG){switch(ntl){case 2:if constexpr(WGMIN<=2){CDZ_CASE(102)MOE_RUN_ITEM(102)}break;case 3:if constexpr(WGMIN<=3){CDZ_CASE(103)MOE_RUN_ITEM(103)}break;case 4:if constexpr(WGMIN<=4){CDZ_CASE(104)MOE_RUN_ITEM(104)}break;case 5:if constexpr(NT>=5){CDZ_CASE(105)MOE_RUN_ITEM(105)}break;case 6:if constexpr(NT>=6){CDZ_CASE(106)
MOE_RUN_ITEM(106)}break;case 7:if constexpr(NT>=7){CDZ_CASE(107)MOE_RUN_ITEM(107)}break;default:if constexpr(NT>=8){CDZ_CASE(108)MOE_RUN_ITEM(108)}break;}}}else{
#define MOE_DEAD_ABOVE(K)if constexpr((K)<NT&&CDZK){_Pragma("unroll")for(int a=0;a<2;++a)_Pragma("unroll")for(int b=(K);b<NT;++b)_Pragma("unroll")for(int a=0;a<2;++a)_Pragma("unroll")for(int b=(K);b<NT;++b)_Pragma("unroll")for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}}
switch(ntl){case 1:CDZ_CASE(1)MOE_RUN_ITEM(1)MOE_DEAD_ABOVE(1)break;case 2:if constexpr(NT>=2){CDZ_CASE(2)MOE_RUN_ITEM(2)MOE_DEAD_ABOVE(2)}break;}}it+=nst;if constexpr(F16V){}if constexpr(S6&&MOE_S6OV&&!ITE&&!W0SEK&&!W0SXK){if(!(F16MSV||(F16V&&ntl>=WGMIN))){for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c)acc[a][b][c]*=64.f;}}if(warm){if constexpr(W0CSK&&WARM&&
MOE_W0_CSW==1){}if constexpr(CDZK&&((MOE_CGS_DZF)&32)){for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c)acc2[a][b][c]=0.f;}else for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c){acc[a][b][c]=0.f;acc2[a][b][c]=0.f;}__syncwarp();continue;}}if constexpr(SEPIC){const int b=q_epi%SEPN;unsigned char*sb=(NT==1?stages+NS*STAGE+16384:stages-16384)+b*SEPB;if
constexpr(W0ETK){const u32 wb=w0_sa<W0SA(1)>(&aq_full[2+b]);const u32 wp=((q_epi/SEPN)&1)^1;if constexpr(((MOE_W0_ETF)&2)!=0){}if constexpr(((MOE_W0_ETF)&2)==0){}}{float*stg=reinterpret_cast<float*>(sb);for(int a=0;a<2;++a)for(int b2=0;b2<NT;++b2)for(int c=0;c<4;++c)stg[(kw*T+b2*8+2*tig+(c&1))*SEPSP+16*(2*rw+a)+g+8*(c>>1)]=W0SXK?acc[a][b2][c]*64.f:acc[a][b2][c];}continue;}if
constexpr(DEPI){}else{{constexpr int SP=RB+4;const bool itxs=ITX&&ntl<=2;const bool it2xs=IT2X&&ntl==1;float*stg=reinterpret_cast<float*>(stages+(MOE_XB0V?0:(W0CSSK?NS-1:s))*STAGE+(itxs?ITXOFF:0)+(it2xs?IT2XOFF:0));if constexpr(!(ITK&&MOE_IT_BSV)&&!(IT2K&&MOE_IT2_BSV)){if(MOE_IT_XSBV||(IT2K&&MOE_IT2_XSBV)||!(itxs||it2xs))consumer_sync();}if constexpr((ITX&&(MOE_IT_XSF_M&1))||(
IT2X&&(MOE_IT_XSF_M&2))){constexpr int XG=ITX?2:1;for(int b=0;b<XG;++b)if(b<ntl)for(int a=0;a<2;++a)for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];if(!(itxs||it2xs)){for(int b=XG;b<NT;++b)if(b<ntl)for(int a=0;a<2;++a)for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];}}else for(int a=0;a<2;++a)for(int b
=0;b<NT;++b)if(NT==1||b<ntl)for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];if constexpr(AEPI){if constexpr(MOE_WPA_BUFB>0&&!MOE_XB0V&&!(ITK&&MOE_IT_BFV)&&!(IT2K&&MOE_IT2_BFV))asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncwarp();if constexpr(W0CSK){}else if(warp==0&&lane==0)aq_slot[q_epi%NS]=s;if(lane==0)mbar_arrive(w0_sa
<W0SA(4)>(&aq_full[W0QMK?q_em:q_epi%NS]));++q_epi;if constexpr(W0QMK){}}}if constexpr(!AEPI){}}if constexpr(CDZK){}else for(int a=0;a<2;++a)for(int b=0;b<NT;++b)for(int c=0;c<4;++c)acc[a][b][c]=0.f;}{float*rbuf=reinterpret_cast<float*>(stages+(AEPI?(MOE_XB0V?0:(NS-1)*STAGE)+(KW*T*(RB+4)*4+127)/128*128:0));if constexpr(!TILEDONE){}auto token_fast=[&](int t)->bool{for(int sl=0;sl
<8;++sl){}};constexpr bool DYN=!SSQ;auto claim=[&](int*ctr_word,int static_first,int static_step,int&prev)->int{if(tid==0)scal[8]=atomicAdd(ctr_word,1);consumer_sync();const int v=scal[8];consumer_sync();return v;};
#define MOE_END_RO_MW 1
#define MOE_END_ROV (KW==1&&!SSQ&&DYN&&KS2==1&&MW<=MOE_END_RO_MW)
#define MOE_E2_SPLFV (KSX>KS2)
int tprev=-1;if constexpr(!(SSQ&&MOE_E2_SPLFV)){float4 w4s[4];for(int k=0;k<4;++k)w4s[k]=*reinterpret_cast<const float4*>(P.nw1+(tid+256*k)*4);
#define MOE_E2_KN1 0
#define MOE_E2_KN4 0
#define MOE_E2_KN8 0
#define MOE_KN (KW!=1||SSQ?0:MW==1?(MOE_E2_KN1):MW==4?(MOE_E2_KN4):MW==8?(MOE_E2_KN8):0)
#define MOE_KNB(b)((((MOE_KN)>>(b))&1)!=0)
int*cbl=CB;int*const cnt2l=cbl+8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
int ci=SSQ?blockIdx.x:claim(MOE_CBL+4,blockIdx.x,gridDim.x,tprev);for(int epar=0;ci<M;epar^=1){const int t=ci;int np,pl=0,tlq=-1;float wq=0.f;{const int e=lane<8?(int)lid[t*8+lane]:-1;const u32 vm=__ballot_sync(0xffffffffu,e>=0);np=__popc(vm);int pv=0,tv=-1;float wv=0.f;if(e>=0){const u32 word=bm[e*MW+(t>>5)];const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));pv=off[
e]+pr;wv=P.topk_w[t*8+lane];tv=ftile[e]+pr/T;}const int src=lane<np?(int)__fns(vm,0,lane+1):0;pl=__shfl_sync(0xffffffffu,pv,src);wq=__shfl_sync(0xffffffffu,wv,src);tlq=__shfl_sync(0xffffffffu,tv,src);if(lane>=np)tlq=-1;}if(TILEDONE&&!MOE_END_ROV&&warp==0&&tlq>=0){const int want=NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);while(ld_relaxed(&MOE_CNT2L[tlq])<want){}(void)
ld_acquire(&MOE_CNT2L[tlq]);}if constexpr(TILEDONE&&!MOE_END_ROV)consumer_sync();int enxt=M;if(!SSQ&&DYN&&!MOE_END_ROV&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);float accv[16];for(int k=0;k<16;++k)accv[k]=0.f;if constexpr(MOE_END_ROV){
#define MOE_END_ROK 0
if constexpr(((MOE_CGS_ROK)&256)!=0){}u32 left=(1u<<np)-1u;int rnd=0;if(np==0&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);int lnr=lane;const int*pap=MOE_CNT2L;if constexpr((MOE_END_ROK)&2){}const u32 mbit=1u<<lnr;const int want0=NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);int tidr=tid;for(;;){if(warp==0){const bool mine=((MOE_END_ROK)&4)?(left&mbit)!=0u:((left>>lnr)&1u)!=0u;const int
want=((MOE_END_ROK)&8)?want0:NRB2*(tlq>=MOE_TSPL?MOE_KSXM:KS2)*(HSPLW?2:1);const int*pa=((MOE_END_ROK)&2)?pap:&MOE_CNT2L[tlq];u32 rm;do{rm=__ballot_sync(0xffffffffu,mine&&ld_relaxed(pa)>=want);}while(rm==0u&&(((MOE_CGS_ROK)&512)==0||left!=0u));if(((MOE_END_ROK)&4)?(rm&mbit)!=0u:((rm>>lnr)&1u)!=0u)(void)ld_acquire(pa);if(lane==0)scal[15]=(int)rm;}consumer_sync();u32 rmask=(u32)
scal[15];left&=~rmask;if(left==0u&&(((MOE_CGS_ROK)&512)==0||rmask!=0u)&&tid==0)enxt=atomicAdd(MOE_CBL+4,1);u32 mq=rmask;while(mq!=0u){int qv[2];qv[0]=__ffs(mq)-1;mq&=mq-1u;qv[1]=mq!=0u?__ffs(mq)-1:-1;if(mq!=0u)mq&=mq-1u;float v[2][16];float ss[2];for(int gq=0;gq<2;++gq){ss[gq]=0.f;const bool live=qv[gq]>=0;const int p=__shfl_sync(0xffffffffu,pl,live?qv[gq]:0);const int kp=p>=
MOE_PSPL?MOE_KSXM:KS2;for(int k=0;k<4;++k){const int n=(tidr+256*k)*4;float4 y=make_float4(0.f,0.f,0.f,0.f);if(live&&kp==1)y=ld_bf4(P.yh+(size_t)p*4096+n);for(int k2=0;k2<(((MOE_WZ_KSXR)>>3)&1?MOE_KSMC:1);++k2)if(live&&kp>1&&k2<kp){const float4 u=__ldcg(reinterpret_cast<const float4*>(P.ypart+((size_t)k2*P.pmax+p)*4096+n));y.x+=u.x;y.y+=u.y;y.z+=u.z;y.w+=u.w;}const float4 w=((
MOE_CGS_ROK)&2)?*reinterpret_cast<const float4*>(P.nw1+n):w4s[k];v[gq][4*k+0]=y.x*w.x;v[gq][4*k+1]=y.y*w.y;v[gq][4*k+2]=y.z*w.z;v[gq][4*k+3]=y.w*w.w;ss[gq]+=v[gq][4*k]*v[gq][4*k]+v[gq][4*k+1]*v[gq][4*k+1]+v[gq][4*k+2]*v[gq][4*k+2]+v[gq][4*k+3]*v[gq][4*k+3];}}if constexpr((MOE_CGS_ROK)&8){for(int gq=0;gq<2;++gq)for(int s2=16;s2>0;s2>>=1)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq]
,s2);}else{for(int s2=16;s2>0;s2>>=1)for(int gq=0;gq<2;++gq)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);}if(lane==0)for(int gq=0;gq<2;++gq)rbuf[(rnd&1)*32+gq*8+warp]=ss[gq];consumer_sync();for(int gq=0;gq<2;++gq){if(qv[gq]>=0){float tot=0.f;if constexpr((MOE_CGS_ROK)&64){}else{for(int w=0;w<8;++w)tot+=rbuf[(rnd&1)*32+gq*8+w];}const float gw=__shfl_sync(0xffffffffu,wq,qv[gq])
;float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*gw;for(int k=0;k<16;++k)accv[k]+=r*v[gq][k];}}++rnd;}if constexpr(((MOE_CGS_ROK)&512)!=0){if(left==0u)break;}}}else if constexpr(KW>1||KS2==1){constexpr int CG=(KSM>2||KW==1)?2:4;int rnd=0;for(int q0=0;q0<np;q0+=CG,++rnd){float v[CG][16];float ss[CG];int tidn=tid;for(int gq=0;gq<CG;++gq){ss[gq]=0.f;const int p=__shfl_sync(0xffffffffu,pl,(
q0+gq)&31);const bool live=q0+gq<np;const int kp=p>=MOE_PSPL?MOE_KSXM:KS2;for(int k=0;k<4;++k){const int n=(tidn+256*k)*4;float4 y=make_float4(0.f,0.f,0.f,0.f);if(live&&kp==1)y=ld_bf4(P.yh+(size_t)p*4096+n);for(int k2=0;k2<(((MOE_WZ_KSXR)>>3)&1?MOE_KSMC:1);++k2)if(live&&kp>1&&k2<kp){const float4 u=__ldcg(reinterpret_cast<const float4*>(P.ypart+((size_t)k2*P.pmax+p)*4096+n));y.x
+=u.x;y.y+=u.y;y.z+=u.z;y.w+=u.w;}const float4 w=w4s[k];v[gq][4*k+0]=y.x*w.x;v[gq][4*k+1]=y.y*w.y;v[gq][4*k+2]=y.z*w.z;v[gq][4*k+3]=y.w*w.w;ss[gq]+=v[gq][4*k]*v[gq][4*k]+v[gq][4*k+1]*v[gq][4*k+1]+v[gq][4*k+2]*v[gq][4*k+2]+v[gq][4*k+3]*v[gq][4*k+3];}}if constexpr(MOE_KNB(7)){for(int gq=0;gq<CG;++gq)for(int s2=16;s2>0;s2>>=1)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);}else{
for(int s2=16;s2>0;s2>>=1)for(int gq=0;gq<CG;++gq)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);}if(lane==0)for(int gq=0;gq<CG;++gq)rbuf[(rnd&1)*32+gq*8+warp]=ss[gq];consumer_sync();for(int gq=0;gq<CG;++gq){if(q0+gq<np){float tot=0.f;if constexpr(MOE_KNB(2)){}else{for(int w=0;w<8;++w)tot+=rbuf[(rnd&1)*32+gq*8+w];}const float gw=__shfl_sync(0xffffffffu,wq,(q0+gq)&31);float r=
rsqrtf(tot*(1.f/4096.f)+1e-8f)*gw;for(int k=0;k<16;++k)accv[k]+=r*v[gq][k];}}}}for(int k=0;k<4;++k){const int n=(tid+256*k)*4;const u32 lo=(u32)f2bf(accv[4*k])|((u32)f2bf(accv[4*k+1])<<16);const u32 hi=(u32)f2bf(accv[4*k+2])|((u32)f2bf(accv[4*k+3])<<16);*reinterpret_cast<uint2*>(P.out+(size_t)MP_TOK(t)*4096+n)=make_uint2(lo,hi);}if constexpr(SSQ||!DYN){}else{if(tid==0)scal[12+
epar]=enxt;consumer_sync();ci=scal[12+epar];}}}if constexpr(SSQ){int uprev=-1;for(int u=claim(CB+5,blockIdx.x,gridDim.x,uprev);u<M*4;u=claim(CB+5,blockIdx.x,gridDim.x,uprev)){const int t=u>>2,c=u&3;if constexpr(MOE_E2_SPLFV){for(int sl=0;sl<8;++sl){}}else{}int ns=0,spl_p=0;if constexpr(MOE_E2_SPLFV){int pv=0,ok=0;const u32 vm=__ballot_sync(0xffffffffu,ok);}if constexpr(
MOE_E2_SPLFV){for(int k=0;k<4;++k){}}float sv[8],sv2[8];for(int sl=0;sl<8;++sl){}for(int s2=16;s2>0;s2>>=1)for(int sl=0;sl<8;++sl)sv[sl]+=__shfl_xor_sync(0xffffffffu,sv[sl],s2);float4 a=make_float4(0.f,0.f,0.f,0.f);for(int sl=0;sl<8;++sl){}if constexpr(MOE_E2_SPLFV){}}}}if constexpr(!PARV){}}struct MpPar{const int*ids;const float*tw;int*perm;int*ids_s;float*tw_s;int*cnt;int M;
int start;};DEVI int mp_class(const int*ids,int t,int start){int lo=64,n=0;for(int j=0;j<8;++j){const u32 e=(u32)(ids[t*8+j]-start);if(e<32u){++n;lo=min(lo,(int)e);}}return n==0?64:(n==1?32+lo:lo);}extern "C" __global__ void mp_count(MpPar P){__shared__ int h[65];const int tid=threadIdx.x,t=blockIdx.x*256+tid;if(tid<65)h[tid]=0;__syncthreads();if(t<P.M)atomicAdd(&h[mp_class(P.
ids,t,P.start)],1);__syncthreads();if(tid<65)P.cnt[blockIdx.x*65+tid]=h[tid];}extern "C" __global__ void mp_place(MpPar P){__shared__ int base[65];__shared__ int tot[65];__shared__ unsigned char cl[256];const int tid=threadIdx.x,b=blockIdx.x,t=b*256+tid;if(tid<65){int before=0,all=0;for(int i=0;i<(int)gridDim.x;++i){const int c=P.cnt[i*65+tid];all+=c;if(i<b)before+=c;}tot[tid]=
all;base[tid]=before;}const int c=t<P.M?mp_class(P.ids,t,P.start):255;cl[tid]=(unsigned char)c;__syncthreads();if(t>=P.M)return;int pos=base[c];for(int i=0;i<c;++i)pos+=tot[i];for(int i=0;i<tid;++i)pos+=cl[i]==c;P.perm[pos]=t;for(int j=0;j<8;++j){P.ids_s[pos*8+j]=P.ids[t*8+j];P.tw_s[pos*8+j]=P.tw[t*8+j];}}
#define MOE_CLU_8 __cluster_dims__(1,1,1)
#define INST(RW,NT,KS2,NS,MW)extern "C" __global__ void __launch_bounds__(384,1)MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p){moe_body<RW,NT,KS2,NS,MW>(p);}
"""
MD_SRC = r"""
typedef unsigned int u32;typedef unsigned short u16;typedef unsigned long long u64;
#define MDI __device__ __forceinline__
#define MD_BLK 35840
#define MD_XB 65536
#define MD_SLOT (MD_BLK+MD_XB)
#define MD_TILEB 1048576
struct MdPar{const u16*x;const int*ids;const float*tw;u16*out;const unsigned char*wc13;const unsigned char*wc2;const float*gs13;const float*gs2;const float*nw1;int*cnt;int*tq;int*tp;int*ctr;u16*xs;u16*inter;float*Y;int M;int start;int tc;int pass;int*ti;u16*land[8];int*flg[8];int*ep;int rows;int rank;};struct MdInfo{int done,e,rb,tile,n,kc,dbase,pad;};MDI u32 md_sa(const void*p
){return(u32)__cvta_generic_to_shared(p);}MDI void md_mbar_init(u32 bar,u32 count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}MDI void md_mbar_arrive(u32 bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");}MDI void md_mbar_arrive_tx(u32 bar,u32 bytes){asm volatile(
"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}MDI void md_mbar_wait(u32 bar,u32 parity){u32 ok=0;while(!ok)asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),"r"(parity):"memory");}MDI void md_bulk(u32 dst,const void*src,u32 bytes,u32 bar){asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}MDI u16 md_f2bf(float f){u16 r;asm("cvt.rn.bf16.f32 %0, %1;":"=h"(r):"f"(f));return r;}MDI u32 md_rotl(u32 x,u32 r){u32 d;asm("shf.l.wrap.b32 %0, %1, %1, %2;":"=r"(d):"r"(x),"r"(r));return d;}MDI void md_s6o(u32 w0,u32 w1,u32 w2,u32(&R)[8])
{constexpr u32 M6=0x03F003F0u,NB=0x00F000F0u,C=0x78007800u;R[0]=(w0&M6)|C;R[4]=((w0>>6)&M6)|C;R[1]=(w1&M6)|C;R[5]=((w1>>6)&M6)|C;R[2]=(w2&M6)|C;R[6]=((w2>>6)&M6)|C;const u32 vg=((w0*16u)&NB)|((w2*256u)&~NB);R[3]=(vg&M6)|C;const u32 vh=((w1*16u)&NB)|((w2*64u)&~NB);R[7]=(vh&M6)|C;}MDI void md_dup(u32 R,u32&lo,u32&hi){asm(
"{ .reg .b16 l, h; mov.b32 {l, h}, %2; mov.b32 %0, {l, l}; mov.b32 %1, {h, h}; }":"=r"(lo),"=r"(hi):"r"(R));}MDI u32 md_mul2(u32 a,u32 b){u32 d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}MDI void md_dq(u32 q,u32 lo,u32 hi,u32(&a)[4]){constexpr u32 MB=0x81C081C0u;a[0]=md_mul2(q&MB,lo);a[1]=md_mul2((q<<4)&MB,hi);a[2]=md_mul2(md_rotl(q,10)&MB,lo);a[3]=md_mul2
(((q<<6)&0x80C080C0u)|(md_rotl(q,14)&0x01000100u),hi);}MDI u64 md_desc(u32 saddr){return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);}
#define MD_F4(a,i)"+f"(a[i][0]),"+f"(a[i][1]),"+f"(a[i][2]),"+f"(a[i][3])
#define MD_F8(a)MD_F4(a,0),MD_F4(a,1),MD_F4(a,2),MD_F4(a,3),MD_F4(a,4),MD_F4(a,5),MD_F4(a,6),MD_F4(a,7)
#define MD_WA :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
MDI void md_wgmma64(float(&acc)[8][4],const u32(&a)[4],u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, ""{%32,%33,%34,%35}, %36, p, 1, 1, 0; }":MD_F8(acc)MD_WA}MDI void md_wgmma32(float(&acc)
[8][4],const u32(&a)[4],u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }":MD_F4(acc,0),MD_F4(acc,1),MD_F4(acc,2),MD_F4(acc,3)MD_WA}MDI void md_wgmma96(float(&lo)[8][4],float(&hi)[8][4],const u32(&a)[4],u64 desc){asm
volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,""%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, ""{%48,%49,%50,%51}, %52, p, 1, 1, 0; }":MD_F8(lo),MD_F4(hi,0),MD_F4(hi,1),MD_F4(hi,2),
MD_F4(hi,3)MD_WA}MDI void md_wgmma128(float(&lo)[8][4],float(&hi)[8][4],const u32(&a)[4],u64 desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
"%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, ""{%64,%65,%66,%67}, %68, p, 1, 1, 0; }":MD_F8(lo),MD_F8(hi)MD_WA}MDI void md_pin(float(&acc)[8][4]){
#pragma unroll
for(int b=0;b<8;++b)
#pragma unroll
for(int c=0;c<4;++c)asm volatile("":"+f"(acc[b][c])::"memory");}extern "C" __global__ void md_count(MdPar P){__shared__ int h[32];const int tid=threadIdx.x,t=blockIdx.x*256+tid;if(tid<32)h[tid]=0;if(blockIdx.x==0&&tid<16)P.ctr[tid]=0;__syncthreads();if(t<P.M)for(int j=0;j<8;++j){const u32 e=(u32)(P.ids[t*8+j]-P.start);if(e<32u)atomicAdd(&h[e],1);}__syncthreads();if(tid<32)P.cnt
[blockIdx.x*32+tid]=h[tid];}extern "C" __global__ void md_place(MdPar P){__shared__ int tot[32],nxt[32],q0[32],p0[32];const int tid=threadIdx.x,b=blockIdx.x,t=b*256+tid;if(tid<32){int before=0,all=0;for(int i=0;i<(int)gridDim.x;++i){const int c=P.cnt[i*32+tid];all+=c;if(i<b)before+=c;}tot[tid]=all;nxt[tid]=before;}__syncthreads();if(tid==0){int q=0,p=0;for(int e=0;e<32;++e){q0[
e]=q;p0[e]=p;q+=((tot[e]+127)>>7)<<7;p+=tot[e];}if(b==0)P.ctr[8]=q>>7;}__syncthreads();if(t>=P.M)return;for(int j=0;j<8;++j){const u32 e=(u32)(P.ids[t*8+j]-P.start);int q=-1,p=-1;if(e<32u){const int k=atomicAdd(&nxt[e],1);q=q0[e]+k;p=p0[e]+k;}P.tq[t*8+j]=q;P.tp[t*8+j]=p;if(p>=0&&P.ti)P.ti[p]=t*8+j;}}extern "C" __global__ void md_gather(MdPar P){__shared__ int sq[32];__shared__
u32 sm;const int tid=threadIdx.x,c64=tid>>3,pc=tid&7;const int qlo=P.pass*P.tc*128,qn=P.tc*128;if(P.pass*P.tc>=P.ctr[8])return;if(tid<32){const int t=blockIdx.x*4+(tid>>3);int q=-1;if(t<P.M){q=P.tq[t*8+(tid&7)]-qlo;if(q<0||q>=qn)q=-1;}sq[tid]=q;const u32 m=__ballot_sync(0xffffffffu,q>=0);if(tid==0)sm=m;}__syncthreads();for(u32 m=sm;m;m&=m-1){const int i=__ffs(m)-1,q=sq[i];const
u16*row=P.x+(size_t)(blockIdx.x*4+(i>>3))*4096;const int tile=q>>7,ri=q&127,lc=pc^(ri&7);u32 v[4];
#pragma unroll
for(int e2=0;e2<4;++e2){const int qp=lc*8+e2*2,jj=qp>>4,pp=qp&15;const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);v[e2]=*reinterpret_cast<const u32*>(row+k);}*reinterpret_cast<uint4*>(P.xs+((size_t)tile*8192+c64*128+ri)*64+pc*8)=make_uint4(v[0],v[1],v[2],v[3]);}}struct MdFeed{int e,rb,gt,n,dbase,kc,fin,total,used[2];u32 pe[2];};extern "C" __global__ void md_comb(MdPar P){
__shared__ float red[8];__shared__ int sp[64];__shared__ u32 sm[2];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(tid<64){const int t=blockIdx.x*8+(tid>>3);const int p=t<P.M?P.tp[t*8+(tid&7)]:-1;sp[tid]=p;const u32 m=__ballot_sync(0xffffffffu,p>=0);if(lane==0)sm[warp]=m;}__syncthreads();for(int i=0;i<8;++i){const int t=blockIdx.x*8+i;if(t>=P.M)return;float acc[16];
#pragma unroll
for(int k=0;k<16;++k)acc[k]=0.f;for(u32 m=(sm[i>>2]>>(8*(i&3)))&0xFFu;m;m&=m-1){const int j=__ffs(m)-1,p=sp[i*8+j];const float4*yr=reinterpret_cast<const float4*>(P.Y+(size_t)p*4096)+tid*4;float z[16];
#pragma unroll
for(int k=0;k<4;++k){const float4 v=yr[k];z[4*k]=v.x;z[4*k+1]=v.y;z[4*k+2]=v.z;z[4*k+3]=v.w;}float ss=0.f;
#pragma unroll
for(int k=0;k<16;++k)ss+=z[k]*z[k];
#pragma unroll
for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);if(lane==0)red[warp]=ss;__syncthreads();const float all=((red[0]+red[1])+(red[2]+red[3]))+((red[4]+red[5])+(red[6]+red[7]));__syncthreads();const float rs=1.f/sqrtf(all*(1.f/4096.f)+1e-8f),w=P.tw[t*8+j];
#pragma unroll
for(int k=0;k<16;++k)acc[k]+=z[k]*rs*w;}u16 o[16];
#pragma unroll
for(int k=0;k<16;++k)o[k]=md_f2bf(acc[k]);uint4*dst=reinterpret_cast<uint4*>(P.out+(size_t)t*4096)+tid*2;dst[0]=make_uint4(o[0]|((u32)o[1]<<16),o[2]|((u32)o[3]<<16),o[4]|((u32)o[5]<<16),o[6]|((u32)o[7]<<16));dst[1]=make_uint4(o[8]|((u32)o[9]<<16),o[10]|((u32)o[11]<<16),o[12]|((u32)o[13]<<16),o[14]|((u32)o[15]<<16));}}extern "C" __global__ void md_sig(MdPar P){const int lane=
threadIdx.x;const int e=*P.ep+1;__syncwarp();if(lane==0)*P.ep=e;__threadfence_system();if(lane<8)asm volatile("st.release.sys.global.b32 [%0], %1;"::"l"(P.flg[lane]+P.rank),"r"(e):"memory");}extern "C" __global__ void __launch_bounds__(256)md_own(MdPar P){__shared__ float red[8][8];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,tl=blockIdx.x;const int e=*P.ep;if(warp==0){if(
lane<8){const int*fl=P.flg[P.rank]+lane;u64 t0=0;int v;for(;;){asm volatile("ld.acquire.sys.global.b32 %0, [%1];":"=r"(v):"l"(fl):"memory");if(v==e)break;u64 now;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));if(t0==0)t0=now;else if(now-t0>120000000000ull)__trap();__nanosleep(200);}}__syncwarp();}__syncthreads();const uint4*src=reinterpret_cast<const uint4*>(P.land[P.rank
]+(size_t)tl*8*4096)+tid*2;uint4 q[8][2];
#pragma unroll
for(int j=0;j<8;++j){q[j][0]=__ldcg(src+j*512);q[j][1]=__ldcg(src+j*512+1);}float ss[8];
#pragma unroll
for(int j=0;j<8;++j){const u32 w[8]={q[j][0].x,q[j][0].y,q[j][0].z,q[j][0].w,q[j][1].x,q[j][1].y,q[j][1].z,q[j][1].w};float s=0.f;
#pragma unroll
for(int k=0;k<8;++k){const float lo=__uint_as_float(w[k]<<16),hi=__uint_as_float(w[k]&0xFFFF0000u);s+=lo*lo;s+=hi*hi;}
#pragma unroll
for(int o=16;o>0;o>>=1)s+=__shfl_xor_sync(0xffffffffu,s,o);ss[j]=s;}if(lane==0){
#pragma unroll
for(int j=0;j<8;++j)red[warp][j]=ss[j];}__syncthreads();float acc[16];
#pragma unroll
for(int k=0;k<16;++k)acc[k]=0.f;const float*tw=P.tw+(size_t)(P.rank*P.rows+tl)*8;
#pragma unroll
for(int j=0;j<8;++j){const float all=((red[0][j]+red[1][j])+(red[2][j]+red[3][j]))+((red[4][j]+red[5][j])+(red[6][j]+red[7][j]));const float rs=1.f/sqrtf(all*(1.f/4096.f)+1e-8f),w=tw[j];const u32 b[8]={q[j][0].x,q[j][0].y,q[j][0].z,q[j][0].w,q[j][1].x,q[j][1].y,q[j][1].z,q[j][1].w};
#pragma unroll
for(int k=0;k<8;++k){acc[2*k]+=__uint_as_float(b[k]<<16)*rs*w;acc[2*k+1]+=__uint_as_float(b[k]&0xFFFF0000u)*rs*w;}}u16 o[16];
#pragma unroll
for(int k=0;k<16;++k)o[k]=md_f2bf(acc[k]);uint4*dst=reinterpret_cast<uint4*>(P.out+(size_t)tl*4096)+tid*2;dst[0]=make_uint4(o[0]|((u32)o[1]<<16),o[2]|((u32)o[3]<<16),o[4]|((u32)o[5]<<16),o[6]|((u32)o[7]<<16));dst[1]=make_uint4(o[8]|((u32)o[9]<<16),o[10]|((u32)o[11]<<16),o[12]|((u32)o[13]<<16),o[14]|((u32)o[15]<<16));}
#define MD3_STR2(x)#x
#define MD3_STR(x)MD3_STR2(x)
#ifndef MD3_CREG
#define MD3_CREG 224
#endif
#ifndef MD3_PREG
#define MD3_PREG 56
#endif
struct Md3Par:MdPar{float*scr;};MDI void md3_hsync(){asm volatile("bar.sync 2, 128;":::"memory");}MDI void md3_lwait(u32 bar,u32 parity){md_mbar_wait(bar,parity);}template<int PH>MDI void md3_feed(const MdPar&P,MdFeed*fd,MdInfo*info,u64*bars,unsigned char*slots,const int*tot,const int*t0,const int*d0,const int*ic,int t){constexpr int NRB=PH==1?32:16;const int w0=P.pass*P.tc;if(
fd->kc==16){const int c=fd->total>0?atomicAdd(P.ctr+2*P.pass+(PH-1),1):0;if(c>=fd->total){fd->fin=1;info[t].done=1;md_mbar_arrive(md_sa(&bars[t]));return;}int e=0;while(ic[e+1]*NRB<=c)++e;const int nte=ic[e+1]-ic[e],rem=c-ic[e]*NRB;const int tt=rem%nte,rbx=rem/nte;const int gt=max(t0[e],w0)+tt,tl=gt-t0[e];fd->e=e;fd->rb=rbx;fd->gt=gt-w0;fd->n=min(128,tot[e]-tl*128);fd->dbase=d0
[e]+tl*128;fd->kc=0;}const int kc=fd->kc++;MdInfo f;f.done=0;f.e=fd->e;f.rb=fd->rb;f.tile=fd->gt;f.n=fd->n;f.kc=kc;f.dbase=fd->dbase;f.pad=0;info[t]=f;const unsigned char*wsrc=(PH==1?P.wc13:P.wc2)+(((size_t)f.e*16+kc)*NRB+f.rb)*MD_BLK;const unsigned char*xsrc=reinterpret_cast<const unsigned char*>(PH==1?P.xs:P.inter)+(size_t)f.tile*MD_TILEB+kc*MD_XB;const u32 bar=md_sa(&bars[t]
),dst=md_sa(slots+t*MD_SLOT);md_mbar_arrive_tx(bar,MD_BLK+MD_XB);md_bulk(dst,wsrc,MD_BLK,bar);md_bulk(dst+MD_BLK,xsrc,MD_XB,bar);}template<int PH>MDI void md3_dump(const float(&aL)[2][8][4],const float(&aH)[2][8][4],float*scr,int warp,int lane,bool wide){float4*s4=reinterpret_cast<float4*>(scr);const int r=lane>>2,cb=lane&3;
#pragma unroll
for(int a2=0;a2<2;++a2){
#pragma unroll
for(int j=0;j<8;++j){int lo,hi;if constexpr(PH==1){const int pos=((r>>1)*4+cb)*8+(warp&3)*2+(r&1);lo=((((warp>>2)*2+a2)*2)*8+j)*128+pos;hi=lo+8*128;}else{const int pos=cb*8+r;lo=((warp*2+a2)*16+j)*32+pos;hi=lo+8*32;}s4[lo]=make_float4(aL[a2][j][0],aL[a2][j][1],aL[a2][j][2],aL[a2][j][3]);if(wide)s4[hi]=make_float4(aH[a2][j][0],aH[a2][j][1],aH[a2][j][2],aH[a2][j][3]);}}}MDI void
md3_work1(const MdPar&P,const MdInfo&f,const float*scr,int wt){const float G=P.gs13[f.e]*16384.f;uint4*dst=reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+(size_t)f.tile*MD_TILEB+f.rb*32768);const float4*s4=reinterpret_cast<const float4*>(scr);const int npair=f.n>64?64:32;for(int v=wt;v<1024;v+=96){const int cl=v>>9,rp=(v>>3)&63,lc=v&7;if(rp>=npair)continue;
const int half=rp>>5,j=(rp>>2)&7,cb=rp&3,ri=2*rp;float4 a[8];const float4*u8=s4+((((cl*2+(lc>>2))*2+half)*8+j)*128+((lc&3)*4+cb)*8);
#pragma unroll
for(int w8=0;w8<8;++w8)a[w8]=u8[w8];u32 o0[4],o1[4];
#pragma unroll
for(int p=0;p<4;++p){u32 k0=0u,k1=0u;
#pragma unroll
for(int b=0;b<2;++b){const float4 q=a[2*p+b];const float g0=q.x*G,u0=q.z*G,g1=q.y*G,u1=q.w*G;k0|=(u32)md_f2bf(g0/(1.f+__expf(-g0))*u0)<<(16*b);k1|=(u32)md_f2bf(g1/(1.f+__expf(-g1))*u1)<<(16*b);}o0[p]=k0;o1[p]=k1;}dst[(cl*128+ri)*8+(lc^(ri&7))]=make_uint4(o0[0],o0[1],o0[2],o0[3]);dst[(cl*128+ri+1)*8+(lc^((ri+1)&7))]=make_uint4(o1[0],o1[1],o1[2],o1[3]);}}MDI void md3_work2(const
MdPar&P,const MdInfo&f,const float*scr,int wt){const float G=P.gs2[f.e]*16384.f;float*Yb=P.Y+(size_t)f.dbase*4096+f.rb*256;const float*nw=P.nw1+f.rb*256;const float4*s4=reinterpret_cast<const float4*>(scr);for(int v=wt;v<2048;v+=96){const int tp=v>>5,blk=(v>>1)&15,r0=4*(v&1),tok=2*tp;if(tok>=f.n)continue;const int half=tp>>5,j=(tp>>2)&7,cb=tp&3,row=blk*16+r0;float4 a[4];
#pragma unroll
for(int k=0;k<4;++k)a[k]=s4[((blk*2+half)*8+j)*32+cb*8+r0+k];const float4 n0=*reinterpret_cast<const float4*>(nw+row),n1=*reinterpret_cast<const float4*>(nw+row+8);float4*y0=reinterpret_cast<float4*>(Yb+(size_t)tok*4096);y0[row>>2]=make_float4(a[0].x*G*n0.x,a[1].x*G*n0.y,a[2].x*G*n0.z,a[3].x*G*n0.w);y0[(row+8)>>2]=make_float4(a[0].z*G*n1.x,a[1].z*G*n1.y,a[2].z*G*n1.z,a[3].z*G*
n1.w);if(tok+1<f.n){float4*y1=reinterpret_cast<float4*>(Yb+(size_t)(tok+1)*4096);y1[row>>2]=make_float4(a[0].y*G*n0.x,a[1].y*G*n0.y,a[2].y*G*n0.z,a[3].y*G*n0.w);y1[(row+8)>>2]=make_float4(a[0].w*G*n1.x,a[1].w*G*n1.y,a[2].w*G*n1.z,a[3].w*G*n1.w);}}}MDI u32 md_pk(float lo,float hi){return(u32)md_f2bf(lo)|((u32)md_f2bf(hi)<<16);}MDI void md3_work2p(const MdPar&P,const MdInfo&f,
const float*scr,int wt){const float G=P.gs2[f.e]*16384.f;const float*nw=P.nw1+f.rb*256;const float4*s4=reinterpret_cast<const float4*>(scr);const int odd=wt&1;for(int v=wt;v<2048;v+=96){const int tp=v>>5,blk=(v>>1)&15,r0=4*(v&1),tok=2*tp;if(tok>=f.n)continue;const int half=tp>>5,j=(tp>>2)&7,cb=tp&3,row=blk*16+r0;const bool live=tok+odd<f.n;const int t8=P.ti[f.dbase+tok+(live?
odd:0)];float4 a[4];
#pragma unroll
for(int k=0;k<4;++k)a[k]=s4[((blk*2+half)*8+j)*32+cb*8+r0+k];const float4 n0=*reinterpret_cast<const float4*>(nw+row),n1=*reinterpret_cast<const float4*>(nw+row+8);const u32 pt0=md_pk(a[0].x*G*n0.x,a[1].x*G*n0.y),pt1=md_pk(a[2].x*G*n0.z,a[3].x*G*n0.w);const u32 qt0=md_pk(a[0].z*G*n1.x,a[1].z*G*n1.y),qt1=md_pk(a[2].z*G*n1.z,a[3].z*G*n1.w);const u32 pn0=md_pk(a[0].y*G*n0.x,a[1].y
*G*n0.y),pn1=md_pk(a[2].y*G*n0.z,a[3].y*G*n0.w);const u32 qn0=md_pk(a[0].w*G*n1.x,a[1].w*G*n1.y),qn1=md_pk(a[2].w*G*n1.z,a[3].w*G*n1.w);const u32 mp0=odd?pn0:pt0,mp1=odd?pn1:pt1,mq0=odd?qn0:qt0,mq1=odd?qn1:qt1;const u32 rp0=__shfl_xor_sync(0xffffffffu,odd?pt0:pn0,1),rp1=__shfl_xor_sync(0xffffffffu,odd?pt1:pn1,1);const u32 rq0=__shfl_xor_sync(0xffffffffu,odd?qt0:qn0,1),rq1=
__shfl_xor_sync(0xffffffffu,odd?qt1:qn1,1);if(live){const int t=t8>>3,d=t/P.rows,tl=t-d*P.rows;uint4*dst=reinterpret_cast<uint4*>(P.land[d]+((size_t)(tl*8+(t8&7))*4096+f.rb*256+blk*16));dst[0]=odd?make_uint4(rp0,rp1,mp0,mp1):make_uint4(mp0,mp1,rp0,rp1);dst[1]=odd?make_uint4(rq0,rq1,mq0,mq1):make_uint4(mq0,mq1,rq0,rq1);}}}MDI void md5_unpack(u32(&A)[2][4][4],const unsigned char*
wb,const u32(&R6)[8],int kk){const uint4 q0=*reinterpret_cast<const uint4*>(wb+kk*512),q1=*reinterpret_cast<const uint4*>(wb+2048+kk*512);u32 l0,h0,l1,h1;md_dup(R6[kk],l0,h0);md_dup(R6[4+kk],l1,h1);md_dq(q0.x,l0,h0,A[0][0]);md_dq(q0.y,l0,h0,A[0][1]);md_dq(q0.z,l0,h0,A[0][2]);md_dq(q0.w,l0,h0,A[0][3]);md_dq(q1.x,l1,h1,A[1][0]);md_dq(q1.y,l1,h1,A[1][1]);md_dq(q1.z,l1,h1,A[1][2]);
md_dq(q1.w,l1,h1,A[1][3]);}MDI void md5_scales(const unsigned char*sc,u32(&R6)[8]){const u32 s0=*reinterpret_cast<const u32*>(sc),s1=*reinterpret_cast<const u32*>(sc+4),s2=*reinterpret_cast<const u32*>(sc+8);md_s6o(s0,s1,s2,R6);}template<int NL,int NH>MDI void md5_issue(float(&aL)[2][8][4],float(&aH)[2][8][4],const u32(&A)[2][4][4],u32 xaddr,int kk){asm volatile(
"wgmma.fence.sync.aligned;":::"memory");const u64 d0=md_desc(xaddr+kk*16384);
#pragma unroll
for(int jj=0;jj<4;++jj){
#pragma unroll
for(int r=0;r<2;++r){if constexpr(NH==64)md_wgmma128(aL[r],aH[r],A[r][jj],d0+2*jj);else if constexpr(NH==32)md_wgmma96(aL[r],aH[r],A[r][jj],d0+2*jj);else if constexpr(NL==64)md_wgmma64(aL[r],A[r][jj],d0+2*jj);else md_wgmma32(aL[r],A[r][jj],d0+2*jj);}}asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}template<int NL,int NH>MDI void md5_item(float(&aL)[2][8][4],float(&
aH)[2][8][4],unsigned char*slots,u64*bars,int&s,u32(&pf)[2],int warp,int lane){u32 A2[2][2][4][4];u32 R6[8];const unsigned char*wb=slots+s*MD_SLOT+warp*4096+lane*16;md5_scales(slots+s*MD_SLOT+32768+warp*384+lane*12,R6);md5_unpack(A2[0],wb,R6,0);for(int st=0;st<16;++st){const u32 xa=md_sa(slots+s*MD_SLOT+MD_BLK);
#pragma unroll
for(int kk=0;kk<4;++kk){md5_issue<NL,NH>(aL,aH,A2[kk&1],xa,kk);asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");if(kk<3)md5_unpack(A2[(kk+1)&1],wb,R6,kk+1);}if(st<15){const int s2=s^1;md_mbar_wait(md_sa(&bars[s2]),pf[s2]);pf[s2]^=1u;const unsigned char*wb2=slots+s2*MD_SLOT+warp*4096+lane*16;md5_scales(slots+s2*MD_SLOT+32768+warp*384+lane*12,R6);md5_unpack(A2[0],wb2,
R6,0);asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");__syncwarp();if(lane==0)md_mbar_arrive(md_sa(&bars[2+s]));s=s2;wb=wb2;}else{asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}}md_pin(aL[0]);md_pin(aL[1]);if constexpr(NH>0){md_pin(aH[0]);md_pin(aH[1]);}}template<int PH,bool PS=false>MDI void md5_body(const Md3Par&P){extern __shared__ __align__(1024)
unsigned char smem[];u64*bars=reinterpret_cast<u64*>(smem);MdInfo*info=reinterpret_cast<MdInfo*>(smem+64);int*tot=reinterpret_cast<int*>(smem+128);int*t0=tot+32;int*d0=tot+66;int*ic=tot+100;MdFeed*fd=reinterpret_cast<MdFeed*>(smem+768);MdInfo*epi=reinterpret_cast<MdInfo*>(smem+832);MdInfo*sv=reinterpret_cast<MdInfo*>(smem+864);int*cmd=reinterpret_cast<int*>(smem+928);unsigned
char*slots=smem+1024;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;if(P.pass*P.tc>=P.ctr[8])return;if(tid<32){const int nb=(P.M+255)>>8;int a=0;for(int b=0;b<nb;++b)a+=P.cnt[b*32+tid];tot[tid]=a;}if(tid==0){md_mbar_init(md_sa(&bars[0]),1);md_mbar_init(md_sa(&bars[1]),1);md_mbar_init(md_sa(&bars[2]),8);md_mbar_init(md_sa(&bars[3]),8);md_mbar_init(md_sa(&bars[4]),8);
md_mbar_init(md_sa(&bars[5]),3);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();if(tid==0){const int w0=P.pass*P.tc,w1=w0+P.tc;int t=0,d=0,c=0;for(int e=0;e<32;++e){const int nt=(tot[e]+127)>>7;t0[e]=t;d0[e]=d;ic[e]=c;const int lo=max(t,w0),hi=min(t+nt,w1);c+=max(0,hi-lo);t+=nt;d+=tot[e];}t0[32]=t;d0[32]=d;ic[32]=c;fd->kc=16;fd->fin=0;fd->total=
c*(PH==1?32:16);fd->used[0]=fd->used[1]=0;fd->pe[0]=fd->pe[1]=0u;*reinterpret_cast<int*>(smem+1008)=0;}__syncthreads();float*scr=P.scr+(size_t)blockIdx.x*32768;if(warp>=8){asm volatile("setmaxnreg.dec.sync.aligned.u32 " MD3_STR(MD3_PREG)";":::"memory");const bool lead=tid==256;int t=0,st=0,last0=0,last1=0;u32 pd=0u;for(;;){if(lead){if(st)*cmd=-1;else{int trig=0;while(!trig&&!st
){if(fd->used[t]){md3_lwait(md_sa(&bars[2+t]),fd->pe[t]);fd->pe[t]^=1u;if(t?last1:last0){md3_lwait(md_sa(&bars[4]),pd);pd^=1u;*epi=sv[t];if(t)last1=0;else last0=0;trig=1;}}fd->used[t]=1;md3_feed<PH>(P,fd,info,bars,slots,tot,t0,d0,ic,t);if(fd->fin){const int o=t^1;if(!trig&&fd->used[o]&&(o?last1:last0)){md3_lwait(md_sa(&bars[2+o]),fd->pe[o]);md3_lwait(md_sa(&bars[4]),pd);*epi=sv
[o];trig=1;}st=1;}else{if(info[t].kc==15){sv[t]=info[t];if(t)last1=1;else last0=1;}t^=1;}}*cmd=trig?1:-1;}}md3_hsync();if(*cmd<0)break;if(warp>=9){const MdInfo f=*epi;if constexpr(PH==1)md3_work1(P,f,scr,tid-288);else if constexpr(PS)md3_work2p(P,f,scr,tid-288);else md3_work2(P,f,scr,tid-288);__syncwarp();if(lane==0)md_mbar_arrive(md_sa(&bars[5]));}}if constexpr(PS)if(warp>=9)
__threadfence_system();return;}asm volatile("setmaxnreg.inc.sync.aligned.u32 " MD3_STR(MD3_CREG)";":::"memory");float aL[2][8][4],aH[2][8][4];int s=0,nd=0;u32 pf[2]={0u,0u};u32 pk=0u;for(;;){md_mbar_wait(md_sa(&bars[s]),pf[s]);pf[s]^=1u;if(info[s].done)break;const int n=info[s].n;
#pragma unroll
for(int b=0;b<8;++b)
#pragma unroll
for(int c=0;c<4;++c){aL[0][b][c]=0.f;aL[1][b][c]=0.f;aH[0][b][c]=0.f;aH[1][b][c]=0.f;}if(n>96)md5_item<64,64>(aL,aH,slots,bars,s,pf,warp,lane);else if(n>64)md5_item<64,32>(aL,aH,slots,bars,s,pf,warp,lane);else if(n>32)md5_item<64,0>(aL,aH,slots,bars,s,pf,warp,lane);else md5_item<32,0>(aL,aH,slots,bars,s,pf,warp,lane);if(nd){md_mbar_wait(md_sa(&bars[5]),pk);pk^=1u;}nd=1;md3_dump
<PH>(aL,aH,scr,warp,lane,n>64);__syncwarp();if(lane==0){md_mbar_arrive(md_sa(&bars[2+s]));md_mbar_arrive(md_sa(&bars[4]));}s^=1;}}extern "C" __global__ void __launch_bounds__(384,1)md5_gemm1(Md3Par P){md5_body<1>(P);}extern "C" __global__ void __launch_bounds__(384,1)md5_gemm2(Md3Par P){md5_body<2>(P);}extern "C" __global__ void __launch_bounds__(384,1)md5_gemm2p(Md3Par P){
md5_body<2,true>(P);}
"""
SMEM_PAD = {}
HSPL = False
XB0 = False
WG4 = True
def _has_wg(rw, nt):
    return rw == 8 and nt >= (4 if WG4 else 8)
S6 = True
S6_ON = True
S6_KW1 = False
S6_WG = False
def _s6_cfg(rw, nt, mw=0):
    if not S6 or (rw == 2 and nt == 1 and mw == 1):
        return False
    if S6_WG and nt < 8:
        return True
    if rw == 8 and nt >= 4:
        return True
    return rw == 4 or (S6_KW1 and not _has_wg(rw, nt))
def _stage_bytes(rw, nt, mw=0):
    kw = 8 // rw
    rgs = 2 * rw
    wb, sb = rgs * 2048 * kw, rgs * (192 if _s6_cfg(rw, nt, mw) else 256) * kw
    xb = 8 * nt * (256 * kw * 2 + 16)
    if HSPL and kw == 2 and rw == 4 and nt == 1:
        xb *= 2
    if XB0:
        return (wb + sb + 1023) // 1024 * 1024 if _has_wg(rw, nt) else (wb + sb + 127) // 128 * 128
    if _has_wg(rw, nt):
        return (wb + sb + max(xb, 8 * nt * 512) + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128
def _wpa_bufb(rw, nt, mw):
    if rw != 8:
        return 0
    if nt == 4:
        return 16384 if mw == 1 else (15360 if mw == 2 else (13312 if mw <= 4 else 0))
    if nt == 8:
        return 13312 if mw <= 8 else 0
    return 0
def _smem_bytes(rw, nt, ns, mw):
    kw = 8 // rw
    t = 8 * nt
    maxp = mw * 32 * 8
    maxt = 32 + maxp // t
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    nw1s = 16384 if nt == 1 else 0
    if rw == 4 and nt == 1 and mw == 1:
        nw1s += 2 * ((2 * 8 * 132 * 4 + 48 + 127) // 128 * 128)
    pad = SMEM_PAD.get(f"{rw},{nt}", 0) if isinstance(SMEM_PAD, dict) else 0
    zpad = _wpa_bufb(rw, nt, mw)
    return (1024 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024 + ns * _stage_bytes(rw, nt, mw) + nw1s + pad + zpad
class _Cuda:
    def __init__(self, src):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode()
        opts = [arch, b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, "nvrtcGetCUBIN")
        err, self.module = driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        self.funcs = {}
    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")
    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            self._check(err, f"cuModuleGetFunction({name})")
            if smem > 48 * 1024:
                (err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                self._check(err, "cuFuncSetAttribute")
            self.funcs[name] = f
        return self.funcs[name]
    def launch(self, name, grid, block, smem, params):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        (err,) = self.driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        self._check(err, f"launch {name}")
class _ParamsC(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p), ("M", ctypes.c_int), ("local_start", ctypes.c_int), ("w13",
     ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p), ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1",
     ctypes.c_void_p), ("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p), ("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs",
     ctypes.c_void_p), ("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p), ("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p), ("wc13h",
     ctypes.c_void_p), ("wc2h", ctypes.c_void_p), ("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p), ("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p),]
_POS = [[(15, 8, 7, 6), (31, 24, 23, 22)], [(11, 4, 3, 2), (27, 20, 19, 18)], [(5, 30, 29, 28), (21, 14, 13, 12)], [(9, 26, 1, 0), (25, 10, 17, 16)],]
def _gate_up_rows(device):
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()
def _repack(packed, sf, rows=None, pos=None):
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2
        sgn, m2, m1, m0 = (pos or _POS)[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(torch.int32).view(-1, 2)[:, 0].contiguous()
    s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return words, s
def _par_off():
    import re
    m = re.search(r"#define MOE_PAR_OFF (\d+)\n", CUDA_SRC)
    return int(m.group(1)) if m else 65536
_MODS = {}
_FAST = False
def _pack_s6o(s):
    b = s.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])
    (al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
    (el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
    w0 = (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
    w1 = (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
    w2 = (el << 4) | (eh << 20) | (fl << 10) | (fh << 26) | (gl >> 4) | ((hl >> 4) << 2) | ((gh >> 4) << 16) | ((hh >> 4) << 18)
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(count, -1).view(torch.uint8)
def _fast_scales_ok(*scales):
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x08) & (b <= 0x7E)) | (b == 0)).all()):
            return False
    return True
def _name(cfg):
    return "moe_" + "_".join(str(v) for v in cfg)
assert "#define MOE_S6O\n" in CUDA_SRC and "#define MOE_S6X" in CUDA_SRC and "#define MOE_WPA_TMG" in CUDA_SRC
RW, NT, KS2 = 8, 8, 1
_CFGS = {}
_WS = {}
def _mw(M):
    return 1 << (((M + 31) // 32) - 1).bit_length()
def _kernel_cfg(M):
    mw = _mw(M)
    ns = NS_MAX
    while ns > 2 and _smem_bytes(RW, NT, ns, mw) > SMEM_MAX:
        ns -= 1
    return RW, NT, KS2, ns, mw
def _all_cfgs():
    return sorted({_kernel_cfg(M) for M in (32, 64, 128, 256, 512, 1024, 2048) if M <= MAX_M})
def _module(fast_scales=None):
    fast = _FAST if fast_scales is None else fast_scales
    key = (bool(fast), bool(S6))
    if key not in _MODS:
        src = ("#define MOE_FAST_SCALES\n" if fast else "") + ("#define MOE_S6\n" if S6 else "") + CUDA_SRC
        src += "".join(f"INST({rw}, {nt}, {ks2}, {ns}, {mw})\n" for rw, nt, ks2, ns, mw in _all_cfgs())
        _MODS[key] = _Cuda(src)
    return _MODS[key]
def _workspace(dev):
    key = str(dev)
    if key not in _WS:
        pmax = MAX_M * TOPK
        tiles = NLOCAL + (pmax + 8 * NT - 1) // (8 * NT)
        n = tiles * 16 * (8 * NT) * 528 // 2
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _WS[key] = {"inter": torch.empty(n, dtype=torch.bfloat16, device=dev), "xs": torch.empty(n, dtype=torch.bfloat16, device=dev), "ypart": torch.empty((8,
         pmax, H), dtype=torch.float32, device=dev), "ssq": torch.empty(pmax * 64, dtype=torch.float32, device=dev), "yh": torch.empty((pmax, H), dtype=torch.bfloat16,
         device=dev), "scr": torch.empty(sms * 64 * 1040 // 4, dtype=torch.int32, device=dev), "tmap": torch.arange(MAX_M, dtype=torch.int32, device=dev),}
    return _WS[key]
def _s6_scales_ok(*scales):
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
            return False
    return True
def prepare(weights, local_start=0):
    global _FAST, S6
    dev = weights["w13"].device
    count = NLOCAL
    off = 0 if weights["w13"].shape[0] == count else local_start
    rows13 = _gate_up_rows(dev)
    sf13, sf2 = weights["w13_sf"][off:off + count].view(torch.uint8), weights["w2_sf"][off:off + count].view(torch.uint8)
    fast = _fast_scales_ok(sf13, sf2)
    s6 = fast and S6_ON and _s6_scales_ok(sf13, sf2)
    sw = 3072 if s6 else 4096
    torch.cuda.empty_cache()
    ws = _workspace(dev)
    if MD and s6:
        _md_workspace(dev)
    wc13 = torch.empty((count, 16, 32, 32768 + sw), dtype=torch.uint8, device=dev)
    wc2 = torch.empty((count, 16, 16, 32768 + sw), dtype=torch.uint8, device=dev)
    w13p = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
    s13p = torch.empty((count, 8192 * 256), dtype=torch.uint8, device=dev)
    w2p = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
    s2p = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(count):
        w13p[e], s13p[e] = _repack(weights["w13"][off + e], weights["w13_sf"][off + e], rows13)
        w2p[e], s2p[e] = _repack(weights["w2"][off + e], weights["w2_sf"][off + e])
    if s6:
        sc13, sc2 = _pack_s6o(s13p).view(count, 16, 32, 3072), _pack_s6o(s2p).view(count, 16, 16, 3072)
    else:
        sc13, sc2 = s13p.view(count, 16, 32, 4096), s2p.view(count, 16, 16, 4096)
    wc13[..., :32768], wc13[..., 32768:] = w13p.view(torch.uint8).view(count, 16, 32, 32768), sc13
    wc2[..., :32768], wc2[..., 32768:] = w2p.view(torch.uint8).view(count, 16, 16, 32768), sc2
    _FAST, S6 = fast, s6
    mod = _module(fast)
    for cfg in _all_cfgs():
        mod.func(_name(cfg), _smem_bytes(*cfg[:2], cfg[3], cfg[4]))
    ctr_words = max(CTR_WORDS, _par_off() + 16384 + 64)
    return {"start": local_start, "count": count, "sms": torch.cuda.get_device_properties(dev).multi_processor_count, "wc13": wc13, "wc2": wc2, "fast": fast,
     "s6": s6, "gs13": weights["w13_gs"][off:off + count].float().contiguous(), "gs2": weights["w2_gs"][off:off + count].float().contiguous(), "nw1": (1.0 +
     weights["post_norm_w"].float()).contiguous(), "ctr": torch.zeros(ctr_words, dtype=torch.int32, device=dev), "ws": ws,}
class _SortC(ctypes.Structure):
    _fields_ = [("ids", ctypes.c_void_p), ("tw", ctypes.c_void_p), ("perm", ctypes.c_void_p), ("ids_s", ctypes.c_void_p), ("tw_s", ctypes.c_void_p), ("cnt",
     ctypes.c_void_p), ("M", ctypes.c_int), ("start", ctypes.c_int),]
_PWS = {}
def _prefill_forward(x, ids, tw, state):
    global S6, _FAST
    M = x.shape[0]
    dev = x.device
    S6, _FAST = state["s6"], state["fast"]
    kc = _kernel_cfg(MAX_M)
    name, smem = _name(kc), _smem_bytes(kc[0], kc[1], kc[3], kc[4])
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    tw = tw.to(torch.float32).contiguous()
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    nb = (M + 255) // 256
    key = (str(dev), M)
    if key not in _PWS:
        _PWS[key] = (torch.empty(M, dtype=torch.int32, device=dev), torch.empty((M, TOPK), dtype=torch.int32, device=dev), torch.empty((M, TOPK), dtype=torch.float32,
         device=dev), torch.empty(nb * 65, dtype=torch.int32, device=dev))
    perm, ids_s, tw_s, cnt = _PWS[key]
    mod = _module()
    sp = _SortC(ids.data_ptr(), tw.data_ptr(), perm.data_ptr(), ids_s.data_ptr(), tw_s.data_ptr(), cnt.data_ptr(), M, state["start"])
    mod.launch("mp_count", nb, 256, 0, sp)
    mod.launch("mp_place", nb, 256, 0, sp)
    ws = state["ws"]
    wc13, wc2, scr = state["wc13"].data_ptr(), state["wc2"].data_ptr(), ws["scr"].data_ptr()
    for lo in range(0, M, MAX_M):
        n = min(MAX_M, M - lo)
        p = _ParamsC(x.data_ptr(), ids_s.data_ptr() + 32 * lo, tw_s.data_ptr() + 32 * lo, n, state["start"], wc13, wc13, state["gs13"].data_ptr(), wc2, wc2,
         state["gs2"].data_ptr(), state["nw1"].data_ptr(), ws["inter"].data_ptr(), ws["ypart"].data_ptr(), out.data_ptr(), state["ctr"].data_ptr(), n * TOPK, ws["xs"].data_ptr(),
         ws["ssq"].data_ptr(), perm.data_ptr() + 4 * lo, ws["yh"].data_ptr(), wc13, wc2, scr, scr, scr, scr, wc13, wc2)
        mod.launch(name, state["sms"], 384, smem, p)
    return out
class _MdC(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in ("x", "ids", "tw", "out", "wc13", "wc2", "gs13", "gs2", "nw1", "cnt", "tq", "tp", "ctr", "xs", "inter", "Y")] + [(k,
     ctypes.c_int) for k in ("M", "start", "tc", "pas")] + [("ti", ctypes.c_void_p), ("land", ctypes.c_void_p * 8), ("flg", ctypes.c_void_p * 8), ("ep", ctypes.c_void_p),
     ("rows", ctypes.c_int), ("rank", ctypes.c_int), ("scr", ctypes.c_void_p)]
MD = True
MD_TC = 264
MD_SMEM = 1024 + 2 * (35840 + 65536)
_MDM = {}
_MDW = {}
def _md_module():
    if "m" not in _MDM:
        _MDM["m"] = _Cuda(MD_SRC)
        for name in ("md5_gemm1", "md5_gemm2", "md5_gemm2p"):
            _MDM["m"].func(name, MD_SMEM)
    return _MDM["m"]
def _md_workspace(dev):
    key = (str(dev), MD_TC)
    if key not in _MDW:
        _MDW[key] = {"cnt": torch.empty(64 * NLOCAL, dtype=torch.int32, device=dev), "tq": torch.empty(8 * MAX_M * TOPK, dtype=torch.int32, device=dev), "tp":
         torch.empty(8 * MAX_M * TOPK, dtype=torch.int32, device=dev), "ti": torch.empty(8 * MAX_M * TOPK, dtype=torch.int32, device=dev), "ctr": torch.zeros(16,
         dtype=torch.int32, device=dev), "xs": torch.empty(MD_TC << 19, dtype=torch.bfloat16, device=dev), "inter": torch.empty(MD_TC << 19, dtype=torch.bfloat16,
         device=dev), "scr": torch.empty(torch.cuda.get_device_properties(dev).multi_processor_count << 15, dtype=torch.float32, device=dev),}
    return _MDW[key]
def make_out_push(land, flags, epoch, rank):
    return {"land": (ctypes.c_void_p * 8)(*land), "flg": (ctypes.c_void_p * 8)(*flags), "ep": epoch, "rank": rank}
def _md_forward(x, ids, tw, state, push=None):
    M = x.shape[0]
    dev = x.device
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    tw = tw.to(torch.float32).contiguous()
    out = torch.empty((M if push is None else M // 8, H), dtype=torch.bfloat16, device=dev)
    ws, mw, mod = state["ws"], _md_workspace(dev), _md_module()
    step = 8 * MAX_M
    for lo in range(0, M, step):
        n = min(step, M - lo)
        def par(pas):
            p = _MdC(x.data_ptr() + 2 * H * lo, ids.data_ptr() + 4 * TOPK * lo, tw.data_ptr() + 4 * TOPK * lo, out.data_ptr() + 2 * H * lo, state["wc13"].data_ptr(),
             state["wc2"].data_ptr(), state["gs13"].data_ptr(), state["gs2"].data_ptr(), state["nw1"].data_ptr(), mw["cnt"].data_ptr(), mw["tq"].data_ptr(), mw["tp"].data_ptr(),
             mw["ctr"].data_ptr(), mw["xs"].data_ptr(), mw["inter"].data_ptr(), ws["ypart"].data_ptr(), n, state["start"], MD_TC, pas, scr=mw["scr"].data_ptr())
            if push is not None:
                p.ti, p.land, p.flg, p.ep = mw["ti"].data_ptr(), push["land"], push["flg"], push["ep"]
                p.rows, p.rank = n // 8, push["rank"]
            return p
        nb = (n + 255) // 256
        mod.launch("md_count", nb, 256, 0, par(0))
        mod.launch("md_place", nb, 256, 0, par(0))
        for pas in range(-(-(n * TOPK // 128 + NLOCAL) // MD_TC)):
            p = par(pas)
            mod.launch("md_gather", (n + 3) // 4, 512, 0, p)
            mod.launch("md5_gemm1", state["sms"], 384, MD_SMEM, p)
            mod.launch("md5_gemm2" if push is None else "md5_gemm2p", state["sms"], 384, MD_SMEM, p)
        if push is None:
            mod.launch("md_comb", (n + 7) // 8, 256, 0, par(0))
        else:
            p = par(0)
            mod.launch("md_sig", 1, 32, 0, p)
            mod.launch("md_own", n // 8, 256, 0, p)
    return out
def moe_forward(x, ids, tw, state, out_push=None):
    global S6, _FAST
    M = x.shape[0]
    if out_push is not None:
        return _md_forward(x, ids, tw, state, out_push)
    if M > MAX_M:
        return (_md_forward if MD and state["s6"] else _prefill_forward)(x, ids, tw, state)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    S6, _FAST = state["s6"], state["fast"]
    key = (S6, M)
    if key not in _CFGS:
        kc = _kernel_cfg(M)
        _CFGS[key] = (_name(kc), _smem_bytes(kc[0], kc[1], kc[3], kc[4]))
    name, smem = _CFGS[key]
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    tw = tw.to(torch.float32).contiguous()
    ws = state["ws"]
    wc13, wc2, scr = state["wc13"].data_ptr(), state["wc2"].data_ptr(), ws["scr"].data_ptr()
    p = _ParamsC(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), M, state["start"], wc13, wc13, state["gs13"].data_ptr(), wc2, wc2, state["gs2"].data_ptr(), state["nw1"].data_ptr(),
     ws["inter"].data_ptr(), ws["ypart"].data_ptr(), out.data_ptr(), state["ctr"].data_ptr(), M * TOPK, ws["xs"].data_ptr(), ws["ssq"].data_ptr(), ws["tmap"].data_ptr(),
     ws["yh"].data_ptr(), wc13, wc2, scr, scr, scr, scr, wc13, wc2)
    _module().launch(name, state["sms"], 384, smem, p)
    return out
