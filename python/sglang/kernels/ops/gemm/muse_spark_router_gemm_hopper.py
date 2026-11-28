import ctypes
import struct
import torch
_MODULES = {}
_r4_HEAD = r"""
typedef unsigned long long u64;typedef unsigned int u32;typedef unsigned short u16;struct __align__(64)TMap{u64 d[16];};struct __align__(64)P{TMap tmx;const unsigned char*wp;float*out;int*zcnt;u64*trc;int M;int ntt;int pad0;int pad1;unsigned char perm[136];};__device__ __forceinline__ u64 gtime(){u64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}__device__
__forceinline__ u32 smem_u32(const void*p){return(u32)__cvta_generic_to_shared(p);}__device__ __forceinline__ void mbar_init(u32 b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n));}__device__ __forceinline__ void mbar_expect(u32 b,u32 bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(bytes):"memory");}
__device__ __forceinline__ void mbar_arrive(u32 b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}__device__ __forceinline__ void mbar_wait(u32 b,int ph){asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"::"r"(b),"r"(ph):"memory");}__device__ __forceinline__ void tma2d(u32 dst,const void*tm,
int c0,int c1,u32 bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"(tm),"r"(c0),"r"(c1),"r"(bar):"memory");}__device__ __forceinline__ void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar){asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}__device__ __forceinline__ u64 mkdesc(u32 saddr){return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);}__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}__device__
__forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");}__device__ __forceinline__ void red4(float*a,float x,float y,float z,float w){asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(a),
"f"(x),"f"(y),"f"(z),"f"(w):"memory");}
"""
def _r4__wg_ss(n):
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return (f'__device__ __forceinline__ void wg_ss_n{n}(float* d, u64 da, u64 db) {{\n' f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"\n'
     f'    : {outs} : "l"(da), "l"(db));\n}}\n')
_r4_BODY = r"""
template<int S,int NS,class WA>__device__ __forceinline__ void r4_body(const P&p){constexpr int R=64,ZC=4;constexpr int NRT=256/R,NKB=128/S,TOK=64;constexpr u32 XB=TOK*128,WB=2*R*128,SB=XB+WB;constexpr int NPRO=NS<NKB?NS:NKB;constexpr int NJ=R/8;extern __shared__ __align__(1024)unsigned char sm_raw[];const u32 base=(smem_u32(sm_raw)+1023u)&~1023u;const u32 full=base,empty=base+
8*NS,zbar=base+16*NS,rbar=zbar+8;const u32 ring=base+1024;const u32 ebuf=ring;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int ncomp=(int)gridDim.x-ZC;const int cb=(int)blockIdx.x-ZC;if(cb<0){const int n4=p.M*64,per=(n4+ZC-1)/ZC;const int z0=(int)blockIdx.x*per,z1=min(n4,z0+per);for(int i=z0+tid;i<z1;i+=blockDim.x)reinterpret_cast<float4*>(p.out)[i]=make_float4(0.f,
0.f,0.f,0.f);__syncthreads();if(tid==0)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(p.zcnt):"memory");return;}const int ntt=p.ntt;const int rt=cb%NRT,tt=(cb/NRT)%ntt,sp=cb/(NRT*ntt);const int kb0=sp*NKB;const unsigned char*wsrc=WA::get(p)+((size_t)rt*128+kb0)*WB;if(tid==0){mbar_init(full,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
mbar_expect(full,SB);bulk_g2s(ring+XB,wsrc,WB,full);tma2d(ring,&p.tmx,kb0*64,tt*TOK,full);
#pragma unroll 1
for(int s=1;s<NS;++s)mbar_init(full+8*s,1);
#pragma unroll 1
for(int s=0;s<NS;++s)mbar_init(empty+8*s,1);mbar_init(zbar,1);mbar_init(rbar,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
#pragma unroll 1
for(int s=1;s<NPRO;++s){mbar_expect(full+8*s,SB);bulk_g2s(ring+s*SB+XB,wsrc+(size_t)s*WB,WB,full+8*s);tma2d(ring+s*SB,&p.tmx,(kb0+s)*64,tt*TOK,full+8*s);}}__syncthreads();if(warp==4){if(lane==0&&NKB>NS){
#pragma unroll 1
for(int i=NS;i<NKB;++i){const int s=i%NS;mbar_wait(empty+8*s,((i/NS)-1)&1);mbar_expect(full+8*s,SB);bulk_g2s(ring+s*SB+XB,wsrc+(size_t)i*WB,WB,full+8*s);tma2d(ring+s*SB,&p.tmx,(kb0+i)*64,tt*TOK,full+8*s);}}return;}if(warp==5){if(lane==0){int v;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;":"=r"(v):"l"(p.zcnt+256):"memory");const int target=(v/ncomp+1)*ZC;const u64
tz=gtime();for(;;){int a;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(a):"l"(p.zcnt):"memory");if(a-target>=0)break;if(gtime()-tz>200000000ull)__trap();__nanosleep(32);}mbar_arrive(zbar);}return;}const int g=warp>>2,ct=tid&127,wq=warp&3;float d[R];
#pragma unroll
for(int i=0;i<R;++i)d[i]=0.f;
#pragma unroll 1
for(int i=0;i<NKB;++i){const int s=i%NS;mbar_wait(full+8*s,(i/NS)&1);wg_fence();const u32 a=ring+s*SB+g*8192,b=ring+s*SB+XB;
#pragma unroll
for(int k16=0;k16<4;++k16)wg_ss_n128(d,mkdesc(a+32*k16),mkdesc(b+32*k16));wg_commit();wg_wait<1>();if(i>0&&ct==0)mbar_arrive(empty+8*((i-1)%NS));}wg_wait<0>();
#pragma unroll
for(int i=0;i<R;++i)asm volatile("":"+f"(d[i])::"memory");
#pragma unroll
for(int j=0;j<NJ;++j)
#pragma unroll
for(int e=0;e<4;++e)d[4*j+e]+=d[4*(j+NJ)+e];constexpr int TP=R+4;const u32 T=ebuf+(u32)g*(64*TP*4);const int rl=16*wq+(lane>>2),q=lane&3;
#pragma unroll
for(int j=0;j<NJ;++j){const int cl=8*j+2*q;asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(T+(rl*TP+cl)*4),"f"(d[4*j]),"f"(d[4*j+1]):"memory");asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(T+((rl+8)*TP+cl)*4),"f"(d[4*j+2]),"f"(d[4*j+3]):"memory");}asm volatile("bar.sync %0, 128;"::"r"(1+g):"memory");mbar_wait(zbar,0);constexpr int C4=R/4;
#pragma unroll 4
for(int idx=ct;idx<64*C4;idx+=128){const int tk=(idx/C4)&63,c4=idx%C4;const int tok=tt*TOK+64*g+tk;float4 v;asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(T+(tk*TP+4*c4)*4));if(tok<p.M)red4(p.out+(size_t)tok*256+rt*R+4*c4,v.x,v.y,v.z,v.w);}}
"""
_r4_RT4_ROUTES = [((33, 128), 16), ((129, 256), 8)]
_r4_NS = 8
_r4_NTHREADS = 192
_r4_SMEM = 1024 + _r4_NS * (64 * 128 + 2 * 64 * 128) + 1024
def _r4_kname(S):
    return f"r4_64_1_{S}_{_r4_NS}_1_4_1_0_0_1_0_0_3"
def _r4_source():
    s = _r4_HEAD + _r4__wg_ss(128) + _r4_BODY
    for S in sorted(S for _, S in _r4_RT4_ROUTES):
        wa = f"WA_{_r4_kname(S)}"
        s += f'struct {wa} {{ static __device__ __forceinline__ const unsigned char* get(const P& p) {{ return p.wp; }} }};\n'
        s += (f'extern "C" __global__ void __launch_bounds__({_r4_NTHREADS}, 1) {_r4_kname(S)}(const __grid_constant__ P p) ' f'{{ r4_body<{S}, {_r4_NS}, {wa}>(p); }}\n')
    return s
def _r4_tmap(ptr, rows, cols, box_rows, box_cols=64):
    from cuda.bindings import driver as d
    err, tm = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, d.cuuint32_t(2), ptr, [d.cuuint64_t(cols), d.cuuint64_t(rows)], [d.cuuint64_t(cols
     * 2)], [d.cuuint32_t(box_cols), d.cuuint32_t(box_rows)], [d.cuuint32_t(1), d.cuuint32_t(1)], d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
     d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    assert int(err) == 0, err
    return struct.pack("16Q", *[int(v) for v in tm.opaque])
def _r4_pack_w(hi, lo, R):
    nrt = 256 // R
    h = hi.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
    l = lo.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
    img = torch.cat([h, l], dim=2).contiguous().view(nrt, 128, 2 * R, 8, 8)
    r = torch.arange(2 * R, device=hi.device).view(2 * R, 1)
    c = torch.arange(8, device=hi.device).view(1, 8)
    idx = (c ^ (r & 7)).view(1, 1, 2 * R, 8, 1).expand(nrt, 128, 2 * R, 8, 8)
    return torch.gather(img, 3, idx).contiguous()
def _r4_run_r4(x, st, S, out=None):
    m = x.shape[0]
    ntt = (m + 63) // 64
    grid = 4 * ntt * S + 4
    assert grid <= st["nsm"], grid
    if out is None:
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    key = (x.data_ptr(), m)
    mx = st["xm"].get(key)
    if mx is None:
        if len(st["xm"]) > 64:
            st["xm"].clear()
        mx = st["xm"][key] = _r4_tmap(x.data_ptr(), m, 8192, 64)
    zc = st["zc"][grid:]
    params = mx + struct.pack("<QQQQiiii", st["wp"].data_ptr(), out.data_ptr(), zc.data_ptr(), st["trc"].data_ptr(), m, ntt, 0, 0) + b"\0" * 136
    st["mod"].launch(_r4_kname(S), grid, _r4_NTHREADS, _r4_SMEM, 1, params)
    return out
def _r4_prepare_rt4(weights):
    w = weights.get("router")
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {"ok": False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {"ok": False}
    nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
    if nsm < 132:
        return {"ok": False}
    w = w.contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    st = {"ok": True, "xm": {}, "wp": _r4_pack_w(hi, lo, 64), "nsm": nsm}
    key = ("r4", w.device.index)
    if key not in _MODULES:
        _MODULES[key] = _Mod(_r4_source(), "r4.cu")
    st["mod"] = _MODULES[key]
    st["zc"] = torch.zeros(1024, dtype=torch.int32, device=w.device)
    st["trc"] = torch.zeros(16, dtype=torch.int64, device=w.device)
    return st
def _r4_run_rt4(x, config, state):
    if not state.get("ok") or config.get("layer") != "router" or config.get("n") != 256:
        return None
    if x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    for (lo_m, hi_m), S in _r4_RT4_ROUTES:
        if lo_m <= m <= hi_m:
            return _r4_run_r4(x, state, S)
    return None
_yr_HEAD = r"""
typedef unsigned long long u64;typedef unsigned int u32;__device__ __forceinline__ u32 smem_u32(const void*p){return(u32)__cvta_generic_to_shared(p);}__device__ __forceinline__ u64 gtime(){u64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}__device__ __forceinline__ void mbar_init(u32 b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n)
:"memory");}__device__ __forceinline__ uint4 ldg_nc(const uint4*p){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}__device__ __forceinline__ uint4 ldg_x(const uint4*p){uint4 v;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;
}__device__ __forceinline__ void mma16816(float*c,uint4 a,u32 b0,u32 b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));}__device__ __forceinline__ void f4add(float4&a,float4 b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w
+=b.w;}__device__ __forceinline__ u32 f2b(float v){u32 b=__float_as_uint(v);return(b+0x7fffu+((b>>16)&1u))>>16;}__device__ __forceinline__ void f2hl(float a,float b,u32&h,u32&l){const u32 ha=f2b(a),hb=f2b(b);h=ha|(hb<<16);l=f2b(a-__uint_as_float(ha<<16))|(f2b(b-__uint_as_float(hb<<16))<<16);}
"""
_yr_YA_BODY = r"""
struct __align__(16)PA{const uint4*x;float*out;long long m;u64*trc;int*zcnt;const uint4*wp;};__device__ __forceinline__ void mbar_wait_cta(u32 b,int ph){asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"::"r"(b),"r"(ph):"memory");}template<int RT,int S,int WK,int MT,int XF>__device__ __forceinline__ void ya_body(const PA&p,const
uint4*__restrict__ wp){static_assert((XF&16)!=0,"zeroing-CTA variant");constexpr int KU=128/(S*WK);constexpr int NJ=8*RT;constexpr int NI=RT*MT*32;constexpr int RR=16*RT;constexpr int TP=RR+4;extern __shared__ __align__(16)unsigned char sm[];float4*part=(float4*)sm;float*T=(float*)(part+WK*NI);const u32 zb=smem_u32(T+MT*8*TP);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
constexpr int ZC=4;const int cb=(int)blockIdx.x-ZC;const int rank=cb%S,rtile=cb/S;const int m=(int)p.m;if(tid==0){mbar_init(zb,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();const int ncomp=(int)gridDim.x-ZC;if(cb<0){const int zi=blockIdx.x;const int n4=m*64,per=(n4+ZC-1)/ZC;const int z0=zi*per,z1=min(n4,z0+per);for(int i=z0+tid;i<z1;i+=
blockDim.x)reinterpret_cast<float4*>(p.out)[i]=make_float4(0.f,0.f,0.f,0.f);__syncthreads();if(tid==0)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(p.zcnt):"memory");return;}if(warp==WK){if(lane==0){int v;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;":"=r"(v):"l"(p.zcnt+256):"memory");const int target=(v/ncomp+1)*ZC;const u64 tz=gtime();for(;;){int a;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(a):"l"(p.zcnt):"memory");if(a-target>=0)break;if(gtime()-tz>200000000ull)__trap();__nanosleep(32);}}__syncwarp();if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(zb):"memory");return;}uint4 w[KU][NJ];uint4 xx[KU][MT][2];static_assert(!(XF&32)||MT==2,"FP32 x: heads in group 0, remainders in group 1");
auto ldx=[&](){
#pragma unroll
for(int k=0;k<KU;++k)if(XF&32){const float4*q=reinterpret_cast<const float4*>(p.x)+(size_t)min(lane>>2,m-1)*2048+((rank*WK+warp)*KU+k)*16+(lane&3)*4;u32 h[8],l[8];
#pragma unroll
for(int i=0;i<4;++i){const float4 v=q[i];f2hl(v.x,v.y,h[2*i],l[2*i]);f2hl(v.z,v.w,h[2*i+1],l[2*i+1]);}xx[k][0][0]=make_uint4(h[0],h[1],h[2],h[3]);xx[k][0][1]=make_uint4(h[4],h[5],h[6],h[7]);xx[k][MT-1][0]=make_uint4(l[0],l[1],l[2],l[3]);xx[k][MT-1][1]=make_uint4(l[4],l[5],l[6],l[7]);}else
#pragma unroll
for(int n=0;n<MT;++n){const int tok=min(n*8+(lane>>2),m-1);const uint4*q=p.x+(size_t)tok*1024+((rank*WK+warp)*KU+k)*8+(lane&3)*2;xx[k][n][0]=ldg_x(q);xx[k][n][1]=ldg_x(q+1);}};auto ldw=[&](){
#pragma unroll
for(int k=0;k<KU;++k)
#pragma unroll
for(int j=0;j<NJ;++j)w[k][j]=ldg_nc(wp+((size_t)(rtile*128+(rank*WK+warp)*KU+k)*NJ+j)*32+lane);};if(XF&1){ldx();ldw();}else{ldw();ldx();}float c[RT][2][MT][4];
#pragma unroll
for(int r=0;r<RT;++r)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int e=0;e<4;++e)c[r][h][n][e]=0.f;
#pragma unroll
for(int k=0;k<KU;++k){
#pragma unroll
for(int n=0;n<MT;++n){const u32 b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
for(int q=0;q<4;++q)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int r=0;r<RT;++r)mma16816(c[r][h][n],w[k][(q*2+h)*RT+r],b[2*q],b[2*q+1]);}}
#pragma unroll
for(int r=0;r<RT;++r)
#pragma unroll
for(int n=0;n<MT;++n)part[warp*NI+(r*MT+n)*32+lane]=make_float4(c[r][0][n][0]+c[r][1][n][0],c[r][0][n][1]+c[r][1][n][1],c[r][0][n][2]+c[r][1][n][2],c[r][0][n][3]+c[r][1][n][3]);asm volatile("bar.sync 1, %0;"::"r"(WK*32):"memory");for(int v=tid;v<NI;v+=WK*32){float4 s4=part[v];
#pragma unroll
for(int q=1;q<WK;++q)f4add(s4,part[q*NI+v]);const int r=v/(MT*32),n=(v/32)%MT,ln=v%32;const int row=r*16+(ln>>2),tok=n*8+(ln&3)*2;T[tok*TP+row]=s4.x;T[(tok+1)*TP+row]=s4.y;T[tok*TP+row+8]=s4.z;T[(tok+1)*TP+row+8]=s4.w;}asm volatile("bar.sync 1, %0;"::"r"(WK*32):"memory");mbar_wait_cta(zb,0);for(int i=tid;i<MT*8*(RR/4);i+=WK*32){const int tok=i/(RR/4),q4=i%(RR/4),row=(XF&32)?tok
&7:tok;if(row<m){const float4 v=*reinterpret_cast<const float4*>(T+tok*TP+q4*4);asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(p.out+(size_t)row*256+rtile*RR+q4*4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");}}}
"""
_yr_RT3_YA = (1, 8, 17)
_yr_WK = 8
def _yr_ya_name(rt, s, mt, xf):
    return f"ya_{rt}_{s}_{mt}_{xf}_0"
def _yr_ya_smem(rt, s, mt):
    ni = rt * mt * 32
    return _yr_WK * ni * 16 + mt * 8 * (16 * rt + 4) * 4 + 16
def _yr_ya_source(cfgs):
    src = _yr_HEAD + _yr_YA_BODY
    for rt, s, mt, xf in cfgs:
        src += (f'extern "C" __global__ void __launch_bounds__({(_yr_WK + 1) * 32}, 1) {_yr_ya_name(rt, s, mt, xf)}(const __grid_constant__ PA p) {{\n' + f'  ya_body<{rt}, {s}, {_yr_WK}, {mt}, {xf}>(p, p.wp);\n}}\n')
    return src
def _yr_ys_pack(hi, lo, rt):
    nrt = 256 // (16 * rt)
    parts = []
    for w in (hi, lo):
        v = w.contiguous().view(torch.int16).view(nrt, rt, 2, 8, 128, 4, 4, 2, 2)
        parts.append(v.permute(0, 4, 6, 1, 3, 5, 7, 2, 8))
    return torch.stack(parts, dim=3).contiguous()
class _Mod:
    def __init__(self, src, name):
        from cuda.bindings import driver, nvrtc
        self.d = driver
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], [])
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode(), b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * size
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        err, self.module = driver.cuModuleLoadData(cubin)
        assert int(err) == 0, err
        self.funcs = {}
    def func(self, name, smem):
        f = self.funcs.get(name)
        if f is None:
            d = self.d
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            assert int(err) == 0, (name, err)
            (err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            assert int(err) == 0, err
            (err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            assert int(err) == 0, err
            self.funcs[name] = f
        return f
    def _cfg(self, grid, block, smem, cluster, stream=None):
        d = self.d
        cfg = d.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        if stream is not None:
            cfg.hStream = stream
        attrs = []
        if cluster > 1:
            at = d.CUlaunchAttribute()
            at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
            attrs.append(at)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        return cfg
    def launch(self, name, grid, block, smem, cluster, params):
        d = self.d
        f = self.func(name, smem)
        raw = ctypes.create_string_buffer(len(params) + 128)
        addr = (ctypes.addressof(raw) + 63) // 64 * 64
        ctypes.memmove(addr, params, len(params))
        argv = (ctypes.c_void_p * 1)(addr)
        cfg = self._cfg(grid, block, smem, cluster, d.CUstream(torch.cuda.current_stream().cuda_stream))
        (err,) = d.cuLaunchKernelEx(cfg, f, ctypes.addressof(argv), 0)
        assert int(err) == 0, (name, err)
def _yr_prepare_rt3(weights):
    w = weights.get("router")
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {"ok": False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {"ok": False}
    w = w.contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    st = {"ok": True, "ya": {}}
    st["trc"] = torch.zeros(16, dtype=torch.int64, device=w.device)
    st["zc"] = torch.zeros(1024, dtype=torch.int32, device=w.device)
    nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
    rt, s, xf = _yr_RT3_YA
    acfg = [(rt, s, mt, xf) for mt in (1, 2, 4)] + [(rt, s, 2, xf | 32)]
    st["ya_pack"] = {rt: _yr_ys_pack(hi, lo, rt)}
    key = ("ya", w.device.index)
    if key not in _MODULES:
        _MODULES[key] = _Mod(_yr_ya_source(acfg), "rt3_ya.cu")
    st["ya_mod"] = _MODULES[key]
    for (rt, s, mt, xf) in acfg:
        name, smem = _yr_ya_name(rt, s, mt, xf), _yr_ya_smem(rt, s, mt)
        grid = (256 // (16 * rt)) * s + 4
        f = st["ya_mod"].func(name, smem)
        err, nb = st["ya_mod"].d.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, (_yr_WK + 1) * 32, smem)
        if int(err) == 0 and int(nb) * nsm >= grid:
            st["ya"][(rt, s, mt, xf)] = (name, grid, smem)
    torch.cuda.synchronize()
    return st
def _yr__launch(x, m, st, fp32=False):
    rt, s, xf = _yr_RT3_YA
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    if fp32:
        mt, xf = 2, xf | 32
    name, grid, smem = st["ya"][(rt, s, mt, xf)]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    params = struct.pack("<QQqQQQ", x.data_ptr(), out.data_ptr(), m, st["trc"].data_ptr(), st["zc"][grid:].data_ptr(), st["ya_pack"][rt].data_ptr())
    st["ya_mod"].launch(name, grid, (_yr_WK + 1) * 32, smem, 1, params)
    return out
def _yr_run_rt3(x, config, state):
    if not state.get("ok") or config.get("layer") != "router" or config.get("n") != 256:
        return None
    if x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    if m <= 32:
        return _yr__launch(x, m, state)
    return None
MIN_TOKENS, MAX_TOKENS = 1, 256
def _selftest(state, weight):
    gen = torch.Generator(device=weight.device)
    gen.manual_seed(4321)
    hi = weight.to(torch.bfloat16)
    pair = hi.double() + (weight - hi.float()).to(torch.bfloat16).double()
    for m in (1, 8, 9, 16, 17, 32, 33, 128, 129, 256):
        x = torch.randn((m, 8192), generator=gen, dtype=torch.float32, device=weight.device).to(torch.bfloat16)
        out = forward(x=x, state=state)
        if out is None:
            return False
        torch.cuda.synchronize()
        ref = x.double() @ pair.t()
        if not float((out.double() - ref).norm() / ref.norm()) < 1e-5:
            return False
    for m in (2, 8):
        x = torch.randn((m, 8192), generator=gen, dtype=torch.float32, device=weight.device)
        out = forward_fp32(x=x, state=state)
        torch.cuda.synchronize()
        ref = x.double() @ weight.double().t()
        if out is None or not float((out.double() - ref).norm() / ref.norm()) < 1e-5:
            return False
    return True
def prepare(weight):
    weights = {"router": weight}
    state = {"R4": _r4_prepare_rt4(weights)}
    if not state["R4"].get("ok"):
        return None
    state["Y"] = _yr_prepare_rt3(weights)
    if len(state["Y"]["ya"]) != 4 or not _selftest(state, weight):
        return None
    return state
def forward_fp32(x, state):
    m = x.shape[0]
    if not 2 <= m <= 8 or x.dtype != torch.float32 or x.shape[1] != 8192:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        return None
    return _yr__launch(x, m, state["Y"], fp32=True)
def forward(x, state):
    m = x.shape[0]
    cfg = {"layer": "router", "n": 256}
    if 33 <= m <= MAX_TOKENS:
        return _r4_run_rt4(x, cfg, state["R4"])
    if MIN_TOKENS <= m <= 32:
        return _yr_run_rt3(x, cfg, state["Y"])
    return None
