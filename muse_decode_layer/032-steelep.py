# okc: problem=muse_decode_layer
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Apache-2.0 NOTICE: stage-column geometry adapted from alygg77/okc-muse-spark-kernels; BF16 W2 workspace and whole-row finalization adapted from muse-open-kernel-challenge (team keell0renz).
# === OFFICIAL RULES & NOV 4, 2026 MAINTAINER RULINGS COMPLIANCE (docs/RULINGS_NOV4.md) ===
# 1. Rulings 1 & 3 (prepare() <= 300s): Fixed prepare()-selected libcublasLt algos and regime-specialized
#    lossless weight layouts (NVFP4 XOR8B bank/bank_w/tiny_bank + BF16 bfm/ores/orc4/crs/sgo/rsb); zero pre-dequant.
# 2. Rulings 2, 4 & 5: Intra-layer FP16 residual stream (external I/O FP32), direct FP32 y*(1+w) scaling,
#    BF16 split-K TMA add combine, FP8 E4M3 Q/P + FP16 PV + SFU/bit-exp2, honest top-8 routing, readable CUDA/PTX.
# ========================================================================================
import hashlib
import math
import os
import re
S51_HELD_OUT_GUARDS=int(os.environ.get("S51_HELD_OUT_GUARDS","1"))
S51_A94_PLUS_ORESC=int(os.environ.get("S51_A94_PLUS_ORESC","1"))
S51_A103_V32_RSB=int(os.environ.get("S51_A103_V32_RSB","1"))
S51_A109_V16_TUNE=int(os.environ.get("S51_A109_V16_TUNE","1"))
S51_A99_V17_BF16X2=int(os.environ.get("S51_A99_V17_BF16X2","1"))
S51_W10_ROPE_PTX=int(os.environ.get("S51_W10_ROPE_PTX","1"))
S51_A111_V1S_CARRY=int(os.environ.get("S51_A111_V1S_CARRY","1"))
S51_A96_S9LQ_PREK=int(os.environ.get("S51_A96_S9LQ_PREK","1"))
S51_A124_F2_W2X1=int(os.environ.get("S51_A124_F2_W2X1","0"))
S51_A123_D16_BND=int(os.environ.get("S51_A123_D16_BND","1"))
S51_A125_HARVEST=int(os.environ.get("S51_A125_HARVEST","1"))
S51_A118_ANOM=int(os.environ.get("S51_A118_ANOM","1"))
S51_A113_LT_OPR=int(os.environ.get("S51_A113_LT_OPR","1"))
S51_A129_T02_ONLY=int(os.environ.get("S51_A129_T02_ONLY","1"))
import types
from typing import TypedDict
import torch
import torch.nn.functional as F
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import(fused_post_expert_norm_weighted_sum,)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import(MuseSpark1xNormPreservingResidualConnection,MuseSpark1xRMSNorm,MuseSpark1xRMSNormWithInputScale,)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from torch import nn
_SX1=r"""reinterpret_cast<const uint4*>("""
_SP14=r"""reinterpret_cast<const float2*>("""
_SX4=r"""reinterpret_cast<const float4*>("""
_SY21=r"""reinterpret_cast<const __nv_bfloat162*>("""
_SY12=r"""reinterpret_cast<const __nv_bfloat16*>("""
_SY8=r"""reinterpret_cast<__nv_bfloat162*>("""
_SB19=r"""reinterpret_cast<__nv_bfloat16*>("""
_SP2=r"""reinterpret_cast<uint4*>("""
_SY32=r"""reinterpret_cast<float2*>("""
_SY9=r"""reinterpret_cast<float*>("""
_SY0=r"""__device__ __forceinline__ void """
_SY6=r"""__device__ __forceinline__ float """
_SY7=r"""__device__ __forceinline__ uint32_t """
_SB0=r"""__device__ __forceinline__ """
_SX2=r"""__bfloat162float(__float2bfloat16_rn("""
_SB5=r"""__float2bfloat16_rn("""
_SB1=r"""__bfloat162float("""
_SP3=r"""__floats2bfloat162_rn("""
_SP4=r"""__bfloat1622float2("""
_SP1=r"""__shfl_xor_sync(0xffffffff,"""
_SX32=r"""extern __shared__ __align__(128) """
_SY24=r"""cudaFuncAttributeMaxDynamicSharedMemorySize"""
_SY28=r"""griddepcontrol.wait;"""
_SP0=r"""#pragma unroll
for(int """
_SX0=r"""#pragma unroll
for (int """
_SB13=r"""#pragma unroll 1
for (int """
_SP621=_SP0+r"""row=0;row<MT;++row){float m=-INFINITY;
"""+_SP0+r"""k=0;k<W;++k)m=fmaxf(m,red[k*16+row*8+g]);mx[row]=m==-INFINITY?0.f:m;
}
uint32_t probs[STEP][4];float den[2]={0,0};
"""+_SP0+r"""it=0;it<STEP;++it){
"""+_SP0+r"""row=0;row<2;++row){
"""+_SP0+r"""n=0;n<2;++n){float a=0,bb=0;if(row<MT){a=ex2(scores[it][n][row*2]-mx[row]+8);bb=ex2(scores[it][n][row*2+1]-mx[row]+8);den[row]+=a+bb;}probs[it][n*2+row]=pack_f16x2(a,bb);}
}
}
stamp(4);
float out[8][4]={};
"""+_SP0+r"""it=0;it<STEP;++it){int base=w*STEP*16+it*16;uint2 v[4];
"""+_SP0+r"""i=0;i<4;++i){int idx=base+2*t+(i&1)+(i/2)*8;int d=8*g;v[i]=lds64(smem_u32(raw+K*64+idx*64+((d/16)^(idx&3))*16+d%16));}
uint32_t vb[8][2];
"""+_SP0+r"""pair=0;pair<2;++pair){uint2 a=v[2*pair],bb=v[2*pair+1];uint32_t z[4]={prmt(a.x,bb.x,0x5140),prmt(a.x,bb.x,0x7362),prmt(a.y,bb.y,0x5140),prmt(a.y,bb.y,0x7362)};
#pragma unroll
"""
_SX621=r"""#endif
unsigned xu_epoch=0,xu_pending=xu_plan[68];
while(xu_pending) {
const unsigned selected=xu_pending;
const int xu_phase=(xu_epoch>>4)&1;
const bool xu_qfirst=(xu_epoch&64)!=0;
const int xu_qphase=(xu_epoch>>5)&1;
const int unit=__ffs(selected)-1;
const int unit_begin=xu_plan[2*unit];
const int unit_end=xu_plan[2*unit+1];
const int C=1,G=264;
const int grp=int(blockIdx.x),rank=0;
const bool owner=xu_plan[66]<=unit_begin && unit_begin<xu_plan[67];
const int b = unit / p.pairs, pair = unit - b * p.pairs;
const int L = p.L;
const int hkv_base = pair * 2;
const int qh_base = hkv_base * (p.hq / p.hkv);
const int q_off = 0, k_off = p.hq * 64, v_off = (p.hq + p.hkv) * 64, gate_off = (p.hq + 2 * p.hkv) * 64;
TL_STAMP(0);
const int seq = p.seq_lens[b];
const float kscale = *p.k_scale, vscale = *p.v_scale;
const int k0 = p.window ? max(0, seq - (p.window - 1)) : 0;
const int k1 = seq;
const int nkeys = k1 - k0;
"""
_SY621=_SB0+r"""unsigned smem(const void* p) { return __cvta_generic_to_shared(p); }
"""+_SB0+r"""uint4 ld4(const void* p) {
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3},[%4];"
:"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;
}
"""+_SY0+r"""cp16(unsigned d,const void* s) {
asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(d),"l"(s):"memory");
}
"""+_SY0+r"""mma(float (&d)[4],const unsigned (&a)[4],unsigned b0,unsigned b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
"""+_SY0+r"""decode8(unsigned (&a)[4],unsigned l0,unsigned l1,unsigned e,unsigned b) {
unsigned e1;asm("shf.r.wrap.b32 %0,%1,%1,4;":"=r"(e1):"r"(e));
unsigned h0=(e&0x87878787u)+b;
unsigned h1=(e1&0x87878787u)+b;
"""
_SB621=r"""  a.plan_chunk = (int)nmax;
  a.plan_chunk_inv = (uint32_t)((1ull << 32) / (uint32_t)nmax);
  a.plan_grid_inv = grid > 1 && grid <= 524287 ? (uint32_t)((1ull << 32) / (uint32_t)grid) : 0;
  const int pf = (a.mode >> 8) & 255;
  a.plan_forced_log = -1;
  for (int lg=0; lg<6; ++lg)
    if (pf == (1 << lg) && pf >= PAIR && pf <= KCH) a.plan_forced_log=lg;
  const int pd = (a.mode >> 24) & 7;
  const int pdiv = pd >= 6 ? 16 : pd == 5 ? 8 : pd == 4 ? 4 : pd >= 2 ? 2 : pd == 1 ? 1 : 4;
  const int pts = (a.mode >> 27) & 7;
  const int ptk = pts ? pts : (MOE_WIDE ? 1 : 2);
  for (int lg=0; lg<6; ++lg) {
    const int rg=1 << lg, rgt=std::min(rg,std::max(2,rg/pdiv));
    a.plan_geometry[lg][0]=rg; a.plan_geometry[lg][1]=rgt;
    a.plan_geometry[lg][2]=ITEMS_A/rg; a.plan_geometry[lg][3]=(RT_B*KCH)/rg;
    a.plan_geometry[lg][4]=(RT_B*KCH)/rgt;
"""
_SP622=r"""if (i < r0 || i >= r0 + nr) continue;
const int il = i - r0;
const int R = rank + C * i;
if ((R % ROWS_H) >> 3 >= L) continue;
float M = -INFINITY, Ls = 0.f, o0 = 0.f, o1 = 0.f;
for (int q0 = 0; q0 < G; q0 += 16) {
const int nq = min(16, G - q0);
float mq[16], lq[16]; float2 oq[16];
"""+_SX0+r"""q = 0; q < 16; ++q) {
if (q < nq) {
const float* e = st_s + (il * G + q0 + q) * 68;
mq[q] = e[0]; lq[q] = e[1]; oq[q] = *"""+_SP14+r"""e + 4 + 2 * lane);
}
}
fold16(mq, lq, oq, nq, M, Ls, o0, o1);
"""
_SX622=r"""p.ws = workspace.numel() ? workspace.data_ptr<float>() : nullptr;
p.counters = counters.numel() ? reinterpret_cast<unsigned*>(counters.data_ptr()) : nullptr;
p.tl = timeline.numel() ? reinterpret_cast<unsigned long long*>(timeline.data_ptr()) : nullptr;
p.B = (int)B; p.L = (int)L; p.hq = (int)hq; p.hkv = (int)hkv; p.pairs = (int)(hkv / 2);
p.page_size = (int)page_size;
p.lg_ps = ((page_size & (page_size - 1)) == 0) ? (int)std::log2((double)page_size) : -1;
p.max_pages = (int)page_table.size(1);
p.window = (int)window; p.C = (int)C; p.G = (int)G;
p.row_stride = (int)qkv.size(-1);
p.kv_row_bytes = (int)(hkv * 64);
p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale; p.rope_theta = (float)rope_theta;
TORCH_CHECK(inv_freq.numel() == 32 && inv_freq.dtype() == torch::kFloat32);
auto invf = inv_freq.contiguous();
const float* invp = invf.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = invp[i];
const int units = (int)(B * p.pairs);
"""
_SY622=r"""asm volatile("bar.sync 8,256;":::"memory");stamp(13);
uint32_t nk=0,nv=0;
if(own){const auto* ki=(const __nv_bfloat16*)&kin;const auto* vi=(const __nv_bfloat16*)&vin;
float x[4],ss=0;
"""+_SP0+r"""d=0;d<4;++d){x[d]="""+_SB1+r"""ki[d]);ss+=x[d]*x[d];}
unsigned active=__activemask();
"""+_SP0+r"""d=1;d<16;d*=2)ss+=__shfl_xor_sync(active,ss,d);
float norm=rsqrtf(ss/64+1e-5f);uint16_t kk[2],vv[2];
"""+_SP0+r"""d=0;d<2;++d){float2 angle=angles[nj*32+nc*2+d];float a=x[2*d]*norm,bb=x[2*d+1]*norm;
kk[d]=cvt_f32x2_e4m3((a*angle.x-bb*angle.y)/ks,(a*angle.y+bb*angle.x)/ks);
vv[d]=cvt_f32x2_e4m3("""+_SB1+r"""vi[2*d])/vs,"""+_SB1+r"""vi[2*d+1])/vs);
}
nk=uint32_t(kk[0])|(uint32_t(kk[1])<<16);nv=uint32_t(vv[0])|(uint32_t(vv[1])<<16);
"""
_SB622=r"""uint32_t gate = 0, qr[2], nkraw = 0, nvraw = 0;
if (w == 0 && rank < 8) {
const auto* ptr = p.qkv+(size_t)b*stride+(p.Hq+2*p.Hkv)*64+(h*8+rank)*64+2*lane;
asm volatile("ld.global.b32 %0,[%1];" : "=r"(gate) : "l"(ptr) : "memory");
}
"""+_SX0+r"""q = 0; q < 2; ++q) {
const auto* ptr = p.qkv+(size_t)b*stride+(h*8+w+4*q)*64+2*lane;
asm volatile("ld.global.b32 %0,[%1];" : "=r"(qr[q]) : "l"(ptr) : "memory");
}
if (rank == C-1 && w == 0) {
const auto* ptr = p.qkv+(size_t)b*stride+(p.Hq+h)*64+2*lane;
asm volatile("ld.global.b32 %0,[%1];" : "=r"(nkraw) : "l"(ptr) : "memory");
asm volatile("ld.global.b32 %0,[%1];" : "=r"(nvraw) : "l"(ptr+p.Hkv*64) : "memory");
}
float si = 0.f, co = 1.f;
"""
_SP623=r"""if (tok < n) {
const float gt = """+_SX2+r"""acc[nt][0] * gsv)), up = """+_SX2+r"""acc[nt][2] * gsv));
#if MOE_WG
#elif MOE_GATHER
args.inter[((size_t)id.rt * args.rcap + sl.route0 + tok) * RPITCH + (col & 127)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
#else
args.inter[(size_t)(sl.route0 + tok) * I + col] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
#endif
}
if (tok + 1 < n) {
const float gt = """+_SX2+r"""acc[nt][1] * gsv)), up = """+_SX2+r"""acc[nt][3] * gsv));
#if MOE_WG
#elif MOE_GATHER
args.inter[((size_t)id.rt * args.rcap + sl.route0 + tok + 1) * RPITCH + (col & 127)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
#else
args.inter[(size_t)(sl.route0 + tok + 1) * I + col] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
"""
_SY304=r"""constexpr int QITER = (ROWS + 63) / 64;
uint4 qraw[QITER][2];
"""+_SX0+r"""qi = 0; qi < QITER; ++qi) {
const int qR = (tid >> 2) + 64 * qi;
if (qR < ROWS && ((qR % ROWS_H) >> 3) < L) {
const int hp_r = qR / ROWS_H, r = qR % ROWS_H, j = r >> 3, gh = r & 7;
const int64_t tok = (int64_t)b * L + j;
const __nv_bfloat16* src = p.qkv + tok * p.row_stride + q_off + (qh_base + hp_r * 8 + gh) * 64 + 16 * t;
qraw[qi][0] = *"""+_SX1+r"""src);
qraw[qi][1] = *"""+_SX1+r"""src + 8);
}
"""
_SB571=r"""  if (tid == 32) {
    S.totF=M*4;
    if (args.plan_grid_inv) {
      const uint32_t lo=(uint32_t)blockIdx.x*(uint32_t)S.totF, hi=lo+S.totF;
      const uint32_t qlo=__umulhi(lo,args.plan_grid_inv), qhi=__umulhi(hi,args.plan_grid_inv);
      S.f_lo=qlo+(lo-qlo*(uint32_t)args.grid >= (uint32_t)args.grid);
      S.f_hi=qhi+(hi-qhi*(uint32_t)args.grid >= (uint32_t)args.grid);
    } else {
      S.f_lo=range_lo(blockIdx.x,S.totF,args.grid);
      S.f_hi=range_lo(blockIdx.x+1,S.totF,args.grid);
    }
  }"""
_SP572=r"""args.ybuf[(size_t)(route0 + tok) * H + col] = y;
expert_sqsum += y * y;
}
}
if (r + 1 == end || st + 1 == STRIPS_B) {
if (tid < 128) {
const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
if (tok < n) sq[row * 8 + tok] = expert_sqsum;
expert_sqsum = 0.f;
}
__syncthreads();
"""
_SX572=r"""int last = 0;
if constexpr (CLUSTER) {
#if ATTN_HAS_CLUSTER
last = (int)ld_dsmem_u32(mapa(smem_u32(misc_s + 8), 0));
#endif
} else last = misc_s[8];
TL_STAMP(11);
if (last) {
__threadfence();
const float* base = p.ws + (int64_t)unit * G * ROWS * 66;
float* st_s = """+_SY9+r"""ring);
const int chunk_rows = max(1, min(rows_per, (int)(RING_BYTES / (G * 68 * 4))));
"""
_SY572=r"""uint32_t pa[4];
pa[0] = pack_f16x2(pr[0][0], pr[0][1]);
pa[1] = (LMAX > 1) ? pack_f16x2(pr[0][2], pr[0][3]) : 0u;
pa[2] = pack_f16x2(pr[1][0], pr[1][1]);
pa[3] = (LMAX > 1) ? pack_f16x2(pr[1][2], pr[1][3]) : 0u;
"""+_SX0+r"""n = 0; n < 8; ++n) mma_f16(o_acc[lm][n], pa, vb[n][0], vb[n][1]);
}
};
auto load_v_frags = [&](uint32_t sbase, int kb, uint32_t (&vb)[8][2]) {
const int c = 4 * hp + (g >> 1);
const int half = (g & 1) * 8;
"""
_SB572=_SP0+r"""tok=0;tok<MT/8;tok++) {
const uint4 v=xv[d][tok][J/2];
if constexpr(J%2==0)mma(acc[tok],a,v.x,v.y);else mma(acc[tok],a,v.z,v.w);
}
};
consume.template operator()<0>();consume.template operator()<1>();
consume.template operator()<2>();consume.template operator()<3>();
}
"""+_SP0+r"""d=0;d<D;d++)if(it+d+D<steps)issue(d,it+d+D);
}
"""
_SP573=r"""const float sfold = p.qk_scale * p.sm_scale * LOG2E * kscale;
const float qfold = ATTN_FP8_QK ? 1.f : sfold;
uint8_t* q_s8 = reinterpret_cast<uint8_t*>(q_s);
"""+_SX0+r"""qi = 0; qi < QITER; ++qi) {
const int qR = (tid >> 2) + 64 * qi;
const bool q_thread = qR < ROWS && ((qR % ROWS_H) >> 3) < L;
const unsigned q_mask = __ballot_sync(0xffffffffu, q_thread);
if (q_thread) {
const int hp_r = qR / ROWS_H, r = qR % ROWS_H, j = r >> 3;
float x[16];
const __nv_bfloat16* qb"""
_SX573=_SP0+r"""it=0;it<STEP;++it){
int base=w*STEP*16+it*16;
"""+_SP0+r"""n=0;n<2;++n){
int idx=base+g+8*n;uint4 r=lds128(smem_u32(raw+idx*64+((t^(idx&3))*16)));uint32_t kf[8];
cvt4_e4m3_f16(r.x,kf[0],kf[1]);cvt4_e4m3_f16(r.y,kf[2],kf[3]);cvt4_e4m3_f16(r.z,kf[4],kf[5]);cvt4_e4m3_f16(r.w,kf[6],kf[7]);
float z[4]={0,0,0,0};
"""+_SP0+r"""s=0;s<4;++s)mma_f16(z,qa[s],kf[s*2],kf[s*2+1]);
"""+_SP0+r"""row=0;row<MT;++row){
"""
_SY573=r"""}
TL_STAMP(13);
if (tid == 0 && rank == 0) p.counters[unit] = 0u;
}
}
if constexpr (CLUSTER) {
#if ATTN_HAS_CLUSTER
cluster_sync_all();
#endif
}
if (ATTN_TIMELINE && threadIdx.x == 0 && p.tl) p.tl[(size_t)blockIdx.x * TL_N + 15] = (clock64_() << 16) | (smid() & 0xffff);
}
"""
_SB573=r"""__shared__ float f8_sq[64];
if (tid < 64 && tid < args.M * TOPK) f8_sq[tid] = args.sumsq[tid];
const int f8_r = tid < TOPK ? args.doneA[tok * TOPK + tid] : -1;
__syncthreads();
if (tid < TOPK) {
const int r = f8_r;
route[tid] = r;
coef[tid] = r >= 0 ? gate * rsqrtf(f8_sq[r] * (1.f / H) + POST_NORM_EPS) : 0.f;
}
__syncthreads();
const int col = q * 1024 + tid * 2;
float o0 = 0.f, o1 = 0.f"""
_SP574=r"""}
#endif
struct Params {
const __nv_bfloat16* qkv;
const int32_t* seq;
const int64_t* loc;
const int32_t* pt;
uint8_t *kc, *vc;
const float *ks, *vs;
__nv_bfloat16* out;
float* ws;
unsigned* ctr;
"""
_SX574=r"""const uint32_t dst=smem_u32(ring+(j%STAGES)*STAGE_BYTES);
"""+_SP0+r"""it=0;it<N;++it) {
const int e=ptid+PRODUCERS*it,key=e>>3,c=e&7;
const uint32_t at=dst+key*ROWB+((c^swz(key))<<4);
cp_async16(at,p.k_cache+offsets[it],valid[it],pol);
cp_async16(at+TILE*ROWB,p.v_cache+offsets[it],valid[it],pol);
}
const int next=j+STAGES;
if(next<my_tiles && ptid<64) {
const int pos=k0+(t0+next)*64+ptid;
int* dst=pt_s+(next%PT_SLOTS)*64+ptid;
"""
_SY574=r"""unsigned xu_flip=0;
"""+_SP0+r"""slot=0;slot<STAGES;++slot) {
const int generations=max(0,(my_tiles+STAGES-1-slot)/STAGES)
-int(xu_first && slot==0);
xu_flip|=(generations&1)<<slot;
}
xu_epoch=(xu_epoch^xu_flip^(unsigned(xu_first)<<4)
^(unsigned(xu_qfirst)<<5))|64u;
xu_pending=selected&(selected-1);
asm volatile("bar.sync 0,256;" ::: "memory");
}
"""
_SB574=r"""  uint2 raw[4];
#pragma unroll
  for(int u=0;u<4;++u) {
    int r=row+(u/2)*8+(u%2);
    raw[u]=*reinterpret_cast<const uint2*>(p+r*128+((chunk^(r&7))*16)+within);
  }
#pragma unroll
  for(int u=0;u<2;++u) {
    unsigned x0=u?raw[0].y:raw[0].x,x1=u?raw[1].y:raw[1].x;
    unsigned y0=u?raw[2].y:raw[2].x,y1=u?raw[3].y:raw[3].x;
    unsigned a=shuffle_bytes(x0,x1,0x5140),b=shuffle_bytes(x0,x1,0x7362);
    unsigned c=shuffle_bytes(y0,y1,0x5140),d=shuffle_bytes(y0,y1,0x7362);
"""
_SY296=r"""      if(mx!=-INFINITY) {
        float alpha=exp2fast(maximum-mx),ls=0;maximum=mx;
#pragma unroll
        for(int n=0;n<4;++n) for(int e=0;e<2;++e) {scores[n][e]=exp2fast(scores[n][e]-mx);ls+=scores[n][e];}
        den=den*alpha+ls;
#pragma unroll
        for(int n=0;n<8;++n) {acc[n][0]*=alpha;acc[n][1]*=alpha;}
#pragma unroll
        for(int k=0;k<2;++k) {
          unsigned vl[8],vh[8];v_frag(vt,half*32+k*16,hk,group,sub,vl,vh);
          unsigned pa=halfpair(scores[2*k][0],scores[2*k][1]),pb=halfpair(scores[2*k+1][0],scores[2*k+1][1]);
#pragma unroll
"""
_SP162=r"""float s0 = 0.f, s1 = 0.f;
if (tok < n) {
float* yr = args.ybuf + (size_t)(sl.route0 + tok) * H;
yr[h0] = y00; yr[h1] = y10;
s0 = y00 * y00 + y10 * y10;
}
if (tok + 1 < n) {
float* yr = args.ybuf + (size_t)(sl.route0 + tok + 1) * H;
"""
_SP575=r"""const int c = e % 18, qq = (e / 18) % G, il = e / (18 * G);
const int R = rank + C * (r0 + il);
const float* src = base + (int64_t)qq * ROWS * 66;
float* dst = st_s + (il * G + qq) * 68;
if (c < 16) cp_async16(smem_u32(dst + 4 + 4 * c), src + 2 * ROWS + R * 64 + 4 * c, true, pol);
else if (c == 16) cp_async4(smem_u32(dst), src + R);
else cp_async4(smem_u32(dst + 1), src + ROWS + R);
}
"""
_SB296=r"""if (PH == 0 && blockIdx.x == 0) {
if (tid < NLOCAL) {
args.doneA[64 + tid] = t_cnt[tid];
args.doneA[96 + tid] = t_off[tid];
args.doneA[128 + tid] = tid < t_nsl ? t_slot_e[tid] : 0;
}
if (tid == 0) args.doneA[160] = t_nsl;
}"""
_SP297=_SP0+r"""z=0;z<4;++z) {
const int key=8*n+2*t+(z&1),pos=kb+key;
const bool ok=own ? key<8 && key<=((z<2)?2*w:2*w+1)
: pos<seq && pos>=((z<2)?lo:hi);
if(!ok)s[4*n+z]=-INFINITY;
}
}
"""
_SX297=r"""TL_STAMP(7);
if (owner && ks == 0) {
uint32_t kf[2][2 * KSTEPS];
"""+_SX0+r"""i = 0; i < 2; ++i) {
const int kk = g + 8 * i;
if (kk < L) {
#if ATTN_FP8_QK
"""
_SY297=r"""float* red="""+_SY9+r"""mem);
"""+_SP0+r"""j=0;j<MT/8;j++) {
"""+_SP0+r"""r=0;r<4;r++) {
const int tok=j*8+2*(lane%4)+(r&1),row=warp*16+lane/4+(r/2)*8;
red[(ng*MT+tok)*20+row]=acc[j][r];
}
"""
_SX575=r"""float* dst = rx_s + (rank * rows_per + i) * 68;
"""+_SX0+r"""d4 = 0; d4 < 4; ++d4)
*reinterpret_cast<float4*>(dst + 4 + 16 * t + 4 * d4) = make_float4(acc[4 * d4], acc[4 * d4 + 1], acc[4 * d4 + 2], acc[4 * d4 + 3]);
if (t == 0) { dst[0] = M; dst[1] = lsum; }
}
}
}
"""
_SY575=r"""{
kq[i] = cvt_f32x2_e4m3(x[2 * i] * kinv, x[2 * i + 1] * kinv);
vq[i] = cvt_f32x2_e4m3(y[2 * i] * vinv, y[2 * i + 1] * vinv);
}
const uint4 kqv = make_uint4(kq[0] | ((uint32_t)kq[1] << 16), kq[2] | ((uint32_t)kq[3] << 16),
kq[4] | ((uint32_t)kq[5] << 16), kq[6] | ((uint32_t)kq[7] << 16));
const uint4 vqv = make_uint4(vq[0] | ((uint32_t)vq[1] << 16), vq[2] | ((uint32_t)vq[3] << 16),
vq[4] | ((uint32_t)vq[5] << 16), vq[6] | ((uint32_t)vq[7] << 16));
"""
_SB575=r"""cvt4_e4m3_f16(reinterpret_cast<const uint32_t*>(&kqv)[i], kf[2 * i], kf[2 * i + 1]);
cvt4_e4m3_f16(reinterpret_cast<const uint32_t*>(&vqv)[i], vf[2 * i], vf[2 * i + 1]);
}
uint4* vd = """+_SP2+r"""vn_s + (n_h * LMAX + n_j) * 64 + 16 * t);
#if ATTN_FP8_QK
*"""+_SP2+r"""kn_s8 + (n_h * LMAX + n_j) * 64 + 16 * t) = kqv;
#else
uint4* kd = """+_SP2+r"""kn_s + (n_h * LMAX + n_j) * 64 + 16 * t);
"""
_SP576=r"""__nv_bfloat16*>(p.y)[size_t(i/16)*p.N+g*16+i%16]=__float2bfloat16(v);
else __stcg(p.part+size_t(blockIdx.x)*MT*16+i,v);
}
if(SPLIT==1){if constexpr(!ONE)stamp(p,7);return;}
__threadfence();__syncthreads();
if(ti==0){last=atomicAdd(p.count+g,1u)==unsigned(SPLIT-1);if(last)atomicExch(p.count+g,0u);}
__syncthreads();if constexpr(!ONE)stamp(p,5);
if(last)for(int i=ti;i<p.M*16;i+=NT) {
"""
_SX576=r"""
"""+_SX0+r"""n = 0; n < 2; ++n) {
s_acc[lm][n][0] = 0.f; s_acc[lm][n][1] = 0.f; s_acc[lm][n][2] = 0.f; s_acc[lm][n][3] = 0.f;
"""+_SX0+r"""s = 0; s < KSTEPS; ++s) {
if (ATTN_FP8_QK) mma_e4m3(s_acc[lm][n], qa[lm][s], kf[n][2 * s], kf[n][2 * s + 1]);
else mma_f16(s_acc[lm][n], qa[lm][s], kf[n][2 * s], kf[n][2 * s + 1]);
"""
_SY576=r"""if(it+d+D<STEPS)z[d]=load<CODEC,HEADER>(p,tile0+kg+(it+d+D)*KG,tid);
Meta meta=metadata<CODEC>(current,p,tile0+kg+(it+d)*KG,tid);
"""+_SP0+r"""j=0;j<4;j++){
unsigned a[4];fragment<CODEC>(a,current,meta,p,tile0+kg+(it+d)*KG,tid,j);
if constexpr(TRACE){if(it==0&&d==0&&j==0){ready<true,WARPS>(a[0]^a[1]^a[2]^a[3]);stamp<true>(p,3);}}
"""+_SP0+r"""t=0;t<MT/8;t++){
"""
_SB297=r"""__shared__ __align__(8) unsigned long long rxbar;
__shared__ unsigned last_arriver;
const unsigned ti=threadIdx.x,lane=ti%32,warp=ti/32,rw=warp%RG,kg=warp/RG,sp=blockIdx.x%C,g=blockIdx.x/C;
const unsigned row16=g*RG+rw,tid=(row16%4)*32+lane,kb0=sp*(KC/64),tile0=(row16/4)*(K/64)+kb0;
stamp<TRACE>(p,0);
Packet z[D];
"""+_SP0+r"""d=0;d<D;d++)if(d<STEPS)z[d]=load<CODEC,HEADER>(p,tile0+kg+d*KG,tid);
"""
_SB576=r"""uint4 c00, c01, sc0, c10, c11, sc1;
if (begin < end) {
const int sl = begin / (PH ? STRIPS_B : STRIPS_A);
const int st = begin % (PH ? STRIPS_B : STRIPS_A);
const int e = t_slot_e[sl];
const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
c00 = tiny_ldg4(p + o.code);
c01 = tiny_ldg4(p + o.code + 512);
"""
_SP577=r"""const int ns = next / (PH ? STRIPS_B : STRIPS_A);
const int nt = next % (PH ? STRIPS_B : STRIPS_A);
const uint8_t* np = args.bank + ((size_t)t_slot_e[ns] * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + nt * 2) * ITEM_BYTES;
if (h == 0) {
c00 = tiny_ldg4(np + o.code);
c01 = tiny_ldg4(np + o.code + 512);
sc0 = tiny_ldg4(np + o.scale);
} else {
"""
_SX577=r"""__syncthreads();
if(ti==0){unsigned counter,ticket;asm("mapa.shared::cluster.u32 %0,%1,0;":"=r"(counter):"r"(smem(&rxbar)));
asm volatile("atom.acq_rel.cluster.shared::cluster.add.u32 %0,[%1],1;":"=r"(ticket):"r"(counter):"memory");last_arriver=ticket==C-1;}
__syncthreads();
if(last_arriver){
for(int oi=ti;oi<M*ROW;oi+=NT){float v=0;
"""+_SP0+r"""q=0;q<C;q++){unsigned address;float part;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(address):"r"(smem(red+oi)),"r"(q));asm volatile("ld.shared::cluster.f32 %0,[%1];":"=f"(part):"r"(address):"memory");v+=part;}"""
_SY577=r"""uint32_t qa[4][4];
"""+_SP0+r"""s=0;s<4;++s){
qa[s][0]=*(uint32_t*)(qs+g*64+16*t+4*s);
qa[s][1]=0;
qa[s][2]=*(uint32_t*)(qs+g*64+16*t+4*s+2);
qa[s][3]=0;
}
"""
_SB577=r"""#if MOE_TMA
if (args.l2pf && old < (args.grid >> 1)) {
const long long nsl = args.grid >> 1;
const long long per = ((args.l2pf_bytes + nsl - 1) / nsl + 15) & ~15LL;
const long long o0 = per * old, o1 = (o0 + per < args.l2pf_bytes) ? o0 + per : args.l2pf_bytes;
for (long long o = o0; o < o1; o += 32768) {
const uint32_t n = (uint32_t)((o1 - o < 32768 ? o1 - o : 32768)) & ~15u;
if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(args.l2pf + o), "r"(n) : "memory");
"""
_SP578=r"""const int gc = blockIdx.x - unit * NC;
const int grp = gc / C;
int rank = gc - grp * C;
#if ATTN_HAS_CLUSTER
if constexpr (CLUSTER) rank = (int)cluster_rank();
#endif
const int ci = grp * C + rank;
const bool owner = (ci == 0);
"""
_SX578=r"""const float2 cs=angles[j*32+c*8+d];const float e=x[2*d],o=x[2*d+1];
x[2*d]=e*cs.x-o*cs.y;x[2*d+1]=e*cs.y+o*cs.x;
}
}
"""+_SP0+r"""d=0;d<8;++d) {
const uint16_t k8=cvt_f32x2_e4m3(x[2*d]*kinv,x[2*d+1]*kinv);
const uint16_t v8=cvt_f32x2_e4m3("""+_SB1+r"""vb[2*d])*vinv,"""+_SB1+r"""vb[2*d+1])*vinv);
"""
_SY578=_SP0+r"""d=0;d<8;++d) {
const float2 cs=angles[j*32+c*8+d]; const float e=x[2*d], o=x[2*d+1];
x[2*d]=e*cs.x-o*cs.y; x[2*d+1]=e*cs.y+o*cs.x;
}
}
"""+_SP0+r"""d=0;d<8;++d) {
"""
_SB578=r"""torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor out, torch::Tensor workspace, torch::Tensor counters, torch::Tensor inv_freq,
torch::Tensor timeline,
int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
double rope_theta, double qk_scale, double sm_scale, int64_t C, int64_t G, int64_t use_cluster) {
using namespace attn_m218;
Params p;
p.qkv"""
_SP579=r"""const int r=(tid-128)/2,c=tid&1,j=r/8,qh=h*8+r%8;
const auto* in=p.qkv+((size_t)b*8+j)*p.STR+qh*64+c*32;
uint4 qv[4];
"""+_SP0+r"""k=0;k<4;++k)qv[k]=*(const uint4*)(in+8*k);
{const float invl=p.inv[lane];
"""+_SP0+r"""i=tid-128;i<256;i+=128){float sn,cs;sincosf((seq+i/32)*invl,&sn,&cs);angles[i]=make_float2(cs,sn);}}
"""
_SX579=r"""#pragma unroll
      for(int n=0;n<4;++n) {
        float even[4]={0,0,0,0},odd[4]={0,0,0,0};
#pragma unroll
        for(int k=0;k<2;++k) {
          mma(even,qa[2*k][0],qa[2*k][1],qa[2*k+1][0],qa[2*k+1][1],widen<false>(words[n][2*k]),widen<true>(words[n][2*k]));
          mma(odd,qa[2*k][0],qa[2*k][1],qa[2*k+1][0],qa[2*k+1][1],widen<false>(words[n][2*k+1]),widen<true>(words[n][2*k+1]));
        }
"""
_SY579=_SX0+r"""q = 0; q < 2; ++q) {
const float2 xy = """+_SP4+r"""*"""+_SY21+r"""&qr[q]));
float ss = xy.x*xy.x+xy.y*xy.y;
"""+_SX0+r"""d = 16; d; d >>= 1) ss += """+_SP1+r"""ss,d);
const float norm = rsqrtf(ss*(1.f/64.f)+1e-5f);
const float x = xy.x*norm, y = xy.y*norm;
"""
_SB579=r"""if (rank == C-1 && w == 0) {
const float2 xy = """+_SP4+r"""*"""+_SY21+r"""&nkraw));
const float2 vv = """+_SP4+r"""*"""+_SY21+r"""&nvraw));
float ss = xy.x*xy.x+xy.y*xy.y;
"""+_SX0+r"""d = 16; d; d >>= 1) ss += """+_SP1+r"""ss,d);
const float norm = rsqrtf(ss*(1.f/64.f)+1e-5f)/ks;
const float x = xy.x*norm, y = xy.y*norm;
"""
_SP580=r"""}
float xl=-INFINITY,xh=-INFINITY;
"""+_SP0+r"""n=0;n<8;++n) {
xl=fmaxf(xl,fmaxf(s[4*n],s[4*n+1]));xh=fmaxf(xh,fmaxf(s[4*n+2],s[4*n+3]));
}
xl=fmaxf(xl,"""+_SP1+r"""xl,1));xl=fmaxf(xl,"""+_SP1+r"""xl,2));
xh=fmaxf(xh,"""+_SP1+r"""xh,1));xh=fmaxf(xh,"""+_SP1+r"""xh,2));
"""
_SX580=_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
"""+_SP0+r"""n=0;n<8;++n){o[4*n]*=alpha.x;o[4*n+1]*=alpha.x;o[4*n+2]*=alpha.y;o[4*n+3]*=alpha.y;}
"""+_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
}
for(int j=1;j<count;++j){
"""
_SY580=r"""asm("prmt.b32 %0,%1,%2,0x5140;":"=r"(a[0]):"r"(l0),"r"(h0));
asm("prmt.b32 %0,%1,%2,0x7362;":"=r"(a[1]):"r"(l0),"r"(h0));
asm("prmt.b32 %0,%1,%2,0x5140;":"=r"(a[2]):"r"(l1),"r"(h1));
asm("prmt.b32 %0,%1,%2,0x7362;":"=r"(a[3]):"r"(l1),"r"(h1));
}
struct P {const uint4* w;const unsigned* h;const uint16_t* raw;const __nv_bfloat16* x;
"""
_SB580=r"""if(sp==owner)inbound[sp*SPAN+slot]=v;
else{unsigned dst,bar;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(dst):"r"(smem(inbound+sp*SPAN+slot)),"r"(owner));asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(bar):"r"(smem(&rxbar)),"r"(owner));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0],%1,[%2];"::"r"(dst),"f"(v),"r"(bar):"memory");}
}
__syncthreads();
if(RED==1||sp==0){unsigned done,b=smem(&rxbar);do{asm volatile("{.reg .pred p;mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],0;selp.u32 %0,1,0,p;}":"=r"(done):"r"(b):"memory");}while(!done);
stamp<TRACE>(p,7);
"""
_SP298=r"""int v=NCONS;
if(lane < KCH) {
"""+_SP0+r"""q=0;q<2;++q) v=min(v,ld_acquire(args.doneA+id.slot*RT_A+lane*2+q));
}
rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
"""
_SP581=r"""if constexpr (CLUSTER) {
#if ATTN_HAS_CLUSTER
if (C > 1) cluster_sync_all();
#endif
}
TL_STAMP(9);
"""
_SX581=r"""}
}
const float off_lo = (m_lo[lm] == -INFINITY) ? 0.f : (m_lo[lm] - P_OFFSET);
float pr[2][4];
"""+_SX0+r"""n = 0; n < 2; ++n) {
"""
_SY581=_SX0+r"""nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
}
{
uint32_t b[NTMAX][2];
if constexpr (NT == 1) {
"""
_SB581=r"""const float nl=fmaxf(ml,xl),nh=fmaxf(mh,xh);
const float al=nl==-INFINITY?1.f:ex2(ml-nl),ah=nh==-INFINITY?1.f:ex2(mh-nh);
ml=nl;mh=nh;
const float offl=ml==-INFINITY?0.f:ml-8.f,offh=mh==-INFINITY?0.f:mh-8.f;
float sl=0,sh=0;
#pragma unroll
"""
_SP582=r"""if(++rs_==RAW_STAGES){rs_=0;rp_^=1;}
if(++hs_==HALF_STAGES){hs_=0;hq_^=1;}
}
if(count) {
mb_wait(bars+(2*RAW_STAGES+hs_)*8,hq_);pv(count-1,hs_);
wait<0>();TILE_STAMP(count-1,9);mb_arrive(bars+(2*RAW_STAGES+HALF_STAGES+hs_)*8);
"""
_SX582=_SP0+r"""z=0;z<32;++z)o[z]=0;
float ml=-INFINITY,mh=-INFINITY,ll=0,lh=0;
uint32_t qf[8];
{
const int rl=w*16+g,rh=rl+8;
"""
_SY582=r"""}
}
}
stamp(3);
"""+_SP0+r"""row=0;row<MT;++row){mx[row]=fmaxf(mx[row],"""+_SP1+r"""mx[row],1));mx[row]=fmaxf(mx[row],"""+_SP1+r"""mx[row],2));if(t==0)red[w*16+row*8+g]=mx[row];}
"""
_SB582=r"""if (G > 1) {
__threadfence();
if constexpr (CLUSTER) {
#if ATTN_HAS_CLUSTER
cluster_sync_all();
#endif
"""
_SP583=r"""}
if (done) {
fence_proxy_async_global();
consumer_bar();
if (tid == 0) { __threadfence(); red_release_add(xn_ready, done); }
}
"""
_SX583=r"""if (lane == 0) stage_code[s] = -1;
__syncwarp();
#if MOE_TMA
if (lane == 0) mbar_arrive(full0 + 8 * s);
#else
__threadfence_block();
"""
_SY583=r"""} else {
if (id.slot != rdy_slot) { rdy_slot = id.slot; rdy_mask = 0; }
const int rs0 = range_size(S, code0);
const uint32_t need = (rs0 == 32 ? 0xffffffffu : ((1u << rs0) - 1u)) << id.kc;
if (!bitem && (rdy_mask & need) != need) {
while (true) {
"""
_SB583=r"""const float ks = *p.ks, vs = *p.vs;
const float kinv=1.f/ks,vinv=1.f/vs;
uint8_t* qs = sm + Q_OFF;
__half* ns = reinterpret_cast<__half*>(sm + NEW_OFF);
float2* angles = """+_SY32+r"""sm + ANG_OFF);
int* indices = reinterpret_cast<int*>(sm + IDX_OFF);
"""
_SP584=r"""#endif
using attn_m218::smem_u32;
using attn_m218::cvt4_e4m3_f16;
using attn_m218::cvt_f32x2_e4m3;
using attn_m218::pack_f16x2;
using attn_m218::ex2;
"""
_SX584=r"""#ifndef AS_TIMELINE
#define AS_TIMELINE 0
#endif
struct P {
const __nv_bfloat16* qkv; const int* seq; const int64_t* loc; const int* pt;
uint8_t* kc;uint8_t* vc; const float* ks;const float* vs; __nv_bfloat16* out;
"""
_SY584=r"""#ifndef DL_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DL_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define DL_PDL_ENTRY() do { } while (0)
#endif
"""
_SB584=r"""smr23_end<0,false>(args, id, sl, NT, got, w, lane, acc);
"""+_SP0+r"""a=0;a<NTMAX;++a) {
"""+_SP0+r"""b=0;b<4;++b) acc[a][b]=0.f;
}
"""
_SP585=r"""}
}
#else
if(threadIdx.x==0)asm volatile("trap;");
#endif
}
"""
_SX585=r"""o.code = (uint32_t)(((w * 2) * 32 + lane) * 16);
#if MOE_HELPER || MF_LOCAL
o.scale = (uint32_t)((w * 8 + (lane >> 2)) * (MF_DUP ? 64 : 32));
#else
o.scale = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);
#endif
"""
_SY585=r"""TL_STAMP(2);
const int ntiles_all = (nkeys + TILE - 1) / TILE;
const int data_begin=unit_begin+8;
const int t0=max(xu_plan[66],data_begin)-data_begin;
const int t1=max(0,min(xu_plan[67],unit_end)-data_begin);
const int my_tiles=nkeys>0?t1-t0:0;
"""
_SP99=r"""b[0][0] = bq[0]; b[0][1] = bq[1];
} else {
"""+_SX0+r"""np = 0; np < NT / 2; ++np)
"""
_SX162=r"""float acc[MT/8][4]={};
for(int it=0;it<steps;it+=D) {
"""+_SP0+r"""d=0;d<D;d++) if(it+d<steps) {
"""
_SX298=_SP0+r"""tok=0;tok<MT/8;tok++) {
const int token=tok*8+lane/4;
if(token<p.M) {
"""
_SY298=r"""const int tg = t0 + j;
const int idx0 = tg * TILE;
const int nvalid = nkeys - idx0;
const bool mask = (nvalid < TILE) || (tg == 0 && thr_max > 0);
"""
_SB298=r"""else {
"""+_SX0+r"""sub = ks; sub < 4; sub += KSLOTS) subtile(j % STAGES, sub * 16, mask, idx0 + sub * 16, nkeys);
}
"""
_SP299=r"""constexpr int WROWS = 16 * MT_WARP;
constexpr int RING_BYTES = STAGES * STAGE_BYTES > 34816 ? STAGES * STAGE_BYTES : 34816;
constexpr int PT_SLOTS = 2 * STAGES;
static_assert((KSLOTS - 1) * 2 * ROW_HALVES * WROWS * 68 * 4 <= RING_BYTES, "the warp-partial buffers must fit in the ring")"""
_SX299=r"""constexpr int ROWS_H = 8 * LMAX;
constexpr int ROWS = 2 * ROWS_H;
constexpr int MT_TOTAL = (ROWS_H + 15) / 16;
constexpr int MT_WARP = (LMAX == 1) ? 1 : 2;
"""
_SY299=_SP0+r"""j=0;j<MT/8;j++) {
"""+_SP0+r"""r=0;r<4;r++) {
"""
_SB299=r"""for(int st=0;st<2;++st) {
"""+_SP0+r"""z=0;z<4;++z)asm volatile("" : "+r"(pp[st][z]) :: "memory");
}
"""
_SP300=r"""__nanosleep(128);
}
fence_proxy_async_global();
}
"""
_SB585=r"""const float* e = rx_s + i * 68;
M = e[0]; Ls = e[1];
const float2 ov = *"""+_SP14+r"""e + 4 + 2 * lane);
o0 = ov.x; o1 = ov.y;
"""
_SP586=r"""
"""+_SX0+r"""n = 0; n < 2; ++n) {
#pragma unroll
"""
_SX300=r"""uint4 kraw[2], vraw[2];
int64_t new_row = 0;
const int nR = (tid-64) >> 2;
const int n_j = nR >> 1, n_h = nR & 1;
"""
_SY300=r"""if (new_thread) {
const int64_t tok = (int64_t)b * L + n_j;
const __nv_bfloat16* ksrc = p.qkv + tok * p.row_stride + k_off + (hkv_base + n_h) * 64 + 16 * t;
const __nv_bfloat16* vsrc = p.qkv + tok * p.row_stride + v_off + (hkv_base + n_h) * 64 + 16 * t;
"""
_SX586=r"""}
const uint32_t baddr = smem_u32(rows + min(lane & 7, n - 1) * 8208 + (lane >> 3) * 16 + warp * 256);
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
"""
_SY586=r"""const float e = x[2 * i], o = x[2 * i + 1];
x[2 * i] = e * cs.x - o * cs.y;
x[2 * i + 1] = e * cs.y + o * cs.x;
}
"""
_SB586=r"""float expert_sqsum = 0.f;
uint4 code0[4], code1[4], scales[4];
if (begin < end) {
const int sl = begin / (PH ? STRIPS_B : STRIPS_A);
"""
_SP587=r"""args.doneA[tid] = t_tok_route[tid];
args.sumsq[tid] = 0.f;
}
const int total = t_nsl * (PH ? STRIPS_B : STRIPS_A);
"""
_SX587=r"""alpha=make_float2(al,ah);
};
auto pack_p=[&]() {
#pragma unroll
"""
_SY587=r"""if (__any_sync(0xffffffffu, grow)) {
const float sc_lo = ex2(m_lo[lm] - mn_lo);
l_lo[lm] *= sc_lo;
m_lo[lm] = mn_lo;
"""
_SB587=r"""t_cnt[lane] = 0;
__syncwarp();
if (l != 255 && lane == __ffs(census0) - 1) t_cnt[l] = __popc(census0);
__syncwarp();
"""
_SP588=r"""const unsigned n_mask = __ballot_sync(0xffffffffu, new_thread);
if (new_thread) {
float x[16], y[16];
const __nv_bfloat16* kb16"""
_SX588=r"""void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
"""
_SY588=r"""cp_async16(smem_u32(rows + t * 8208 + k * 16), src + k * 8);
}
asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
__syncthreads();
"""
_SB588=r"""}
"""+_SY0+r"""stamp(P p,int s) {
if(p.trace && threadIdx.x==0){unsigned long long t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t));p.trace[blockIdx.x*8+s]=t;}
}
"""
_SP589=r"""uint32_t gate_r[GROWS];
"""+_SX0+r"""k = 0; k < GROWS; ++k) {
gate_r[k] = 0u;
"""
_SY358=r"""griddep_launch_dependents();
__shared__ int t_cnt[NLOCAL], t_off[NLOCAL + 1], t_slot_e[NLOCAL], t_slot_of[NLOCAL];
__shared__ int t_nsl;
__shared__ int16_t t_route_tok[TINY_MAXM * TOPK], t_tok_route[TINY_MAXM * TOPK]"""
_SY131=r"""kraw[0] = *"""+_SX1+r"""ksrc);
kraw[1] = *"""+_SX1+r"""ksrc + 8);
vraw[0] = *"""+_SX1+r"""vsrc);
vraw[1] = *"""+_SX1+r"""vsrc + 8);
"""
_SB358=r"""static_assert(M<=8 && !ROUTER && XMODE==2 && STEPS<=8);
uint4 bx[STEPS][2];
"""+_SP0+r"""s=0;s<STEPS;s++){
"""
_SP359=r"""unsigned b0=(j&1)?v.z:v.x,b1=(j&1)?v.w:v.y;
mma(acc[t],a,b0,b1);}}
}
if constexpr(XMODE==1){asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
"""
_SX359=_SP0+r"""q=1;q<KG;q++)v+=red[src+q];values[j]=v;}}
__syncthreads();
#pragma unroll
"""
_SY359=r"""for(int oi=ti;oi<M*ROW;oi+=NT){const int tok=oi/ROW,row=oi%ROW,src=tok*RSTR+row*(KG+1);float v=red[src];
"""+_SP0+r"""q=1;q<KG;q++)v+=red[src+q];
const int owner=RED==0?0:oi%C;const int slot=RED==0?oi:oi/C;constexpr int SPAN=RED==0?M*ROW:M*ROW/C;
"""
_SB359=r"""if(alpha.x!=1.f){o[4*n]*=alpha.x;o[4*n+1]*=alpha.x;}
if(alpha.y!=1.f){o[4*n+2]*=alpha.y;o[4*n+3]*=alpha.y;}
}
};
"""
_SP360=r"""#else
if(threadIdx.x==0)asm volatile("trap;");
#endif
}
"""
_SX360=r"""producers_sync();mb_arrive(bars+(j%RAW_STAGES)*8);
}
}
if(count)raw_ready(count-1);
"""
_SY360=r"""for(int j=0;j<count;++j) {
TILE_STAMP(j,2);
if(j>=HALF_STAGES)mb_wait(bars+(2*RAW_STAGES+HALF_STAGES+j%HALF_STAGES)*8,((j/HALF_STAGES)-1)&1);
TILE_STAMP(j,3);
"""
_SB360=r"""__half* dst=reinterpret_cast<__half*>(half)+key*64;
*"""+_SP2+r"""dst+(((cc*2)^(key&7))*8))=make_uint4(f[0],f[1],f[2],f[3]);
*"""+_SP2+r"""dst+(((cc*2+1)^(key&7))*8))=make_uint4(f[4],f[5],f[6],f[7]);
}
"""
_SP361=r"""for(int n=0;n<4;++n)cvt4_e4m3_f16(z[n],vb[n*2][pair],vb[n*2+1][pair]);
}
"""+_SP0+r"""n=0;n<8;++n)mma_f16(out[n],probs[it],vb[n][0],vb[n][1]);
"""
_SX361=_SP0+r"""row=0;row<MT;++row){
den[row]+="""+_SP1+r"""den[row],1);den[row]+="""+_SP1+r"""den[row],2);if(t==0)red[w*16+row*8+g]=den[row];
#pragma unroll
"""
_SY361=r"""}
__syncthreads();
#if __CUDA_ARCH__ >= 900
float* rx=red+W*16;
"""
_SB361=r"""for (int c = c0; c < c1; ++c) {
const int r = c * 32 + lane;
const int l = r < R ? (int)loc8[r] : 255;
const uint32_t m = __match_any_sync(0xffffffffu, l);
"""
_SP362=r"""if (l != 255 && (m & lt) == 0) tb_cnt[warp][l] += __popc(m);
__syncwarp();
}
consumer_bar();
"""
_SX362=r"""if (tid == 0 && rank == 0) misc_s[8] = (atomicAdd(p.counters + unit, 1u) == (unsigned)(G - 1)) ? 1 : 0;
if constexpr (CLUSTER) {
#if ATTN_HAS_CLUSTER
cluster_sync_all();
"""
_SY219=_SX0+r"""a = 0; a < NTMAX; ++a)
"""+_SX0+r"""b = 0; b < 4; ++b) acc[a][b] = 0.f;
"""
_SY362=r"""const int b = unit / p.pairs, pair = unit - b * p.pairs;
const int L = p.L;
const int hkv_base = pair * 2;
const int qh_base = hkv_base * (p.hq / p.hkv);
"""
_SB362=r"""const int q_off = 0, k_off = p.hq * 64, v_off = (p.hq + p.hkv) * 64, gate_off = (p.hq + 2 * p.hkv) * 64;
TL_STAMP(0);
const int seq = p.seq_lens[b];
const float kscale = *p.k_scale, vscale = *p.v_scale;
"""
_SB219=r"""const int k1 = seq;
const int nkeys = k1 - k0;
TL_STAMP(2);
const int ntiles_all = (nkeys + TILE - 1) / TILE;
"""
_SP363=r"""const int pl=seq+2*w, ph=pl+1;
const int lo=p.window?max(0,pl-p.window+1):0, hi=p.window?max(0,ph-p.window+1):0;
if(own || kb+63>=seq || kb<hi) {
#pragma unroll
"""
_SX363=r"""s[8*st]=a;s[8*st+1]=bb;s[8*st+2]=c;s[8*st+3]=d;
s[8*st+4]=e;s[8*st+5]=f;s[8*st+6]=gg;s[8*st+7]=h;
}
ll=ll*al+sl;lh=lh*ah+sh;
"""
_SY363=r"""st_dsmem_f32x2(remote+16+8*lane,a,bb);
if(lane==0)st_dsmem_f32x2(remote,m,ds);
}
stamp(7);
"""
_SB363=_SY7+r"""smem_u32(const void* p) {
return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
"""+_SY0+r"""mbar_init(uint32_t bar, uint32_t count) {
"""
_SP364=r"""float x[16], ss=0;
"""+_SP0+r"""d=0;d<16;++d) { x[d]="""+_SB1+r"""kb[d]); ss+=x[d]*x[d]; }
ss+="""+_SP1+r"""ss,1); ss+="""+_SP1+r"""ss,2);
"""
_SX364=r"""uint64_t ds[2],qa[2];
"""+_SP0+r"""st=0;st<2;++st){ds[st]=desc8(kb)+uint64_t(2*st);qa[st]=desc8(smem_u32(qs+hp*4096))+uint64_t(2*st);}
#pragma unroll
"""
_SY364=r"""__syncthreads();
auto raw_ready=[&](int j) {mb_wait(bars+(j%RAW_STAGES)*8,(j/RAW_STAGES)&1);};
auto raw_release=[&](int j) {mb_arrive(bars+(RAW_STAGES+j%RAW_STAGES)*8);};
auto v_ready=[&](int j) {mb_wait(bars+(2*RAW_STAGES+j%HALF_STAGES)*8,(j/HALF_STAGES)&1);};
"""
_SB364=r"""float sn, cs;
sincosf(float(seq + (tid >> 5)) * p.inv[tid & 31], &sn, &cs);
angles[tid] = make_float2(cs,sn);
}
"""
_SP365=r"""const auto* src=qkv+(int64_t(b)*8+j)*p.stride+h*64+c*16;
asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(early_q[0].x),"=r"(early_q[0].y),"=r"(early_q[0].z),"=r"(early_q[0].w) : "l"(src) : "memory");
asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(early_q[1].x),"=r"(early_q[1].y),"=r"(early_q[1].z),"=r"(early_q[1].w) : "l"(src+8) : "memory");
}
"""
_SP220=r"""#pragma unroll
      for(int st=0;st<8;++st) {
        const float a=ex2(fmaf(s[8*st],score_scale,-offl)),bb=ex2(fmaf(s[8*st+1],score_scale,-offl)),c=ex2(fmaf(s[8*st+2],score_scale,-offh)),d=ex2(fmaf(s[8*st+3],score_scale,-offh));
        const float e=ex2(fmaf(s[8*st+4],score_scale,-offl)),f=ex2(fmaf(s[8*st+5],score_scale,-offl)),gg=ex2(fmaf(s[8*st+6],score_scale,-offh)),h=ex2(fmaf(s[8*st+7],score_scale,-offh));
"""
_SX365=r"""float nb = v[i] * r1;
if (!p.input_scale && p.post_w) nb *= pw[i];
nb = rbf(nb);
ns[i] = p.gate_cw ? al[i] * s[i] + be[i] * nb : s[i] + nb;
"""
_SY365=r"""float ss=x*x+y*y;
"""+_SP0+r"""d=16;d;d/=2)ss+="""+_SP1+r"""ss,d);
float inv=rsqrtf(ss/64+1e-5f)*p.qscale;x*=inv;y*=inv;
"""
_SB365=r"""p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
"""
_SP366=r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
"""
_SB131=r"""if(own){const auto* src=p.qkv+((size_t)b*8+nj)*p.STR+p.HQ*64+h*64+nc*4;
kin=*(const uint2*)src;vin=*(const uint2*)(src+p.HK*64);
dest=p.loc[(size_t)b*8+nj]*p.HK*64+h*64+nc*4;
}
"""
_SX366=_SX0+r"""nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
}
}
"""
_SX220=r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
"""
_SY366=r"""if (lane == 0) { wsu[R] = M; wsu[ROWS + R] = Ls; }
*"""+_SY32+r"""wsu + 2 * ROWS + R * 64 + 2 * lane) = make_float2(o0, o1);
}
}
"""
_SB366=r"""}
}
};
if(ps==1)produce(std::true_type{});else produce(std::false_type{});
"""
_SP367=r"""pp[st>>1][2*(st&1)]=pack4_p8(s[8*st],s[8*st+1],s[8*st+4],s[8*st+5]);
pp[st>>1][2*(st&1)+1]=pack4_p8(s[8*st+2],s[8*st+3],s[8*st+6],s[8*st+7]);
}
#pragma unroll
"""
_SX367=r"""mb_wait(RF(j%RING),(j/RING)&1);
mb_wait(VF((j-1)%RING),((j-1)/RING)&1);
score(s,j);pv(j-1);wait<1>();mb_arrive(RE(j%RING));
float2 alpha;softmax(j,alpha);
"""
_SY367=r"""}
float mx=-CUDART_INF_F;
"""+_SP0+r"""i=0;i<N;++i)mx=fmaxf(mx,ms[i]);
"""
_SB367=r"""torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor out, torch::Tensor workspace, torch::Tensor counters, torch::Tensor inv_freq,
torch::Tensor timeline,
int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window,
"""
_SP368=r"""#ifndef MOE_W8
#define MOE_W8 0
#endif
constexpr int NCONS = 16;
"""
_SX368=r"""{
uint32_t b[NTMAX][2];
if constexpr (NT == 1) {
ldmatrix_x4(lb1 + 0, bq[0], bq[1], bq[2], bq[3]);
"""
_SY368=r"""{
uint32_t b[NTMAX][2];
if constexpr (NT == 1) {
ldmatrix_x4(lb1 + 128, bq[0], bq[1], bq[2], bq[3]);
"""
_SB368=r"""const uint8_t* l2pf;
long long l2pf_bytes;
int mode_hi;
#if MOE_WGHOT_HOST
"""
_SP369=r"""const double a = (double)ang;
const double k = rint(a * 0.15915494309189535);
const double r = fma(-k, 6.283185307179586, a);
__sincosf((float)r, sn, cs);
"""
_SY220=r"""*reinterpret_cast<uint16_t*>(sq+vg8(w+4*q,2*lane)) = f2_to_e4m3x2(x*co-y*si,x*si+y*co);
}
uint16_t nk = 0, nv = 0;
int64_t loc = 0;
"""
_SX369=r"""const float gt0 = """+_SX2+r"""acc[nt][0] * gsv)), up0 = """+_SX2+r"""acc[nt][2] * gsv));
const __nv_bfloat16 v0 = __float2bfloat16(gt0 / (1.f + __expf(-gt0)) * up0);
const float gt1 = """+_SX2+r"""acc[nt][1] * gsv)), up1 = """+_SX2+r"""acc[nt][3] * gsv));
const __nv_bfloat16 v1 = __float2bfloat16(gt1 / (1.f + __expf(-gt1)) * up1);
"""
_SY369=r"""if (lane == 0) red[warp][r * MT + t] = v;
}
__syncthreads();
if (tid < ROWS * MT) {
"""
_SB369=r"""for (long long o = o0; o < o1; o += 32768) {
const unsigned n = (unsigned)((o1 - o < 32768) ? (o1 - o) : 32768) & ~15u;
if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(b + o), "r"(n) : "memory");
}
"""
_SP370=r"""    float r=rsqrtf(sum8(square)/64.f+1e-5f),scale=a.logscale*s.scales[0];
    unsigned qwords[4];
#pragma unroll
    for(int e=0;e<4;++e) qwords[e]=halfpair(vals[2*e]*r*scale,vals[2*e+1]*r*scale);
"""
_SX370=r"""    unsigned qa[4][2];
    uint4 q0=*"""+_SX1+r"""s.q+(hk*8+group)*128+sub*32);
    uint4 q1=*"""+_SX1+r"""s.q+(hk*8+group)*128+sub*32+16);
    qa[0][0]=q0.x;qa[0][1]=q0.y;qa[1][0]=q0.z;qa[1][1]=q0.w;
"""
_SY627=r"""const float coeff = fin_c[i * TOPK + k];
const unsigned* packed = reinterpret_cast<const unsigned*>(&values[k]);
"""+_SX0+r"""p = 0; p < 4; ++p) {
"""
_SB220=r"""uint4 result;
unsigned* packed = reinterpret_cast<unsigned*>(&result);
"""+_SX0+r"""p = 0; p < 4; ++p) {
"""
_SY370=r"""uint4 cw, sw;
{
uint32_t b[NTMAX][2];
if constexpr (NT == 1) {
"""
_SB370=r"""float x[32],ss=0;
const __nv_bfloat16* qb=(const __nv_bfloat16*)qv;
"""+_SP0+r"""d=0;d<32;++d){x[d]="""+_SB1+r"""qb[d]);ss+=x[d]*x[d];}
"""
_SP371=r"""sl+=a+bb+e+f;sh+=c+d+gg+h;
pp[st>>1][2*(st&1)]=pack4_p8(a,bb,e,f);
pp[st>>1][2*(st&1)+1]=pack4_p8(c,d,gg,h);
}
"""
_SY29=r"""}
}
__syncthreads();
"""
_SP132=r"""C10_CUDA_CHECK(cudaGetLastError());
}
}
"""
_SX132=_SP0+r"""z=0;z<4;++z)asm volatile("" : "+r"(pp[st][z]) :: "memory");
}
"""
_SP221=_SP0+r"""z=0;z<2;++z){int r=split+((tid>>5)+8*z)*C;if(r<64){int j=r/8,qh=h*8+r%8;gates[z]=*(const uint32_t*)(p.qkv+((size_t)b*8+j)*p.STR+(p.HQ+2*p.HK+qh)*64+2*lane);}}
#endif
"""
_SX371=r"""const int R = rank + C * i;
if ((R % ROWS_H) >> 3 >= L) continue;
float M = -INFINITY, Ls = 0.f, o0 = 0.f, o1 = 0.f;
"""
_SY371=_SX0+r"""q = 1; q < KSLOTS; ++q) {
const int slot = ((q - 1) * 2 + hp) * ROW_HALVES + rh;
"""
_SB371=r"""yr[h0] = y01; yr[h1] = y11;
s1 = y01 * y01 + y11 * y11;
}
"""
_SP372=r"""torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
torch::Tensor out, torch::Tensor ws, torch::Tensor ctr, torch::Tensor inv, torch::Tensor timeline,
int64_t hq, int64_t hkv, int64_t page, int64_t window, double theta,
"""
_SX372=r"""kd[0] = make_uint4(kf[0], kf[1], kf[2], kf[3]); kd[1] = make_uint4(kf[4], kf[5], kf[6], kf[7]);
#endif
vd[0] = make_uint4(vf[0], vf[1], vf[2], vf[3]); vd[1] = make_uint4(vf[4], vf[5], vf[6], vf[7]);
"""
_SY372=r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
"""
_SB372=r"""for (int r0 = 0; r0 < rows_per; r0 += chunk_rows) {
const int nr = min(chunk_rows, rows_per - r0);
const int ncopies = nr * G * 18;
"""
_SP373=r"""const int kc=(kb1-kb0)*64,xs=kc+8,steps=(kb1-kb0)/NG;
const int tile0=(g/4)*(p.K/64)+kb0;
if constexpr(!ONE)stamp(p,0);
"""
_SX87=r"""const uint32_t a0 = w & M0;
const uint32_t a1 = __funnelshift_r(w, w, 4) & M0;
const uint32_t a2 = (w << 6) & M0;
"""
_SX373=r"""if (tok < n) {
const int col = st * 16 + row;
const float y"""
_SY373=_SX0+r"""n = 0; n < 8; ++n) {
o_acc[lm][n][0] *= sc_lo; o_acc[lm][n][1] *= sc_lo;
"""
_SB373=r"""} else {
"""+_SX0+r"""np = 0; np < NT / 2; ++np)
"""
_SP374=r"""const int lg = p.lg_ps;
const int ps = p.page_size;
const int32_t* pt_b = p.page_table + (int64_t)b * p.max_pages;
"""
_SX374=r"""const float a=ex2(s[8*st]-offl),bb=ex2(s[8*st+1]-offl),c=ex2(s[8*st+2]-offh),d=ex2(s[8*st+3]-offh);
const float e=ex2(s[8*st+4]-offl),f=ex2(s[8*st+5]-offl),gg=ex2(s[8*st+6]-offh),h=ex2(s[8*st+7]-offh);
sl+=a+bb+e+f;sh+=c+d+gg+h;
"""
_SY374=_SX0+r"""r = 0; r < ROWS; ++r)
#pragma unroll
"""
_SB374=r"""sc0 = tiny_ldg4(p + o.scale);
c10 = tiny_ldg4(p + ITEM_BYTES + o.code);
c11 = tiny_ldg4("""
_SP375=r"""if (PH == 1) griddep_wait();
"""+_SB13+r"""r = begin; r < end; ++r) {"""
_SX375=r""", l1 = 255;
if (lane < R) l = local_of(__ldg(args.topk_ids + lane), start);
if (lane + 32 < R) l1 = local_of("""
_SY375=_SB13+r"""r = begin; r < end; ++r) {
float* red = redbuf + ((r - begin) & 1) * (8 * 128);"""
_SB375=r"""s][0]=__ldg("""+_SX1+r"""q));
bx[s][1]=__ldg("""+_SX1+r"""q+8));}
}
"""
_SP376=r"""#endif
#if __CUDA_ARCH__ >= 900
if constexpr(C>1){if constexpr(RED==2)asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");else """
_SX376=r"""__syncthreads();stamp<TRACE>(p,6);
#if __CUDA_ARCH__ >= 900
if constexpr(C>1){
"""
_SY376=r"""constexpr int VALUES=(M*ROW+NT-1)/NT;float values[VALUES];
"""+_SP0+r"""j=0;j<VALUES;j++){int oi=ti+j*NT;if(oi<M*ROW){int src=(oi/ROW)*RSTR+(oi%ROW)*(KG+1);float v=red[src];
"""
_SB376=r"""al=nl>ml?ex2(ml-nl):1.f;ah=nh>mh?ex2(mh-nh):1.f;
ml=nl;mh=nh;
}
"""
_SP377=r"""s[8*st]=a;s[8*st+1]=bb;s[8*st+2]=c;s[8*st+3]=d;
s[8*st+4]=e;s[8*st+5]=f;s[8*st+6]=gg;s[8*st+7]=h;
}
"""
_SX377=r"""#pragma unroll 1
for(int it=0;it<3;++it) {
const int e=(tid-128)+128*it,key=e>>2,c=e&3,hp=head,cc=c;
"""
_SY377=r"""uint32_t f[8];
cvt4_e4m3_f16(raw.x,f[0],f[1]);cvt4_e4m3_f16(raw.y,f[2],f[3]);
cvt4_e4m3_f16(raw.z,f[4],f[5]);cvt4_e4m3_f16(raw.w,f[6],f[7]);
"""
_SB377=r"""TILE_STAMP(j,7);
mb_arrive(bars+(2*RAW_STAGES+j%HALF_STAGES)*8);
raw_release(j);
"""
_SP378=r"""if (items != KCH) {
const int pslot = id.gid * NCONS + w;
float* pp = args.part + (size_t)pslot * PART_FLOATS"""
_SX378=r"""const int nf = S.f_hi - S.f_lo;
"""+_SB13+r"""p = tid; p < nf * TOPK; p += NWARP * 32) {
"""
_SY378=r"""route_tok[pos] = (int16_t)(r / TOPK);
tok_route[r] = (int16_t)pos;
}
"""
_SB378=r"""loc8[r] = l;
if (l != 255) atomicAdd(&S.cnt[l], 1);
}
"""
_SP379=r"""k8s[d]=k8;v8s[d]=v8;
uint32_t kf,unused,vf;
cvt4_e4m3_f16(v8,vf,unused);
"""
_SX379=r"""}
const uint32_t* kw=reinterpret_cast<const uint32_t*>(k8s);
const uint32_t* vw=reinterpret_cast<const uint32_t*>(v8s);
"""
_SY379=r"""*"""+_SP2+r"""kc+off)=make_uint4(kw[0],kw[1],kw[2],kw[3]);
*"""+_SP2+r"""vc+off)=make_uint4(vw[0],vw[1],vw[2],vw[3]);
}
"""
_SB379=r"""*reinterpret_cast<uint16_t*>(qs+r*64+(c^((r>>1)&3))*16+2*d)=cvt_f32x2_e4m3(q0,q1);
}
}
"""
_SP380=r"""float theta, qscale, smscale, inv[32];
unsigned long long* tl;
};
"""
_SX380=r"""}else {
C10_CUDA_CHECK(cudaFuncSetAttribute(kernel<MT,NG,D,false>,"""+_SY24+r""",bytes));
{cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(p.N/16*p.S);cfg.blockDim=dim3(32*NG);cfg.dynamicSmemBytes=bytes"""
_SY380=r"""}
*reinterpret_cast<float4*>(p.new_stream + base) = make_float4(ns[0], ns[1], ns[2], ns[3]);
*reinterpret_cast<float4*>(p.new_stream + base + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
"""
_SB380=r"""cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
"""
_SP381=r"""*"""+_SP2+r"""dst+(((cc*2)^(key&7))*8))=make_uint4(f[0],f[1],f[2],f[3]);
*"""+_SP2+r"""dst+(((cc*2+1)^(key&7))*8))=make_uint4(f[4],f[5],f[6],f[7]);
}
"""
_SX381=r"""};
auto softmax=[&](int j,float2& alpha) {
#pragma unroll
"""
_SY381=_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
}
"""
_SB381=_SB13+r"""i = 0; i < count; i += PAIR) {
mbar_wait(full0 + 8 * s, ph);
"""
_SP382=_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
#pragma unroll
"""
_SX382=_SX0+r"""j = 0; j < NK; ++j) {
#pragma unroll
"""
_SY382=r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
"""
_SB382=_SX0+r"""qi = 0; qi < QITER; ++qi) {
const int qR = (tid >> 2) + 64 * qi;
"""
_SP383=r"""const int j=i/64,pos=k0+(t0+j)*64+i%64;
pt_s[i]=(j<my_tiles && pos<k1)?pt_b[lg>=0?pos>>lg:pos/ps]:0;
}
"""
_SX383=r"""TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}
}
"""
_SY132=r"""#if defined(ATTN_LAYER_PDL)
DL_LAYER_PDL_WAIT();
#endif
"""
_SY383=_SP0+r"""i=0;i<4;++i) {
const int sp=(tid&31)+32*i;
"""
_SB383=r"""
: "l"(aa[0]), "l"(aa[1]), "l"(bb[0]), "l"(bb[1]));
}
"""
_SX221=r"""asm volatile(
"{ .reg .pred yes; setp.eq.u32 yes,0,0;\n"
"wgmma.mma_async.sync.aligned.m64n64"""
_SP384=r"""if(count){
mb_wait(RF(0),0);score(s,0);wait<0>();mb_arrive(RE(0));
float2 alpha;softmax(0,alpha);pack_p();
"""
_SX384=r"""      fence();
      mma_qk_rs(s,qf,ds);
      commit();
"""
_SY221=r"""static_assert(M<=8 && !ROUTER && !TRACE && XMODE==2);
uint4 bx[D][2];
auto issue_x=[&](int d,int s){
"""
_SY384=_SX0+r"""j = 0; j < 4; ++j) {
const int r = base + j * THREADS + lane;
"""
_SB384=r"""    S.nranges = nsl ? nsl * S.ra + (nsl - S.ntail) * S.rb + S.ntail * S.rbt : 0;
  }
}"""
_SP385=r"""float* yr = args.ybuf + (uint32_t)((sl.route0 + tok) * H + h0);
if (tok < n) { yr[0] = y00; yr[8] = y10; }
if (tok + 1 < n) { yr[H] = y01; yr[H + 8] = y11; }
"""
_SX385=r"""
"""+_SX0+r"""t = 0; t < MT; ++t) acc[r][t] = 0.f;
"""
_SY385=_SX0+r"""t = 0; t < MT; ++t) {
if (t < M) {
"""
_SB385=r"""void dl_boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream,
c10::optional<torch::Tensor> router, c10::optional<torch::Tensor> post_w, c10::optional<torch::Tensor> pre_w,
c10::optional<torch::Tensor> alpha, c10::optional<torch::Tensor> beta, double post_eps, double pre_eps,
"""
_SP386=r"""if(remaining) {
const int next_unit=__ffs(remaining)-1;
const int next_begin=xu_plan[2*next_unit];
"""
_SX386=r""" #pragma unroll
 for(int s=0;s<PD;s++)
  #pragma unroll
"""
_SY386=r""" #pragma unroll
 for(int r=0;r<RR;r++)
  #pragma unroll
"""
_SP68=r"""#pragma unroll 1
    for(int k=0;k<s.segment_count;++k) {
      int b=s.segments[k][0];
"""
_SB386=r"""float* yr = args.ybuf + (uint32_t)((sl.route0 + tok) * H + h0);
if (tok < n) { yr[0] = y00; yr[8] = y10; }
if (tok + 1 < n) { yr[H] = y01; yr[H + 8] = y11; }"""
_SP387=_SB13+r"""i = 0; i < nf; ++i) {
const int row = row_lo + i;
"""
_SB627=r"""const int r = fin_r[i * TOPK + k];
values[k] = r >= 0 ? __ldcg("""+_SX1+_SY12+r"""args.ybuf) + (size_t)r * H) + tid) : make_uint4(0u, 0u, 0u, 0u);
}
"""
_SB221=r"""accum[2 * p] += coeff * value.x; accum[2 * p + 1] += coeff * value.y;
}
}
"""
_SX387=r"""packed[p] = *reinterpret_cast<const unsigned*>(&value);
}
*"""+_SP2+r"""args.out + (size_t)row * H + tid * 8) = result;
"""
_SY387=r"""yr[h0] = y01; yr[h1] = y11;
s1 = y01 * y01 + y11 * y11;
}"""
_SB387=r"""    *reinterpret_cast<uint2*>(s.q+t*16)=make_uint2(
      pack_e4m3x4(vals[0]*r,vals[1]*r,vals[2]*r,vals[3]*r),
      pack_e4m3x4(vals[4]*r,vals[5]*r,vals[6]*r,vals[7]*r));"""
_SP388=r"""        s[8*st]=a;s[8*st+1]=bb;s[8*st+2]=c;s[8*st+3]=d;s[8*st+4]=e;s[8*st+5]=f;s[8*st+6]=gg;s[8*st+7]=h;
      }
    };"""
_SY20=r"""C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
_SY87=_SP0+r"""n=0;n<8;++n) {
"""
_SB87=_SP0+r"""st=0;st<4;++st) {
"""
_SB132=r"""
const int m = rh * MT_WARP + lm;
"""
_SP133=_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
"""
_SX133=r"""float s = 0.f;
#pragma unroll
"""
_SB53=_SX0+r"""q = 0; q < 4; ++q) {
"""
_SY133=_SP0+r"""d=16;d;d/=2)ss+="""+_SP1+r"""ss,d);
"""
_SB133=r"""#if MOE_WG
#elif MOE_GATHER
"""
_SP134=_SP0+r"""j=0;j<4;j++) {
"""
_SX68=r"""#if defined(ATTN_LAYER_PDL)
DL_LAYER_PDL_WAIT(); if(p.TRIG) DL_PDL_TRIGGER_ONLY();
"""
_SX134=r"""pdl_wait();
pdl_trigger();
"""
_SY68=_SX0+r"""k = 0; k < TOPK; ++k) {
"""
_SX388=r"""    a.plan_geometry[lg][5]=(int)(((long long)ptk*grid*rg/2+RT_B*KCH-1)/(RT_B*KCH));
  }"""
_SP16=r"""}
"""+_SY0
_SY388=r"""cp_async_commit();
cp_async_wait<0>();
"""
_SP222=r"""float v=0;
for(int q=0;q<SPLIT;q++)v+=__ldcg(p.part+(size_t(g)*SPLIT+q)*MT*16+i);
"""
_SX222=r"""xl=fmaxf(xl,fmaxf(s[4*n],s[4*n+1]));xh=fmaxf(xh,fmaxf(s[4*n+2],s[4*n+3]));
}
"""
_SY222=r"""xl=fmaxf(xl,"""+_SP1+r"""xl,1));xl=fmaxf(xl,"""+_SP1+r"""xl,2));
xh=fmaxf(xh,"""+_SP1+r"""xh,1));xh=fmaxf(xh,"""+_SP1+r"""xh,2));
"""
_SB222=r"""cfg.dynamicSmemBytes = smem;
cfg.stream = stream;
"""
_SP223=r"""if (++s == stages) { s = 0; ph ^= 1; }
}
"""
_SX223=r"""if(pos<k1)cp_async4(smem_u32(dst),pt_b+(lg>=0?pos>>lg:pos/ps));else *dst=0;
}
"""
_SY223=_SP0+r"""d=0;d<8;++d) {
"""
_SB223=_SP0+r"""n=0;n<16;++n) {
"""
_SP224=_SP0+r"""z=0;z<4;++z) {
"""
_SX224=r"""int ph, sl, st;
one_unit(u, nsl, ph, sl, st);
"""
_SB68=r"""#pragma unroll
      for(int z=0;z<32;++z)asm volatile("" : "+f"(o[z]) :: "memory");
"""
_SY224=r"""#pragma unroll 1
for(int it=0;it<4;++it) {
"""
_SB224=r"""#include <cuda_bf16.h>
#include <cstdint>
"""
_SP225=r"""struct Params {
const __nv_bfloat16* qkv;
"""
_SX225=r"""}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
"""
_SY225=_SP0+r"""d=0;d<D;d+=2) {
"""
_SB225=r"""#pragma unroll
      for(int st=0;st<8;++st) {
"""
_SP226=_SP0+r"""i=0;i<N;++i) {
"""
_SY134=r"""void* args[]={&p};return cudaLaunchKernelExC(&cfg,(const void*)k,args);
}
"""
_SX226=_SX0+r"""kk = 0; kk < 8; ++kk) {
"""
_SY226=r"""}
template<int MT,int NG,int D> void launch(P p,cudaStream_t st) {
"""
_SB134=_SP0+r"""p=0;p<Packs;++p){
"""
_SB226=r"""  return __uint_as_float((__float_as_uint(w) << 8) + 0x7f800000u);
}
"""
_SB388=r"""const uint4 raw = lds128(sbase + kk * ROWB + (((4 * hp + t) ^ swz(kk & 7)) << 4));
#if ATTN_FP8_QK
"""
_SP135=r"""if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {
consumer_bar();
"""
_SP389=r"""const float kinv = 1.f / kscale, vinv = 1.f / vscale;
uint16_t kq[8], vq[8];"""
_SX389=r"""mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]);
}
"""
_SP227=r"""stamp<TRACE>(p,1);
__nv_bfloat16* sx="""+_SB19+r"""mem);
"""
_SY389=r"""const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
if (warp == 0) {
"""
_SB389=r"""const float norm=rsqrtf(ss/64.f+1e-5f);
#pragma unroll
"""
_SP390=r"""}else {xv[d][tok][0]=xv[d][tok][1]=make_uint4(0,0,0,0);}
}
"""
_SX390=r"""if (ks > 0) {
const int slot = ((ks - 1) * 2 + hp) * ROW_HALVES + rh;"""
_SY390=r"""const int t = q / 512, k = q % 512;
const __nv_bfloat16* src = PH ? args.inter + (size_t)(route0 + t) * I
"""
_SX227=r"""constexpr int MT=(M+7)/8*8,RG=ROW/16,KG=WARPS/RG,NT=WARPS*32,KC=K/C,STEPS=KC/(64*KG);
constexpr int CHUNK=64*KG*D,XS=(XMODE!=1?KC:CHUNK)+8;
"""
_SB390=r"""c10 = tiny_ldg4(np + ITEM_BYTES + o.code);
c11 = tiny_ldg4(n"""
_SP391=r"""e != last_e) {
for (int q = tid; q < n * 512; q += 256"""
_SX391=r"""pipe_wait(bars+(j%STAGES)*8,(j/STAGES)&1);
if(j==0)TL_STAMP(6);
"""
_SY391=r"""#if __CUDA_ARCH__ >= 900
if constexpr(C>1 && RED==2){if(ti==0&&sp==0)*reinterpret_cast<volatile unsigned*>(&rxbar)=0;}
"""
_SB391=_SP0+r"""q=0;q<C;q++)v+=inbound[q*SPAN+slot];"""
_SP392=r"""score(s,j,rs_);pv(j-1,hs_);wait<1>();
TILE_STAMP(j,5);mb_arrive(bars+(RAW_STAGES+rs_)*8);
"""
_SX392=r"""ll+="""+_SP1+r"""ll,1);ll+="""+_SP1+r"""ll,2);
lh+="""+_SP1+r"""lh,1);lh+="""+_SP1+r"""lh,2);
"""
_SY227=r"""const float f0 = 1.f + """+_SB1+r"""args.norm_w[h0]);
const float f1 = 1.f + """+_SB1+r"""args.norm_w[h1])"""
_SY392=r"""int qj=jp*MT+row,thr=max(0,seq+qj-p.WIN+1)-k0;
#pragma unroll
"""
_SX135=r"""int lo = 0, hi = NLOCAL - 1;
while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.off[mid] <= r) lo = mid; else hi = mid - 1; }
"""
_SB227=r"""const int r0 = fin_r[i * TOPK + k];
v0[k] = r0 >= 0 ? __ldcg("""+_SP14+r"""args.ybuf + (size_t)r0 * H + col0)) : make_float2(0.f, 0.f);
"""
_SP228=r"""const float c0 = fin_c[i * TOPK + k];
a0 += c0 * v0[k].x; a1 += c0 * v0[k].y;
"""
_SX228=r"""}
*"""+_SY8+r"""args.out + (size_t)(f0 >> 2) * H + col0) = """+_SP3+r"""a0, a1);
"""
_SB392=r"""if (r0 == 0) TL_STAMP(12);
for (int i = warp; i < rows_per; i += 8) {
"""
_SP393=r"""finalize_row(R, M, Ls, o0, o1, gate_r[(i - warp) / 8]);
}
"""
_SX393=r"""cudaFuncAttributes attr;
C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
"""
_SY393=r"""int dev = 0, n = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
"""
_SB393=r"""const int C = p.C, G = p.G, NC = C * G;
const int unit = blockIdx.x / NC;
"""
_SP394=r"""const int t0 = (int)(((int64_t)ntiles_all * ci) / NC);
const int t1 = (int)(((int64_t)ntiles_all * (ci + 1)) / NC);
"""
_SY135=_SX0+r"""sub = 0; sub < PAIR; ++sub) {
"""
_SX394=r"""asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
" selp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
"""
_SY394=r"""for(int j=0;j<my_tiles;++j) {
if(j>=STAGES)pipe_wait(bars+(STAGES+j%STAGES)*8,((j/STAGES)-1)&1);
"""
_SB394=r"""if(my_tiles)pipe_wait(bars+((my_tiles-1)%STAGES)*8,((my_tiles-1)/STAGES)&1);
return;
"""
_SP395=r"""const int slot = __popc(valid & ((1u << lane) - 1u));
if (e != 255) t_slot_e[slot] = e;
"""
_SX395=r"""const float q0="""+_SX2+r"""x[2*d]));
const float q1="""+_SX2+r"""x[2*d+1]));
"""
_SY395=r"""const uint32_t STAGE = (uint32_t)args.stage_bytes;
const uint32_t sc0 = smem_u32(smem + stages * STAGE);
"""
_SB395=r"""if(p.H==7)asm volatile("griddepcontrol.wait;":::"memory");
#endif
"""
_SP396=r"""__threadfence();__syncthreads();
if(ti==0){last=atomicAdd(p.count+g,1u)==unsigned(SPLIT-1);if(last)atomicExch(p.count+g,0u);}
"""
_SX396=r"""constexpr int RAW_STAGES = 3;
constexpr int HALF_STAGES = 3;
"""
_SY396=r"""const int64_t tok=int64_t(b)*8+j;
const int h=pair*2+hp;
"""
_SB396=r"""float ks=*p.ks,vs=*p.vs;
uint32_t newk_pair=0,newv_pair=0;int64_t newloc=0;
"""
_SP397=_SX0+r"""d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
"""
_SX397=r"""int n=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n,kern,&cfg));return n;
}
"""
_SY397=r"""float* ws; unsigned long long* ts;int L,HQ,HK,PS,MP,STR,WIN,C;float qscale,sm,theta,inv[32];
};
"""
_SB397=r"""if (args.mode & 1) run_range<0>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else if (NT == 1) run_range<1>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
"""
_SP398=r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
"""
_SX398=r"""const uint4 c0 = lds128_a(st + o.code);
const uint4 c1 = lds128_a(st + o.code + 512);
"""
_SB135=r"""pp[st][0]=pack_f16x2(s[8*st],s[8*st+1]);pp[st][1]=pack_f16x2(s[8*st+2],s[8*st+3]);
pp[st][2]=pack_f16x2(s[8*st+4],s[8*st+5]);pp[st][3]=pack_f16x2(s[8*st+6],s[8*st+7]);
"""
_SY228=r"""return uint32_t(cvt_f32x2_e4m3(x0,x1)) | (uint32_t(cvt_f32x2_e4m3(x2,x3)) << 16);
}
"""
_SY398=_SX0+r"""d = 16; d; d >>= 1) ss += """+_SP1+r"""ss,d);
"""
_SB228=_SP0+r"""z=0;z<32;++z)asm volatile("" : "+f"(s[z]) :: "memory");
"""
_SB398=r"""}
if constexpr(STAMP){if(tid==0){unsigned sm;asm volatile("mov.u32 %0,%%smid;":"=r"(sm));
"""
_SP399=_SX32+r"""unsigned char mem[];
__shared__ unsigned last;
"""
_SX399=r"""const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
"""
_SP136=r"""for(int it=0;it<pre;it++) {
const uint32_t dst=sb+it*STB;
"""
_SY399=r"""asm volatile("bar.sync 14,128;" ::: "memory");
asm volatile("bar.sync 14,128;" ::: "memory");
"""
_SB399=r"""if(split==0 && tid<160) {
const int r=(tid-128)>>2,c=tid&3,j=r,hp=head;
"""
_SP400=r"""if(w<8*MT){
const __nv_bfloat16* q=(const __nv_bfloat16*)&qpair;
"""
_SX400=r"""  __nv_bfloat16* __restrict__ out=p.out;
  float* __restrict__ ws=p.ws;
"""
_SY400=r"""    asm volatile("bar.sync 15,512;" ::: "memory");
    """
_SB400=r"""}
template<int L,int S,int G,int WARPS,int LAYOUT,bool EARLY_GATE>
"""
_SP401=r"""ldmatrix_x4(lb4 + np * 16 * BROW + 0, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 0, b[NT-1][0], b[NT-1][1]);
"""
_SX401=r"""ldmatrix_x4(lb4 + np * 16 * BROW + 128, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 128, b[NT-1][0], b[NT-1][1]);
"""
_SP229=r"""#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
"""
_SX229=r"""nk = f2_to_e4m3x2(x*co-y*si,x*si+y*co); nv = f2_to_e4m3x2(vv.x/vs,vv.y/vs);
loc = p.cache_loc[b];
"""
_SX136=r"""for(unsigned it=0;it<unsigned(steps);it++){
unsigned slot=it%ST;
"""
_SY401=r"""for(int d=0;d<D;d++) if(d<steps)issue(d,d);
if constexpr(!ONE)stamp(p,1);
"""
_SB401=r"""const uint4* q=p.w+size_t(kb)*352;
z.a=ld4(q+tid);z.b=ld4(q+128+tid);z.c=__ldg(reinterpret_cast<const uint2*>(q+256)+tid);
"""
_SP402=_SP0+r"""d=16;d;d>>=1)v+="""+_SP1+r"""v,d);
"""
_SY229=r"""          for(int n=0;n<8;++n) mma(acc[n],pa,0,pb,0,vl[n],vh[n]);
        }
"""
_SX402=r"""float s0 = tok < n ? y00 * y00 + y10 * y10 : 0.f;
float s1 = tok + 1 < n ? y01 * y01 + y11 * y11 : 0.f;"""
_SY402=r"""if (args.mode_hi & (1 << 27)) {
const uint4 m1 = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
"""
_SB229=r"""using P=asmed_m218::P;
template<int C> struct Layout {"""
_SP54=_SP0+r"""z=0;z<2;++z){int r=split+((tid>>5)+8*z)*C;if(r<64){int j=r/8,qh=h*8+r%8;gates[z]=__ldcg((const uint32_t*)(p.qkv+((size_t)b*8+j)*p.STR+(p.HQ+2*p.HK+qh)*64+2*lane));}}
"""
_SP230=r"""const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;
const int nf = row_hi - row_lo;
"""
_SP43=r"""asm volatile("bar.sync 14,128;" ::: "memory");
"""
_SX16=r"""fence_proxy_async_global();
"""
_SB26=r"""#include <cuda_bf16.h>
"""
_SX43=r"""#if __CUDA_ARCH__ >= 900
"""
_SP88=r"""#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
"""
_SX88=r"""using namespace attn_m218;
"""
_SY88=r"""asm volatile("bar.sync 15,512;" ::: "memory");
"""
_SX54=r"""#include <cuda_runtime.h>
"""
_SY43=r"""for(int it=0;it<8;++it) {
"""
_SY23=r"""asm volatile("bar.sync 8,256;":::"memory");
"""
_SY54=r"""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
"""
_SB88=r"""cudaLaunchConfig_t cfg = {};
"""
_SY136=r"""auto issue=[&](int d,int it) {
"""
_SB136=r"""if constexpr(!ONE)stamp(p,4);
"""
_SP89=r"""extern __shared__ __align__(1024) uint8_t sm[];
"""
_SP137=r"""    "wgmma.mma_async.sync.aligned.m64n64"""
_SX89=r"""for (int h = 0; h < 2; ++h) {
"""
_SX230=r"""const uint32_t sbase = smem_u32(ring + stage * STAGE_BYTES);
"""
_SX137=r"""asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
"""
_SY230=r"""ss += __shfl_xor_sync(0xffffffffu, ss, o);
"""
_SB230=r"""const int kb0=(p.K/64)*sp/SPLIT,kb1=(p.K/64)*(sp+1)/SPLIT;
"""
_SP231=r"""const bool rope = p.rope_theta != 0.f;
"""
_SY137=r"""(int)(limit - attr.sharedSizeBytes)));
"""
_SX231=r"""const int g=blockIdx.x/SPLIT,sp=blockIdx.x%SPLIT;
"""
_SY231=r"""\n" : "=r"(v) : "l"(p) : "memory");
"""
_SB231=r"""const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
"""
_SP232=r"""const uint4 a = *"""+_SX1+r"""kn_s8 + (hp * LMAX + kk) * 64 + 16 * t)"""
_SB137=r"""constexpr int XBYTES=0,RSTR=ROW*(KG+1)+4,RBYTES=M*RSTR*4,IBYTES=(C==1||RED==2?0:(RED==0?C:1)*M*ROW*4);
"""
_SX232=r"""float* stg="""+_SY9+r"""sm);
"""
_SY232=r""": "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
"""
_SB232=r"""constexpr int ROW_HALVES = MT_TOTAL / MT_WARP;
"""
_SP233=r"""const uint32_t valid = __ballot_sync(0xffffffffu, e != 255);
"""
_SX233=r"""asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
"""
_SP138=r"""#include <c10/cuda/CUDAException.h>
"""
_SX138=r"""float acc[4] = {0.f, 0.f, 0.f, 0.f};
"""
_SY233=r"""#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
"""
_SB233=r"""{cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(p.N/16);cfg.blockDim=dim3(32*NG);cfg.dynamicSmemBytes=bytes"""
_SP234=r"""if ((rdy_mask & need) == need) break;
"""
_SP69=r"""C10_CUDA_CHECK(cudaFuncSetAttribute(fn,"""
_SX234=_SY6+r"""ex2(float x) {
"""
_SY234=r"""asm volatile("{.reg .pred no,yes;setp.eq.u32 no,0,1;setp.eq.u32 yes,0"""
_SB234=r"""ss+="""+_SP1+r"""ss,1);float norm=rsqrtf(ss/64+1e-5f);
"""
_SP235=r"""if (args.mode & (1 << 21)) griddep_launch_dependents();
"""
_SB54=r"""if (p.rope_theta != 0.f) rope_sincos(__fmul_rn(float(seq),inv_early),&si,&co);
"""
_SY138=r"""torch::Tensor part,torch::Tensor count,torch::Tensor trace,int S,int NG,int D) {
"""
_SB402=r"""const int64_t boff = new_row * p.kv_row_bytes + (hkv_base + n_h) * 64 + 16 * t;
"""
_SP403=r"""return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(1) << 16)
"""
_SX403=r"""v * args.gs2[e])) * (1.f + """+_SB1+r"""args.norm_w[col]));
"""
_SY403=r"""const int hp_r = R / ROWS_H, r = R % ROWS_H, j = r >> 3, gh = r & 7;
"""
_SB403=r"""const int ti=threadIdx.x,t=(g%4)*32+ti%32,ng=ti/32,lane=ti%32,warp=0;
"""
_SX69=r"""template <int LMAX, int STAGES, bool CLUSTER,int PRODUCERS>
"""
_SP404=r"""asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
"""
_SB138=r"""for(int i=0;i<32;++i)p.inv[i]=inv.data_ptr<float>()[i];
"""
_SX404=r"""const uint32_t census0 = __match_any_sync(0xffffffffu, l);
"""
_SY404=r"""torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
"""
_SB404=r"""const int sl = r / (PH ? STRIPS_B : STRIPS_A), st = r % (PH ? STRIPS_B : STRIPS_A);
"""
_SP405=r"""if(lane/4<M){const __nv_bfloat16* q=p.x+size_t(lane/4)*p.XK+kb0*64+(kg+s*KG)*64+16*(lane%4);
"""
_SX405=r"""if constexpr (KSLOTS == 2) subtile2(j % STAGES, ks * 16, mask, idx0, nkeys);
"""
_SY405=r"""for(int r=0;r<4;r++){unsigned tok=t*8+2*(lane%4)+(r&1),row=rw*16+lane/4+(r/2)*8;if(tok<M)red[tok*RSTR+row*(KG+1)+kg]=acc[t][r];}}
"""
_SB405=r"""for(int j=0;j<VALUES;j++){int oi=ti+j*NT;if(oi<M*ROW)red[oi]=values[j];}
"""
_SP406=r"""for(int oi=ti;oi<M*ROW;oi+=NT)if(RED==0||oi%C==sp){constexpr int SPAN=RED==0?M*ROW:M*ROW/C;const int slot=RED==0?oi:oi/C;float v=0;
"""
_SX406=_SY0+r"""cp_async16(uint32_t dst, const void* src) {
"""
_SX235=r"""for (int r = tid; r < R; r += NWARP * 32) tok_route[r] = -1;
"""
_SY406=r"""const int k0 = p.window ? max(0, seq - (p.window - 1)) : 0;
"""
_SB406=r"""float* wsu = p.ws + ((int64_t)unit * G + grp) * ROWS * 66;
"""
_SP407=_SB0+r"""uint64_t policy_evict_first() {
"""
_SX407=r"""const int lo=p.window?max(0,pl-p.window+1):0, hi=p.window?max(0,ph-p.window+1):0;
"""
_SY407=r"""int seq=p.seq[b],first=max(0,seq-p.WIN+1),k0=first+split*K,past_all=seq-first,newidx=past_all-split*K,past=min(K,max(0,newidx)),total=past+L;
"""
_SB407=r"""auto v_release=[&](int j) {mb_arrive(bars+(2*RAW_STAGES+HALF_STAGES+j%HALF_STAGES)*8);};
"""
_SY235=r"""TORCH_CHECK(p.K%(64*S*NG)==0&&p.N%64==0&&p.M<=32,"bg shape");
"""
_SP408=r"""cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={C,1,1};cfg.attrs=&attr;cfg.numAttrs=1;
"""
_SX408=r"""const uint64_t pol=ATTN_EVICT_FIRST ? policy_evict_first():0ull;
"""
_SY408=r"""for(int z=0;z<32;++z)s[z]*=p.qscale*p.smscale*attn_m218::LOG2E*ks;
"""
_SB235=r"""const int e=tid+128*it,key=e>>3,c=e&7,hp=c>>2,cc=c&3;
"""
_SB408=r"""if(tid==0){pipe_init(bars+2*STAGES*8,32);pipe_init(bars+(2*STAGES+1)*8,32);}
"""
_SP409=r"""const uint4 v=hdr.v;const unsigned lane=tid%32,wide=(v.x>>lane)&1,raw=(v.z>>lane)&1;
"""
_SX409=r"""if (p.input_scale && p.post_w) v[i] = rbf(v[i] * pw[i]);
"""
_SY409=r"""const int pairs = p.hkv / 2, b = unit / pairs, pair = unit % pairs;
"""
_SB409=r"""if(pos<seq) attn_m218::cp_async4(smem_u32(dst),pt+int64_t(b)*p.max_pages+(p.lg_page>=0 ? pos>>p.lg_page : pos/p.page));
"""
_SP410=r""": "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
"""
_SX410=r"""if (p.window && tid < L) thr = max(0, seq + tid - (p.window - 1)) - k0;
"""
_SY410=r"""const __nv_bfloat16* in=qkv+(int64_t(b)*8+j)*p.stride+h*64+c*16;
"""
_SY69=r"""asm volatile("bar.sync 0,%0;" :: "n"(256+PRODUCERS) : "memory");
"""
_SB410=r"""} else asm volatile("bar.sync 14,128;" ::: "memory");
"""
_SP411=r"""void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
"""
_SX411=r"""const int past_tiles = t1-t0, count = past_tiles + (split == 0);
"""
_SY411=r"""const int64_t row=valid ? (decltype(ps1)::value ? int64_t(ent) : int64_t(ent)*p.page+(p.lg_page>=0 ? pos&(p.page-1) : pos%p.page)) : 0;
"""
_SB411=r"""if(t==0){stg[rlo*34]=ml;stg[rlo*34+1]=ll;stg[rhi*34]=mh;stg[rhi*34+1]=lh;}
"""
_SP412=r"""using verify64_m218::desc; using verify64_m218::desc8;
"""
_SX412=r"""using verify64_m218::fence; using verify64_m218::commit; using verify64_m218::wait;
"""
_SY412=r"""for(int i=tid;i<64;i+=128)*(uint4*)(mem+L::VRAW+144*64+i*16)=make_uint4(0,0,0,0);
"""
_SB412=r"""using verify_m218::mb_init; using verify_m218::mb_arrive; using verify_m218::mb_wait;
"""
_SP139=r"""const size_t off=(size_t)row*p.hkv*64+head*64+col*16;
"""
_SP413=r"""const float offl=ml==-INFINITY?0.f:ml-8.f,offh=mh==-INFINITY?0.f:mh-8.f;
"""
_SX139=r"""        s[8*st]=a;s[8*st+1]=bb;s[8*st+2]=c;s[8*st+3]=d;s[8*st+4]=e;s[8*st+5]=f;s[8*st+6]=gg;s[8*st+7]=h;
"""
_SX413=r"""double rope_theta, double qk_scale, double sm_scale, int64_t C, int64_t G, int64_t use_cluster);
"""
_SY413=r"""#if (MOE_GATHER || MOE_HELPER) && !MOE_WIDE && !MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_OPTS
"""
_SB413=_SY0+r"""compute_item(uint32_t st, uint32_t sct, const LaneOff& o, float (&acc)[NTMAX][4]) {
"""
_SP414=_SY0+r"""plan_sched(Sched& S, const Args& args, int M, int lane) {
"""
_SP236=r"""else if (NT == 3) run_range<3>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
"""
_SX414=r"""if (r > 0) mbar_wait(smem_u32(empty + s), (r - 1) & 1);
"""
_SY414=r"""const float gt = one_bf16r(v * gs), up = one_bf16r(v2 * gs);
"""
_SB414=r"""bx[d][1]=__ldg("""+_SX1+r"""q+8));}
"""
_SP415=r"""args.inter[wg_row_off(id.slot, id.rt, w, tok, NT * 8) + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
"""
_SX415=r"""args.inter[wg_row_off(id.slot, id.rt, w, tok + 1, NT * 8) + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
"""
_SY415=r"""const float4* X4 = """+_SX4+r"""x);
"""
_SB415=r"""for(int d=0;d<D;d++) if(d<steps) z[d]=load(p,tile0+ng+d*NG,t);
"""
_SP416=_SB0+r"""Header load_header(P p,int kb,int tid) {
"""
_SX416=r"""void xu_balanced_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
"""
_SY416=r"""        scores[n][0]=even[0]+odd[2];scores[n][1]=even[1]+odd[3];
"""
_SX236=r"""__nv_bfloat16* yr = """+_SB19+r"""args.ybuf) + (uint32_t)((sl.route0 + tok) * H + h0);
"""
_SB416=r"""o.lb1 = (uint32_t)(R6_XOFF + (lane & 7) * BROW + (lane >> 3) * 16);
"""
_SP417=r"""const __nv_bfloat16 v0 = os6_swiglu_bf16(acc[nt][0] * gsv, acc[nt][2] * gsv);
"""
_SB300=r""") {
"""+_SX371+r"""if (CLUSTER && C > 1) {
float mq[16], lq[16]; float2 oq[16];
"""+_SX0+r"""q = 0; q < 16; ++q) {
if (q < C) {
const float* e = rx_s + (q * rows_per + i) * 68;
mq[q] = e[0]; lq[q] = e[1]; oq[q] = *"""+_SP14+r"""e + 4 + 2 * lane);
}
}
fold16(mq, lq, oq, C, M, Ls, o0, o1);
} else {
"""+_SB585+r"""}
if (G == 1) {
finalize_row(R, M, Ls, o0, o1, gate_r[(i - warp) / """
_SX3=_SY21
_SX589=((r"""&gate_bits);
const float g0 = sigmoidf_("""+_SB1+r"""gt.x)), g1 = sigmoidf_("""+_SB1+r"""gt.y));
__nv_bfloat162 res = """+_SP3+r"""o0 * rms * g0, o1 * rms * g1);
*"""+_SY8+r"""p.out + tok * (int64_t)p.hq * 64 + h * 64 + 2 * lane) = res;
};
""")+_SP581+(r"""auto fold16 = [&](const float (&mq)[16], const float (&lq)[16], const float2 (&oq)[16], int nq,
float& M, float& Ls, float& o0, float& o1) {
float Mb = -INFINITY;
"""+_SX0+r"""q = 0; q < 16; ++q) if (q < nq) Mb = fmaxf(Mb, mq[q]);
const float Mn = fmaxf(M, Mb);
if (Mn == -INFINITY) return;
const float sc0 = (M == -INFINITY) ? 0.f : ex2(M - Mn);
Ls *= sc0; o0 *= sc0; o1 *= sc0;
"""+_SX0+r"""q = 0; q < 16; ++q) {
if (q < nq) {
const float sc = ex2(mq[q] - Mn);
Ls += lq[q] * sc; o0 += oq[q].x * sc; o1 += oq[q].y * sc;
}
}
M = Mn;
};
if (threadIdx.x == 0) DL_PDL_TRIGGER_ONLY();
"""))
_SY3=r"""emory");
"""+_SP16
_SP6=r"""cudaLaunchAttributeProgrammaticStreamSerialization;"""
_SX12=r"""
"""+_SX0+r"""lm = 0; lm < MT_WARP; ++lm) {"""
_SY589=(_SB132+_SX0+r"""half = 0; half < (LMAX > 1 ? 2 : 1); ++half) {
const int wrow = lm * 16 + 8 * half + g;
const int R = hp * ROWS_H + 16 * m + 8 * half + g;
float M = half ? m_hi[lm] : m_lo[lm];
float lsum = half ? l_hi[lm] : l_lo[lm];
float acc[16];
"""+_SX0+r"""n = 0; n < 8; ++n) { acc[n] = o_acc[lm][n][2 * half]; acc[8 + n] = o_acc[lm][n][2 * half + 1]; }
"""+_SY371+r"""M = fmaxf(M, mw_s[slot * WROWS + wrow]);
}
const float sc0 = (M == -INFINITY) ? 0.f : ex2((half ? m_hi[lm] : m_lo[lm]) - M);
lsum *= sc0;
"""+_SX0+r"""d = 0; d < 16; ++d) acc[d] *= sc0;
"""+_SY371+(r"""const float mq = mw_s[slot * WROWS + wrow];
const float sc = (M == -INFINITY) ? 0.f : ex2(mq - M);
lsum += lw_s[slot * WROWS + wrow] * sc;
const float4* src = """+_SX4+r"""ow_s + (slot * WROWS + wrow) * 68 + 16 * t);
"""+_SX0+r"""d4 = 0; d4 < 4; ++d4) {
const float4 v = src[d4];
acc[4 * d4] += v.x * sc; acc[4 * d4 + 1] += v.y * sc; acc[4 * d4 + 2] += v.z * sc; acc[4 * d4 + 3] += v.w * sc;
}
}
const int owner = R % C, i = R / C;
const uint32_t off = (uint32_t)(((rank * rows_per + i) * 68) * 4);
"""))
_SB589=(_SP586+r"""for (int e = 0; e < 2; ++e) {
const int idx = idx0 + 8 * n + 2 * t + e;
const bool ok_lo = idx < nvalid && idx >= thr_lo[lm];
const bool ok_hi = idx < nvalid && idx >= thr_hi[lm];
if (!ok_lo) s_acc[lm][n][e] = -INFINITY;
if (!ok_hi) s_acc[lm][n][2 + e] = -INFINITY;
}
}
}
}
uint32_t vb[8][2];
load_v_frags(sbase, kb, vb);
softmax_pv(s_acc, vb);
};
auto subtile2 = [&](int stage, int kb, bool mask, int tile_idx0, int nvalid) {
"""+_SX230+r"""uint32_t kf[2][2][2 * KSTEPS];
"""+_SX0+r"""u = 0; u < 2; ++u) {
"""+_SX0+r"""i = 0; i < 2; ++i) {
const int kk = kb + 32 * u + g + 8 * i;
"""+_SB388+(r"""kf[u][i][0] = raw.x; kf[u][i][1] = raw.y; kf[u][i][2] = raw.z; kf[u][i][3] = raw.w;
#else
cvt4_e4m3_f16(raw.x, kf[u][i][0], kf[u][i][1]);
cvt4_e4m3_f16(raw.y, kf[u][i][2], kf[u][i][3]);
cvt4_e4m3_f16(raw.z, kf[u][i][4], kf[u][i][5]);
cvt4_e4m3_f16(raw.w, kf[u][i][6], kf[u][i][7]);
#endif
}
}
float s_acc[2][MT_WARP][2][4];
"""+_SX0+r"""u = 0; u < 2; ++u) {"""))
_SP590=r"""
float* o_lo = ow_s + (slot * WROWS + lm * 16 + g) * 68 + 16 * t;
float4* lo4 = reinterpret_cast<float4*>(o_lo);
lo4[0] = make_float4(o_acc[lm][0][0], o_acc[lm][1][0], o_acc[lm][2][0], o_acc[lm][3][0]);
lo4[1] = make_float4(o_acc[lm][4][0], o_acc[lm][5][0], o_acc[lm][6][0], o_acc[lm][7][0]);
lo4[2] = make_float4(o_acc[lm][0][1], o_acc[lm][1][1], o_acc[lm][2][1], o_acc[lm][3][1]);
lo4[3] = make_float4(o_acc[lm][4][1], o_acc[lm][5][1], o_acc[lm][6][1], o_acc[lm][7][1]);
if (LMAX > 1) {
float4* hi4 = reinterpret_cast<float4*>(o_lo + 8 * 68);
hi4[0] = make_float4(o_acc[lm][0][2], o_acc[lm][1][2], o_acc[lm][2][2], o_acc[lm][3][2]);
hi4[1] = make_float4(o_acc[lm][4][2], o_acc[lm][5][2], o_acc[lm][6][2], o_acc[lm][7][2]);
hi4[2] = make_float4(o_acc[lm][0][3], o_acc[lm][1][3], o_acc[lm][2][3], o_acc[lm][3][3]);
hi4[3] = make_float4(o_acc[lm][4][3], o_acc[lm][5][3], o_acc[lm][6][3], o_acc[lm][7][3]);
}
if (t == 0) {
mw_s[slot * WROWS + lm * 16 + g] = m_lo[lm];
lw_s[slot * WROWS + lm * 16 + g] = l_lo[lm];
if (LMAX > 1) {
mw_s[slot * WROWS + lm * 16 + 8 + g] = m_hi[lm];
lw_s[slot * WROWS + lm * 16 + 8 + g] = l_hi[lm];
}
}
}
}
"""
_SY1=_SY24+r""","""
_SB24=r"""(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t pdl, int64_t """
_SX590=((r"""if (CLUSTER && C > 1) {
#if ATTN_HAS_CLUSTER
const uint32_t dst = mapa(smem_u32(rx_s) + off, (uint32_t)owner);
"""+_SX0+r"""d4 = 0; d4 < 4; ++d4)
st_dsmem_f32x4(dst + 16 + 64 * t + 16 * d4, make_float4(acc[4 * d4], acc[4 * d4 + 1], acc[4 * d4 + 2], acc[4 * d4 + 3]));
if (t == 0) st_dsmem_f32x2(dst, M, lsum);
#endif
} else {
""")+_SX575+r"""}
""")
_SY4=r"""at::cuda::getCurrentCUDAStream().stream()"""
_SP48=r""";
"""+_SX0+r"""nt = 0; nt < NTMAX; ++nt) {
if (nt < NT) {
const int tok = nt * 8 + 2 * t;
"""
_SY590=((r"""const float y00 = """+_SX2+r"""acc[nt][0] * gsv)) * f0, y01 = """+_SX2+r"""acc[nt][1] * gsv)) * f0, y10 = """+_SX2+r"""acc[nt][2] * gsv)) * f1, y11 = """+_SX2+r"""acc[nt][3] * gsv)) * f1;
""")+_SP162+_SB371+_SX0+r"""o = 4; o < 32; o <<= 1) {
s0 += __shfl_xor_sync(0xffffffffu, s0, o);
s1 += __shfl_xor_sync(0xffffffffu, s1, o);
}
if (g == 0) {
if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);
if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);
}
}
}
"""+_SP135+r"""if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneB + id.slot, NCONS); }
} else {
__syncwarp();
if (lane == 0) red_release_add(args.doneB + id.slot, 1);
}
}
}
""")
_SB3=r"""asm volatile("griddepcontrol.launch_dependents;"""
_SY16=_SX137
_SB29=r"""
"""+_SP133
_SP628=_SY304+r"""}
"""
_SX417=_SP586+r"""for (int e = 0; e < 2; ++e) {
const int idx = tile_idx0 + kb + 32 * u + 8 * n + 2 * t + e;
if (!(idx < nvalid && idx >= thr_lo[lm])) s_acc[u][lm][n][e] = -INFINITY;
if (!(idx < nvalid && idx >= thr_hi[lm])) s_acc[u][lm][n][2 + e] = -INFINITY;
}
}
}
}
}
uint32_t vb0[8][2], vb1[8][2];
load_v_frags(sbase, kb, vb0);
load_v_frags(sbase, kb + 32, vb1);
softmax_pv(s_acc[0], vb0);
softmax_pv(s_acc[1], vb1);
};
const int thr_max = misc_s[min(L - 1, 7)];
"""
_SP27=r"""_run(torch::Tensor qkv, torch::Tensor seq, torch::Tensor loc, torch::Tensor pt,"""
_SP55=r"""_run(torch::Tensor qkv,torch::Tensor seq,torch::Tensor loc,torch::Tensor pt,torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor out,torch::Tensor inv,torch::Tensor ts,int64_t HQ,int64_t HK,int64_t PS,int64_t WIN,double qscale,double sm,double theta,int64_t C)"""
_SY236=r"""
"""+_SP372+r"""double qscale, double smscale, int64_t splits);
void """
_SP8=r"""].val.programmaticStreamSerializationAllowed"""
_SB16=r"""C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&"""
_SY13=r"""asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,"""
_SB11=r"""
"""+_SX0+r"""i = 0; i < 8; ++i) """
_SY417=_SY575+_SB402+r"""*"""+_SP2+r"""p.k_cache + boff) = kqv;
*"""+_SP2+r"""p.v_cache + boff) = vqv;
uint32_t kf[8], vf[8];
"""+_SX0+r"""i = 0; i < 4; ++i) {
"""+_SB575+_SX372+r"""}
"""
_SB236=r"""packed[i] = pack_f16x2(x[2 * i], x[2 * i + 1]);
uint4* dst = """+_SP2+r"""q_s + (hp_r * ROWS_H + r) * 64 + 16 * t);
dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
#endif
} else if (qR < ROWS) {
#if ATTN_FP8_QK
*"""+_SP2+r"""q_s8 + qR * 64 + 16 * t) = make_uint4(0u, 0u, 0u, 0u);
#else
uint4* dst = """+_SP2+r"""q_s + qR * 64 + 16 * t);
dst[0] = make_uint4(0u, 0u, 0u, 0u);
dst[1] = dst[0];
#endif
}
}
"""
_SP237=r"""q8[i] = cvt_f32x2_e4m3(x[2 * i], x[2 * i + 1]);
*"""+_SP2+r"""q_s8 + (hp_r * ROWS_H + r) * 64 + 16 * t) =
make_uint4(q8[0] | ((uint32_t)q8[1] << 16), q8[2] | ((uint32_t)q8[3] << 16),
q8[4] | ((uint32_t)q8[5] << 16), q8[6] | ((uint32_t)q8[7] << 16));
#else
"""
_SB417=r"""
"""+_SX0+r"""n = 0; n < 2; ++n) {
s_acc[u][lm][n][0] = 0.f; s_acc[u][lm][n][1] = 0.f; s_acc[u][lm][n][2] = 0.f; s_acc[u][lm][n][3] = 0.f;
"""+_SX0+r"""s = 0; s < KSTEPS; ++s) {
if (ATTN_FP8_QK) mma_e4m3(s_acc[u][lm][n], qa[lm][s], kf[u][n][2 * s], kf[u][n][2 * s + 1]);
else mma_f16(s_acc[u][lm][n], qa[lm][s], kf[u][n][2 * s], kf[u][n][2 * s + 1]);
}
}
}
}
if (mask) {
"""+_SX0+r"""u = 0; u < 2; ++u) {"""
_SY14=r"""
"""+_SX0+r"""i = 0; i < 16; ++i) """
_SX237=_SX300+r"""const bool new_thread = owner && tid>=64 && tid<72;
"""+_SY300
_SB8=r"""
"""+_SP88
_SP418=((_SY0+r"""fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
"""+_SY0+r"""commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N> """+_SY0+r"""wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
"""+_SB0+r"""uint64_t desc(uint32_t a) {
""")+_SP403+r"""| (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
"""+_SB0+r"""uint64_t desc8(uint32_t a) {
"""+_SP403+r"""| (uint64_t(32) << 32) | (uint64_t(2) << 62);
}
""")
_SB20=r"""asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"""
_SX11=r"""asm volatile("mbarrier.init.shared::cta.b64 [%0],"""
_SP13=r"""asm volatile("cp.async.cg.shared.global [%0],"""
_SX418=r"""if (tok < n) { red_add_f32(pp + tok * 16 + g, acc[nt][0]); red_add_f32(pp + tok * 16 + g + 8, acc[nt][2]); }
if (tok + 1 < n) { red_add_f32(pp + (tok + 1) * 16 + g, acc[nt][1]); red_add_f32(pp + (tok + 1) * 16 + g + 8, acc[nt][3]); }
}
}
__syncwarp();
int old = 0;
if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);
old = __shfl_sync(0xffffffffu, old, 0);
if (old + items != KCH) return"""
_SX628=_SP576
_SY418=r"""if (tok < n) { acc[nt][0] = atomicExch(pp + tok * 16 + g, 0.f); acc[nt][2] = atomicExch(pp + tok * 16 + g + 8, 0.f); }
if (tok + 1 < n) { acc[nt][1] = atomicExch(pp + (tok + 1) * 16 + g, 0.f); acc[nt][3] = atomicExch(pp + (tok + 1) * 16 + g + 8, 0.f); }
}
}
if (lane == 0) args.part_cnt[pslot] = 0;
}
if (id.phase == 0) {
const float gsv = args.gs13[sl.e];
const int col = id.rt * """
_SY237=r"""__syncthreads();
if (PH == 0) {
if (tid < 64) {
const int ls = tid >> 1, parity = tid & 1, g = ls >> 2, tok = 2 * (ls & 3) + parity;
float gt = 0.f, up = 0.f;
"""+_SX0+r"""w = 0; w < """
_SB237=r"""last_e = e;
"""+_SX586+r"""for (int h = 0; h < """
_SP12=r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, """
_SY628=_SX576+r"""}
"""
_SP238=r"""ss += x[i] * x[i];
ss += __shfl_xor_sync(q_mask, ss, 1);
ss += __shfl_xor_sync(q_mask, ss, 2);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * (LMAX > 1 ? p.qk_scale : qfold);"""
_SX10=r"""asm volatile("setmaxnreg.dec.sync.aligned.u32 """
_SY139=r"""; ++h) {
uint32_t bq[4];
"""+_SX0+r"""k = 0; k < 8; ++k) {
uint32_t a[4];
if (!(k & 1)) ldmatrix_x4(baddr + h * """
_SY10=r""";
"""+_SX0+r"""i = 0; i < 4; ++i) """
_SB418=((r"""{
const int kk = kb + 2 * t + (i & 1) + ((i >> 1) << 3);
v[i] = lds64(sbase + TILE * ROWB + kk * ROWB + ((c ^ swz(kk & 7)) << 4) + half);
}
"""+_SX0+r"""pairi = 0; pairi < 2; ++pairi) {
const uint2 va = v[2 * pairi], vbb = v[2 * pairi + 1];
const uint32_t w0 = prmt(va.x, vbb.x, 0x5140u);
const uint32_t w1 = prmt(va.x, vbb.x, 0x7362u);
const uint32_t w2 = prmt(va.y, vbb.y, 0x5140u);
const uint32_t w3 = prmt(va.y, vbb.y, 0x7362u);
cvt4_e4m3_f16(w0, vb[0][pairi], vb[1][pairi]);
cvt4_e4m3_f16(w1, vb[2][pairi], vb[3][pairi]);
cvt4_e4m3_f16(w2, vb[4][pairi], vb[5][pairi]);
cvt4_e4m3_f16(w3, vb[6][pairi], vb[7][pairi]);
}
};
auto subtile = [&](int stage, int kb, bool mask, int idx0, int nvalid) {
""")+_SX230+r"""uint32_t kf[2][2 * KSTEPS];
"""+_SX0+r"""i = 0; i < 2; ++i) {
const int kk = kb + g + 8 * i;
"""+_SB388+r"""kf[i][0] = raw.x; kf[i][1] = raw.y; kf[i][2] = raw.z; kf[i][3] = raw.w;
#else
cvt4_e4m3_f16(raw.x, kf[i][0], kf[i][1]);
cvt4_e4m3_f16(raw.y, kf[i][2], kf[i][3]);
cvt4_e4m3_f16(raw.z, kf[i][4], kf[i][5]);
cvt4_e4m3_f16(raw.w, kf[i][6], kf[i][7]);
#endif
}
float s_acc[MT_WARP][2][4];""")
_SP17=r"""asm volatile("fence.mbarrier_init.release.cluster;"""
_SX19=r"""] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
"""
_SP419=r"""#endif
}
}
}
"""+_SX16+_SP135+r"""if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneA + id.slot * RT_A + id.rt, NCONS); }
} else {
__syncwarp();
if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);
}
} else {
const float gsv = args.gs2[sl.e];
const int h0 = id.rt * """
_SX238=r"""}
}
} else {
if (tid < 128) {
const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
float v = 0.f;
"""+_SX0+r"""w = 0; w < """
_SB4=r""" = """+_SX2
_SX419=_SX403+_SP572+r"""if (tid < n) {
"""+_SX133+r"""for (int row = 0; row < 16; ++row) s += sq[row * 8 + tid];
atomicAdd(args.sumsq + route0 + tid, s);
}
}
}
"""
_SX22=r"""asm volatile("barrier.cluster.arrive.relaxed.aligned;"""
_SB69=r"""(const void* w,const void* h,const void* raw,const void* x,void* y,void* trace,int n,int xk,cudaStream_t st){
bfm_core_"""
_SB14=r"""asm volatile("setmaxnreg.inc.sync.aligned.u32 """
_SY419=r"""
void snode2_run(torch::Tensor qkv,torch::Tensor seq,torch::Tensor loc,torch::Tensor pt,
torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,
torch::Tensor out,torch::Tensor ws,torch::Tensor inv,int64_t hq,int64_t hk,int64_t page,
int64_t window,double theta,double qscale,double smscale,int64_t c)"""
_SB34=r"""const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31"""
_SX17=_SB19+r"""out.data_ptr())"""
_SP70=r"""::P p{(const uint4*)w,(const unsigned*)h,(const uint16_t*)raw,(const __nv_bfloat16*)x,y,(unsigned long long*)trace,"""
_SP30=_SY54
_SB43=r"""
"""+_SB88+r"""cfg.gridDim = dim3((unsigned)"""
_SB419=r"""const __nv_bfloat16* __restrict__ qkv=p.qkv;
const int64_t* __restrict__ loc=p.loc;
const int32_t* __restrict__ pt=p.pt;
uint8_t* __restrict__ kc=p.kc;
uint8_t* __restrict__ vc=p.vc;
__nv_bfloat16* __restrict__ out=p.out;
float* __restrict__ ws=p.ws;
const int tid = threadIdx.x, lane = tid & 31;
"""
_SB139=_SY372+r"""#include <c"""
_SY89=r"""asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"""
_SP35=r"""if(VERIFY_TIMELINE && (tid==0))p.tl[int64_t(blockIdx.x)*"""
_SY17=r"""(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR)"""
_SB17=r'''
#pragma unroll
for (int j = 0; j < NK; ++j)'''
_SX70=r''' {
#pragma unroll
for (int z = 0; z < 2; ++z) {
const int key = j*64+z*32+(lane/8)*8+(lane&7);
uint32_t x[4]; vd_ldsm(x,mem+K*64+vd_v(key,w*16));
asm("prmt.b32 %0,%1,%2,0x6420;" : "=r"(all_a[j][z][0]) : "r"(x[0]),"r"(x[1]));
asm("prmt.b32 %0,%1,%2,0x7531;" : "=r"(all_a[j][z][1]) : "r"(x[0]),"r"(x[1]));
asm("prmt.b32 %0,%1,%2,0x6420;" : "=r"(all_a[j][z][2]) : "r"(x[2]),"r"(x[3]));
asm("prmt.b32 %0,%1,%2,0x7531;" : "=r"(all_a[j][z][3]) : "r"(x[2]),"r"(x[3]));
}
}'''
_SP420=r"""_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "m"""
_SY238=r""", g = lane >> 2, t = lane & 3;
const int hp = warp & 1;
const int rh = (warp >> 1) % ROW_HALVES;
const int ks = (warp >> 1) / ROW_HALVES;
"""
_SY70=r""";
kf[i][0] = a.x; kf[i][1] = a.y; kf[i][2] = a.z; kf[i][3] = a.w;
"""
_SB238=r"""kf[i][4] = bq.x; kf[i][5] = bq.y; kf[i][6] = bq.z; kf[i][7] = bq.w;
#endif
} else {
"""+_SX0+r"""q = 0; q < 2 * KSTEPS; ++q) kf[i][q] = 0u;
}
}
float s_acc[MT_WARP][2][4];"""
_SX30=r""";++z)asm volatile("" : "+f"(s[z]) :: "memory");
"""
_SP18=r"""cudaLaunchConfig_t cfg{};cfg.gridDim=dim3("""
_SX55=r"""::P p{(const uint4*)w.data_ptr(),(const unsigned*)h.data_ptr(),(const uint16_t*)raw.data_ptr(),"""
_SP239=r'''y;
#pragma unroll
for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff,ss,d);
const float norm = rsqrtf(ss*(1.f/64.f)+1e-5f)'''
_SX239=r"""#else
const uint4* src = """+_SX1+r"""kn_s + (hp * LMAX + kk) * 64 + 16 * t);
const uint4 a = src[0], bq = src[1]"""
_SP15=r"""=__half22float2(*reinterpret_cast<const __half2*>(&"""
_SX35=r""";
"""+_SX0+r"""r = 0; r < ROWS; ++r)"""
_SX420=r"""{
const float2 cs = ang_s[n_j * 32 + 8 * t + i];
"""+_SY586+r"""}
"""+_SP389
_SY30=r""";
"""+_SX32+r"""uint8_t """
_SY239=r"""smem[];
uint8_t* ring = smem;
__half* q_s = reinterpret_cast<__half*>(smem + RING_BYTES);
float2* ang_s = """+_SY32+r"""smem + RING_BYTES + ROWS * 128);
__half* kn_s = reinterpret_cast<__half*>(smem + RING_BYTES + ROWS * 128 + LMAX * 256);
__half* vn_s = kn_s + 2 * LMAX * 64;
int32_t* pt_s = reinterpret_cast<int32_t*>(smem + RING_BYTES + ROWS * 128 + LMAX * 256 + 2 * 2 * LMAX * 128);
float* mw_s = """+_SY9+r"""pt_s + PT_SLOTS * 64);
float* lw_s = mw_s + 8 * WROWS;
int* misc_s = reinterpret_cast<int*>(lw_s + 8 * WROWS);
float* rx_s = """+_SY9+r"""misc_s + 16);
float* ow_s = """+_SY9+r"""ring);
"""
_SY420=r"""::"memory");}
#endif
if constexpr(TRACE)ready<true,WARPS>(bx[0][0].x);
stamp<TRACE>(p,2);
float acc[MT/8][4]={};
"""+_SP0+r"""it=0;it<STEPS;it+=D){
"""+_SP0+r"""d=0;d<D;d++)if(it+d<STEPS){
Packet current=z[d];
"""
_SB628=_SY576
_SP44=r"""asm volatile("barrier.cluster.wait.aligned;":::"memory");"""
_SX15=r"""asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes."""
_SX27=r""";
"""+_SX0+r"""k = 0; k < TOPK; ++k)"""
_SB239=r""" {
if (route[k] >= 0) {
const float2 v = __ldcg("""+_SP14+r"""args.ybuf + (size_t)route[k] * H + col));
o0 += coef[k] * v.x; o1 += coef[k] * v.y;
}
}
*"""+_SY8+r"""args.out + (size_t)tok * H + col) = """+_SP3+r"""o0, o1);
}
"""
_SY35=r"""
"""+_SX0+r"""o = 16; o; o >>= 1) """
_SB30=r"""]=__ldg("""+_SX1+r"""xx"""
_SX18=r"""b="""+_SY12
_SB10=r"""asm volatile("ld.global.nc.L1::no_allocate."""
_SP31=r"""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 """
_SB35=r""";
return v;
"""+_SP16
_SY18=r""" = """+_SY12
_SP240=r"""
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"("""
_SX6=r"""asm volatile("griddepcontrol.wait;" ::: "memory");"""
_SB420=_SY230+r"""const float rms = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const int64_t tok = (int64_t)b * L + j;
const int h = qh_base + hp_r * 8 + gh;
const __nv_bfloat162 gt = *"""
_SX240=r""";
const int w=__shfl_sync(0xffffffff,(ct>>5)&3,0),g=lane>>2,t=lane&3;
const int rlo=hp*64+w*16+g,rhi=rlo+8;
"""
_SP140=r"""(const Params& p,int units,cudaStream_t stream) {
constexpr int smem=smem_bytes<1,STAGES>()+256;
auto kern="""
_SP9=r"""C10_CUDA_CHECK(cudaFuncSetAttribute(kern,"""
_SP421=r"""{
const float2 cs = ang_s[j * 32 + 8 * t + i];
"""+_SY586+r"""}
#if ATTN_FP8_QK
uint16_t q8[8];"""
_SX421=r""":: "r"(bars+slot*8) : "memory");
TILE_STAMP(j,1);
};
for(int j=0;j<count;++j) {
if(j>=RAW_STAGES)mb_wait(bars+(RAW_STAGES+j%RAW_STAGES)*8,((j/RAW_STAGES)-1)&1);
if(j<past_tiles)issue(j);
else {
"""
_SY421=r"""4096 + k * 32, bq[0], bq[1], bq[2], bq[3]);
frag_step(h ? c10 : c00, h ? c11 : c01, h ? sc1 : sc0, k, a);
"""+_SX389+r"""if (r + """
_SY22=r"""for(int d=1;d<32;d<<=1){const int v=__shfl_up_sync(0xffffffff,"""
_SB89=r"""void* y;float* part;unsigned* count;unsigned long long* trace;int M,N,K,S,H;"""
_SB23=r"""asm volatile("bar.sync 14,256;" ::: "memory");
"""
_SP629=_SX572+_SB372
_SB421=r"""TL_STAMP(8);
auto finalize_row = [&](int R, float M, float Ls, float o0, float o1, uint32_t gate_bits) {
"""+_SY403+r"""const float invl = (Ls > 0.f) ? (vscale / Ls) : 0.f;
o0 *= invl; o1 *= invl;
float ss = o0 * o0 + o1 * o1;"""
_SP36=r"""asm volatile("ld.global.b32 %0,[%1];":"=r"("""
_SX31=r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,k"""
_SP422=r""";p.ws=ws.data_ptr<float>();
p.ctr=reinterpret_cast<unsigned*>(ctr.data_ptr());p.hq=hq;p.hkv=hkv;p.page=page;
p.lg_page=(page>0 && (page&(page-1))==0)?int(std::log2(double(page))):-1;
"""
_SX422=r"""&a3), sg8);
a[0] = *reinterpret_cast<uint32_t*>(&r0);
a[1] = *reinterpret_cast<uint32_t*>(&r1);
a[2] = *reinterpret_cast<uint32_t*>(&r2);
a[3] = *reinterpret_cast<uint32_t*>(&r3);
}
"""
_SY240=r"""p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());p.ks=ks.data_ptr<float>();p.vs=vs.data_ptr<float>();
"""
_SY31=r''' {
asm volatile("cp.async.cg.shared.global'''
_SY422=(_SY230+(r"""if (lane == 0) pn_red[warp] = ss;
consumer_bar();
float tot = 0.f;
"""+_SX0+r"""q = 0; q < NWARP; ++q) tot += pn_red[q];
cons"""))
_SB422=r"""2048 + k * 32, bq[0], bq[1], bq[2], bq[3]);
frag_step(code0[h], code1[h], scales[h], k, a);
"""+_SX389
_SP90=r""" gridDim.x;
const LaneOff o = lane_offsets(warp, lane);
i"""
_SP423=r"""nt last_e = -1;
"""+_SB586+r"""const int st = begin"""
_SX44=r"""{cudaLaunchConfig_t cfg={};cfg.gridDim=dim3("""
_SX90=r""": "memory");
#endif
"""+_SP16
_SY44=_SX32+r"""unsigned char """
_SX423=r"""mem[];
"""+_SB297+_SP227
_SX36=r"""(torch::Tensor w,torch::Tensor h,torch::Tensor raw,torch::Tensor x,torch::Tensor y,"""
_SY90=r"""(const __nv_bfloat16*)x.data_ptr(),y.data_ptr(),(float*)part.data_ptr(),(unsigned*)count.data_ptr(),"""
_SX140=r"""
torch::Tensor part,torch::Tensor count,torch::Tensor trace,int S,int NG,int D"""
_SY140=_SB403
_SY423=_SB230+_SP373+r"""Packet z[D];uint4 xv[D]["""
_SB423=r"""MT/8][2];
"""+_SY136+r"""z[d]=load(p,tile0+ng+it*NG,t);
"""+_SX298+r"""const __nv_bfloat16* xx=p.x+size_t(token)*"""
_SP24=r"""cudaFuncAttributeNonPortableClusterSizeAllowed,"""
_SB44=r""": "memory");
}
"""+_SB0+r"""uint"""
_SP424=r"""qkv.data_ptr());
p.seq_lens = seq_lens.data_ptr<int32_t>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.page_table = page_table.data_ptr<int32_t>();
"""
_SP45=r"""].id=cudaLaunchAttributeClusterDimension;attr"""
_SX424=r"""ss += x[i] * x[i];
ss += __shfl_xor_sync(n_mask, ss, 1);
ss += __shfl_xor_sync(n_mask, ss, 2);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);"""
_SY36=r""" = *"""+_SX1+r"""args."""
_SY424=r'''
#pragma unroll
for (int z = 0; z < 2; ++z)
#pragma unroll
for (int k = 0; k < 4; ++k)
asm volatile("" :: "r"(all_a[j][z][k]) : "memory");
}
'''
_SB140=r"""asm volatile("fence.proxy.async.shared::cta;":::"memory");
"""
_SB240=r""")), "n"(CO) : "memory");
  asm volatile("st.shared.b32 [%0+%2], %1;" :: "r"(b"""
_SB424=((r"""&wv);
uint4 o;
__nv_bfloat162* o2 = """+_SY8+r"""&o);
""")+_SB53+r"""const float2 a""")
_SY55=r"""
"""+_SX0+r"""h = 0; h < SPW; ++h) {
"""
_SP241=_SB132+r"""const int j_lo = 2 * m, j_hi = 2 * m + 1;"""
_SP425=r""", uint32_t* a) {
"""+_SX87
_SP141=r"""="""+_SP4+r"""*"""+_SY8+r"""&"""
_SB70=r""";
return r;
}
"""+_SB0
_SP71=r""",0;"
"wgmma.mma_async.sync.aligned.m64n8k"""
_SX241=_SY0+r"""decode(unsigned (&a)[4][4],Packet z,P p,"""
_SY241=r"""
for (int i = 0; i < k; ++i) {
const int st = i / PAIR, sub = i % PAIR;
"""
_SX71=r"""] = ex2(ATTN_FP8_QK ? fmaf(s_acc[lm][n]["""
_SX425=r"""1], sfold, -off_lo) : s_acc[lm][n][1] - off_lo);
pr[n][2] = 0.f; pr[n][3] = 0.f;
}
l_lo[lm] += pr[0][0] + pr[0][1] + pr[1][0] + pr[1][1];
"""
_SB55=r"""("mma.sync.aligned.m16n8k16.row.col.f32."""
_SX45=r"""emory");}
"""+_SY0
_SB90=r""" tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
"""
_SP91=r"""if (M <= 4) launch(dlglue::router_f32_kernel<"""
_SY425=r''' [%0],[%1],16,%2;" ::
"r"(smem_u32(mem+K*64+vd_v(key,t*16))), "l"(p.v_cache+src), "r"(nb) : "memory");
}
}
}
cp_commit();
'''
_SX141=r''' = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&'''
_SB425=r''' [%0],[%1],16,%2;" ::
"r"(smem_u32(mem+vg8(key,t*16))), "l"(p.k_cache+src), "r"(nb) : "memory");
}
if constexpr (C == 8)'''
_SX91=r"""\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])"""
_SP426=r'''.L2::128B [%0],[%1],16,%2;" ::
"r"(smem_u32(mem+K*64+vd_v(key,t*16))), "l"(p.v_cache+src), "r"(nb) : "memory");
} else'''
_SX426=r"""gatepair):"l"(gate):"memory");}
uint32_t qpair; const __nv_bfloat16* qearly=p.qkv+(size_t)b*p.STR+(h*8+w)*64+2*lane;
"""
_SY426=r"""_kernel(const float* __restrict__ x, const float* __restrict__ W,
float* __restrict__ out, int M, int N, int K, int """
_SB241=r"""asm volatile("bar.sync 13,%0;" :: "n"(PRODUCERS) : "memory");
auto """
_SB426=r"""produce=[&](auto ps1) {
constexpr int N=512/PRODUCERS;
int64_t offsets[N];
bool valid[N];
auto addresses=[&](int j) {
"""+_SP0+r"""it=0;it<N;++it) {
const int e=ptid+PRODUCERS*it,key=e>>3,c=e&7,pos=k0+(t0+j)*64+key;
valid[it]=pos<k1;
const int ent=pt_s[(j%PT_SLOTS)*64+key];
const int64_t row=valid[it]?(decltype(ps1)::value?int64_t(ent):int64_t(ent)*ps+(lg>=0?pos&(ps-1):pos%ps)):0;
offsets[it]=row*p.kv_row_bytes+pair*ROWB+c*16;
asm volatile("" : "+l"(offsets[it]) :: "memory");
}
};
if(my_tiles"""
_SY141=r"""{
asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; """
_SB141=r""";
"""+_SP0+r"""d=0;d<D;d++) if(d<steps) """
_SP142=r"""
if(lane/4<p.M){const __nv_bfloat16* xx=p.x+size_t(lane/4)*p.K+(kb0+ng+"""
_SX142=r"""float a=0,bb=0,ds=0;
"""+_SP0+r"""k=0;k<"""
_SP427=r'''.L2::128B [%0],[%1],16,%2;" ::
"r"(smem_u32(mem+vg8(key,t*16))), "l"(p.k_cache+src), "r"(nb) : "memory");
} else'''
_SP56=r"""
asm volatile("st.shared.v4.b32 [%0], {%1,"""
_SX427=r"""8; ++w) { gt += red[w * 128 + ls * 4 + parity]; up += red[w * 128 + ls * 4 + parity + 2]; }
if (tok < n) {
gt"""
_SY142=r"""\n mbarrier.try_wait.parity.shared::cta.b64 p, [%"""
_SY427=_SY0+r"""cluster_sync_all() {
asm volatile("barrier.cluster.arrive.release.aligned;\n"""
_SP242=r""";
"""+_SX0+r"""o = 1; o < 32; o <<= 1) {
const int v"""
_SB427=r""" = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += v;
}
const int off = incl - c;
const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
const int sidx = __popc(touched & ((1u << lane) - 1u));
t_cnt[lane] = c;
t_off[lane] = off;
if (lane == 31) t_off[32] = incl;
t_slot_of[lane] = c > 0 ? sidx : -1;
if (c > 0) t_slot_e[sidx] = lane;
if (lane == 0) t_nsl = __popc(touched);
const uint32_t same = census0;
const int rank = __popc(same & ((1u << lane) - 1u));
const int base = __shfl_sync(0xffffffffu, off, l & 31);
if (lane < R) {
if (l != 255) {
t_route_tok[base + rank] = (int16_t)(lane / TOPK);
t_tok_route[lane] = (int16_t)(base + rank);
} else {
t_tok_route[lane] = -1;
}
}
"""
_SX242=r"""].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;attr["""
_SB142=r"""p + ITEM_BYTES + o.code + 512);
sc1 = tiny_ldg4("""
_SY242=r"""}
float* rw = red + warp * 128 + lane * 4;
rw[0] = acc[0]; rw[1] = acc[1]; rw[2] = acc[2]; rw[3] = acc[3];
"""
_SP143=r"""asm volatile("mbarrier.arrive.shared::cta.b64 _,"""
_SP428=_SX403+r"""args.ybuf[(size_t)route0 * H + col] = y;
s"""
_SB242=r"""
trace.numel()?(unsigned long long*)trace.data_ptr():nullptr,(int)x.size(0),(int)y.size(1),(int)x.size(1)"""
_SP243=r"""unsigned long long* s=p.st+blockIdx.x*8;s[0]=t0;s[1]=t1;s[2]=t"""
_SY91=r"""cudaDriverEntryPointQueryResult q;
C10_CUDA_CHECK(cudaGetDriverEntryPoint"""
_SX243=r"""const int tok=j*8+2*(lane%4)+(r&1),row=warp*16+lane/4+(r/2)*8;"""
_SX428=r""", p,1,1,0; }" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])"""
_SY428=r""";
"""+_SY389
_SB91=r"""
if (PH == 0 && blockIdx.x == 0 && tid < """
_SB428=r"""R) {
"""+_SP587+r"""const int """
_SP92=r"""ready<true,WARPS>(__float_as_uint(acc[0][0]));"""
_SP429=r"""
stamp<TRACE>(p,5);__syncthreads();
float* red="""+_SY9+r"""mem);float* inbound=red+(XBYTES>RBYTES?XBYTES:RBYTES)/4;
"""+_SP0+r"""t=0;t<MT/8;t++){
#pragma unroll
"""
_SX56=r"""run_range<2>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
"""
_SY243=r"""):"l"(p):"memory");return v;
}
"""+_SB0+r"""u"""
_SX429=r"""smem));configured=true;}
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(units*p.G);cfg.blockDim=dim3("""
_SY429=r"""
}
"""+_SX69+r"""__global__ void __launch_bounds__("""
_SB429=r"""+PRODUCERS);cfg.dynamicSmemBytes=smem;cfg.stream=stream;
cudaLaunchAttribute attr[1];attr[0].id="""
_SP430=r"""
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],"""
_SB243=r""") : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
"""
_SX430=r"""const uint4 kr[2]={*"""+_SX1+r"""ki),*"""+_SX1+r"""ki+8)};
"""
_SP244=r"""int64_t B, int64_t Hq, int64_t Hkv, int64_t window, double theta, double qscale, int64_t split)"""
_SY56=r""") mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
"""
_SY430=r"""; ++d) { x[d]="""+_SB1+r"""qb[d]); ss+=x[d]*x[d]; }
ss+="""+_SP1+r"""ss,1);"""
_SX143=_SB389
_SB430=r"""8; ++w) v += red[w * 128 + tid];
"""+_SX373
_SP431=r""" torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor out, """
_SY143=_SB0+r"""Packet load(P p,"""
_SX244=r"""
}
template <int PH>
__global__ void __launch_bounds__("""
_SB143=r"""
for (int sub = 0; sub < PAIR; ++sub)
tma_load_1d_hint("""
_SX431=r"""
"""+_SP231+r"""uint8_t* kn_s8 = reinterpret_cast<uint8_t*>(kn_s);
"""
_SX92=r"""const uint4 k8=key<8 ? *"""+_SX1
_SY71=r""", int lane, float (&acc)[NTMAX][4]) {
const"""
_SY431=r"""Header head=load_header(p,tile0+ng,t),next{};if(steps>1)next=load_header(p,tile0+ng+NG,t);
"""
_SY45=r"""else{xv[d][0]=xv[d][1]=make_uint4(0,0,0,0);}
"""
_SB36=r"""static_cast<__nv_bfloat16*>(p.y)[size_t("""
_SB431=r""") {
"""+_SP404+r""":: "l"(part"""
_SY92=r"""(const __grid_constant__ CUtensorMap xm,P p){kbody<MT,"""
_SY244=r"""}
template<int MT> __global__ __maxnreg__(64) void kernel"""
_SP432=r""";");
auto issue=[&](int j) {
TILE_STAMP(j,0);
const int slot=j%RAW_STAGES, kb=k0+(t0+j)*"""
_SB244=r"""<past_tiles && pos<seq;
const int ent=indices[(j%(2*RAW_STAGES))*"""
_SP144=r"""f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"""
_SX432=r"""v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
"""
_SP245=r"""a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));"""
_SY432=r"""{ x[i] = """+_SB1+r"""kb16[i]); y[i] = """+_SB1+r"""vb16[i]); }
float ss = 0.f;"""
_SB432=r""" >= 8 ? 1 : 0);
float v = 0.f;
"""+_SX0+r"""w = 0; w < NCONS; ++w) v += red["""
_SP433=r"""begin = (total * blockIdx.x) / gridDim.x;
const int end = (total * (blockIdx.x + 1)) /"""
_SB45=r"""
"""+_SX132
_SX433=r""";
"""+_SP0+r"""it=0;it<512/PRODUCERS;++it) {
const int e=ptid+PRODUCERS*it,k"""
_SX245=r"""asm volatile("cp.async.wait_group 0;" ::: "memory");"""
_SY433=r"""mbar_arrive(uint32_t bar) {
asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared"""
_SB433=_SB0+r"""bool mbar_test(uint32_t bar, uint32_t parity) {
uint32_t """
_SY27=r"""torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,"""
_SY245=r"""attr.val.programmaticStreamSerializationAllowed=1;
"""
_SB245=r"""asm volatile("cp.async.commit_group;":::"memory");}"""
_SP21=r"""asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"""
_SP434=r"""R) {
args.doneA[tid] = t_tok_route[tid];
if (!JOINED) args.sumsq[tid] = 0.f;
}
}
"""
_SX434=r"""q = total / gridDim.x, rem = total % gridDim.x;
const int begin = PH == 0 ? q * blockIdx.x + min((int)blockIdx.x, rem)
: (total * blockIdx.x) / gridDim.x;
const int end = PH == 0 ? begin + q + ((int)blockIdx.x < rem)
: (total * (blockIdx.x + 1)) /"""
_SP246=r"""p.theta=theta;p.qscale=qscale;p.smscale=smscale;
"""
_SY434=r"""p.tl=reinterpret_cast<unsigned long long*>(timeline.data_ptr());
"""+_SB138
_SP46=r"""static bool configured=false;
if(!configured)"""
_SB434=r"""&wraw);
uint4 res;
__nv_bfloat162* ob = """+_SY8+r"""&res)"""
_SX246=r"""asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"""
_SP435=r"""torch::Tensor ws, torch::Tensor ctr, torch::Tensor inv, torch::Tensor timeline,"""
_SX144=r"""p.qkv="""+_SY12+r"""qkv.data_ptr());p.seq=seq.data_ptr<int32_t>();"""
_SX435=r"""
p.loc=loc.data_ptr<int64_t>();p.pt=pt.data_ptr<int32_t>();p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
"""
_SY435=r"""x + (size_t)tk * H + (tid + h * NWARP * 32) * 8);
const __nv_bfloat162* xv2 = """
_SB435=_SX587+r"""for(int z=0;z<"""
_SP436=r"""smem_u32(mem+K*64+vd_v(key,t*16))), "l"(p.v_cache+src), "r"(nb) : "memory");
}"""
_SY246=r"""a[j][0]=v.x;a[j][1]=v.y;a[j][2]=v.z;a[j][3]=v.w;"""
_SY144=r"""
if constexpr(CODEC==1||CODEC==2){unsigned l"""
_SX436=r"""normal_bars;
const uint64_t pol=ATTN_EVICT_FIRST ? policy_evict_first():0ull;"""
_SB246=r"""x[i] = """+_SB1+r"""qb[i]);
float ss = 0.f;"""
_SY436=r"""("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank))"""
_SB436=r"""((z.c.x>>2)&0x11111111u)|((z.c.y>>1)&0x22222222u)|((z.c.z<<1)&0x88888888u)"""
_SB56=r"""d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES + """
_SP437=r""":: "r"(bars+(j%STAGES)*8) : "memory");
if(j+1<my_tiles) {
if(j+1>=STAGES"""
_SX437=r""",torch::Tensor alpha,torch::Tensor beta,
double post_eps,double pre_eps,"""
_SY437=r"""up * args.gs13[e]));
args.inter[(size_t)(route0 + tok) * I + st * 8 + g"""
_SB144=r""";++st)ds[st]=desc(vb)+uint64_t(128*st);
"""+_SP0+r"""st=0;st<"""
_SB31=r""";++st)asm volatile("" : "+l"(ds[st]) :: "memory");
fence();
mma"""
_SB437=r"""_qk_rs(s,qf,ds);
commit();
TILE_STAMP(j,4);
};
auto pv=[&](int j,int hslot_) {"""
_SP145=r"""4_rs<1>(o,pp,ds,1);
commit();
TILE_STAMP(j,8);
"""+_SP0+r"""st=0;st<"""
_SP438=r""";
#if MOE_SLOTROWS
"""+_SX16+r"""consumer_bar();
if (tid """
_SX438=r"""x.b)*p.max_pages+(p.lg_page>=0 ? pos>>p.lg_page : pos/p.page)] : 0;
  """
_SP57=r"""
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
"""
_SY438=r"""&vv[h]);
"""+_SX0+r"""q = 0; q < 4; ++q) { const float2 a"""
_SP247=r""") {
"""+_SX133+r"""for (int """
_SX247=r"""
asm volatile("bar.arrive %0, 256;" :: "r"("""
_SB438=r"""f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
"""
_SP439=r"""+8));
"""+_SP390+r"""}"""
_SX439=r"""mma(float (&d)[4],const unsigned (&a)[4],unsigned b0,unsigned b1)"""
_SX145=r"""i/16)*p.N+g*16+i%16]=__float2bfloat16(v);
"""
_SY439=r"""constexpr int MT=L==1?1:2;
auto stamp=[&](int n){if(AS_TIMELINE&&"""
_SY247=r"""][3]), "l"(ds[0]), "l"(ds[1]), "l"(ds[2]), "l"(ds[3]), "l"(ds[4])"""
_SB439=r"""__global__ __launch_bounds__(256,2) void kernel(const __grid_constant__ P p){ if"""
_SP440=r"""bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"""
_SX440=r"""d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, """
_SX57=r""".shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1"""
_SB92=r""";
}
"""+_SB0+r"""unsigned """
_SP93=r""", uint32_t bar) {
asm volatile("cp.async.bulk"""
_SB247=r""".tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0],"""
_SP248=r"""];\n"
:: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"("""
_SY440=r"""], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "m"""
_SX248=r"""const float score_scale=p.qscale*p.smscale*attn_m218::LOG2E*ks;
"""
_SY57=r"""#else
args.inter[(size_t)(sl.route0 + tok"""
_SY145=r"""128);cfg.blockDim=dim3(t8t::NT);cfg.dynamicSmemBytes=t8t::SMEM;"""
_SB440=r"""}
if constexpr(!ONE)stamp(p,7);
}
template<int MT,int NG,int D"""
_SP441=r"""p.N/16*CS);cfg.blockDim=dim3(32*NG);cfg.dynamicSmemBytes=bytes"""
_SX441=r"""e(Args args) {
griddep_launch_dependents();
__shared__ int t_"""
_SY441=r"""x[i])) * (p.sm_scale * LOG2E * kscale);
}
uint32_t packed[8];"""
_SB441=r"""kern, (const float*)x.data_ptr(), (const float*)w.data_ptr(),"""
_SP442=r"""(float v) { return """+_SX2+r"""v)); }
"""+_SB0
_SB145=r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"""
_SX442=r"""asm("prmt.b32 %0,%1,%2,0x5140;":"=r"(a[2]):"r"(l1),"r"(h1));"""
_SB71=r"""lane * BROW, rsrc + sub * rstep, ROW_BYTES, full0 + 8 * s);
"""
_SY442=r"""p.N/16);cfg.blockDim=dim3(32*NG);cfg.dynamicSmemBytes=bytes"""
_SB442=r""" [%1], 16;" :: "r"(kd+it*1024), "l"(kbp+off) : "memory");
"""
_SP443=r""" [%1], 16;" :: "r"(vd+it*2048), "l"(vbp+off) : "memory");
"""
_SY248=r"""+key*64+((c&3)^((key>>1)&3))*16),kc+off,valid,0);
"""
_SX93=r"""const int64_t off=row*int64_t(p.hkv*64)+"""
_SB248=r""": "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(rv+uint32_t((C"""
_SX443=r"""a[0][0]=z.a.x;a[0][1]=z.a.y;a[0][2]=z.a.z;a[0][3]=z.a.w;"""
_SY443=r"""0], sfold, -off_lo) : s_acc[lm][n][0] - off_lo);
pr[n][1"""
_SB443=r"""const char* pf;long long pfb;};
struct Packet {uint4 a,b"""
_SP249=r"""+tid;
Packet z;z.a=ld4(q);z.b=ld4(q+128);z.c=ld4(q+256);"""
_SP444=r"""newv_pair):"l"(src+p.HK*64):"memory");newloc=p.loc[b];}
"""
_SX444=r"""grid);cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=verify"""
_SY444=r"""while (ld_acquire(dA + sl * 2 + hh) < STRIPS_A / 2) { }
"""
_SB444=r"""
}
if(SPLIT==1){if constexpr(!ONE)stamp(p,7);return;}
"""
_SP445=r"""stamp(p,5);
if(last)for(int i=ti;i<p.M*16;i+=NT) {
"""+_SP222+r"""static_cast<float*>(p.y)[size_t(i/16)*p.N+g*16+i%16]=v;
}
"""
_SX445=r"""pair*128+c*16;
attn_m218::cp_async16(smem_u32(sm+slot*"""
_SY445=r"""t float rr = rsqrtf(tot * (1.0f / H) + args.pre_eps);"""
_SB445=r"""TL_STRIDE+1]=attn_m218::globaltimer();
if(tid<128) {
"""
_SP446=r"""
ONE_SF_WAIT((c_irfull + 8u * (uint32_t)((bi & 1) * 2"""
_SX446=r""", 4, 1, 512>); else launch(dlglue::router_f32_kernel<"""
_SY93=r""" asm volatile("cp.async.ca.shared.global [%0], [%1], """
_SX623=((_SB0+r"""unsigned smem(const void* p){return __cvta_generic_to_shared(p);}
"""+_SB0+r"""uint4 ld4(const void* p){uint4 v;""")+_SB10+_SX432+_SB0+r"""unsigned ld1(const void* p){unsigned v;"""+_SB10+r"""b32 %0,[%1];":"=r"(v):"l"(p));return v;}
"""+_SY0+r"""cp16(unsigned d,const void* s,int bytes){"""+_SP13+r"""[%1],16,%2;"::"r"(d),"l"(s),"r"(bytes):"m"""+_SX45+_SX439+r"""{asm volatile"""+_SB55+_SP440+r"""":"+"""+_SP144+r""""r"("""+_SP245+r"""}
"""+_SY0+r"""dec8(unsigned (&a)[4],unsigned l0,unsigned l1,unsigned e,unsigned base){unsigned e1;asm("shf.r.wrap.b32 %0,%1,%1,4;":"=r"(e1):"r"(e));unsigned h0=(e&0x87878787u)+base,h1=(e1&0x87878787u)+base;asm("prmt.b32 %0,%1,%2,0x5140;":"=r"(a[0]):"r"(l0),"r"(h0));asm("prmt.b32 %0,%1,%2,0x7362;":"=r"(a[1]):"r"(l0),"r"(h0));"""+_SX442+r"""asm("prmt.b32 %0,%1,%2,0x7362;":"=r"(a[3]):"r"(l1),"r"(h1));}
struct P {const uint4* w;const unsigned* h;const uint16_t* raw;const __nv_bfloat16* x;void* y;unsigned long long* trace;int M,N,XK;};
struct Packet {uint4 a,b,c,h;};
template<int CODEC,int HEADER> """+_SY143+r"""unsigned kb,unsigned tid){
Packet z;
auto head=[&](){if constexpr(CODEC==1)z.h=ld4(p.h+kb*16+(tid/32)*4);if constexpr(CODEC==2)z.h=ld4(p.h+(kb*4+tid/32)*20);if constexpr(CODEC==3)z.h.x=ld1(p.h+kb*32+tid/4);};
if constexpr(HEADER==1)head();
if constexpr(CODEC==0){const uint4* q=p.w+size_t(kb)*512+tid;z.a=ld4(q);z.b=ld4(q+128);z.c=ld4(q+256);z.h=ld4(q+384);}
if constexpr(CODEC==1||CODEC==2){const uint4* q=p.w+size_t(kb)*352;z.a=ld4(q+tid);z.b=ld4(q+128+tid);uint2 cc=__ldg(reinterpret_cast<const uint2*>(q+256)+tid);z.c.x=cc.x;z.c.y=cc.y;z.c.z=ld1(reinterpret_cast<const unsigned*>(q+320)+tid);if constexpr(CODEC==2)z.c.w=ld1(p.h+(kb*4+tid/32)*20+4+tid%16);}
if constexpr(CODEC==3){const uint4* q=p.w+size_t(kb)*384+tid;z.a=ld4(q);z.b=ld4(q+128);z.c=ld4(q+256);}
if constexpr(HEADER==0)head();
return z;
}
template<int CODEC> """+_SX241+r"""unsigned kb,unsigned tid){
if constexpr(CODEC==0){"""+_SX443+r"""a[1][0]=z.b.x;a[1][1]=z.b.y;a[1][2]=z.b.z;a[1][3]=z.b.w;a[2][0]=z.c.x;a[2][1]=z.c.y;a[2][2]=z.c.z;a[2][3]=z.c.w;a[3][0]=z.h.x;a[3][1]=z.h.y;a[3][2]=z.h.z;a[3][3]=z.h.w;return;}
unsigned base=0;bool raw=false;unsigned extra=0;"""+_SY144+r"""ane=tid%32,wide=(z.h.x>>lane)&1;raw=(z.h.z>>lane)&1;unsigned mode=CODEC==1?z.h.w>>25:z.h.w;base=max(0,int(mode)-3+int((z.h.y>>lane)&1)-int(wide)*4)*0x01010101u;
if(wide){unsigned rank=__popc(z.h.x&((1u<<lane)-1));if constexpr(CODEC==1)extra=ld1(p.h+(z.h.w&0x1ffffffu)+rank);else extra=ld1(p.h+(kb*4+tid/32)*20+4+rank);}}
if constexpr(CODEC==3){unsigned hdr=(z.h.x>>(8*(tid%4)))&255;raw=hdr&128;base=(hdr&127)*0x01010101u;}
if(raw){
"""+_SP0+r"""j=0;j<4;j++){uint4 v=ld4(p.raw+size_t(kb)*4096+j*1024+tid*8);"""+_SY246+r"""}return;
}
if constexpr(CODEC==3){dec8(a[0],z.a.x,z.a.y,z.a.z,base);dec8(a[1],z.a.w,z.b.x,z.b.y,base);dec8(a[2],z.b.z,z.b.w,z.c.x,base);dec8(a[3],z.c.y,z.c.z,z.c.w,base);}"""+_SY144+r"""o[8]={z.a.x,z.a.y,z.a.z,z.a.w,z.b.x,z.b.y,z.b.z,z.b.w};unsigned c[4]={z.c.x,z.c.y,z.c.z,"""+_SB436+r"""};
"""+_SP0+r"""j=0;j<4;j++){constexpr unsigned rot[4]={0,1,30,31};unsigned e;asm("shf.r.wrap.b32 %0,%1,%1,%2;":"=r"(e):"r"(extra),"r"(rot[j]));dec8(a[j],lo[2*j],lo[2*j+1],(c[j]&0xbbbbbbbbu)|(e&0x44444444u),base);}}
}
struct Meta {unsigned base,extra;bool raw;};
template<int CODEC> """+_SB0+r"""Meta metadata(Packet z,P p,unsigned kb,unsigned tid){
Meta v{0,0,false};"""+_SY144+r"""ane=tid%32,wide=(z.h.x>>lane)&1;v.raw=(z.h.z>>lane)&1;unsigned mode=CODEC==1?z.h.w>>25:z.h.w;v.base=max(0,int(mode)-3+int((z.h.y>>lane)&1)-int(wide)*4)*0x01010101u;
unsigned rank=__popc(z.h.x&((1u<<lane)-1));
if constexpr(CODEC==2)v.extra=__shfl_sync(0xffffffffu,z.c.w,rank&15);
if constexpr(CODEC==1)if(wide)v.extra=ld1(p.h+(z.h.w&0x1ffffffu)+rank);
if(!wide)v.extra=0;
}
if constexpr(CODEC==3){unsigned hdr=(z.h.x>>(8*(tid%4)))&255;v.raw=hdr&128;v.base=(hdr&127)*0x01010101u;}
return v;
}
template<int CODEC> """+_SY0+r"""fragment(unsigned (&a)[4],Packet z,Meta v,P p,unsigned kb,unsigned tid,int j){
if constexpr(CODEC==0){uint4 q=j==0?z.a:j==1?z.b:j==2?z.c:z.h;a[0]=q.x;a[1]=q.y;a[2]=q.z;a[3]=q.w;return;}
if(v.raw){uint4 q=ld4(p.raw+size_t(kb)*4096+j*1024+tid*8);a[0]=q.x;a[1]=q.y;a[2]=q.z;a[3]=q.w;return;}
if constexpr(CODEC==3){unsigned l0=j==0?z.a.x:j==1?z.a.w:j==2?z.b.z:z.c.y;unsigned l1=j==0?z.a.y:j==1?z.b.x:j==2?z.b.w:z.c.z;unsigned e=j==0?z.a.z:j==1?z.b.y:j==2?z.c.x:z.c.w;dec8(a,l0,l1,e,v.base);}"""+_SY144+r"""0=j==0?z.a.x:j==1?z.a.z:j==2?z.b.x:z.b.z;unsigned l1=j==0?z.a.y:j==1?z.a.w:j==2?z.b.y:z.b.w;unsigned c=j==0?z.c.x:j==1?z.c.y:j==2?z.c.z:"""+_SB436+(r""";unsigned e,rot=j==0?0:j==1?1:j==2?30:31;asm("shf.r.wrap.b32 %0,%1,%1,%2;":"=r"(e):"r"(v.extra),"r"(rot));dec8(a,l0,l1,(c&0xbbbbbbbbu)|(e&0x44444444u),v.base);}
}
template<bool TRACE> """+_SY0+r"""stamp(P p,int phase){if constexpr(TRACE){if(threadIdx.x==0){unsigned long long t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t)::"memory");p.trace[blockIdx.x*10+phase]=t;}}}
template<bool TRACE,int WARPS> """+_SY0+r"""ready(unsigned value){
if constexpr(TRACE){__shared__ volatile unsigned dependency[WARPS];
if((threadIdx.x&31)==0)dependency[threadIdx.x/32]=value;
__syncthreads();asm volatile("membar.cta;":::"memory");
}
}
template<int M,int K,int C,int ROW,int WARPS,int D,int CODEC,int HEADER,int XMODE,int RED,bool ROUTER,bool TRACE>
__global__ __launch_bounds__(WARPS*32,"""))
_SB7=r""";\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%"""
_SB304=(r"""TL_STAMP(5);
constexpr int KSTEPS = ATTN_FP8_QK ? 2 : 4;
uint32_t qa[MT_WARP][KSTEPS][4];"""+_SX12+(_SB132+(r"""const int R0 = hp * ROWS_H + 16 * m + g;
"""+_SX0+r"""s = 0; s < KSTEPS; ++s) {
const uint2 lo = ATTN_FP8_QK ? *reinterpret_cast<const uint2*>(q_s8 + R0 * 64 + 16 * t + 8 * s)
: *reinterpret_cast<const uint2*>(q_s + R0 * 64 + 16 * t + 4 * s);
qa[lm][s][0] = lo.x; qa[lm][s][2] = lo.y;
if (LMAX == 1) { qa[lm][s][1] = 0u; qa[lm][s][3] = 0u; }
else {
const uint2 hi = ATTN_FP8_QK ? *reinterpret_cast<const uint2*>(q_s8 + (R0 + 8) * 64 + 16 * t + 8 * s)
: *reinterpret_cast<const uint2*>(q_s + (R0 + 8) * 64 + 16 * t + 4 * s);
qa[lm][s][1] = hi.x; qa[lm][s][3] = hi.y;
}
}
}
int thr_lo[MT_WARP], thr_hi[MT_WARP];"""))+_SX12+_SB132+r"""thr_lo[lm] = misc_s[min(2 * m, 7)];
thr_hi[lm] = misc_s[min(2 * m + 1, 7)];
}
float o_acc[MT_WARP][8][4];
float m_lo[MT_WARP], m_hi[MT_WARP], l_lo[MT_WARP], l_hi[MT_WARP];"""+_SX12+r"""
m_lo[lm] = -INFINITY; m_hi[lm] = -INFINITY; l_lo[lm] = 0.f; l_hi[lm] = 0.f;
"""+_SX0+r"""n = 0; n < 8; ++n) { o_acc[lm][n][0] = 0.f; o_acc[lm][n][1] = 0.f; o_acc[lm][n][2] = 0.f; o_acc[lm][n][3] = 0.f; }
}
auto softmax_pv = [&](float (&s_acc)[MT_WARP][2][4], const uint32_t (&vb)[8][2]) {"""+_SX12+r"""
float mx_lo = fmaxf(fmaxf(s_acc[lm][0][0], s_acc[lm][0][1]), fmaxf(s_acc[lm][1][0], s_acc[lm][1][1]));
mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
if (ATTN_FP8_QK) mx_lo *= sfold;
const float mn_lo = fmaxf(m_lo[lm], mx_lo);
""")
_SY623=((r"""float mn_hi = m_hi[lm];
bool grow = mn_lo > m_lo[lm];
if constexpr (LMAX > 1) {
float mx_hi = fmaxf(fmaxf(s_acc[lm][0][2], s_acc[lm][0][3]), fmaxf(s_acc[lm][1][2], s_acc[lm][1][3]));
mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
if (ATTN_FP8_QK) mx_hi *= sfold;
mn_hi = fmaxf(m_hi[lm], mx_hi);
grow |= mn_hi > m_hi[lm];
}
"""+_SY587+r"""float sc_hi = 1.f;
if constexpr (LMAX > 1) { sc_hi = ex2(m_hi[lm] - mn_hi); l_hi[lm] *= sc_hi; m_hi[lm] = mn_hi; }
"""+_SY373+r"""if constexpr (LMAX > 1) { o_acc[lm][n][2] *= sc_hi; o_acc[lm][n][3] *= sc_hi; }
"""+_SX581+r"""pr[n][0""")+_SX71+_SY443+_SX71+_SX425+r"""if constexpr (LMAX > 1) {
const float off_hi = (m_hi[lm] == -INFINITY) ? 0.f : (m_hi[lm] - P_OFFSET);
"""+_SX0+r"""n = 0; n < 2; ++n) {
pr[n][2"""+_SX71+r"""2], sfold, -off_hi) : s_acc[lm][n][2] - off_hi);
pr[n][3"""+_SX71+r"""3], sfold, -off_hi) : s_acc[lm][n][3] - off_hi);
}
l_hi[lm] += pr[0][2] + pr[0][3] + pr[1][2] + pr[1][3];
}
"""+_SY572+r"""uint2 v[4]"""+_SY10+_SB418+_SX12+_SY628+r"""}
}
if (mask) {"""+_SX12+_SB589+_SX12+_SB417+_SX12+_SX417)
_SB623=_SY621+_SY580
_SP7=r"""k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"""
_SX60=_SX91+r""", "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])"""
_SB32=r""";cfg.stream=st;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=dl_bg_pdl;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,"""
_SP624=_SY0+r"""plan_sched(Sched& S, const Args& args, int M, int warp, int lane) {
  const int chunk = args.plan_chunk;
  const int c = S.cnt[lane];
  const uint32_t numer = (uint32_t)(c + chunk - 1);
  const uint32_t quot = __umulhi(numer,args.plan_chunk_inv);
  const int nch = quot + (numer - quot * (uint32_t)chunk >= (uint32_t)chunk);
  const int incl_c = __reduce_add_sync(0xffffffffu, c);
  const int incl_n = __reduce_add_sync(0xffffffffu, nch);
  const bool longest = ((args.mode >> 3) & 1) != 0;
  for (int expert = warp; expert < NLOCAL; expert += NWARP) {
    const int ce = __shfl_sync(0xffffffffu, c, expert);
    const int ne = __shfl_sync(0xffffffffu, nch, expert);
    const int off = __reduce_add_sync(0xffffffffu, lane < expert ? c : 0);
    const bool before = longest ? (c > ce || (c == ce && lane < expert)) : lane < expert;
    const int pre_n = __reduce_add_sync(0xffffffffu, before ? nch : 0);
    if (lane == 0) { S.off[expert] = off; S.pn[expert] = pre_n; }
    for (int q = pre_n + lane; q < pre_n + ne && q < MAX_SLOTS; q += 32)
      S.se[q] = (uint8_t)expert;
  }
  if (warp == 0 && lane == 0) {
    S.off[32] = incl_c; S.pn[32] = incl_n;
    const int nsl = incl_n, G = args.grid;
    S.nsl = nsl; S.chunk = chunk;
    int lg = KCH == 16 ? 4 : 5;
    if (nsl <= PART_SLOTS) {
      if (MOE_WIDE) while (lg > 2 && (long long)nsl * EXPERT_ITEMS < (long long)6 * G * (1 << lg)) --lg;
      if (args.plan_forced_log >= 0) lg = args.plan_forced_log;
    }
    const int rg=args.plan_geometry[lg][0];
    const int rgt=nsl <= PART_SLOTS ? args.plan_geometry[lg][1] : rg;
    const int wave_slots=args.plan_geometry[lg][5];
    S.ntail=nsl ? min(nsl,max(1,wave_slots)) : 0;
    S.rg=rg; S.ra=args.plan_geometry[lg][2]; S.rb=args.plan_geometry[lg][3];
    S.rgt=rgt; S.rbt=nsl <= PART_SLOTS ? args.plan_geometry[lg][4] : S.rb;
    S."""
_SP100=r""" % (PH ? STRIPS_B : STRIPS_A);
const int e = t_slot_e[sl];
const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
"""+_SX0+r"""h = 0; h < 4; ++h) {
const uint8_t* ph = p + (h / 2) * ITEM_BYTES;
code0[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192);
code1[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192 + 512);
scales[h] = tiny_ldg4(ph + o.scale + (h % 2) * 1024);
}
}
"""
_SP301=((r"""__ldg(args.topk_ids + lane + 32), start);
"""+_SX404+r"""const uint32_t census1 = __match_any_sync(0xffffffffu, l1);
"""+_SB587+r"""const int c0 = t_cnt[lane];
__syncwarp();
if (l1 != 255 && lane == __ffs(census1) - 1) t_cnt[l1] += __popc(census1);
__syncwarp();
const int c = t_cnt[lane];
int incl = c""")+_SP242+_SB427+r"""const uint32_t same1 = census1;
const int rank1 = __popc(same1 & ((1u << lane) - 1u));
const int base1 = __shfl_sync(0xffffffffu, off, l1 & 31) + __shfl_sync(0xffffffffu, c0, l1 & 31);
if (lane + 32 < R) {
if (l1 != 255) {
t_route_tok[base1 + rank1] = (int16_t)((lane + 32) / TOPK);
t_tok_route[lane + 32] = (int16_t)(base1 + rank1);
} else {
t_tok_route[lane + 32] = -1;
}
}
}
""")
_SB590=_SY237+_SX427+_SB4+r"""gt * args.gs13[e])); up"""+_SB4+_SY437+_SX19+_SX238+_SB430+_SB4+_SX419
_SY37=r""": "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), """
_SY162=_SX576+r"""}
"""
_SX301=((_SX0+r"""e = 0; e < 2; ++e) {
const int jp = 8 * n + 2 * t + e;
if (!(jp < L && jp <= j_lo)) s_acc[lm][n][e] = -INFINITY;
if (!(jp < L && jp <= j_hi)) s_acc[lm][n][2 + e] = -INFINITY;
}
}
}
uint32_t vb[8][2];
{
uint4 va = make_uint4(0u, 0u, 0u, 0u), vbb = va;
const int ka = 2 * t, kbk = 2 * t + 1;
if (ka < L) va = *"""+_SX1+r"""vn_s + (hp * LMAX + ka) * 64 + 8 * g);
if (kbk < L) vbb = *"""+_SX1+r"""vn_s + (hp * LMAX + kbk) * 64 + 8 * g);
const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&va);
const uint32_t* b32 = reinterpret_cast<const uint32_t*>(&vbb);
"""+_SX0+r"""n = 0; n < 8; ++n) {
const uint32_t sel = (n & 1) ? 0x7632u : 0x5410u;
vb[n][0] = prmt(a32[n >> 1], b32[n >> 1], sel);
vb[n][1] = 0u;
}
}
softmax_pv(s_acc, vb);
}""")+_SX12+r"""
l_lo[lm] += __shfl_xor_sync(0xffffffffu, l_lo[lm], 1);
l_lo[lm] += __shfl_xor_sync(0xffffffffu, l_lo[lm], 2);
l_hi[lm] += __shfl_xor_sync(0xffffffffu, l_hi[lm], 1);
l_hi[lm] += __shfl_xor_sync(0xffffffffu, l_hi[lm], 2);
}
""")
_SP591=r""";" ::: "memory");
if (ks == 0) {"""+_SX12+_SY589
_SX591=((r""";" ::: "memory");
"""+_SX390)+_SX12+_SP590+r"""asm volatile("bar.sync 14,""")
_SB37=((r""", """+_SY24+r""",
""")+_SY137+r"""C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_""")
_SB162=r"""_m218::P p{};p.qkv=(const __nv_bfloat16*)qkv.data_ptr();p.seq=seq.data_ptr<int>();p.loc=loc.data_ptr<int64_t>();p.pt=pt.data_ptr<int>();p.kc=(uint8_t*)kc.data_ptr();p.vc=(uint8_t*)vc.data_ptr();p.ks=ks.data_ptr<float>();p.vs=vs.data_ptr<float>();p.out=(__nv_bfloat16*)out.data_ptr();p.ts=(unsigned long long*)ts.data_ptr();p.L="""
_SX48=r""">(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n"""
_SY75=r"""
if constexpr(ROUTER)static_cast<float*>(p.y)[size_t(oi/ROW)*p.N+g*ROW+oi%ROW]=v;else static_cast<__nv_bfloat16*>(p.y)[size_t(oi/ROW)*p.N+g*ROW+oi%ROW]=__float2bfloat16(v);"""
_SY632=r"""for (int i = warp; i < rows_per; i += 8"""+_SB300+r"""8]);
} else {
"""
_SB59=r"""_run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int,int,int);
"""
_SP60=r"""])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> """+_SY0+r"""wg_mma<"""
_SY591=((r"""
}
"""+_SP588)+_SY18+r"""kraw);
const __nv_bfloat16* vb16"""+_SY18+r"""vraw);"""+_SY14+_SY432+_SY14+_SX424+_SY14+r"""x[i] *= inv;
""")
_SB591=_SX162+r"""const int kb=kb0+ng+(it+d)*NG;
const unsigned base=0;
auto consume=[&]<int J>() {
unsigned a[4];decode4<J>(a,z[d],p,tile0+ng+(it+d)*NG,t,base);
"""+_SB572
_SB632=_SB580
_SX99=r""", p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11"""
_SY301=r"""if constexpr(C>1 && RED!=2){if(ti==0 && (RED==1||sp==0)){unsigned b=smem(&rxbar);"""+_SX11+r"""1;"::"r"(b):"memory");"""+_SP17+r"""":::"memory");"""+_SY13+r"""[%0],%1;"::"r"(b),"r"((RED==0?M"""
_SP163=r""", "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])"""
_SP592=(r"""+w)*68;float weight=src[1]>0?ex2(src[0]-m):0;a+=src[4+2*lane]*weight;bb+=src[5+2*lane]*weight;ds+=src[1]*weight;}
a*=vs/ds;bb*=vs/ds;float ss=a*a+bb*bb;
"""+_SY133+(r"""float norm=rsqrtf(ss/64+1e-5f);const auto* gate=(const __nv_bfloat16*)&gatepair;
int qh=h*8+w*C+split;
p.out[(size_t)b*p.HQ*64+qh*64+2*lane]="""+_SB5+r"""a*norm*sigmoidf_("""+_SB1+r"""gate[0])));
p.out[(size_t)b*p.HQ*64+qh*64+2*lane+1]="""+_SB5+r"""bb*norm*sigmoidf_("""+_SB1+r"""gate[1])));
}
stamp(9);
#endif
stamp(6);
}
}
"""))
_SB301=r"""_m218::SMEM_BYTES;cfg.stream=at::cuda::getCurrentCUDAStream().stream();cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=dl_at_pdl2;C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,"""
_SY48=r""",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"""
_SX592=r"""
"""+_SX588+_SY404+r"""c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
"""
_SY99=r"""for(int i=ti;i<p.M*16;i+=NT) {
int src=(i/16)*20+i%16;float v=red[src];
"""+_SP0+r"""q=1;q<NG;q++)v+=red[q*MT*20+src];
if(SPLIT==1)static_cast<"""
_SY592=_SX628+_SP222+_SB36+_SX145+_SB440+r"""> void launch(P p,cudaStream_t st) {
int kc=p.K/p.S,bytes=NG*MT*20*4;
if(p.S==1) {
C10_CUDA_CHECK(cudaFuncSetAttribute(kernel<MT,NG,D,true>,"""+_SY1+r"""bytes));
"""
_SP302=r""" * k;
if (i < rows_per) {
const int R = rank + C * i;
"""+_SY403+r"""if (j < L)
gate_r[k] = *reinterpret_cast<const uint32_t*>(p.qkv + ((int64_t)b * L + j) * p.row_stride + gate_off
+ (qh_base + hp_r * 8 + gh) * 64 + 2 * lane);
}
}
"""
_SP633=_SP622+r"""}
"""
_SX633=_SY304+r"""}
"""
_SB592=r"""constexpr int NT=32*NG;
const int SPLIT=ONE?1:p.S;
"""+_SY44+r"""mem[];
__shared__ unsigned last;
"""+_SX231+_SY140+_SY423
_SX302=r""" * 128], sq[128];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int M = args.M, R = M * TOPK;
"""+_SY389+r"""int l = 255"""
_SX163=r""") {
"""+_SY390+r""": args.x + (size_t)t_route_tok[route0 + t] * H;
"""+_SY588
_SP593=_SB237+r"""4"""+_SY139+_SB422+_SY242+r"""if (r + 1 < end) {
const int next = r + 1;
const int sl = next / (PH ? STRIPS_B : STRIPS_A);
const int st = next"""
_SY633=_SP575+_SY388
_SY163=r"""
"""+_SB404+r"""const int e = t_slot_e[sl], n = t_cnt[e], route0 = t_off[e];
if ("""
_SX593=((r"""__syncthreads();
"""+_SB296)+_SB91+_SB428)
_SY593=r""")*64+h*64+c*16;
"""+_SX430+r"""const uint4 vr[2]={*"""+_SX1+r"""vi),*"""+_SX1+r"""vi+8)};
const __nv_bfloat16* k"""+_SX18+r"""kr);
const __nv_bfloat16* v"""+_SX18+r"""vr);
const int64_t off=loc[tok]*int64_t("""
_SY302=r"""__shared__ int route[TOPK];
__shared__ float coef[TOPK];
const int tid = threadIdx.x, tok = blockIdx.x / 4, q = blockIdx.x % 4;
const float gate = tid < TOPK ? args.topk_w[tok * TOPK + tid] : 0.f;
"""
_SB302=r"""1;p.HQ=HQ;p.HK=HK;p.PS=PS;p.MP=pt.size(1);p.STR=qkv.size(-1);p.WIN=WIN;p.C=C;p.qscale=qscale;p.sm=sm;p.theta=theta;for(int i=0;i<32;++i)p.inv[i]=inv.data_ptr<float>()[i];
int grid=seq.numel()*"""
_SP303=r"""
"""+_SB588
_SB593=r"""const __nv_bfloat16* q"""+_SX18+r"""qr);
float x[16], ss=0;
"""+_SP0+r"""d=0; d<16"""+_SY430+r""" ss+="""+_SP1+r"""ss,2);
"""+_SX143+r"""for(int d=0;d<16;++d) x[d]*=norm;
if("""
_SB163=r"""]), "l"(bb[0]), "l"(bb[1]));
}
template<int TRANS> """+_SY0+r"""mma4_rs(float (&d)[32], const uint32_t (&a)["""
_SP594=r""")"""+_SX19+_SY57+r""") * I + col"""+_SX19+r"""#endif
}
if (tok + 1 < n) {
const float gt"""+_SB4+r"""acc[nt][1] * gsv)), up"""+_SB4+r"""acc[nt][3] * gsv));
#if MOE_WG
"""
_SX594=r""";
"""+_SP0+r"""ks=0;ks<2;++ks) {
"""+_SP0+r"""h=0;h<2;++h) {
const int d=32*ks+16*h+4*t;
qf[4*ks+2*h]=*reinterpret_cast<const uint32_t*>(qb+rl*64+(((d>>4)^((rl>>1)&3))<<4)+(d&15));
qf[4*ks+2*h+1]=*reinterpret_cast<const uint32_t*>(qb+rh*64+(((d>>4)^((rh>>1)&3))<<4)+(d&15));
}
}
}
auto score=[&](float (&s)["""
_SY594=_SB89+_SB443+r""",c,h;};
"""+_SY143+r"""int kb,int tid) {
const uint4* q=p.w+size_t(kb)*512"""+_SP249+r"""z.h=ld4(q+384);return z;
}
"""
_SB594=r"""unsigned a[4][4];decode(a,z[d],p,tile0+ng+(it+d)*NG,t);
if(it==0&&d==0)if constexpr(!ONE)stamp(p,3);
mma(acc[0],a[0],xv[d][0].x,xv[d][0].y);
mma(acc[0],a[1],xv[d][0].z,xv[d][0].w);
mma(acc[0],a[2],xv[d][1].x,xv[d][1].y);
mma(acc[0],a[3],xv[d][1].z,xv[d][1].w);
}
"""+_SP0+r"""d=0;d<D;d++)if(it+d+D<steps)"""
_SP595=_SX55+r"""
"""+_SY90+_SB242+r"""*2,S,2"""
_SP164=r"""]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23"""
_SX595=(r""";++n) {
"""+_SP297+(r"""}
float xl=-INFINITY,xh=-INFINITY;
"""+_SP0+r"""n=0;n<"""))
_SY595=r""";cfg.stream=st;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=dl_bfm_pdl;
return (int)cudaLaunchKernelEx(&cfg,fn,p);}
extern "C" int bfm_init_"""
_SB99=r""",0,2,0,0,0>;cudaFuncAttributes a{};cudaError_t e=cudaFuncGetAttributes(&a,fn);if(e)return e;*regs=a.numRegs;
e=cudaFuncSetAttribute(fn,"""+_SY24+r""","""
_SB595=r"""template<int J> """+_SY0+r"""decode4(unsigned (&a)[4],Packet z,P p,int kb,int tid,unsigned base) {
uint4 v;
if constexpr(J==0)v=z.a;
if constexpr(J==1)v=z.b;
if constexpr(J==2)v=z.c;
if constexpr(J==3)v=z.h;
a[0]=v.x;a[1]=v.y;a[2]=v.z;a[3]=v.w;"""
_SP596=r"""), a);
"""+_SY581+r"""b[0][0] = bq[2]; b[0][1] = bq[3];
"""+_SB373
_SX164=r"""0;
"""+_SP374+r"""const uint32_t bars="""
_SX596=_SB581+r"""for(int st=0;st<"""
_SY596=r"""}
}
}
asm volatile("barrier.cluster.arrive.aligned;barrier.cluster.wait.aligned;":::"memory");
}else
#endif
{for(int oi=ti;oi<M*ROW;oi+=NT){int src=(oi/ROW)*RSTR+(oi%ROW)*(KG+1);float v=red[src];
"""+_SP0+r"""q=1;q<KG;q++)v+=red[src+q];"""
_SB596=((r""")*64+16*(lane%4);
xv[d][tok][0]=__ldg("""+_SX1+r"""xx));
xv[d][tok][1]=__ldg("""+_SX1+r"""xx+8));
""")+_SP390+(r"""};
"""+_SP0+r"""d=0;d<D;d++) if(d<steps)"""))
_SP597=r""";++st) {
"""+_SX374
_SX303=r"""k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23"""
_SX597=r"""if (rope && tid < 32 * LMAX) {
const int j = tid >> 5, i = tid & 31;
if (j < L) {
const float a = (float)(seq + j) * p.inv_freq[i];
float s, c;
sincosf(a, &s, &c);
ang_s[j * 32 + i] = make_float2(c, s);
}
}
if (tid < 8) {
int thr = 0;
"""
_SY597=r""");
const __nv_bfloat162 s2 = *"""+_SY21+r"""&spair);
const __nv_bfloat162 sg = __low2bfloat162(s2), sg8 = __high2bfloat162(s2);
__nv_bfloat162 r0 = __hmul2(*"""+_SY21+r"""&a0), sg);
"""
_SB597=_SY0+r"""wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
"""+_SY0+r"""wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int """
_SY164=r"""][1]=make_uint4(0,0,0,0);
"""+_SP405+r"""bx["""
_SP598=r"""a[4][0]), "r"(a[4][1]), "r"(a[4][2]), "r"(a[4][3]), "r"(a[5][0]), "r"(a[5][1]), "r"(a[5][2]), "r"(a[5][3]), "r"(a[6][0]), "r"(a[6][1]), "r"(a[6][2]), "r"(a[6][3]), "r"(a[7][0]), "r"(a[7][1]), "r"(a[7][2]), "r"(a[7][3]), """
_SX598=r""";
}
"""+_SY7+r"""prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
"""+_SB0
_SY598=r""", "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])"""
_SB598=r"""
asm volatile("{\n .reg .pred p;\n LAB_WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1,%2;\n @!p bra LAB_WAIT_%=;\n}\n"
:: "r"(a),"r"(phase),"r"(0x989680u) : "memory");
"""
_SP599=r""") void kernel(P p){ DL_BFM_ENTRY();
"""+_SX227
_SX599=r"""cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=sh;cfg.stream=at::cuda::getCurrentCUDAStream().stream();
cudaLaunchAttribute attr["""
_SY599=r"""const int rows_per = ROWS / C;
constexpr int GROWS = ROWS / 8;
"""+_SP589+r"""const int i = warp + 8"""
_SB599=r"""
}
}
}
}
if (tail) pdl_wait();
"""+_SY374+r"""for (int t = 0; t < MT; ++t) {
"""
_SX249="""void launch(torch::Tensor x,torch::Tensor w,torch::Tensor y,unsigned long long* st,int pdl){
using Q=Shape<BN,S,ST,MODE>;
static_assert(Q::SMEM<=232448 && (Q::IB || Q::RING>=BM*BN*4) && Q::RING>=S*Q::SL);
TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&y.is_cuda()&&x.is_contiguous()&&w.is_contiguous()&&y.is_contiguous());
TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&w.scalar_type()==torch::kBFloat16&&y.scalar_type()==torch::kBFloat16);
TORCH_CHECK(x.size(1)==w.size(1)&&w.size(0)%4==0&&x.size(1)%(KT*S)==0&&x.size(0)<=BM);
P p{y.data_ptr(),(int)x.size(0),(int)w.size(0),(int)x.size(1),st};
TORCH_CHECK(y.numel()==int64_t(p.m)*p.n);
if constexpr(Q::IBR){int steps=p.k/KT/S;for(int j=0;j<Q::NIB;j++)TORCH_CHECK((steps-1-j)%ST>=2&&steps>ST,"q128t ibr: inbox slot not released in the loop");}
"""
_SY446='if(page==1 && hkv==2 && hq==16)entry=(!std::getenv("VKB_EVF") || std::atoi(std::getenv("VKB_EVF")))?(seq.numel()<=16?reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,true,false>):reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,true,true>)):reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,false,false>);'
_SY249="""incl,d);if(lane>=d)incl+=v;}
    const int T=__shfl_sync(0xffffffff,incl,31);
    const int G=min(int(gridDim.x),T);
    const int U=incl-wv+((lane<units && w>0)?KB_BWU:0);   
    const float reciprocalT=__frcp_rn(__int2float_rn(T));
    auto cof=[&](long long g){return kb_div_exact((static_cast<unsigned long long>(g)+1)*G-1,unsigned(T),G,reciprocalT);};   
    int nsp=0,cf=0;
    if(lane<units){cf=cof(U);nsp=cof(U+w-1)-cf+1;}
    int sinc=nsp;
#pragma unroll
    """
_SB249="""ByVersion("cuTensorMapEncodeTiled",reinterpret_cast<void**>(&encode),12000,cudaEnableDefault,&q));
TORCH_CHECK(encode&&q==cudaDriverEntryPointSuccess,"tensor map encoder unavailable");
}
CUtensorMap out;
cuuint64_t dims[2]={(cuuint64_t)x.size(1),(cuuint64_t)x.size(0)},strides[1]={(cuuint64_t)x.stride(0)*2};
cuuint32_t box[2]={KT,(cuuint32_t)rows},estr[2]={1,1};
auto r=encode(&out,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,x.data_ptr(),dims,strides,box,estr,
"""
_SP250="""incl,d);if(lane>=d)incl+=v;}
  const int T=__shfl_sync(0xffffffff,incl,31);
  const int G=min(kbgrid,T);
  const int U=incl-wv+((lane<units && w>0)?KB_BWU:0);
  const float reciprocalT=__frcp_rn(__int2float_rn(T));
auto cof=[&](long long g){return kb_div_exact((static_cast<unsigned long long>(g)+1)*G-1,unsigned(T),G,reciprocalT);};
int nsp_=0,cf=0;
if(lane<units){cf=cof(U);nsp_=cof(U+w-1)-cf+1;}
int sinc=nsp_;
#pragma unroll
"""
_SX250="""if(lg==0 && (int64_t(b)*p.max_pages&3)==0) {
const int start=k0+t0*64;
const int count=max(0,min(min(STAGES*TILE,my_tiles*64),k1-start));
for(int i=ptid*4;i<STAGES*TILE;i+=PRODUCERS*4) {
const int bytes=max(0,min(4,count-i))*4;
const int safe_pos=bytes ? start+i : 0;
asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"
::"r"(smem_u32(pt_s+i)),"l"(pt_b+safe_pos),"r"(bytes):"memory");
}
} else {
"""
_SX629="""const int k0 = window_length ? max(0, seq-window_length+1) : 0;
const int ntiles = (seq-k0+95) / 96;
const int t0 = split_point(ntiles, split);
const int t1 = split_point(ntiles, (split+1));
const bool owns_index = tid < RAW_STAGES*96;
const int entry_pos = (t0+tid/96)*96+tid%96;
const bool valid_entry = owns_index && entry_pos < p.max_pages;
const int* entry_src = pt+int64_t(b)*p.max_pages+(valid_entry ? entry_pos : 0);
const uint32_t entry_dst = smem_u32(sm+IDX_OFF+tid*4);
asm volatile("{.reg .pred cp,z; setp.ne.u32 cp,%2,0; setp.ne.u32 z,%3,0; "
"@cp cp.async.ca.shared.global [%0],[%1],4; "
"@z st.shared.u32 [%0],0;}"
:: "r"(entry_dst), "l"(entry_src), "r"(int(valid_entry)), "r"(int(owns_index && !valid_entry)) : "memory");
asm volatile("cp.async.commit_group;" ::: "memory");
"""
_SP146="""z = 0; z < 2; ++z) {
const int k = 32*z+4*t;
const uint32_t b0 = *reinterpret_cast<const uint32_t*>(pp+vg8(g,k));
const uint32_t b1 = *reinterpret_cast<const uint32_t*>(pp+vg8(g,k+16));
mma8(out,all_a[j][z][0],all_a[j][z][1],all_a[j][z][2],all_a[j][z][3],b0,b1);
}
}
"""
_SX146='const float y00 = acc[nt][0] * (gsv * f0), y01 = acc[nt][1] * (gsv * f0), y10 = acc[nt][2] * (gsv * f1), y11 = acc[nt][3] * (gsv * f1);'
_SY146='for(int i=tid;i<L::N;i+=128){int pos=k0+t0+i;idx[i]=i<count&&pos<seq?p.pt[(size_t)b*p.MP+pos/p.PS]*p.PS+pos%p.PS:0;}\n'
_SY250="""float inv_early;
asm volatile("shfl.sync.idx.b32 %0,%1,%2,31,-1;"
: "=f"(inv_early) : "f"(p.inv_freq[lane]), "r"(lane) : "memory");
int rows[K/32];
const int seq = p.cache_seqlens[b]-1, hi = seq+1, lo = max(0,hi-p.window);
const int k0 = max(lo,hi-(C-rank)*K), k1 = max(k0,hi-(C-rank-1)*K), n = k1-k0;
const float ks = *p.k_scale, vs = *p.v_scale, sc = p.qk_scale*ks*LOG2E;
"""
_SB250="""vb[2*d+1])/vs);
}
const uint32_t k=uint32_t(kk[0])|(uint32_t(kk[1])<<16),v=uint32_t(vv[0])|(uint32_t(vv[1])<<16);
const int dim=c*4;
*reinterpret_cast<uint32_t*>(sm+OWN_OFF+j*64+((dim/16)^((j>>1)&3))*16+dim%16)=k;
{uint32_t lo,hi;cvt4_e4m3_f16(v,lo,hi);
*reinterpret_cast<uint2*>(sm+OWN_OFF+1024+(j*64+(((dim>>3)^(j&7))<<3)+(dim&7))*2)=make_uint2(lo,hi);}
"""
_SP251='          if(VERIFY_TIMELINE && p.tl && lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tl)+int64_t(blockIdx.x)*12300+13,1ull);\n'
_SX251='          if(VERIFY_TIMELINE && p.tl && lane==0)atomicAdd(reinterpret_cast<unsigned long long*>(p.tl)+int64_t(blockIdx.x)*12300+13,1ull);'
_SB446="""auto rr = [&](int cnt) {
if (args.mode & 1) run_range<0>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else if (NT == 1) run_range<1>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else if (NT == 2) run_range<2>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
#if MOE_S2
else if (NT == 3) run_range<2>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
#else
else if (NT == 3) run_range<3>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
#endif
#if MOE_WIDE
"""
_SY251='st=0;st<6;++st){l[st]=vs_hadd2(pp[st][0],pp[st][2]);h[st]=vs_hadd2(pp[st][1],pp[st][3]);}\nconst uint32_t lq=vs_hadd2(vs_hadd2(vs_hadd2(l[0],l[1]),vs_hadd2(l[2],l[3])),vs_hadd2(l[4],l[5]));\nconst uint32_t hq=vs_hadd2(vs_hadd2(vs_hadd2(h[0],h[1]),vs_hadd2(h[2],h[3])),vs_hadd2(h[4],h[5]));\nconst float2 fl'
_SP447="""else if (NT == 5) run_range<5>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else if (NT == 6) run_range<6>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else if (NT == 7) run_range<7>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
else run_range<8>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
#elif MOE_S2
else run_range<2>(cnt, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
#else
"""
_SB251='if (p.pf_zero != nullptr && blockIdx.x == 0) for (int z = tid; z < p.pf_nzero; z += (int)blockDim.x) p.pf_zero[z] = 0.f;\n'
_SY629='indices[i] = (j<past_tiles && pos<seq) ? pt[int64_t(b)*p.max_pages + (page_log>=0 ? pos>>page_log : pos/page_size)] : 0;\n'
_SB146='wgx_mk((uint32_t)d0+((((ig*4+GK*g+q)/4)*(NT*8*128)+((ig*4+GK*g+q)%4)*32)>>4),um_hi));\n'
_SP252="""sm+ANG_OFF);
int* indices=reinterpret_cast<int*>(sm+IDX_OFF);
const uint32_t bars=smem_u32(sm+BAR_OFF);
auto RF=[&](int s){return bars+s*8;};
auto RE=[&](int s){return bars+32+s*8;};
auto VF=[&](int s){return bars+64+s*8;};
auto VE=[&](int s){return bars+96+s*8;};
if(tid==0){
"""
_SP147='q=0;q<GK;++q) dequant8(word_of(cw,GK*g+q),word_of(pp,GK*g+q),A[(ig*(4/GK)+g)&1][q]);\n'
_SX252='red_release_add((kind == TJ_PART ? args.part_cnt : kind == TJ_DONEA ? args.doneA : args.doneB) + idx, job & 255);\n'
_SP72='{ den0 += red[32+8*i+col]; den1 += red[32+8*i+col+1]; }\n'
_SY19='++z)asm volatile("" : "+f"(o[z]) :: "memory");'
_SY252='asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(smem_u32(cnt)) : "memory");\n'
_SB252='const uint8_t* ws0 = args.bank + ((size_t)w0.e * EXPERT_ITEMS + (size_t)d0.rt * KCH + d0.kc) * ITEM_BYTES;\n'
_SX147='*reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(ns)+j*64+c*16+2*d)=k8;\n'
_SB93='if (tid == 0) { *work = 0; *xn_ready = 0; *args.ticket = 0; }\n'
_SP253='for (int j = 0; j < NK; ++j) vd_qk(scores[j],vg_desc8(smem_u32(mem+j*4096)),vg_desc8(smem_u32(sq)));\n'
_SP94='for (int i = tid; i < R; i += THREADS) args.sumsq[i] = 0.f;\n'
_SX253='const uint2 kr=*reinterpret_cast<const uint2*>(ki),vr=*reinterpret_cast<const uint2*>(ki+p.hkv*64);\n'
_SB629='if(tid<2*(RAW_STAGES+HALF_STAGES))mb_init(bars+tid*8,(tid<RAW_STAGES || (tid>=2*RAW_STAGES && tid<2*RAW_STAGES+HALF_STAGES))?128:(tid<2*RAW_STAGES?256:128));\n'
_SY253='      if(VERIFY_TIMELINE && p.tl && tid==256 && si<2)p.tl[int64_t(blockIdx.x)*12300+16+si]=count;\n'
_SX447="""const float a = ex2(scores[j][0]-m0+8), b1 = ex2(scores[j][1]-m1+8);
const float c = ex2(scores[j][2]-m0+8), d = ex2(scores[j][3]-m1+8);
auto* ps = mem+j*512;
const int kp = (r0&~15) | ((r0&6)<<1) | ((r0&8)>>2) | (r0&1);
const uint16_t p0 = f2_to_e4m3x2(a,b1), p1 = f2_to_e4m3x2(c,d);
ps[vg8(col,kp)] = uint8_t(p0); ps[vg8(col+1,kp)] = uint8_t(p0>>8);
ps[vg8(col,kp+2)] = uint8_t(p1); ps[vg8(col+1,kp+2)] = uint8_t(p1>>8);
den0 += a+c; den1 += b1+d;
}
"""
_SY147='k = 0; k < 4; ++k) asm volatile("" : "+r"(all_a[j][z][k]) :: "memory");\n'
_SB147='b32 [%0],%1,[%2];" :: "r"(dst+16+2*dim), "r"(xy), "r"(rmb) : "memory");\n'
_SB253='f2x_div(float a,float b){float r;asm("div.full.f32 %0,%1,%2;":"=f"(r):"f"(a),"f"(b));return r;}\n'
_SP630='const int vsm = (!std::getenv("OS2_VS_MODE") || std::atoi(std::getenv("OS2_VS_MODE"))) ? 1 : 0;\n'
_SY447='  if(lane/4<p.M){const __nv_bfloat16* xx=p.x+size_t(lane/4)*p.K+(kb0+ng+it*NG)*64+16*(lane%4);xv[d][0]=mg134_current(xx);xv[d][1]=mg134_current(xx+8);}\n'
_SB447='  if(lane/4<p.M){const __nv_bfloat16* xx=p.x+size_t(lane/4)*p.K+(kb0+ng+d*NG)*64+16*(lane%4);xv[d][0]=mg134_current(xx);xv[d][1]=mg134_current(xx+8);}\n'
_SP448="""i = 0; i < C; ++i) {
lm[i] = *reinterpret_cast<const float*>(inbox+i*144);
const float2 xy = __half22float2(*reinterpret_cast<const __half2*>(inbox+i*144+16+lane*4));
ax[i] = xy.x; ay[i] = xy.y; mx = fmaxf(mx,lm[i]);
}
float own_f = 0.f;
if constexpr (C == 16) {
const float own_lm = lane < C ? *reinterpret_cast<const float*>(inbox+lane*144) : NEG_BIG;
own_f = lane < C ? ex2(own_lm-mx) : 0.f;
}
float x = 0.f, y = 0.f, den = 0.f;
"""
_SP254='  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,int(dev)));\n'
_SX448="""q = 0; q < 2; ++q) {
const auto* ptr = p.qkv+(size_t)b*stride+(h*8+w+4*q)*64+2*lane;
asm volatile("ld.global.cg.b32 %0,[%1];" : "=r"(qr[q]) : "l"(ptr) : "memory");
}
if (rank == C-1 && w == 0) {
const auto* ptr = p.qkv+(size_t)b*stride+(p.Hq+h)*64+2*lane;
asm volatile("ld.global.cg.b32 %0,[%1];" : "=r"(nkraw) : "l"(ptr) : "memory");
asm volatile("ld.global.cg.b32 %0,[%1];" : "=r"(nvraw) : "l"(ptr+p.Hkv*64) : "memory");
}
"""
_SX254='s=0;s<RING;++s){mb_init(RF(s),64);mb_init(RE(s),128);mb_init(VF(s),64);mb_init(VE(s),128);}\n'
_SP148='const uint32_t dst = mapa(smem_u32(inbox+rank*144),qh);\nconst uint32_t rmb = mapa(rxbar,qh);\nconst uint32_t xy = pack_h2(out[z]*inv,out[z+2]*inv);\n'
_SY254='               : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(rx^uint32_t(C<<4)) : "memory");\n'
_SB254='            const uint8_t* kbp=kc+x.pair*128+c*16; const uint8_t* vbp=vc+x.pair*128+c*16;\n'
_SX148='while (ld_acquire(args.doneB + slot) < DONE_B) { __nanosleep(64); }'
_SX94='while (ld_acquire(args.doneB + slot) < DONE_B) { __nanosleep(16); }'
_SP255='cp_async16_l2(smem_u32(sm+n*8192+4096+key*64+((col^((key>>1)&3))*16)),p.vc+off,valid,0);\n'
_SX255='const int index = pos < min(k1,seq) ? __ldg(p.page_table+(size_t)b*p.max_pages+pos) : 0;\n'
_SY148='if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);\n'
_SX630='asm volatile("cp.async.commit_group;" ::: "memory");\n'
_SY448='              const int64_t row=valid ? (p.page==1 ? int64_t(ent) : int64_t(ent)*p.page+(p.lg_page>=0 ? pos&(p.page-1) : pos%p.page)) : 0;\n'
_SB448="""const int tid=threadIdx.x,lane=tid&31,split=blockIdx.x%C;
float invl=0.f;if(tid<128)invl=p.inv[lane];
const int unit=blockIdx.x/C,b=unit/p.hkv,head=unit%p.hkv;
const int seq=p.seq[b],k0=max(0,seq-p.window+1);
const int ntiles=(seq-k0+63)/64,t0=ntiles*split/C,t1=ntiles*(split+1)/C;
const int past_tiles=t1-t0,HN=split==0,count=past_tiles;
const float ks=*p.ks;
uint8_t* qs=sm+Q_OFF;
float2* angles="""
_SP449='float ex,s;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(ex):"f"(-1.4426950408889634f*logit));asm("rcp.approx.ftz.f32 %0,%1;":"=f"(s):"f"(1.f+ex));'
_SX8='verifykb_m218::SMEM_BYTES));\n'
_SB148='f32 [%0],%1,[%2];" :: "r"(dst), "f"(lse), "r"(rmb) : "memory");\n'
_SY255='DL_LAYER_PDL_WAIT(); if(p.TRIG) DL_PDL_TRIGGER_ONLY();\nif(own){const auto* src=p.qkv+((size_t)b*8+nj)*p.STR+p.HQ*64+h*64+nc*4;\nkin=__ldcg((const uint2*)src);vin=__ldcg((const uint2*)(src+p.HK*64));\n}\n'
_SX449="""const int d = 32*z+4*t;
const uint8_t* a = mem+j*4096;
mma8(scores[j],
*reinterpret_cast<const uint32_t*>(a+vg8(r0,d)), *reinterpret_cast<const uint32_t*>(a+vg8(r1,d)),
*reinterpret_cast<const uint32_t*>(a+vg8(r0,d+16)), *reinterpret_cast<const uint32_t*>(a+vg8(r1,d+16)),
*reinterpret_cast<const uint32_t*>(sq+vg8(g,d)), *reinterpret_cast<const uint32_t*>(sq+vg8(g,d+16)));
}
}
#endif
"""
_SB255='        if(VERIFY_TIMELINE && p.tl && tid==256 && ktile_+j<256)p.tl[int64_t(blockIdx.x)*12300+32+ktile_+j]=attn_m218::globaltimer();\n'
_SP256='*reinterpret_cast<uint32_t*>(p.kc+dst)=k;*reinterpret_cast<uint32_t*>(p.vc+dst)=v;\n'
_SP149='int* fin_r = reinterpret_cast<int*>(smem);\n'
_SX256='cp_async16_l2(smem_u32(sm+n*8192+key*64+(col^((key>>1)&3))*16),p.kc+off,valid,0);\n'
_SY256='cfg.gridDim=dim3(((p.m+BM-1)/BM)*(((p.n+BN-1)/BN))*S);cfg.blockDim=dim3(THREADS);\n'
_SX149='q=0;q<GK;++q) wg_mma<NT*8>(&acc[0][0],A[(ig*(4/GK)+g)&1][q],\n'
_SB256='s[0].val.clusterDim.x=S;attrs[0].val.clusterDim.y=1;attrs[0].val.clusterDim.z=1;\n'
_SP257='  Shared& s=*reinterpret_cast<Shared*>(buf+((1024u-(smaddr(buf)&1023u))&1023u));\n'
_SY449='asm("prmt.b32 %0,%1,%2,0x6420;" : "=r"(w00) : "r"(r0),"r"(r1)); asm("prmt.b32 %0,%1,%2,0x7531;" : "=r"(w01) : "r"(r0),"r"(r1));\n'
_SB449='asm("prmt.b32 %0,%1,%2,0x6420;" : "=r"(w10) : "r"(r2),"r"(r3)); asm("prmt.b32 %0,%1,%2,0x7531;" : "=r"(w11) : "r"(r2),"r"(r3));\n'
_SP450='CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n'
_SX257='it=0;it<4;++it){\nconst int e=(tid-64)+64*it,key=e/4,col=e%4,pos=k0+(t0+n)*64+key;\nconst bool valid=n<past_tiles&&pos<seq;\nconst int ent=indices[n*64+key],row=ent*p.page+(pos&(p.page-1));\n'
_SX450='  if((f.pf&2)&&lane<11&&it+4<steps){const char* q=reinterpret_cast<const char*>(p.w+size_t(tile0+ng+(it+4)*NG)*352)+(g%4)*512;\n'
_SY450="""if constexpr (AB_MODE == 1) {
if (__builtin_expect(seq_real != seq, 0)) {
seq = seq_real; k1 = seq; nkeys = k1 - k0;
ntiles_all = (nkeys + TILE - 1) / TILE;
t0 = pow2_nc ? int((int64_t(ntiles_all)*ci)>>lg_nc) : int((int64_t(ntiles_all)*ci)/NC);
t1 = pow2_nc ? int((int64_t(ntiles_all)*(ci+1))>>lg_nc) : int((int64_t(ntiles_all)*(ci+1))/NC);
my_tiles = t1 - t0;
"""
_SY257='TORCH_CHECK(r==CUDA_SUCCESS,"tensor map encoding failed: ",int(r));return out;\n'
_SY94='__shared__ volatile int stage_code[MAX_STAGES];\n'
_SB257='for(int i=tid;i<6*64;i+=256){\nconst int j=i/64,pos=k0+(t0+j)*64+i%64;\nindices[i]=(j<count&&pos<seq)?p.pt[(size_t)b*p.max_pages+(pos>>p.lg_page)]:0;\n}\nfor(int i=tid;i<3072/16;i+=256)*'
_SB450='const float sq = (lane < TOPK && ((valid >> lane) & 1u)) ? __ldcg(args.sumsq + __popc(valid & ((1u << lane) - 1u))) : 0.f;\n'
_SP258='const int key = 32*i+tid/4, pos = k0+key;\nif (pos != seq || pos >= k1) {\nconst size_t src = (size_t)(uint32_t)rows[i]*p.Hkv*64+h*64+t*16;\nconst int nb = pos < min(k1,seq) ? 16 : 0;\n'
_SY149='if (0 && tid < L) thr = max(0, seq + tid - (0 - 1)) - k0;\n'
_SB149='if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);\n'
_SX258='const float2 a=angles[j*32+c*2+d];const float e=x[2*d]*norm,o=x[2*d+1]*norm;\n'
_SP451='      if(k<ntot){const Cur cu=cur_at(k);const UInfo x=uinfo(cu.s);pos=cu.t*128+i%128;b=x.b;valid=cu.t<x.ntl&&pos<x.seq;}\n'
_SX451='          const int64_t row=p.page==1 ? int64_t(ent) : int64_t(ent)*p.page+(p.lg_page>=0 ? pos&(p.page-1) : pos%p.page);\n'
_SY630="""auto selected_kernel = use_static ? (vsm ? verify_small_m218::kernel_static<true, true> : verify_small_m218::kernel_static<true, false>)
: verify_small_m218::kernel;
static bool configured[3]={false,false,false};
const int cfg_idx = use_static ? (vsm ? 2 : 1) : 0;
if(!configured[cfg_idx]) {
C10_CUDA_CHECK(cudaFuncSetAttribute(selected_kernel,"""
_SP150='if (lane == 0) red_release_add(args.doneB + id.slot, 1);\n'
_SY258='      for(int st=0;st<2;++st)asm volatile("" : "+l"(ds[st]) :: "memory");\n'
_SB258='      for(int n=0;n<4;++n) mx=fmaxf(mx,fmaxf(scores[n][0],scores[n][1]));\n'
_SY451='__global__ __launch_bounds__(512,1) void kernel(const __grid_constant__ Params p,bool reuse_meta) { DL_PDL_ENTRY();'
_SP259='          if(!__any_sync(0xffffffff,pl>KB_P8_THR || ph>KB_P8_THR))break;\n'
_SB451='if (diet_issue) tma_load_1d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, rsrc + sub * rstep, rbytes, full0 + 8 * s);'
_SP452='const float coef = (lane < TOPK && ((valid >> lane) & 1u)) ? gate * rsqrtf(sq * (1.f / H) + POST_NORM_EPS) : 0.f;\n'
_SX452="""1);
cudaLaunchConfig_t cfg{};
cfg.gridDim = dim3(C,p.B,p.Hkv); cfg.blockDim = dim3(128);
cfg.dynamicSmemBytes = smem; cfg.stream = stream;
cudaLaunchAttribute attrs[4]{};
attrs[0].id = cudaLaunchAttributeClusterDimension; attrs[0].val.clusterDim = {C,1,1};
attrs[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
"""
_SY452='      float sn,cs;asres_m218::asres_sincos(float(x.seq+(i>>5))*p.inv[i&31],&sn,&cs);angles[i]=make_float2(cs,sn);\n'
_SX259='reinterpret_cast<const uint8_t*>(ns)+key*64+cc*16):make_uint4(0,0,0,0);\n'
_SB452="""  const int pairs=p.hkv/2,units=p.units;
  const int it=blockIdx.x*8+warp;
  if(it>=units*128)return;
  const int u=it>>7,r=it&127;
  int sb=0,nsp=0;
  if constexpr(!REUSE_META) {
  int w=0;
  if(lane<units)w=(p.seq[lane/pairs]+127)/128+1;
  const int wv=(lane<units && w>0)?w+KB_BWU:0;
  int incl=wv;
#pragma unroll
  """
_SP453='const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0);\n'
_SX453='      int seq_b = (COND_MODE >= 1 || PREWAIT_MODE >= 1) ? (s.prefix[b+1] - s.prefix[b] - 1) : __ldg(a.lens+b);\n'
_SY453='asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\\n" :: "r"(bar), "r"(bytes) : "memory");\n'
_SY259='if (lane == 0) { __threadfence(); red_release_add(xn_ready, gdone); }\n'
_SB259='sb=__shfl_sync(0xffffffff,sbv,u);nsp=__shfl_sync(0xffffffff,nsp_,u);\n'
_SP260='const uint8_t l = local_of(__ldg(args.topk_ids + r) ^ alter, start);\n'
_SX260='k0 = max(lo,hi-(C-rank)*K); k1 = max(k0,hi-(C-rank-1)*K); n = k1-k0;\n'
_SB453="""constexpr int K = 2048/C, NK = K/64;
extern __shared__ __align__(1024) uint8_t mem[];
const int tid = threadIdx.x, w = tid/32, lane = tid&31, g = lane/4, t = lane&3;
const int rank = blockIdx.x, b = blockIdx.y, h = blockIdx.z;
const int stride = (2*p.Hq+2*p.Hkv)*64;
uint8_t* sq = mem+K*128;
float* red = """
_SP454='uint32_t A[2][GK][4];\nuint32_t pin_sb = pairsbase + (threadIdx.x >> 5) * 512; asm volatile("" : "+r"(pin_sb));   // (w9bk) PIN\nuint32_t pin_st = pin_sb + (threadIdx.x & 31) * 16; asm volatile("" : "+r"(pin_st));\nuint32_t pin_ld = pin_sb + ((threadIdx.x & 31) >> 2) * 64; asm volatile("" : "+r"(pin_ld));\n'
_SY260='if (lane == 0) nxt = claim0 ? (int)blockIdx.x : atomicAdd(work, 1);\n'
_SB260='const float lse = den > 0.f ? (z ? m1 : m0)+__log2f(den) : NEG_BIG;\n'
_SX454='if constexpr (H) { uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); '
_SY454='const int t1 = pow2_nc ? int((int64_t(ntiles_all)*(ci+1))>>lg_nc) : int((int64_t(ntiles_all)*(ci+1))/NC);\n'
_SP261='xv[d][0]=mg134_current(xx);xv[d][1]=mg134_current(xx+8);}\n'
_SB454='i=tid-128;i<256;i+=128){float sn,cs;asres_sincos((seq+i/32)*invl,&sn,&cs);angles[i]=make_float2(cs,sn);}}\n'
_SX150='vd_pv(out,all_a[j],vg_desc8(smem_u32(mem+j*512)));\n'
_SX261='const auto* ki=p.qkv+((size_t)b*8+j)*p.stride+p.hq*64+head*64+c*4;\n'
_SP455='            if(pf.t<px.ntl && pos<px.seq) attn_m218::cp_async4(smem_u32(dst),pt+int64_t(px.b)*p.max_pages+(p.lg_page>=0 ? pos>>p.lg_page : pos/p.page));'
_SY261='sm+RAW_BYTES+hsl*32768+h2*9216+8192+q*16)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);}'
_SB261='constexpr bool pdm_entry = STREAM_EARLY && PDM_XM == 2 && C == 8;\n'
_SB94='for (int r = tid; r < R; r += THREADS) {\n'
_SX455='const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;\n'
_SY455=' %2, %3, %4};\\n" :: "r"(dst + grp * 32 + 16), "r"(o[4]), "r"(o[5]), "r"(o[6]), "r"(o[7]) : "memory");\n'
_SP262='if(it>=ST)wait(empty+slot*8,((it/ST)-1)&1);\nuint32_t dst=sb+slot*Q::SLOT,bar=full+slot*8;\nexpect(bar,Q::SLOT);\ncopy(dst,&amap,(k0+it)*KT,tm*BM,bar);\n'
_SB455="""" ::: "memory");
    copy16(smaddr(s.q+t*16),a.proj+b*a.stride+t*8);
    if(end>length && t<32) copy16(smaddr(s.kv+t*8),a.proj+b*a.stride+1024+t*8);
    if(t<8) copy16(smaddr(s.invfreq+t*4),a.freq+t*4);
    if(t==8) copy4(s.scales,a.ks);
    if(t==9) copy4(s.scales+1,a.vs);
    if(t==16)"""
_SX262='      const uint32_t vb=smem_u32(sm+RAW_BYTES+hslot_*32768+hp*8192);   // AT164: FP8 V^T of this head'
_SY150='qkv+tok*p.stride+(p.hq+2*p.hkv)*64+h*64+2*lane);\n'
_SP456=' ++j) vd_qk(scores[j],vg_desc8(smem_u32(mem+j*4096)),vg_desc8(smem_u32(sq)));\n'
_SP95='            const int pos=pf.t*128+tid;\n'
_SX456='            const uint32_t kd=smem_u32(sm+slot*32768+(c>>2)*8192+key0*64+((c&3)^((key0>>1)&3))*16);\n'
_SY456='if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.%s, NCONS); }\n'
_SB456='  if(page==1 && hkv==2 && hq==16)entry=reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1>);'
_SP457='          const int ent=pt[int64_t(x.b)*p.max_pages+(p.lg_page>=0 ? pos>>p.lg_page : pos/p.page)];\n'
_SX72='for (int c = lane; c < ITEM_BYTES / 16; c += 32)'
_SB150='[%0],%1;" :: "r"(rxbar),"r"(bytes) : "memory");\n'
_SX457='void qkv128_run(torch::Tensor x,torch::Tensor w,torch::Tensor y,int64_t config){if(config==8)q128t::launch<80,4,8,8,false>(x,w,y,nullptr,dl_q128_pdl);else if(config==0)q128t::launch<80,4,8,0,false>(x,w,y,nullptr,dl_q128_pdl);else TORCH_CHECK(false,"qkv128_run: bad config");}'
_SY457='const int t0 = pow2_nc ? int((int64_t(ntiles_all)*ci)>>lg_nc) : int((int64_t(ntiles_all)*ci)/NC);\n'
_SY262='__global__ __launch_bounds__(THREADS,1) void kernel(\nconst __grid_constant__ CUtensorMap amap,const __grid_constant__ CUtensorMap bmap,P p) {'
_SB457='template<bool STATIC_FULL> __global__ __launch_bounds__(384,2) void kernel_static(const __grid_constant__ Params p) { DL_PDL_TRIGGER_ONLY();'
_SB262='const int nj=tid/16,nc=tid%16,nr=seq+nj-k0-t0;\nconst bool own=nr>=0&&nr<count;\nuint2 kin{},vin{};int64_t dest=0;\n#if !defined(ATTN_LAYER_PDL)\n'
_SP458='asm volatile("{.reg .pred p0; mov.u32 %0,0; setp.ne.u32 p0,%2,0; @p0 ld.global.nc.u32 %0,[%1];}"\n'
_SP263='tables_ready = 0; spec_pre = 0; spec_bad = 0; spec_skip = -1;\n'
_SX458='int j = i / 96, pos = k0 + (t0+j)*96 + (i%96);\n'
_SP151='8;" :: "r"(smaddr(s.write_loc)),"l"(a.loc+b));\n'
_SY458=' %2, %3, %4};\\n" :: "r"(dst + grp * 32), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");'
_SX263='if (lane == 0) while (ld_acquire(xn_ready) < rows_target) __nanosleep(64);'
_SY263='static_assert(GK==1 || GK==2 || GK==4, "K256 decode groups");'
_SB630='asm volatile("bar.sync 6,256;" ::: "memory");\n'
_SB263='z=0;z<4;++z)asm volatile("" : "+r"(pp[st][z]) :: "memory");\n'
_SP631='if(window_length)for (int i=tid; i<RAW_STAGES*96; i+=384) {\n'
_SP264='active,selected_kernel,384,verify_small_m218::SMEM_BYTES));\n'
_SX264='int grid=seq.numel()*HK*C,sh=asres_m218::Layout<16>::BYTES;\n'
_SY264='asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n'
_SB458='i<256;i+=128){float sn,cs;asres_sincos((seq+i/32)*invl,&sn,&cs);angles[i]=make_float2(cs,sn);'
_SP459='const cuuint64_t strides[3] = {(cuuint64_t)RPITCH * 2, 16, (cuuint64_t)a.rcap * RPITCH * 2};\n'
_SB264='while (done < got) { const int c = (dfr && done < 2) ? 1 : got - done; rr(c); done += c; } }'
_SX151='if (warp == 0) plan_sched(S, args, M, lane);\n'
_SP265='if (tid == 0) { __threadfence_block(); tables_ready = 1; }\n'
_SX265='const uint4 pp=lds128_a(smr27_base+(((threadIdx.x & 31)>>2)*64)+ig*16);'
_SY265='"l"(ds[0]), "l"(ds[1]), "l"(ds[2]), "l"(ds[3]), "r"(add));\n'
_SX459='uint8_t* tab = smem + stages * STAGE + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : (MOE_HELPER ? stages * PAIR * SC_ITEM_BYTES : 0));'
_SB265='   unsigned a[4][4];decode(a,z[d],p,tile0+ng+(it+d)*NG,t);\n'
_SY459='const int slot = S.pn[lo] + (int)(q + (rel - q * (uint32_t)S.chunk >= (uint32_t)S.chunk));'
_SP266='const int pos = base + __popc(bal & ((1u << lane) - 1u));\n'
_SY72='const float norm=rsqrtf(ss/64.f+1e-5f);\n'
_SB459='if(length==8 && splits==4) status=atrs_m218::launch<8,4,2,4,0,true>(p,batch,stream,true);\n'
_SP460='const cuuint64_t dims[4] = {8, (cuuint64_t)a.rcap, (cuuint64_t)(KCI/8), (cuuint64_t)KCH};\n'
_SY151='#define BX_GO(CC, NN, SE) do { if (xm == 1) go(dlbnd::kernel<CC, NN, SE, 1>); else if (xm == 2) go(dlbnd::kernel<CC, NN, SE, 2>);'
_SX460="""" ::: "memory");
uint32_t gate = 0, qr[2], nkraw = 0, nvraw = 0;
if (w == 0 && rank < 8) {
const auto* ptr = p.qkv+(size_t)b*stride+(p.Hq+2*p.Hkv)*64+(h*8+rank)*64+2*lane;
asm volatile("ld.global.cg.b32 %0,[%1];" : "=r"(gate) : "l"(ptr) : "memory");
}
"""
_SB151='if (lane == 0) mbar_arrive(full0 + 8 * st);\n'
_SP152='unsigned xu_epoch=0,xu_pending=xu_plan[68];\n'
_SY460='__host__ __device__ constexpr int vd_smem() { return (2048/C)*128 + 2048 + C*144 + 16; }\n'
_SX266='const uint8_t* ph = next_weights + (j / 2) * ITEM_BYTES;\n'
_SY266='cp_async4(smem_u32(pt_s+i),pt_b+(lg>=0?pos>>lg:pos/ps));\n'
_SB266='kk[d]=cvt_f32x2_e4m3((e*a.x-o*a.y)/ks,(e*a.y+o*a.x)/ks);\n'
_SP267='              const int ent=indices[(k%(2*RS))*128+key];\n'
_SB57='const uint32_t early_sbase = smem_u32(smem + s * STAGE);\n'
_SX267='static PFN_cuTensorMapEncodeTiled_v12000 encode=nullptr;\n'
_SB460="""if (!direct && rows_slot < 0) {   // (v168) the gathered rows: wait for every CTA's publication once
const int target = S.off[NLOCAL];
if (lane == 0) while (ld_acquire(xn_ready) < target) __nanosleep(16);
__syncwarp();
(void)ld_acquire(xn_ready);
"""
_SX152='if constexpr(MODE==1){DL_PDL_WAIT_ONLY();}\n'
_SX95='if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {\n__syncwarp();\n'
_SY267='p.pf=pf;p.cap=cap;p.cl=cl;p.smj=smj;p.pre2=cap;p.ur=ur;\n'
_SB267='rows[4*i+j] = __shfl_sync(0xffffffff,index,lane/4+8*j);\n'
_SP461='      if(valid)attn_m218::cp_async4(smem_u32(indices+i),pt+int64_t(b)*p.max_pages+(p.lg_page>=0?pos>>p.lg_page:pos/p.page));'
_SX24='#include <torch/extension.h>\n'
_SP268='#endif\nconst int r=(tid-128)/2,c=tid&1,j=r/8,qh=h*8+r%8;\nconst auto* in=p.qkv+((size_t)b*8+j)*p.STR+qh*64+c*32;\nuint4 qv[4];\n'
_SX461='auto p = make_params(qkv,seq,loc,pt,kc,vc,ks,vs,out,B,Hq,Hkv,1,window,theta,qscale);\n'
_SY152='const float x = xy.x*norm, y = xy.y*norm;\n'
_SY461='L.lb4 = (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);\n'
_SB461='      segment<false>(a,s,b,s.segments[k][1],s.segments[k][2],__ldg(a.lens+b),k==0);\n'
_SP462='if(page==1 && hkv==2 && hq==16)entry=(!std::getenv("VKB_EVF") || std::atoi(std::getenv("VKB_EVF")))?reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,true>):reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,false>);'
_SX462='attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;}\n'
_SX268='" vote.sync.all.pred all_ready, ready, 0xffffffff;\\n"\n'
_SB152='constexpr int smem = cx64::vd_smem<C>();\n'
_SP37='-gencode=arch=compute_90a,code=sm_90a'
_SY462='   mma(acc[0],a[0],xv[d][0].x,xv[d][0].y);mma(acc[0],a[1],xv[d][0].z,xv[d][0].w);\n'
_SB462='      if(end>length && t<32) copy16(smaddr(s.kv+t*8),a.proj+b*a.stride+1024+t*8);\n'
_SY268='ll=ll*alpha.x+(fl.x+fl.y);lh=lh*alpha.y+(fh.x+fh.y);\n'
_SP463='const int pf=(int)((S>>8)&1),cap=(int)((S>>9)&1),cl=(int)((S>>10)&1),smj=(int)((S>>11)&1),ur=(int)((S>>12)&3);S&=255;'
_SB268='if(own)dest=p.loc[(size_t)b*8+nj]*p.HK*64+h*64+nc*4;\n'
_SX463='auto selected_kernel = use_static ? verify_small_m218::kernel_static<true>\n: verify_small_m218::kernel;\nstatic bool configured[2]={false,false};\nif(!configured[use_static]) {\nC10_CUDA_CHECK(cudaFuncSetAttribute(selected_kernel,'
_SP269='k=0;k<8;k++){ids[row*8+k]=x[k];weights[row*8+k]=__fdiv_rn(sel[k],sum+route_eps);}'
_SY463='float inv_sum;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(inv_sum):"f"(sum+route_eps));\n'
_SY95='const LaneOff lo_off = lane_offsets(w, lane);'
_SP153='const int got = rs - (code & (rs - 1));\n'
_SB463='attn_m218::cp_async16(smem_u32(sm+slot*12288+6144+key*64+c*16),vc+off,valid,0);\n'
_SX269='    const int wv=(lane<units && w>0)?w+KB_BWU:0;   \n'
_SX153='const int bytes = rank < 8 ? C*132 : 0;\n'
_SP32='"wgmma.mma_async.sync.aligned.m64n64'
_SP464='for (int i = tid; i < NWARP * NLOCAL; i += NWARP * 32) (&tb_cnt[0][0])[i] = 0;\n'
_SX464='if (lane == 0) tma_load_1d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, rsrc + sub * rstep, rbytes, full0 + 8 * s);'
_SY464='reinterpret_cast<const uint8_t*>(ns)+(hp*8+key)*64+cc*16):make_uint4(0,0,0,0);\n'
_SB464='    for(int i=tid-128;i<HS*2*64;i+=128){const int hsl=i>>7,h2=(i>>6)&1,q=i&63;\n'
_SP465='*reinterpret_cast<uint16_t*>(p.k_cache+(size_t)loc*p.Hkv*64+h*64+2*lane) = nk;\n'
_SX465='*reinterpret_cast<uint16_t*>(p.v_cache+(size_t)loc*p.Hkv*64+h*64+2*lane) = nv;\n'
_SB6='}\n__syncthreads();\n'
_SY269='const int pos = k0+128*i+8*w+(lane&7)+32*(lane/8);\n'
_SB269='  extern __shared__ __align__(1024) uint8_t buf[];\n'
_SY465='if (NT == 1) tile_end_s2<1>(args, id, sl, got, w, lane, acc, te_cnt, te_seq);\n'
_SB465='      unsigned ka=smaddr(s.k+slot*TILE_BYTES),va=smaddr(s.v+slot*TILE_BYTES);\n'
_SY153='int cur_slot = -1, NT = 1, te_seq = 0;\n'
_SP466='asm volatile("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(o.scale) : "r"(w * 8 + (lane >> 2)), "n"(MF_DUP ? 6 : 5));'
_SP270='const int f = S.f_lo + p / TOPK, k = p % TOPK, tok = f >> 2;'
_SX270='uint8_t* half=sm+RAW_BYTES+(j%HALF_STAGES)*12288;\n'
_SY270='const int pos = tb_cnt[warp][l] + __popc(m & lt);\n'
_SB153='if (lane == 0 && te_last_arrival(tcnt + (tseq & 15))) {\ntcnt[tseq & 15] = 0;\n'
_SB270='const int kind = (job >> 8) & 3, idx = job >> 10;\n'
_SP271='*reinterpret_cast<float4*>(updated+base+col)=out;\n'
_SX271='  constexpr int smem=sizeof(pm_att::Shared)+1024;\n'
_SX466='if ((a.mode_hi & 16384) && a.xn && a.M==8) C10_CUDA_CHECK(cudaLaunchKernelEx(&c0, tiny_phase8_joined_p4, a));'
_SY466='d.slot=tile/rt; d.rt=tile%rt; d.gid=d.phase?S.nsl*RT_A+tile:tile; return d;\n'
_SB466='smem + FIN_MAX * TOPK * sizeof(int));\n'
_SP154='sm+OWN_OFF+i*16)=make_uint4(0,0,0,0);\n'
_SX154='const int qh = col+z, dim = 16*w+2*g;\n'
_SY154='route_tok[pos] = (int16_t)(r / TOPK);\n'
_SY271='const int r0 = __shfl_sync(0xffffffffu, nxt, 0);\n'
_SP467='const bool pre_direct = MOE_SLOTROWS && MOE_TMA && !prenorm && !ids_early;\n'
_SB271='  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(entry,dim3(sm_count),dim3(512),args,verifykb_m218::SMEM_BYTES,'
_SP272='    for(int z=0;z<4;++z)a|=pp[i][z]+0x01010101u;\n'
_SX467='"r"(smem_u32(mem+vg8(key,t*16))), "l"(p.k_cache+src), "r"(nb) : "memory");\n'
_SY467='!bad && MOE_WGHOT && ((n0 + 7) >> 3) >= MF_HOT_MIN, full0 + 8 * st, lane);\n'
_SB467='if (lane == 0) while (ld_acquire(xn_ready) < rows_target) __nanosleep(16);'
_SP468=' for(int d=0;d<D;d++)if(d<steps)z[d]=mg135_first(p,tile0+ng+d*NG,t,head);\n'
_SX272='int w_slot = -1, rdy_slot = -1, rows_slot = -1;\n'
_SY272='auto stream = at::cuda::getCurrentCUDAStream();\n'
_SX46='asm volatile("st.shared.b32 [%0], %1;'
_SB154='    C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel<true,true>,'
_SB272='const unsigned remaining=selected&(selected-1);\n'
_SX468='const uint32_t a3 = ((w >> 6) & 0x01000100u) | ((w << 2) & 0x80C080C0u);\n'
_SY468="""#if MOE_S2 && !MOE_WIDE
if (NT == 1) tile_end_s2<1>(args, id, sl, got, w, lane, acc);
else tile_end_s2<2>(args, id, sl, got, w, lane, acc);
#else
tile_end(args, id, sl, NT, got, w, lane, acc);
#endif
"""
_SB468='smr23_end<0,false>(args, id, sl, NT, got, w, lane, acc, te_cnt, te_seq);'
_SP469='unsigned e;asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(e):"l"(p.epoch):"memory");tag=e+1u;}'
_SX469='while (!tabs) { tabs = tables_ready != 0; if (!tabs) __nanosleep(64); }\n'
_SX631='const int past_tiles = max(0,t1-t0), count = past_tiles + (split == 0);\n'
_SY469='const int split=blockIdx.x%C,unit=blockIdx.x/C,b=unit/p.HK,h=unit%p.HK;\n'
_SB469='if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);\n'
_SP470='const unsigned* packed = reinterpret_cast<const unsigned*>(&values[j]);\n'
_SB27='asm volatile("mov.u64 %0, %%globaltimer;'
_SP273='    if(barid)asm volatile("bar.sync %0,%1;" :: "r"(barid),"r"(nt) : "memory"); else __syncthreads();'
_SY631='mb_arrive(bars+2*(RAW_STAGES+HALF_STAGES)*8);\n'
_SX273='const uint32_t bars=smem_u32(sm+MISC_OFF+64);\n'
_SX470='if ((args.mode & (1 << 30)) && (args.mode_hi & 4096)) DL_PDL_ENTRY();\n'
_SY273='red_release_add(args.doneB + id.slot, NCONS);\n'
_SB273='BF4 value;value.u=cg2(branch+base+col);BF4 w;\n'
_SY470='if constexpr (pdm_entry) { if (p.trig_early) dlglue::pdl_trigger(); }\n'
_SB470=""""::"r"(RF(n)):"memory");
}
}
if(tid<128){
for(int i=tid;i<256;i+=128){
float sn=0.f,cs=1.f;
if(p.theta)asres_m218::asres_sincos(float(seq+i/32)*invl,&sn,&cs);
angles[i]=make_float2(cs,sn);
}
"""
_SP471='if constexpr (pdm_entry) { if (p.trig_early) dlglue::pdl_trigger(); }'
_SP274='const int slot = S.pn[lo] + (r - S.off[lo]) / S.chunk;'
_SX471='      Cur pf=cur_at(min(RS,ntot)); UInfo px=uinfo(min(pf.s,nseg-1));\n'
_SY471='const uint32_t lb1 = bb + L.lb1, lb4 = bb + L.lb4, lb2 = bb + L.lb2;\n'
_SB471='a.mode_hi = (int)(mode >> 32); a.kmsk=0x0ff00ff0u;a.ksb=0x60006000u;\n'
_SP472='if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);\n'
_SX274='for (int r = rbeg; r < nr; r += args.grid) {\n'
_SX472='  if(page==1 && hkv==2 && hq==16)entry=reinterpret_cast<void*>(verifykb_m218::kernel<true,true>);'
_SY472='      const uint32_t vb=smem_u32(sm+RAW_BYTES+hslot_*32768+hp*9216);'
_SB472='static_assert(kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);'
_SP473='const size_t dst=(size_t)p.loc[(size_t)b*8+j]*p.hkv*64+head*64+dim;\n'
_SX473='const float den = z ? den1 : den0, inv = den > 0.f ? 1.f/den : 0.f;\n'
_SY473=' [%1], 16, %2;\\n" :: "r"(dst + offset), "l"(srow + sector * 64), "r"(valid ? 16 : 0) : "memory");'
_SB473="""z = 0; z < 2; ++z) {
const float den = z ? den1 : den0;
merge_inv[z] = den > 0.f ? 1.f/den : 0.f;
if (w == 0 && g == 0)
merge_lse[z] = den > 0.f ? (z ? m1 : m0)+__log2f(den) : NEG_BIG;
}
"""
_SP474='asm volatile("shf.l.wrap.b32 %0, %0, %0, 0;" : "+r"(lo_off.scale));'
_SY274='float factor=maximum==-INFINITY?0.f:exp2fast(fminf(maximum,126.f));'
_SX474='  void* args[]={&p,&reuse_meta};\n  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(verifykb_m218::kernel),dim3(sm_count),dim3(512),args,verifykb_m218::SMEM_BYTES,'
_SY474='          pack_p(s);excess=__any_sync(0xffffffff,p8_over(pp)!=0u);\n'
_SB474='if constexpr (!pdm_entry) if (p.trig_early) dlglue::pdl_trigger();\n'
_SB274='wsrc += (size_t)PAIR * ITEM_BYTES;\nrsrc += PAIR * rstep;\nif (++s == stages) { s = 0; ++rnd; }\n}\n'
_SP275='const uint32_t cfull0 = MOE_HELPER ? ready0 : full0;'
_SP475='dsmem_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction, cluster_rank);'
_SX275='    if(nseg>0){qprep(0,128,384,11);if(nseg>1)qprep(1,128,384,11);}'
_SY46='if (tid < NLOCAL) S.cnt[tid] = 0;\n'
_SX475='      const __nv_bfloat16* ki=qkv+tok*p.stride+p.hq*64+h*64+c*16;\n'
_SY475='{ const bool dfr = (args.mode_hi & (3 << 22)) != 0; int done = 0;\n'
_SB475="""i = 0; i < C; ++i) {
float f;
if constexpr (C == 16) f = __shfl_sync(0xffffffff,own_f,i);
else f = ex2(lm[i]-mx);
x += ax[i]*f; y += ay[i]*f; den += f;
}
x *= vs/den; y *= vs/den;
"""
_SP476='o.lb4 = (uint32_t)(R6_XOFF + ((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);'
_SX476='if (lane == 0) mbar_arrive(full0 + 8 * s + (MOE_HELPER ? -8 * MAX_STAGES : 8 * MAX_STAGES));'
_SY275='constexpr int XM = pdm_entry ? 1 : PDM_XM;\n'
_SY476='t0 = (nk*split+C-1)/C; t1 = (nk*(split+1)+C-1)/C; count = t1-t0;\n'
_SB476='tma_load_3d(dst + q * ((wsl.n+7)&~7) * 128, map, q*64, wsl.route0, id.kc+i+sub, full0+8*s);'
_SP477='k=0;k<8;k++){ids[row*8+k]=x[k];weights[row*8+k]=sel[k]*inv_sum;}'
_SX477='{ m0 = fmaxf(m0,red[8*i+col]); m1 = fmaxf(m1,red[8*i+col+1]); }\n'
_SY477='L.lb2 = (uint32_t)((lane & 7) * BROW + ((lane >> 3) & 1) * 16);\n'
_SB477='if constexpr(EVF)copy_evf(dst+Q::A,&bmap,(k0+it)*KT,tn*BN,bar);\n'
_SB275=':: "r"(rxbar),"r"(0x989680u) : "memory");\n'
_SP276='  const int tid=threadIdx.x, lane=tid&31;\n'
_SX276='    if(p.theta)for(int i=me;i<256;i+=nt){\n'
_SY276='    const int rlo=hp*64+w*16+g,rhi=rlo+8;\n'
_SB276='        else{sls[st-4]+=l;shs[st-4]+=hi;}\n'
_SP277='cfg.attrs=attrs;cfg.numAttrs=1+(pdl?1:0);\n'
_SX277='compute_item(uint32_t st, uint32_t pairsbase, const LaneOff& L, float (&acc)[NTMAX][4]) {\n'
_SY277='if (lane == 0) stage_code[s] = code0 + i;\n'
_SP478='uint64_t policy_evict_first() { return 0x12f0000000000000ULL; }'
_SX478='const int col0 = (f0 & 3) * 1024 + (tid + h * NWARP * 32) * 2;\n'
_SY478='if (rank == C-1 && w == 0) {\nconst int key = seq-k0;\n*reinterpret_cast<uint16_t*>(mem+vg8(key,2*lane)) = nk;\n*reinterpret_cast<uint16_t*>(mem+K*64+vd_v(key,2*lane)) = nv;\n'
_SB277='if (a.mode_hi & 16384) C10_CUDA_CHECK(cudaLaunchKernelEx(&c0, tiny_phase8_joined_e, a));'
_SB478='asm volatile("shf.l.wrap.b32 %0, %1, %1, 4;" : "=r"(o.code) : "r"((w * 2) * 32 + lane));'
_SP479='const uint4 cw_next = ig < 3 ? lds128_a(st+L.code+((ig+1)/2)*18432+((ig+1)%2)*512) : cw;'
_SX479='            const uint32_t vd=smem_u32(sm+slot*32768+16384+key0*128+((c^(key0&7))*16));'
_SY479='asm volatile("bar.sync 13,%0;" :: "n"(PRODUCERS) : "memory");'
_SB479='const uint32_t dst = sc0 + (s * PAIR + sub) * SC_ITEM_BYTES;\n'
_SB95='angles[i]=make_float2(cs,sn);'
_SP480='const uint32_t fs0=s9_pair(s9_sc.x),fs1=s9_pair(s9_sc.x>>6);\n'
_SX480='const uint32_t fs2=s9_pair(s9_sc.y),fs3=s9_pair(s9_sc.y>>6);\n'
_SP278='cfg.dynamicSmemBytes=Q::SMEM;cfg.stream='
_SX278='const Slot sl = decode_slot(S, id.slot);'
_SY480='const uint4 cw=lds128_a(st+L.code+(ig/2)*18432+(ig%2)*512);\n'
_SB72='template<int FIXED_NT, bool WHOLE_TILE>\n'
_SB480='if constexpr (true) { if (ig*(4/GK)+g >= 2) wg_wait<1>(); }\n'
_SY278='b32 %0, [%1];\\n" : "=r"(r) : "l"(ptr));\n'
_SP481='    "}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11'
_SX481='const uint32_t dst = mapa(smem_u32(inbox+rank*144),col+z);\n'
_SY481='const uint32_t sp = prmt(sw, 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;'
_SB278='  const int nseg=misc[0],ntot=misc[1];\n'
_SP279=': "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));\n'
_SB481='code1[j] = tiny_ldg4(ph + o.code + (j % 2) * 8192 + 512);\n'
_SP482='const uint32_t smr27_base=pairsbase+(threadIdx.x>>5)*512;\n'
_SX279='asm volatile("bar.sync 1,256;" ::: "memory");\n'
_SX482='const int seq=p.seq[b],k0=max(0,seq-p.WIN+1),nk=seq+8-k0;\n'
_SY482='L.lb1 = (uint32_t)((lane & 7) * BROW + (lane >> 3) * 16);\n'
_SB482="""Slot decode_slot(const Sched& S, int slot) {
Slot r;
const int e = S.se[slot];
r.e = e;
r.c = slot - S.pn[e];
r.n = min(S.chunk, S.cnt[e] - r.c * S.chunk);
"""
_SX37='z = 0; z < 2; ++z) {\n'
_SP483='   mma(acc[0],a[2],xv[d][1].x,xv[d][1].y);mma(acc[0],a[3],xv[d][1].z,xv[d][1].w);'
_SX483='sm+(j%RAW_STAGES)*12288+key*64+(cc^((key>>1)&3))*16)=k8;\n'
_SP155='local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);'
_SY279='if(xu_qfirst)pipe_wait(query_free,xu_qphase);'
_SY483='if (lane == 0) mbar_arrive(full0 + 8*s + 16*MAX_STAGES);\n'
_SB279='tile_end(const Args& args, const ItemId& id, const Slot& sl, int NT, int items,\n'
_SB46='asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;'
_SB483='if(c==8)snode2_m218::launch<8,1>(p,heads);else snode2_m218::launch<4>(p,heads);'
_SP484='smr23_end<0,false>(args, id, sl, NT, got, w, lane, acc);'
_SP280='issue(d,it+d+D);if(it+d+D+1<steps)next=load_header(p,tile0+ng+(it+d+D+1)*NG,t);'
_SX280='x*norm/(1.f+__expf(-gf.x)),y*norm/(1.f+__expf(-gf.y)));\n'
_SX484='seq = seq_real; k0 = max(0,seq-p.WIN+1); nk = seq+8-k0;\n'
_SY484='void sgo_run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);'
_SB484='if (begin < end) {\nconst int sl = begin / (PH ? STRIPS_B : STRIPS_A);\nconst int st = begin % (PH ? STRIPS_B : STRIPS_A);\nconst int e = t_slot_e[sl];\n'
_SP485='*reinterpret_cast<uint32_t*>(ns+512+j*64+c*16+2*d)=vf;\n'
_SX485='        bool excess=__any_sync(0xffffffff,!(sl<=KB_P8_THR && sh<=KB_P8_THR));'
_SY280='if constexpr(Q::IBR)init(ready,S-1);\n'
_SY485='void dl_q128_set_pdl(int64_t on){dl_q128_pdl=(int)on;}\n'
_SB485=' + ITEM_BYTES, &args.tm_x[(n0-1)/8], 0, route00, 0, kc0 + i, full0 + 8 * st);'
_SP486='auto kern=xu_raw_query_pipeline_kernel<1,4,false,128>;\n'
_SX486='    int q=t-NT,chunk=q%8,row=q/8,stop=min(end,length);\n'
_SY486='const uint32_t q = __umulhi(rel, args.plan_chunk_inv);\n'
_SB486='const int32_t* row = args.tok_slot + (size_t)m * TOPK;\n'
_SP487='const __nv_bfloat16 v1 = os6_swiglu_bf16(acc[nt][1] * gsv, acc[nt][3] * gsv);'
_SB280='int ent=idx<past?p.pt[(size_t)b*p.MP+pos/p.PS]:0;rows[i]=ent*p.PS+pos%p.PS;}\n'
_SX487='    const long long g0=c<G?(long long)c*T/G:0,g1=c<G?(long long)(c+1)*T/G:0;'
_SY487='::"r"(d),"l"(map),"r"(k),"r"(row),"r"(bar):"memory");\n'
_SB487='torch::Tensor,torch::Tensor,double,double,bool,bool);\n'
_SP488=':: "r"(dst), "f"(merge_lse[z]), "r"(rmb) : "memory");\n'
_SX488='const float kscale = *p.k_scale, vscale = *p.v_scale;\n'
_SY488='      copy16(smaddr(s.q+t*16),a.proj+b*a.stride+t*8);\n'
_SB488='const float pre_rstd=rsqrtf(sum(sx+sy,scratch+Warps)*(1.f/8192.f)+pre_eps);'
_SP281='    C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel<true,true,1>,'
_SP489='":"=r"(ia):"l"(p.ids+lane):"memory");}while(ia<0);do{'
_SX489='          excess=__any_sync(0xffffffff,!(sl<=KB_P8_THR && sh<=KB_P8_THR));'
_SY489='const int r=blockIdx.x,unit=blockIdx.y,b=unit/(p.hk/2),pair=unit%(p.hk/2);'
_SB489='      const __nv_bfloat16* vi=qkv+tok*p.stride+(p.hq+p.hkv)*64+h*64+c*16;'
_SP47='verifykb_m218::SMEM_BYTES));'
_SP490='const int cluster_rank = cooperative_groups::this_cluster().block_rank();'
_SX490='code0[j] = tiny_ldg4(ph + o.code + (j % 2) * 8192);\n'
_SP58='asm volatile("{\\n .reg .pred p;'
_SX155='__global__ void __launch_bounds__(256+PRODUCERS, 2)\n'
_SY490='const bool new_thread = owner && tid>=64 && tid<72;\n'
_SB490='        const float l=(a+bb)+(e+f),hi=(c+d)+(gg+h);\n'
_SP491='if (tok + 1 < n) cjq_sq[tseq & 1][w][tok + 1] = s1;\n'
_SX491='__global__ void __launch_bounds__(64, 8) finalize(FinalizeArgs args) {\nconst int m = blockIdx.x, b = blockIdx.y;\nif (m >= args.M) return;\n'
_SY491='template<int MT,int NG,int D,bool ONE> __global__ __launch_bounds__(32*NG,(NG<=8?2:1)) void kernel(P p) { dl_bg_prefetch(p.pf, p.pfb);'
_SY155='asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];'
_SB491='const int rows_target = MOE_GATHER ? S.off[NLOCAL] : (prenorm ? M : 0);'
_SP492='int* misc = reinterpret_cast<int*>(sm + MISC_OFF);\n'
_SX492='constexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER) * 32;'
_SY492='const int e=tid+128*it, key=e>>3,c=e&7,pos=kb+key;\n'
_SB492='    if(lane<units)w=(p.seq[lane/pairs]+127)/128+1;\n'
_SP493='const float w=mx==-CUDART_INF_F?0.f:ex2(ms[i]-mx);\n'
_SX493='const uint32_t sbase = smem_u32(smem + s * STAGE);\n'
_SY493='0, wsl.route0, 0, id.kc + i + sub, full0 + 8 * s);\n'
_SB493='if (lane == 0) tma_load_4d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, id.phase ? &args.tm_in[(wsl.n-1)/8] : &args.tm_x[(wsl.n-1)/8],\n'
_SP494='          const int kl=min(126,max(0,((__float_as_int(pl)>>23)&255)-127)),kh=min(126,max(0,((__float_as_int(ph)>>23)&255)-127));   '
_SX281='if (p.trig_early) dlglue::pdl_trigger();'
_SY281='float s=__fdiv_rn(1.f,1.f+expf(-logit));'
_SX494='scales[h] = tiny_ldg1(ph + o.scale + (h % 2) * 1024 + (lane & 3) * 4);'
_SY494='scales[j] = tiny_ldg1(ph + o.scale + (j % 2) * 1024 + (lane & 3) * 4);'
_SB494='if (lane == 0) nxt = claim0 + atomicAdd(work, 1);\n'
_SP495='dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);\n'
_SX495='attr[0].id = cudaLaunchAttributeClusterDimension;\n'
_SY495='        float sl,sh;spec_exps_sum(s,x.a+j,sl,sh);\n'
_SB155='template<int BN,int S,int ST,int MODE,bool STAMP>\n'
_SP156='#if MOE_GATHER && !MOE_WG && !MOE_W8 && !MOE_TINY\n'
_SB495='__threadfence(); red_release_add(args.%s, NCONS);\n'
_SP496='k=0;k<4;++k)qv[k]=__ldcg((const uint4*)(in+8*k));\n'
_SX496='const float* tw = args.topk_w + (size_t)m * TOPK;\n'
_SY496='const cuuint32_t box[4]={8,(cuuint32_t)(nt*8),(cuuint32_t)(KCI/8),1};'
_SX156='asm volatile("st.relaxed.gpu.global.u64 [%0], %1;'
_SB281='#if MOE_OPTS\ngriddep_launch_dependents();\n#endif\nif (warp == NWARP) {\n'
_SP282='mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);\n'
_SX282='constexpr int NTMAX = MOE_WIDE ? 8 : 4;'
_SB496='const int kg = off / RT_B, rt = off - kg * RT_B;\n'
_SP497='int16_t* tok_route = route_tok + ((R + 7) & ~7);\n'
_SX497='m0 = fmaxf(m0,fmaxf(scores[j][0],scores[j][2]));\n'
_SY497='m1 = fmaxf(m1,fmaxf(scores[j][1],scores[j][3]));\n'
_SY282='int w, int lane, float (&acc)[NTMAX][4], unsigned* tcnt, int tseq) {'
_SB497='cs(r,x,0,1);cs(r,x,2,3);cs(r,x,4,5);cs(r,x,6,7);\n'
_SP498='cs(r,x,0,2);cs(r,x,1,3);cs(r,x,4,6);cs(r,x,5,7);\n'
_SX498='cs(r,x,0,4);cs(r,x,1,5);cs(r,x,2,6);cs(r,x,3,7);\n'
_SY498='[0].val.clusterDim={(unsigned)C,1,1};attr[1].id='
_SB498='template<int MT,int NG,int D,bool ONE> __global__ __launch_bounds__(32*NG,2) void kernel(P p) { dl_bg_prefetch(p.pf, p.pfb);'
_SP499='const int tok = row_lo + p / TOPK, k = p % TOPK;'
_SX499='const int t0=(nk*split+C-1)/C,t1=(nk*(split+1)+C-1)/C,count=t1-t0;'
_SY499='  if(tid<128) {\n    if(nseg>0)for(int i=tid;i<RS*128;i+=128) {\n      const int k=i/128;\n      bool valid=false;int pos=0,b=0;\n'
_SB499='":"=r"(ib):"l"(p.ids+lane+32):"memory");}while(ib<0);__syncwarp();'
_SP500='f.z,f.w),pwh[1]));vf[0]=v01.x;vf[1]=v01.y;vf[2]=v23.x;vf[3]=v23.y;'
_SP73='__shared__ unsigned te_cnt[16];\n'
_SB282='xu_raw_query_pipeline_kernel(const __grid_constant__ Params p) {\n'
_SP283='const float offl=ml==-INFINITY?0.f:ml,offh=mh==-INFINITY?0.f:mh;'
_SX283='asm volatile("bar.sync 15,384;" ::: "memory");'
_SY283='p.pfb=(long long)(w.numel()*w.element_size())/(p.N/64);} D&=255;'
_SB283='asm volatile("bar.sync 14,256;" ::: "memory");'
_SX500='template<int C,int MODE=0> void launch(P p,int heads){\nauto k=kernel<64,C,MODE>;\nC10_CUDA_CHECK(cudaFuncSetAttribute(k,'
_SP284='      wait(full + slot * 8, (step / ST) & 1);'
_SX284='for(int i=ptid;i<STAGES*TILE;i+=PRODUCERS) {\n'
_SY156='asm volatile("cp.async.commit_group;'
_SX73='if (tid < 16) te_cnt[tid] = 0;\n'
_SY500='s.q+t*16)=make_uint4(qwords[0],qwords[2],qwords[1],qwords[3]);'
_SY284='mbar_wait(full0 + 8 * s, ph);\nconst int code = stage_code[s];\n'
_SB500='      const int64_t off=loc[tok]*int64_t(p.hkv*64)+h*64+c*16;'
_SB156='asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];'
_SP501='__global__ __maxnreg__(56) void kernel(P p){ DL_BFM_ENTRY();'
_SX501='    qa[2][0]=q1.x;qa[2][1]=q1.y;qa[3][0]=q1.z;qa[3][1]=q1.w;'
_SY501='#elif MOE_GATHER\nargs.inter[((size_t)(col / KCI) * args.rcap + sl.route0 + tok + 1) * RPITCH + (col & (KCI-1))'
_SB501='if (args.mode_hi & (1 << 27)) for (int i = tid; i < R; i += THREADS) const_cast<int*>(args.topk_ids)[i] = -1;'
_SB284='const uint4 pp=make_uint4(fs0,fs1,fs2,fs3);'
_SP502='sts128(smr27_base+((threadIdx.x & 31)*16),fs0,fs1,fs2,fs3);'
_SP285='float ml=-INFINITY,mh=-INFINITY,ll=0,lh=0;\n'
_SP157='copy(dst+Q::A,&bmap,(k0+it)*KT,tn*BN,bar);\n'
_SB631='verify_small_m218::SMEM_BYTES));\nconfigured[cfg_idx]=true;\n}'
_SX502='if (lane == 0 && !issued_early) stage_code[s] = code0 + i;'
_SY73='__global__ void tiny_finalize(Args args) {'
_SX157='if (ids_early || prenorm || MOE_GATHER) {\n'
_SY502='j = 0; j < 8; ++j) o[j] = prmt(word_of(b, j >> 1), 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;'
_SB73='sinc,d);if(lane>=d)sinc+=v;}\n'
_SB502='auto fn=bfm_core_2::kernel<1,1024,1,64,16,1,3,0,2,0,0,0>;'
_SX285='      Cur cu=cur_at(0); UInfo x=uinfo(0);'
_SY285='if (te_last_arrival(tcnt, w, lane, tseq) && lane == 0) {\n'
_SP503='smr23_end<1,false>(args, id, sl, NT, got, w, lane, acc);'
_SX503='   pfl2(lane<8?q+(lane>>2)*2048+(lane&3)*128:lane<10?q+4096-(g%4)*256+(lane-8)*128:q+5120-(g%4)*384);}'
_SB285='__global__ __launch_bounds__(256) void merge(const __grid_constant__ Params p, int kbgrid, int vmg) {'
_SP74='if (lane < wsl.n) tma_load_1'
_SY503='          kr=kc+row*int64_t(p.hkv*64)+x.pair*128+hp*64;'
_SP286='++n){o[4*n]*=fl;o[4*n+1]*=fl;o[4*n+2]*=fh;o[4*n+3]*=fh;'
_SY157='    "wgmma.mma_async.sync.aligned.m64n72'
_SB503='if (M <= 1) launch(dlglue::router_f32_kernel<2, 1, 4>);'
_SX74='const int col=(threadIdx.x+p*Threads)*4;'
_SP504='if (id.slot != cur_slot) { sl = decode_slot(S, id.slot); cur_slot = id.slot; NT = (sl.n + 7) >> 3; }'
_SY74='#if defined(ATTN_LAYER_PDL)\n'
_SX47='} else {\n__syncwarp();\n'
_SX504='asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3},[%4];"\n'
_SX286='run_range<4>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);\n'
_SY504='C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,qkv.get_device()));\n'
_SB504='auto amap=map(x,BM),bmap=map(w,BN);\nC10_CUDA_CHECK(cudaFuncSetAttribute(kernel<BN,S,ST,MODE,STAMP>,'
_SP505='run_range<5>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);\n'
_SX505='run_range<6>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);\n'
_SY505='run_range<7>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);\n'
_SB505='run_range<8>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);\n'
_SP506='mg159_stream_pf[pack][part].load(stream, float_index);'
_SP96='tcnt[tseq & 15] = 0;\n'
_SX506='scales[j] = tiny_ldg4(ph + o.scale + (j % 2) * 1024);'
_SY506='asm volatile("bar.sync 8,256;":::"memory");stamp(13);'
_SB506='const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;'
_SP507='sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);\n'
_SX507='copy(uint32_t d,const CUtensorMap* map,int k,int row,uint32_t bar) {\nasm volatile("cp.async.bulk'
_SY507='template <int ROWS, int KC, int NS>\n__global__ void __launch_bounds__(KC / 4) router_tma_kernel('
_SP28='          for(int n=0;'
_SB507='if (lane == 0 && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0)) {\n'
_SB157='{ float acc[4] = {0.f, 0.f, 0.f, 0.f};'
_SP508='sq+1024);\nuint8_t* inbox = sq+2048;\nconst uint32_t rxbar = smem_u32(inbox+C*144);\nif (tid == 0) {\n'
_SX508='static_assert(GK==1 || GK==2, "K256 decode groups");'
_SY286='(int)(limit - attr.sharedSizeBytes)));'
_SY508='UInfo x; x.u=sg.x; x.b=sg.x/pairs; x.pair=sg.x%pairs; x.seq=p.seq[x.b]; x.ntl=(x.seq+127)/128;'
_SB508='xhs[n%4]=fmaxf(xhs[n%4],fmaxf(s[4*n+2],s[4*n+3]));}\n'
_SX96='1;" :: "r"(rxbar) : "memory");\n'
_SX58='if constexpr (FP8_PV) {\n'
_SY96='__syncwarp();\nif (lane == 0) {\n'
_SB286='bool te_last_arrival(unsigned* cnt) {\nunsigned old;\n'
_SP158='"wgmma.mma_async.sync.aligned.m64n128'
_SP509='uint8_t* kn_s8 = reinterpret_cast<uint8_t*>(kn_s);'
_SP287='1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n'
_SX287='asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];'
_SX509='c^((key>>1)&3))<<4)) : "memory");\nconst int d0=16*Cc+2*g, d1=d0+1;\nuint32_t w00,w01,w10,w11;\n'
_SY509='        const float nl=xl>ml?xl:ml,nh=xh>mh?xh:mh;'
_SP11='      for(int z=0;'
_SB509='\ntorch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor out,\n'
_SP510='p.post_weight=nullptr;p.pre_weight=pre.data_ptr();'
_SX28='template <int NT>\n'
_SX510='else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,verifykb_m218::merge<false>,p,sm_count,vmg));'
_SY510='else __stcg(p.part+size_t(blockIdx.x)*MT*16+i,v);'
_SX158='"wgmma.mma_async.sync.aligned.m64n96'
_SB510='if(p.theta)sincosf(float(seq+i/32)*invl,&sn,&cs);'
_SP511='            const uint32_t rs=uint32_t(p.hkv*64);'
_SX511='              asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;'
_SY511='const int x=d.phase?code-TA:code, tile=x/KCH;\nd.kc=x%KCH; const int rt=d.phase?RT_B:RT_A;\n'
_SB511='const uint64_t d0=wg_desc(st+ITEM_BYTES,lbo,128);'
_SP512='*reinterpret_cast<uint2*>(output+base+col)=out.u;'
_SY287='CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n'
_SB287='__global__ __launch_bounds__(128, 2) void vd_kernel(const __grid_constant__ Params p) {'
_SX512='const float a = p.gate_cw ? al[i] * s[i] : s[i];'
_SY512='f2x_sigmoid(float x){return f2x_div(1.0f,f2x_ex2((0.0f-x)*1.4426950408889634f)+1.0f);}'
_SY158='for (int u = blockIdx.x; u < total;'
_SB512='*reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(ns)+(hp*8+j)*64+c*16+2*d)=k8;\n'
_SP513='z = 0; z < 4; ++z) scores[j][z] = j*64+(z<2?r0:r1) < n ? scores[j][z]*sc : -INFINITY;\n'
_SX513='    C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel<true,true,1,true,true>,'
_SY513='__global__ __launch_bounds__(256,2) void flat_evict(const __grid_constant__ Args a) {\n'
_SP288='asm volatile("" : "+f"(x),"+f"(y) :: "memory");'
_SB158='      const float offl=ml,offh=mh;\n'
_SB74='i = 0; i < K/128; ++i) {\n'
_SB513='template<int BN,int S,int ST,int MODE,bool STAMP,bool EVF=false,bool PREWAIT=false>\n'
_SP75='      for(int st=0;'
_SP514='asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"\n'
_SX514='if (sent != nullptr && blockIdx.x == 0 && threadIdx.x < 8) sent[threadIdx.x] = -1;'
_SX21='  __syncthreads();\n'
_SY514='  if(!configured) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel,'
_SX288='smem);\nif (C > 8) cudaFuncSetAttribute(kernel,'
_SY288='constexpr int Q_OFF = RAW_BYTES + HALF_BYTES;'
_SB288='if (lane == 0) {\nstage_code[s] = code0 + i0;\n'
_SB514='          copy16(ka+offset+u*2048,a.kc+src);copy16(va+offset+u*2048,a.vc+src);\n'
_SP515='p.max_pages=pt.size(1);p.window=window;p.splits=splits;p.stride=qkv.size(-1);'
_SB96='int cur_slot = -1, NT = 1;\n'
_SP289='    auto spec_exps_nm=[&](float (&s)[64]) {\n'
_SX515='PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));\n'
_SY58='__global__ __launch_bounds__(256,2) void kernel(const __grid_constant__ P p){'
_SX289='uint4 tiny_ldg4(const void* ptr) {\nuint4 r;\n'
_SP159='for (int i = warp; i < rows_per;'
_SY289='  if(tid<32) {\n    const int units=p.units;\n'
_SB58='cfg.blockDim=dim3(256);'
_SY515=r"""}
}
if (w == 0 && rank < 8) {
asm volatile("{\n .reg .pred done;\n RXWAIT_%=:\n """
_SB515='PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
_SP516='commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\n'
_SB289='__global__ void __launch_bounds__(NT) kernel(const __grid_constant__ P p) {'
_SX75='__threadfence_block();\n'
_SX516='        const uint32_t hf_ok_=kb_rf_wait_hf_test(RF(rs_),rp_,HF(hs_),hq_);\n'
_SY516='    C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel<true,false>,'
_SB516='          if(__any_sync(0xffffffff,!(sl==sl && sh==sh))){redo=true;break;}'
_SP517='tile_end_s2(const Args& args, const ItemId& id, const Slot& sl, int items,\n'
_SP97='wg_commit();wg_wait<1>();\n'
_SX517='// ---- ticketdefer F1 (fpatch.py): one fence + ticket per CTA piece ----\n'
_SY517=' asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;'
_SB517='half = 0; half < 2; ++half) {\nconst int k_base = half * 4;\nuint4 values[4];\n'
_SX159='const int grp = q * 32 + lane;\n'
_SP518='      float xv[16],ss=0;\n#pragma unroll\n      for(int d=0;d<16;++d){xv[d]='
_SX518='wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);\n'
_SP290=';\ncudaLaunchAttribute attrs[2]={};\nattrs[0'
_SX290='\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n'
_SY518='tiny_phase8_body(Args args, TinyPhase8Table* joined_tables = nullptr) {\n'
_SY159='      commit();\n#pragma unroll\n'
_SB518='TORCH_CHECK(p.M>8&&p.M<=16&&S==1&&D==1&&(NG==8||NG==16),"raw16 shape");'
_SP519='const int r = tok_route[tok * TOPK + k];\nfloat coef = 0.f;\nif (r >= 0) {\n'
_SX519='old = __shfl_sync(0xffffffffu, old, 0);\nif (old + items != KCH) return;\n'
_SY290='tiny_ldg1(const void* ptr) {\nuint32_t r;\n'
_SB290='      float mx=-INFINITY;\n#pragma unroll\n'
_SY519='if(p.page==1)gather(std::true_type{});else gather(std::false_type{});\n'
_SB519='const int r0 = 16*w+g, r1 = r0+8, col = 2*t;\nfloat scores[NK][4] = {};\n'
_SP520='p.pf_g=pf_g->data_ptr<float>();p.pf_rsum=pf_rsum->data_ptr<float>();}\n'
_SX520='asm("lop3.b32 %0,%1,0x03f003f0,0x64006400,0xea;":"=r"(v):"r"(word));\n'
_SP291='} else {\n{const float invl=p.inv[lane];\n'
_SY520='template<bool PAGE1,bool TP8,int FA=0,bool EVF=false,bool V32=false>'
_SX97='asm volatile("ld.global.nc.f32 %0,[%1];'
_SB520='TILE_STAMP(j-1,9);mb_arrive(bars+(2*RAW_STAGES+HALF_STAGES+hs_)*8);'
_SP521='static void launch_vd(const cx64::Params& p, cudaStream_t stream) {\n'
_SB159='const __nv_bfloat162 value = '
_SX521='asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;'
_SX291=' int job; unsigned go; int seq[NCONS];'
_SY97='normed = round_bf16(normed);\n'
_SY521='__global__ void tiny_finalize(const __grid_constant__ Args args) {'
_SB521='  uint32_t a=0;\n#pragma unroll\n  for(int i=0;i<4;++i)\n#pragma unroll\n'
_SP522='C10_CUDA_CHECK(cudaLaunchKernelEx(&c0, tiny_phase8_joined, a)); }'
_SY291='#else\nif (args.mode & 1) run_range<0>('
_SX522='torch::Tensor,torch::Tensor,torch::Tensor,double,double,int,int);\n'
_SY522=' wait_go(f.pf&4);\n #pragma unroll\n for(int d=0;d<D;d++)if(d<steps){\n'
_SP305='int w, int lane, float (&acc)[NTMAX][4], unsigned* tcnt, int tseq'
_SX305='h = 0; h < 4; ++h) {\nconst uint8_t* ph = p + (h / 2) * ITEM_BYTES;\n'
_SB164='else pt_s[i]=0;\n}\n}\ncp_async_commit();\n'
_SY305='const unsigned changed=__ballot_sync(0xffffffff,xl>ml || xh>mh);\n'
_SP165='%0;" :: "n"(KB_PR));\n    if(nseg>0) {\n'
_SB305='        first.t=next.y;first.e=next.z;first_info=uinfo(first.s);\n'
_SX165='asm volatile("ld.shared.b32 %0, [%1];'
_SY165='Q::SMEM));\ncudaLaunchConfig_t cfg={};\n'
_SP306='const int r=(tid-128)>>2,c=tid&3,j=r>>3,h=pair*16+head*8+(r&7);\n'
_SB165='    auto rescale=[&](float2 alpha) {\n'
_SX306='if (g == 0) { red[32+8*w+col] = den0; red[32+8*w+col+1] = den1;'
_SX100='const auto* pp = mem+j*512;\n'
_SY306='p.N/16*p.S);cfg.blockDim=dim3(32*NG);cfg.dynamicSmemBytes=bytes'
_SP166='(const __grid_constant__ CUtensorMap xm,P p){kbody<MT>(xm,p);}\n'
_SB306='asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");\n'
_SY100=' else go(dlbnd::kernel<CC, NN, SE>);'
_SB48='namespace snode2_m218 {'
_SP307='auto entry=pm_evict_mode?pm_att::flat_evict:pm_att::flat_main;'
_SX307='S.tail_code = nsl * ITEMS_A + (nsl - S.ntail) * (RT_B * KCH);\n'
_SY307='return (uint64_t)((rows >> 4) & 0x3FFF) | ((uint64_t)1 << 16)\n'
_SX166='for (int c00 = blockIdx.x * 16; c00 < H; c00 += 2 * G * 16) {'
_SY166='__global__ void __launch_bounds__(256, 2) tiny_phase8_joined('
_SB307='float merge_inv[2] = {}, merge_lse[2] = {};\nfloat out[4] = {};\n'
_SP308=' attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;'
_SX308=' cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = smem;'
_SY308='verify_small_m218::SMEM_BYTES));\nconfigured[use_static]=true;\n'
_SB308='x))*p.sm*LOG2E*ks);\nqs[(w+4*qi)*64+2*lane+1]=__float2half_rn('
_SB166='    int incl=wv;\n#pragma unroll\n    '
_SP309='  C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel,'
_SB100='if(e)return e;*clusters=0;\n'
_SP101='d = 4; d <= 16; d <<= 1) {\n'
_SP167='if (tok + 1 < n) row0[RPITCH] = v1;'
_SX167=': "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n'
_SX309=',c10::optional<torch::Tensor>,c10::optional<torch::Tensor>);'
_SY60='}  // namespace s9lq'
_SY167='__shared__ __nv_bfloat16 nws[256];\n'
_SB167='int64_t verifykb_ok(int64_t dev) {\n'
_SY309='z.sign=__ldg(reinterpret_cast<const unsigned*>(q+320)+tid);'
_SP168='sc0 + s * (PAIR * SC_ITEM_BYTES) + SC_ITEM_BYTES), o, acc);'
_SX168='template <int C, int NT, bool STREAM_EARLY, int PDM_XM = 0>'
_SX101='const __nv_bfloat162* h = '
_SB309='float xl=fmaxf(fmaxf(xls[0],xls[1]),fmaxf(xls[2],xls[3]));\n'
_SP310='float xh=fmaxf(fmaxf(xhs[0],xhs[1]),fmaxf(xhs[2],xhs[3]));\n'
_SX310='asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;'
_SY168='asm volatile("fence.proxy.async.shared::cta;":::"memory");'
_SY310='const cuuint32_t es[4]={1,1,1,1};\nfor(int nt=1;nt<=8;++nt){\n'
_SB310=':"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;\n'
_SY101='for(int i=0;i<16;i++)v[i]='
_SB101='template<int STAGES,int PRODUCERS=256> void launch_abfull'
_SP311='#if MOE_GATHER\n#if MOE_WG\nconst int npw = (wsl.n + 7) & ~7;'
_SB168='mbar_arrive(smem_u32(&tq.empty));\n'
_SP49='   #pragma unroll\n'
_SP102='float si = 0.f, co = 1.f;\n'
_SX311='void dl_bfm_set_pdl(int64_t on) { dl_bfm_pdl = (int)on; }'
_SY311='__syncwarp();\nif (lane == 0) mbar_arrive(ready0 + 8 * s);\n'
_SB311=': "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n'
_SP169='auto kern=asres_m218::kernel<16>;'
_SP312='if(HN){\nconst float vs=*p.vs;\nconst int j=tid/16,c=tid%16;\n'
_SB75='          }\n        }\n'
_SB60='":::"memory");\n#endif\n'
_SX312='if (cjq_sm) {\nif (tok < n) cjq_sq[tseq & 1][w][tok] = s0;\n'
_SY312='wait<0>();TILE_STAMP(0,5);mb_arrive(bars+RAW_STAGES*8);'
_SX169='          const int kb=cu.t*128;\n'
_SX102='n<4;++n) for(int e=0;e<2;'
_SY169='accum[2 * p], accum[2 * p + 1]);\n'
_SB169='template <int C, int NT, bool STREAM_EARLY, int XM = 0>'
_SY102='void boundary146_prewait('
_SB312='o[4*n+1]*=alpha.x;o[4*n+2]*=alpha.y;o[4*n+3]*=alpha.y;'
_SP313='afence(a);if(tid==0)mbar_arrive(empty+((it-1)%NS)*8);}\n'
_SX313='else{sls[st-4]+=(a+bb)+(e+f);shs[st-4]+=(c+d)+(gg+h);}\n'
_SY2='#pragma unroll\n    '
_SP170='uint32_t full0, const LaneOff& L'
_SY313="   // the ids this call used -> the layer's ids output\n"
_SB313='\\n" : "=r"(e16_v) : "l"(args.topk_ids + r) : "memory");'
_SX170='abfull_pipe_kernel(const __grid_constant__ Params p) {'
_SX49='__syncthreads();\n}\n'
_SY170=', ws0 + (size_t)i * ITEM_BYTES,\n'
_SP314='x))*p.sm*LOG2E*ks);\nqs[w*64+2*lane+1]=__float2half_rn('
_SX314='if (g == 0) { red[8*w+col] = m0; red[8*w+col+1] = m1;'
_SY314='if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {'
_SB314='if(lane==0)ln=__popc(ma)+__popc(mb);}__syncthreads();'
_SP315='const int nf = S.f_hi - S.f_lo;\n'
_SP76='misc_s[tid] = thr;\n}\n'
_SB170='nws[(r - begin) * 16 + row]) : '
_SP171='#pragma unroll 1\nwhile (true) {\n'
_SB102='cfg.dynamicSmemBytes=sh;'
_SX171=' : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));\n'
_SP103='asm("ex2.approx.ftz.f32 %0, %1;'
_SX315='const uint64_t off=uint64_t(uint32_t(ix[16*it]))*rs;\n'
_SY315='if(st<4){sls[st]=(a+bb)+(e+f);shs[st]=(c+d)+(gg+h);}\n'
_SY171='if(p.coop) {\nvoid* args[]={&p};\n'
_SB171='cfg.attrs=&attr;cfg.numAttrs=1;'
_SX103='--expt-relaxed-constexpr'
_SP172='const int pl=seq+2*w, ph=pl+1;\n'
_SB315='scores[it][n][row*2+e]=v;mx[row]=fmaxf(mx[row],v);}\n'
_SP316='const int hp=r>>6,j=(r&63)>>3,h=pair*16+hp*8+(r&7);\n'
_SX316='__global__ void __launch_bounds__(128+PRODUCERS, 3)\n'
_SY316='const uint32_t kb=smem_u32(sm+slot_*32768+hp*8192);\n'
_SX172='      const int h=x.pair*2+hp;\n'
_SB316='uint64_t wgx_desc_add(uint64_t d, uint32_t off16) {\n'
_SP317='__global__ void __launch_bounds__(128+PRODUCERS, 2)\n'
_SX317='    asm volatile("{.reg .pred p; setp.ne.b32 p,1,0;'
_SY172='for (int q = tid; q < n * 512;'
_SY317='if constexpr(TRACE){if(it+D>=STEPS/2&&it<STEPS/2){'
_SB172='for (int e = tid; e < ncopies;'
_SB317='afence(b);if(tid==0)mbar_arrive(empty+(it%NS)*8);}\n'
_SP318='asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3},[%4];'
_SP173='}\np.units=seq.numel()*(hkv/2);\n'
_SX173='a.mode_hi = (int)(mode >> 32);'
_SX318='asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];'
_SY318='if(wide){unsigned rank=__popc(v.x&((1u<<lane)-1));'
_SB318='if (!MOE_W8 && !(args.mode_hi & 1)) {\n__syncwarp();\n'
_SP319='          unsigned src=(unsigned(page[u])<<7)+col;\n'
_SX319='uint32_t kf,unused,vf;\ncvt4_e4m3_f16(v8,vf,unused);\n'
_SY173='auto psum=[&](float2 alpha) {\n'
_SB173='const bool own=j==past_tiles;\n'
_SP174='\\n" :: "r"(dst), "l"(src) : "m'
_SX174='if ((h & 1) && r + 1 < end) {\n'
_SY174='if constexpr(!ONE)stamp(p,1);\n'
_SY319='if(tid<STAGES) { pipe_init(bars+tid*8,PRODUCERS);'
_SB319='sincosf(float(x.seq+(i>>5))*p.inv[i&31],&sn,&cs);'
_SP320='ss,step);\nfloat norm=rsqrtf(ss*(1.f/64.f)+1.e-5f);\n'
_SX76='cfg.blockDim=dim3(512);'
_SX320='inline CUtensorMap map(torch::Tensor x,int rows){\n'
_SY320='CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\n'
_SY76='void dl_route_parallel('
_SB320='":"=r"(v.x),"=r"(v.y):"l"(p):"memory");return v;}\n'
_SP321='  for(int d=0;d<D;d++)if(it+d+D<steps){head=next;'
_SX321=' if(int(blockIdx.x)<f.nr)router<RR,RR==4?1:2>(f);'
_SY321='"f"(merge_lse[0]), "f"(merge_lse[1]) : "memory");'
_SP61='}\nconsumer_bar();\n'
_SB174='__nv_bfloat162 r1 = __hmul2(*'
_SP175='__nv_bfloat162 r2 = __hmul2(*'
_SX175='__nv_bfloat162 r3 = __hmul2(*'
_SB321='#ifndef VERIFY_TIMELINE\n#define VERIFY_TIMELINE 0\n'
_SP322='      }\n      sl=(sls[0]+sls[1])+(sls[2]+sls[3]);\n'
_SX61='#include <cuda_fp16.h>\n'
_SX322=' [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(sz) '
_SY322='const int n=i>>1,e=i&1,key=8*n+2*t+e,pos=kb+key;\n'
_SY175='j<RING&&j<count;++j)issue(j);'
_SB175='if(D>>8){p.pf=(const char*)w.data_ptr();'
_SB2='C10_CUDA_CHECK(cudaFuncSetAttribute('
_SP176=': "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39])'
_SP38=', b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);\nif constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + '
_SP5='__global__ __launch_bounds__('
_SX176='*reinterpret_cast<uint2*>(p.out+size_t(i/64)*p.N+g*64+i%64)=make_uint2(*reinterpret_cast<unsigned*>(&a),*reinterpret_cast<unsigned*>(&b));\n'
_SB322="""moment_value.x *= weight.x;
moment_value.y *= weight.y;
}
const auto residual = residual_terms[pack][pair];
const auto beta_value = beta_values[pack][pair];
const fp32x2_t scaled_branch = {beta_value.x * moment_value.x, beta_value.y * moment_value.y};
values[pack][pair] = value;
branch_sum = fmaf(value.x, value.x, branch_sum);
branch_sum = fmaf(value.y, value.y, branch_sum);
cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
}
}
"""
_SX9='C10_CUDA_CHECK(cudaLaunchKernelEx(&c'
_SX5='reinterpret_cast<const uint'
_SP33='t, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);'
_SY176="""float2 gate={0.f,0.f};float scale=0.f;
if(tid<32){
const auto* gp=p.qkv+(size_t(b)*8+j)*p.stride+(p.hq+2*p.hk)*64+h*64+2*tid;
unsigned gb;asm volatile("ld.global.u32 %0,[%1];":"=r"(gb):"l"(gp):"memory");
asm volatile("ld.global.f32 %0,[%1];":"=f"(scale):"l"(p.vs):"memory");
gate=bf2(gb);gate.x=rcp(1.f+"""
_SY5='scalar_type()==torch::kFloat'
_SX38='(verifykb_m218::kernel<true,true,1,true'
_SP25='.scalar_type()==torch::k'
_SB176='TORCH_CHECK((branch.size(0)==1 || branch.size(0)==8) && branch.size(1)==8192 && (C==1||C==8),"MG184 boundary shape");\n'
_SB9='__global__ void __launch_bounds__('
_SP177='if(ef)bulk_g2s_hint(dst,wst(it),4*CB,full+it*8,policy_evict_first());else bulk_g2s(dst,wst(it),4*CB,full+it*8);\n'
_SP20='verifykb_m218::kernel<true,true'
_SY103='C10_CUDA_CHECK(cudaLaunch'
_SX7='(const __grid_constant__ '
_SX177='TORCH_CHECK(branch.is_contiguous() && stream.is_contiguous(),"MG157 contiguous inputs");\n'
_SP323='const float a=ex2(s[8*st]-offl),bb=os4_exp::ex2_lea_sn(s[8*st+1]-offl),c=ex2(s[8*st+2]-offh),d=os4_exp::ex2_lea_sn(s[8*st+3]-offh);\n'
_SX323='auto kern = (cidx == 2) ? abfull_pipe_kernel<1,STAGES,false,PRODUCERS,2> : ((cidx == 1) ? abfull_pipe_kernel<1,STAGES,false,PRODUCERS,1> : abfull_pipe_kernel<1,STAGES,false,PRODUCERS,0>);'
_SB103='for(int h=0;h<4;h++)tma_x2d(dst+XO+h*MT*128,&xm,(kst0+4*it+h)*64,0,full+it*8);\n'
_SY323='auto kern = (cidx == 2) ? asres_m218::kernel<16, 2> : ((cidx == 1) ? asres_m218::kernel<16, 1> : asres_m218::kernel<16, 0>);'
_SB323=""" } while (0)
if (stream_early) {
if (C == 8) BX_GO(8, 128, true); else if (C == 4) BX_GO(4, 256, true);
else if (C == 2) BX_GO(2, 512, true); else go(dlbnd::kernel<1, 1024, true>);
} else {
if (C == 8) BX_GO(8, 128, false); else if (C == 4) BX_GO(4, 256, false);
else if (C == 2) BX_GO(2, 512, false); else go(dlbnd::kernel<1, 1024, false>);
}
#undef BX_GO"""
_SB76='cudaLaunchKernelEx(&cfg,'
_SP104='f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31'
_SP324="""
fp32x2_t normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
if (has_pre_weight) {
const auto weight = cast<fp32x2_t>(weight_v[pair]);
normalized.x *= weight.x;
normalized.y *= weight.y;
}
output_values[pair] = cast<bf16x2_t>(normalized);
if constexpr (kHasRouter) router_values[part][lane] = normalized;
}
output_values.store(out, index);
"""
_SY177='}else __stcg(reinterpret_cast<float4*>(p.ws+size_t(blockIdx.x)*MT*64+i),v);\n'
_SY11=']=attn_m218::globaltimer();'
_SP10='cudaLaunchAttribute attr'
_SB177='z=0;z<2;++z){int r=split+((tid>>5)+8*z)*C;if(r<64){float mx=-INFINITY;\n'
_SP178='auto value = cast<fp32x2_t>(branch_values[pair]);\nif constexpr (kPostWeight) {\nconst auto weight = cast<fp32x2_t>(post_weights[pair]);\npost_w[pack][pair] = weight;\n'
_SX14='reinterpret_cast<float4*>('
_SB22='wgmma.mma_async.sync.aligned.m64n'
_SX178='static int dl_cx_qp_pol = 0, dl_cx_qp_carve = -1, dl_cx_qp_trig = 0;\n'
_SY15='asm volatile("ld.global.'
_SX324=' else if (xm == 3) go(dlbnd::kernel<CC, NN, SE, 3>); else if (xm == 4) go(dlbnd::kernel<CC, NN, SE, 4>);'
_SX13='__shfl_sync(0xffffffffu,'
_SX25='"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w'
_SY324='const auto residual = residual_terms[pack][pair];\n'
_SB324='const auto beta_value = beta_values[pack][pair];\n'
_SB28='reinterpret_cast<unsigned*>('
_SP325="""#ifdef ATTN_CLUSTER_OK
if(C==8) {
cfg.gridDim=dim3(8*p.num_rows);cfg.blockDim=dim3(128);
attrs[cfg.numAttrs].id=cudaLaunchAttributeClusterDimension;
attrs[cfg.numAttrs].val.clusterDim.x=8;attrs[cfg.numAttrs].val.clusterDim.y=1;
attrs[cfg.numAttrs].val.clusterDim.z=1;++cfg.numAttrs;
"""
_SX104='*reinterpret_cast<const '
_SY178='if constexpr (kPostWeight) post_weights = mg159_post_pf[pack];\n'
_SY61='template<int MT>void launch(CUtensorMap xm,P p,cudaStream_t st'
_SB12='asm volatile("bar.sync 1'
_SP23='torch::Tensor x, torch::Tensor '
_SX325='args.inter[(size_t)(route0 + tok) * I + st * 8 + g] = os6_swiglu_bf16(gt * gain, up * gain);\n'
_SY325='const float e=ex2(s[8*st+4]-offl),f=os4_exp::ex2_lea_sn(s[8*st+5]-offl),gg=ex2(s[8*st+6]-offh),h=os4_exp::ex2_lea_sn(s[8*st+7]-offh);'
_SB325='const fp32x2_t residual = {alpha_value.x * stream_value.x, alpha_value.y * stream_value.y};\n'
_SB178='residual_sum = fmaf(residual.x, residual.x, residual_sum);\n'
_SP179='residual_sum = fmaf(residual.y, residual.y, residual_sum);\n'
_SY104='reinterpret_cast<void*>(verify'
_SB18='cudaClusterSchedulingPolicy'
_SP19='p.tl[int64_t(blockIdx.x)*12'
_SX179='if(i&1)sy=fmaf(next,next,sy);else sx=fmaf(next,next,sx);\n'
_SB104='pipe_kernel<1,STAGES,false,PRODUCERS'
_SP326='const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);\n'
_SY49=': "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "'
_SB61='(int* regs,int* blocks,int* clusters){auto fn=bfm_core_'
_SX326='if(scale){if(pdl)run(dense146::row<true,true>);else run(dense146::row<true,false>);}\n'
_SY179="""[part][lane];
auto alpha_value = gate_a;
auto beta_value = gate_b;
if constexpr (kGate) {
if (channel_wise) {
alpha_value = """
_SB179='const int cidx = (arm >= 2) ? 2 : (arm == 1 ? 1 : 0);\n'
_SP180='const bool active_br = !kSliced1024 || (index < 128);\n'
_SB21='\n  #pragma unroll\n  for(int '
_SP105='const int sm=SMEM+(p.cl?16+(p.S-1)*MT*256:0);'
_SB15='=__shfl_sync(0xffffffff,'
_SX180='pre_n = min(min(pre_k, stages), range_size(S, cp));\n'
_SY326='new_stream.is_contiguous() && stream.scalar_type() == torch::kFloat32 && (C == 1 || C == 2 || C == 4 || C == 8));'
_SY180='template<int M,int K,int C,int ROW,int WARPS,int D,int CODEC,int HEADER,int XMODE,int RED,bool ROUTER,bool TRACE'
_SY38='].val.clusterSchedulingPolicyPreference'
_SX105='.mbarrier::complete_tx::bytes.L2::cache_hint [%0],'
_SB326='TORCH_CHECK(branch.is_contiguous() && stream.is_contiguous()'
_SX20='reinterpret_cast<uint32_t*>('
_SP62='=reinterpret_cast<const '
_SY105=');if(e)return e;\ne=cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,fn,'
_SB49='createpolicy.fractional.L2::evict_'
_SP327='if constexpr (kHasRouter) router_values[part].store(router, float_index);\n'
_SB180='tiny_phase8_body<1, true, true>(args, &routes);\n'
_SB38='.scalar_type() == torch::kFloat'
_SP181='s[0] = s0.x; s[1] = s0.y; s[2] = s0.z; s[3] = s0.w; s[4] = s1.x; s[5] = s1.y; s[6] = s1.z; s[7] = s1.w;\n'
_SX181='asm volatile("{\\n .reg .pred done;\\n ASRX_%=:\\n '
_SX327='const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* new_stream; float* router;'
_SY327='const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;\n'
_SY181='mbar_arrive_expect_tx(full0 + 8 * st, PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)(MOE_WG'
_SP39=' + sub * (STAGE / PAIR) + ITEM_BYTES'
_SY25='__shfl_xor_sync(0xffffffffu,'
_SB25='__nv_bfloat16* __restrict__ '
_SP22='std::atoi(std::getenv("OS'
_SB327='su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n'
_SP328='const auto stream = static_cast<const fp32_t*>(params.stream) + base;\n'
_SX328='static_assert(kPrefetchWeights, "MG159 independent-operand staging");\n'
_SY328='C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_joined_p4));\n'
_SB328='const uint32_t l6 = w << 6;\nconst uint32_t a0 = w & M0;\nconst uint32_t a1 = (w << 4) & M0;\nconst uint32_t a2 = (l6 ^ (w >> 2)) & M0;\nconst uint32_t a3 = (l6 ^ __funnelshift_r(w, w, 6)) & M0;'
_SX33=', acc[r][t]);\nacc[r][t] = fmaf(w'
_SB181='if(i&1)sy=fmaf(x,x,sy);else sx=fmaf(x,x,sx);\n'
_SP50='attn_m218::cp_async16(smem_u32(sm+slot*'
_SX23='\n #pragma unroll\n for(int '
_SP77='CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_'
_SB105=',%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, '
_SX62='asm volatile("wgmma.wait_group.sync.aligned '
_SP26='reinterpret_cast<uint8_t*>('
_SP329='.shared::cluster.global.mbarrier::complete_tx::bytes'
_SX50='\nasm volatile("bar.sync '
_SP182='done,[%0],0,%1;\\n @!done bra ASRX_%=;\\n}\\n"\n'
_SX329='if(p.N>=4096&&threadIdx.x==512)asm volatile("prefetch.tensormap [%0];"::"l"(&xm):"memory");'
_SY329='" :: "l"(p.stream + (size_t)row * H + (size_t)rank * (H / C)), "r"(H / C * 4) : "memory");'
_SP106='asm volatile("membar.cta;" ::: "memory");\n'
_SX182='(\nconst __nv_bfloat16* branch,const float* residual,__nv_bfloat16* output,float* updated,'
_SB329='if(MT==8)launch<8>(xm,p,st);else if(MT==16)launch<16>(xm,p,st);else launch<32>(xm,p,st);'
_SP330='BF4 branch_values[Packs],pre_values[Packs],post_values[Packs];'
_SX106='(skip_w ? 0u : (uint32_t)ITEM_BYTES)'
_SX77='cudaLaunchAttributePreferredSharedMemoryCarveout;'
_SY62='mbarrier.try_wait.parity.shared::cta.b64 '
_SX39='>(rx,b00,b10,b01,b11,sel0,sel1);'
_SP29='asm volatile("cp.async.bulk'
_SY39='__cvta_generic_to_shared(p)'
_SX330='TORCH_CHECK(C==1,"MG157 clusters require the Hopper build");\n'
_SY50='ldmatrix_x4(lb4 + np * 16 * BROW + '
_SX26='asm("prmt.b32 %0,%1,%2,0x'
_SB50='g(reinterpret_cast<const '
_SY330='if (has_pre_weight) pre_w_pf[pack].load(pre_weight, index);\n'
_SY182='const int split=blockIdx.x%C,unit=blockIdx.x/C;'
_SY77='PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("'
_SB39='.scalar_type() == at::kBFloat16'
_SB330='sglang::mg159_norm_residual_cluster<8192,128,8,PDL,true,false,true,false,true>,p));'
_SB62='C10_CUDA_CHECK(cudaDeviceGetAttribute(&'
_SB182='residual_terms[pack][pair] = residual;\n'
_SP51='*reinterpret_cast<uint2*>('
_SX29='asm volatile("{.reg .pred '
_SY33='asm volatile("cp.async.wait_'
_SY106='.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};'
_SP331=' + (size_t)row * H + (size_t)rank * (H / C)), "r"(H / C * '
_SX331='uint32_t a3;\nconst uint32_t hi = w >> 6, lo = (w << 2) & 0x80C080C0u;\nasm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(a3) : "r"(hi), "n"(0x01000100u), "r"(lo)'
_SY331='mg159_alpha_pf[pack][part].load(alpha_ptr, float_index);\n'
_SP40=' * args.rcap + sl.route0 + tok'
_SX40=', bq[0], bq[1], bq[2], bq[3]);'
_SP63='template<int MT,int NR=0,bool ER=false'
_SX51='(VERIFY_TIMELINE && p.tl && tid=='
_SB331='new_stream_values[part].store(new_stream, float_index);\n'
_SB77='template <int LMAX, int STAGES, bool CLUSTER'
_SX63='cudaFuncSetAttribute(kernel'
_SP183=' && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0)'
_SP332='new_stream_values[part].store(new_stream, float_index);'
_SX183='bfm_core_2::kernel<1,1024,1,64,16,1,3'
_SX332='const auto& stream_values = mg159_stream_pf[pack];\nconst auto& alpha_values = mg159_alpha_pf[pack];\nconst auto& beta_vector = mg159_beta_pf[pack];\n'
_SY183='prior[p][i]=next;components[i]=next;\n'
_SB106='], const uint64_t (&aa)[2], const uint64_t (&bb)[2]) {\n'
_SB183='reinterpret_cast<const __half'
_SY40='c10::optional<torch::Tensor> '
_SP184='BF4 branch_values[Packs],pre_values[Packs];'
_SY332='C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase'
_SB332='tiny_phase8_body<0, true, true, true>(args, &routes);\n'
_SP333='const __grid_constant__ CUtensorMap '
_SX333='void cx_set_pdl(int64_t on) { dl_cx_pdl = (int)on; }\n'
_SB33='2*(RAW_STAGES+HALF_STAGES)'
_SX184='<8192,128,8,PDL,true,false,true,false,true'
_SY333=' : sc0 + s * (PAIR * SC_ITEM_BYTES)), o, acc);\nif (PAIR == 2) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE + STAGE / 2, (MF_LOCAL ? '
_SB40='=os4_exp::ex2_lea_fma(s[8*st'
_SP41='uint32_t b0, uint32_t b1) {\n'
_SY184='mbar_arrive_expect_tx(full0 + 8 * '
_SY63='CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, '
_SX41='torch::Tensor,torch::Tensor'
_SY41='reinterpret_cast<__half2*>('
_SB41='][4], const uint64_t (&ds)['
_SP42='      const __nv_bfloat16* '
_SB626=',%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,'
_SP107=') ? asres_m218::kernel<16, '
_SY51='CU_TENSOR_MAP_L2_PROMOTION_'
_SB51='\n__syncwarp();\nif (lane == 0) '
_SX42=', b[NT-1][0], b[NT-1][1]);\n'
_SB184='cx64::Params q = p; q.trig_early = dl_cx_qp_trig;'
_SX107='k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7'
_SB333='compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE'
_SY107='template <int PH, bool JOINED, bool EARLY = false'
_SP334='const float next=fmaf(gate[p][i],x,prior[p][i]);\n'
_SX334="""BF16Vec output_values;
BF16Vec weight_v;
F32Vec new_stream_values[kFParts];
F32Vec router_values[kFParts];
if (has_pre_weight) {
"""
_SB63='cfg.attrs = attr; cfg.numAttrs = '
_SB107=' = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + ('
_SP185=') {\n__syncthreads();\nif (tid == 0) {\nfor (int r = begin; r < end;) {'
_SP34='v4.b32 {%0,%1,%2,%3}, [%'
_SX34='=(const __nv_bfloat16*)&'
_SY34='__shared__ __align__(8) '
_SX185='int n=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n,t8t::tail'
_SP108=': "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "'
_SX108=': "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3'
_SP52='template<int MT,int NG,int D'
_SX52='template<bool Scale,bool PDL'
_SY52='template<bool PAGE1,bool TP8'
_SP78=' * (1.f / H) + POST_NORM_EPS) : 0.f;\n'
_SY42='_medium_template_capacity'
_SP64='32.f32.e4m3.e4m3 {%0,%1,%2,%3},'
_SY334=': "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "'
_SX78='"{ .reg .pred p,yes; setp.ne.b32 p,%'
_SY185='cudaLaunchAttributeClusterDimension;'
_SB42='\nif constexpr(STAMP){if(t'
_SB185='r[0]=a4.x*s4.x;r[1]=a4.y*s4.y;r[2]=a4.z*s4.z;r[3]=a4.w*s4.w;}'
_SY108='#if MOE_HELPER\n} else if (warp == NWARP + 1)'
_SX64='(uint32_t dst, const void* src'
_SP186='k16.f32.bf16.bf16 {%0,%1,%2,%3'
_SX186='b)*p.max_pages+(p.lg_page>=0 ? pos>>p.lg_page : pos/p.page)]'
_SB108='tiny_phase8_body<0, true, true'
_SP109='cudaLaunchConfig_t cfg={};cfg.gridDim=dim3('
_SX109='.is_contiguous() && out.is_contiguous() && '
_SY109='p.out[((size_t)b*8+j)*ng_hq*64+qh*64+2*lane'
_SY186='            *dst=(pf.t<px.ntl && pos<px.seq) ? pt[int64_t(p'
_SB334='  int64_t total=int64_t(s.prefix[a.batch])+(a.batch-1)*400;'
_SP335=']), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])'
_SB52='=[&](float (&s)[64],int tl'
_SY78=' launch(dlglue::router_f32_kernel<'
_SB109='>(a,s,b,s.segments[k][1],s.segments[k][2],'
_SB186='TORCH_CHECK(x.is_contiguous()'
_SX335='a[j]=(row<N&&k<K)?ld4(static_cast<const char*>(weight)+(size_t(row)*K+k)*(FP?4:2)):make_uint4(0,0,0,0);'
_SP110='_pv8(float (&d)[32], const uint32_t (&a)['
_SB78='+key*64+(cc^((key>>1)&3))*16)=k8;'
_SP187='// ---- kernels_ext/bf16_ldg/v14_hole_codec_stack.py: '
_SX110='new_stream_values[part][lane] = updated;'
_SP53='asm volatile("bar.arrive '
_SP79='(const void* p) { return '
_SY64='if(VERIFY_TIMELINE && (tid=='
_SY110='asm volatile("wgmma.fence.sync.aligned;"'
_SX53='reinterpret_cast<int*>(sm'
_SX79='run(dense146::row_prewait<false,'
_SX187='auto fn=p.cap?kernel<MT>:kernel_lb<MT>;'
_SB110='mg159_norm_residual_cluster'
_SY335='.lb4 = (uint32_t)(ITEM_BYTES + ((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);\n'
_SB64='(args.mode & (1 << 30)) && '
_SY79='v4.b32 {%0,%1,%2,%3},[%4];"'
_SP65='launch.template operator()<'
_SX65=']=xu_packet_load(raw_input,'
_SB79='PDLTriggerSecondary<kUsePDL>();'
_SP80='#include <sgl_kernel/utils.cuh>'
_SX80='=1;cfg.attrs=attr;cfg.numAttrs='
_SY187='constexpr int MISC_OFF = IDX_OFF + RAW_STAGES * 2 * '
_SY80='int tid=threadIdx.x,lane=tid&31'
_SP111='(__nv_bfloat16*)out.data_ptr(),'
_SY65='_set_pdl(int64_t on);\nvoid '
_SY53='if constexpr (SPEC_MODE '
_SB187='beta_values[pack][pair] = beta_value;\n'
_SX111='}\nuint32_t a[4];\ndequant8(word_of(cw, '
_SP188='[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"('
_SB65=') : "memory");\n}\n#endif\n'
_SB335='if (args.pre_w != nullptr && id.phase == 0) {   // posto_fold v06: per-token rmsnorm scale'
_SB80='torch::Tensor x,torch::Tensor '
_SP81='attn_m218::cp_async4(smem_u32('
_SY111='_set_pdl(int64_t on) { dl_'
_SX81='MOE_WIDE && MF_ALIAS_TABLES ? '
_SP66='if constexpr(!ONE)stamp(p,'
_SP336='gate.y=rcp(1.f+ex2(-gate.y*1.4426950408889634f));\n'
_SX66='(const void* p) {\nuint4 v;'
_SX188='asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t'
_SY188='(float* c, uint32_t a0, uint32_t a1, uint32_t a2,'
_SB188='"l"(ds[0]), "l"(ds[1]), "l"(ds[2]), "l"(ds[3]), "'
_SB111='*34+2+4*n+t)=__floats2half2_rn(o[4*n'
_SX336='static_assert(MOE_HELPER && !MF_LOCAL && !MF_DUP && !MOE_PAIR && !MOE_WIDE && !MOE_TINY'
_SP112='e>(x,w,y,nullptr,dl_q128_pdl);\nelse '
_SY336='struct P {const uint4* w;const unsigned* h;const uint16_t* raw;const __nv_bfloat16* x;'
_SB336='(\nconst __nv_bfloat16* branch,const void* residual,__nv_bfloat16* output,void* updated,'
_SX112='asm volatile("bar.sync 7,'
_SY81=' make_uint4(0u, 0u, 0u, 0u);\n'
_SP337='args.xn + ((size_t)(vt / (KCI/8)) * args.rcap + r) * RPITCH + (vt % (KCI/8)) * 8) = v'
_SY112='pair = 0; pair < kPairs; ++pair) {\n'
_SY66='    consumer_sync();\n    '
_SP189=')+uint32_t(key*64);\nconst uint32_t vt=smem_u32('
_SX337='else {if(pdl)run(dense146::row<false,true>);else run(dense146::row<false,false>);}'
_SB112='for (int q = 0; q < 4; ++q) '
_SY337='continue;\nconst int key=64*T+32*ks+8*(lane>>3)+(lane&7);\nconst uint32_t rv=smem_u32('
_SB81=',true>(p,batch,stream,true);'
_SP82=' = lds128_a(sct + o.scale + '
_SX189='asm volatile("st.relaxed.gpu.global.u32 [%0], '
_SY189=') {\nasm volatile("ldmatrix.sync.aligned.m8n8.x'
_SX82='bool kPostWeight,\nbool kGate'
_SB66='  for(int n=0;n<8;++n) {'
_SP67='for(int j=1;j<count;++j)'
_SX67='_cast<unsigned long long'
_SY67='tok_route[r] = (int16_t)'
_SB67='template<int TOK, int ST'
_SY82='int64_t,int64_t,int64_t,'
_SP113='__threadfence(); red_release_add('
_SX113='pre_values[p].u=weight2(pre+col);'
_SY113='] = tiny_ldg4<LH>(ph + o.code + ('
_SB189='BF16Vec branch_values;\nBF16Vec post_weights;\n'
_SB337='if constexpr (kPostNormIsInputScale) {\nvalue.x *= weight.x;\nvalue.y *= weight.y;\n'
_SB113='cfg.attrs = attr;\ncfg.numAttrs = '
_SP190='asm volatile("cp.async.cg.shared.global.L2::'
_SB82=') status=atrs_m218::launch<'
_SP83='.b)*p.max_pages+(lg_page>=0'
_SX83='warp * 16 + (lane >> 2) * 2'
_SP114='));\nfloat ss = xy.x*xy.x+xy.y*xy.'
_SP338='auto normed = values[pack][pair];\nnormed.x *= post_rstd;\nnormed.y *= post_rstd;\n'
_SX338='(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,\n'
_SY83='" :: "r"(bar) : "memory");\n'
_SX114=')^((r>>1)&3))*16)=make_uint4(qw['
_SY338='.val.programmaticStreamSerializationAllowed'
_SY114='=os4_exp::ex2_lea_sn_fma(s[8*st+'
_SX190=';\nconstexpr int HALF_BYTES = HALF_STAGES * '
_SY190=';\nconst int t0 = int(int64_t(ntiles)*split/'
_SB190='int w, int lane, float (&acc)[NTMAX][4]) {'
_SB83='PDLWaitPrimary<kUsePDL>();'
_SP191='const __nv_bfloat16* xx=p.x+size_t(token)*'
_SB338=',lane=tid%32,g=lane/4,t=lane%4;\nint split=blockIdx.x%C,unit=blockIdx.x/C,h='
_SP339='int hq, hkv, page, max_pages, window, splits, stride, lg_page, coop, units'
_SP84='producer_template_capacity'
_SX84='[na].val.sharedMemCarveout'
_SY84='const float* __restrict__ '
_SB114='sglang::b2_gate_norm<8192,'
_SB84='static_cast<const float*>('
_SP115='16.f32.f16.f16 {%0,%1,%2,%3},{%'
_SX191='args.inter[(size_t)sl * I + st * 8 + lane'
_SX339='wgx_desc_add(d0,(((ig*4+GK*g+q)/4)*(NT*8*128)+((ig*4+GK*g+q)%4)*32)>>4)'
_SY191='    const int sb=sinc-nsp;\n    usb[lane]='
_SY339='const uint32_t a3 = ((w >> 6) & 0x01000100u) | ((w << 2) & 0x80C080C0u'
_SX115='const uint32_t vb=smem_u32(sm+'
_SP85='(uint32_t addr, uint32_t '
_SX85='):"memory");}while(!done)'
_SY85=' + 7) >> 3) >= MF_HOT_MIN'
_SB85='), "r"(__float_as_uint(c['
_SY115=',PDL,true,true,false,true,true'
_SB115=' dst, const CUtensorMap* map, '
_SB191=' = p.page_table+(size_t)b*p.max_pages+(v'
_SP116=': return offsetof(w9sq::Args, '
_SP192='.f32 %0,%1;":"=f"(r):"f"(x));return r;}\n'
_SX192='qs[(w+4*qi)*64+2*lane]=__float2half_rn('
_SB339='scheduler_before(int hp,bool first) {\nif(hp)asm volatile("bar.sync 8,'
_SY192='constexpr int RAW_BYTES = RAW_STAGES * '
_SB192='template<bool PRODUCER,bool EVICT=false'
_SP340='sdq_triplet<512, ITEM_CODE_BYTES + 16>(st + o.code, st + o.scale, lb'
_SX116='attn_m218::cp_async_commit();'
_SP193='\nasm volatile("atom.relaxed.gpu.global.'
_SX340='for(int e=0;e<2;++e){int key=base+8*n+2*t+e;float v=(key>=thr&&key<'
_SY116='*reinterpret_cast<uint16_t*>('
_SB116=' = ld_acquire_cta_shared(rel_'
_SP117=' dl_bg_prefetch(p.pf, p.pfb);'
_SX193='extern __shared__ __align__(1'
_SX117='q128t::launch<80,4,8,8,false,'
_SY193='auto score=[&](float (&s)[32],int j) {'
_SB193='}\n#if __CUDA_ARCH__>=900\nasm volatile("'
_SP194='__half* dst=reinterpret_cast<__half*>('
_SY340='_BYTES : n0 * ((MOE_GATHER && !pre_direct) ? BROW : ROW_BYTES))));\n'
_SP86='__shared__ volatile int '
_SY117='p + ITEM_BYTES + o.scale);\n}\n'
_SX194=');\nconst float e=ex2(fmaf(s[8*st+4],sc'
_SX86=';\nconst __nv_bfloat16* x'
_SB340='].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;\nattr['
_SP341='if (lane == 0) red[warp] = ss;\n__syncthreads();\nfloat tot = lane < '
_SX341='sdq_triplet<0, ITEM_CODE_BYTES + 0>(st + o.code, st + o.scale, lb'
_SY194='const uint32_t rows = st + ITEM_BYTES'
_SB194='int64_t resident_capacity(int64_t c){'
_SB117='STREAM_EARLY) load_stream();'
_SP118=' g = lane >> 2, t = lane & 3'
_SY341='\nconst __nv_bfloat16* rsrc = (id.phase ? args.inter : args.xn) + '
_SP195='],const uint32_t (&a)[4],uint64_t db)'
_SX118='static_cast<__nv_bfloat16*>('
_SY118=']=fmaf(__uint_as_float(a[j].'
_SX195='pf_zero->numel() <= (int64_t)(32 * 25'
_SY195='>(x, w_raw, w_packed, y, (int)flags);'
_SB118='static_cast<const __half*>(p'
_SP119='        mb_arrive(RE(rs_));\n'
_SB195='hi = seq+1; lo = max(0,hi-p.window);\n'
_SX119='rows[];\n__shared__ float red'
_SP196='#elif MOE_GATHER\nargs.inter[((size_t)'
_SY119='tid;\nint* dst=indices+(next%'
_SB341=' r - slot * S.ra;\nreturn slot * ITEMS_A + off * S.rg;\n}\nconst int '
_SX196='wait<0>();mb_arrive(VE((j-1)%RING));'
_SP342='const uint4 raw=attn_m218::lds128(smem_u32(sm+(j%RAW_STAGES)*1'
_SX342='    for (int q = pre_n + lane; q < pre_n + ne && q < MAX_SLOTS'
_SB119='new_row = p.cache_loc[tok];'
_SP120='        mb_arrive(HE(hs_));'
_SX120='griddep_launch_dependents()'
_SY120='cp_async_mbar_arrive_noinc('
_SP627='("fence.proxy.async.global;'
_SY196='\nconstexpr int IDX_OFF = ANG_OFF + 2'
_SB196='const int next=j+RAW_STAGES;\nif(tid<'
_SP197='for (int i = 0; i < 4; ++i)'
_SB120='                           '
_SP121='*norm*attn_m218::sigmoidf_('
_SX121='direct) first_expect_weight'
_SX197=';\np.new_stream = new_stream.data_ptr'
_SY197='sector = 0; sector < 8; ++sector) {'
_SB197='__ldg(args.topk_ids + lane), start)'
_SY121='32 %0, [%1], %2;\\n" : "=r"('
_SY342='){const auto* src=p.qkv+(size_t)b*p.STR+p.HQ*64+h*64+2*lane;\n'
_SB342='%0;" :: "n"(PRODUCERS==256?32:40));\n#endif\nconst int ptid=tid-'
_SP198='tail_post(tq, w, lane, tail_job(TJ_'
_SX198='(const __nv_bfloat16*)x.data_ptr(),'
_SB121='vg_commit();\nif constexpr ('
_SP122='j = 0; j < 4; ++j) {\nconst '
_SY198='__shared__ TinyPhase8Table routes;\n'
_SB198='branch_values.load(branch, index);\n'
_SP199='\nconstexpr int ANG_OFF = NEW_OFF + '
_SX199=';\nLTCK(cublasLtMatrixLayoutCreate(&'
_SX122='      mma4_pv8(o,pp,dv,1);'
_SY199='"r"(mapa_shared(rxb,0)):"memory");'
_SB199='args.ybuf) + (size_t)r * H) + tid)'
_SP200='kbody(const CUtensorMap& xm,P p) {'
_SY122='__ballot_sync(0xffffffffu,'
_SX200='part = 0; part < kFParts; ++part) '
_SB122='*64+2*lane+1]=__float2half'
_SY200='branch.data_ptr()),stream.data_ptr'
_SP123='s+=__shfl_xor_sync(mask,s,'
_SB200='>(x,w_raw,w_packed,y,(int)flags); '
_SP201=' go(dlbnd::kernel<CC, NN, SE, XX, '
_SX123='alpha=make_float2(al,ah);\n'
_SX201='      mx=fmaxf(maximum,max4(mx));\n'
_SY123='];\natomicAdd(args.sumsq + '
_SB123=';\nasm volatile("ld.shared.'
_SY201=', j=jr>>3, h=pair*16+hp*8+(jr&7);\n'
_SP124=';\nasm volatile("" : "+r"(c'
_SX124=');\ncfg.dynamicSmemBytes = '
_SB201='));\ncfg.blockDim = dim3((unsigned)'
_SY124='}\nfloat a0 = 0.f, a1 = 0.f'
_SP343='BF4 value=branch_values[p];float4 out;\nfloat* components='
_SP202='mbar_init(empty0 + 8 * s, NWARP);'
_SB124='\n#pragma unroll 1\nfor(int '
_SX202=' mbarrier.test_wait.parity.shared'
_SX343=') {\nasm volatile("cp.async.ca.shared.global [%0], [%1], 4'
_SY202='_qp_set(int64_t, int64_t, int64_t'
_SB202='torch::Tensor part,torch::Tensor '
_SP203='const uint4 sc = lds128_a(st + o.'
_SX203='constexpr int NG=8,NT=256,MT=8,D='
_SX627='.shared::cta.b64 _,[%0];" :: "r"('
_SY343='        else copyw(dst, packed + ((size_t)nt * KSTEPS + '
_SB343='asm volatile("" :: "f"(merge_inv[0]), "f"(merge_inv[1]),'
_SY203='=maximum==-INFINITY?0.f:exp2fast('
_SB203='template<int C, int SPEC_MODE = 0'
_SP344='__syncwarp();\ntail_post(&tq, w, lane, id.kc + got != KCH'
_SP204='int kc=p.K/p.S,bytes=NG*MT*20*4;\n'
_SP125='mbar_arrive(full0 + 8 * s'
_SX125='>>1)&3))<<4)+4*t)), "r"(w'
_SY125='__shfl_up_sync(0xffffffff'
_SX204='\nconstexpr int NEW_OFF = Q_OFF + '
_SX344='.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};'
_SB125='        if(j<=2)KB_EV(si,'
_SP126='if (PH == 0 && JOINED && '
_SX126='.release.cta.shared::cta.'
_SY126='.acquire.cta.shared::cta.'
_SB126='ITEM_BYTES + (int)nmax * '
_SY204='->data_ptr<float>() : nullptr;\np.'
_SP127='s2+=__shfl_xor_sync(m,s2,'
_SX127='(size_t)stages * PAIR * ('
_SY344='LaneOff lo_off = lane_offsets(w, lane);\nlo_off.scale += '
_SB344='      for(int k=0;k<2;++k) {\n            unsigned vl[8],'
_SP345=' + base + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);'
_SB204='qs[w*64+2*lane]=__float2half_rn('
_SP205=' tiny_phase8_joined(Args args) {'
_SX345='mg159_beta_pf[pack][part].load(beta_ptr, float_index);\n'
_SX205='cp_async16(sbase + ITEM_BYTES + '
_SY205=');\n};\nauto pack_p=[&](float (&s)['
_SY345='\nint64_t attn_max_active_clusters(int64_t L, int64_t C)'
_SY127='<past_tiles) {\nconst int '
_SB205='xl*=score_scale;xh*=score_scale;'
_SP206='  int coop=0,sm_count=0,active=0'
_SX206='bool hot, uint32_t bar, int lane'
_SB345='const bool early = (tail & 2) != 0;\ntail &= 1;\nif (!tail'
_SY206='torch::Tensor pre,torch::Tensor '
_SB206=', base, dims, strides, box, es,\n'
_SP207='value.b[i]);\nif constexpr(Scale)'
_SP346=']), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15'
_SB127='extern "C" int bfm_run_2'
_SX346='const uint8_t* src = wp + (size_t)blockIdx.x * TILE;\n'
_SP128='smem));configured=true;}'
_SX207='const_cast<int*>(args.topk_ids)'
_SX128='C;++k){float* src=rx+(k*'
_SY207='.approx.ftz.f32 %0,%1;" : "=f"('
_SY346='j<past_tiles && pos<seq) ? pt[int64_t(b)*p.max_pages'
_SB346='float* red=(float*)(qs+16*64);\nint tid=threadIdx.x,w='
_SB207=' p.tl[(size_t)blockIdx.x * TL_N'
_SP347='uint64_t* bars = reinterpret_cast<uint64_t*>(tab + ('
_SX347='((n0 + 7) >> 3) >= 5 && ((n0 + 7) >> 3) >= hot_min) '
_SP208='__any_sync(0xffffffffu, '
_SY128='extern "C" int bfm_init_'
_SB128='moe_smem_bytes(int64_t n'
_SP129='float (&acc)[NTMAX][4], '
_SX208='cublasLtMatmulHeuristicResult_t'
_SY347='const float den = z ? den1 : den0;\nconst float inv = '
_SX129='m = std::getenv("OS2_M7_'
_SY208='else launch<32>(xm,p,st,ng_once'
_SY129='smem_u32(rx_s+ROWS*68);\n'
_SB347='const int M = (int)x.size(0), N = (int)out.size(1);\n'
_SB208='double,double,double,int64_t);\n'
_SP348='config.gridDim=dim3(264);config.blockDim=dim3(256);'
_SX348='float* part=ws+(int64_t(unit)*p.splits+split)*128*3'
_SP209='\nconst uint4* q=p.w+size_t(kb)*'
_SX209='doneA + id.slot * RT_A + id.rt'
_SY348='u = 0; u < UNROLL; ++u) {\nconst int k = k0 + u * NT'
_SB348=' = local_of(early8 ? poll_id8(args.topk_ids + lane'
_SY209='const uint32_t kb=smem_u32(sm+'
_SP349='at::cuda::getCurrentDeviceProperties()->major >= 9'
_SB209='lane == 0) nxt = claim0 + atom'
_SP210='+n]=globaltimer();};\nstamp(0);\n'
_SX349='s8_pack4(float x0, float x1, float x2, float x3) {\n'
_SB129='      }\n    };\n    auto '
_SX210='const int pre=min(steps,p.pre2'
_SY349='double post_eps,double pre_eps,bool scale,bool pdl'
_SY210='float(post_eps),float(pre_eps)'
_SB349='"r"(a[4][0]), "r"(a[4][1]), "r"(a[4][2]), "r"(a[4'
_SB210='}\n}\nauto moment_value = value;\n'
_SP350='if (code >= 0 && (hx_arm & 2) && !(hx_arm & 1)) {'
_SX350='asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];'
_SP211=': "l"(p), "r"(v) : "memory");\n'
_SY350=', const_cast<void*>(x), dims, strides, box, estr,\n'
_SB350='{xls[n%4]=fmaxf(xls[n%4],fmaxf(s[4*n],s[4*n+1]));'
_SX211='me<64) {   \n      const int r='
_SP351="void w9me_set_l2pf(int64_t ptr, int64_t bytes) {'"
_SY211=') * (1.f + (r - begin < 16 ? '
_SB211='asm("shf.r.wrap.b32 %0,%1,%1,'
_SP212='double qscale, double smscale'
_SX212='template<int R,int C,int MODE'
_SY212='smem_u32(irfull + b * 2 + hh)'
_SX351=' + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : 0)'
_SY351=',false>(args, id, sl, NT, got, w, lane, acc, te_'
_SB351='b = 0; b < 4; ++b) if (r0 + b * args.grid < nr) '
_SB212='else if (p.pf_l2 && tid == 0)'
_SP352=')v=ld4(p.raw+size_t(kb)*4096+J*1024+tid*8);\nelse '
_SX352='const bool e16 = (args.mode_hi & (1 << 27)) != 0'
_SP213=');tv+=__shfl_xor_sync(~0u,tv,'
_SX213='pc.data_ptr<int>(),s.data_ptr'
_SY213='torch::Tensor count,int64_t S'
_SB213='j] = __shfl_sync(0xffffffff,i'
_SY352=',"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])'
_SB352='first.b64 t1p,1.0;cp.async.bulk.shared::cluster.global'
_SP353='__expf(-gate.x));gate.y=rcp(1.f+__expf(-gate.y));\n'
_SP214='__global__ void __cluster_dims__(8,1,1)__launch_bounds__(NT,2)tail'
_SX353='if(pf_rsum.has_value()){TORCH_CHECK(pf_g.has_value()&&pf_g->numel()==p.N&&pf_rsum->numel()>=p.M&&pf_g->'
_SP130='const ItemId id = decode_code(S, code'
_SY86='cfg.attrs=attr;cfg.numAttrs='
_SY353='sglang::muse_spark_norm_residual_kernel<8192,256,PDL,true,false,true,false,true>'
_SB353='    const int pos=t*128+key;\n    return (t<x.ntl && pos<x.seq) ? pt[int64_t(x'
_SP354='hp+(LAYOUT==2?((col*D+2*d)^((hr&7)*8)):2*d));\npacked[d]=v.x;packed[d+1]=v.y;'
_SX354='vs,torch::Tensor out,int64_t hq,int64_t hk,int64_t splits,int64_t length)'
_SY354='  if(lane/4<p.M){const __nv_bfloat16* xx=p.x+size_t(lane/4)*p.K+(kb0+ng+'
_SX214='__builtin_expect(seq_real != seq, 0)) {\n'
_SY214='page==1 ? int64_t(ent) : int64_t(ent)*p'
_SB354='int64_t input_scale, int64_t C, int64_t stream_early, int64_t pdl, '
_SP355='ITEM_BYTES + (size_t)nmax * RB + (MOE_HELPER ? SC_ITEM_BYTES : 0))'
_SY26='TORCH_CHECK(branch'
_SB86='32,"MG157 input types");'
_SP87='__shared__ __align__(16)'
_SB214=', id.phase ? &args.tm_in : &args.tm_x,'
_SP215=' lane < TOPK && ((valid >> lane) & 1u)'
_SX215='LTCK(cublasLtMatrixLayoutSetAttribute('
_SX355='void dl_bfm(torch::Tensor w, torch::Tensor h, torch::Tensor raw, '
_SY355='alpha_values[part][lane];\nbeta_value = beta_vector[part][lane];\n}\n}\n'
_SY215=' = static_cast<const bf16_t*>(params.'
_SB355='out + (size_t)tok * N + ROWS * blockIdx.x + 4 * (tid & 3)) = *'
_SB215='kernel(const uint8_t* __restrict__ w'
_SP216='\nint64_t moe_occupancy(int64_t smem)'
_SX130=' ? pos>>lg_page : pos/page)'
_SX216='verifykb_m218::kernel<false,false>,'
_SP356=' = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);\n'
_SY216='0, id.kc + i + sub, full0 + 8 * s);'
_SB216=') void kernel(P p){ DL_BFM_ENTRY();'
_SY130='smem0 + s * STAGE + STAGE '
_SB130=';\n__shared__ float red[NW]'
_SP217='static bool attr=false;if(!attr){'
_SP131='cg.v4.f32 {%0,%1,%2,%3}, '
_SX217='\nconst int r0 = blockIdx.x * ROWS'
_SX356='b32 %0,[%1];" : "=r"(seq) : "l"(p.seq+b) : "memory");\n'
_SY217='*64+cc*16):make_uint4(0,0,0,0);\n'
_SB217='Params p) { DL_PDL_WAIT_ONLY();'
_SY356='] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);'
_SP218='max, int64_t stages, int64_t R)'
_SX218='=[&](float (&s)[64],int j,float'
_SY218='}\nif(p.pf&&!p.smj&&steps>pre) {'
_SX131=';\nstatic bool configured'
_SB356='<count;++j){\nconst int slot=j%RING,phase=(j/RING)&1;\n'
_SB218='float cjq_sq[2][NWARP][CHUNK];'
_SP357='+w/C)*68;\nuint32_t remote=mapa(smem_u32(dst),w%C);\n'
_SX357='out, int64_t ncols, int64_t pdl, int64_t trigger)'
_SY357=',CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)));\n'
_SB357='const uint32_t dst = smem_u32(smem + st * STAGE)'
_SP358='weight_v.load(pre_weight, index);\n}\n#pragma unroll\n'
_SX358=' = args.bank + ((size_t)wsl.e * EXPERT_ITEMS + ('
_SP219='),"r"(0x989680u) : "memory");'
_SX219='z[d]=load(p,tile0+ng+d*NG,t);'
class Weights(TypedDict):
 qkv_gate:torch.Tensor;o:torch.Tensor;attn_residual_gate:torch.Tensor;pre_ffn_norm:torch.Tensor;router:torch.Tensor;router_bias:torch.Tensor;pooler:torch.Tensor;pre_expert_norm:torch.Tensor;w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_expert_norm:torch.Tensor;unpooler:torch.Tensor;post_ffn_norm:torch.Tensor;ffn_residual_gate:torch.Tensor;next_pre_attn_norm:torch.Tensor
class Config(TypedDict):
 batch:int;q_len:int;tokens:int;hidden:int;num_q_heads:int;num_kv_heads:int;head_dim:int;page_size:int;window:int;rope_theta:float;qk_scale_factor:float;sm_scale:float;kv_scale:float;n_experts:int;top_k:int;local_experts:int
class Inputs(TypedDict):
 stream:torch.Tensor;attn_input:torch.Tensor;k_cache:torch.Tensor;v_cache:torch.Tensor;positions:torch.Tensor;cache_loc:torch.Tensor;cache_seqlens:torch.Tensor;cu_seqlens_q:torch.Tensor;scheduler_metadata:torch.Tensor|None;k_scale:torch.Tensor;v_scale:torch.Tensor;page_table:torch.Tensor;seq_lens:torch.Tensor;local_start:torch.Tensor;config:Config
HIDDEN=8192
D_EXPERT=4096
N_EXPERTS=256
TOP_K=8
LOCAL_EXPERTS=32
UNPOOL_SLICE=HIDDEN//8
SLICED_MAX_TOKENS=8
RMS_EPS=1e-5
POST_NORM_EPS=1e-8
FP8=torch.float8_e4m3fn
ROPE_THETA=500_000.0
ROUTER_MULTIPLIER=0.1767766952966369
ROUTE_EPS=1e-15
DL_ATTN8='auto'
SM_GATHER_MIN_T=128
SM_TINY_MAX_T=8
DL_PDL=1
DL_S2_MAX_T=16
DL_BFM={'o1','qkv_gate1','qkv_gate8'}
DL_ATCX={int(v)for v in(os.environ.get("DL_ATCX")if os.environ.get("DL_ATCX")is not None else "1,16,32").split(",")if v.strip()}
DL_Q128T=8
DL_ORES_MIN_T=33
DL_ORES_T1S=1
DL_RTMA={int(a):int(b)for a,b in(kv.split(":")for kv in(os.environ.get("DL_RTMA")if os.environ.get("DL_RTMA")is not None else "8:2").split(",")if kv)}
DL_RTMA_SL=1
DL_ATP8=1
DL_S9_OFF_T=set()
DL_PDL2=1
DL_PDL_TINY_MAX_T=8
DL_PDL_ATTN_MAX_T=100000
DL_GVS_TRIGGER=1
DL_PDL2_EXTRA={int(v)for v in(os.environ.get("DL_PDL2_EXTRA")if os.environ.get("DL_PDL2_EXTRA")is not None else "128,256").split(",")if v}
DL_PDL2_MAX_T=32
DL_PDL2_MIN_T=9
DL_BOUNDARY_IMPL='own'
DL_BOUNDARY_EARLY=1
DL_PF=1
_PF={"g":None,"rs":None,"ran":False}
DL_ROUTER_EARLY=set()
DL_BNDX=int(os.environ.get("DL_BNDX")or "1")
DL_BNDX_PF=0
DL_TAIL_EARLY8=1
CU_UNP=1
DL_CRS_SPLITS={}
DL_BND_BIG_C=0
DL_MG25_T8=0
DL_V1E8=2
DL_V1E=1
_V1E={"armed":False,"armed8":False}
_E16={"armed":False,"ptr":0,"buf":None}
DL_T1_ONE_NS=0
PL_RA=1
_H1R={"ra":False,"logits":None}
PL_EN=1
PL_ENT=1
PL_EN3=0
PL_E32=1
_H1N={"lw0":False}
PL_HL=1
DL_C12_PF=set()
DL_ATTN_PARSL=set()
DL_POOL8_NG=8
DL_TAIL_EARLY=1
DL_POOLROUTER_MIN_T=128
DL_ROUTER_F32_CFG={int(a):(int(b),int(c))for a,b,c in(kv.split(":")for kv in(os.environ.get("DL_ROUTER_F32_CFG")or "1:2:256,2:2:256,3:2:256,4:8:512,5:8:512,6:8:512,7:8:512,8:8:512").split(","))}
DL_ROUTER_F32_ROWS={int(a):int(b)for a,b in(kv.split(":")for kv in(os.environ.get("DL_ROUTER_F32_ROWS")or "1:2,2:2,3:2,4:2,5:2,6:2,7:2,8:2").split(","))}
DL_GVS_MIN_T=2
DL_GVS_MAX_T=8
DL_MOE_MODE={int(a):(int(b),int(c),int(d))for a,b,c,d in(kv.split(":")for kv in(os.environ.get("DL_MOE_MODE")if os.environ.get("DL_MOE_MODE")is not None else "16:16:2:3,32:16:2:2").split(",")if kv)}
DL_MOE_WG_NT=3
DL_MOE_L2PF=0.6
DL_MOE_L2PF_SMALL=0.15
DL_MOE_PAIR_MIN=0
DL_MOE_PMODE={int(a):(int(b),int(c),int(d),int(e))for a,b,c,d,e in(kv.split(":")for kv in(os.environ.get("DL_MOE_PMODE")if os.environ.get("DL_MOE_PMODE")is not None else "32:0:0:1:1").split(",")if kv)}
DL_MOE_PNMAX={int(a):int(b)for a,b in(kv.split(":")for kv in(os.environ.get("DL_MOE_PNMAX")if os.environ.get("DL_MOE_PNMAX")is not None else "32:16").split(",")if kv)}
DL_S9_E16=1
DL_S9_PRE=int(os.environ.get("DL_S9_PRE","3" if S51_A94_PLUS_ORESC else "2"))
DL_MOE_NMAX={}
DL_MOE_PLAN={}
DL_CLUSTER_POLICY=0
QP_C1=int(os.environ.get("QP_C1")or "0")
QP_C8=int(os.environ.get("QP_C8")or "0")
QP_V1=-1
QP_V8=44
QP_P1=int(os.environ.get("QP_P1")or "0")
QP_P8=0
QP_AP1=2
QP_AV1=-1
QP_AP8=0
QP_AV8=int(os.environ.get("QP_AV8")or "-1")
QP_AT1=0
QP_AT8=1
DL_CV16=48
DL_CV32=100
DL_GREEN_SMS=0
DL_ATTN_VBAL=1
DL_LT=1
DL_BG_PF=set()
DL_BG_ROUTER_MAX_T=32
DL_BG_MAX_T=16
SM_WIDE_MIN_T=128
DL_QKV='crs'
DL_BOUNDARY_CLUSTER=8
ROUTER_FP32_MAX_TOKENS=8
_SX624=((((_SB9+'512, 2) tiny_phase16(Args args) {\n')+_SY358)+_SY30+(_SX119+'[NCONS'))+_SX302+(((';\nif (lane < R) l = local_of('+_SB197+';\n')+_SX404+_SB587+'const int c = t_cnt[lane];\nint incl = c')+_SP242+_SB427+r"""}
__syncthreads();"""+_SB91+_SB428+_SP433+_SP90+'nt last_e = -1;\nfloat expert_sqsum = 0.f;\n'+_SB576+_SB374+_SB142+((_SY117)+_SP375))+_SY163+'e != last_e) {\n'+_SY172+' q += 512'+_SX163+(_SB237+r"""2"""+_SY139+_SY421+'1 < end) {\nconst int next = r + 1;\n'+_SP577+_SB390+_SB142+'n'+_SY117+'}\n'+_SY242+_SY237+'NCONS; ++w) { gt += red[w * 128 + ls * 4 + parity]; up += red[w * 128 + ls * 4 + parity + 2]; }\nif (tok < n) {\ngt'+_SB4+'gt * args.gs13[e])); up'+_SB4+_SY437+_SX19+_SX238+'NCONS; ++w) v += red[w * 128 + tid];\n'+_SX373+_SB4+_SX419+r"""__syncthreads();
}"""+_SX244+'256, 2) tiny_phase8(Args args) {\n'+_SY358+_SY30+(_SX119+'buf[2 * 8'))+_SX302+_SX375+_SP301+_SX593+_SX434+_SP90+_SP423+_SP100+'if (PH == 1) griddep_wait();\n'+_SY375+_SY163+_SP391+_SX163+_SP593+_SP100+_SB590+(r"""}"""+_SX244+'256, 3) tiny_phase8_thre'+_SX441+'cnt[NLOCAL], t_off[NLOCAL + 1], t_slot_e[NLOCAL], t_slot_of[NLOCAL];\n__shared__ int t_nsl;\n__shared__ int16_t t_route_tok[TINY_MAXM * TOPK], t_tok_route[TINY_MAXM * TOPK]'+_SY30+(_SX119+'[8'))+_SX302+_SX375+_SP301+_SX593+_SP433+_SP90+_SP423+_SP100+_SP375+_SY163+_SP391+_SX163+_SP593+_SP100+_SB590+(((_SX49+"""}
struct TinyPhase8Table {
int cnt[NLOCAL], off[NLOCAL + 1], slot_e[NLOCAL], slot_of[NLOCAL], nsl;
int16_t route_tok[TINY_MAXM * TOPK], tok_route[TINY_MAXM * TOPK];
};
""")+_SB0+('int poll_id8(const int* p) {\nint v;\nlong long t0;\n'+_SX188+'0));\nwhile (true) {\n'))+_SP21+(_SY231+('if (v >= 0) return v;\nlong long t1;\n'+_SX188+'1));\nif (t1 - t0 > 200000LL) {\n'))+_SX6+r"""
"""+_SP21+(_SY231+(("""return v;
}
__nanosleep(20);
}
}
"""+_SY107+'>\n')+_SY0+(_SY518+(_SX120+""";
constexpr bool early8 = JOINED && PH == 0 && EARLY;   
__shared__ TinyPhase8Table local_tables;
TinyPhase8Table& table = JOINED ? *joined_tables : local_tables;
int* t_cnt = table.cnt;
int* t_off = table.off;
int* t_slot_e = table.slot_e;
int* t_slot_of = table.slot_of;
int& t_nsl = table.nsl;
int16_t* t_route_tok = table.route_tok;
int16_t* t_tok_route = table.tok_route"""))))+_SY30+((_SX119+'buf[2 * 8 * 128], sq[128];\n')+_SY167)+_SB34+(';\nconst int M = args.M, R = M * TOPK;\n'+_SB231+('if ((!JOINED || PH == 0) && warp == 0) {\nint l = 255, l1 = 255;\nif (lane < R) l'+_SB348+') : '+_SB197+';\nif (lane + 32 < R) l1'+_SB348+' + 32) : ')))+_SP301+(('if (!JOINED || PH == 0) __syncthreads();\nif (!early8) {\n'+_SB296)+_SB91+_SP434+'const int total = t_nsl * (PH ? STRIPS_B : STRIPS_A);\nconst int '+_SX434+_SP90+('f (PH == 1 && JOINED && tid < 256 && begin + (tid >> 4) < end)\nnws[tid] = args.norm_w[((begin + (tid >> 4)) % STRIPS_B) * 16 + (tid & 15)];\nint last_e = -1;\nfloat gE = 0.f;\n'+_SB586+'const int st = begin'))+_SP100+(('if (PH == 1 && !JOINED) griddep_wait();\nif (early8) {   \nDL_PDL_ENTRY();\n'+_SB296)+_SB91+_SP434+_SY375)+_SY163+"""PH == 0 && JOINED && st == 0 && tid < n)
args.sumsq[route0 + tid] = 0.f;
if (e != last_e) {
gE = PH ? args.gs2[e] : args.gs13[e];
if (PH == 1 && JOINED) {
if (tid == 0) while (ld_acquire(args.part_cnt + sl) < STRIPS_A) __nanosleep(64);
"""+_SX49+_SY172+' q += 256'+_SX163)
_SY624=((_SP76+_SB23+_SP573+_SY18+r"""qraw[qi]);"""+_SY14+_SB246+_SY14+_SP238+_SY14+'x[i] *= inv;\nif (rope) {'+_SB11+_SP421+_SB11+_SP237+'if constexpr (LMAX > 1) {'+_SY14+r"""x[i]"""+_SB4+_SY441+_SB11+_SB236+_SX237+(_SY131+(_SB119)))+_SY591+r"""if (rope) {"""+_SB11+_SX420+_SB11+_SY417+_SB23+_SB23+_SB304+_SY623+(('for (int j = 0; j < my_tiles; ++j) {\n'+_SX391+_SY298+_SX405+_SB298+'pipe_arrive(bars+(STAGES+j%STAGES)*8);\n}\n'+_SX297+_SP232)+_SY70+_SX239+_SY70+_SB238+_SX12+_SP241)+_SY162+_SX301+_SB12+'4,256'+_SX591+r"""256"""+_SP591+(_SX590+_SB23+_SB421+_SY35+_SB420+_SX3+_SX589))
_SB624=(_SX623+r"""1"""+_SP599+(_SB137+_SY44+_SX423+(_SB358+r"""bx[s][0]=bx[s"""))+_SY164+_SB375+_SY391+_SY301+(('*ROW:M*ROW/C)*4*(C-1)):"memory");}}\n'+_SP376)+_SX22+r"""":"""+_SY420+_SB628+'uint4 v=bx[it+d][j/2];\n'+_SP359+_SY317+_SP92+'stamp<true>(p,4);}}\n}\nif constexpr(TRACE)'+_SP92+_SP429+_SY405+_SX376+_SP44+('\nif constexpr(RED==2){\n'+_SY376+_SX359+_SB405+_SX577))+_SY75+"""
}
__syncthreads();stamp<TRACE>(p,7);
}
}else{
"""+_SY359+_SB632+_SP406+_SB391+_SY75+_SY596+_SY75+'}}\nstamp<TRACE>(p,8);\n}\n}\n')
_SP625=_SB304+_SY623
_SX625=_SX623+r"""2"""+_SP599
_SY625=(_SB597+r"""K> """+_SY0+'wg_wait() { '+_SX62+'%0;\\n" :: "n"(K) : "memory"); }\ntemplate <int N> '+_SY0+'wg_mma(float* d, const uint32_t* a, uint64_t db);\ntemplate <> '+_SY0+r"""wg_mma<8"""+_SX48+'8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n'+_SX108+_SP60+r"""16"""+_SX48+(('16'+_SX107+'}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}')+_SX91+', "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7')+_SP60+r"""24"""+_SX48+'24'+_SX107+', %8, %9, %10, %11}, {%12, %13, %14, %15}, %16'+_SX99+_SP60+r"""32"""+_SX48+'32'+_SX107+', %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20'+_SX99+_SP346+_SP60+r"""40"""+_SX48+'40'+_SX107+', %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24'+_SX99+_SP346+']), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19'+_SP60+r"""48"""+_SX48+r"""48"""+_SX303+'}, {%24, %25, %26, %27}, %28'+_SX99+_SP164+_SP60+r"""56"""+_SX48+r"""56"""+_SX303+', %24, %25, %26, %27}, {%28, %29, %30, %31}, %32'+_SX99+_SP164+']), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27'+_SP60+r"""64"""+_SX48+r"""64"""+_SX303+', %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}'+_SX60+(('\n'+_SP108+'l"(db) ')+_SB44+(('64_t wgx_desc_add(uint64_t d, uint32_t off16) {\nreturn ((d >> 32) << 32) | (uint64_t)((uint32_t)d + off16);\n}\n'+_SX28)+_SY0+('run_range_wgh'+_SX338))))
_SB625=(('if(own || kb+95>=seq || kb<hi) {\n'+_SP0+r"""n=0;n<12""")+_SX595+((r"""12;++n) {
"""+_SX222+'xl*=sc_;xh*=sc_;\nfloat al=1.f,ah=1.f;\nconst unsigned changed=__ballot_sync(0xffffffff,xl>ml+4.f || xh>mh+4.f);\nif(changed) {\n'+_SY222+'const float nl=xl>ml+4.f?xl:ml,nh=xh>mh+4.f?xh:mh;\n'+_SB376+((_SP283+'\n')+_SP0+('st=0;st<6;++st) {\nconst float a=ex2(fmaf(s[8*st],sc_,-offl)),bb=ex2(fmaf(s[8*st+1],sc_,-offl)),c=ex2(fmaf(s[8*st+2],sc_,-offh)),d=ex2(fmaf(s[8*st+3],sc_,-offh)'+_SX194+'_,-offl)),f=ex2(fmaf(s[8*st+5],sc_,-offl)),gg=ex2(fmaf(s[8*st+6],sc_,-offh)),h=ex2(fmaf(s[8*st+7],sc_,-offh));\n'))+_SP377+(_SP0+r"""z=0;z<48"""))+_SX30+((_SX123+'TILE_STAMP(j,7'+_SY205+'48]) {\n')+_SP0+r"""z=0;z<48""")+_SX30+_SP0+'st=0;st<6;++st) {\npp[st][0]=pack_f16x2(s[8*st],s[8*st+1]);pp[st][1]=pack_f16x2(s[8*st+2],s[8*st+3]);\npp[st][2]=pack_f16x2(s[8*st+4],s[8*st+5]);pp[st][3]=pack_f16x2(s[8*st+6],s[8*st+7]);'+_SB45+(('};\n'+_SY173+'uint32_t l[6],h[6];\n')+_SP0+_SY251)+_SP15+r"""lq)),fh"""+_SP15+'hq));\n'+_SY268+'};\nauto rescale=[&](float2 alpha) {'+_SB29+(_SY87+_SB359+('int rs_=0,rp_=0,hs_=0,hq_=0;\nif(count) {\nmb_wait(bars+0*8,0);score(s,0,0);\n'+_SY312+('rs_=1%RAW_STAGES;rp_=(1/RAW_STAGES)&1;\nfloat2 alpha;softmax(s,0,alpha);pack_p(s);psum(alpha);\n}\n'+_SP67+' {\nTILE_STAMP(j,0);mb_wait(bars+rs_*8,rp_);TILE_STAMP(j,1);\nmb_wait(bars+(2*RAW_STAGES+hs_)*8,hq_);\n'))+_SP392+'float2 alpha;softmax(s,j,alpha);\nasm volatile("{.reg .b32 bid,sign; mov.b32 sign,%0; shr.u32 sign,sign,31; add.u32 bid,%1,sign; "\n"bar.sync bid,128; wgmma.wait_group.sync.aligned 0;}" :: "f"(s[47]),"r"(13+hp) : "memory");\n'+_SB520+'pack_p(s);psum(alpha);rescale(alpha);\n'+_SP582+('}\n'+_SX283))+_SB29+(_SX392+_SX348+'6;\n'+_SX232+'if(t==0){stg[rlo*36]=ml;stg[rlo*36+1]=ll;stg[rhi*36]=mh;stg[rhi*36+1]=lh;}\n'+_SY87+(r"""*"""+_SY8+_SB19+'stg+rlo*36+4)+8*n+2*t)='+_SP3+r"""o[4*n],o[4*n+1]);
*"""+_SY8+_SB19+'stg+rhi*36+4)+8*n+2*t)='+_SP3+'o[4*n+2],o[4*n+3]);\n}\n'))+_SY16+'asm volatile("bar.sync %0,128;" :: "r"(13+hp) : "memory");\nif((tid&127)==0'+_SB431+'+hp*64*36), "r"(smem_u32(stg+hp*64*36)), "n"(64*36*4'+_SB243+r"""}
"""+_SB3+'" ::: "memory");\nif((tid&127)==0)'+_SP29+'.wait_group 0;" ::: "memory");\n'+_SX10+(r"""80;");
}
"""+_SP360)))
_SP626=((r"""else *dst=0;
}
"""+_SB20+r"""" """+_SX421+'mb_wait(bars+'+_SB33+'*8,0);'+_SB124+'it=0;it<3;++it) {\nconst int e=tid+128*it,key=e>>2,c=e&3,hp=head,cc=c;\n'+_SX92+((_SX259+'*')+_SP2+(_SX483+'}\n'))+_SY16+(_SX360+(_SX283+'\n'))+_SB3+r"""" ::: "memory");
"""+_SB14+'80;");\n} else if(tid<256) {\n'+_SX10+(r"""32;");
"""+_SY360+'raw_ready(j);TILE_STAMP(j,6);\n'+_SX270+'if(j<past_tiles) {\n'+_SX377+_SP342+'2288+6144+key*64+c*16));\n'+_SY377+_SB360+r"""} else {
"""+_SX377+(r"""uint32_t f[8];
"""+_SP0+('z=0;z<8;++z)f[z]=key<8 ? *'+_SX5+'32_t*>(ns+512+key*64+cc*16+2*z):0;\n'))+_SB360+r"""}
""")+_SY16+(_SB377+('}\n'+_SX283+'\n'))+_SB3+r"""" ::: "memory");
"""+_SB14+r"""80;");
} else {
"""+_SB14+'176;");\nconst int ct=tid-256;\nconst int hp=head'+_SX240+(('float s[48],o[32];\nuint32_t pp[6][4] = {};\n'+_SP0+'z=0;z<48;++z)s[z]=0;\n')+_SX582+'const uint8_t* qb=qs'))+_SX594+(('48],int j,int slot_) {\n'+_SP0+r"""z=0;z<48""")+_SX30+((_SY209+'slot_*12288);\nuint64_t ds[2],qa[2];\n')+_SP0+'st=0;st<2;++st){ds[st]=desc8(kb)+uint64_t(2*st);qa[st]=desc8(smem_u32(qs))+uint64_t(2*st);}\n'+_SP0+r"""st=0;st<2""")+_SB31+_SB437+_SB29+_SX115+'RAW_BYTES+hslot_*12288);'+_SB29+r"""uint64_t ds[6];
"""+_SP0+r"""st=0;st<6"""+_SB144+r"""6;++st) {"""+_SB45+_SP0+r"""st=0;st<6"""+_SB31+_SP145+(r"""6;++st) {
"""+_SP0+(_SB263+'}'))+_SB29+("""};
auto softmax=[&](float (&s)[48],int j,float2& alpha) {
TILE_STAMP(j,6);
#pragma unroll
const float sc_=p.qscale*p.smscale*attn_m218::LOG2E*ks;
"""+_SB173+'const int kb=k0+(t0+j)*96;\n'+_SP172)))
_SX626=((r"""int w"""+_SY71+((' int'+_SP118+', n = sl.n;\n')+_SP378)+_SP48+_SX418+_SP48+_SY418+r"""128 + w * 8 + g"""+_SP48+'if (tok < n) {\nconst float gt'+_SB4+'acc[nt][0] * gsv)), up'+_SB4+('acc[nt][2] * gsv));\n'+_SB133+('args.inter[((size_t)id.rt'+_SP40+') * RPITCH + (col & 127')))+_SP594+((_SP196+'id.rt'+_SP40+' + 1) * RPITCH + (col & 127)')+_SX19+_SY57+r""" + 1) * I + col"""+_SX19+_SP419+'256 + w * 16 + g, h1 = h0 + 8;\n'+_SY227+_SP48+_SY590))
_SY626=(((_SY0+r"""tma_load_4""")+_SX440+r"""int c3"""+_SP93+r""".tensor.4d"""+_SX57+', {%2, %3, %4, %5}], [%6'+_SP248+(('c2), "r"(c3), "r"(bar'+_SB65)+_SX406)+_SP13+' [%1], 16;'+_SP174+_SY3+_SY120+'uint32_t bar) {\n'+_SB20+'\\n" :: "r"(bar) : "m'+_SY3+'fence_proxy_async_global() {\n#if MOE_TMA\nasm volatile'+_SP627+'\\n" ::'+_SX90+'griddep_wait() {\n#if MOE_TMA\nasm volatile("'+_SY28+'\\n" ::'+_SX90+_SX120+' {\n#if MOE_TMA\n'+_SB3+r"""\n" ::"""+_SX90+'consumer_bar() {\n'+_SB12+', %0;\\n" :: "n"(NWARP * 32) '+_SB44+(('4 lds128'+_SX66+'\n')+_SY155+('\\n" '+_SY49+'r"(smem_u32(p)))'))+_SB35+(('ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3'+_SY189+'4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n')+_SY0+'ldmatrix_x2(uint32_t addr, uint32_t& r0, uint32_t& r1'+_SY189+'2.shared.b16 {%0,%1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(addr));\n}\n'+_SY0+('mma_bf16'+_SY188+' uint32_t a3,\n'+_SP41))+_SY89+(r"""\n"
"""+_SY232+': "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))'))+_SX598+('int ld_acquire(const int* p) {\nint v;\nasm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory")'+_SB35+(('red_release_add(int* p, int v) {\nasm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" :'+_SP211+'}\n')+_SB0+'int atom_grab(int* p, unsigned limit) {\nunsigned old;'+_SP193+'inc.u'+_SY121+"""old) : "l"(p), "r"(limit) : "memory");
return (int)old;
}
#ifndef MOE_RELAXED_FLUSH
#define MOE_RELAXED_FLUSH 0
#endif
"""+_SB0+'int atom_add_acq_rel(int* p, int v) {\nint old;\n#if MOE_RELAXED_FLUSH'+_SP193+'add.s'+_SY121+'old) '+_SP211+'#else\nasm volatile("atom.acq_rel.gpu.global.add.s'+_SY121+'old) '+_SP211+'#endif\nreturn old;\n}\n'+_SY0+'red_add_f32(float* p, float v) {\nasm volatile("red.global.add.f32 [%0], %1;\\n" :: "l"(p), "f"(v) ')+_SB44+'32_t word_of(const uint4& v, int i) {\nreturn i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;\n}\n'))
_SP600=((('uint16_t nk=0,nv=0;int64_t dest=0;\nif(w<L&&own_new){\nconst __nv_bfloat16* src'+_SX34+'newk_pair;\nfloat a=')+_SB1+r"""src[0]),bb="""+_SB1+'src[1]);float ss=a*a+bb*bb;\n')+_SY133+'float inv=rsqrtf(ss/64+1e-5f);a*=inv;bb*=inv;\nfloat sn,cs;sincosf((seq+w)*p.inv[lane],&sn,&cs);float aa=a*cs-bb*sn;bb=a*sn+bb*cs;\nnk=cvt_f32x2_e4m3(aa/ks,bb/ks);\nnv=cvt_f32x2_e4m3('+_SB1+'((const __nv_bfloat16*)&newv_pair)[0])/vs,'+_SB1+"""((const __nv_bfloat16*)&newv_pair)[1])/vs);
dest=newloc;
}
cp_async_wait<0>();__syncthreads();
if(w<L&&own_new){int idx=past+w,dim=2*lane;*(uint16_t*)(raw+idx*64+((dim/16)^(idx&3))*16+dim%16)=nk;
*(uint16_t*)(raw+K*64+idx*64+((dim/16)^(idx&3))*16+dim%16)=nv;
*(uint16_t*)(p.kc+(size_t)dest*p.HK*64+h*64+dim)=nk;*(uint16_t*)(p.vc+(size_t)dest*p.HK*64+h*64+dim)=nv;}
__syncthreads();stamp(2);
"""+_SY577+'float scores[STEP][2][4];float mx[2]={-INFINITY,-INFINITY};\n'+_SX573+_SY392+((_SX340+'=newidx+qj)?z[row*2+e]:-INFINITY;')+_SB315)+_SY582+r"""__syncthreads();
"""+_SP621+_SP361+'}\nstamp(5);__syncthreads();\nfloat* partial=(float*)raw;\n'+_SX361+'for(int n=0;n<8;++n){partial[((w*16+row*8+g)*64)+16*t+n]=out[n][row*2];partial[((w*16+row*8+g)*64)+16*t+8+n]=out[n][row*2+1];}\n'+_SY361)
_SX600=(((('#endif\n{\n'+_SP149+'float* fin_c = ')+_SY9+(_SB466+'consumer_bar();\n'))+_SX378+_SP270+'\n'+_SP519+_SX135+((_SP274+'\n'+_SX148+"""
coef = __ldg(args.topk_w + tok * TOPK + k) * rsqrtf(__ldcg(args.sumsq + r) * (1.0f / H) + POST_NORM_EPS);
}
fin_r[p] = r;
fin_c[p] = coef;
"""+_SP61)+_SB13+'i = 0; i < nf; i += 2) {\nconst bool two = i + 1 < nf;'))+_SY55+'float2 v0[TOPK], v1[TOPK];\nconst int f0 = S.f_lo + i, f1 = f0 + 1;\nconst int col0 = (f0 & 3) * 1024 + (tid + h * NWARP * 32) * 2, col1 = (f1 & 3) * 1024 + (tid + h * NWARP * 32) * 2'+_SX27+(r""" {
"""+_SB227+('const int r1 = two ? fin_r[(i + 1) * TOPK + k] : -1;\nv1[k] = r1 >= 0 ? __ldcg('+_SP14+('args.ybuf + (size_t)r1 * H + col1)) : make_float2(0.f, 0.f);\n'+_SY124+', b0 = 0.f, b1 = 0.f')))+_SX27+(r""" {
"""+_SP228+'if (two) { const float c1 = fin_c[(i + 1) * TOPK + k]; b0 += c1 * v1[k].x; b1 += c1 * v1[k].y; }\n'+_SX228+r"""if (two) *"""+_SY8+'args.out + (size_t)(f1 >> 2) * H + col1) = '+_SP3+r"""b0, b1);
}
}
"""+_SY29+'if (tid == 0) {\n__threadfence();\nconst int old = atomicAdd(args.ticket, 1);\nsync_flag = (old == args.grid - 1);\n'+_SB577+(('}\n}\n#endif\n'+_SB6+"""if (sync_flag) {
__threadfence();
for (int i = tid; i < S.nsl * RT_A; i += THREADS) args.doneA[i] = 0;
for (int i = tid; i < S.nsl; i += THREADS) args.doneB[i] = 0;
#if MOE_SLOTROWS
for (int i = tid; i < S.nsl; i += THREADS) rows_rdy[i] = 0;
#endif
"""+_SP94+_SB93+'}\n}\n#else\n')+_SB0+_SX289))+_SB10+((_SP34+'4];\\n"\n')+_SP279+'return r;')+_SX244+'512, 2) tiny_phase_singl'+_SX441+'slot_e[TOPK], t_nsl;\n__shared__ int16_t t_tok_route[TOPK]'+_SY30+r"""rows[];
""")
_SY600=(("""last_e = e;
}
const uint8_t* next_weights = args.bank;
if (r + 1 < end) {
const int next = r + 1;
const int next_sl = next / (PH ? STRIPS_B : STRIPS_A);
const int next_st = next % (PH ? STRIPS_B : STRIPS_A);
const int next_e = t_slot_e[next_sl];
next_weights += ((size_t)next_e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + next_st * 2) * ITEM_BYTES;
"""+_SX586+'for (int h = 0; h < 4')+_SY139+_SB422+(_SX174+_SX0+('j = h - 1; j <= h; ++j) {\n'+_SX266+_SX490+_SB481+_SX506+'\n}\n}\n'))+_SY242+_SY237+_SX427+_SB4+r"""gt * gE)); up"""+_SB4+'up * gE));\nargs.inter[(size_t)(route0 + tok) * I + st * 8 + g'+_SX19+_SX238+_SB430+_SB4+((('v * gE)'+_SY211)+_SB1+_SB170+_SB1+'args.norm_w[col])));\n')+_SP572+r"""if (tid < n""")+_SP247+(('row = 0; row < 16; ++row) s += sq[row * 8 + tid'+_SY123+"""route0 + tid, s);
}
}
}
}
if (PH == 0 && JOINED"""+_SP185+"""
const int stop = min(end, ((r / STRIPS_A) + 1) * STRIPS_A);
red_release_add(args.part_cnt + r / STRIPS_A, stop - r);
r = stop;
}
}
}
}
""")+_SY166+('Args args) {\n'+_SY198+'tiny_phase8_body<0, true>(args, &routes);\ntiny_phase8_body<1, true>(args, &routes);\n}\n'+_SB9+'256, 2) tiny_phase8_joined_e(Args args) {\n'+_SY198+_SB108+'>(args, &routes);\n'+_SB180+'}\n')))
_SB600=(('if (a.M == 1) {\ntiny_phase_single<0><<<(unsigned)grid, 512, smem, stream>>>(a);\n'+_SP12+'tiny_phase_single<1>, a));\n} else if (a.M < 4) {\ntiny_phase16<0><<<(unsigned)grid, 512, smem, stream>>>(a);\n'+_SP12+'tiny_phase16<1>, a));\n} else if (a.M <= 6) {\ntiny_phase8_three<0><<<(unsigned)grid, 256, smem, stream>>>(a);\n'+_SP12+"""tiny_phase8_three<1>, a));
} else {
tiny_phase8_joined<<<(unsigned)grid, 256, smem, stream>>>(a);
}
cfg.gridDim = dim3(a.M * 4); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = 0;
if (a.M >= 7)
"""+_SP12+'tiny_finalize_scheduled, a));\nelse if (a.M == 1)\n'+_SP12+'tiny_finalize_single_early, a));\nelse\n'+_SP12+'tiny_finalize, a));\n#else\nif (a.mode & FLAG_PDL) {'+_SB43+('grid);\ncfg.blockDim = dim3(THREADS);\n'+_SB222+(_SP10+'[1];\nattr[0].id = '))+_SP6+r"""
attr[0"""+_SP8+' = 1;\n'+_SB113+'1;\n'+_SP12+("""moe_stream_kernel, a));
} else {
moe_stream_kernel<<<(unsigned)grid, THREADS, smem, stream>>>(a);
}
#endif
"""+_SY20+('}\n#define DL_MOE_NS_END\nvoid moe_set_l2pf(int64_t ptr, int64_t bytes) { moe::g_l2pf = (const uint8_t*)ptr; moe::g_l2pf_bytes = (long long)bytes; }\nint64_t moe_init() { return moe::moe_init(); }\nint64_t '+_SB128+_SP218+' { return moe::moe_smem_bytes(nmax, stages, R); }'+_SP216+' { return moe::moe_occupancy(smem); }\nint64_t moe_static_smem() { return moe::moe_static_smem(); }\nint64_t moe_sm_count() { return moe::moe_sm_count(); }\nint64_t moe_smem_per_sm() { return moe::moe_smem_per_sm(); }')))+_SX592+'moe::moe_stream(bank, gs13, gs2, x, topk_ids, topk_w, local_start_dev, local_start, inter, ybuf, norm_w, out,\npart, part_cnt, doneA, doneB, sumsq, ticket, nmax, stages, grid, mode, pre_w, xn, pre_eps);\n}\n')
_SP601=(_SX235+_SP464+'consumer_bar();\nconst int nch = (R + 31) / 32, per = (nch + NWARP - 1) / NWARP;\nconst int c0 = min(warp * per, nch), c1 = min(c0 + per, nch);\nconst uint32_t lt = (1u << lane) - 1u;\n'+_SB361+_SP362+'if (tid < NLOCAL) {\nint acc = S.off[tid];\nfor (int w2 = 0; w2 < NWARP; ++w2) { const int v = tb_cnt[w2][tid]; tb_cnt[w2][tid] = acc; acc += v; }\n'+_SP61+_SB361+'if (l != 255) {\n'+_SY270+_SY378+r"""__syncwarp();
"""+_SP362+r"""#else
"""+_SX235+(("""consumer_bar();
for (int e = warp; e < NLOCAL; e += NWARP) {
if (S.cnt[e] == 0) continue;
int base = S.off[e];
for (int r0 = 0; r0 < R; r0 += 32) {
const int r = r0 + lane;
const bool hit = r < R && loc8[r] == e;
const uint32_t bal = """+_SY122+' hit);\nif (hit) {\n')+_SP266)+_SY378+'base += __popc(bal);\n}\n'+_SP61+"""#endif
};
build_tables();
if (ids_early) {
griddep_wait();
const int start2 = args.local_start_dev ? __ldcg(args.local_start_dev) : args.local_start;
bool diff = false;
for (int r = tid; r < R; r += NWARP * 32) diff |= local_of(__ldcg(args.topk_ids + r), start2) != loc8[r];
if (diff) spec_bad = 1;
consumer_bar();
if (spec_bad) {
while (!spec_pre) __nanosleep(32);
"""+_SX75+_SY46+'consumer_bar();\nfor (int r = tid; r < R; r += NWARP * 32) {\nconst uint8_t l = local_of(__ldcg(args.topk_ids + r), start2);\n'+_SB378+('consumer_bar();\n'+_SX151+'consumer_bar();\nbuild_tables();\n}\n}\n'+_SP265+"""#if MOE_GATHER
{
__shared__ float pn_red[NWARP];
const int nr = S.off[NLOCAL];
int done = 0;
int rbeg = blockIdx.x;
"""))
_SX601=(((_SB582+r"""} else """)+_SB23+_SX362+r"""#endif
} else """+_SB23+_SP629+(_SB172+' e += NTHREADS) {\n'))+_SY633+_SB23+_SB392+_SP633+(_SP393+_SB23+(_SY573+_SX69)))
_SY601=((('#endif\nreturn limit;\n}\nint64_t '+_SB128+_SP218+' { return (int64_t)stream_smem_bytes((int)nmax, (int)stages, (int)R); }'+_SP216+' {\nint n = 0;\n#if MOE_TINY\nif (smem == 8208)\n')+_SB16+'n, tiny_phase_single<1>, 512, (size_t)smem));\nelse if (smem >= 4 * 8208 && smem <= 6 * 8208)\n'+_SB16+'n, tiny_phase8_three<1>, 256, (size_t)smem));\nelse if (smem >= 4 * 8208)\n'+_SB16+'n, tiny_phase8_joined, 256, (size_t)smem));\nelse\n'+_SB16+'n, tiny_phase16<1>, 512, (size_t)smem));\n#else\n'+_SB16+("""n, moe_stream_kernel, THREADS, (size_t)smem));
#endif
return n;
}
int64_t moe_static_smem() {
"""+_SX393+'return (int64_t)attr.sharedSizeBytes;\n}\nint64_t moe_sm_count() {\n'+_SY393+_SB62+'n, cudaDevAttrMultiProcessorCount, dev));\nreturn n;\n}\nint64_t moe_smem_per_sm() {\n'+_SY393+(_SB62+'n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));\nreturn n;\n}\nstatic const uint8_t* g_l2pf = nullptr;\nstatic long long g_l2pf_bytes = 0;')))+_SX592+"""const at::cuda::OptionalCUDAGuard guard(x.device());
TORCH_CHECK(stages >= 1 && stages <= MAX_STAGES, "stages must be in 1..8");
#if MOE_TINY
TORCH_CHECK(nmax >= x.size(0) && nmax <= TINY_MAXM && x.size(0) <= TINY_MAXM, "tiny build: at most 8 tokens, nmax >= M");
#else
TORCH_CHECK(nmax >= 8 && nmax <= CHUNK && nmax % 8 == 0, "nmax must be 8..CHUNK, a multiple of 8");
""")
_SB601=(r"""#endif
}
++done"""+_SP438+(('== 0) { '+_SP113+'rows_rdy + slot_of_route(S, r), 1); }\n#endif\n')+_SP583+"""}
#else
if (prenorm) {
__shared__ float pn_red[NWARP];
int done = 0;
for (int tk = blockIdx.x; tk < M; tk += args.grid) {
uint4 vv[SPW];
float ss = 0.f;""")+_SY55+r"""vv[h]"""+_SY36+_SY435+_SX3+_SY438+r""" = """+_SP4+'xv2[q]); ss += a.x * a.x + a.y * a.y; }\n}'+_SY35+_SY422+_SY445+_SY55+'const int vt = tid + h * NWARP * 32;\nconst uint4 wv'+_SY36+'pre_w + vt * 8);\nconst __nv_bfloat162* xv2 = '+_SX3+'&vv[h]);\nconst __nv_bfloat162* wv2 = '+_SX3+_SB424+((r""" = """+_SP4+r"""xv2[q]), wf = """+_SP4+r"""wv2[q]);
o2[q] = """+_SP3+'a.x * rr * (1.f + wf.x), a.y * rr * (1.f + wf.y));\n}\n*'+_SP2+('args.xn + (size_t)tk * H + vt * 8) = o;\n'+_SP61+'++done;\n'))+_SP583+"""}
#endif
#if MOE_W8
#else
const int w = warp;
float acc[NTMAX][4];
"""+_SY219+('int s = 0;\nuint32_t ph = 0;\n'+_SX157+('while (spec_skip < 0) __nanosleep(32);\nconst int sk = spec_skip;\nfor (int i = 0; i < sk; ++i) {\nmbar_wait(cfull0 + 8 * s, ph);'+_SB51+'mbar_arrive(empty0 + 8 * s);\n'))+_SP223+r"""}
"""))
_SP602=((_SP299+_SY30+_SY239+_SB34+_SY238+(_SB393+_SP578+_SY362+_SB362+_SY406+_SB219+_SP394+'const int my_tiles = t1 - t'))+_SX164+(_SY129))
_SX602=_SB623+_SY594+_SB595+_SP303
_SY602=(_SB623+((_SB89+'};\nstruct Packet {uint4 a,b,c,h;};\n')+_SB0+(('Packet load(P p,int kb,int tid) {'+_SP209+'512')+_SP249+'z.h=ld4(q+384);return z;\n}\n'))+_SB595+_SP303)
_SB602=_SY501+_SX19+_SY57+r""" + 1) * I + col"""+_SX19+_SP419+'(NCONS*16) + w * 16 + g, h1 = h0 + 8;\n'+_SY227+_SP48+_SY590
_SP603=(("""if (!prenorm) {
const int G = args.grid;
#pragma unroll 1
for (; rbeg + 3 * G < nr; rbeg += 4 * G) {
uint4 v[4];
"""+_SX0+'b = 0; b < 4; ++b) v[b]')+_SY36+'x + (size_t)route_tok[rbeg + b * G] * H + tid * 8);\n'+_SX0+'b = 0; b < 4; ++b)\n*'+_SP2+'args.xn + ((size_t)(tid >> 4) * args.rcap + rbeg + b * G) * RPITCH + (tid & 15) * 8) = v[b];\ndone += 4'+_SP438+(('< 4) { '+_SP113+"""rows_rdy + slot_of_route(S, rbeg + tid * G), 1); }
#endif
}
}
#endif
""")+_SX274+'const int tk = route_tok[r];\nuint4 vv[SPW];\nfloat ss = 0.f;')+_SY55+r"""vv[h]"""+_SY36+_SY435+_SX3+_SY438+r"""2 = """+_SP4+'xv2[q]); ss += a2.x * a2.x + a2.y * a2.y; }\n}\nif (prenorm) {'+_SY35+_SY422+r"""umer_bar();
cons"""+_SY445+_SY55+r"""const uint4 wv"""+_SY36+'pre_w + (tid + h * NWARP * 32) * 8);\nconst __nv_bfloat162* xv2 = '+_SX3+'&vv[h]);\nconst __nv_bfloat162* wv2 = '+_SX3+_SB424+r"""2 = """+_SP4+r"""xv2[q]), wf = """+_SP4+r"""wv2[q]);
o2[q] = """+_SP3+'a2.x * rr * (1.f + wf.x), a2.y * rr * (1.f + wf.y));\n}\nvv[h] = o;\n}\n}'+_SY55+'const int vt = tid + h * NWARP * 32;\n#if MOE_WG\n#else\n')
_SX603=r"""if (ks == 0) {"""+_SX12+_SY589+_SX590
_SY603=(('#endif\n__syncwarp();\n'+_SX75+_SY120+'full0 + 8 * s);\n#endif\n'+_SB274+'}\nif (rnd > 0')+_SY56+(_SX583+((_SP125+');\n#endif\n'+_SY108+' {\nint s = 0;\nuint32_t ph = 0;\nconst uint32_t smem0 = smem_u32(smem);\n')+_SP171+_SY284+'if (code >= 0) {\n')+_SY135+'const uint32_t src = smem0 + s * STAGE + sub * (STAGE / PAIR) + ITEM_CODE_BYTES;\n'+_SB479+_SB53+((_SX159+'const uint4 b = lds128_a(src + grp * 16);\n#if MF_DUP\nuint32_t f[16];\n')+_SX0+'j=0; j<16; ++j) f[j] = prmt(word_of(b,j>>2),0u,0x4040u+(j&3)*0x0101u)*16u+SCALE_BASE2;\n'+_SX0+r"""q=0; q<4; ++q)"""))+_SP56+'%2,%3,%4};" :: "r"(dst+grp*64+q*16),"r"(f[q*4]),"r"(f[q*4+1]),"r"(f[q*4+2]),"r"(f[q*4+3]) : "memory");\n#else\nuint32_t o[8];\n'+_SX0+_SY502+_SP56+_SY458+_SP56+((_SY455+'#endif\n}\n}\n}\n'+_SY311+'if (code < 0) break;\n')+_SP223+'#endif\n} else {\nauto build_tables = [&]() {\n#if MOE_GATHER\n'))
_SB603=(((_SY0+'dequant8(uint32_t w, uint32_t spair, uint32_t* a) {\n')+_SX87+(_SY339))+_SY597+(_SB174+_SX3+'&a1), sg8);\n'+_SP175+_SX3+'&a2), sg);\n'+_SX175+_SX3+_SX422+_SY0+'mf_dequant(uint32_t w, uint32_t f0, uint32_t f1'+_SP425+_SX468+'const __nv_bfloat162 sg = *'+_SX3+r"""&f0), sg8 = *"""+_SX3+'&f1);\n__nv_bfloat162 r0 = __hmul2(*'+_SX3+'&a0), sg);\n'+_SB174+_SX3+'&a1), sg8);\n'+_SP175+_SX3+'&a2), sg);\n'+_SX175+_SX3+_SX422))
_SP604=((_SX151+'__syncthreads();\n'+_SB281+"""#if MOE_TMA
const uint64_t pol = policy_evict_first();
#endif
const bool skip_w = (args.mode & 2) != 0;
int s = 0, rnd = 0;
int nxt = 0;
const int grab_k = ((args.mode >> 20) & 15) ? ((args.mode >> 20) & 15) : 2;
const int hot_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;
(void)hot_min;
const unsigned grab_lim = 0x00FFFFFFu | (unsigned)args.grid;
const bool bitem = !(args.mode_hi & 4);
const int claim0 = ((args.mode >> 2) & 1) ? args.grid : 0;
"""+_SY260+_SX272+'Slot wsl{};\nuint32_t rdy_mask = 0;\nbool tabs = false'+_SX86+'src = prenorm ? args.xn : args.x;\nint r_res = -1, i_res = 0;\n'+_SX157+_SY271+_SB494+'int k = 0, n0 = 0, rt0 = 0, kc0 = 0, route00 = 0, sl0 = 0;\n'+_SP467+"""#if MOE_TMA
if (r0 < S.nranges) {
const int c0 = range_first_code(S, r0);
const ItemId d0 = decode_code(S, c0);
if (!d0.phase) {
const Slot w0 = decode_slot(S, d0.slot);
n0 = w0.n; rt0 = d0.rt; kc0 = d0.kc; route00 = w0.route0; sl0 = d0.slot;
k = min(stages * PAIR, range_size(S, c0));
"""+_SB252+'if (lane == 0) {')+_SY241+('if (sub == 0) {\nstage_code[st] = c0 + i;\n'+_SY181+' ? ((n0 + 7) & ~7) * RB\n'))
_SX604=_SB421+_SY35+_SB420+_SX3+_SX589+_SB406
_SY604=(("""TORCH_CHECK(!(a.mode & FLAG_PRENORM) || a.pre_w, "pre-norm needs its weight");
#else
a.rcap = 0;
TORCH_CHECK(!(a.mode & FLAG_PRENORM) || (a.pre_w && a.xn), "pre-norm needs its weight and output buffer");
#endif
TORCH_CHECK(ticket.numel() >= 3 + (MOE_GATHER ? MAX_SLOTS : 0), "ticket buffer too small");
TORCH_CHECK(MOE_OPTS || !(a.mode & (FLAG_PDL | FLAG_IDS_EARLY | FLAG_PRENORM)), "layer options need the MOE_OPTS build");
TORCH_CHECK(32 + (a.M * TOPK + nmax - 1) / nmax <= MAX_SLOTS, "nmax too small for this many routes (MAX_SLOTS)");
#if !MOE_TINY
TORCH_CHECK(part.numel() >= (int64_t)PART_TILES * NCONS * PART_FLOATS && part_cnt.numel() >= PART_TILES * NCONS, "part buffers too small");
#endif
TORCH_CHECK(doneA.numel() >= MAX_SLOTS * RT_A && doneB.numel() >= MAX_SLOTS && ticket.numel() >= 2, "counter buffers too small");
TORCH_CHECK(a.M <= 1024, "at most 1024 tokens per launch");
#if !MOE_TINY
TORCH_CHECK((a.M * 4 + grid - 1) / grid <= FIN_MAX, "finalize share per CTA above FIN_MAX");
#endif
TORCH_CHECK(sumsq.numel() >= a.M * TOPK, "sumsq too small");
const size_t smem = stream_smem_bytes((int)nmax, (int)stages, a.M * TOPK);
"""+_SY272+'#if MOE_TINY')+_SB43+('grid);\ncfg.blockDim = dim3(a.M < 4 ? 512 : 256);\n'+_SB222+(_SP10+' = {};\nattr.id = '))+_SP6+('\nattr'+_SY338+' = 1;\ncfg.attrs = &attr;\ncfg.numAttrs = '+_SP349+' ? 1 : 0;\n'))
_SB604=(('float pw[8], qw[8], al[8], be[8], s[8], v[8];\nif (p.post_w) { const uint4 r = __ldg('+_SX1+('p.post_w + idx));\n'+_SX101))+_SX3+r"""&r)"""+_SY10+(r"""{ const float2 f = """+_SP4+'h[i]); pw[2 * i] = f.x; pw[2 * i + 1] = f.y; } }\nif (p.pre_w) { const uint4 r = __ldg('+_SX1+('p.pre_w + idx));\n'+_SX101))+_SX3+r"""&r)"""+_SY10+r"""{ const float2 f = """+_SP4+'h[i]); qw[2 * i] = f.x; qw[2 * i + 1] = f.y; } }\nif (p.gate_cw == 2) {\nconst float4 a0 = __ldg('+_SX4+'p.alpha + idx)), a1 = __ldg('+_SX4+'p.alpha + idx + 4));\nconst float4 b0 = __ldg('+_SX4+'p.beta + idx)), b1 = __ldg('+_SX4+'p.beta + idx + 4));\nal[0] = a0.x; al[1] = a0.y; al[2] = a0.z; al[3] = a0.w; al[4] = a1.x; al[5] = a1.y; al[6] = a1.z; al[7] = a1.w;\nbe[0] = b0.x; be[1] = b0.y; be[2] = b0.z; be[3] = b0.w; be[4] = b1.x; be[5] = b1.y; be[6] = b1.z; be[7] = b1.w;\n} else if (p.gate_cw == 1) {\nconst float a = __ldg(p.alpha), b = __ldg(p.beta);'+_SB11+('{ al[i] = a; be[i] = b; }\n}\nauto load_stream = [&]() {\nconst float4 s0 = *'+_SX4+'p.stream + base), s1 = *'+_SX4+('p.stream + base + 4);\n'+_SP181+'};\nif ('+_SB117+'\n')))
_SP605=((_SP363+r"""for(int n=0;n<8""")+_SX595+r"""8;++n) {
"""+_SX222+_SY222+_SX596+r"""4"""+_SP597+((_SX363+(_SP0+r"""z=0;z<32"""))+_SX30+_SB435+r"""32"""+_SX30+_SB87))
_SX605=(_SB433+(r"""done;
"""+_SX394+('return done != 0;\n}\n'+_SY0+('mbar_wait(uint32_t bar, uint32_t parity) {\nuint32_t done;\ndo {\n#if MOE_TMA\n'+_SP58)))+_SY142+(r"""1], %2;\n"
" selp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#else
"""+_SX394+'#endif\n} while (!done);\n}\n#if MOE_TMA\n'+_SP407+(('uint64_t p;\n'+_SX521+'\\n" : "=l"(p));\nreturn p;\n}\n')+_SY0+r"""tma_load_1d"""))+_SP420+_SY3+'tma_load_1d'+_SX64+', uint32_t bytes'+_SP93+_SX57+_SY440+r"""emory");
}
""")
_SY605=((('const int'+_SP118+', n = sl.n;\n')+_SP378)+_SP48+_SX418+_SP48+_SY418+'(NCONS*8) + w * 8 + g'+_SP48+'if (tok < n) {\nconst float gt'+_SB4+'acc[nt][0] * gsv)), up'+_SB4+'acc[nt][2] * gsv));\n#if MOE_WG\n')
_SB605=((_SX299+_SB232+'constexpr int KSLOTS = 4 / ROW_HALVES;\n'+_SP299)+_SY30+_SY239+_SB34+_SY238)
_SP606=((_SX578+_SP379+_SX147+_SP485+_SX379+_SY379)+_SY16+_SB630+_SY631+'}\n'+_SP35+_SB445+_SX10+r"""32"""+_SP432+'96;\nauto gather=[&](auto ps1) {\n'+_SP0+'it=0;it<3;++it) {\nconst int e=tid+128*it, key=e>>2,c=e&3,pos=kb+key;\nconst bool valid=j'+_SB244+r"""96+key];
""")
_SX606=('}\n} else\n#endif\nif (lane == 0) tma_load_1d'+_SY17+""" + ITEM_BYTES,
bad ? (const void*)args.bank : (const void*)g0, (uint32_t)n0 * BROW, full0 + 8 * st);
}
#endif
}
#else
const __nv_bfloat16* rs0 = bad ? nullptr : xsrc + (size_t)route_tok[route00 + min(lane, n0 - 1)] * H + kc0 * KCI;"""+_SY241+((_SB357+_SP39+""" + lane * BROW;
if (lane < n0) tma_load_1d(dst, bad ? (const void*)args.bank : (const void*)(rs0 + i * KCI), ROW_BYTES, full0 + 8 * st);
}
#endif
}
(void)rt0;
#endif
const int kst = k / PAIR;
if (lane == 0) spec_skip = bad ? kst : 0;
s = kst == stages ? 0 : kst;
rnd = kst == stages ? 1 : 0;
r_res = r0;
i_res = bad ? 0 : k;
}
""")+_SP171+("""int r, i0 = 0;
bool grabbed = false;
if (r_res >= 0) {
r = r_res; i0 = i_res; r_res = -1;
grabbed = true;
if (r >= S.nranges) break;
} else {
r = """+_SX13+' nxt, 0);\nif (r >= S.nranges) break;\n}\nconst int code0 = range_first_code(S, r);\n'+_SP130+'0);\nif (id.slot != w_slot) { wsl = decode_slot(S, id.slot); w_slot = id.slot; }\nconst uint8_t* wsrc'+_SX358+'id.phase ? ITEMS_A : 0) + (size_t)id.rt * KCH + id.kc) * ITEM_BYTES;\n')))
_SY606=(((_SY172+' q += 512) {\n')+_SY390+r""": args.x;
"""+_SY588)+_SB237+r"""2"""+_SY139+_SY421+'stride < end) {\nconst int next = r + stride;\n'+_SP577+_SB390+_SB142+('n'+_SY117+'}\n}\n'))
_SB606=(_SB241+'issue=[&](int j) {\nconst int slot=j%STAGES,kb=k0+(t0+j)*64'+_SX433+(("""k=e>>3,c=e&7,pos=kb+kk;
const bool ok=pos<k1;
const int ent=pt_s[(j%PT_SLOTS)*64+kk];
const int64_t row=ok?int64_t(ent)*ps+(lg>=0?pos&(ps-1):pos%ps):0;
const int64_t off=row*p.kv_row_bytes+pair*ROWB+c*16;
const uint32_t dst=smem_u32(ring+slot*STAGE_BYTES)+kk*ROWB+((c^swz(kk))<<4);
cp_async16(dst,p.k_cache+off,ok,pol);
cp_async16(dst+TILE*ROWB,p.v_cache+off,ok,pol);
}
const int next=j+STAGES;
if(next<my_tiles) {
"""+_SP0+'it=0;it<1;++it) if(ptid<64) {\nconst int kk=ptid,pos=k0+(t0+next)*64+kk;\nint* dst=pt_s+(next%PT_SLOTS)*64+kk;\n')+_SX223+r"""}
""")+_SB20+'" :: "r"(bars+slot*8) : "memory");\n};\n'+_SY394+r"""issue(j);
}
"""+_SB394+r"""}
"""+_SP231+_SP509+_SB8+_SB14+r"""96;");
#endif
""")
_SP607=_SX390+_SX12+_SP590
_SB633=((r"""}
"""+_SB136+_SY297+r"""}
__syncthreads();
""")+_SY99+_SY592)
_SX607=('}\nif (!skip_w) tma_load_1d_hint'+_SY17+((_SY170+"""ITEM_BYTES, full0 + 8 * st, pol);
}
}
__syncwarp();
}
}
#endif"""+_SB51+'spec_pre = 1;\nif (ids_early) griddep_wait();\nwhile (!tables_ready) __nanosleep(32);\n'+_SX75+"""tabs = true;
const bool bad = spec_bad != 0;
#if MOE_SLOTROWS
if (k > 0 && !bad && !pre_direct) {
if (lane == 0) while (ld_acquire(rows_rdy + sl0) < n0) __nanosleep(64);
__syncwarp();
}
#else
"""+_SB491+'\nif (rows_target > 0) {\n'+_SX263+"""
__syncwarp();
(void)ld_acquire(xn_ready);
}
#endif
""")+_SX16+'#if MOE_TMA\nif (k > 0) {\n#if MOE_GATHER')+_SY241+'#if MOE_WG\n#else\nif (pre_direct) {\nif (lane < n0)\ntma_load_1d'+_SY17+""" + ITEM_BYTES + lane * BROW,
args.x + (size_t)route_tok[route00 + lane] * H + (kc0 + i) * KCI, ROW_BYTES, full0 + 8 * st);
} else {
const __nv_bfloat16* g0 = args.xn + ((size_t)(kc0 + i) * args.rcap + route00) * RPITCH;
#if MOE_WGHOT
""")
_SY607='for (int j = 0; j < 32; ++j) {\nconst int cj = '+_SX13+' c, j), nj = '+_SX13+""" nch, j);
if (cj > c || (cj == c && j < lane)) pre_n += nj;
}
}
S.pn[lane] = pre_n;
for (int q = pre_n; q < pre_n + nch && q < MAX_SLOTS; ++q) S.se[q] = (uint8_t)lane;
if (lane == 31) {
S.off[32] = incl_c; S.pn[32] = incl_n;
const int nsl = incl_n, G = args.grid;
S.nsl = nsl; S.chunk = chunk;
int rg = KCH;
if (nsl <= PART_SLOTS) {
if (MOE_WIDE) while (rg > 4 && (nsl * EXPERT_ITEMS) / rg < 6 * G) rg >>= 1;
const int forced = (args.mode >> 8) & 255;
if (forced >= PAIR && forced <= KCH && (forced & (forced - 1)) == 0) rg = forced;
}
const int tdv = (args.mode >> 24) & 7;
const int tdiv = tdv >= 6 ? 16 : tdv == 5 ? 8 : tdv == 4 ? 4 : tdv >= 2 ? 2 : tdv == 1 ? 1 : 4;
const int rgt = (nsl <= PART_SLOTS) ? min(rg, max(2, rg / tdiv)) : rg;
const int tsl = (args.mode >> 27) & 7;
const int tk = tsl ? tsl : (MOE_WIDE ? 1 : 2);
const int wave_slots = (int)(((long long)tk * G * rg / 2 + RT_B * KCH - 1) / (RT_B * KCH));
S.ntail = nsl ? min(nsl, tk ? max(1, wave_slots) : 1) : 0;
S.rg = rg; S.ra = ITEMS_A / rg; S.rb = (RT_B * KCH) / rg;
S.rgt = rgt; S.rbt = (RT_B * KCH) / rgt;
"""
_SB607=(_SB594+(((('issue(d,it+d+D);\n}\n'+_SP66+'4);__syncthreads();\nfloat* red=')+_SY9+r"""mem);
""")+_SY299)+_SX243+('\nred[(ng*MT+tok)*20+row]=acc[j][r];\n'+_SY29))+_SY99+_SP576)
_SP608=(_SY302+((r"""if (tid < 32) {
"""+_SB231+'const int e = tid < TOPK ? local_of(__ldg(args.topk_ids + tid), start) : 255;\n'+_SP233+(("""if (tid < TOPK) route[tid] = e != 255 ? __popc(valid & ((1u << tid) - 1u)) : -1;
}
griddep_wait();
if (tid < TOPK) {
const int r = route[tid];
coef[tid] = r >= 0 ? gate * rsqrtf(args.sumsq[r]"""+_SP78)+_SB6+'const int col = q * 1024 + tid * 2;\nfloat o0 = 0.f, o1 = 0.f'))+_SX27+_SB239+'__global__ void tiny_finalize_scheduled(Args args) {\n'))
_SX608=(_SY302+(('griddep_wait();\nif (blockIdx.x == 0 && tid < NLOCAL) args.part_cnt[tid] = 0;\n'+_SB573)+_SX27+_SB239+'#define moe_stream_kernel tiny_phase16<0>\n#endif\nstatic size_t tables_bytes(int R) {\n'))
_SY608=((r"""return z;
}
"""+_SY143+'int kb,int tid) {return load(p,kb,tid,load_header(p,kb,tid));}\n'+_SX241+'int kb,int tid) {\nif(z.h==255) {\n'+_SP0+'j=0;j<4;j++) {uint4 v=ld4(p.raw+size_t(kb)*4096+j*1024+tid*8);\n'+_SY246+("""}
return;
}
unsigned base=(z.h&127)*0x01010101u;
unsigned lo[8]={z.a.x,z.a.y,z.a.z,z.a.w,z.b.x,z.b.y,z.b.z,z.b.w};
unsigned c[4]={z.c.x,z.c.y,z.sign,((z.c.x>>2)&0x11111111u)|((z.c.y>>1)&0x22222222u)|((z.sign<<1)&0x88888888u)};
"""+_SP134+('unsigned e;\nconstexpr unsigned rot[4]={0,1,30,31};\n'+_SB211+'%2;":"=r"(e):"r"(z.extra),"r"(rot[j]));\nunsigned code=(c[j]&0xbbbbbbbbu)|(e&0x44444444u);\ndecode8(a[j],lo[2*j],lo[2*j+1],code,base);\n}')))+_SP303)
_SB608="""#endif
TORCH_CHECK(!MOE_WIDE || MOE_GATHER, "the wide build needs the gathered rows");
Args a;
a.bank = bank.data_ptr<uint8_t>();
a.gs13 = gs13.data_ptr<float>();
a.gs2 = gs2.data_ptr<float>();
a.x"""+_SY18+"""x.data_ptr());
a.topk_ids = topk_ids.data_ptr<int>();
a.topk_w = topk_w.data_ptr<float>();
a.local_start_dev = local_start_dev.has_value() ? local_start_dev->data_ptr<int>() : nullptr;
a.local_start = (int)local_start;
a.M = (int)x.size(0);
a.inter = """+_SB19+'inter.data_ptr());\na.ybuf = ybuf.data_ptr<float>();\na.norm_w'+_SY18+'norm_w.data_ptr());\na.out = '+_SX17+""";
a.part = part.data_ptr<float>();
a.part_cnt = part_cnt.data_ptr<int>();
a.doneA = doneA.data_ptr<int>();
a.doneB = doneB.data_ptr<int>();
a.sumsq = sumsq.data_ptr<float>();
a.ticket = ticket.data_ptr<int>();
a.l2pf = g_l2pf; a.l2pf_bytes = g_l2pf_bytes;
a.stages = (int)stages;
a.grid = (int)grid;
"""
_SP609=(_SY302+((r"""griddep_wait();
"""+_SB573)+_SX27+_SB239+'__global__ void tiny_finalize_single_early(Args args) {\n'))
_SX609=((('constexpr int P_OFF = (MISC_OFF + 256 + 1023) / 1024 * 1024;\nconstexpr int SMEM_BYTES = P_OFF;\n'+_SY0+'mb_init(uint32_t a,int n) {\n')+_SX11+'%1;" :: "r"(a),"r"(n) : "m'+_SY3+'mb_arrive(uint32_t a) {\n'+_SP143+'[%0];" :: "r"(a) : "m'+_SY3+'mb_wait(uint32_t a,int phase) {')+_SB598+((r"""}
"""+_SY0+(_SB339+'256;" ::: "memory");\nelse if(!first)'+_SB12+'2,256;" ::: "m'))+_SY3+('scheduler_after(int hp) {\n'+_SP53+'%0,256;" :: "r"(hp?12:8) : "memory");\n}\n')))
_SY609=(('}\nfloat dl=0.f,dh=0.f;\nif(kr) {'+_SB124+'c=0;c<16;++c) {\nconst int qo=(((c>>2)^sw)<<4)+((c&3)<<2);\nconst uint32_t kw=*'+_SX5+'32_t*>(kr+4*c);\nconst uint32_t lw=*'+_SX5+'32_t*>(qlo+qo),hw=*'+_SX5+'32_t*>(qhi+qo);\nuint32_t k0_,k1_,l0_,l1_,h0_,h1_;\ncvt4_e4m3_f16(kw,k0_,k1_);cvt4_e4m3_f16(lw,l0_,l1_);cvt4_e4m3_f16(hw,h0_,h1_);\nconst float2 ka')+_SP15+r"""k0_)),kb2"""+_SP15+'k1_));\nconst float2 la'+_SP15+r"""l0_)),lb"""+_SP15+'l1_));\nconst float2 ha'+_SP15+r"""h0_)),hb"""+_SP15+"""h1_));
dl+=ka.x*la.x+ka.y*la.y+kb2.x*lb.x+kb2.y*lb.y;
dh+=ka.x*ha.x+ka.y*ha.y+kb2.x*hb.x+kb2.y*hb.y;
}
}
s[4*n+e]=dl;s[4*n+2+e]=dh;
}
};
""")
_SB609=(_SB34+_SY428+(('const int e = lane < TOPK ? local_of('+_SB197+' : 255;\n')+_SP233+_SP395+'if (lane < TOPK) t_tok_route[lane] = e != 255 ? slot : -1;\nif (lane == 0) t_nsl = __popc(valid);\n}\n__syncthreads();')+_SB91+r"""TOPK) {
"""+_SP587+'const int begin = PH ? (total * blockIdx.x) / gridDim.x : blockIdx.x;\nconst int end = PH ? (total * (blockIdx.x + 1)) / gridDim.x : total;\nconst int stride = PH ? 1 :'+_SP90+r"""nt last_e = -1;
""")
_SP610=(((_SY363+('cluster_sync_all();stamp(8);\nif(w<8/C){float m=-INFINITY;\n'+_SP0+'k=0;k<C;++k)if(rx[(k*(8/C)+w)*68+1]>0)m=fmaxf(m,rx[(k*(8/C)+w)*68]);\n'))+_SX142+(_SX128+'(8/C)'))+_SP592)
_SX610=(_SB592+(_SB423+'p.K+(kb0+ng+it*NG)*64+16*(lane%4);\nxv[d][tok][0'+_SB30+r"""));
xv[d][tok][1"""+_SB30+_SP439+r""";
#pragma unroll
"""))
_SY610=((_SX231+_SY140+_SY423+_SB423+'(p.K/2)+((kb0+ng+it*NG)/2')+_SB596+('issue(d,d);\n'+_SY174))
_SB610=r""""}"""+_SX60+_SP163+_SY598+r"""
"""
_SP611=_SB363+_SX11+' %1;\\n" :: "r"(bar), "r"(count) : "m'+_SY3+'fence_mbar_init() {\n#if MOE_TMA\n'+_SP17+r"""\n" ::"""+_SX90+_SY433+'::cta.b64 st, [%0];\\n}\\n" :: "r"(bar) : "m'+_SY3+'mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {\n#if MOE_TMA\n'+_SY13+' [%0], %1;\\n" :: "r"(bar), "r"(bytes) : "memory");\n#endif\n}\n'
_SX611=((_SY0+('producers_sync() {'+_SX112+'128;" ::: "memory");}'))+_SB8+_SP418)
_SY611=(('bool direct = false;\nif (!id.phase) {\n'+_SX469+_SX75+("""#if MOE_SLOTROWS
if (id.slot != rows_slot) {
if (MOE_TMA && !prenorm) {
int v = 0;
if (lane == 0) v = ld_acquire(rows_rdy + id.slot);
if ("""+_SX13+""" v, 0) >= wsl.n) { fence_proxy_async_global(); rows_slot = id.slot; }
else direct = true;
} else {
if (lane == 0) while (ld_acquire(rows_rdy + id.slot) < wsl.n) __nanosleep(64);
__syncwarp();
"""))+_SX16+'rows_slot = id.slot;\n}\n}\n#endif\n'+_SY583)
_SB611=(('uint8_t se[MAX_SLOTS];\n};\n'+_SB0+'int range_lo(int j, int total, int grid) { return (int)(((long long)j * total) / grid); }\nstruct Slot { int e, c, n, route0; };\n'+_SB0+(_SB482+'r.route0 = S.off[e] + r.c * S.chunk'))+_SB70+('int slot_of_route(const Sched& S, int r) {\n'+_SX135+('return S.pn[lo] + (r - S.off[lo]) / S.chunk;\n}\n'+_SB0+'int range_first_code(const Sched& S, int r) {\nconst int n = S.nsl, na = n * S.ra;\nif (r < na) {\n')))
_SP612=_SX144+_SX435+_SY240+r"""p.out="""+_SX17+_SP422+_SP515+'\n'+_SP246+_SY434
_SX612=(_SB592+((r"""2];
"""+_SY136+'z[d]=load(p,tile0+ng+it*NG,t);')+_SP142+'it*NG)*64+16*(lane%4);xv[d][0'+_SB30+r"""));xv[d][1"""+_SB30+r"""+8));}
"""+_SY45+r"""};
#pragma unroll
"""))
_SY612=(("""#endif
#endif
#else
const __nv_bfloat16* rsrc = xsrc;
if (lane < wsl.n)
rsrc = id.phase ? args.inter + (size_t)(wsl.route0 + lane) * I + id.kc * KCI
: xsrc + (size_t)route_tok[wsl.route0 + lane] * H + id.kc * KCI;
const size_t rstep = KCI;
const uint32_t rbytes = (uint32_t)wsl.n * ROW_BYTES;
#endif
const uint32_t tx = """+_SX106+' + rbytes;\nconst int rs = range_size(S, code0);\nwsrc += (size_t)i0 * ITEM_BYTES;\nrsrc += i0 * rstep;\n')+_SB13+('i = i0; i < rs; i += PAIR) {\nif (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) { if ('+_SB209+"""_grab(work, grab_lim); grabbed = true; }
if (bitem && id.phase) {
const uint32_t nb = ((1u << PAIR) - 1u) << (id.kc + i);
if ((rdy_mask & nb) != nb) {
while (true) {
"""))
_SB612=(_SB593+(r"""p.theta) {
"""+_SY578+_SX395+_SB379))
_SP613=((('__shared__ Sched S;\n__shared__ int fin_route[TOPK];\n__shared__ float fin_coef[TOPK];\n__shared__ int sync_flag;\n'+_SP86+'tables_ready;\n'+_SP86+'spec_pre, spec_bad, spec_skip;\n')+_SY94)+_SB34+(""";
const int stages = args.stages, M = args.M, R = M * TOPK;
const bool ids_early = MOE_OPTS && (args.mode & FLAG_IDS_EARLY) != 0;
const bool prenorm = MOE_OPTS && (args.mode & FLAG_PRENORM) != 0;
#if MOE_OPTS
if (!ids_early) griddep_wait();
#endif
"""+_SB231+_SY395))
_SX613=('const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + MAX_STAGES), ready0 = smem_u32(bars + 2 * MAX_STAGES);\n'+_SP275+"""
int* work = args.ticket + 1;
int* xn_ready = args.ticket + 2;
int* rows_rdy = args.ticket + 3;
#if MOE_GATHER && MOE_TMA
if (!ids_early && tid == 0) {
for (int t = blockIdx.x; t < M; t += args.grid)
"""+_SB46+'\\n" :: "l"(args.x + (size_t)t * H), "r"((uint32_t)(H * 2)'+_SB65+_SY46+'if (tid == 0) {\n'+_SP263+('for (int s = 0; s < stages; ++s) {\nmbar_init(full0 + 8 * s, MOE_TMA ? 1u : 32u);\n'+_SP202+'\n'))
_SY613=(_SB591+(_SY54+_SB395))
_SB613=(_SP364+_SX143+('for(int d=0;d<16;++d)x[d]*=norm;\nif(p.theta) {\n'+_SY223+_SX578+_SP379))
_SP634=((_SP159+' i += 8')+_SB300+r"""8]);
} else {
""")
_SP614=(_SX631+_SB583+(_SP492+_SX273+_SB629+('if(tid=='+_SB33+')mb_init(bars+'+_SB33+'*8,256);\n')))
_SX614=(_SY99+(('float*>(p.y)[size_t(i/16)*p.N+g*16+i%16]=v;\n'+_SY510)+_SB444+_SP396+'__syncthreads();if constexpr(!ONE)'+_SP445))
_SY614=_SB321+_SP584+r"""constexpr int TL_TILES=256, TL_EVENTS=12, TL_STRIDE=12+TL_TILES*4*TL_EVENTS;
#define TILE_STAMP(J,E) do { if (VERIFY_TIMELINE && (tid%128)==0 && (J)>=0 && (J)<TL_TILES) { \
unsigned long long tick; asm volatile("mov.u64 %0, %%clock64;" : "=l"(tick) :: "memory"); \
p.tl[int64_t(blockIdx.x)*TL_STRIDE+12+((J)*4+tid/128)*TL_EVENTS+(E)]=tick; } } while(0)
"""+_SX396
_SY303=((_SY396+'const __nv_bfloat16* ki=qkv+tok*p.stride+p.hq*64+h*64+c*16;\nconst __nv_bfloat16* vi=qkv+tok*p.stride+(p.hq+p.hkv')+_SY593+'p.hkv*64)+h*64+c*16;\nuint16_t k8s[8],v8s[8];\n')
_SB303='#if MOE_WIDE\nelse if (NT == 4) '+_SX286+'else if (NT == 5) '+_SP505+'else if (NT == 6) '+_SX505+'else if (NT == 7) '+_SY505+'else '+_SB505
_SB614=((_SP380+(_SP5+'512,1) void kernel'+_SX7+_SB217))+_SB8+_SP89+_SB419)
_SP615=(('#endif\nelse {\n'+_SX464+'\n}\n#else\n'+_SP74)+_SB56+_SB71+('#endif\n}\n#else\nif (!skip_w)\n'+_SX72+(' cp_async16(sbase + c * 16, wsrc + c * 16);\n#if MOE_GATHER\nfor (int c = lane; c < (int)(rbytes / 16); c += 32)\n'+_SX205+'c * 16, '+_SX5+'8_t*>(rsrc) + c * 16);\n#else\n')))
_SX615=('if (!p.trig_early) dlglue::pdl_trigger();\nfloat o[8];'+_SB11+'{ o[i] = ns[i] * r2; if (p.pre_w) o[i] *= qw[i]; }\nuint4 ob;\n__nv_bfloat162* oh = '+_SY8+r"""&ob)"""+_SY10+(r"""oh[i] = """+_SP3+'o[2 * i], o[2 * i + 1]);\n*'+_SP2+('p.out + base) = ob;\nif (p.router) {\n*'+_SX14+'p.router + base) = make_float4(o[0], o[1], o[2], o[3]);\n*'+_SX14+'p.router + base + 4) = make_float4(o[4], o[5], o[6], o[7]);\n}\n')))
_SY615=((_SX307+"""S.nranges = nsl ? nsl * S.ra + (nsl - S.ntail) * S.rb + S.ntail * S.rbt : 0;
S.totF = M * 4;
const int j = blockIdx.x;
S.f_lo = range_lo(j, S.totF, G); S.f_hi = range_lo(j + 1, S.totF, G);
}
}
""")+_SB0+"""uint8_t local_of(int id, int start) {
const int l = (id - start) & 255;
return (uint8_t)(l < NLOCAL ? l : 255);
}
constexpr int TROW = 4112;
constexpr int TROW_BYTES = 4096;
constexpr int TINY_MAXM = 8;
constexpr int STRIPS_A = 512, STRIPS_B = 256;
#if !MOE_TINY
""")
_SB615=_SP622+r"""}
"""
_SP616=((_SP0+r"""z=0;z<32""")+_SX30+_SX364+r"""for(int st=0;st<2"""+_SB31+'_qk(s,qa,ds);\ncommit();\n'+_SP0+r"""z=0;z<32"""+_SX30+'};\nauto pv=[&](int j) {'+_SB29)
_SX616=_SY304+r"""}
"""
_SY616=_SP46+r"""{"""+_SP9+_SY1+_SX429+r"""256"""+_SB429+_SP6+r"""attr[0"""+_SP8+'=1;\n'+_SY86+'dl_at_pdl;'+_SX31+r"""ern,p));
}
"""
_SB616=_SY439+'tid==0)p.ts[blockIdx.x*12'+_SP210+'if(AS_TIMELINE&&tid==0)p.ts[blockIdx.x*12+10]=smid();\nuint32_t gatepair=0;\nif(w<8/C){const auto* gate=p.qkv+(size_t)b*p.STR+(p.HQ+2*p.HK)*64+(h*8+w*C+split)*64+2*lane;'+_SP36+_SX426+_SP36+'qpair):"l"(qearly):"memory");\n'
_SP617=('} else {\nif (tid < 16) {\nconst int ri = (tid & 7) * 2 + (tid'+_SB432+'w * 16 + ri];\nconst int col = st * 16 + tid;\nconst float y'+_SB4+_SP428+'q[tid] = y * y;\n'+_SB6+'if (tid == 0'+_SP247+('row = 0; row < 16; ++row) s += sq[row'+_SY123+'route0, s);\n}\n}\n'))
_SX617=((_SB576+_SB374)+_SB142+(_SY117))
_SY617=_SX572+_SB372
_SP304=('const uint32_t q0=uint32_t(2*ks), q1=q0+1u;\n'+_SX46+'" :: "r"(vt+uint32_t(d0*64+((q0^((d0'+_SX125+'00) : "memory");\n'+_SX46+'" :: "r"(vt+uint32_t(d1*64+((q0^((d1'+_SX125+'01) : "memory");\n'+_SX46+'" :: "r"(vt+uint32_t(d0*64+((q1^((d0'+_SX125+'10) : "memory");\n'+_SX46+('" :: "r"(vt+uint32_t(d1*64+((q1^((d1'+_SX125+'11) : "memory");\n}\n}\n'))
_SB617=(('a.pre_w = pre_w.has_value() ? '+_SY12+'pre_w->data_ptr()) : nullptr;\na.xn = xn.has_value() ? '+_SB19+'xn->data_ptr()) : nullptr;\na.pre_eps = (float)pre_eps;\n')+_SB133+'a.rcap = (int)inter.size(1);\nTORCH_CHECK(a.xn && inter.dim() == 3 && inter.size(0) == KCH && inter.size(2) == RPITCH && xn->sizes() == inter.sizes()\n&& a.rcap >= (int)x.size(0) * TOPK, "inter / xn must be [32][>= M*8][136] bf16 (gathered rows)");\n#if MOE_WGHOT_HOST\n')
_SP618=(_SX248+((_SB173+'const int kb=k0+(t0+j)*128;\n'+_SP172)+_SX407+'if(own || kb+127>=seq || kb<hi) {\n'+_SB223+_SP297+r"""}
"""))
_SX618=((_SY407+'bool own_new=newidx>=0&&newidx<K;\n'+_SB396+('if(w<L&&own_new'+_SY342))+_SP36+'newk_pair):"l"(src):"memory");\n'+_SP36+_SP444)
_SX304=_SX380+_SB32+'kernel<MT,NG,D,false>,p));}\n}\n}\n}\n'
_SY618=_SY364+_SB407+'if (p.theta && tid < 256) {\n'+_SB364
_SB618='const int wg_nt_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;\nconst uint32_t smem0 = smem_u32(smem);\n'+_SB96+'Slot sl{};\n'+_SP171+'mbar_wait(cfull0 + 8 * s, ph);\nconst int code = stage_code[s];\nif (code < 0) break;\n'+_SP130+');\n'+_SP504+'\nconst int rs = range_size(S, code);\n'+_SP153
_SP619=((_SB0+('uint4 lds128_a(uint32_t addr) {\nuint4 v;\n'+_SY155+('\\n" '+_SY49+'r"(addr))')))+_SB35+('frag_step(const uint4& c0, const uint4& c1, const uint4& sc, int j, uint32_t* a) {\nconst uint32_t sw = word_of(sc, j >> 1);\n'+_SY481+'\n'+_SP495+'}\n'))
_SX619=((('dlglue::pdl_wait();\n'+_SX281+'\n'+_SB251+('if (!'+_SB117+'\n{\nconst uint4 r = *'))+_SX1+('p.branch + base);\n'+_SX101))+_SX3+r"""&r)"""+_SY10+(r"""{ const float2 f = """+_SP4+'h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }\n}\n'))
_SY619=((_SP282+'if (!skip_w)')+_SB143+((_SP507+'}\n__syncwarp();\n')+_SY135+('#if MOE_GATHER\nif (direct) {\n'+_SP74))+_SB56+_SB71+'}\n#if MOE_WGHOT\nelse if (hot) {\n')
_SB619=(_SX599+(r"""2]{};attr[0"""+_SP45+_SY498+_SP6+r"""attr[1"""+_SP8+_SX80+'1+dl_at_pdl;\n'+_SX31+r"""ern,p));
}
"""))
_SP620='#endif\nstruct Args {\nconst uint8_t* bank;\nconst float* gs13;\nconst float* gs2'+_SX86+""";
const int* topk_ids;
const float* topk_w;
const int* local_start_dev;
int local_start;
int M;
__nv_bfloat16* inter;
float* ybuf;
const __nv_bfloat16* norm_w;
__nv_bfloat16* out;
float* part;
int* part_cnt;
int* doneA;
int* doneB;
float* sumsq;
int* ticket;
const __nv_bfloat16* pre_w;
__nv_bfloat16* xn;
int rcap;
float pre_eps;
int stages, grid, stage_bytes, mode;
"""
_SX620=_SY599+_SP302
_SY620=(('if(tid>=128) {\n'+_SP306)+_SP365)
_SB620=(r"""const uint4 raw"""+_SY36+'x + tid * 8);\nconst __nv_bfloat162* hx = '+_SX3+r"""&raw);
float v[8]"""+_SY10+r"""{ const float2 f = """+_SP4+'hx[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }\nfloat ss = 0.f;'+_SB11+(r"""ss += v[i] * v[i];
"""+_SP397))
_SB522=(_SB419+_SP35+('TL_STRIDE+0'+_SY11+'\nconst int head=blockIdx.x%2, partition=blockIdx.x/2;\n'))
_SP523='      float sls[4],shs[4];\n'+_SP220
_SX523=(('uint32_t b[NTMAX][2];\nif (NT == 1) {\nif ((j & 1) == 0) ldmatrix_x4(lb1 + j * 32'+_SX40+'\nb[0][0] = bq[(j & 1) * 2];\nb[0][1] = bq[(j & 1) * 2 + 1];\n')+_SB373+(_SY50+'j * 32, b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);\nif (NT & 1) ldmatrix_x2(lb2 + (NT - 1) * 8 * BROW + j * 32, b[NT - 1][0], b[NT - 1][1]);\n}\nuint32_t a[4];\n'))
_SY523=(r"""DL_PDL_ENTRY()"""+_SB141+(r"""{
"""+_SX298+(_SP191+'p.K+(kb0+ng+d*NG)*64+16*(lane%4);\nxv[d][tok][0'))+_SB30+r"""));
xv[d][tok][1"""+_SB30+_SP439+('\n'+_SY174))
_SB523=(_SY90+_SB242+((',S,1,nullptr,0};\n'+_SB175+_SY283+'\n')+_SY235+r"""auto st=""")+_SY4+r""";
""")
_SP524=((_SP196+'(col / KCI)'+_SP40+') * RPITCH + (col & (KCI-1)')+_SP594)
_SX524=_SP575+_SY388
_SY524=((("""#endif
}
int64_t moe_init() {
int dev = 0, limit = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
"""+_SB62+'limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));\n')+_SX393+(_SB2+'moe_stream_kernel, '))+_SY1+(r"""
"""+_SY137+r"""#if MOE_TINY
"""))
_SB524=((r"""      ss+="""+_SP1+r"""ss,1);ss+="""+_SP1+r"""ss,2);
      """)+_SX143+('      for(int d=0;d<16;++d)xv[d]*=norm;\n      if(p.theta) {\n'+_SY2+'    for(int d=0;d<8;++d){const float2 cs=angles[j*32+c*8+d];const float e=xv[2*d],o=xv[2*d+1];xv[2*d]=e*cs.x-o*cs.y;xv[2*d+1]=e*cs.y+o*cs.x;}\n      }\n'+_SY2+'  for(int d=0;d<8;++d) {\n'))
_SY47=r""""}"""+_SX60+r"""
"""
_SP525=((_SX0+'i = 0; i < 8; ++i) {\n')+_SX365+'ps = fmaf(ns[i], ns[i], ps);\n'+_SY380)
_SX525=(_SP9+_SY1+r"""sh));
"""+_SP18+(('C*132);'+_SB58+_SB102+'\n')+_SP408+_SX397))
_SY525=('const int c = S.cnt[lane];\nconst int nch = (c + chunk - 1) / chunk;\nint incl_c = c, incl_n = nch'+_SP242+('c = '+_SY125+'u, incl_c, o);\nconst int vn = '+_SY125+"""u, incl_n, o);
if (lane >= o) { incl_c += vc; incl_n += vn; }
}
S.off[lane] = incl_c - c;
int pre_n = incl_n - nch;
if ((args.mode >> 3) & 1) {
pre_n = 0;
"""))
_SB525=(_SP0+('st=0;st<8;++st) {\nconst float a=ex2(fmaf(s[8*st],score_scale,-offl)),bb=ex2(fmaf(s[8*st+1],score_scale,-offl)),c=ex2(fmaf(s[8*st+2],score_scale,-offh)),d=ex2(fmaf(s[8*st+3],score_scale,-offh)'+_SX194+'ore_scale,-offl)),f=ex2(fmaf(s[8*st+5],score_scale,-offl)),gg=ex2(fmaf(s[8*st+6],score_scale,-offh)),h=ex2(fmaf(s[8*st+7],score_scale,-offh));\n'))
_SP526=_SX88+'constexpr int W=8, N=256, K=512, STEP=K/(W*16);\n'+_SX584+_SY397
_SX526=(("""wg_commit();
wg_wait<1>();
}
wg_wait<0>();
}
#endif
#if MOE_W8
#endif
"""+_SX28)+_SY0+('run_range'+_SX338+'uint32_t sc0, uint32_t full0, uint32_t empty0, const LaneOff& o, int lane,\n'+_SP129+'int wg_nt_min = 1) {\n#if MOE_WGHOT\nif constexpr (NT >= MF_HOT_MIN) {\n'))
_SY526='#else'+_SY341+"""((size_t)id.kc * args.rcap + wsl.route0) * RPITCH;
size_t rstep = (size_t)args.rcap * RPITCH;
uint32_t rbytes = (uint32_t)wsl.n * BROW;
if (direct) {
rsrc = args.x + (size_t)route_tok[wsl.route0 + min(lane, wsl.n - 1)] * H + id.kc * KCI;
rstep = KCI;
rbytes = (uint32_t)wsl.n * ROW_BYTES;
}
#if MOE_WGHOT
"""
_SB291=((_SB397+r"""else if (NT == 2) """)+_SX56)
_SB526=('const __nv_bfloat162* wh = '+_SX3+_SB434+_SY10+('{\nconst float2 wf = '+_SP4+r"""wh[i]);
ob[i] = """+_SP3+'v[2 * i] * rstd * (1.f + wf.x), v[2 * i + 1] * rstd * (1.f + wf.y));\n}\n'))
_SP527=_SY88+_SB14+r"""128;");
} else {
"""+_SB14+'216;");\nconst int ct=tid-256;\nconst int hp'+_SB15+'ct>>7,0)'+_SX240
_SX527=((_SX111+'0), word_of(sw, 0')+_SP596)
_SY527=((_SX111+'2), word_of(sw, 2')+_SP596)
_SB527=_SB583+_SP492
_SP528='return S.tail_code + ts * (RT_B * KCH) + rt * KCH + kg * S.rgt;\n}\n'+_SB0+'int range_size(const Sched& S, int code) { return code >= S.tail_code ? S.rgt : S.rg; }\nstruct ItemId { int phase, slot, rt, kc, gid; };\n'+_SB0+'ItemId decode_code(const Sched& S, int code) {\n'
_SX528=_SX88+'constexpr int W=4, N=256, K=512, STEP=K/(W*16);\n'+_SX584
_SP292=(_SP372+(_SP212+', int64_t splits) {\n'))
_SY528=_SY584+r"""#endif
"""
_SB528=((r"""x="""+_SB1+r"""q[0]);y="""+_SB1+r"""q[1]);
""")+_SY365+'float sn,cs;sincosf((seq+j)*p.inv[lane],&sn,&cs);float xx=x*cs-y*sn; y=x*sn+y*cs;x=xx;\n')
_SP529=_SY573
_SX529="""constexpr int MAX_STAGES = 8;
constexpr int DONE_A = NCONS * RT_A;
constexpr int DONE_B = NCONS * RT_B;
constexpr int PART_FLOATS = CHUNK * 16;
constexpr uint32_t M0 = 0x81C081C0u;
constexpr uint32_t SCALE_BASE2 = 0x60006000u;
constexpr float POST_NORM_EPS = 1e-8f;
"""
_SY529='cg::cluster_group cluster = cg::this_cluster();\nconst int rank = (int)cluster.block_rank();\nconst int row = blockIdx.x / C,'+_SB90+'const int idx = rank * (H / C) + tid * 8;\nconst size_t base = (size_t)row * H + idx;\n'
_SB529=(_SB365+(r"""p.out = """+_SB19+r"""out.data_ptr());
"""))
_SP530=(r"""bool fin=true;
"""+_SB223+_SP224+('const float pz=s[4*n+z];\nfin&=pz<=3.0e38f;\nfloat lg;asm("lg2'+_SY207+'lg) : "f"(pz));\ns[4*n+z]=pz>0.f?(lg+((z<2)?ol:oh))*inv:-INFINITY;\n}\n}\n'))
_SX530=_SX286+_SB584+r"""}
"""
_SP160=(('cfg.stream = '+_SY4+';\n')+_SB380+(_SB113+'pdl ? 1 : 0;\n'))
_SY530=_SP398+'#include <c10/cuda/CUDAGuard.h>\n'+_SB26+"""#include <cuda.h>
#include <cstdint>
#include <algorithm>
namespace moe {
constexpr int H = 4096, I = 4096, NLOCAL = 32, TOPK = 8;
"""
_SB530=(r"""__nv_bfloat162 a="""+_SP3+'v.x*.0625f,v.y*.0625f),b='+_SP3+('v.z*.0625f,v.w*.0625f);\n'+_SX176))
_SP531="""int off=(t^((idx&3))) *16;
cp_async16(smem_u32(raw+idx*64+off),p.kc+(size_t)rows[i]*p.HK*64+h*64+t*16,idx<past,0);
cp_async16(smem_u32(raw+K*64+idx*64+off),p.vc+(size_t)rows[i]*p.HK*64+h*64+t*16,idx<past,0);
if(i%2==1)cp_async_commit();
}
stamp(1);
"""
_SX531='      '+_SY316+'      uint64_t ds[2];\n#pragma unroll\n'+_SP75+'st<2;++st)ds[st]=desc8(kb)+uint64_t(2*st);\n#pragma unroll\n'+_SY258
_SY531='}\n#if MOE_WG || MOE_WGHOT\n'+_SB0+'uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\nreturn (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n'
_SB531="""constexpr int MAX_SLOTS = 320;
constexpr int FIN_MAX = 32;
struct Sched {
int cnt[NLOCAL];
int off[NLOCAL + 1];
int pn[NLOCAL + 1];
int nsl;
int chunk;
int rg, ra, rb;
int rgt, rbt;
int ntail;
int tail_code;
int nranges;
int totF, f_lo, f_hi;
"""
_SP532="""#define MF_LOCAL (MF_SM == 1 || MF_SM == 2)
#define MF_DUP (MF_SM == 2 || MF_SM == 3)
#ifndef MOE_HELPER
#define MOE_HELPER (!MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_WIDE && !MF_LOCAL)
#endif
#define MOE_SLOTROWS (MOE_GATHER && !MOE_WIDE)
"""
_SX532=((_SP194+'half)+(hp*64+key)*64;\n')+_SP381)
_SX160=(_SX408+r"""if(tid>=256) {
"""+_SP88+(_SX10+(_SB342+'256;\n')))
_SX292=(('int coop_ok=0,sm_count=0,active=0;\n'+_SB62+'coop_ok,cudaDevAttrCooperativeLaunch,qkv.get_device()));\n')+_SY504)
_SY292=_SP133+_SX392
_SY532=_SP578
_SB532=(r"""}
gt = """+_SX2+'gt * args.gs13[e])); up = '+_SX2+('up * args.gs13[e]));\nargs.inter[(size_t)route0 * I + st * 8 + tid'+_SX19+'}\n'))
_SP533=((_SX111+'1), word_of(sw, 1), a);\n')+_SY581)
_SX533=_SB186+' && w'+_SX109+'x'+_SB38+'32 &&\nw'+_SB38+'32);\nconst int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);\n'
_SY533=((('}\n}\n'+_SX28)+_SY0+'compute_item_wgh(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {\n')+_SX398)
_SB533=(('int bi = 0;\n'+_SY158+' u += G) {\n')+_SX224+'if (!ph) continue;\nconst int b = bi & 1;\nif (bi >= 2) mbar_wait(smem_u32(irempty + b), ((bi >> 1) - 1) & 1);\n')
_SP534=_SY90+_SB242+',S,1};\n'
_SX534='if ((lane & 3) == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(c_red + (uint32_t)b * (uint32_t)sizeof(red[0])), "f"(acc[0]), "f"(acc[2]) : "memory"); \\\nmbar_arrive((c_rfull + 8u * (uint32_t)b)); \\\n'
_SY534=((_SP0+r"""st=0;st<8;++st) {
""")+_SB135)
_SB534='compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE, o, acc);\nif (PAIR == 2) compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>('+_SY130+'/ 2, o, acc);\n} else\n#endif\n{\n'
_SP535=_SB362
_SX535="""#ifndef MOE_OPTS
#define MOE_OPTS 1
#endif
#ifndef MOE_GATHER
#define MOE_GATHER 0
#endif
constexpr int RPITCH = BROW / 2;
constexpr int PAIR = MOE_PAIR ? 2 : 1;
constexpr int RB = MOE_WG ? 256 : BROW;
"""
_SY535=('cp_async16(smem_u32(rows + tid * 16), args.x + tid * 8);\n'+_SX233+(_SX49+'if (PH == 1) griddep_wait();\n#pragma unroll 1\n'))
_SP632=_SP574
_SB535=(r"""*"""+_SP2+'qs+r*64+((2*c'+_SX114+'0],qw[1],qw[2],qw[3]);\n*'+_SP2+('qs+r*64+((2*c+1'+_SX114+'4],qw[5],qw[6],qw[7]);\n}\n'))
_SB292=_SP221
_SP536=(('for(int z=0;z<32;'+_SY19+'\n')+_SX381+_SY408)
_SX536=(_SB235+('const uint4 k8=key<8 ? *'+_SX1+_SY464))
_SY536=(_SB68+(_SX262+'\n'))
_SP293=_SY222
_SB536=(_SP9+_SY24+(',sh));\n'+_SP9+_SP24+'1));\n'))
_SP537=_SB588
_SY160=_SY20+_SP366+_SP138
_SX537=((_SB204)+_SX2+_SP314+_SX2+'y))*p.sm*LOG2E*ks);\n')
_SY537=_SX362+r"""#endif
"""
_SB537=_SB131
_SP538=((_SX111+'3), word_of(sw, 3), a);\n')+_SX366)
_SX538=(_SY88+(_SB14+'128;");\n} else if(tid<256) {\n'+_SX10+'40;");\n'))
_SY538=((_SP50+'12288+key*64+(c^((key>>1)&3))*16),kc+off,valid,0);\n')+_SB463+'}\n};\n')
_SB538=_SP381
_SP539=_SP298
_SX539=(_SP407+('uint64_t pol;\n'+_SX521+'\\n" : "=l"(pol));\nreturn pol;\n}\n'))
_SY539=((_SY7+'pack4_p8(float x0, float x1, float x2, float x3) {\n')+_SY228)
_SB539=((_SY194+', lbo = WGH_BOX * 16;\nuint32_t a[2][4];\n')+_SX0+'j = 0; j < 8; ++j) {\nfrag_step(c0, c1, sc, j, a[j & 1]);\nwg_fence();\n')
_SP540="""#ifndef MOE_WG
#define MOE_WG 0
#endif
#ifndef MOE_PAIR
#define MOE_PAIR 0
#endif
#ifndef MOE_TINY
#define MOE_TINY 0
#endif
#ifndef MOE_WIDE
#define MOE_WIDE 0
#endif
"""
_SB160=((_SY319+'pipe_init(bars+(STAGES+tid)*8,256); }\n')+_SB408)
_SX540=(_SY288+(_SX204+'8192;'+_SP199+'4096;'+_SY196+'048;\n'))
_SY540="""#endif
};
constexpr int FLAG_PDL = 1 << 16, FLAG_IDS_EARLY = 1 << 17, FLAG_PRENORM = 1 << 18;
constexpr int FLAG_SPECTEST = 1 << 19;
constexpr int PART_SLOTS = 48;
"""
_SB540=(_SB0+('uint2 lds64(uint32_t addr) {\nuint2 v'+_SB123+'v2.b32 {%0,%1}, [%2];\\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));\nreturn v;\n}\n'))
_SP541=_SP58+'\\n'+_SX202+'.b64 p, [%'+_SP287+': "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n'
_SX541=_SB404+'const int e = t_slot_e[sl], n = 1, route0 = sl;\nif (PH == 1 && e != last_e) {\n'
_SY541=_SX224+'const uint8_t* src = args.bank + ((size_t)t_slot_e[sl] * EXPERT_ITEMS + (ph ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;\n'
_SB541='        pp[st>>1][2*(st&1)]=pack4_p8(s[8*st],s[8*st+1],s[8*st+4],s[8*st+5]);\n        pp[st>>1][2*(st&1)+1]=pack4_p8(s[8*st+2],s[8*st+3],s[8*st+6],s[8*st+7]);\n'
_SP542=(('rw[0] = acc[0]; rw[1] = acc[2];\n'+_SB6+'if (PH == 0) {\nif (tid < 8) {\nfloat gt = 0.f, up = 0.f;\n')+_SX0+'w = 0; w < NCONS; ++w) {\n')
_SX542=(('o[4*n]*=alpha.x;'+_SB312+'\n}\n')+_SY381)
_SP59=_SB584+r"""}
"""
_SY542=':"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])\n:"r"(a[0][0]),"r"(a[0][1]),"r"(a[0][2]),"r"(a[0][3]),\n"r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),\n'
_SB542=(_SX43+('if(pdl){asm volatile("'+_SY28+'":::"memory");'+_SB3+'":::"memory");}\n#endif\n'))
_SP543=_SP409+'z.h=raw?255:max(0,int(v.w>>25)-3+int((v.y>>lane)&1)-int(wide)*4);\n'
_SX543=_SX495+'attr[0].val.clusterDim.x = (unsigned)C;'+_SP308+'\n'
_SY543=_SB0+'unsigned smem'+_SP79+_SY39+'; }\n'+_SB0+'uint4 ld4(const void* p) {\n'
_SB97=_SP366+_SP138
_SB543=(_SX0+('d = 16; d; d >>= 1) tot += '+_SY25+' tot, d);\nconst float rstd = rsqrtf(tot * (1.f / H) + args.pre_eps);\n'))
_SP544=((r"""float ss = 0.f;
"""+_SX0+'i = 0; i < 8; ++i) {\n')+_SX409+'ss = fmaf(v[i], v[i], ss);\n}\n')
_SX293=_SP482+'__syncwarp();\n'+_SP502+'\n__syncwarp();\n'
_SX544=_SX492+'\n'+_SX282+'\nconstexpr int CHUNK = 8 * NTMAX;\n'
_SY544=_SY379
_SB544=_SB196+'96 && next'+_SY127+'pos=k0+(t0+next)*96+'+_SY119+'(2*RAW_STAGES))*96+tid;\n'
_SX59=_SX0+'pack = 0; pack < kPacks; ++pack) {\nconst int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;\n'
_SP545=_SY377
_SX545=_SB87+_SX132+r"""#pragma unroll
"""
_SY545=r"""}
#endif
"""+_SB381+'if (NT > 0) {\n#if MOE_WG\n#else\n#if MOE_WGHOT\n'
_SB545=(('indices[i] = ('+_SY346+' + (p.lg_page>=0 ? pos>>p.lg_page : pos/p.page)] : 0;\n')+_SB6)
_SP98=_SP17+'" ::: "memory");\n}\n'+_SX22+'" ::: "memory");\n'
_SP546=_SY409+'const int seq = p.seq[b], k0 = p.window ? max(0, seq-p.window+1) : 0;\n'
_SX632=_SX162+'const int kb=kb0+ng+(it+d)*NG;\n'
_SX546=_SB409+r"""else *dst=0;
}
"""
_SY546=(_SP0+('z=0;z<32;++z){s[z]=0;o[z]=0;}\n'+_SP285+(_SY193+'\n')))
_SB546=(('unsigned done;\ndo{'+_SX29+'q; ')+_SP31+'q,[%1],0; selp.u32 %0,1,0,q;}"\n')
_SY293=(r"""uint32_t f[8];
"""+_SP0+('z=0;z<8;++z)f[z]=key<8 ? *'+_SX5+'32_t*>(ns+1024+(hp*8+key)*64+cc*16+2*z):0;\n'))
_SP547=_SY398+'const float norm = rsqrtf(ss*(1.f/64.f)+1e-5f);\n'
_SX547=((_SP77+'NONE, '+_SY51+'L2_128B,\n')+_SY287)
_SY547=r"""if (t < M) {
"""+_SX133+'for (int w8 = 0; w8 < NW; ++w8) s += red[w8][tid];\nout[(size_t)t * N + r0 + r] = s;\n}\n}\n'
_SB547=((_SP53+'0,384;" ::: "memory");\n')+_SB228)
_SB47=_SP88+_SX137+'vg_fence();\n#pragma unroll\n'
_SP548=_SB299+r"""#pragma unroll
"""
_SX548='const uint2 packed_sc=lds64(st+L.sraw);\nconst uint2 sb=make_uint2(prmt(packed_sc.x,0u,0x3120u),prmt(packed_sc.y,0u,0x3120u));\n'
_SY548=_SX220
_SB548="""}
static size_t stream_smem_bytes(int nmax, int stages, int R) {
#if MOE_TINY
(void)R;
return (size_t)nmax * 8208;
#else
"""
_SP549=_SX379
_SX549=_SY2+'        '+_SY43+'              '+_SX315
_SY549='          if(k+RS<ntot) {\n            int* dst=indices+((k+RS)%(2*RS))*128+tid;\n'+_SP95
_SB549=_SX138+'ONE_SF_ITEM(s, par, xb_sf)\nONE_SF_ITEM(s + 1, par, xb_sf + 4096u)\nONE_SF_END()\n}\n'
_SP550=_SP382+'for(int n=0;n<8;++n) {\n'
_SB293='#else\nelse '+_SX286+'#endif\n'
_SX550=_SY232+_SP410+r"""}
"""
_SY550=_SB496+'return n * ITEMS_A + slot * (RT_B * KCH) + rt * KCH + kg * S.rg;\n}\n'
_SB550=(r"""};
"""+_SY7+('smem_u32'+_SP79+'(uint32_t)'+_SY39+'; }\n'))
_SP551=_SP398+_SX54+_SB26
_SX551=_SB219
_SY551='}\nfence_mbar_init();\n'+_SB6+'const int alter = (ids_early && (args.mode & FLAG_SPECTEST)) ? 1 : 0;\n'
_SX98='for (int '+_SY112+'const int part = pair / kFPairs;\nconst int lane = pair % kFPairs;\n'
_SB551=r"""      commit();
"""+_SB68+r"""    };
"""
_SP552=((_SX6+'\n#endif\n}\n')+_SY0+r"""pdl_trigger() {
""")
_SP161=(_SX0+(_SX200+'{\nconst int float_index = index * kFParts + part;\n'))
_SX552=('float v = acc[r][t];\n'+_SX0+('o = 16; o; o >>= 1) v += '+_SY25+' v, o);\n'))
_SP294='uint32_t r0,r1,r2,r3;\n'+_SP514
_SY552='for (int c = lane; c < 512; c += 32) {\nconst uint4 raw = *'+_SX1+r"""row + c * 16);
"""
_SB552='gate.x=rcp(1.f+ex2(-gate.x*1.4426950408889634f));\n'+_SP336+'}\n'
_SP553=_SY233+'#define MOE_TMA 1\n#else\n#define MOE_TMA 0\n#endif\n'
_SX294=_SP377
_SX553="""uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
__nv_bfloat16* out;
"""
_SY553=_SP322+'      sh=(shs[0]+shs[1])+(shs[2]+shs[3]);\n    };\n'
_SB553=_SP0+'v=0;v<NV;v++){\nconst int i=ti+v*NT,dest=(i/4)%CS,slot=(i/(4*CS))*4+i%4;\n'
_SY98='if constexpr (!kPostNormIsInputScale && kPostWeight) {\nconst auto weight = post_w[pack][pair];\n'
_SX161=_SP99
_SP554='if constexpr (C == 8)'+_SY31+'.L2::128B [%0],[%1],16,%2;" ::\n'
_SX554=r"""}
"""+_SB398
_SY554=_SP0+'off=16;off;off>>=1)mx=fmaxf(mx,'+_SP1+r"""mx,off));
"""
_SB98=(_SX382+('for (int '+_SX37))
_SB554='#define MOE_WGHOT_HOST (MOE_WIDE && !MOE_WG)\n#define MOE_WGHOT (MOE_WGHOT_HOST && MOE_TMA)\n'
_SY294=_SX132+r"""};
"""
_SP555='int seq;\n'+_SY15+_SX356
_SX555=_SX265+'\n#pragma unroll\n'
_SB294=_SP316+'const int64_t tok=int64_t(b)*8+j;\n'
_SY555='if ((rdy_mask & nb) == nb) break;\n'+_SP300+r"""}
"""
_SY161=_SX284+'const int j=i/64,pos=k0+(t0+j)*64+i%64;\n'
_SB555='const uint32_t lb1 = st + o.lb1, lb4 = st + o.lb4, lb2 = st + o.lb2;\nuint32_t bq[4];\n'
_SP556=_SP0+'off=16;off;off>>=1)den+='+_SP1+r"""den,off);
"""
_SX556=_SP197+' {\nconst int u = 8 * warp + 4 * half + i;\n#pragma unroll\n'
_SY556="""#endif
#ifndef MF_BOX
#define MF_BOX 64
#endif
#ifndef MF_GK
#define MF_GK 2
#endif
"""
_SB556=r"""return z;
}
"""+_SB0+'Packet load(P p,int kb,int tid,Header hdr) {\n'
_SP557=_SX68
_SX557=_SP0+r"""d=0;d<32;++d){x[d]="""+_SB1+'qb[d]);ss+=x[d]*x[d];}\n'
_SY557='uint32_t out;asm("add.rn.f16x2 %0,%1,%2;":"=r"(out):"r"(a),"r"(b));return out;\n}\n'
_SB557=_SX397
_SY59='asm volatile(\n"{ .reg .pred no,yes; setp.ne.u32 no,0,0; setp.eq.u32 yes,0,0;\\n"\n'
_SB161=r"""return 0;}
"""+_SY382
_SP558=_SB0+'unsigned ld_acquire(const unsigned* p) {\nunsigned v;\n'
_SX558=(((_SX297+_SP232)+_SY70+_SX239+_SY70+_SB238+_SX12+_SP241)+_SY162+_SX301)
_SY558=_SP588+_SY18+'kraw);\nconst __nv_bfloat16* vb16'+_SY18+r"""vraw);"""+_SY14+_SY432+_SY14+_SX424+_SY14+'x[i] *= inv;\nif (rope) {'+_SB11+_SX420+_SB11+_SY417
_SB558=((_SB382+('const bool q_thread = qR < ROWS && ((qR % ROWS_H) >> 3) < L;\nconst unsigned q_mask = '+_SY122+' q_thread);\nif (q_thread) {\nconst int hp_r = qR / ROWS_H, r = qR % ROWS_H, j = r >> 3;\nfloat x[16];\nconst __nv_bfloat16* qb'))+_SY18+r"""qraw[qi]);"""+_SY14+_SB246+_SY14+_SP238+_SY14+'x[i] *= inv;\nif (rope) {'+_SB11+_SP421+_SB11+_SP237+'if constexpr (LMAX > 1) {'+_SY14+r"""x[i]"""+_SB4+_SY441+_SB11+_SB236)
_SP559=_SY621+_SY580
_SX559=_SX577+_SY75+"""
}
__syncthreads();stamp<TRACE>(p,7);
}
}else{
"""
_SY559=_SB391+_SY75+_SY596+_SY75+'}}\nstamp<TRACE>(p,8);\n}\n}\n'
_SB559=_SB580
_SP560=_SY44+_SX423
_SX560=((_SP359+_SY317)+_SP92+'stamp<true>(p,4);}}\n}\nif constexpr(TRACE)'+_SP92+_SP429)
_SY560=_SB591+_SB136+_SY297+r"""}
__syncthreads();
"""+_SY99+_SY592
_SP295=(_SY300+_SY131+(_SB119+'\n}\n'))
_SB560=((((_SB2+'kernel<MT,NG,D,true>,')+_SY24+r""",bytes));
""")+_SB233)+_SB32+'kernel<MT,NG,D,true>,p));}\n')
_SP561=_SP376+_SX22+r"""":"""+_SY420
_SX561=_SY576
_SY561=(_SX597+(_SX410+_SP76))
_SB561=(('}\n#endif\n}\n__syncwarp();\n'+_SX476+'\n')+_SP223+(r"""}
"""+_SY0+_SB279))
_SX295=_SX633+_SY599+_SP302+_SX597
_SP562=_SP364+_SB389+'for(int d=0;d<16;++d)x[d]*=norm;\n'
_SY295=_SY297+r"""}
__syncthreads();
"""
_SX562=_SX299+_SB232
_SY562=(('for (int r = (tid-128) >> 2; r<64; r+=64) {\nconst int c = tid&3, hp=head, jr=r'+_SY201)+_SY410+'const uint4* qr=early_q;\n')
_SB562=(('template<int L,int C> '+_SY58+' DL_PDL_ENTRY();\nconstexpr int K=2048/C,STEP=K/(W*16);\n')+_SX32+r"""uint8_t mem[];
""")
_SP563=(_SP222+(_SB36+_SX145+('}\n'+_SP66+'7);\n}\n')))
_SX563=((_SY45+'}\n'+_SY174)+_SX162)
_SY563=_SX231+_SB403+_SB230
_SB563=(_SY632+(_SY366+r"""TL_STAMP(10);
"""))
_SP564=_SB346+'tid/32'+_SB338+'unit%p.HK,b=unit/p.HK,jp=0;\n'
_SX564=(_SX376+(_SP44+'\nif constexpr(RED==2){\n'))
_SY564='const float sfold = p.qk_scale * p.sm_scale * LOG2E * kscale;\nconst float qfold = ATTN_FP8_QK ? 1.f : sfold;\nuint8_t* q_s8 = '+_SP26+'q_s);\n'
_SB564=r"""} else {
"""+_SY366
_SP565=_SP584
_SX565=_SB380
_SY565=_SY298
_SB295='const int my_tiles = t1 - t0;\n'+_SP374
_SP296='constexpr int NT=32*NG;\nconst int SPLIT=ONE?1:p.S;\n'+_SP399
_SB565=_SB298
_SP566=_SX395
_SX566=_SP396
_SY566=_SP373
_SB566=_SY391
_SP567=_SP234+_SP300+'}\n#if MOE_GATHER\n#if MOE_WG\n'
_SX567=_SX366
_SY567=_SX399
_SX296=(_SY235+('auto st='+_SY4+';\n'))
_SB567=(_SY232+(_SB311+'}\n'))
_SP568=_SY219
_SX568=_SY372
_SY568=_SY224+_SB235
_SB568=_SX359
_SP569=(_SP574+(_SP339+';\n'))
_SX569=_SP382
_SY569=_SX298
_SB569=_SP88+_SP89
_SP570=_SB68
_SX570=_SX284+_SP383
_SY570=_SY381
_SB570=((r"""}
"""+_SY0+'cp16(unsigned d,const void* s) {\n')+_SP13+'[%1],16;"::"r"(d),"l"(s):"m'+_SY3+_SX439+r""" {
asm volatile"""+_SB55+_SP440+r""""
:"+"""+_SP144+r""""r"("""+_SP245+(r"""
}
"""+_SY0+'decode8(unsigned (&a)[4],unsigned l0,unsigned l1,unsigned e,unsigned b) {\n'))
_SP571=((_SX26+'5140;":"=r"(a[0]):"r"(l0),"r"(h0));\n'+_SX26+'7362;":"=r"(a[1]):"r"(l0),"r"(h0));\n')+_SX442+('\n'+_SX26+'7362;":"=r"(a[3]):"r"(l1),"r"(h1));\n}\n'+_SY336+'\n'))
_SX571=_SB582
_SY571=_SP399
BF_CUDA_SRC=r"""#include <cstdint>
"""+_SB97+((("""#include <cuda.h>
#include <cudaTypedefs.h>
namespace okc {
constexpr int CW = 4;
constexpr int NTHREADS = (CW + 1) * 32;
enum { LOAD_CPASYNC = 0, LOAD_BULK = 1 };
enum { RED_NONE = 0, RED_CLUSTER = 1, RED_SPIN = 2, RED_LAST = 3 };
struct Params {
const __nv_bfloat16* w"""+_SX86+""";
void* out;
float* ws;
unsigned* bars;
unsigned long long* trace;
int m, N, K, S, ldx, stages, loader, red, rot;
int layout;
int npack16;
int evict;
int ilv;
int spin;
int xbulk;
int xk;
int xcons;
int pdl;
int ncols;
};
""")+_SY233+'#define OKC_SM90 1\n#else\n#define OKC_SM90 0\n#endif\n'+_SB363+'asm volatile("mbarrier.init.shared.b64 [%0], %1;\\n" :: "r"(bar), "r"(count) : "m')+_SY3+_SY433+'.b64 st, [%0];\\n}\\n'+_SY83+'}\n'+_SB433+'ok;\n#if OKC_SM90\n'+_SP58+_SY142+(_SP287+': "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n#else\n'))+_SP541+'#endif\nreturn ok != 0;\n}\n'+_SB0+'bool mbar_test_spin(uint32_t bar, uint32_t parity) {\nuint32_t ok;\n'+_SP541+(((r"""return ok != 0;
}
"""+_SY0+'mbar_wait(uint32_t bar, uint32_t parity, int spin = 0) {\nif (spin) { while (!mbar_test_spin(bar, parity)) {} }\nelse { while (!mbar_test(bar, parity)) {} }\n}\n')+_SX406)+_SP13+' [%1], 16;'+_SP174+_SY3+'bar_sync(int id, int n) {'+_SX50+'%0, %1;\\n" :: "r"(id), "r"(n) : "memory")'+_SB92+(('long long gtimer() {\nunsigned long long t;\n'+_SB27+'" : "=l"(t));\nreturn t;\n}\n')+_SY0+'pdl_wait() {\n#if OKC_SM90\n'))+_SP552+(r"""#if OKC_SM90
"""+_SB3+('" ::: "memory");\n#endif\n}\n'+_SB0+r"""unsigned smid() {
unsigned r;
asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
return r;
}
#define TRACE(slot) do { if (p.trace && threadIdx.x == 0) \
p.trace[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 8 + (slot)] = gtimer(); } while (0)
"""))+_SP558+(_SX246+(_SY231+('return v;\n}\n#if OKC_SM90\n'+_SY0+'fence_mbar_init() {\n'))+_SP17+r"""\n" ::: "m"""+_SY3+'mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n'+_SY13+' [%0], %1;\\n" :: "r"(bar), "r"(bytes) : "m'+_SY3+'bulk_g2s'+_SX64+', uint32_t bytes'+_SP93+_SX57+_SY440+_SY3+r"""bulk_g2s"""+_SP420+r"""emory");
}
""")+_SX539+((_SY427+'barrier.cluster.wait.acquire.aligned;\\n" ::'+_SB44+'32_t mapa_shared'+_SP85+'rank) {\nuint32_t r;\nasm volatile'+_SY436+_SB70+'void cluster_arrive_relaxed() {\n'+_SX22+r"""\n" ::: "m"""+_SY3+r"""cluster_wait() {
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}
#endif
"""+_SY0+'lds128(uint32_t (&a)[4], uint32_t addr) {\nasm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n"\n: "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "m'+_SY3+'mma_bf16(float (&d)[4], const uint32_t (&a)[4], '+_SP41+'asm'+_SB55+'bf16.bf16'+_SY106+_SX91+r"""
"""+_SP410+r"""}"""+_SB8+('#define OKC_WGMMA 1\n#else\n#define OKC_WGMMA 0\n#endif\n'+_SB0+('uint64_t wg_desc'+_SP85+"""lbo, uint32_t sbo, uint32_t swz = 0) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)swz << 62);
}
#if OKC_WGMMA
""")))+_SB597+((r"""N> """+_SY0+'wg_wait() {\n'+_SX62+'%0;\\n" :: "n"(N) : "memory");\n}\ntemplate <int NR> '+_SY0+'reg_fence(float (&d)[NR]) {\n'+_SX0+'i = 0; i < NR; ++i) asm volatile("" : "+f"(d[i]) :: "m')+_SY3+'tma_x2d(uint32_t'+_SB115+'int c0, int c1'+_SP93+_SB247+' [%1, {%2, %3}], [%4'+_SP248+'bar'+_SB65+'inline void make_xmap(CUtensorMap* map, const void* x, int64_t m, int64_t K, int64_t ldx, int MT, int KT, int xsw) {\nstatic PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;\nif (!encode) {\n'+_SY91+(("""ByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000,
cudaEnableDefault, &q));
TORCH_CHECK(encode != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
}
CUresult r;
if (xsw) {
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)(ldx * 2)};
cuuint32_t box[2] = {64, (cuuint32_t)MT};
cuuint32_t estr[2] = {1, 1};
r = encode(map, """+_SY63+'2'+_SY350+_SP77+'128B, '+_SY51+'L2_128B,\n')+_SY287+("""} else {
cuuint64_t dims[3] = {8, (cuuint64_t)m, (cuuint64_t)(K / 8)};
cuuint64_t strides[2] = {(cuuint64_t)(ldx * 2), 16};
cuuint32_t box[3] = {8, (cuuint32_t)MT, (cuuint32_t)(KT / 8)};
cuuint32_t estr[3] = {1, 1, 1};
r = encode(map, """+_SY63+'3'+_SY350))))+_SX547+((r"""}
"""+_SX383+"""using namespace okc;
__device__ int dl_bf_pdl = 0;
__device__ int dl_bf_pdl2 = 0;
static int dl_bf_pdl2_host = 0;
namespace comp12 {
using namespace okc;
constexpr int CB=6176, XO=25600, NS=4, NT=544;
""")+_SP30+(("""static_assert(OKC_WGMMA,"S7-C Hopper build must compile the active WGMMA consumer");
#endif
struct P {
const uint8_t* w; const uint32_t* exc; const uint16_t* raw;
__nv_bfloat16* out; float* ws; unsigned* count;
int M,N,K,S;
int pf;
int cap,cl,smj,pre2,ur;
};
"""+_SY0+"""decode(uint32_t (&a)[4][4],uint32_t ptr,const uint32_t* exc,const uint16_t* raw,int tid) {
static_assert(CB==6176,"S7-C active consumer must use the compact tile");
uint32_t flags,off;
asm("ld.shared.v2.u32 {%0,%1},[%2];":"=r"(flags),"=r"(off):"r"(ptr+6144+(tid/32)*8));
const unsigned lane=tid&31;
if(flags&(1u<<lane)) {
const uint32_t ix=off+__popc(flags&((1u<<lane)-1u));
""")+_SP134+(('uint4 v;\nif(j<3) asm("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];":'+_SX25+'):"r"(ptr+tid*48+j*16));\nelse v=__ldg(')+_SX1+'raw+size_t(ix)*8));\n'))+_SY246+(('\n}\n} else {\nuint32_t lo0[4],lo1[4],e[4];\n'+_SX287+'":"=r"(lo0[0]),"=r"(lo1[0]),"=r"(e[0]),"=r"(lo0[1]):"r"(ptr+tid*48));\n'+_SX287+'":"=r"(lo1[1]),"=r"(e[1]),"=r"(lo0[2]),"=r"(lo1[2]):"r"(ptr+tid*48+16));\n'+_SX287+'":"=r"(e[2]),"=r"(lo0[3]),"=r"(lo1[3]),"=r"(e[3]):"r"(ptr+tid*48+32));\n')+_SP134+((r"""asm("{ .reg .b32 r,h0,h1;\n"
"shf.r.wrap.b32 r,%6,%6,4;\n"
"lop3.b32 h0,%6,0x87878787,0x38383838,0xea;\n"
"lop3.b32 h1,r,0x87878787,0x38383838,0xea;\n"
"prmt.b32 %0,%4,h0,0x5140; prmt.b32 %1,%4,h0,0x7362;\n"
"prmt.b32 %2,%5,h1,0x5140; prmt.b32 %3,%5,h1,0x7362; }"
:"=r"(a[j][0]),"=r"(a[j][1]),"=r"(a[j][2]),"=r"(a[j][3])
:"r"(lo0[j]),"r"(lo1[j]),"r"(e[j]));
}
}
}
__global__ void codec(const uint8_t* data,const uint32_t* exc,const uint16_t* raw,uint4* out) {
"""+_SP87+' uint8_t sm[CB];\nfor(int i=threadIdx.x;i<CB/4;i+=128)'+_SX20+'sm)[i]='+_SX5+'32_t*>(data+size_t(blockIdx.x)*CB)[i];\n__syncthreads();uint32_t a[4][4];decode(a,smem_u32(sm),exc,raw,threadIdx.x);\n')+_SP0+'j=0;j<4;j++)out[size_t(blockIdx.x)*512+j*128+threadIdx.x]=make_uint4(a[j][0],a[j][1],a[j][2],a[j][3]);\n}\n#if OKC_WGMMA\n'+_SY0+'afence(uint32_t (&a)[4][4]) {\n')+_SP134+(_SP0+'r=0;r<4;r++)asm volatile("":"+r"(a[j][r])::"memory");\n}\n}\ntemplate<int MT> struct RS;\ntemplate<>struct RS<8>{static '+_SY0+('run(float (&d)[4'+_SP195)))+_SY141+(((_SB22+'8'+_SP186+'}, {%4,%5,%6,%7}, %8, p,1,1,0; }" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])')+_SX171+'}};\ntemplate<>struct RS<16>{static ')+_SY0+('run(float (&d)[8'+_SP195))+_SY141+_SB22+'16'+_SP186+',%4,%5,%6,%7}, {%8,%9,%10,%11}, %12'+_SX428+((_SX171+'}};\ntemplate<>struct RS<32>{static ')+_SY0+('run(float (&d)[16'+_SP195))+_SY141+_SB22+'32'+_SP186+',%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20'+_SX428+((',"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])'+_SX171+'}};\ntemplate<int MT> ')+_SY0+'issue(float (&acc)[MT/2],uint32_t (&a)[4][4],uint32_t x) {\nconst uint64_t db=wg_desc(x,16,1024,1);\nafence(a);wg_fence();\n'+_SP0+'j=0;j<4;j++)RS<MT>::run(acc,a[j],db+uint64_t(j*2));\nwg_commit();\n}\n#endif\n'+_SP63+'> '+_SY0+(_SP200+'\n#if OKC_WGMMA\n'+_SX329+'\n'))+_SB3+('" ::: "memory");\nconstexpr int NS=NR?NR:MT<=8?4:MT<=16?6:4;\nconstexpr int STB=XO+4*MT*128,BO=NS*STB;\n'+_SP89+('__shared__ int last;\nconst uint32_t sb=smem_u32(sm),full=sb+BO,empty=full+NS*8;\nconst int laneid=threadIdx.x,tid=laneid%128,wid=laneid/128,g=blockIdx.x/p.S,split=blockIdx.x%p.S,total=p.K/256,kst0=4*(total*split/p.S),steps=total*(split+1)/p.S-total*split/p.S;\nconst uint32_t rxb=empty+NS*8,inb=rxb+16;\nif(laneid==512){for(int i=0;i<NS;i++){mbar_init(full+i*8,1);mbar_init(empty+i*8,4);}if(p.cl&&!split)mbar_init(rxb,1);fence_mbar_init();if(p.cl&&!split)mbar_expect_tx(rxb,(p.S-1)*p.M*256);'+_SB6+'if(p.cl)'))+_SX22+(('":::"memory");\nif(laneid>=512) {\nif(laneid==512) {\n'+_SX210+'?2:NS);const bool ef=MT>8;\nauto wst=[&](int it){return p.w+(p.smj?size_t(g)*4+size_t(it)*(p.N/16):size_t(g)*(p.K/64)+kst0+4*it)*CB;};\n')+_SP136+(('mbar_expect_tx(full+it*8,4*CB+4*MT*128);\n'+_SP177+_SY218+'\nconst uint8_t* b0=p.w+(size_t(g)*(p.K/64)+kst0+4*pre)*CB;const uint32_t tot=uint32_t(steps-pre)*4u*CB;\nfor(uint32_t o=0;o<tot;o+=32768u){const uint32_t n=tot-o<32768u?tot-o:32768u;\n')+_SB46+'"::"l"(b0+o),"r"(n):"memory");}\n}\n'))+_SX6+(r"""
"""+_SP136+(_SB103+"""}
for(int it=pre;it<steps;it++) {
const int st=it%NS;const uint32_t dst=sb+st*STB;
if(it>=NS)mbar_wait(empty+st*8,((it/NS)-1)&1);
mbar_expect_tx(full+st*8,4*CB+4*MT*128);
if(ef)bulk_g2s_hint(dst,wst(it),4*CB,full+st*8,policy_evict_first());else bulk_g2s(dst,wst(it),4*CB,full+st*8);
for(int h=0;h<4;h++)tma_x2d(dst+XO+h*MT*128,&xm,(kst0+4*it+h)*64,0,full+st*8);
}
}
if(p.cl)"""))+_SP44+((("""
return;
}
float acc[MT/2]={};uint32_t a[4][4],b[4][4];
mbar_wait(full,0);decode(a,sb+wid*CB,p.exc,p.raw,tid);issue<MT>(acc,a,sb+XO+wid*MT*128);
for(int it=1;it<steps;it+=2) {
int st=it%NS;uint32_t dst=sb+st*STB;
bool r=!ER||__all_sync(~0u,mbar_test_spin(full+st*8,(it/NS)&1));
if(!r){wg_wait<0>();"""+_SP313+'mbar_wait(full+st*8,(it/NS)&1);decode(b,dst+wid*CB,p.exc,p.raw,tid);issue<MT>(acc,b,dst+XO+wid*MT*128);\nif(r){wg_wait<1>();'+_SP313+'if(it+1<steps) {\nst=(it+1)%NS;dst=sb+st*STB;\nr=!ER||__all_sync(~0u,mbar_test_spin(full+st*8,((it+1)/NS)&1));\nif(!r){wg_wait<0>();'+_SB317+'mbar_wait(full+st*8,((it+1)/NS)&1);decode(a,dst+wid*CB,p.exc,p.raw,tid);issue<MT>(acc,a,dst+XO+wid*MT*128);\nif(r){wg_wait<1>();'+_SB317+"""}
}
wg_wait<0>();afence(a);afence(b);reg_fence(acc);
const int lane=tid%32,wr=(tid/32)*16+lane/4,q=lane%4;
bar_sync(3,512);
float* local=""")+_SY9+r"""sm);
""")+_SY299+"""const int tok=8*j+2*q+(r&1),row=wr+8*(r>>1);
local[wid*MT*68+tok*68+row]=acc[4*j+r];
}
}
bar_sync(2,512);
if(p.cl)""")+_SP44+'\nfor(int i=laneid*4;i<p.M*64;i+=2048) {\nconst int src=(i/64)*68+i%64;\nfloat4 part[4];\n'+_SP0+'h=0;h<4;h++)part[h]=*'+_SX4+'local+h*MT*68+src);\nfloat4 v=part[0];\n'+_SP0+'h=1;h<4;h++){v.x+=part[h].x;v.y+=part[h].y;v.z+=part[h].z;v.w+=part[h].w;}\nif(p.cl){\nif(split){'+_SX15+'v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(mapa_shared(inb+uint32_t(split-1)*MT*256+i*4,0)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),'+_SY199+'continue;}\nunsigned done;do{'+_SX29+'q; '+_SP31+(('q,[%1],0; selp.u32 %0,1,0,q;}":"=r"(done):"r"(rxb'+_SX85+';\nfor(int sp=1;sp<p.S;sp++){float4 q;')+_SP318+'":"=f"(q.x),"=f"(q.y),"=f"(q.z),"=f"(q.w):"r"(inb+uint32_t(sp-1)*MT*256+i*4):"memory");v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;}\n}\nif(p.S==1||p.cl){\n'))+_SB530+((_SY177+"""}
if(p.S==1||p.cl)return;
__threadfence();bar_sync(1,512);
if(laneid==0){last=atomicAdd(p.count+g,1u)==unsigned(p.S-1);if(last)atomicExch(p.count+g,0u);}
bar_sync(1,512);
if(last)for(int i=laneid*4;i<p.M*64;i+=2048) {
float4 part[8];
""")+_SP0+'sp=0;sp<8;sp++)if(sp<p.S)part[sp]=__ldcg('+_SX4+'p.ws+(size_t(g)*p.S+sp)*MT*64+i));\nfloat4 v=part[0];\n'+_SP0+'sp=1;sp<8;sp++)if(sp<p.S){v.x+=part[sp].x;v.y+=part[sp].y;v.z+=part[sp].z;v.w+=part[sp].w;}\n')+_SB530+(r"""}
#endif
"""+_SY244+(_SP166+'template<int MT> '+_SP5+'NT,1) void kernel_lb'+_SP166+('template<int MT> '+_SP5+'NT,1) void kernel_ue'))+_SY92+r"""0,true>(xm,p);"""+_SY244+r"""_ud"""+_SY92+r"""5>(xm,p);"""+_SY244+r"""_ude"""+_SY92+(('5,true>(xm,p);}\n'+_SY61+') {\nconstexpr int NS=MT<=8?4:MT<=16?6:4;\nint SMEM=NS*(XO+4*MT*128)+NS*16;\n'+_SX187+'\nif constexpr(MT>16){if(p.ur&1){SMEM=5*(XO+4*MT*128)+80;fn=p.ur&2?kernel_ude<MT>:kernel_ud<MT>;}else if(p.ur&2)fn=kernel_ue<MT>;}\nelse if constexpr(MT>8){if(p.ur&2)fn=kernel_ue<MT>;}\n'+_SP105+'\n')+_SP69)+_SY1+'sm));\nif (dl_bf_pdl2_host||p.cl) {\n'+_SP109+'p.N/64*p.S);cfg.blockDim=dim3(NT);cfg.dynamicSmemBytes=sm;cfg.stream=st;\n'+_SP10+'[3];int na=0;if(dl_bf_pdl2_host){attr[0].id='+_SP6+r"""attr[0"""+_SP8+'=1;na=1;}\nif(p.cl){attr[na'+_SP45+'[na].val.clusterDim.x=p.S;attr[na].val.clusterDim.y=attr[na].val.clusterDim.z=1;na++;attr[na'+_SX242+'na'+_SY38+'='+_SB18+'LoadBalancing;na++;}\n'+_SY86+'na;'+_SX9+"""fg,fn,xm,p));
} else fn<<<p.N/64*p.S,NT,sm,st>>>(xm,p);
}
}
void crs_decode(torch::Tensor data,torch::Tensor exc,torch::Tensor raw,torch::Tensor out) {
comp12::codec<<<data.size(0),128,0,"""+_SY4+('>>>((const uint8_t*)data.data_ptr(),(const uint32_t*)exc.data_ptr(),(const uint16_t*)raw.data_ptr(),(uint4*)out.data_ptr());\n'+_SY20+(('void crs_run(torch::Tensor data,torch::Tensor exc,torch::Tensor raw,'+_SB80+'out,torch::Tensor ws,'+_SY213+') {\nusing namespace comp12;\n')+_SP463+'\nP p{(const uint8_t*)data.data_ptr(),(const uint32_t*)exc.data_ptr(),(const uint16_t*)raw.data_ptr(),\n'+_SP111+'(float*)ws.data_ptr(),(unsigned*)count.data_ptr(),(int)x.size(0),(int)out.size(1),(int)x.size(1),(int)S};\n'+_SY267+'#if OKC_WGMMA || !defined(__CUDA_ARCH__)\nCUtensorMap xm;const int MT=p.M<=8?8:p.M<=16?16:32;\nokc::make_xmap(&xm,x.data_ptr(),p.M,p.K,x.stride(0),MT,64,1);\nauto st='))+_SY4+(';\n'+_SB329+"""
C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}
void bf_set_pdl2_host(int64_t on) { dl_bf_pdl2_host = (int)on; }
"""))
BF_CPP_SRC=_SX24+'void crs_decode('+_SX41+','+_SX41+');\nvoid crs_run('+_SY27+'torch::Tensor,int64_t);\nvoid bf_set_pdl2_host(int64_t on);\n'
AT_CUDA_SRC=('#define ATTN_LAYER_PDL 1   \n'+_SY54+('#define DL_LAYER_PDL_WAIT() asm volatile("'+_SY28+'" ::: "memory")\n#else\n#define DL_LAYER_PDL_WAIT() do { } while (0)\n#endif\n'))+_SY528+('#ifndef DL_PDL_WAIT_ONLY\n'+_SP30+'#define DL_PDL_WAIT_ONLY() do { '+_SX6+' } while (0)\n#define DL_PDL_TRIGGER_ONLY() do { '+_SB3+("""" ::: "memory"); } while (0)
#else
#define DL_PDL_WAIT_ONLY() do { } while (0)
#define DL_PDL_TRIGGER_ONLY() do { } while (0)
#endif
#endif
static int dl_at_pdl = 0;
void at"""+_SY111+"""at_pdl = (int)on; }
static int dl_at_qp_pol = 0, dl_at_qp_carve = -1, dl_at_qp_trig = 0;
void at_qp_set(int64_t pol, int64_t carve, int64_t trig) { dl_at_qp_pol = (int)pol; dl_at_qp_carve = (int)carve; dl_at_qp_trig = (int)trig; }
static int dl_at_pdl2 = 0;
void at_set_pdl2(int64_t on) { dl_at_pdl2 = (int)on; }
static int dl_cluster_policy = 0;
void at_set_policy(int64_t v) { dl_cluster_policy = (int)v; }
"""))+_SY548+_SX61+_SB224+"""#include <type_traits>
#include <cmath>
namespace attn_m218 {
constexpr int NTHREADS = 256;
constexpr int TILE = 64;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = 2 * TILE * ROWB;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float P_OFFSET = 8.0f;
"""+_SP225+'const int32_t* seq_lens;\nconst int64_t* cache_loc;\nconst int32_t* page_table;\n'+_SX553+"""float* ws;
unsigned* counters;
unsigned long long* tl;
int B, L, hq, hkv, pairs, page_size, lg_ps, max_pages, window, C, G, parallel;
int row_stride;
int kv_row_bytes;
float qk_scale, sm_scale, rope_theta;
float inv_freq[32];
"""+_SB550+("""#ifndef ATTN_FP8_QK
#define ATTN_FP8_QK 0
#endif
#ifndef ATTN_TIMELINE
#define ATTN_TIMELINE 0
#endif
constexpr int TL_N = 16;
"""+_SB0+'uint64_t globaltimer() {\nuint64_t t; '+_SB27+'\\n" : "=l"(t)); return t;\n}\n'+_SY7+'smid() {\nuint32_t s; asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(s)); return s;\n}\n'+_SB0+(r"""uint64_t clock64_() {
uint64_t t; asm volatile("mov.u64 %0, %%clock64;\n" : "=l"(t)); return t;
}
#define TL_STAMP(i) do { if (ATTN_TIMELINE && threadIdx.x == 0 && p.tl) { \
if ((i) == 0) {"""+_SB207+'] = globaltimer();'+_SB207+' + 1] = clock64_(); } \\\nelse'+_SB207+""" + (i)] = clock64_(); } } while (0)
#ifndef ATTN_EVICT_FIRST
#define ATTN_EVICT_FIRST 0
#endif
#ifndef ATTN_L2_128B
#define ATTN_L2_128B 0
#endif
"""))+_SX539+(((_SY0+(('cp_async16'+_SX64+', bool valid, uint64_t pol) {\nint sz = valid ? 16 : 0;\n#if ATTN_EVICT_FIRST\n'+_SP190+'cache_hint [%0], [%1], 16, %2, %3;\\n"\n:: "r"(dst), "l"(src), "r"(sz), "l"(pol) : "memory");\n#elif ATTN_L2_128B\n'+_SP190+'128B [%0],')+_SX322+': "memory");\n#else\n'))+_SP13+_SX322+_SX90+(('cp_async4'+_SX64+_SX343+';')+_SP174)+_SY3+((('cp_async_commit() { '+_SY156+'\\n" ::: "memory"); }\ntemplate <int N>\n')+_SY0+('cp_async_wait() { '+_SY33+'group %0;\\n" :: "n"(N) : "memory"); }\n'))+_SX234+('float y;\n'+_SP103+'\\n" : "=f"(y) : "f"(x));\nreturn y')))+_SX598+((r"""void cvt4_e4m3_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n"
" cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n" : "=r"(lo), "=r"(hi) : "r"(x));
}
"""+_SB0+'uint16_t cvt_f32x2_e4m3(float x0, float x1) {\nuint16_t r;\nasm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\\n" : "=h"(r) : "f"(x1), "f"(x0))')+_SB70+(('uint32_t pack_f16x2(float lo, float hi) {\n__half2 h = __floats2half2_rn(lo, hi);\nreturn *'+_SX20+'&h);\n}\n')+_SY0+('mma_e4m3(float* c, const uint32_t* a, '+_SP41+'asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3'+_SY106+'\\n"\n'))))+_SX550+(_SY0+(('mma_f16(float* c, const uint32_t* a, '+_SP41+'asm volatile')+_SB55+('f16.f16'+_SY106+'\\n"\n')))+_SX550+(_SB0+('uint4 lds128(uint32_t addr) {\nuint4 v;\n'+_SY155+('\\n" '+_SY49+'r"(addr));\nreturn v;\n}\n')))+_SB540+((_SY233+('#define ATTN_HAS_CLUSTER 1\n'+_SY7+'cluster_rank() {\nuint32_t r; asm("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(r)); return r;\n}\n'))+_SY427+' barrier.cluster.wait.acquire.aligned;\\n" ::'+_SB44+'32_t mapa'+_SP85+'rank) {\nuint32_t r; asm'+_SY436+r"""; return r;
}
"""+_SY0+'st_dsmem_f32x4(uint32_t addr, float4 v) {\nasm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\\n" :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "m'+_SY3+'st_dsmem_f32x2(uint32_t addr, float a, float b) {\nasm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\\n" :: "r"(addr), "f"(a), "f"(b) '+_SB44+(r"""32_t ld_dsmem_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared::cluster.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v;
}
#else
#define ATTN_HAS_CLUSTER 0
#endif
"""+_SB0+'int swz(int key) { return (key & 6) ^ ((key & 1) << 2); }\n'+_SY6+('sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }\n'+_SB77+'>\n'+_SB9+'NTHREADS, (LMAX == 1 ? 2 : 1))\nattn_kernel'+_SX7+_SB217+'\n')))+_SB605+_SB393+_SY532+_SY362+_SP535+_SX616+"""uint4 kraw[2], vraw[2];
int64_t new_row = 0;
const int nR = tid >> 2;
const int n_j = nR >> 1, n_h = nR & 1;
const bool new_thread = owner && (nR < 2 * L);
"""+_SP295+_SX620+_SY406+_SX551+_SP394+_SB295+(("""for (int i = tid; i < STAGES * TILE; i += NTHREADS) {
const int tl = i >> 6, kk = i & 63;
const int pos = k0 + (t0 + tl) * TILE + kk;
int ent = 0;
if (tl < my_tiles && pos < k1) ent = pt_b[lg >= 0 ? (pos >> lg) : (pos / ps)];
pt_s[tl * 64 + kk] = ent;
"""+_SB6+"""TL_STAMP(3);
const uint64_t pol = ATTN_EVICT_FIRST ? policy_evict_first() : 0ull;
auto issue = [&](int j) {
const int stage = j % STAGES;
const int kb = k0 + (t0 + j) * TILE;
const int kv = min(TILE, k1 - kb);
const int c = tid & 7;
""")+_SX230+'const int32_t* ents = pt_s + (j % PT_SLOTS) * 64;\n'+_SX0+"""h2 = 0; h2 < 2; ++h2) {
const int kk = (tid >> 3) + 32 * h2;
const bool ok = kk < kv;
const int pos = kb + kk;
const int ent = ents[kk];
int64_t row = 0;
if (ok) row = (int64_t)ent * ps + (lg >= 0 ? (pos & (ps - 1)) : (pos % ps));
const int64_t boff = row * p.kv_row_bytes + pair * ROWB + c * 16;
const uint32_t dst = sbase + kk * ROWB + ((c ^ swz(kk)) << 4);
cp_async16(dst, p.k_cache + boff, ok, pol);
cp_async16(dst + TILE * ROWB, p.v_cache + boff, ok, pol);
}
const int jn = j + STAGES;
if (tid < 64 && jn < my_tiles) {
const int pos = k0 + (t0 + jn) * TILE + tid;
int32_t* dst = pt_s + (jn % PT_SLOTS) * 64 + tid;
if (pos < k1) cp_async4(smem_u32(dst), pt_b + (lg >= 0 ? (pos >> lg) : (pos / ps)));
else *dst = 0;
}
cp_async_commit();
};
"""+_SX0+'j = 0; j < STAGES; ++j) {\nif (j < my_tiles) issue(j); else cp_async_commit();\n}\nTL_STAMP(4);\n'+_SP231)+_SY561+r"""__syncthreads();
"""+_SY564+_SP509+'\n'+_SB558+_SY558+r"""__syncthreads();
"""+_SP625+"""for (int j = 0; j < my_tiles; ++j) {
cp_async_wait<STAGES - 2>();
__syncthreads();
if (j == 0) TL_STAMP(6);
if (j >= 1) {
if (j - 1 + STAGES < my_tiles) issue(j - 1 + STAGES); else cp_async_commit();
}
"""+_SY565+_SX405+_SB565+'}\ncp_async_wait<0>();\n'+_SX558+r"""__syncthreads();
"""+_SP607+r"""__syncthreads();
"""+_SX603+r"""__syncthreads();
"""+_SX604+_SB563+'if(p.parallel && G>1)return;\n'+_SX571+'} else __syncthreads();\n'+_SY537+'} else __syncthreads();\n'+_SY617+_SB172+' e += NTHREADS) {\n'+_SX524+r"""__syncthreads();
"""+_SB392+_SB615+_SP393+r"""__syncthreads();
"""+_SP529+(((_SY0+'pipe_init(uint32_t a,int n) {\n')+_SX11+'%1;" :: "r"(a),"r"(n) : "m'+_SY3+'pipe_arrive(uint32_t a) {\n'+_SP143+'[%0];" :: "r"(a) : "m'+_SY3+'pipe_wait(uint32_t a,int phase) {\n#if __CUDA_ARCH__ >= 900')+_SB598+(('#else\nunsigned done;\ndo {\n'+_SX29+'p;'+_SX202+'::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"\n: "=r"(done) : "r"(a),"r"(phase) : "memory");\n} while(!done);\n#endif')+_SY429+('256+PRODUCERS, 2)\npipe_kernel'+_SX7+_SB217+'\n')))+_SX562+'constexpr int KSLOTS = 4 / ROW_HALVES;\n'+_SP602+_SB160+r"""__syncthreads();
"""+_SX160+_SX570+_SB606+_SX295+_SX410+_SY624+'float* wsu = p.ws + ((int64_t)unit * G + grp) * ROWS * (p.parallel==3?34:66);\n'+_SP634+"""if(p.parallel==3) {
float* hb=wsu+(R/ROWS_H)*ROWS_H*34;
const int rr=R%ROWS_H;
if(lane==0){hb[ROWS_H*32+2*rr]=M;hb[ROWS_H*32+2*rr+1]=Ls;}
const float inv=Ls>0.f?1.f/Ls:0.f;
*"""+_SY41+'reinterpret_cast<__half*>(hb)+rr*64+2*lane)=__floats2half2_rn(o0*inv,o1*inv);\n'+_SB564+'}\nTL_STAMP(10);\nif(p.parallel && G>1)return;\n'+_SX601+_SX155+_SX170+' \nstatic_assert(LMAX==1 && !CLUSTER, "small full decode only");\n'+_SB605+'const int C = 1, G = p.G, NC = C * G;\nconst bool pow2_nc=(NC&(NC-1))==0;\nconst int lg_nc=__ffs(NC)-1;\nconst int unit = pow2_nc ? int(blockIdx.x)>>lg_nc : int(blockIdx.x)/NC;\n'+_SY532+'const int b = p.pairs==1 ? unit : unit/p.pairs, pair = unit - b*p.pairs;\nconst int L = 1;\nconst int hkv_base = pair * 2;\nconst int qh_base = hkv_base * 8;\n'+_SP535+'const int k0 = 0 ? max(0, seq - (0 - 1)) : 0;\n'+_SX551+_SY457+_SY454+_SB295+'const uint32_t bars='+_SY129+_SX160+_SX250+_SY161+(('if(j<my_tiles && pos<k1)\n'+_SY266+_SB164)+_SY69+'cp_async_wait<0>();\n')+_SB606+_SB160+_SY69+_SY132+_SX295+_SY149+_SY624+_SB406+_SB563+'if(true && G>1)return;\n'+_SX601+(_SX316+('gather3_kernel'+_SX7+'Params p) { \n'))+_SX562+'constexpr int KSLOTS = 2 / ROW_HALVES;\n'+_SP602+(((_SY319+'pipe_init(bars+(STAGES+tid)*8,128/KSLOTS); }\n')+_SB408+r"""__syncthreads();
"""+_SX408+r"""if(tid>=128) {""")+_SB8+_SX10+(_SB342+'128;\n'))+_SX570+(_SB241+_SB426+r""")addresses(0);
"""+_SY394+_SX574+_SX223+_SB20+r"""" """+_SP437+')pipe_wait(bars+((j+1-STAGES)%STAGES)*8,((j+1-STAGES)/STAGES)&1);\naddresses(j+1);\n'+_SB366+_SB394+r"""}"""+_SX431+_SY74+'DL_LAYER_PDL_WAIT();\n#endif'+_SB8+_SB14+r"""120;");
#endif
""")+_SX616+(('const int rows_per = ROWS / C;\nconstexpr int GROWS = ROWS / 4;\n'+_SP589+'const int i = warp + 4')+_SP302)+_SY561+_SP43+_SY564+_SB558+_SX300+_SY490+_SP295+_SY558+_SY399+_SP625+'for (int j = ks; j < my_tiles; j += KSLOTS) {\n'+_SX391+_SY565+'if constexpr (KSLOTS == 2) {\nsubtile2(j % STAGES, 0, mask, idx0, nkeys);\nsubtile2(j % STAGES, 16, mask, idx0, nkeys);\n}\n'+_SB565+'pipe_arrive(bars+(STAGES+j%STAGES)*8);\n}\n'+_SX558+_SP43+_SP607+_SP43+_SX603+_SP43+_SX604+((_SP159+' i += 4')+_SB300+r"""4]);
""")+_SB564+'TL_STAMP(10);\nif(p.parallel && G>1)return;\n'+_SX571+_SB410+_SY537+_SB410+_SY617+_SB172+' e += 128) {\n'+_SX524+(_SP43+('if (r0 == 0) TL_STAMP(12);\n'+_SP159+' i += 4) {\n'))+_SB615+'finalize_row(R, M, Ls, o0, o1, gate_r[(i - warp) / 4]);\n}\n'+_SP43+_SP529+(("""template <int LMAX, int STAGES>
constexpr int smem_bytes() {
constexpr int ROWS = 16 * LMAX;
constexpr int WROWS = 16 * ((LMAX == 1) ? 1 : 2);
return (STAGES * STAGE_BYTES > 34816 ? STAGES * STAGE_BYTES : 34816) + ROWS * 128 + LMAX * 256 + 2 * 2 * LMAX * 128 + 2 * STAGES * 64 * 4
+ 8 * WROWS * 4 * 2 + 64 + ROWS * 68 * 4;
}
"""+_SB77+'>\nvoid launch(const Params& p, int units, cudaStream_t stream) {\nconstexpr int smem = smem_bytes<LMAX, STAGES>();\nauto kern = attn_kernel<LMAX, STAGES, CLUSTER>'+_SX131+' = false;\nif (!configured) {\n')+_SP9+r""" """+_SY1+' smem));\nif (CLUSTER) '+_SP9+r""" """+_SP24+(""" 1));
configured = true;
}
const int grid = units * p.C * p.G;
if (CLUSTER) {
"""+_SB88+'cfg.gridDim = dim3(grid);\ncfg.blockDim = dim3(NTHREADS);\n'+_SB222+((_SP10+'[3];\n')+_SX495+'attr[0].val.clusterDim.x = p.C;'+_SP308+('\nattr[1'+_SB340+'1'+_SY38+' = '+_SB18+'Spread;\nattr[2].id = ')))+_SP6+r"""
attr[2"""+_SP8+' = 1;\n'+_SB63+'2 + dl_at_pdl;\n'+_SP12+('kern, p));\n} else {\n'+_SB88+('cfg.gridDim = dim3(grid);'+_SX308+' cfg.stream = stream;\n')))+_SX565+((_SB63+'dl_at_pdl;\n')+_SP12+'kern, p));\n}\n}\ntemplate<int STAGES,int PRODUCERS=128> void launch_pipe'+_SP140+(_SB104+'>;\n'))+_SY616+('template<int STAGES,int PRODUCERS=128> void launch_gather3'+_SP140+'gather3_kernel<1,STAGES,false,PRODUCERS>;\n'+_SP46+r"""{"""+_SP9+_SY1+_SX429+r"""128"""+_SB429+_SP6+r"""attr[0"""+_SP8+'=1;\n'+_SY86+'dl_at_pdl;'+_SX31+'ern,p));\n}\n'+_SB101+_SP140+('abfull_'+_SB104+'>;\n'))+_SY616+((("""}
#ifndef ATTN_L1_STAGES
#define ATTN_L1_STAGES 6
#endif
#ifndef ATTN_L8_STAGES
#define ATTN_L8_STAGES 6
#endif"""+_SY345+' {\n#if defined(ATTN_CLUSTER_OK)\n')+_SX88+'int n = -1;\nauto query = [&](auto kern, int smem) {\n')+_SP9+r""" """+_SY1+r""" smem));
"""+_SP9+r""" """+_SP24+r""" 1));"""+_SB43+('(C * 132));'+_SX308+('\n'+_SP10+'[1];\n')))+_SX543+(((_SB63+"""1;
int m = 0;
if (cudaOccupancyMaxActiveClusters(&m, kern, &cfg) != cudaSuccess) { cudaGetLastError(); m = -2; }
n = m;
};
if (L == 1) query(attn_kernel<1, ATTN_L1_STAGES, true>, smem_bytes<1, ATTN_L1_STAGES>());
else TORCH_CHECK(false, "decode only");
return n;
#else
return -1;
#endif
}
int64_t attn_workspace_floats(int64_t units, int64_t G, int64_t L) {
const int64_t rows = 16 * (L == 1 ? 1 : 8);
return units * G * rows * 66;
}
""")+_SP411+_SB578)+_SY18+_SP424)+_SB529+((_SX622+'cudaStream_t stream = ')+_SY4+(""";
p.parallel = use_cluster == -3 ? 3 : use_cluster < 0;
const bool cl = use_cluster > 0;
if (L == 1) {
#if defined(ATTN_CLUSTER_OK)
if (cl) { launch<1, ATTN_L1_STAGES, true>(p, units, stream); return; }
#endif
if(p.window && p.G>8)launch<1, ATTN_L1_STAGES, false>(p, units, stream);
else if(p.window)launch_pipe<4,128>(p, units, stream);
else if(units>8)launch_gather3<4,128>(p, units, stream);
else if(units<=4)launch_abfull<4,256>(p,units,stream);
else launch_pipe<4,256>(p, units, stream);
}
}
namespace verify_m218 {
"""+_SY7+'hadd_pair(uint32_t a,uint32_t b) {\n'))+_SY557+(_SY6+('half_pair_sum(uint32_t a) {\nconst float2 x'+_SP15+'a));return x.x+x.y;\n}\n'))+_SY614+_SY192+'32768'+_SX190+'32768;\n'+_SX540+_SY187+'128 * 4;\n'+_SX609+_SX611+(_SY0+('mma_qk(float (&d)[64'+_SB106))+_SY59+_SP158+_SP7+_SY48+'}, %64, %66, no, 1, 1;\\n"\n'+_SP158+_SP7+_SY48+'}, %65, %67, yes, 1, 1;\\n"\n'+_SB610+': "l"(aa[0]), "l"(aa[1]), "l"(bb[0]), "l"(bb[1]));\n}\n'+_SY0+'mma_qk_rs(float (&d)[64], const uint32_t (&a)[8], const uint64_t (&bb)[2]) {\n'+_SY59+_SP158+_SP7+_SY48+'}, {%64,%65,%66,%67}, %72, no, 1, 1;\\n"\n'+_SP158+_SP7+_SY48+'}, {%68,%69,%70,%71}, %73, yes, 1, 1;\\n"\n'+_SB610+((_SP108+'r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7')+_SB163+'8'+_SB41+'8], int add) {\nasm volatile(\n'+_SX78+'72,0; setp.eq.u32 yes,0,0'+_SB7+'32,%33,%34,%35}, %64, p, 1, 1, %73'+_SB7+'36,%37,%38,%39}, %65, yes, 1, 1, %73'+_SB7+'40,%41,%42,%43}, %66, yes, 1, 1, %73'+_SB7+'44,%45,%46,%47}, %67, yes, 1, 1, %73'+_SB7+'48,%49,%50,%51}, %68, yes, 1, 1, %73'+_SB7+'52,%53,%54,%55}, %69, yes, 1, 1, %73'+_SB7+'56,%57,%58,%59}, %70, yes, 1, 1, %73'+_SB7+'60,%61,%62,%63}, %71, yes, 1, 1, %73;\\n"\n')+_SY47+(_SY37+r""""r"("""+_SP598+(_SB188+'l"(ds[4]), "l"(ds[5]), "l"(ds[6]), "l"(ds[7]), "r"(add), "n"(TRANS));\n'))+_SP632+_SP339+', balanced;\n'+_SB614+(_SP35+(('TL_STRIDE+0'+_SY11+'\nint unit_=blockIdx.x/p.splits, split_=blockIdx.x%p.splits, nsp_=p.splits, sbase_=unit_*p.splits;\nif(p.balanced) {\nint* sc_='+_SX53+"""+MISC_OFF)+4;
if(tid<32) {
const int units=p.units,T=int(gridDim.x),k=int(blockIdx.x),pairs_=p.hkv/2;
int w=0;
if(lane<units) {const int sq=p.seq[lane/pairs_];const int kk=p.window?max(0,sq-p.window+1):0;w=(sq-kk+127)/128+1;}
int tot=w,mx=w;
for(int d=16;d;d>>=1){tot+=""")+_SP1+r"""tot,d);mx=max(mx,"""+_SP1+"""mx,d));}
int lo=max(1,(tot+T-1)/T),hi=T>units?min(mx,(tot+T-units-1)/(T-units)):mx;
hi=max(hi,lo);
while(lo<hi) {
const int mid=(lo+hi)>>1;int q=w?(w+mid-1)/mid:0;
for(int d=16;d;d>>=1)q+="""+_SP1+"""q,d);
if(q<=T)hi=mid;else lo=mid+1;
}
const int n=w?(w+lo-1)/lo:0;
int incl=n;
""")+_SY22+('incl,d);if(lane>=d)incl+=v;}\nif(lane==0)sc_[0]=-1;\n__syncwarp();\nif(lane<units && k>=incl-n && k<incl){sc_[0]=lane;sc_[1]=k-(incl-n);sc_[2]=n;sc_[3]=incl-n;'+_SY29+'unit_=sc_[0];split_=sc_[1];nsp_=sc_[2];sbase_=sc_[3];\nif(unit_<0)return;\n}\nconst int unit=unit_, split=split_, NSP=nsp_, SBASE=sbase_;\n'))+_SP546+(('const int ntiles = (seq-k0+127) / 128'+_SY190+'NSP), t1 = int(int64_t(ntiles)*(split+1)/NSP);\n')+_SX411)+_SB527+(_SX273+('if(tid<'+_SB33+')mb_init(bars+tid*8,(tid<RAW_STAGES || (tid>=2*RAW_STAGES && tid<2*RAW_STAGES+HALF_STAGES))?128:(tid<2*RAW_STAGES?384:256));\nconstexpr bool CBW=false;\nif(CBW && tid>='+_SB33+' && tid<'+_SB33+'+RAW_STAGES)mb_init(bars+tid*8,128);\n'))+_SY618+'for (int i=tid; i<RAW_STAGES*128; i+=512) {\nint j = i / 128, pos = k0 + (t0+j)*128 + (i%128);\n'+_SB545+(('for (int r = tid >> 2; r<128; r+=168) {\nconst int c = tid&3, hp=r>>6, jr=r&63'+_SY201)+_SY410+('const uint4 qr[2]={*'+_SX1+r"""in),*"""+_SX1+r"""in+8)};
"""))+_SB612+'if(split==0 && tid<64) {\nconst int r=tid>>2,c=tid&3,j=r>>1,hp=r&1;\n'+_SY303+_SB613+(_SB512+('*'+_SX20+'ns+1024+(hp*8+j)*64+c*16+2*d)=vf;\n'))+_SP549+_SY544+(r"""__syncthreads();
"""+_SY16+r"""__syncthreads();
"""+_SP35+_SB445+_SX10+r"""40"""+_SP432+('128;\nauto gather=[&](auto ps1) {\n#pragma unroll\n'+_SY43+(_SY492+'const bool valid=j'))+_SB244+r"""128+key];
"""+_SY411+_SX93+_SX445+r"""32768+(c>>2)*8192"""+_SY248+((_SP50+"""32768+16384+key*128+c*16),vc+off,valid,0);
}
};
if(p.page==1 && j<past_tiles && kb+127<seq) {
const int key0=tid>>3,c=tid&7;
const uint32_t kd=smem_u32(sm+slot*32768+(c>>2)*8192+key0*64+((c&3)^((key0>>1)&3))*16);
const uint32_t vd=smem_u32(sm+slot*32768+16384+key0*128+c*16);
const int* ix=indices+(j%(2*RAW_STAGES))*128+key0;
const uint8_t* kbp=kc+pair*128+c*16; const uint8_t* vbp=vc+pair*128+c*16;
const uint32_t rs=uint32_t(p.hkv*64);
#pragma unroll
""")+_SY43+_SX315)+_SP13+_SB442+_SP13+_SP443+('}\n} else '+_SY519+(_SB196+'128 && next'+_SY127+'pos=k0+(t0+next)*128+'+_SY119+'(2*RAW_STAGES))*128+tid;\n')))+_SX546+(_SB20+r"""" """+_SX421+(r"""#pragma unroll 1
"""+_SY43))+_SX536+((r"""*"""+_SP2+('sm+(j%RAW_STAGES)*32768+hp*8192'+_SB78+'\n'))+_SX225+_SX360)+_SX538+(('if(CBW && count){raw_ready(0);mb_arrive(bars+('+_SB33+')*8);}\n')+_SY360+'raw_ready(j);TILE_STAMP(j,6);\nuint8_t* half=sm+RAW_BYTES+(j%HALF_STAGES)*32768;\nif(j'+_SY127+"""key0=(tid-128)>>3,c=(tid-128)&7,hp=c>>2,cc=c&3;
const uint32_t src0=smem_u32(sm+(j%RAW_STAGES)*32768+16384+key0*128+c*16);
uint8_t* d0=half+((hp*128+key0)*64+(((cc*2)^(key0&7))*8))*2;
uint8_t* d1=half+((hp*128+key0)*64+(((cc*2+1)^(key0&7))*8))*2;
#pragma unroll 2
"""+_SY43+'const uint4 raw=attn_m218::lds128(src0+it*2048);\n')+_SP545+((r"""*"""+_SP2+'d0+it*2048)=make_uint4(f[0],f[1],f[2],f[3]);\n*'+_SP2+'d1+it*2048)=make_uint4(f[4],f[5],f[6],f[7]);\n}\n} else {\n#pragma unroll 1\n')+_SY43+'const int e=(tid-128)+128*it,key=e>>3,c=e&7,hp=c>>2,cc=c&3;\n')+_SY293+_SP194+'half)+(hp*128+key)*64;\n'+_SB538+(_SX225+_SB377+('if(CBW && j+1<count){raw_ready(j+1);mb_arrive(bars+('+_SB33+'+(j+1)%RAW_STAGES)*8);}\n}\n'))+_SP527+((('float s[64],o[32];\nuint32_t pp[8][4] = {};\n'+_SP0+'z=0;z<64;++z)s[z]=0;\n')+_SX582+'const uint8_t* qb=qs+hp*4096')+_SX594+((('64],int j,int slot_) {\n'+_SY316)+_SX364+r"""for(int st=0;st<2""")+_SB31+_SB437+_SB29+_SX115+'RAW_BYTES+hslot_*32768+hp*16384);'+_SB29+r"""uint64_t ds[8];
"""+_SP0+r"""st=0;st<8"""+_SB144+r"""8;++st) {
}
"""+_SP0+r"""st=0;st<8"""+_SB31+_SP145+r"""8;++st) {
}"""+_SB29+('};\nauto softmax'+_SX218+'2& alpha) {\nTILE_STAMP(j,6);\n')))+_SP618+('float xls[4];\nfloat xhs[4];\n'+_SB223+(('if(n<4) {xls[n]=fmaxf(s[4*n],s[4*n+1]);xhs[n]=fmaxf(s[4*n+2],s[4*n+3]);}\nelse '+_SB350+'\n')+_SB508+'}\n'+_SB309+_SP310+_SB205+'\nfloat al=1.f,ah=1.f;\n'+_SY305+'if(changed) {\n'))+_SP293+'const float nl=xl>ml?xl:ml,nh=xh>mh?xh:mh;\n'+_SB376+'const float offl=ml==-INFINITY?0.f:ml-0.f,offh=mh==-INFINITY?0.f:mh-0.f;\nfloat sls[4],shs[4];\n'+_SB525+_SY315+_SX313+_SX294+'const float sl=(sls[0]+sls[1])+(sls[2]+sls[3]);\nconst float sh=(shs[0]+shs[1])+(shs[2]+shs[3]);\nll=ll*al+sl;lh=lh*ah+sh;\n'+_SX123+'TILE_STAMP(j,7);\n};\nauto spec_exps'+_SX218+'& sl,float& sh) {\n'+_SP618+'const float offl=ml-0.f,offh=mh-0.f;\n'+_SB525+_SX294+(('};\nauto scalar_scores=[&](float (&s)[64],int j) {\nconst int kb=k0+(t0+j)*128;\n'+_SB173+'const int r0=w*16+g;\nconst uint8_t* qlo=qs+hp*4096+r0*64;\nconst uint8_t* qhi=qlo+8*64;\nconst int sw=(r0>>1)&3;\n')+_SP0+('i=0;i<32;++i) {\n'+_SY322+('const uint8_t* kr=nullptr;\nif(own) {if(key<8)kr='+_SX5+'8_t*>(ns)+(hp*8+key)*64;}\nelse if(pos<seq) {\nconst int ent=pt[int64_t('+_SX186+';\nconst int64_t row=p.'+_SY214+'.page+(p.lg_page>=0 ? pos&(p.page-1) : pos%p.page);\nkr=kc+row*int64_t(p.hkv*64)+pair*128+hp*64;\n')))+_SY609+'auto redo_tile'+_SX218+'2& alpha) {\nconst float sc=p.qscale*p.smscale*attn_m218::LOG2E*ks,inv=1.f/sc;\nconst float ol=ml-0.f,oh=mh-0.f;\n'+_SP530+'if(__any_sync(0xffffffff,!fin))scalar_scores(s,j);\nsoftmax(s,j,alpha'+_SY205+'64]) {\n'+_SY534+'}\n};\nauto pack_sum=[&](float (&s)[64],float& sl,float& sh) {\nuint32_t sls[4],shs[4];\n'+_SY534+"""const uint32_t l=hadd_pair(pp[st][0],pp[st][2]),h=hadd_pair(pp[st][1],pp[st][3]);
if(st<4){sls[st]=l;shs[st]=h;}
else{sls[st-4]=hadd_pair(sls[st-4],l);shs[st-4]=hadd_pair(shs[st-4],h);}
}
sl=half_pair_sum(hadd_pair(hadd_pair(sls[0],sls[1]),hadd_pair(sls[2],sls[3])));
sh=half_pair_sum(hadd_pair(hadd_pair(shs[0],shs[1]),hadd_pair(shs[2],shs[3])));
};
auto rescale=[&](float2 alpha) {
"""+_SP550+(_SB359+(('int rs_=0,rp_=0,hs_=0,hq_=0;\nauto ready_=[&](){ mb_wait(CBW ? bars+('+_SB33+'+rs_)*8 : bars+rs_*8, rp_); };\nif(count) {\nready_();score(s,0,0);\n')+_SY312+('\nfloat2 alpha;softmax(s,0,alpha);pack_p(s);\nrs_=1%RAW_STAGES;rp_=(1/RAW_STAGES)&1;\n}\n'+_SP67+' {\nTILE_STAMP(j,0);ready_();TILE_STAMP(j,1);\nif(!CBW)mb_wait(bars+(2*RAW_STAGES+hs_)*8,hq_);\n'))+_SP392+'float sl,sh;spec_exps(s,j,sl,sh);\nwait<0>();\n'+_SB520+"""
pack_sum(s,sl,sh);
float2 alpha=make_float2(1.f,1.f);
const bool redo=__any_sync(0xffffffff,!(sl<=65504.f && sh<=65504.f));
if(redo){redo_tile(s,j,alpha);pack_p(s);rescale(alpha);}
else {ll+=sl;lh+=sh;}
"""+_SP582+r"""}
"""+_SY88)+_SY292+(('float* part=ws+(int64_t(SBASE)+split)*128*36;\nif(t==0){part[rlo*36]=ml;part[rlo*36+1]=ll;part[rhi*36]=mh;part[rhi*36+1]=lh;}\n'+_SY87+(r"""*"""+_SY8+_SB19+'part+rlo*36+4)+8*n+2*t)='+_SP3+r"""o[4*n],o[4*n+1]);
*"""+_SY8+_SB19+'part+rhi*36+4)+8*n+2*t)='+_SP3+'o[4*n+2],o[4*n+3]);\n}\n__threadfence();\n'))+_SX10+(('128;");\n'+_SY64+'128))p.tl[int64_t(blockIdx.x)*TL_STRIDE+5'+_SY11+'\n')+_SB6)+_SP35+(('TL_STRIDE+6'+_SY11+'\nif(tid==0) {\nunsigned old;\n')+_SX310+"""" : "=r"(old) : "l"(p.ctr+unit) : "memory");
misc[0]=p.coop || (old==unsigned(NSP-1));
if(p.coop) {
unsigned ready;
do {
""")+_SX246+'" : "=r"(ready) : "l"(p.ctr+unit) : "memory");\nif(ready!=unsigned(NSP))__nanosleep(32);\n} while(ready!=unsigned(NSP));\n'+_SY29+r"""if(misc[0]) {
"""+_SP35+((('TL_STRIDE+7'+_SY11+"""
const float* base=ws+int64_t(SBASE)*128*36;
constexpr int REDUCE_BYTES=RAW_BYTES+HALF_BYTES;
const int owned=p.coop?max(0,(128+NSP-1-split)/NSP):128;
const int chunk=max(1,min(64,REDUCE_BYTES/(NSP*36*4)));
__nv_bfloat16* stage=""")+_SB19+'sm);\nfor(int r0=0;r0<owned;r0+=chunk) {\nconst int nr=min(chunk,owned-r0);\nfloat* weights='+_SY9+("""sm+Q_OFF);
float* lparts=weights+nr*NSP;
float* dens=lparts+nr*NSP;
for(int e=tid;e<nr*NSP*9;e+=512) {
const int c=e%9,sp=(e/9)%NSP,r=e/(9*NSP);
const int R=p.coop?split+NSP*(r0+r):r0+r;
const float* src=base+(int64_t(sp)*128+R)*36;
if(c==0) {
"""+_SP81+'weights+r*NSP+sp),src);\n'+_SP81+'lparts+r*NSP+sp),src+1);\n} else attn_m218::cp_async16(smem_u32(stage+(sp*nr+r)*72+8*c),src+4*c,true,0);\n}\n'+_SX116+'attn_m218::cp_async_wait<0>();__syncthreads();\nfor(int r=tid/32;r<nr;r+=16) {\nfloat ms[4],ls[4],mx=-INFINITY;\n'))+_SY383+'ms[i]=sp<NSP?weights[r*NSP+sp]:-INFINITY;\nls[i]=sp<NSP?lparts[r*NSP+sp]:0.f;\nmx=fmaxf(mx,ms[i]);\n}\n'))+_SY554+r"""float den=0;
"""+_SY383+'const float sc=ex2(ms[i]-mx);\nden+=ls[i]*sc;\nif(sp<NSP)weights[r*NSP+sp]=sc;\n}\n'+_SP556+(((('if((tid&31)==0)dens[r]=den;\n'+_SB6+"""auto reduce_rows=[&](auto tag) {
constexpr int LANES=decltype(tag)::value;
constexpr int D=64/LANES;
for(int rr=tid/LANES;rr<nr;rr+=512/LANES) {
const int c=tid&(LANES-1),r=p.coop?split+NSP*(r0+rr):r0+rr;
constexpr int BATCH=LANES==32?8:4;
float acc[D]={0};
const float den=dens[rr];
for(int sp0=0;sp0<NSP;sp0+=BATCH) {
float sc[BATCH],val[BATCH][D];
""")+_SP0+'i=0;i<BATCH;++i) {\nconst int sp=sp0+i;\nsc[i]=sp<NSP?weights[rr*NSP+sp]:0.f;\n')+_SY225+('float2 f=make_float2(0.f,0.f);\nif(sp<NSP)f='+_SP4+r"""*"""))+_SX3+('stage+(sp*nr+rr)*72+8+c*D+d));\nval[i][d]=f.x;val[i][d+1]=f.y;\n}\n}\n'+_SP0+r"""i=0;i<BATCH;++i) {
"""+_SP0+'d=0;d<D;++d)acc[d]+=val[i][d]*sc[i];\n}\n}\nfloat ss=0;\n'+_SP0+'d=0;d<D;++d){acc[d]*=vs/den;ss+=acc[d]*acc[d];}\nconst unsigned mask=__activemask();\n'+_SP0+('off=LANES/2;off;off>>=1)ss+=__shfl_xor_sync(mask,ss,off);\n'+_SY72)))+_SB294+((('const __nv_bfloat16* gate=qkv+tok*p.stride+(p.hq+2*p.hkv)*64+h*64+c*D;\nuint32_t gb[D/2];\n'+_SP0+'d=0;d<D/2;++d)gb[d]=*'+_SX5+'32_t*>(gate+2*d);\n'+_SP0+'d=0;d<D/2;++d)asm volatile("" : "+r"(gb[d]) :: "memory");\n')+_SY225+'const __nv_bfloat162 g=*')+_SX3+(('gb+d/2);\nconst float x=acc[d]'+_SP121)+_SB1+'g.x));\nconst float y=acc[d+1]'+_SP121+_SB1+r"""g.y));
*"""+_SY8+'out+tok*p.hq*64+h*64+c*D+d)='+_SP3+("""x,y);
}
}
};
if(NSP>=16)reduce_rows(std::integral_constant<int,32>{});
else reduce_rows(std::integral_constant<int,8>{});
"""+_SX49))+_SP35+((('TL_STRIDE+8'+_SY11+"""
__threadfence();__syncthreads();
if(tid==0) {
if(p.coop) {
unsigned done;
""")+_SX310+'" : "=r"(done) : "l"(p.ctr+p.units+unit) : "memory");\nif(done==unsigned(NSP-1)) {atomicExch(p.ctr+unit,0u);atomicExch(p.ctr+p.units+unit,0u);}\n} else atomicExch(p.ctr+unit,0u);\n')+_SP585+'#undef TILE_STAMP\n}\nvoid verify')+_SP27+r"""
""")+_SP292+('verify_m218::Params p{};\n'+_SX144+_SX435+_SY240+r"""p.out="""+_SX17+_SP422+'const bool bal_=splits<0;if(bal_)splits=-splits;\n'+_SP515+'p.balanced=bal_;\n'+_SP246+_SY434+_SP46+' {\n'+_SB2+'verify_m218::kernel,'+_SY1+('verify_m218::SMEM_BYTES));\nconfigured=true;\n'+_SP173))+_SX292+((_SB16+('active,verify_m218::kernel,512,verify_m218::SMEM_BYTES));\nif(p.balanced && (p.units>32 || active*sm_count<p.units))p.balanced=0;\nconst int grid=p.balanced ? std::min(int(active*sm_count),int(p.units*(splits+1))) : int(p.units*splits);\np.coop=coop_ok && splits>1 && grid<=active*sm_count;\n'+_SY171+(_SY103+'CooperativeKernel('+_SY104+'_m218::kernel),dim3(grid),dim3(512),args,verify_m218::SMEM_BYTES,'))+_SY4+r"""));
} else {
"""+_SX44+_SX444)+_SB301+('verify_m218::kernel,p));}\n'+_SP132+('namespace verify64_m218 {\n'+_SB321)))+_SP565+(_SX396+(_SY192+'16384'+_SX190+'16384;\n'))+_SX540+(((_SY187+'64 * 4;\nconstexpr int P_OFF = (MISC_OFF + 64 + 1023) / 1024 * 1024;\nconstexpr int SMEM_BYTES = P_OFF;\n')+_SY0+('ready_wait(int slot,int hp) {'+_SX50+'%0, 256;" :: "r"((hp?9:1) + slot) : "m'))+_SY3+'ready_arrive(int slot) {'+_SX247+'1 + slot) : "memory");'+_SX247+r"""9 + slot) : "m"""+_SY3+_SB339+' 256;" ::: "memory");\nelse if(!first)'+_SB12+'2, 256;" ::: "m'+_SY3+'scheduler_after(int hp) {'+_SX247+r"""hp?12:8) : "m"""+_SY3+'empty_wait(int slot) {'+_SX50+'%0, 384;" :: "r"(4 + slot) : "m'+_SY3+'empty_arrive(int slot) {\n'+_SP53+'%0, 384;" :: "r"(4 + slot) : "m'+_SY3+'producers_sync() {'+_SX50+'7, 128;" ::: "memory");\n}'+_SB8+_SP418+(_SY0+('mma_qk(float (&d)[32'+_SB106)))+_SY59+_SP32+_SP7+'}, %32, %34, no, 1, 1;\\n"\n'+_SP32+_SP7+'}, %33, %35, yes, 1, 1;\\n"\n'+_SY47+': "l"(aa[0]), "l"(aa[1'+_SB163+'4'+_SB41+'4], int add) {\nasm volatile(\n"{ .reg .pred p, yes; setp.ne.b32 p, %52, 0; setp.eq.u32 yes, 0, 0'+_SB7+'32,%33,%34,%35}, %48, p, 1, 1, %53'+_SB7+'36,%37,%38,%39}, %49, yes, 1, 1, %53'+_SB7+'40,%41,%42,%43}, %50, yes, 1, 1, %53'+_SB7+'44,%45,%46,%47}, %51, yes, 1, 1, %53;\\n"\n'+_SY47+(_SY37+(_SB188+'r"(add), "n"(TRANS));\n'))+_SP569+_SB614+(_SP35+('12+0'+_SY11+'\nconst int unit = blockIdx.x / p.splits, split = blockIdx.x % p.splits;\n'))+_SP546+(('const int ntiles = (seq-k0+63) / 64'+_SY190+'p.splits), t1 = int(int64_t(ntiles)*(split+1)/p.splits);\n')+_SX411+'const int HN = split == 0 ? 1 : 0;\n')+_SB527+((('const uint32_t startup=smem_u32(sm+MISC_OFF);\nif(tid==0){verify_m218::mb_init(startup,128);verify_m218::mb_init(startup+8,128); '+_SB6+('if(tid<128) {\nfor(int i=tid;i<(RAW_STAGES+HN)*64;i+=128) {\nconst int j=(i>>6)-HN,pos=k0+(t0+j)*64+(i&63);\nindices[i]=(j>=0 && '+_SY346+"""+(p.lg_page>=0?pos>>p.lg_page:pos/p.page)] : 0;
}
producers_sync();
}
auto issue=[&](int j) {
const int slot=j%RAW_STAGES, kb=k0+(t0+j-HN)*64;
"""))+_SP0+('it=0;it<4;++it) {\n'+_SY492+'const bool valid=j>=HN && j-HN'))+_SB244+'64+key];\nconst int64_t row=valid ? int64_t(ent)*p.page+(p.lg_page>=0 ? pos&(p.page-1) : pos%p.page) : 0;\n'+_SX93+_SX445+r"""16384+(c>>2)*4096"""+_SY248+(_SP50+'16384+8192+key*128+c*16),vc+off,valid,0);\n}\n'+_SB196+'64 && next-HN'+_SY127+'pos=k0+(t0+next-HN)*64+'+_SY119+'(2*RAW_STAGES))*64+tid;\n'))+_SX546+((((_SX116+"""
};
if(tid>=128 && tid<256) {
if(p.theta) {
for(int i=tid-128;i<256;i+=128) {
float sn,cs;
sincosf(float(seq+(i>>5))*p.inv[i&31],&sn,&cs);
""")+_SB95+("""
}
}
verify_m218::mb_arrive(startup);
}
if(tid>=256) {
for (int r = (tid-256) >> 1; r<128; r+=128) {
const int c = tid&1, hp=r>>6, jr=r&63"""+_SY201+'const __nv_bfloat16* in=qkv+(int64_t(b)*8+j)*p.stride+h*64+c*32;\nconst uint4 qr[4]={*'))+_SX1+r"""in),*"""+_SX1+r"""in+8),*"""+_SX1+r"""in+16),*"""+_SX1+'in+24)};\nverify_m218::mb_wait(startup,0);\nconst __nv_bfloat16* q')+_SX18+'qr);\nfloat x[32], ss=0;\n'+_SP0+r"""d=0; d<32"""+_SY430+r"""
"""+_SX143+('for(int d=0;d<32;++d) x[d]*=norm;\nif(p.theta) {\n'+_SP0+"""d=0;d<16;++d) {
const float2 cs=angles[j*32+c*16+d]; const float e=x[2*d], o=x[2*d+1];
x[2*d]=e*cs.x-o*cs.y; x[2*d+1]=e*cs.y+o*cs.x;
}
}
uint16_t q8[16];
"""+_SP0+r"""d=0;d<16;++d) {
"""))+_SP566+'q8[d]=cvt_f32x2_e4m3(q0,q1);\n}\nconst uint32_t* qw='+_SX5+'32_t*>(q8);\n'+_SB535+(_SX137+(_SB12+'3,256;" ::: "memory");\nif(VERIFY_TIMELINE && tid==256)'+_SP19+'+1'+_SY11+'\n}\nif(split==0 && tid>=128 && tid<192) {\nconst int r=(tid-128)>>2,c=tid&3,j=r>>1,hp=r&1;\n'))+_SY303+r"""uint32_t vf16[8];
"""+_SB613+r"""vf16[d]=vf;
"""+_SP549+r"""*"""+_SP2+_SP26+'ns)+(hp*8+j)*64+c*16)=make_uint4(kw[0],kw[1],kw[2],kw[3]);\n*'+_SP2+'ns+1024+(hp*8+j)*64+c*16)=make_uint4(vf16[0],vf16[1],vf16[2],vf16[3]);\n*'+_SP2+'ns+1024+(hp*8+j)*64+c*16+8)=make_uint4(vf16[4],vf16[5],vf16[6],vf16[7]);\n'+_SY544+(('if(tid>=128 && tid<256 && split==0) {\nverify_m218::mb_arrive(startup+8);\n'+_SP43+'const int tw=tid-128;\n'+_SY224+'const int e=tw+128*it,key=e>>3,c=e&7,hp=c>>2,cc=c&3;\n')+_SX92+((_SY464+'*')+_SP2+('sm+hp*4096'+_SB78+'\n')))+_SY293+_SP194+'sm+RAW_BYTES)+(hp*64+key)*64;\n'+_SB538+(_SY16+'ready_arrive(0);\n}\nif(tid<128) {\n'+_SX10+(r"""40;");
"""+_SP0+('j=0;j<RAW_STAGES;++j) {\nif(j>=HN && j-HN<past_tiles)issue(j);else '+_SX116+'\n}\n'))+_SP35+(('12+2'+_SY11+"""
for(int j=0;j<count;++j) {
if(j>=HALF_STAGES)empty_wait(j%HALF_STAGES);
if(j>=HN) {
attn_m218::cp_async_wait<RAW_STAGES-1>();
producers_sync();
}
"""+_SY64+'0 && j==0))'+_SP19+'+9'+_SY11+'\nif(false) {\nverify_m218::mb_wait(startup+8,0);\n')+_SY224))+_SX536+((r"""*"""+_SP2+('sm+(j%RAW_STAGES)*16384+hp*4096'+_SB78+'\n}\n'))+_SX225+'if(j>=HN)ready_arrive(j%HALF_STAGES);\nuint8_t* half=sm+RAW_BYTES+(j%HALF_STAGES)*16384;\nif(j>=HN) {\n')+_SY568+_SP342+'6384+8192+key*128+c*16));\n'+_SP545+_SX532+r"""} else if(false) {
"""+_SY568+_SY293+_SX532+(r"""}
"""+_SY16+(_SY64+'0 && j==0))'+_SP19+'+10'+_SY11+_SX50+'0,384;" ::: "memory");\nproducers_sync();\nif(j+RAW_STAGES-HN<past_tiles)issue(j+RAW_STAGES);else '+_SX116+'\n}\nattn_m218::cp_async_wait<0>();\n'))+_SX538+_SP527+'float s[32],o[32];\nuint32_t pp[4][4] = {};\n'+_SY546+_SY209+'(j%RAW_STAGES)*16384+hp*4096);\n'+_SP616+((_SX115+'RAW_BYTES+(j%HALF_STAGES)*16384+hp*8192);\n')+_SP133+(r"""uint64_t ds[4];
"""+_SP0+'st=0;st<4;++st)ds[st]=desc(vb)+uint64_t(128*st);\n'))+_SX545+'for(int st=0;st<4'+_SB31+'4_rs<1>(o,pp,ds,1);\ncommit();\n'+_SX545+_SP536+'const bool own=j<HN;\nconst int kb=k0+(t0+j-HN)*64;\n'+_SP605+_SB135+_SY294+'if(count) {\nready_wait(0,hp);scheduler_before(hp,true);\n'+_SY64+'256))'+_SP19+'+3'+_SY11+'\nscore(s,0);scheduler_after(hp);wait<0>();\n'+_SB547+'float2 first_alpha;softmax(0,first_alpha);pack_p();\n}\n'+_SP67+""" {
ready_wait(j%HALF_STAGES,hp);scheduler_before(hp,false);
score(s,j);
pv(j-1);scheduler_after(hp);
wait<1>();
"""+_SB547+'float2 alpha;\nsoftmax(j,alpha);\nwait<0>();empty_arrive((j-1)%HALF_STAGES);pack_p();\n'+_SP550+_SX542+((_SY64+'256))'+_SP19+'+4'+_SY11+'\n')+_SY88+'if(count){scheduler_before(hp,false);pv(count-1);scheduler_after(hp);}\nwait<0>();\nif(count)empty_arrive((count-1)%HALF_STAGES);\n')+_SY292+(((_SX348+'4;\n')+_SX232+'if(tid==256)DL_PDL_TRIGGER_ONLY();\n'+_SB411+'const float il_=ll>0.f?1.f/ll:0.f,ih_=lh>0.f?1.f/lh:0.f;\n'+_SY87+('*'+_SY41+'stg+rlo'+_SB111+']*il_,o[4*n+1]*il_);\n*'+_SY41+'stg+rhi'+_SB111+'+2]*ih_,o[4*n+3]*ih_);\n}\n'))+_SY16+_SB12+'3,256;" ::: "memory");\nif(tid==256'+_SB431+'), "r"(smem_u32(stg)), "n"(128*34*4'+_SB243+_SB306+'}\n'+_SX10+(('128;");\n'+_SY64+'256))'+_SP19+'+5'+_SY11+'\n}\nreturn;\n')+_SP360+r"""}
void verify64""")+_SP27+r"""
""")+_SP292+'verify64_m218::Params p{};\n'+_SP612+((_SP46+(' {\n'+_SB2+'verify64_m218::kernel,'))+_SY24+(',verify64_m218::SMEM_BYTES));\nconfigured=true;\n'+_SP173+'const int grid=p.units*splits;\n'))+_SX292+((_SB16+('active,verify64_m218::kernel,512,verify64_m218::SMEM_BYTES));\np.coop=0;\n'+_SY171+(_SY103+'CooperativeKernel('+_SY104+'64_m218::kernel),dim3(grid),dim3(512),args,verify64_m218::SMEM_BYTES,'))+_SY4+r"""));
} else {
"""+_SX44+_SX444+r"""64""")+_SB301+('verify64_m218::kernel,p));}\n'+_SP132+'namespace verify_small_m218 {\n'))+_SY614+((_SY192+'12288'+_SX190+'12288;\n')+_SY288+(_SX204+'4096;'+_SP199+'2048;'+_SY196+'048;\n'+_SY187+'96 * 4;\n'))+_SX609+_SY7+'vs_hadd2(uint32_t a,uint32_t b) {\n'+_SY557+_SX611+(_SY0+('mma_qk(float (&d)[48'+_SB106))+_SY59+(_SX158+_SP7+((_SB105+'%48, %50, no, 1, 1;\\n"\n')+_SX158)+_SP7+_SB105+'%49, %51, yes, 1, 1;\\n"\n"}'+_SX60+_SP163+(_SB383+(_SY0+'mma_qk_rs(float (&d)[48],const uint32_t (&a)[8],const uint64_t (&bb)[2]) {\n')))+_SY59+(_SX158+_SP7+((_SB105+'{%48,%49,%50,%51}, %56, no, 1, 1;\\n"\n')+_SX158)+_SP7+_SB105+'{%52,%53,%54,%55}, %57, yes, 1, 1;\\n"\n"}'+_SX60+_SP163+' '+_SP108+'r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7'+_SB163+'6'+_SB41+'6], int add) {\nasm volatile(\n'+_SX78+'62,0; setp.eq.u32 yes,0,0'+_SB7+'32,%33,%34,%35}, %56, p, 1, 1, %63'+_SB7+'36,%37,%38,%39}, %57, yes, 1, 1, %63'+_SB7+'40,%41,%42,%43}, %58, yes, 1, 1, %63'+_SB7+'44,%45,%46,%47}, %59, yes, 1, 1, %63'+_SB7+'48,%49,%50,%51}, %60, yes, 1, 1, %63'+_SB7+'52,%53,%54,%55}, %61, yes, 1, 1, %63;\\n"\n')+_SY47+(_SY37+((_SB349+'][3]), "r"(a[5][0]), "r"(a[5][1]), "r"(a[5][2]), "r"(a[5')+_SY247+', "l"(ds[5]), "r"(add), "n"(TRANS));\n'))+_SP569+(_SP380+(_SP5+'384,2) void kernel'+_SX7+'Params p) { DL_PDL_ENTRY();\n'))+_SB569+_SB522+'const int unit = partition / p.splits, split = partition % p.splits;\n'+_SY409+r"""uint4 early_q[2];
"""+_SY620+_SP555+'const int k0 = p.window ? max(0, seq-p.window+1) : 0;\nconst int ntiles = (seq-k0+95) / 96'+_SY190+"""p.splits);
const int t1 = int(int64_t(ntiles)*(split+1)/p.splits);
if(!p.window)for(int i=tid;i<RAW_STAGES*96;i+=384) {
const int pos=(t0+i/96)*96+i%96;
const int page=p.lg_page>=0?pos>>p.lg_page:pos/p.page;
int ent=0;
if(page<p.max_pages)"""+_SY15+'b32 %0,[%1];" : "=r"(ent) : "l"(pt+int64_t(b)*p.max_pages+page) : "memory");\n'+_SX53+'+IDX_OFF)[i]=ent;\n}\n'+_SP614+_SY618+'if(p.window)for (int i=tid; i<RAW_STAGES*96; i+=384) {\n'+_SX458+_SB545+r"""if(tid>=128) {
"""+_SY562+_SB612+_SB399+_SY303+_SP562+r"""if(p.theta) {
"""+_SY223+_SP606+(_SY411+(_SX93+'pair*128+head*64+c*16;\n'))+_SY538+_SY519+_SB544+_SB409+_SP626+_SX407+_SB625+_SB457+'\n'+_SB569+"""const int page_size = STATIC_FULL ? 1 : p.page;
const int page_log = STATIC_FULL ? 0 : p.lg_page;
const int window_length = STATIC_FULL ? 0 : p.window;
const float rope_theta = STATIC_FULL ? 0.f : p.theta;
const int query_heads = STATIC_FULL ? 16 : p.hq;
const int kv_heads = STATIC_FULL ? 2 : p.hkv;
"""+_SB522+"""const int split_log = __ffs(p.splits) - 1;
const int unit = STATIC_FULL ? partition >> split_log : partition / p.splits;
const int split = STATIC_FULL ? partition & (p.splits - 1) : partition % p.splits;
const int pairs = kv_heads / 2;
const int b = STATIC_FULL ? unit : unit / pairs;
const int pair = STATIC_FULL ? 0 : unit % pairs;
auto split_point = [&](int tiles, int s) {
return STATIC_FULL ? int((int64_t(tiles) * s) >> split_log)
: int(int64_t(tiles) * s / p.splits);
};
uint4 early_q[2];
#if !defined(ATTN_LAYER_PDL)
"""+_SY620+'#endif\nstatic_assert(STATIC_FULL && RAW_STAGES*96 <= 384,\n"Entry bundle requires the guarded full path and one index per thread.");\n'+_SP555+_SX629+_SP614+(_SX245+(r"""
"""+_SY364+_SB407+'if (rope_theta && tid < 256) {\n'+_SB364+_SP631+_SX458+_SY629+_SB6+'if(tid>=128) {\n'+_SY74+'DL_LAYER_PDL_WAIT();\n{'+_SP306+_SP365+r"""#endif
"""))+_SY562+(_SB593+(r"""rope_theta) {
"""+_SY578))+_SP566+((_SB379+_SB399+_SY396+'const __nv_bfloat16* ki=qkv+tok*p.stride+query_heads*64+h*64+c*16;\nconst __nv_bfloat16* vi=qkv+tok*p.stride+(query_heads+kv_heads')+_SY593+'kv_heads*64)+h*64+c*16;\nuint16_t k8s[8],v8s[8];\n')+_SP562+r"""if(rope_theta) {
"""+_SY223+_SP606+'const int64_t row=valid ? (decltype(ps1)::value ? int64_t(ent) : int64_t(ent)*page_size+(page_log>=0 ? pos&(page_size-1) : pos%page_size)) : 0;\nconst int64_t off=row*int64_t(kv_heads*64)+pair*128+head*64+c*16;\n'+_SY538+'if(page_size==1)gather(std::true_type{});else gather(std::false_type{});\n'+_SB544+'if(pos<seq) '+_SP81+'dst),pt+int64_t(b)*p.max_pages+(page_log>=0 ? pos>>page_log : pos/page_size));\n'+_SP626+'const int lo=window_length?max(0,pl-window_length+1):0, hi=window_length?max(0,ph-window_length+1):0;\n'+_SB625+'}\nvoid verify_small'+_SP27+'\n'+_SP292+'verify_small_m218::Params p{};\n'+_SP612+(('const bool use_static = window==0 && page==1 && theta==0.0 && hq==16 && hkv==2\n&& splits>0 && (splits & (splits-1))==0;\n'+_SX463)+_SY1+(_SY308+_SP173+'const int grid=p.units*splits*2;\n'))+_SX292+((_SB16+(_SP264+'p.coop=0;\n'+_SY171+(_SY103+'CooperativeKernel(reinterpret_cast<void*>(selected_kernel),dim3(grid),dim3(384),args,verify_small_m218::SMEM_BYTES,'))+_SY4+r"""));
} else {
"""+_SX44+'grid);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=verify_small')+_SB301+(('selected_kernel,p));}\n'+_SP132+('namespace awtrans_m218 {\n'+_SY7+'addr(const void* p){return (uint32_t)'+_SY39+';}\n'+_SB0+'uint64_t tick(){uint64_t x;'+_SB27+'":"=l"(x));return x;}\n'+_SY0+'cp16(void* d,const void* s){'))+_SP13+'[%1],16;"::"r"(addr(d)),"l"(s):"memory");}\n'+_SY6+'ex2(float x){float r;asm("ex2.approx.ftz'+_SP192+_SY7+'prmt(uint32_t a,uint32_t b,int c){uint32_t r;asm("prmt.b32 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}\n'+_SY7+'pack(float a,float b){__half2 h=__floats2half2_rn(a,b);return *'+_SX20+'&h);}\n'+_SY0+'mma(float* c,const uint32_t* a,uint32_t b0,uint32_t b1){\nasm volatile'+_SB55+'f16.f16'+_SX344+'"\n:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"('+_SP245+(r"""}
"""+_SB0+'uint64_t desc8(const void* p){return uint64_t(addr(p)>>4)|(uint64_t(1)<<16)|(uint64_t(32)<<32)|(uint64_t(2)<<62);}\n'+_SY0+('fence(){'+_SY110+':::"m'))+_SX45+'commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"m'+_SX45+'wait(){'+_SX62+'0;":::"m'+_SX45+'pv(float* d,const uint32_t (&a)[4][4],uint64_t b){\n'+_SY234+_SP71+_SP115+'4,%5,%6,%7},%20,no,1,1'+_SP71+_SP115+'8,%9,%10,%11},%21,yes,1,1'+_SP71+_SP115+'12,%13,%14,%15},%22,yes,1,1'+_SP71+(_SP115+'16,%17,%18,%19},%23,yes,1,1,0;}"\n')))+_SY542+""""r"(a[2][0]),"r"(a[2][1]),"r"(a[2][2]),"r"(a[2][3]),
"r"(a[3][0]),"r"(a[3][1]),"r"(a[3][2]),"r"(a[3][3]),
"l"(b),"l"(b+2),"l"(b+4),"l"(b+6));}
}
namespace asmed_m218 {
"""+_SX528+'float* ws; unsigned long long* ts;int L,HQ,HK,PS,MP,STR,WIN,C;float qscale,sm,theta,inv[32];int TRIG;\n};\n}\nnamespace asprod_m218 {\n'+_SP526+(('template<int L,int C> '+_SP5+'384,1) void kernel'+_SX7+'P p){ DL_PDL_TRIGGER_ONLY();\nconstexpr int K=2048/C,STEP=K/(W*16),R=(8+C-1)/C;\nconstexpr int RAW_BYTES=(2*K*64>32768?2*K*64:32768)')+_SY30+'mem[];\nuint8_t* raw=mem;\n__half* qs=(__half*)(mem+RAW_BYTES);\n')+_SP564+(_SY439+(('lane==0)p.ts[(blockIdx.x*16+w)*32'+_SP210+'float invl=0.f;if(w<8)invl=p.inv[lane];\nif(AS_TIMELINE&&lane==0)p.ts[(blockIdx.x*16+w)*32+30]=smid();\nif(w<8){\n')+_SY132+'}\nuint32_t gatepair=0;\nif(w<R && w*C+split<8){const auto* gate=p.qkv+(size_t)b*p.STR+(p.HQ+2*p.HK)*64+(h*8+w*C+split)*64+2*lane;')+_SP36+_SX426+r"""if(w<8)"""+_SP36+('qpair):"l"(qearly):"memory");\nstamp(11);\n'+_SY407+'bool own_new=split==C-1;\nstamp(12);\n'+_SB396+('if(own_new&&w<8'+_SY342))+_SP36+'newk_pair):"l"(src):"memory");\n'+_SP36+_SP444+('stamp(13);\nint j=jp*MT+w/8,qh=h*8+w%8;\nfloat x=0,y=0,sn=0,cs=1;\n'+_SP400+(r"""x="""+_SB1+r"""q[0]);y="""+_SB1+('q[1]);\n'+_SP288+'stamp(14);\n'))+_SY365+(_SP288+'stamp(15);\nsincosf((seq+j)*invl,&sn,&cs);\nasm volatile("" : "+f"(sn),"+f"(cs) :: "memory");stamp(16);float xx=x*cs-y*sn; y=x*sn+y*cs;x=xx;\n'+_SP288+'stamp(17);\n')))+_SX537+((('}\nfloat nkh0=0.f,nkh1=0.f,nvh0=0.f,nvh1=0.f;\nif(own_new&&w<8){\nconst auto* kn'+_SX34+'newk_pair;\nconst auto* vn'+_SX34+'newv_pair;\nfloat ka=')+_SB1+r"""kn[0]),kb="""+_SB1+'kn[1]);\nfloat ss=ka*ka+kb*kb;\n')+_SY133+('float inv=rsqrtf(ss/64.f+1e-5f);ka*=inv;kb*=inv;\nuint16_t nk=cvt_f32x2_e4m3((ka*cs-kb*sn)/ks,(ka*sn+kb*cs)/ks);\nuint16_t nv=cvt_f32x2_e4m3('+_SB1+r"""vn[0])/vs,"""+_SB1+"""vn[1])/vs);
if(w==0){
*(uint16_t*)(p.kc+(size_t)newloc*p.HK*64+h*64+2*lane)=nk;
*(uint16_t*)(p.vc+(size_t)newloc*p.HK*64+h*64+2*lane)=nv;
}
uint32_t kf,vf,unused;cvt4_e4m3_f16(nk,kf,unused);cvt4_e4m3_f16(nv,vf,unused);
const auto* kh=(const __half*)&kf;const auto* vh=(const __half*)&vf;
nkh0=__half2float(kh[0]);nkh1=__half2float(kh[1]);nvh0=__half2float(vh[0]);nvh1=__half2float(vh[1]);
}
if(w>=8){
stamp(18);
int rows[STEP*4];
"""+_SP0+'i=0;i<STEP*4;++i){int idx=(w-8)*STEP*32+i*8+lane/4,pos=k0+idx;'+_SB280+_SP0+'i=0;i<STEP*4;++i){\nint idx=(w-8)*STEP*32+i*8+lane/4,pos=k0+idx;\n'))+_SP531+((("""cp_async_wait<0>();stamp(19);
}
__syncthreads();stamp(2);
float mx[2]={-INFINITY,-INFINITY};
float* partial=(float*)raw;
if(w<8){
"""+_SY577+'float scores[STEP][2][4];\n'+_SX573+_SY392+((_SX340+'newidx)?z[row*2+e]:-INFINITY;')+_SB315)+_SY582+_SX279+_SP621+_SP361+'}\nstamp(5);'+_SX279+_SX361+'for(int q=0;q<4;++q){const int R=w*16+row*8+g,ci=4*t+q,pc=ci^(((ci>>3)&1)<<1)^(R&1),n0=(q&1)*4,e=q>>1;\n((float4*)(partial+R*64))[pc]=make_float4(out[n0][row*2+e],out[n0+1][row*2+e],out[n0+2][row*2+e],out[n0+3][row*2+e]);}\n}\n'+_SX279+_SY361+r"""if(w<8){""")+_SX142+((('W;++k){const int ci=lane>>1,pc=ci^(((ci>>3)&1)<<1)^(w&1);\nconst float2 v=*(const float2*)(partial+(k*16+w)*64+pc*4+2*(lane&1));a+=v.x;bb+=v.y;ds+=red[k*16+w];}\nfloat m'+_SB15+'mx[0],4*w);\nif(own_new){\nfloat score=__half2float(qs[w*64+2*lane])*nkh0+__half2float(qs[w*64+2*lane+1])*nkh1;\n')+_SP0+r"""d=16;d;d/=2)score+="""+_SP1+("""score,d);
float mm=ds>0?fmaxf(m,score):score,old=ds>0?ex2(m-mm):0,add=ex2(score-mm+8);
a=a*old+add*nvh0;bb=bb*old+add*nvh1;ds=ds*old+add;m=mm;
}
stamp(20);
float* dst=rx+(split*R"""+_SP357))+_SY363+('cluster_sync_all();stamp(8);\nif(w<R && w*C+split<8){float m=-INFINITY;\n'+_SP0+'k=0;k<C;++k)if(rx[(k*R+w)*68+1]>0)m=fmaxf(m,rx[(k*R+w)*68]);\n'))+_SX142+(_SX128+'R'))+_SP592+('template<int C> int '+_SP84+'(){\nauto kern=asprod_m218::kernel<1,C>;int sh=std::max((2048/C)*128,32768)+16*64*2+8*16*4+C*((8+C-1)/C)*68*4;\n'))+_SB536+((_SP18+'C*132);cfg.blockDim=dim3(384);'+_SB102+'\n')+_SP408)+_SB557+((('int64_t producer_capacity(int64_t c){return c==16?'+_SP84+'<16>():c==8?'+_SP84+'<8>():c==4?'+_SP84+'<4>():'+_SP84+'<2>();}\nvoid producer')+_SP55+r"""{
asprod""")+_SB162+_SB302+('HK*C,sh=std::max(int((2048/C)*128),32768)+16*64*2+8*16*4+C*((8+C-1)/C)*68*4;\nauto kern=C==16?asprod_m218::kernel<1,16>:C==8?asprod_m218::kernel<1,8>:C==4?asprod_m218::kernel<1,4>:asprod_m218::kernel<1,2>;'+_SP9+_SY1+r"""sh));
"""+_SP9+_SP24+r"""1));
"""+_SP18+'grid);cfg.blockDim=dim3(384);'+_SB102+'cfg.stream='+_SY4+';\n'+_SP10+'[2]{};attr[0'+_SP45+_SY498+_SP6+r"""attr[1"""+_SP8+_SX80+'1+dl_at_pdl;\n'+_SX31+'ern,p));\n}\nnamespace asleg_m218 {\n'))+_SP526+_SB562+'uint8_t* raw=mem;\n__half* qs=(__half*)(mem+2*K*64);\n'+_SP564+_SB616+_SX618+r"""int rows[STEP*2];
"""+_SP0+'i=0;i<STEP*2;++i){int idx=w*STEP*16+i*8+lane/4,pos=k0+idx;'+_SB280+_SP0+'i=0;i<STEP*2;++i){\nint idx=w*STEP*16+i*8+lane/4,pos=k0+idx;\n'+_SP531+'int j=jp*MT+w/8,qh=h*8+w%8;\nfloat x=0,y=0;\n'+_SP400+_SB528+_SX537+'}else{qs[w*64+2*lane]=__float2half(0);qs[w'+_SB122+'(0);}\n'+_SP600+('if(w<8){float a=0,bb=0,ds=0;\n'+_SP0+('k=0;k<W;++k){a+=partial[(k*16+w)*64+2*lane];bb+=partial[(k*16+w)*64+2*lane+1];ds+=red[k*16+w];}\nfloat m'+_SB15+'mx[0],4*w);\nfloat* dst=rx+(split*(8/C)'+_SP357))+_SP610+'template<int C> int legacy'+_SY42+'(){\nauto kern=asleg_m218::kernel<1,C>;int sh=(2048/C)*128+16*64*2+8*16*4+8*68*4;\n'+_SX525+((('int64_t legacy_medium_capacity(int64_t c){return c==8?legacy'+_SY42+'<8>():c==4?legacy'+_SY42+'<4>():legacy'+_SY42+'<2>();}\nvoid legacy_medium')+_SP55+r"""{
asleg""")+_SB162+_SB302+(('HK*C,sh=(2048/C)*128+16*64*2+8*16*4+8*68*4;\nauto kern=C==8?asleg_m218::kernel<1,8>:C==4?asleg_m218::kernel<1,4>:asleg_m218::kernel<1,2>;'+_SP9)+_SY24+r""",sh));
"""))+_SB619+('namespace asres_m218 {\n'+_SX88+_SP88+_SP412+(_SY0+'mma_qk(float (&d)[72],const uint64_t (&aa)[2],const uint64_t (&bb)[2]) {\n'))+_SY59+(('"'+_SB22+'144')+_SP7+_SY48+',%64,%65,%66,%67,%68,%69,%70,%71}, %72, %74, no, 1, 1;\\n"\n"'+_SB22+'144'+_SP7+_SY48+',%64,%65,%66,%67,%68,%69,%70,%71}, %73, %75, yes, 1, 1;\\n"\n"}'+_SX60+_SP163+_SY598+', "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])\n: "l"(aa[0]), "l"(aa[1'+_SB163+'9][4],const uint64_t (&ds)[9],int add) {\nasm volatile(\n'+_SX78+'77,0; setp.eq.u32 yes,0,0'+_SB7+'32,%33,%34,%35}, %68, p, 1, 1, %78'+_SB7+'36,%37,%38,%39}, %69, yes, 1, 1, %78'+_SB7+'40,%41,%42,%43}, %70, yes, 1, 1, %78'+_SB7+'44,%45,%46,%47}, %71, yes, 1, 1, %78'+_SB7+'48,%49,%50,%51}, %72, yes, 1, 1, %78'+_SB7+'52,%53,%54,%55}, %73, yes, 1, 1, %78'+_SB7+'56,%57,%58,%59}, %74, yes, 1, 1, %78'+_SB7+'60,%61,%62,%63}, %75, yes, 1, 1, %78'+_SB7+'64,%65,%66,%67}, %76, yes, 1, 1, %78;\\n"\n')+_SY47+(_SY37+r""""r"("""+_SP598+('"r"(a[8][0]), "r"(a[8][1]), "r"(a[8][2]), "r"(a[8'+_SY247+', "l"(ds[5]), "l"(ds[6]), "l"(ds[7]), "l"(ds[8]), "r"(add), "n"(TRANS));\n}\n'+_SX412+r"""#endif"""+_SB8+((_SY7+('a'+_SX349))+_SY228+(_SY0+('mma5'+_SP110+'5'+_SB41+'5]) {\n'))+_SX221))+_SP7+'}, {%32,%33,%34,%35}, %52, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%36,%37,%38,%39}, %53, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%40,%41,%42,%43}, %54, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%44,%45,%46,%47}, %55, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%48,%49,%50,%51}, %56, yes, 1, 1;\\n"\n')+_SY47+(_SY37+((_SB349)+_SY247+');\n}\n#endif\n'+_SB229+"""
static constexpr int N=144;
static constexpr int VRAW=N*64, HALF=VRAW+160*64, Q=HALF+3*4096, ANG=Q+4096, IDX=ANG+2048;
static constexpr int PART=(IDX+N*4+1023)/1024*1024, MBAR=PART+64*36*4, BYTES=MBAR+16;
};
template<int C> """+_SB439+'(!p.TRIG) DL_PDL_TRIGGER_ONLY();'+_SB8+(('using L=Layout<C>;\n'+_SX193+'024) uint8_t mem[];\nconst '+_SY80+';\n')+_SY469+_SX482+_SX499+('\nconst float ks=*p.ks,vs=*p.vs;\nint* idx=(int*)(mem+L::IDX);float2* angles=(float2*)(mem+L::ANG);\nauto stamp=[&](int n){if(VERIFY_TIMELINE&&(tid==0||tid==128))p.ts[(blockIdx.x*2+tid/128)*16'+_SP210+'const uint32_t rxbar=smem_u32(mem+L::MBAR);\nif(tid==0){\n'))+_SX11+_SX96+_SY13+'[%0],%1;" :: "r"(rxbar),"r"(64*36*4) : "memory");\n'))+_SP98+'uint32_t gates[2]={0u,0u};\n#if !defined(ATTN_LAYER_PDL)\n'+_SB292+'if(tid<128){\n'+_SB262+_SB537+('#endif\n'+_SY146+(_SX112+"""128;":::"memory");stamp(1);
for(int i=tid;i<L::N*4;i+=128){int r=i/4,c=i%4,pos=k0+t0+r;size_t off=(size_t)idx[r]*p.HK*64+h*64+c*16;
cp_async16(smem_u32(mem+r*64+(c^((r>>1)&3))*16),p.kc+off,r<count&&pos<seq,0);
cp_async16(smem_u32(mem+L::VRAW+r*64+((c^((r>>1)&3))*16)),p.vc+off,r<count&&pos<seq,0);
}
cp_async_commit();stamp(2);
"""))+_SP557+_SB537+_SB292+(_SY622+r"""}
"""+_SY412+((("""stamp(3);cp_async_wait<0>();stamp(4);
if(own){int dim=nc*4;
*(uint32_t*)(mem+nr*64+((dim/16)^((nr>>1)&3))*16+dim%16)=nk;
*(uint32_t*)(mem+L::VRAW+nr*64+((dim/16)^((nr>>1)&3))*16+dim%16)=nv;
*(uint32_t*)(p.kc+dest)=nk;*(uint32_t*)(p.vc+dest)=nv;
}"""+_SX50+'7,128;":::"memory");\n')+_SY168+(_SP53+'9,256;":::"memory");\n{\nconst int wv=tid>>5, ks=wv&1, g=lane>>2, t=lane&3;\n'))+_SP0+'T=0;T<3;++T){\nif(T==2&&ks)'+_SY337+'mem+L::VRAW'+_SP189+'mem+L::HALF)+uint32_t(T*4096);\n'+_SP0+'cc=0;cc<2;++cc){\nconst int Cc=2*(wv>>1)+cc;\n'))+_SP294+(_SB248+(_SX509+_SY449+_SB449))+_SP304+('}\n'+_SY168+(_SP53+'10,256;":::"memory");\nstamp(5);\n} else {\n'))+_SP557+_SB292+_SP579+'float x[32],ss=0;\nconst __nv_bfloat16* qb=(const __nv_bfloat16*)qv;\n'+_SX557+(_SB234+((_SY506+'\nuint16_t qq[16];\n')+_SP0+'d=0;d<16;++d){float2 angle=angles[j*32+c*16+d];float cs=angle.x,sn=angle.y;float a=x[2*d]*norm,bb=x[2*d+1]*norm;\nfloat a0='+_SX2+r"""a*cs-bb*sn)),a1="""+_SX2+(('a*sn+bb*cs));qq[d]=cvt_f32x2_e4m3(a0,a1);\n}\nconst uint32_t* qw=(uint32_t*)qq;\n*(uint4*)(mem+L::Q+r*64+((2*c'+_SX114+'0],qw[1],qw[2],qw[3]);\n*(uint4*)(mem+L::Q+r*64+((2*c+1'+_SX114+'4],qw[5],qw[6],qw[7]);stamp(1);\n}\nif(tid>=128){')+_SY168+"""asm volatile("bar.sync 9,256;":::"memory");}
stamp(6);
if(tid>=128){
const int w=(tid-128)/32,g=lane/4,t=lane%4,rlo=w*16+g,rhi=rlo+8;
float s[72]={},o[32]={};uint32_t pp[5][4]={};
"""+_SP285+'auto score=[&](int j){uint64_t qa[2],kb[2];\n')+_SP0+'z=0;z<2;++z){qa[z]=desc8(smem_u32(mem+L::Q))+2*z;kb[z]=desc8(smem_u32(mem))+2*z;}\nfence();mma_qk(s,qa,kb);commit();\n};\nauto pv=[&](int j){uint64_t vb[5];\n'+_SP0+'z=0;z<5;++z)vb[z]=desc8(smem_u32(mem+L::HALF)+uint32_t((z>>1)*4096))+uint64_t(2*(z&1));\nfence();mma5_pv8(o,pp,vb);commit();\n')+_SX381+(('for(int z=0;z<72;++z)s[z]*=p.qscale*p.sm*LOG2E*ks;\nconst int kb=k0+t0;\n'+_SP172+'const int lo=max(0,pl-p.WIN+1),hi=max(0,ph-p.WIN+1);\n')+_SP0+r"""n=0;n<18;++n) {
""")+_SP224+"""const int pos=kb+8*n+2*t+(z&1);
if(8*n+2*t+(z&1)>=count||pos<((z<2)?lo:hi)||pos>((z<2)?pl:ph))s[4*n+z]=-INFINITY;
}
}
float xl=-INFINITY,xh=-INFINITY;
"""+_SP0+r"""n=0;n<18;++n) {
"""+_SX222)+_SP293+_SX596+r"""9"""+_SP597+_SX294+(('ll=ll*al+sl;lh=lh*ah+sh;\n'+_SP0+r"""z=0;z<72""")+_SX30+_SB435+r"""72"""+_SX30+(_SP0+"""st=0;st<9;++st) {
pp[st>>1][2*(st&1)]=as8_pack4(s[8*st],s[8*st+1],s[8*st+4],s[8*st+5]);
pp[st>>1][2*(st&1)+1]=as8_pack4(s[8*st+2],s[8*st+3],s[8*st+6],s[8*st+7]);
}
pp[4][2]=0u;pp[4][3]=0u;
"""+_SP0+r"""st=0;st<5;++st) {
"""))+_SY294+((('if(count){score(0);wait<0>();stamp(7);float2 alpha;softmax(0,alpha);pack_p();}\n'+_SB12+'0,256;":::"memory");\nif(count){pv(0);wait<0>();}\nstamp(8);\nll+=')+_SP1+r"""ll,1);ll+="""+_SP1+r"""ll,2);lh+="""+_SP1+r"""lh,1);lh+="""+_SP1+'lh,2);\nfloat* rx=(float*)(mem+L::PART);\nauto put=[&](int r,float mx,float den,int z){uint8_t* dst=mem+r*144;\nif(t==0)*'+_SY32+'dst)=make_float2(mx,den);\nconst float invden=den>0?1.f/den:0.f;\n'+_SP0+('n=0;n<8;++n){\nconst uint32_t v=pack_f16x2(o[4*n+z]*invden,o[4*n+z+1]*invden);\n*'+_SX20+'dst+16+2*(8*n+2*t))=v;\n}\n};\nput(rlo,ml,ll,0);put(rhi,mh,lh,2);\n'))+_SY16+r"""__syncwarp();"""+_SP57+'if(lane<16){\nconst int r=16*w+lane;\nconst uint32_t dst=mapa(smem_u32(rx+(split*(64/C)+r/C)*36),lane), bar=mapa(rxbar,lane);'+_SP430+'144,[%2];"\n:: "r"(dst),"r"(smem_u32(mem+r*144)),"r"(bar'+_SB243+(('}\nstamp(9);\nif(lane<16)'+_SB306+'}\nfloat* rx=(float*)(mem+L::PART);\n')+_SP0+(_SB177+_SX181))+_SP31+((((_SP182)+_SB275+'if(z==0)stamp(10);\n')+_SP0+'k=0;k<'+_SX128+'(64/C)+r/C)*36;if(src[1]>0)mx=fmaxf(mx,src[0]);}\nfloat a=0,bb=0,den=0;\n'+_SP0+('k=0;k<'+_SX128+'(64/C)+r/C)*36;float wt=src[1]>0?ex2(src[0]-mx)*src[1]:0;\nconst __half2 ov='+_SX104+'__half2*>('+_SB183+'*>(src+4)+2*lane);\na+=wt*__half2float(__low2half(ov));bb+=wt*__half2float(__high2half(ov));den+=wt;}\na*=vs/den;bb*=vs/den;float ss=a*a+bb*bb;\n'))+_SY133+(('float norm=rsqrtf(ss/64+1e-5f);int j=r/8,qh=h*8+r%8;const auto* gate'+_SX34+'gates[z];\np.out[((size_t)b*8+j)*p.HQ*64+qh*64+2*lane]=')+_SB5+r"""a*norm*sigmoidf_("""+_SB1+'gate[0])));\np.out[((size_t)b*8+j)*p.HQ*64+qh*64+2*lane+1]='+_SB5+r"""bb*norm*sigmoidf_("""+_SB1+(("""gate[1])));
}}
stamp(11);stamp(12);
#endif
}
}
"""+_SB194+'\n')+_SP169+'int sh=asres_m218::Layout<16>::BYTES;\n'))))+_SB536+_SP18+'c*132);'+_SB58+_SB102+'\n'+_SP10+'{};attr.id='+_SY185+'attr.val.clusterDim={(unsigned)c,1,1};'+_SB171+'\n'+_SB557+((r"""void resident"""+_SP55+r"""{
asres""")+_SB162+(('8;p.HQ=HQ;p.HK=HK;p.PS=PS;p.MP=pt.size(1);p.STR=qkv.size(-1);p.WIN=WIN;p.C=C;p.qscale=qscale;p.sm=sm;p.theta=theta;'+_SB138+_SX264+_SP169)+_SP9+_SY1+r"""sh));
"""+_SP9+_SP24+r"""1));
""")+_SX599+('4]{};int na=1;attr[0'+_SP45+'[0].val.clusterDim={(unsigned)C,1,1};\nif(dl_at_pdl){attr[na].id='+_SP6+r"""attr[na"""+_SP8+'=1;na++;}\nif(dl_at_qp_pol){attr[na'+_SX242+'na'+_SY38+'=dl_at_qp_pol==1?'+_SB18+'Spread:'+_SB18+'LoadBalancing;na++;}\nif(dl_at_qp_carve>=0){attr[na].id='+_SX77+'attr'+_SX84+'=(unsigned)dl_at_qp_carve;na++;}\n'+_SY86+'na;p.TRIG=dl_at_qp_trig;\n'+_SX31+'ern,p));\n}\nnamespace asold_m218 {\n'))+_SX528+_SY397+_SB562+'constexpr int HEAD_BYTES=K*128+16*64*2+4*16*4+8*68*4;\nint hp=threadIdx.x/128;\nuint8_t* raw=mem+hp*HEAD_BYTES;\n__half* qs=(__half*)(raw+2*K*64);\n'+_SB346+'(tid/32)%4'+_SB338+'(unit%(p.HK/2))*2+hp,b=unit/(p.HK/2),jp=0;\n'+_SB616+'uint32_t qpair_hi;'+_SP36+'qpair_hi):"l"(qearly+4*64):"memory");\n'+_SX618+('constexpr int LOADS=K/32;\nint rows[LOADS];\n'+_SP0+'i=0;i<LOADS;++i){int idx=i*32+tid/8,pos=k0+idx;'+_SB280+_SP0+"""i=0;i<LOADS;++i){
int idx=i*32+tid/8,lh=(tid%8)/4;
int off=(t^(idx&3))*16;
uint8_t* dst=mem+lh*HEAD_BYTES+idx*64+off;
size_t src=(size_t)rows[i]*p.HK*64+(h-hp+lh)*64+t*16;
cp_async16(smem_u32(dst),p.kc+src,idx<past,0);
cp_async16(smem_u32(dst+K*64),p.vc+src,idx<past,0);
}
cp_async_commit();
stamp(1);
"""+_SP0+('qi=0;qi<2;++qi){\nint j=0,qh=h*8+w+4*qi;uint32_t qval=qi?qpair_hi:qpair;\nfloat x=0,y=0;\nif(w<8*MT){\nconst __nv_bfloat16* q'+_SX34+'qval;\n'))+_SB528+((_SX192)+_SX2+_SB308+_SX2+('y))*p.sm*LOG2E*ks);\n}else{qs[(w+4*qi)*64+2*lane]=__float2half(0);qs[(w+4*qi)'+_SB122+'(0);}\n}\n'))+_SP600+((_SP0+'qi=0;qi<2;++qi){int rw=w+4*qi;')+_SX142+('W;++k){a+=partial[(k*16+rw)*64+2*lane];bb+=partial[(k*16+rw)*64+2*lane+1];ds+=red[k*16+rw];}\nfloat m'+_SB15+'mx[0],4*rw);\nfloat* dst=rx+(split*(8/C)+rw/C)*68;\nuint32_t remote=mapa(smem_u32(dst),rw%C);\n'))+_SP610+'template<int C> int old'+_SY42+'(){\nauto kern=asold_m218::kernel<1,C>;int sh=2*((2048/C)*128+16*64*2+4*16*4+8*68*4);\n'+_SX525+((('int64_t old_medium_capacity(int64_t c){return c==8?old'+_SY42+'<8>():c==4?old'+_SY42+'<4>():old'+_SY42+'<4>();}\nvoid old_medium')+_SP55+r"""{
asold""")+_SB162+_SB302+(('(HK/2)*C,sh=2*((2048/C)*128+16*64*2+4*16*4+8*68*4);\nauto kern=C==8?asold_m218::kernel<1,8>:C==4?asold_m218::kernel<1,4>:asold_m218::kernel<1,4>;'+_SP9)+_SY24+r""",sh));
"""))+_SB619+(((_SB48+'\n')+_SX88+"""using P = verify64_m218::Params;
constexpr int RING=4, RAW_OFF=0, HALF_OFF=32768, Q_OFF=65536;
constexpr int ANG_OFF=Q_OFF+4096, IDX_OFF=ANG_OFF+2048;
constexpr int BAR_OFF=IDX_OFF+2048, RX_OFF=(BAR_OFF+256+1023)/1024*1024;
constexpr int OWN_OFF=RX_OFF;
constexpr int SMEM=RX_OFF+3072;
static_assert(SMEM<=100*1024);""")+_SB8+(_SX412+_SP412+'using verify64_m218::mma_qk; using verify64_m218::mma4_rs;\n'+_SB412+(_SY0+('mma_qk_n8(float (&d)[4'+_SB106))))+_SY59+((('"'+_SB22+'8k'+_SP64+' %4, %6, no, 1, 1;\\n"\n"'+_SB22+'8k'+_SP64+' %5, %7, yes, 1, 1;\\n"\n"}')+_SX91+(_SB383+(_SY0+('mma1_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {\nasm volatile(\n'+_SP32+('k16.f32.f16.'+_SP104+'}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;')))))+_SX60+(('\n'+_SP108+'l"(db));\n}\n')+_SY0+(('cp_async16_l2'+_SX64+', bool valid, uint64_t)')+_SY31+'.L2::128B [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");\n}\n')))+_SY539+(((_SY0+('mma2'+_SP110+'2'+_SB41+'2]) {\n'))+_SX221)+_SP7+'}, {%32,%33,%34,%35}, %40, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%36,%37,%38,%39}, %41, yes, 1, 1;\\n"\n')+_SY47+((_SY334+'l"(ds[0]), "l"(ds[1]));\n}\n#endif\n'+_SX212+'>\n')+_SB439+' constexpr(MODE==0){DL_PDL_WAIT_ONLY();}'+_SB8+('static_assert(R==64 && (MODE==0 || MODE==1), "MODE 0 = the v123 verify64 consumer (wait at entry); 1 = pre-wait prologue (p6q256: index build, smem setup, first two past-KV tiles, RoPE angles before the wait)");\n'+_SP89+_SB448+_SY32+_SP252+_SP0+_SX254+'}\n'+_SB257+_SP2+_SP154+'__syncthreads();\nif(tid>=64&&tid<128){\n'+_SP0+r"""n=0;n<2;++n){
"""+_SP0+_SX257+_SP139+(_SX256+_SP255+'}\nif(n<count)'))+_SB20+((""""::"r"(RF(n)):"memory");
}
}
if(tid<128){
for(int i=tid;i<256;i+=128){
float sn=0.f,cs=1.f;
"""+_SB510+'\n'+_SB95+'\n}\n')+_SY23+(_SX152+_SP312+_SX261+_SX253+'const auto* k'))+_SX18+r"""&kr);
const auto* v"""+_SX18+('&vr);\nfloat x[4],ss=0.f;\n'+_SP0+r"""d=0;d<4;++d){x[d]="""+_SB1+'kb[d]);ss+=x[d]*x[d];}\n'+_SP0+r"""d=1;d<16;d*=2)ss+="""+_SP1+'ss,d);\n'+_SY72+'uint16_t kk[2],vv[2];\n'+_SP0+'d=0;d<2;++d){\n'+_SX258+_SB266+'vv[d]=cvt_f32x2_e4m3('+_SB1+r"""vb[2*d])/vs,"""+_SB1+_SB250+_SP473+_SP256+'}\n}else{\n'+_SX152+'const int r=(tid-128)/2,c=tid&1,j=r/8,h=head*8+r%8;\nconst auto* in=p.qkv+((size_t)b*8+j)*p.stride+h*64+c*32;\nconst uint4 qr[4]={*'+_SX1+r"""in),*"""+_SX1+r"""in+8),
*"""+_SX1+r"""in+16),*"""+_SX1+'in+24)};\nconst auto* q')+_SX18+'qr);\nfloat x[32],ss=0.f;\n')+_SX557+((r"""ss+="""+_SP1+('ss,1);'+_SY72))+_SY23+(r"""uint16_t qq[16];
"""+_SP0+'d=0;d<16;++d){\nconst float2 a=angles[j*32+c*16+d];const float e=x[2*d]*norm,o=x[2*d+1]*norm;\nconst float q0='+_SX2+'e*a.x-o*a.y));\nconst float q1='+_SX2+('e*a.y+o*a.x));\nqq[d]=cvt_f32x2_e4m3(q0,q1);\n}\nconst auto* qw='+_SX5+'32_t*>(qq);\n')))+_SB535+(_SB140+(("""__syncthreads();
if(tid<128){
if(tid>=64){
const int itid=tid-64;
auto issue=[&](int j){
if(j>=6)mb_wait(RF((j-2)%RING),((j-2)/RING)&1);
const int slot=j%RING,kb=k0+(t0+j)*64;
"""+_SP0+'it=0;it<4;++it){\nconst int e=itid+64*it,key=e/4,col=e%4,pos=kb+key;\nconst int ent=indices[(j%8)*64+key],row=ent*p.page+(pos&(p.page-1));\n')+_SP139+("""cp_async16_l2(smem_u32(sm+slot*8192+key*64+(col^((key>>1)&3))*16),p.kc+off,pos<seq,0);
cp_async16_l2(smem_u32(sm+slot*8192+4096+key*64+((col^((key>>1)&3))*16)),p.vc+off,pos<seq,0);
}
const int next=j+2;
if(next>=6&&next<count){
const int pos=k0+(t0+next)*64+i"""+_SY119+'8)*64+itid;\nif(pos<seq)cp_async4(smem_u32(dst),p.pt+(size_t)b*p.max_pages+(pos>>p.lg_page));else *dst=0;\n}\n'))+_SB20+(('"::"r"(RF(slot)):"memory");\n};\nfor(int j=2;'+_SY175+('\nfor(int j=0;j+RING'+_SB356+'mb_wait(RE(slot),phase);mb_wait(VF(slot),phase);\nissue(j+RING);\n}\n'+_SY33+'all;":::"memory");\n}else{\nfor(int j=0;j'+_SB356+'if(j>=RING)mb_wait(VE(slot),phase^1);\nmb_wait(RF(slot),phase);'+_SX112+'64;":::"memory");\n{\nconst int wv=tid>>5, ks=wv, g=lane>>2, t=lane&3, key=32*ks+8*(lane>>3)+(lane&7);\nconst uint32_t rv=smem_u32(sm+slot*8192+4096'+_SP189+'sm+HALF_OFF+slot*8192);\n'))+_SP0+r"""C=0;C<4;++C){
"""))+_SP294+_SB248+'^((key>>1)&3))<<4)) : "memory");\nconst int d0=16*C+2*g, d1=d0+1;\nconst uint32_t w00=attn_m218::prmt(r0,r1,0x6420u), w01=attn_m218::prmt(r0,r1,0x7531u);\nconst uint32_t w10=attn_m218::prmt(r2,r3,0x6420u), w11=attn_m218::prmt(r2,r3,0x7531u);\n'+_SP304+_SB140+_SX112+'64;":::"memory");mb_arrive(VF(slot));\n}\n}\n'+_SB12+'5,256;":::"memory");\n}else{\nconst int ct=tid-128;\nconstexpr int hp=0'+_SX240+'float s[32],o[32];\nuint32_t pp[2][4] = {};\n'+_SY546+_SY209+'(j%RING)*8192+hp*4096);\n'+_SP616+((_SX115+'HALF_OFF+(j%RING)*8192+hp*8192);\n')+_SP133+(r"""uint64_t ds[2];
"""+_SP0+'st=0;st<2;++st)ds[st]=desc8(vb)+uint64_t(2*st);\n#pragma unroll\n'))+_SP548+'for(int st=0;st<2'+_SB31+'2_pv8(o,pp,ds);\ncommit();\n#pragma unroll\n'+_SP548+_SP536+'const bool own=false;\nconst int kb=k0+(t0+j)*64;\n'+_SP605+_SP367+'for(int st=0;st<2;++st) {\n'+_SY294+'{\nfloat c4[4]={0.f,0.f,0.f,0.f};\nuint64_t qa[2],kd[2];\n'+_SP0+'st=0;st<2;++st){qa[st]=desc8(smem_u32(qs+hp*4096))+uint64_t(2*st);kd[st]=desc8(smem_u32(sm+OWN_OFF))+uint64_t(2*st);}\nfence();mma_qk_n8(c4,qa,kd);commit();wait<0>();\nconst float sc=p.qscale*p.smscale*attn_m218::LOG2E*ks;\n'+_SP0+"""z=0;z<4;++z){
const int key=2*t+(z&1);
c4[z]=(HN && key<=((z<2)?2*w:2*w+1))?c4[z]*sc:-INFINITY;
}
float xl=fmaxf(c4[0],c4[1]),xh=fmaxf(c4[2],c4[3]);
"""+_SP293+((r"""ml=xl;mh=xh;
"""+_SP413+'const float p0=ex2(c4[0]-offl),p1=ex2(c4[1]-offl),p2=ex2(c4[2]-offh),p3=ex2(c4[3]-offh);\nll=p0+p1;lh=p2+p3;\nconst uint32_t a4[4]={pack_f16x2(p0,p1),pack_f16x2(p2,p3),0u,0u};\nconst uint64_t vd=desc(smem_u32(sm+OWN_OFF+1024));')+_SB29+'fence();mma1_rs(o,a4,vd);commit();wait<0>();\n')+_SY570+_SP384+_SX569+'for(int n=0;n<8;++n){o[4*n]*=alpha.x;'+_SB312+'}\n'+_SY570+((_SP67+'{\n')+_SX367+(_SX196+'pack_p();\n'))+_SX569+'for(int n=0;n<8;++n){\n'+_SX542+'if(count){\nmb_wait(VF((count-1)%RING),((count-1)/RING)&1);\npv(count-1);wait<0>();mb_arrive(VE((count-1)%RING));\n}\n'+_SY292+(((_SB12+'5,256;":::"memory");\nif(tid==128)DL_PDL_TRIGGER_ONLY();\n')+_SX232+_SB411+('const float il=ll>0.f?1.f/ll:0.f,ih=lh>0.f?1.f/lh:0.f;\n'+_SP0+('n=0;n<8;++n){\n*'+_SY41+'stg+rlo'+_SB111+']*il,o[4*n+1]*il);\n*'+_SY41+'stg+rhi'+_SB111+'+2]*ih,o[4*n+3]*ih);\n}\n')))+_SB140+((_SB12+'4,128;":::"memory");\nif(tid==128){\nconst int pair_unit=b*(p.hkv/2)+head/2;\nfloat* part=p.ws+((int64_t(pair_unit)*C+split)*128+(head&1)*64)*34;\n')+_SP404+'::"l"(part),"r"(smem_u32(stg)),"n"(64*34*4):"memory");\n'+_SP29+'.commit_group;":::"memory");\n'+_SP29+'.wait_group.read 0;":::"memory");\n'+_SP585+('template<int C> int active_ctas(){\nauto k=kernel<64,C,0>;\n'+_SB2+'k,'))+_SY1+r"""SMEM));
int n=0;
"""+_SB16+'n,k,256,SMEM));\nreturn n;\n}\n'+_SX500+_SY1+r"""SMEM));
"""+_SX44+'heads*C);'+_SB58+'cfg.dynamicSmemBytes=SMEM;cfg.stream='+_SY4+';'+_SP10+'[1];attr[0].id='+_SP6+r"""attr[0"""+_SP8+_SX80+'dl_at_pdl2;'+_SX31+r""",p));}
"""+_SP132+'int64_t snode2_active_ctas(int64_t c){return c==8?snode2_m218::active_ctas<8>():snode2_m218::active_ctas<4>();}'+_SY419+'{\nsnode2_m218::P p{};\n'+_SX144+'p.loc=loc.data_ptr<int64_t>();p.pt=pt.data_ptr<int32_t>();\np.kc='+_SP26+'kc.data_ptr());p.vc='+_SP26+'vc.data_ptr());p.ks=ks.data_ptr<float>();p.vs=vs.data_ptr<float>();p.out='+_SX17+';\np.ws=ws.data_ptr<float>();\np.hq=hq;p.hkv=hk;p.page=page;p.lg_page=int(std::log2(double(page)));p.max_pages=pt.size(1);p.window=window;p.stride=qkv.size(-1);'+_SP246+_SB138+'const int heads=seq.numel()*hk;\n'+_SB483+"""
}
#ifndef VMG_DEF
#define VMG_DEF 1
#endif
#include <cstdlib>
namespace verifykb_m218 {
using verify_m218::Params;
"""+_SB412+'using verify_m218::producers_sync;\nusing verify_m218::hadd_pair; using verify_m218::half_pair_sum;'+_SB8+'using verify_m218::fence; using verify_m218::commit; using verify_m218::wait;\nusing verify_m218::desc; using verify_m218::desc8; using verify_m218::mma_qk_rs; using verify_m218::mma4_rs;\n')+_SP565+_SY539+((('#ifndef KB_P8_THR\n#define KB_P8_THR 448.f\n#endif\ntemplate<int C> '+_SY0+(('vt_step(uint32_t rx, uint32_t b00, uint32_t b10, uint32_t b01,\n'+_SB120+_SB120+'  uint32_t b11, uint32_t sel0, uint32_t sel1) {\n  uint32_t r0,r1,r2,r3;\n  ')+_SP514+_SY254+'  constexpr int CO=(C>>2)*8192+(C&3)*2048;\n  asm volatile("st.shared.b32 [%0+%2], %1;" :: "r"(b00), "r"(attn_m218::prmt(r0,r1,sel0'))+_SB240+'10), "r"(attn_m218::prmt(r0,r1,sel1'+_SB240+'01), "r"(attn_m218::prmt(r2,r3,sel0'+_SB240+'11), "r"(attn_m218::prmt(r2,r3,sel1)), "n"(CO) : "memory");\n}'+_SB8+((_SY0+('mma4'+_SP110+'4'+_SB41+'4], int add) {\n  asm volatile(\n    '+_SX78+'52,0; setp.eq.u32 yes,0,0;\\n"\n'))+_SP137))+_SP7+'}, {%32,%33,%34,%35}, %48, p, 1, 1;\\n"\n'+_SP137+_SP7+'}, {%36,%37,%38,%39}, %49, yes, 1, 1;\\n"\n'+_SP137+_SP7+'}, {%40,%41,%42,%43}, %50, yes, 1, 1;\\n"\n'+_SP137+_SP7+'}, {%44,%45,%46,%47}, %51, yes, 1, 1;\\n"\n'+_SP481+_SP164+_SP335+'\n    '+_SY37+(((_SY265+("""}
#endif
#ifndef KB_PR
#define KB_PR 56   
#endif
#ifndef KB_CV
#define KB_CV 40
#endif
#ifndef KB_CN
#define KB_CN 208   
#endif
static_assert(128*(KB_PR+KB_CV+2*KB_CN)<=65536,"register pool");
#ifndef KB_PRE2
#define KB_PRE2 1   
#endif
#ifndef KB_CPREP
#define KB_CPREP 1  
#endif
#ifndef KB_OVL
#define KB_OVL 1    
#endif
#ifndef KB_MF
#define KB_MF 12    
#endif
#define KB_EV(SI,E) do { if """+_SX51+'256 && (SI)<2) '+_SP19+'300+600+16*(SI)+(E)'+_SY11+""" } while(0)
#ifndef KB_REV
#define KB_REV 1    
#endif
#ifndef KB_BW
#define KB_BW 4   
#endif
#define KB_BWU (units>16?KB_BW+1:KB_BW)   
#ifndef KB_WARM
#define KB_WARM 0   
#endif
#ifndef KB_EVF
#define KB_EVF 0    
#endif
#define KB_STAMP(E,T) do { if """+_SX51+'(T)) '+_SP19+'300+(E)'+_SY11+' } while(0)\n'))+_SB0+(('int kb_div_exact(unsigned long long n,unsigned denominator,int grid,float reciprocal) {\nif(grid>65536)return int(n/denominator);\nconst unsigned q=__float2uint_rz(__ull2float_rn(n)*reciprocal);\nconst unsigned long long product=static'+_SX67+""">(q)*denominator;
return int(q + unsigned(product+denominator<=n) - unsigned(product>n));
}
constexpr int RS = 3, HS = 3;
constexpr int RAW_BYTES = RS * 32768;
constexpr int HALF_BYTES = HS * 32768;
""")+_SY288+('          '+_SX204+'2 * 8192;              '+_SP199+'2 * 4096;            '+_SY196+""" * 2048;            
constexpr int MAXSEG = 32;
constexpr int SEG_OFF = IDX_OFF + RS * 2 * 128 * 4;    
constexpr int UNIT_OFF = SEG_OFF + MAXSEG * 16;        
constexpr int MISC_OFF = UNIT_OFF + 2 * 32 * 4;        
constexpr int SMEM_BYTES = (MISC_OFF + 256 + 1023) / 1024 * 1024;
"""))+_SY7+(('kb_rf_wait_hf_test(uint32_t rf,int rp,uint32_t hf,int hq) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p,q;\\n'+_SX202+'::cta.b64 q,[%3],%4;\\n"\n               " KBRF_%=:\\n '+_SY62+r"""p,[%1],%2,%5;\n @!p bra KBRF_%=;\n"
               " selp.u32 %0,1,0,q;\n}\n"
               : "=r"(ok) : "r"(rf),"r"(rp),"r"(hf),"r"(hq"""+_SP219+'\n  return ok;\n}\n')+_SY451))+_SB8+(('  '+_SP89+('  const '+_SB25+"""qkv=p.qkv;
  const int64_t* __restrict__ loc=p.loc;
  const int32_t* __restrict__ pt=p.pt;
  uint8_t* __restrict__ kc=p.kc;
  uint8_t* __restrict__ vc=p.vc;
"""))+_SX400+(_SP276+'  const int pairs=p.hkv/2;\n  int4* seg=reinterpret_cast<int4*>(sm+SEG_OFF);\n  int* usb='+_SX53+'+UNIT_OFF);\n  int* unsp=usb+32;\n  int* misc='+_SX53+'+MISC_OFF);\n  int* indices='+_SX53+'+IDX_OFF);\n  '+_SX273+'  auto RF=[&](int s){return bars+s*8;}; auto RE=[&](int s){return bars+(RS+s)*8;};\n  auto HF=[&](int s){return bars+(2*RS+s)*8;}; auto HE=[&](int s){return bars+(2*RS+HS+s)*8;};\n  auto QR=[&](int b){return bars+(2*RS+2*HS+b)*8;}; auto QE=[&](int b){return bars+(2*RS+2*HS+2+b)*8;};\n  KB_STAMP(0,0);\n  if(tid==0)'))+_SB3+'" ::: "memory");   \n  if(tid<2*RS+2*HS+4)mb_init(bars+tid*8,tid<RS?128:tid<2*RS?384:tid<2*RS+HS?128:tid<2*RS+2*HS?256:tid<2*RS+2*HS+2?(KB_CPREP?256:128):256);\n'+_SY289+'    int w=0;\n'+_SB492+_SX269+_SB166+_SY22+_SY249+_SY22+((_SB73+_SY191+'sb;unsp[lane]=nsp;\n    if(reuse_meta && blockIdx.x==0 && lane<units){auto* meta='+_SB28+'ws+int64_t(gridDim.x+32)*128*36);meta[lane]=sb;meta[32+lane]=nsp;}\n    const int c=blockIdx.x;\n'+_SX487+"""
    const bool hit=lane<units && w>0 && U<g1 && U+w>g0;
    const unsigned m=__ballot_sync(0xffffffff,hit);
    if(hit) {
      const int s0=__popc(m&((1u<<lane)-1));
      const int s=KB_REV ? __popc(m)-1-s0 : s0;
      seg[s]=make_int4(lane,int(max(g0,(long long)U)-U),int(min(g1,(long long)U+w)-U),sb+(c-cf));
    }
    int rc=hit?int(min(g1,(long long)U+w)-max(g0,(long long)U)):0;
"""+_SY2+'for(int d=16;d;d>>=1)rc+=')+_SP1+'rc,d);\n    if(lane==0){misc[0]=__popc(m);misc[1]=rc;}\n  }\n'+_SX21+_SB278+"""  const float ks=*p.ks, vs=*p.vs;
  const float kinv=1.f/ks,vinv=1.f/vs;
  struct UInfo { int u,b,pair,seq,ntl,a,e,slot; };
  auto uinfo=[&](int s) {
    const int4 sg=seg[s];
    """+_SY508+"""
    x.a=sg.y; x.e=sg.z; x.slot=sg.w; return x;
  };
  auto qprep=[&](int s,int t0,int nt,int barid) {
    const UInfo x=uinfo(s);
    const int buf=s&1, me=tid-t0;
    uint8_t* qs=sm+Q_OFF+buf*8192;
    __half* ns=reinterpret_cast<__half*>(sm+NEW_OFF+buf*4096);
    float2* angles="""+_SY32+('sm+ANG_OFF+buf*2048);\n'+_SX276+'      float sn,cs;'+_SB319+_SB95+'\n    }\n'+_SP273+('\n    for(int r=me>>2;r<128;r+=nt>>2) {\n      const int c=me&3,hp=r>>6,jr=r&63,j=jr>>3,h=x.pair*16+hp*8+(jr&7);\n'+_SP42+'in=qkv+(int64_t(x.b)*8+j)*p.stride+h*64+c*16;\n      const uint4 qr[2]={*'))+_SX1+r"""in),*"""+_SX1+('in+8)};\n'+_SP42+'q'))+_SX18+(('qr);\n'+_SP518)+_SB1+'qb[d]);ss+=xv[d]*xv[d];}\n')))+_SB524+(('        const float q0='+_SX2+r"""xv[2*d])),q1="""+_SX2+(('xv[2*d+1]));\n        '+_SY116+'qs+r*64+(c^((r>>1)&3))*16+2*d)=cvt_f32x2_e4m3(q0,q1);\n      }\n    }\n    if(x.e==x.ntl+1 && '+_SX211+'me>>2,c=me&3,j=r>>1,hp=r&1;\n      const int64_t tok=int64_t(x.b)*8+j;\n')+_SX172+_SX475+_SB489+'\n      '))+_SX430+('      const uint4 vr[2]={*'+_SX1+r"""vi),*"""+_SX1+('vi+8)};\n'+_SP42+'k'))+_SX18+'kr);\n'+_SP42+'v'+_SX18+(('vr);\n'+_SB500+'\n      uint16_t k8s[8],v8s[8];\n'+_SP518)+_SB1+'kb[d]);ss+=xv[d]*xv[d];}\n'))+_SB524+(('        const uint16_t k8=cvt_f32x2_e4m3(xv[2*d]*kinv,xv[2*d+1]*kinv);\n        const uint16_t v8=cvt_f32x2_e4m3('+_SB1+r"""vb[2*d])*vinv,"""+_SB1+('vb[2*d+1])*vinv);\n        k8s[d]=k8;v8s[d]=v8;\n        '+_SB512+('        '+_SY116+_SP26+'ns)+1024+(hp*8+j)*64+c*16+2*d)=v8;   \n      }\n      const uint32_t* kw='+_SX5+'32_t*>(k8s);\n      const uint32_t* vw='+_SX5+'32_t*>(v8s);\n      *'))+_SP2+'kc+off)=make_uint4(kw[0],kw[1],kw[2],kw[3]);\n      *'+_SP2+"""vc+off)=make_uint4(vw[0],vw[1],vw[2],vw[3]);
    }
  };
  struct Cur { int s,t,e; };
  auto cur_at=[&](int k) {   
    Cur x{0,0,0};
    for(int s=0;s<nseg;++s){const int4 sg=seg[s];const int len=sg.z-sg.y;if(k<len){x.s=s;x.t=sg.y+k;x.e=sg.z;return x;}k-=len;}
    x.s=nseg;return x;
  };
  auto entry=[&](const UInfo& x,int t,int key) {   
    const int pos=t*128+key;
    return (t<x.ntl && pos<x.seq) ? pt[int64_t(""")+_SX438+'};\n#if KB_OVL\n  static_assert(KB_CPREP && KB_PRE2,"KB_OVL needs consumer prep and both prologue segments");\n'+_SY499+_SP451+_SP461+'\n      else indices[i]=0;\n    }\n    '+_SY156+'" ::: "memory");   \n  } else {\n'+_SX275+'\n    '+_SY16+(('    '+_SB12+"""1,384;" ::: "memory");
    if(tid>=256 && nseg>0){mb_arrive(QR(0));if(nseg>1)mb_arrive(QR(1));}
    KB_STAMP(12,256);
  }
#else
  if(nseg>0) {
    for(int i=tid;i<RS*128;i+=512) {
      const int k=i/128;
      int e=0;
      if(k<ntot){const Cur cu=cur_at(k);e=entry(uinfo(cu.s),cu.t,i%128);}
      indices[i]=e;
    }
    qprep(0,0,512,0);
    if(KB_PRE2 && nseg>1)qprep(1,0,512,0);
  }
""")+_SX21+'  ')+_SY16+(_SX21+('#endif\n  KB_STAMP(1,0);\n  if'+_SX51+'0){'+_SP19+'300+8]=nseg;'+_SP19+'300+9]=ntot;\n    unsigned smid;asm("mov.u32 %0, %%smid;" : "=r"(smid));'+_SP19+"""300+10]=smid;}
  constexpr int QS0=KB_PRE2?2:1;   
  auto qr_need=[&](int s){return KB_OVL ? true : s>=QS0;};
  auto qr_par=[&](int s){return KB_OVL ? (s>>1)&1 : ((s-QS0)>>1)&1;};
  if(tid<128) {
    """))+_SX10+_SP165+_SX285+'\n'+_SX471+'      int rslot=0,rph=0;\n      for(int k=0;k<ntot;++k) {\n        if(k>=RS)mb_wait(RE(rslot),rph^1);\n        if(k==0){'+_SX245+(('producers_sync();}\n        if'+_SX51+'0 && k<8)'+_SP19+'300+700+2*k'+_SY11+'\n        const int slot=rslot;\n        if(cu.t<x.ntl) {\n')+_SX169+'          if(p.page==1 && kb+127<x.seq) {\n            const int key0=tid>>3,c=tid&7;\n'+_SX456+_SX479+'   \n            const int* ix=indices+(k%(2*RS))*128+key0;\n'+_SB254+_SP511+'\n#if KB_EVF\n            const uint64_t pol=0x12F0000000000000ull;   \n'))+_SX549+_SX511+'" :: "r"(kd+it*1024), "l"(kbp+off), "l"(pol) : "memory");\n'+_SX511+'" :: "r"(vd+it*2048), "l"(vbp+off), "l"(pol) : "memory");\n            }\n#else\n'+_SX549+(r"""              """+_SP13+_SB442+r"""              """+_SP13+_SP443+'            }\n#endif\n          } else {\n'+_SY2+'        '+_SY43+'              const int e=tid+128*it,key=e>>3,c=e&7,pos=kb+key;\n              const bool valid=pos<x.seq;\n'+_SP267+_SY448+'              '+_SX93+'x.pair*128+c*16;\n              '+_SP50+'32768+(c>>2)*8192'+_SY248+('              '+_SP50+'32768+16384+key*128+((c^(key&7))*16)),vc+off,valid,0);\n            }\n          }\n'))+_SY549+((_SP455+'\n            else *dst=0;\n          }\n          ')+_SB20+'" :: "r"(RF(slot)) : "memory");\n        } else {\n          if(qr_need(cu.s))mb_wait(QR(cu.s&1),qr_par(cu.s));\n          const uint8_t* nk=sm+NEW_OFF+(cu.s&1)*4096;\n')+_SY549+((_SY186)+_SX438+'        }\n#pragma unroll 1\n          '+_SY43+'            '+_SB235+'            '+_SX92+(('nk+(hp*8+key)'+_SY217+'            *')+_SP2+'sm+slot*32768+hp*8192'+_SB78+'\n            const uint4 v8=key<8 ? *'+_SX1+'nk+1024+(hp*8+key)'+_SY217+'            *'+_SP2+'sm+slot*32768+16384+key*128+((c^(key&7))*16))=v8;\n          }\n          ')+_SY16+(('          producers_sync();mb_arrive(RF(slot));\n        }\n        if'+_SX51+'0 && k<256)'+_SP19+'300+300+k'+_SY11+'\n        if'+_SX51+'0 && k<8)'+_SP19+'300+701+2*k'+_SY11+"""
        if(++rslot==RS){rslot=0;rph^=1;}
        if(++cu.t==cu.e && cu.s+1<nseg){cu=cur_at(k+1);x=uinfo(cu.s);if(cu.s==1)KB_STAMP(15,0);}
        if(k+RS+1<ntot){if(++pf.t==pf.e){pf=cur_at(k+RS+1);px=uinfo(pf.s);}}
      }
    }
    KB_STAMP(2,0);
""")+_SY400)+_SB14+'128;");\n  } else if(tid<256) {\n    '+_SX10+"""%0;" :: "n"(KB_CV));
if(nseg>0) {
Cur cu=cur_at(0); UInfo x=uinfo(0);
int rslot=0,rph=0,hslot=0,hph=0;
for(int k=0;k<ntot;++k) {
if(k>=HS)mb_wait(HE(hslot),hph^1);
mb_wait(RF(rslot),rph);
uint8_t* half=sm+RAW_BYTES+hslot*32768;
{
const int ln=tid&31, wv=(tid-128)>>5, mr=ln&7, g=ln>>2, t=ln&3;
const uint32_t rx=smem_u32(sm+rslot*32768+16384)+uint32_t((32*wv+(ln>>3)*8+mr)*128+(mr<<4));
const uint32_t vt=smem_u32(half);
const uint32_t sel0=g<4?0x6420u:0x7531u, sel1=g<4?0x7531u:0x6420u;
const int dd0=2*g+(g>=4), dd1=2*g+(g<4);
const uint32_t b00=vt+uint32_t(128*dd0+(((2*wv)^(dd0&7))<<4)+4*t), b10=vt+uint32_t(128*dd1+(((2*wv)^(dd1&7))<<4)+4*t);
const uint32_t b01=vt+uint32_t(128*dd0+(((2*wv+1)^(dd0&7))<<4)+4*t), b11=vt+uint32_t(128*dd1+(((2*wv+1)^(dd1&7))<<4)+4*t);
vt_step<0"""+_SX39+'vt_step<1'+_SX39+'\nvt_step<2'+_SX39+'vt_step<3'+_SX39+'\nvt_step<4'+_SX39+'vt_step<5'+_SX39+'\nvt_step<6'+_SX39+'vt_step<7'+_SX39+'\n}\n'+_SY16+"""mb_arrive(HF(hslot));
mb_arrive(RE(rslot));
if(!KB_CPREP && cu.t==seg[cu.s].y && cu.s+1<nseg && cu.s+1>=QS0) {
const int s1=cu.s+1;
if(s1>=2)mb_wait(QE(s1&1),((s1-2)>>1)&1);
qprep(s1,128,128,9);
"""+_SY16+"""mb_arrive(QR(s1&1));
}
if(++rslot==RS){rslot=0;rph^=1;}
if(++hslot==HS){hslot=0;hph^=1;}
if(++cu.t==cu.e && cu.s+1<nseg){cu=cur_at(k+1);x=uinfo(cu.s);}
}
}
KB_STAMP(3,128);
"""+_SY88+_SB14+r"""128;");
} else {
"""+_SB14+(('%0;" :: "n"(KB_CN));\n    const int ct=tid-256;\n    const int hp'+_SB15+'ct>>7,0);\n    const int w'+_SB15+'(ct>>5)&3,0),g=lane>>2,t=lane&3;\n')+_SY276+'    float s[64],o[32];\n    uint32_t pp[4][4] = {};   \n'+_SY2+'for(int z=0;z<64;++z)s[z]=0;\n'+_SY2+'for(int z=0;z<32;++z)o[z]=0;\n    '+_SP285+'    uint32_t qf[8];\n    ')+_SX248+(('    int rs_=0,rp_=0,hs_=0,hq_=0;\n    UInfo x{};\n    int sbuf=0;\n    const uint8_t* qs=sm+Q_OFF;\n    const __half* ns'+_SP62+'__half*>(sm+NEW_OFF);\n    auto load_q=[&]() {\n      const int rl=w*16+g,rh=rl+8;\n      const uint8_t* qb=qs+hp*4096;\n')+_SY2+'  for(int k2=0;k2<2;++k2) {\n'+_SY2+('    for(int h=0;h<2;++h) {\n          const int d=32*k2+16*h+4*t;\n          qf[4*k2+2*h]=*'+_SX5+'32_t*>(qb+rl*64+(((d>>4)^((rl>>1)&3))<<4)+(d&15));\n          qf[4*k2+2*h+1]=*'+_SX5+'32_t*>(qb+rh*64+(((d>>4)^((rh>>1)&3))<<4)+(d&15));\n        }\n'+_SB129+'score=[&](float (&s)[64],int slot_) {\n')))+_SX531+_SX384+'    };\n    auto pv=[&](int hslot_) {\n'+_SY536+'      uint64_t ds[4];\n#pragma unroll\n'+_SP75+'st<4;++st)ds[st]=desc(vb)+uint64_t(2*st);\n#pragma unroll\n'+_SP75+'st<4;++st)asm volatile("" : "+l"(ds[st]) :: "memory");\n      fence();\n      mma4_pv8(o,pp,ds,1);\n'+_SB551+'    auto score_pv=[&](float (&s)[64],int slot_,int hslot_) {   \n'+_SX531+_SY536+(('      uint64_t dv[4];\n#pragma unroll\n'+_SP75+'st<4;++st)dv[st]=desc(vb)+uint64_t(2*st);\n#pragma unroll\n'+_SP75+'st<4;++st)asm volatile("" : "+l"(dv[st]) :: "memory");\n')+_SX384+(_SX122+'\n'))+_SB551+((('    auto mask'+_SB52+') {\n      const bool own=tl==x.ntl;\n      const int kb=tl*128;\n      if(own || kb+127>=x.seq) {\n')+_SY2+'    for(int n=0;n<16;++n) {\n'+_SY2+_SP11+'z<4;++z) {\n            const int key=8*n+2*t+(z&1),pos=kb+key;\n            const bool ok=own ? key<8 && key<=((z<2)?2*w:2*w+1) : pos<x.seq;\n            if(!ok)s[4*n+z]=-INFINITY;\n'+_SB75+_SB129+'softmax'+_SB52+',float2& alpha) {\n      mask(s,tl);\n      float xls[4],xhs[4];\n'+_SY2+'  for(int n=0;n<16;++n) {\n        if(n<4){xls[n]=fmaxf(s[4*n],s[4*n+1]);xhs[n]=fmaxf(s[4*n+2],s[4*n+3]);}\n        else'+_SB350+_SB508+'      }\n      '+_SB309+'      '+_SP310+'      '+_SB205+'\n      float al=1.f,ah=1.f;\n      '+_SY305+'      if(changed) {\n        xl=fmaxf(xl,')+_SP1+r"""xl,1));xl=fmaxf(xl,"""+_SP1+'xl,2));\n        xh=fmaxf(xh,'+_SP1+r"""xh,1));xh=fmaxf(xh,"""+_SP1+('xh,2));\n'+_SY509+'\n        al=nl>ml?ex2(ml-nl):1.f;ah=nh>mh?ex2(mh-nh):1.f;\n        ml=nl;mh=nh;\n      }\n      '+_SP283+'\n'))+_SP523+(('        '+_SY315+'        '+_SX313)+_SX139+(('      }\n      ll=ll*al+(sls[0]+sls[1])+(sls[2]+sls[3]);lh=lh*ah+(shs[0]+shs[1])+(shs[2]+shs[3]);\n      '+_SX123+'    };\n    auto spec_exps_sum'+_SB52+',float& sl,float& sh) {\n      mask(s,tl);\n')+_SB158))+_SP523+(_SX139+(_SB490+'        if(st<4){sls[st]=l;shs[st]=hi;}\n'+_SB276))+_SY553+(('    auto scalar_scores'+_SB52+""") {   
      const int kb=tl*128;
      const bool own=tl==x.ntl;
      const int r0=w*16+g;
      const uint8_t* qlo=qs+hp*4096+r0*64;
      const uint8_t* qhi=qlo+8*64;
      const int sw=(r0>>1)&3;
""")+_SY2+'  for(int i=0;i<32;++i) {\n        '+_SY322+'        const uint8_t* kr=nullptr;\n        if(own){if(key<8)kr='+_SX5+'8_t*>(ns)+(hp*8+key)*64;}\n        else if(pos<x.seq) {\n'+_SP457+_SX451+_SY503+'\n')+_SY609+'auto redo_tile'+_SB52+',float2& alpha) {\nconst float inv=1.f/score_scale;\nconst float ol=ml,oh=mh;\n'+_SP530+(('if(__any_sync(0xffffffff,!fin)){scalar_scores(s,tl);\nif(VERIFY_TIMELINE && p.tl && lane==0)atomicAdd(reinterpret'+_SX67+'*>(p.tl)+int64_t(blockIdx.x)*12300+18,1ull);}\nsoftmax(s,tl,alpha'+_SY205+'64]) {   \n')+_SB225)+_SB541+((_SB129+'pack_sum=[&](float (&s)[64],float& sl,float& sh) {   \n      float sls[4],shs[4];\n')+_SB225)+_SB541+'        const float l=(s[8*st]+s[8*st+1])+(s[8*st+4]+s[8*st+5]),h=(s[8*st+2]+s[8*st+3])+(s[8*st+6]+s[8*st+7]);\n        if(st<4){sls[st]=l;shs[st]=h;}\n        else{sls[st-4]+=l;shs[st-4]+=h;}\n'+_SY553+_SB165+_SP570+((_SY2+(_SB66+'\n        if(alpha.x!=1.f){o[4*n]*=alpha.x;o[4*n+1]*=alpha.x;}\n        if(alpha.y!=1.f){o[4*n+2]*=alpha.y;o[4*n+3]*=alpha.y;}\n'+_SB129+"""adv_r=[&](){if(++rs_==RS){rs_=0;rp_^=1;}};
    auto adv_h=[&](){if(++hs_==HS){hs_=0;hq_^=1;}};
    int ktile0_=0;
    for(int si=0;si<nseg;++si) {
      x=uinfo(si);
      sbuf=si&1;
      if(KB_CPREP && si>=QS0) {
        qprep(si,256,256,10);
        """))+_SY16+((('        '+_SB12+'0,256;" ::: "memory");\n        mb_arrive(QR(sbuf));\n      } else if(si>=QS0)mb_wait(QR(sbuf),qr_par(si));\n      qs=sm+Q_OFF+sbuf*8192;\n      ns'+_SP62+"""__half*>(sm+NEW_OFF+sbuf*4096);
      load_q();
#if KB_WARM
      if(si==0) {
#pragma unroll
  """)+_SP11+'z<64;++z){s[z]=1.f;asm volatile("" : "+f"(s[z]));}\n        float2 a2;redo_tile(s,x.ntl,a2);pack_p(s);rescale(a2);\n        ml=-INFINITY;mh=-INFINITY;ll=0;lh=0;\n#pragma unroll\n  '+_SP11+"""z<32;++z)o[z]=0;
      }
#endif
      const int count=x.e-x.a;
      const int ktile_=ktile0_;ktile0_+=count;   
      KB_EV(si,0);
      mb_wait(RF(rs_),rp_);KB_EV(si,1);score(s,rs_);
      wait<0>();mb_arrive(RE(rs_));adv_r();
      {float2 alpha;softmax(s,x.a,alpha);pack_p(s);}
      KB_EV(si,2);
      if(si==1)KB_STAMP(14,256);
"""+_SY253+'      '+_SP67+' {\n'+_SX516+_SB125+'1+2*j);\n        if(!hf_ok_)mb_wait(HF(hs_),hq_);\n'+_SB125+'2+2*j);\n        score_pv(s,rs_,hs_);wait<1>();\n'+_SP119+_SY495+_SX485+'\n        wait<0>();\n'+_SP120+"""
        bool redo=false;
        pack_p(s);
        for(int it_=0;;++it_) {   
          if(!excess)break;
"""+_SB516+'\n          if(it_>1){redo=true;break;}   \n          float pl=0.f,ph=0.f;\n#pragma unroll\n'+_SP28+'n<16;++n){pl=fmaxf(pl,fmaxf(s[4*n],s[4*n+1]));ph=fmaxf(ph,fmaxf(s[4*n+2],s[4*n+3]));}\n          pl=fmaxf(pl,')+_SP1+r"""pl,1));pl=fmaxf(pl,"""+_SP1+'pl,2));\n          ph=fmaxf(ph,'+_SP1+r"""ph,1));ph=fmaxf(ph,"""+_SP1+('ph,2));\n          if(__any_sync(0xffffffff,!(pl<0x1p127f && ph<0x1p127f))){redo=true;break;}   \n'+_SP259+_SP494+'\n          const float fl=__int_as_float((127-kl)<<23),fh=__int_as_float((127-kh)<<23);\n#pragma unroll\n'+_SP28+'n<16;++n){s[4*n]*=fl;s[4*n+1]*=fl;s[4*n+2]*=fh;s[4*n+3]*=fh;}\n'+_SY2+_SP11+'z<32;'+_SY19+'\n#pragma unroll\n'+_SP28+'n<8;'+_SP286+'}\n          ll*=fl;lh*=fh;ml+=float(kl);mh+=float(kh);\n'+_SP251+'          pack_sum(s,sl,sh);\n'+_SX489+'\n        }\n        float2 alpha=make_float2(1.f,1.f);\n        if(redo){redo_tile(s,x.a+j,alpha);pack_p(s);rescale(alpha);\n'+_SX251+'}\n        else {ll+=sl;lh+=sh;}\n        adv_r();adv_h();\n'+_SB255+"""      }
      KB_EV(si,7);
      mb_wait(HF(hs_),hq_);KB_EV(si,8);pv(hs_);
      wait<0>();mb_arrive(HE(hs_));adv_h();
      KB_EV(si,9);
""")))+_SP570+((('      float l2=ll,h2=lh;\n      l2+='+_SP1+r"""l2,1);l2+="""+_SP1+r"""l2,2);
      h2+="""+_SP1+r"""h2,1);h2+="""+_SP1+('h2,2);\n      float* part=ws+int64_t(x.slot)*128*36;\n      if(t==0){part[rlo*36]=ml;part[rlo*36+1]=l2;part[rhi*36]=mh;part[rhi*36+1]=h2;}\n'+_SY2+(_SB66+'\n        *'))+_SY8+_SB19+'part+rlo*36+4)+8*n+2*t)='+_SP3+'o[4*n],o[4*n+1]);\n        *'+_SY8+_SB19+'part+rhi*36+4)+8*n+2*t)='+_SP3+('o[4*n+2],o[4*n+3]);\n      }\n#pragma unroll\n'+_SP11+"""z<32;++z)o[z]=0;
      ml=-INFINITY;mh=-INFINITY;ll=0;lh=0;
      mb_arrive(QE(sbuf));
      KB_EV(si,10);
      if(si==0)KB_STAMP(4,256);
    }
    KB_STAMP(5,256);KB_STAMP(11,384);
"""))+_SY400)+_SX10+'128;");\n  }\n'+_SX21+"""#else
  if(threadIdx.x==0)asm volatile("trap;");
#endif
}
template<bool REUSE_META>
"""+_SB285+' if(vmg==0){DL_PDL_ENTRY();}else if(vmg==2)'+_SB3+r"""" ::: "memory");"""+_SB8+(('  const '+_SY80+',warp=tid>>5;\n  const '+_SB25+'qkv=p.qkv;\n')+_SX400+_SB452)+_SY22+_SP250+_SY22+(_SB73+'const int sbv=sinc-nsp_;\n'+_SB259+'}\nconst int b=u/pairs,pair=u%pairs;\n'))+_SB294+('const __nv_bfloat162 gt=*'+_SX3+_SY150+'const float vs=*p.vs;\n'+_SX6+r"""
if(vmg==1)"""+_SB3+(('" ::: "memory");\nif constexpr(REUSE_META) {\nconst auto* meta'+_SP62+"""unsigned*>(ws+int64_t(kbgrid+32)*128*36);
sb=meta[u];nsp=meta[32+u];
}
const float* rowp=ws+(int64_t(sb)*128+r)*36;
float2 f[KB_MF];
""")+_SP0+'q=0;q<KB_MF;++q) {\nf[q]=make_float2(0.f,0.f);\nif(q<nsp)f[q]='+_SP4+r"""__ldcg(""")+_SX3+('rowp+int64_t(q)*128*36+4)+lane));\n}\nfloat mk0=-INFINITY,lk0=0.f,mx=-INFINITY;\nif(lane<nsp){const float2 ml=__ldcg('+_SP14+'rowp+int64_t(lane)*128*36));mk0=ml.x;lk0=ml.y;}\nmx=mk0;\nfor(int k=lane+32;k<nsp;k+=32)mx=fmaxf(mx,__ldcg(rowp+int64_t(k)*128*36));\n'))+_SY554+'const float wk0=lane<nsp?ex2(mk0-mx):0.f;\nfloat den=lk0*wk0;\nfor(int k=lane+32;k<nsp;k+=32){const float2 ml=__ldcg('+_SP14+'rowp+int64_t(k)*128*36));den+=ml.y*ex2(ml.x-mx);}\n'+_SP556+((('float a0=0.f,a1=0.f;\n'+_SY2+('  for(int q=0;q<KB_MF;++q){const float wq'+_SB15+'wk0,q);a0+=f[q].x*wq;a1+=f[q].y*wq;}\n      for(int k=KB_MF;k<nsp;++k) {\n        const float wkk=k<32 ? __shfl_sync(0xffffffff,wk0,k&31) : ex2(__ldcg(rowp+int64_t(k)*128*36)-mx);\n        const float2 g2='))+_SP4+r"""__ldcg(""")+_SX3+(("""rowp+int64_t(k)*128*36+4)+lane));
        a0+=g2.x*wkk;a1+=g2.y*wkk;
      }
      a0*=vs/den;a1*=vs/den;
      float ss=a0*a0+a1*a1;
"""+_SY2+'  for(int off=16;off;off>>=1)ss+=')+_SP1+('ss,off);\n      '+_SY72+('      const float xo=a0'+_SP121))+_SB1+'gt.x));\n      const float yo=a1'+_SP121+_SB1+r"""gt.y));
      *"""+_SY8+'out+tok*p.hq*64+h*64+2*lane)='+_SP3+'xo,yo);\n#endif\n}\n} \nvoid verifykb')+_SP27+'\n                  torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,\n                  torch::Tensor out, '+_SP435+'\n                  int64_t hq, int64_t hkv, int64_t page, double theta, '+_SP212+') {\n  verify_m218::Params p{};\n  '+_SX144+'\n  p.loc=loc.data_ptr<int64_t>();p.pt=pt.data_ptr<int32_t>();p.kc='+_SP26+'kc.data_ptr());\n  '+_SY240+r"""  p.out="""+_SX17+((';p.ws=ws.data_ptr<float>();\n  p.ctr='+_SB28+'ctr.data_ptr());p.hq=hq;p.hkv=hkv;p.page=page;\n  p.lg_page=(page>0 && (page&(page-1))==0)?int(std::log2(double(page))):-1;\n  p.max_pages=pt.size(1);p.window=0;p.splits=1;p.stride=qkv.size(-1);p.balanced=0;\n  p.theta=theta;p.qscale=qscale;p.smscale=smscale;p.tl=timeline.numel()?reinterpret'+_SX67+'*>(timeline.data_ptr()):nullptr;\n  ')+_SB138+'  static bool configured=false;\n'+_SY514)+_SY1+_SX8+"""    configured=true;
  }
  p.units=seq.numel()*(hkv/2);
  p.coop=1;
  int sm_count=0;
  """+_SY504+'  int fold_blocks=0;\n  '+_SB16+'fold_blocks,verifykb_m218::merge<false>,256,0));\n  bool reuse_meta=(p.units*128+7)/8>sm_count*fold_blocks;\n'+_SX474+_SY4+r"""));
  {   
    """+_SP18+'(p.units*128+7)/8);'+_SB58+'cfg.stream='+_SY4+';\n    '+_SP10+'{};attr.id='+_SP6+_SY245+'    '+_SB171+'\n    const char* vmg_e=getenv("DL_VMG");const int vmg=vmg_e?atoi(vmg_e):VMG_DEF;\n    if(reuse_meta)'+_SX9+'fg,verifykb_m218::merge<true>,p,sm_count,vmg));\n    '+_SX510+'\n  }\n}\n'+_SB167+_SP206+';\n  '+_SB62+'coop,cudaDevAttrCooperativeLaunch,int(dev)));\n'+_SP254+_SP309+_SY1+_SX8+'  '+_SB16+(('active,verifykb_m218::kernel,512,'+_SX8+'  return coop && active>=1 ? sm_count : 0;\n}\n')+_SX54+_SB26+_SX61+'#include <math_constants.h>\nnamespace atrs_m218 {\n'+_SP225+"""const float* part;
const float* vs;
__nv_bfloat16* out;
int hq, hk, stride;
};
"""+_SX234+(('float y; asm("ex2'+_SY207+'y) : "f"(x)); return y;\n}\n')+_SY6+'rcp(float x) {\nfloat y; asm("rcp'+_SY207+'y) : "f"(x)); return y;\n}\n'+_SB0+'float2 half2(unsigned v) {\nreturn __half22float2(*'+_SY41+'&v));\n}\n'+_SB0+'float2 bf2(unsigned v) {\nreturn '+_SP4+r"""*"""+_SY8+'&v));\n}\ntemplate<int G> '+_SB0+"""int reverse_group(int group) {
if constexpr(G==1) return 0;
else return __brev(unsigned(group)) >> (32-__builtin_ctz(G));
}
template<int STEP,int G,int D>
"""+_SY0+'scatter(float (&v)[D],int group) {\nif constexpr(STEP<G) {\nconstexpr int N=D/STEP, HALF=N/2, MASK=(32/G)*STEP;\nconst bool upper=(group&STEP)!=0;\n'+_SP0+'i=0;i<HALF;++i) {\nfloat keep=upper?v[i+HALF]:v[i];\nfloat send=upper?v[i]:v[i+HALF];\nv[i]=keep+'+_SP1+'send,MASK);\n}\nscatter<STEP*2,G,D>(v,group);\n}\n')+_SB400+(_SP5+"""WARPS*32) void merge(Params p) { DL_PDL_ENTRY();
static_assert(S%G==0 && G<=16 && (G&(G-1))==0);
constexpr int R=16*L, HR=8*L, N=S/G, COLS=32/G, D=2*G;
int lane=threadIdx.x&31,warp=threadIdx.x>>5;
int group=lane/COLS,col=lane%COLS;
int row=blockIdx.x*WARPS+warp, pair=blockIdx.y,b=blockIdx.z;
int unit=b*(p.hk/2)+pair;
int head=row/HR,hr=row%HR,j=hr/8,h=pair*16+head*8+hr%8;
int outcol=col*D+2*reverse_group<G>(group);
const auto* gp=p.qkv+(size_t(b)*L+j)*p.stride+(p.hq+2*p.hk)*64+h*64+outcol;
unsigned gatebits;
float scale;
"""+_SY15+'u32 %0,[%1];" : "=r"(gatebits) : "l"(gp) : "memory");\n'+_SY15+'f32 %0,[%1];" : "=f"(scale) : "l"(p.vs) : "memory");\nfloat2 gate=bf2(gatebits);\nif constexpr(EARLY_GATE) {\n')))+_SB552+('#if __CUDA_ARCH__>=900\n'+_SX6+('\n#endif\nfloat ms[N],ls[N],values[N][D];\n'+_SP226+("""const int split=i*G+group;
const float* base=p.part+(size_t(unit)*S+split)*R*(LAYOUT!=0 || L==8?34:66);
const __half* hp;
if constexpr(LAYOUT!=0) {
const float* headbase=base+head*HR*34;
const float2 stats=*"""+_SP14+'headbase+HR*32+hr*2);\nms[i]=stats.x;ls[i]=stats.y;\nhp'+_SP62+'__half*>(headbase)+hr*64+(LAYOUT==2?0:col*D);\n} else if constexpr(L==8) {\nconst float2 stats=*'+_SP14+'base+row*34);\nms[i]=stats.x;ls[i]=stats.y;\nhp'+_SP62+'__half*>(base+row*34+2)+col*D;\n} else {\nms[i]=base[row];ls[i]=base[R+row];\nif constexpr(D>=4) {\n'+_SP0+'d=0;d<D;d+=4) {\nfloat4 v=*'+_SX4+'base+2*R+row*64+col*D+d);\nvalues[i][d]=v.x;values[i][d+1]=v.y;values[i][d+2]=v.z;values[i][d+3]=v.w;\n}\n} else {\nfloat2 v=*'+_SP14+"""base+2*R+row*64+col*D);
values[i][0]=v.x;values[i][1]=v.y;
}
}
if constexpr(LAYOUT!=0 || L==8) {
unsigned packed[D/2];
if constexpr(LAYOUT!=0 && D>=8) {
"""+_SP0+'d=0;d<D/2;d+=4) {\nuint4 v=*'+_SX1+_SP354+'packed[d+2]=v.z;packed[d+3]=v.w;\n}\n} else if constexpr(D>=4) {\n'+_SP0+('d=0;d<D/2;d+=2) {\nuint2 v=*'+_SX5+'2*>('+_SP354+'\n}\n} else packed[0]='+_SX104+'unsigned*>(hp+(LAYOUT==2?((col*D)^((hr&7)*8)):0));\n'))+_SY225+"""float2 v=half2(packed[d/2]);
values[i][d]=v.x;values[i][d+1]=v.y;
}
}
}
"""+_SP226+'asm volatile("" :: "f"(ms[i]),"f"(ls[i]) : "memory");\n'+_SP0+'d=0;d<D;++d)asm volatile("" :: "f"(values[i][d]) : "memory");\n'+_SY367+_SP0+'step=1;step<G;step*=2)mx=fmaxf(mx,'+_SP1+'mx,COLS*step));\nfloat denom=0,v[D]={};\n'+_SP226+((_SP493+'const float z=w*ls[i];denom+=z;\nconst float weight=(LAYOUT!=0 || L==8)?z:w;\n')+_SP0+'d=0;d<D;++d)v[d]=fmaf(weight,values[i][d],v[d]);\n}\n'+_SP0+'step=1;step<G;step*=2)denom+='+_SP1+'denom,COLS*step);\nscatter<1,G,D>(v,group);\nfloat f=scale*rcp(denom),x=v[0]*f,y=v[1]*f;\nfloat ss=fmaf(x,x,y*y);\n'+_SP0+'step=16;step;step/=2)ss+='+_SP1+(_SP320+'if constexpr(!EARLY_GATE) {\n'))))+_SB552+(((r"""auto out="""+_SP3+'(x*norm)*gate.x,(y*norm)*gate.y);\n*'+_SY8+'p.out+((size_t(b)*L+j)*p.hq+h)*64+outcol)=out;\n')+_SB400+("""cudaError_t launch(Params p,int batch,cudaStream_t stream,bool pdl) {
auto k=merge<L,S,G,WARPS,LAYOUT,EARLY_GATE>;
cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(16*L/WARPS,p.hk/2,batch);
cfg.blockDim=dim3(32*WARPS);cfg.stream=stream;
"""+_SP10+'{};\nif(pdl){attr.id='))+_SP6+(('\n'+_SX462)+_SY134+('}\nvoid rs_merge_run(torch::Tensor qkv,'+_SB202+_SX354+' {\natrs_m218::Params p{(const __nv_bfloat16*)qkv.data_ptr(),part.data_ptr<float>(),vs.data_ptr<float>(),'+_SP111+'int(hq),int(hk),int(qkv.size(-1))};\nconst auto stream='))+_SY4+((';const int batch=qkv.size(0);\ncudaError_t status=cudaErrorInvalidValue;\nif(length==1 && splits==4'+_SB82+'1,4,2,8,1'+_SB81+'\nif(length==1 && splits==8'+_SB82+'1,8,2,8,1'+_SB81+'\nif(length==1 && splits==16'+_SB82+'1,16,2,8,1'+_SB81+'\nif(length==8 && splits==8'+_SB82+'8,8,2,4,0'+_SB81+'\n')+_SB459+'C10_CUDA_CHECK(status);\n}\n'))
for _old,_new in(('  return ok;\n}',('  return ok;\n}\n'+_SY52+'>')),(_SP276+'  const int pairs=p.hkv/2;',(_SP276+'  const int page=PAGE1?1:p.page, lg_page=PAGE1?0:p.lg_page;\n  const int hk=TP8?2:p.hkv, hq=TP8?16:p.hq;\n  const int pairs=hk/2;')),('    const int c=blockIdx.x;\n'+_SX487,('    const int c=blockIdx.x;\n    const float reciprocalG=__frcp_rn(__int2float_rn(G));\n    const long long g0=c<G?kb_div_exact(static'+_SX67+'>(c)*T,unsigned(G),T,reciprocalG):0;\n    const long long g1=c<G?kb_div_exact(static'+_SX67+'>(c+1)*T,unsigned(G),T,reciprocalG):0;')),(_SX172+_SX475+_SB489,(_SX172+(_SP42+'ki=qkv+tok*p.stride+hq*64+h*64+c*16;\n'+_SP42+'vi=qkv+tok*p.stride+(hq+hk)*64+h*64+c*16;'))),(((_SP42+'v')+_SX18+'vr);\n'+_SB500),((_SP42+'v')+_SX18+'vr);\n      const int64_t off=loc[tok]*int64_t(hk*64)+h*64+c*16;')),(_SB353+'.'+_SX186+' : 0;',(_SB353+_SP83+_SX130+'] : 0;')),('#if KB_OVL','#if KB_OVL\n  Cur prologue_pf; UInfo prologue_px;'),(_SY499+_SP451+_SP461,("""  if(tid<128) {
    if(nseg>0) {
      Cur first=cur_at(0); UInfo first_info=uinfo(first.s);
      for(int k=0;k<RS;++k) {
        const int i=k*128+tid;
        const int pos=first.t*128+tid;
        const bool valid=k<ntot && first.t<first_info.ntl && pos<first_info.seq;
        if(valid)"""+_SP81+'indices+i),pt+int64_t(first_info'+_SP83+'?pos>>lg_page:pos/page));')),('      else indices[i]=0;',('      else indices[i]=0;\n        if(k+1<RS && k+1<ntot && ++first.t==first.e) {\n          const int4 next=seg[++first.s];\n  '+_SB305+'        }\n      }\n      if(RS<ntot && ++first.t==first.e) {\n        const int4 next=seg[++first.s];\n'+_SB305+'      }\n      prologue_pf=first;prologue_px=first_info;')),('    '+_SX10+_SP165+_SX285,('    '+_SX10+_SP165+_SX285+'\n#if KB_OVL\n      Cur pf=prologue_pf; UInfo px=prologue_px;\n#else')),('      Cur pf=cur_at(min(RS,ntot)); UInfo px=uinfo(min(pf.s,nseg-1));',(_SX471+'#endif')),(_SX169+'          if(p.page==1 && kb+127<x.seq) {',(_SX169+'          if(page==1 && kb+127<x.seq) {')),(_SB254+_SP511,(_SB254+'            const uint32_t rs=uint32_t(hk*64);')),(_SP267+_SY448+'              '+_SX93+'x.pair*128+c*16;',(_SP267+('              const int64_t row=valid ? ('+_SY214+'age+(lg_page>=0 ? pos&(page-1) : pos%page)) : 0;\n              const int64_t off=row*int64_t(hk*64)+x.pair*128+c*16;'))),(_SP95+_SP455,(_SP95+('            if(pf.t<px.ntl && pos<px.seq) '+_SP81+'dst),pt+int64_t(px'+_SP83+_SX130+');'))),((_SP95+(_SY186+'x.'+_SX186+' : 0;')),(_SP95+(_SY186+'x'+_SP83+_SX130+'] : 0;'))),('        else if(pos<x.seq) {\n'+_SP457+_SX451+_SY503,('        else if(pos<x.seq) {\n          const int ent=pt[int64_t(x'+_SP83+_SX130+'];\n          const int64_t row='+_SY214+'age+(lg_page>=0 ? pos&(page-1) : pos%page);\n          kr=kc+row*int64_t(hk*64)+x.pair*128+hp*64;')),(_SY514+_SY1+_SP47,(('  if(!configured) {\n    '+_SB2+_SX216)+_SY1+_SX8+_SY516+_SY1+_SX8+_SB154+_SY1+_SP47)),(_SX474+_SY4+'));',('  void* args[]={&p,&reuse_meta};\n  void* entry;\n'+_SX472+'\n  else if(page==1)entry='+_SY104+'kb_m218::kernel<true,false>);\n  else entry='+_SY104+'kb_m218::kernel<false,false>);\n'+_SB271+_SY4+'));')),((_SB167+(_SP206+';')),(_SB167+(_SP206+',active_page1=0,active_tp8=0;'))),(_SP254+_SP309+_SY1+_SX8+'  '+_SB16+'active,verifykb_m218::kernel,512,'+_SX8+'  return coop && active>=1 ? sm_count : 0;',(_SP254+'  '+_SB2+_SX216+_SY1+_SX8+_SY516+_SY1+_SX8+_SB154+_SY1+_SX8+'  '+_SB16+'active,'+_SX216+'512,'+_SX8+'  '+_SB16+'active_page1,verifykb_m218::kernel<true,false>,512,'+_SX8+'  '+_SB16+'active_tp8,'+_SP20+'>,512,'+_SX8+'  return coop && active>=1 && active_page1>=1 && active_tp8>=1 ? sm_count : 0;')),):
 assert AT_CUDA_SRC.count(_old)==1,_old;AT_CUDA_SRC=AT_CUDA_SRC.replace(_old,_new)
del _old,_new
for _old,_new in(('#pragma unroll\n'+_SP11+'z<32;++z)o[z]=0;',('#pragma unroll\n'+_SP11+'z<36;++z)o[z]=0;')),(_SB68+'      float l2=ll,h2=lh;\n      l2+='+_SP1+'l2,1);l2+='+_SP1+'l2,2);\n      h2+='+_SP1+'h2,1);h2+='+_SP1+'h2,2);',('#pragma unroll\n'+_SP11+'z<36;'+_SY19+'\n      const float l2=o[32],h2=o[34];')),('        if'+_SX51+'256 && ktile_+j<256)'+_SP19+'300+32+ktile_+j'+_SY11,(_SB255+'        ++j;')),(_SX251+'}\n        else {ll+=sl;lh+=sh;}',(_SX251+'}')),(_SP251+'          pack_sum(s,sl,sh);\n'+_SX489,(_SP251+'          pack_p(s);\n          excess=__any_sync(0xffffffff,p8_over(pp)!=0u);')),('#pragma unroll\n'+_SP28+'n<8;'+_SP286+'}',('#pragma unroll\n'+_SP28+'n<9;'+_SP286+'}')),(_SY2+_SP11+'z<32;'+_SY19,(_SY2+_SP11+'z<36;'+_SY19)),('          if(!excess)break;\n'+_SB516,'          if(!excess)break;\n          if(__any_sync(0xffffffff,p8_nan(pp)!=0u)){redo=true;break;}'),('        bool redo=false;\n        pack_p(s);','        bool redo=false;'),(_SP120,((_SP120+'\n')+_SY474+'          if(__builtin_expect(excess,0)){why_=1;break;}\n          adv_r();adv_h();\n  '+_SB255+'          if(++j>=count)break;\n        }\n        if(why_==0)break;\n        if(why_==2) {\n  '+_SX516+'  '+_SB125+'1+2*j);\n          if(!hf_ok_)mb_wait(HF(hs_),hq_);\n  '+_SB125+'2+2*j);\n          score_pv(s,rs_,hs_);wait<1>();\n  '+_SP119+'          spec_exps_sum(s,x.a+j);\n                    wait<0>();\n  '+_SP120+'\n'+_SY474+'        }')),(((_SP119)+_SY495+_SX485),(_SP119+'          spec_exps_nm(s);')),((_SY253+('      '+_SP67+' {')),(_SY253+'      int jm_=x.seq/128-x.a;asm volatile("" : "+r"(jm_));\n      for(int j=1;j<count;) {\n        bool excess=false;int why_=0;\n        for(;;) {\n          if(j>=jm_){why_=2;break;}')),('#pragma unroll\n  '+_SP11+'z<32;++z)o[z]=0;',('#pragma unroll\n  '+_SP11+'z<36;++z)o[z]=0;')),((_SP11+'z<32;'+_SY19+'\n'+_SY2+(_SB66)),(_SP11+'z<32;'+_SY19+'\n'+_SY2+'  for(int n=0;n<9;++n) {')),(_SB165+'#pragma unroll\n'+_SP11+'z<32;'+_SY19,(_SB165+'#pragma unroll\n'+_SP11+'z<36;'+_SY19)),(_SB276+_SP322+'      sh=(shs[0]+shs[1])+(shs[2]+shs[3]);',(_SB276+'      }\n    };\n'+_SP289+_SB158+_SP220+_SX139+'      }')),(_SX139+_SB490+'        if(st<4){sls[st]=l;shs[st]=hi;}\n        else{sls[st-4]+=l;shs[st-4]+=hi;}','        s[8*st]=a;s[8*st+1]=bb;s[8*st+2]=c;s[8*st+3]=d;s[8*st+4]=e;s[8*st+5]=f;s[8*st+6]=gg;s[8*st+7]=h;'),(_SB158+'      float sls[4],shs[4];','      const float offl=ml,offh=mh;'),('    };\n    auto spec_exps_sum'+_SB52+',float& sl,float& sh) {',('    };\n    auto spec_exps_sum'+_SB52+') {')),(((_SX122+'\n')+_SY159+_SP11+'z<32;'+_SY19),((_SX122+'\n')+_SY159+_SP11+'z<36;'+_SY19)),('      commit();\n'+_SX122,'      commit();\n      mma4_pv72(o,pp,dv,1);'),(_SY258+_SB68+_SX262,(_SY258+'#pragma unroll\n'+_SP11+'z<36;'+_SY19+'\n'+_SY472)),(_SY159+_SP11+'z<32;'+_SY19,(_SY159+_SP11+'z<36;'+_SY19)),('      fence();\n      mma4_pv8(o,pp,ds,1);','      fence();\n      mma4_pv72(o,pp,ds,1);'),(_SB68+_SX262,('#pragma unroll\n'+_SP11+'z<36;'+_SY19+'\n'+_SY472)),(_SY2+'for(int z=0;z<32;++z)o[z]=0;',(_SY2+'for(int z=0;z<36;++z)o[z]=0;')),(_SY276+'    float s[64],o[32];',(_SY276+'    float s[64],o[36];')),('    '+_SX10+'%0;" :: "n"(KB_CV));',('    '+_SX10+'%0;" :: "n"(KB_CV));\n'+_SB464+'      *'+_SP2+_SY261)),(('    '+_SY37+(_SB188+'r"(add));')),('    '+_SY37+_SY265+_SP16+'mma4_pv72(float (&d)[36], const uint32_t (&a)[4'+_SB41+'4], int add) {\n  asm volatile(\n    '+_SX78+'56,0; setp.eq.u32 yes,0,0;\\n"\n'+_SY157+_SP7+',%32,%33,%34,%35}, {%36,%37,%38,%39}, %52, p, 1, 1;\\n"\n'+_SY157+_SP7+',%32,%33,%34,%35}, {%40,%41,%42,%43}, %53, yes, 1, 1;\\n"\n'+_SY157+_SP7+',%32,%33,%34,%35}, {%44,%45,%46,%47}, %54, yes, 1, 1;\\n"\n'+_SY157+_SP7+',%32,%33,%34,%35}, {%48,%49,%50,%51}, %55, yes, 1, 1;\\n"\n'+_SP481+_SP164+_SP335+', "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])\n    '+_SY37+_SY265+'}\n'+_SY7+'p8_over(const uint32_t (&pp)[4][4]) {\n'+_SB521+'    for(int z=0;z<4;++z)a|=pp[i][z]+0x02020202u;\n  return a&0x80808080u;\n}\n'+_SY7+'p8_nan(const uint32_t (&pp)[4][4]) {\n'+_SB521+_SP272+'  return a&0x80808080u;')),(_SY254+'  constexpr int CO=(C>>2)*8192+(C&3)*2048;',(_SY254+'  constexpr int CO=(C>>2)*9216+(C&3)*2048;')),):
 assert AT_CUDA_SRC.count(_old)==1,_old;AT_CUDA_SRC=AT_CUDA_SRC.replace(_old,_new)
del _old,_new
for _old,_new in((_SP259+_SP494,(_SP259+'          const int kl=min(126,max(0,((__float_as_int(pl)>>23)&255)-127+KB_RBD)),kh=min(126,max(0,((__float_as_int(ph)>>23)&255)-127+KB_RBD));')),('        xh=fmaxf(xh,'+_SP1+'xh,1));xh=fmaxf(xh,'+_SP1+'xh,2));\n'+_SY509,('        xh=fmaxf(xh,'+_SP1+'xh,1));xh=fmaxf(xh,'+_SP1+'xh,2));\n        const float nl=xl>ml?xl+float(KB_ORG0):ml,nh=xh>mh?xh+float(KB_ORG0):mh;')),(_SP272+'  return a&0x80808080u;\n}',(_SP272+"""  return a&0x80808080u;
}
#endif
#ifndef KB_RBD
#define KB_RBD 0
#endif
#ifndef KB_ORG0
#define KB_ORG0 3""")),):
 assert AT_CUDA_SRC.count(_old)==1,_old;AT_CUDA_SRC=AT_CUDA_SRC.replace(_old,_new)
del _old,_new
AT_CPP_SRC=((('void at'+_SY65+'at'+_SY202+');\n')+_SP411+_SB367+_SX413+('int64_t attn_workspace_floats(int64_t units, int64_t G, int64_t L);'+_SY345+';\nvoid verify'))+_SP27+_SY236+r"""verify64"""+_SP27+_SY236+r"""verify_small"""+_SP27+_SY236+r"""producer"""+_SP55+';\nint64_t producer_capacity(int64_t c);\nvoid legacy_medium'+_SP55+';\nint64_t legacy_medium_capacity(int64_t c);\nint64_t resident_capacity(int64_t c);\nvoid resident_run('+_SY27+_SX41+','+_SX41+',torch::Tensor,'+_SY82+'int64_t,'+_SB208+'void old_medium'+_SP55+';\nint64_t old_medium_capacity(int64_t c);\nint64_t snode2_active_ctas(int64_t c);'+_SY419+r""";
void verifykb"""+_SP27+_SP431+_SP435+(' int64_t hq, int64_t hkv, int64_t page, double theta, '+_SP212+');\nint64_t verifykb_ok(int64_t dev);\nvoid rs_merge_run(torch::Tensor qkv,'+_SB202+_SX354+';\nvoid at_set_pdl2(int64_t on);\nvoid at_set_policy(int64_t v);'))
MOE_V73_CUDA_SRC=_SY530+'constexpr int ITEM_CODE_BYTES = 16384, ITEM_BYTES = 18432;\nconstexpr int KCH = 32, RT_A = 32, RT_B = 16, ITEMS_A = 1024, EXPERT_ITEMS = 1536;\nconstexpr int KCI = 128;\n'+_SP368+'constexpr int NWARP = MOE_W8 ? 8 : 16;\nconstexpr int SPW = NCONS / NWARP;\n'+_SP540+"""#ifndef MF_SCALE
#define MF_SCALE 1
#endif
#ifndef MF_HOT_MIN
#define MF_HOT_MIN 5
"""+_SY556+_SP553+"""#ifndef EARLYG
#define EARLYG 0
#endif
#ifndef WIDE_MFL
#define WIDE_MFL 1
#endif
#define MF_SM ((((MOE_PAIR && !MOE_GATHER && !MOE_WIDE) || (MOE_WIDE && WIDE_MFL && MOE_TMA)) && !MOE_WG && !MOE_W8 && !MOE_TINY) ? MF_SCALE : 0)
"""+_SP532+'#ifndef HOTSW\n#define HOTSW 1\n#endif\nconstexpr int SC_ITEM_BYTES = MF_DUP ? 8192 : 4096;\n'+_SX544+'constexpr int BROW = 272;\n#ifndef MOE_S2\n#define MOE_S2 0\n#endif\n'+_SX535+'constexpr int ROW_BYTES = 256;\n'+_SX529+_SB554+'constexpr int WGH_BOX = 64;\nconstexpr uint32_t WGH_BYTES = 16u * WGH_BOX * 16u;\n'+_SP611+(_SY0+('mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n#if MOE_TMA\n'+_SY453+'#endif\n}\n'))+_SX605+((_SY0+r"""tma_load_3""")+_SX440+'uint32_t bar) {\n'+_SP29+'.tensor.3d'+_SX57+', {%2, %3, %4}], [%5'+_SP248+'c2), "r"(bar) : "memory");\n}\n')+_SY626+(((_SY413+(_SY0+'dequant8(uint32_t w, uint32_t spair'))+_SP425+(_SX331))+_SY597+((('a[0] = *'+_SX20+'&r0);\n')+_SB174)+_SX3+(('&a1), sg8);\na[1] = *'+_SX20+'&r1);\n')+_SP175)+_SX3+(('&a2), sg);\na[2] = *'+_SX20+'&r2);\n')+_SX175)+_SX3+('&a3), sg8);\na[3] = *'+_SX20+'&r3);\n}\n#else\n')))+_SB603+r"""#endif
"""+_SP619+(('struct LaneOff {\nuint32_t code, scale, lb1, lb4, lb2, rawscale, rawsc;\n};\n'+_SB0+'LaneOff lane_offsets(int w, int lane) {\nLaneOff o;\n')+_SX585+(('o.lb1'+_SB107+'lane >> 3) * 16);\no'+_SY335+'o.lb2'+_SB107+'(lane >> 3) & 1) * 16);\no.rawscale = ITEM_CODE_BYTES + w * 128 + lane * 4;\no.rawsc'+_SP356+'return o;\n}\n')+_SX28)+_SY413+_SB413)+_SB555+(('{\nconst uint4 cw = lds128_a(st + o.code + 0);\nconst uint4 sw'+_SP82+'0);\n')+_SX368)+_SX161+_SP401+_SX527+_SY50+'32'+_SP38+'32'+_SX42+_SP533+'ldmatrix_x4(lb1 + 64'+_SX40+'\n'+_SX161+_SY50+'64'+_SP38+'64'+_SX42+_SY527+_SY50+'96'+_SP38+'96'+_SX42+_SP538+(('{\nconst uint4 cw = lds128_a(st + o.code + 512);\nconst uint4 sw'+_SP82+'16);\n')+_SY368)+_SX161+_SX401+_SX527+_SY50+'160'+_SP38+'160'+_SX42+_SP533+'ldmatrix_x4(lb1 + 192'+_SX40+'\n'+_SX161+_SY50+'192'+_SP38+'192'+_SX42+_SY527+_SY50+'224'+_SP38+'224'+_SX42+_SP538+((r"""}
#else
"""+_SB413+(('#if MF_LOCAL\nsct -= (sct - st) * 0;\nconst int lane = threadIdx.x & 31;\nuint32_t raw;\n'+_SX165+'" : "=r"(raw) : "r"(st + o.rawscale));\n#if MF_DUP\nuint32_t f[4];\n')+_SX0+'q=0; q<4; ++q) f[q] = prmt(raw, 0u, 0x4040u + q*0x0101u) * 16u + SCALE_BASE2;'))+_SP56+("""%2,%3,%4};" :: "r"(sct+o.scale+(lane&3)*16), "r"(f[0]),"r"(f[1]),"r"(f[2]),"r"(f[3]) : "memory");
#else
const uint32_t f0 = prmt(raw, 0u, 0x4140u) * 16u + SCALE_BASE2;
const uint32_t f1 = prmt(raw, 0u, 0x4342u) * 16u + SCALE_BASE2;
asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sct+o.scale+(lane&3)*8), "r"(f0),"r"(f1) : "memory");
#endif
__syncwarp();
#endif
"""+_SX398+('#if MOE_HELPER || MF_LOCAL\nconst uint4 s0 = lds128_a(sct + o.scale), s1'+_SP82+'16);\n#if MF_DUP\nconst uint4 s2'+_SP82+'32), s3'+_SP82+'48);\n#endif\n#else\n(void)sct;\n'+_SP203+'rawsc);\n#endif\n')))+_SB555+_SX0+'j = 0; j < 8; ++j) {\n'+_SX523+"""#if MF_DUP
const uint4 fs = j < 2 ? s0 : j < 4 ? s1 : j < 6 ? s2 : s3;
mf_dequant(word_of(j < 4 ? c0 : c1, j & 3), word_of(fs, 2*(j&1)), word_of(fs, 2*(j&1)+1), a);
#elif MOE_HELPER || MF_LOCAL
dequant8(word_of(j < 4 ? c0 : c1, j & 3), word_of(j < 4 ? s0 : s1, j & 3), a);
#else
frag_step(c0, c1, sc, j, a);
#endif
"""+_SX567+_SP620+_SB368+'CUtensorMap tm_x, tm_in;\n'+_SY540+'constexpr int PART_TILES = PART_SLOTS * 48;\n'+_SB531+_SB611+'const int slot = r / S.ra, off ='+_SB341+'q = r - na, nbm = (n - S.ntail) * S.rb;\nif (q < nbm) {\nconst int slot = q / S.rb, off = q - slot * S.rb;\n'+_SY550+'const int o0 = q - nbm, ts = o0 / S.rbt, off = o0 - ts * S.rbt, kg = off / RT_B, rt = off - kg * RT_B;\n'+_SP528+"""ItemId d;
const int TA = S.nsl * ITEMS_A;
d.phase = code >= TA;
const int x = d.phase ? code - TA : code;
const int tile = x >> 5;
d.kc = x & 31;
d.slot = d.phase ? (tile >> 4) : (tile >> 5);
d.rt = d.phase ? (tile & 15) : (tile & 31);
d.gid = d.phase ? S.nsl * RT_A + tile : tile;
return d;
"""+_SY531+_SB0+'uint64_t wg_desc_sw128(uint32_t saddr) {\nreturn (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\n'+_SY7+'sw128_off(int j) { return (uint32_t)((j >> 2) * 8192 + (j & 3) * 32); }\n'+_SY625+('uint32_t full0, const LaneOff& o'+_SY71+('expr int GK = 2;\nconstexpr uint32_t lbo = WGH_BOX * 16;\nuint32_t A[2][GK][4];\n'+_SB381+(_SX0+'h = 0; h < PAIR; ++h) {\nconst uint32_t st = smem0 + s * STAGE + h * (STAGE / PAIR);\n'+_SY194+';\nconst uint64_t d0 = HOTSW ? wg_desc_sw128(rows) : wg_desc(rows, lbo, 128);\nconst uint4 c0 = lds128_a(st + o.code), c1 = lds128_a(st + o.code + 512), sc = lds128_a(st + o.rawsc);\n'+_SX0+'g = 0; g < 8 / GK; ++g) {\n'+_SX0+'q = 0; q < GK; ++q) frag_step(c0, c1, sc, GK * g + q, A[g & 1][q]);\nwg_fence();\n'+_SX0+("""q = 0; q < GK; ++q) wg_mma<NT * 8>(&acc[0][0], A[g & 1][q], wgx_desc_add(d0, (HOTSW ? sw128_off(GK * g + q) : 2 * (GK * g + q) * lbo) >> 4));
wg_commit();
wg_wait<1>();
}
}
wg_wait<0>();"""+_SB51+_SP125+' + 8 * MAX_STAGES);\nif (++s == stages) { s = 0; ph ^= 1u; }\n'))))+_SY533+_SP203+'rawsc);\n'+_SB539+'wg_mma<NT * 8>(&acc[0][0], a[j & 1], HOTSW ? wg_desc_sw128(rows + sw128_off(j)) : wg_desc(rows + 2 * j * lbo, lbo, 128));\n'+_SX526+'if (NT >= wg_nt_min) { run_range_wgh<NT>(count, s, ph, stages, STAGE, smem0, full0, o, lane, acc); return; }\n'+_SY545+'if (NT >= MF_HOT_MIN && NT >= wg_nt_min) {\n'+_SB534+((_SB333+', (MF_LOCAL ? (MOE_WIDE ? '+_SY130+'/ PAIR - SC_ITEM_BYTES : sc0)'+_SY333+'(MOE_WIDE ? '+_SY130+'- SC_ITEM_BYTES : sc0) : ')+_SP168+'\n')+_SB561+_SX626+r"""template <int NT>
"""+_SY0+_SP517+_SX626+_SP414+'const int chunk = (args.stage_bytes / PAIR - ITEM_BYTES) / RB;\n'+_SY525+r"""#pragma unroll 1
"""+_SY607+_SY615+((_SB9+'THREADS, MOE_WIDE ? 1 : 2) moe_stream_kernel'+_SX7+'Args args) {\n#if MOE_WIDE\n#else\n')+_SX32+'uint8_t smem[];\n#endif\n')+_SP613+(_SX459+'\nuint8_t* loc8 = tab;\nint16_t* route_tok = reinterpret_cast<int16_t*>(tab + ((R + 15) & ~15));\n'+_SP497+(_SP347+'(R + 15) & ~15) + 4 * ((R + 7) & ~7));\n'))+_SX613+'mbar_init(ready0 + 8 * s, 1u);\n'+_SY551+((_SB94+_SP260)+_SB378+r"""__syncthreads();
""")+_SP604+': (MOE_WGHOT && '+_SX347+'? (int)WGH'+_SY340+_SX607+(('if ('+_SX347+'{\nif (lane == 0) {\nif (bad) tma_load_1d')+_SY17+' + ITEM_BYTES, args.bank, WGH_BYTES, full0 + 8 * st);\nelse if (HOTSW) {\ntma_load_3d'+_SY17+' + ITEM_BYTES, &args.tm_x, 0, route00, kc0 + i, full0 + 8 * st);\ntma_load_3d'+_SY17+' + ITEM_BYTES + 8192, &args.tm_x, 64, route00, kc0 + i, full0 + 8 * st);\n}\nelse tma_load_4d'+_SY17+' + ITEM_BYTES, &args.tm_x, 0, route00, 0, kc0 + i, full0 + 8 * st);\n')+_SX606+('#if MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8\nif (rnd > 0'+_SY56+_SB57+_SB288+_SY184+'s,\n'+_SX515+'if (!skip_w)'+_SB143+'early_sbase + sub * (STAGE / PAIR),\n'+_SX518+"""}
__syncwarp();
#endif
#if MOE_TMA && MOE_GATHER && !MOE_WIDE && !MOE_OPTS && !MOE_W8
const bool early_g = EARLYG && i0 < range_size(S, code0);
if (early_g) {
if (rnd > 0"""+_SY56+'const uint32_t early_sb = smem_u32(smem + s * STAGE);\n'+_SB288+'if (!skip_w) {\nmbar_expect_tx(full0 + 8 * s, PAIR * (uint32_t)ITEM_BYTES);'+_SB143+('early_sb + sub * (STAGE / PAIR), '+_SX518+"""}
}
__syncwarp();
}
#else
const bool early_g = false;
#endif
"""))+_SY611+_SY567+_SP567+_SY526+'const bool hot = ((wsl.n + 7) >> 3) >= 5 && ((wsl.n + 7) >> 3) >= hot_min;\nif (hot) rbytes = WGH_BYTES;\n'+_SY612+_SY567+_SY555+((_SP453+'if (rnd > 0 && !issued_early')+_SY56+(_SX493+_SX502+'\n#if MOE_TMA\nif (lane == 0 && early_g && i == i0) '+_SY184+'s, PAIR * (tx - '+_SX106+'));\n'+_SB507))+_SY619+(('if (lane == 0) {\nif (HOTSW) {\ntma_load_3d(sbase'+_SP39+_SB214+' 0, wsl.route'+_SY216+'\ntma_load_3')+_SB56+(('8192'+_SB214+' 64, wsl.route'+_SY216+'\n} else {\ntma_load_4d(sbase'+_SP39+_SB214+'\n')+_SY493+'}\n}\n}\n'))+_SP615+('for (int base = 0; base < wsl.n * 16; base += 32) {\nconst int q = base + lane, rr = min(q >> 4, wsl.n - 1);\nconst __nv_bfloat16* rrow'+_SY18+('\n'+_SX13+' reinterpret'+_SX67+'>(rsrc), rr));\nif (q < wsl.n * 16) '+_SX205+'rr * BROW + (q & 15) * 16, rrow + (q & 15) * 8);\n}\n'))+_SY603+'__shared__ int tb_cnt[NWARP][NLOCAL];\n'+_SP601+'#if !MOE_WG && !MOE_W8\n'+_SP603+r"""*"""+_SP2+'args.xn + ((size_t)(vt >> 4) * args.rcap + r) * RPITCH + (vt & 15) * 8) = vv[h];\n'+_SB601+_SY95+'\n'+_SB618+_SB291+(('#if MOE_S2\nelse if (NT == 3) '+_SX56+'#else\n')+_SP236+r"""#endif
""")+_SB303+'#elif MOE_S2\nelse '+_SX56+_SB293+_SY468+_SP568+r"""}
"""+_SX600+'__shared__ float red[2 * NCONS * 16], sq[16];\n'+_SB609+'const bool onebar = (args.mode_hi & 256) != 0;\n'+_SX617+'if (PH == 0 && total > 0 && args.pre_w) {\n'+_SB620+_SP341+'16 ? red[lane] : 0.f;\n'+_SB543+'const uint4 wraw = *'+_SX1+'args.pre_w + tid * 8);\n'+_SB526+r"""*"""+_SP2+'rows + tid * 16) = res;\n__syncthreads();\n} else if (PH == 0 && total > 0) {\n'+_SY535+'for (int r = begin, kk = 0; r < end; r += stride, ++kk) {\n'+_SX541+'if (onebar) __syncthreads();\n'+_SY606+'const int rb = onebar ? (kk & 1) * (NCONS * 16) : 0;\nif ((lane & 3) == 0) {\nfloat* rw = red + rb + '+_SX83+';\n'+_SP542+'gt += red[rb + w * 16 + tid * 2];\nup += red[rb + w * 16 + tid * 2 + 1];\n'+_SB532+('} else if (onebar) {\nif (warp == 0) {\nfloat s2 = 0.f;\nif (lane < 16) {\nconst int ri = (lane & 7) * 2 + (lane'+_SB432+'rb + w * 16 + ri];\nconst int col = st * 16 + lane;\nconst float y'+_SB4+_SP428+(r"""2 = y * y;
}
"""+_SX0+('d = 8; d; d >>= 1) s2 += '+_SY25+' s2, d);\nif (lane == 0) atomicAdd(args.sumsq + route0, s2);\n}\n')))+_SP617+'if (!onebar) '+_SX49+'}\ntemplate <int PH>\n'+_SX624+_SP126+'args.pre_w) {\nif (warp < n) {\nuint8_t* row = rows + warp * 8208;\nfloat ss = 0.f;\n'+_SY552+('const __nv_bfloat162* hx = '+_SX3+((r"""&raw);
"""+_SX0+'q = 0; q < 4; ++q) { const float2 f2 = '+_SP4+'hx[q]); ss += f2.x * f2.x + f2.y * f2.y; }\n}\n')+_SP397+'const float rstd = rsqrtf(ss * (1.f / H) + args.pre_eps);\n'))+_SY552+(r"""const uint4 wraw"""+_SY36+'pre_w + c * 8);\nconst __nv_bfloat162* hx = '+_SX3+'&raw);\nconst __nv_bfloat162* wh = '+_SX3+_SB434+(r""";
"""+_SB53+r"""const float2 f2 = """+_SP4+r"""hx[q]), wf = """+_SP4+r"""wh[q]);
ob[q] = """+_SP3+'f2.x * rstd * (1.f + wf.x), f2.y * rstd * (1.f + wf.y));\n}\n*'+_SP2+'row + c * 16) = res;\n'+_SY29+r"""}
"""))+_SY600+(('constexpr int ONE_THREADS = 640;\nconstexpr int ONE_NB = 4;\nconstexpr int ONE_EXTRA = 32768;\n'+_SY0+"""one_unit(int u, int nsl, int& ph, int& sl, int& st) {
const int ta = nsl * STRIPS_A;
if (u < ta) { ph = 0; sl = u / STRIPS_A; st = u - sl * STRIPS_A; }
else { ph = 1; const int v = u - ta; sl = v / STRIPS_B; st = v - sl * STRIPS_B; }
}
"""+_SY0+'fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;\\n" ::: "memory"); }\n'+_SY0+('red_release_cta_shared(unsigned* p, unsigned v) {\nasm volatile("red'+_SX126+'add.u32 [%0], %1;\\n" :: "r"(smem_u32(p)), "r"(v) : "memory")'))+_SB92+'ld_acquire_cta_shared(const unsigned* p) {\nunsigned v;\nasm volatile("ld'+_SY126+'u32 %0, [%1];\\n" : "=r"(v) : "r"(smem_u32(p)) : "memory")'+_SB35+(('one_release_warp(const unsigned* rel_a, const unsigned* rel_b, const unsigned* rel_fin,\nint* doneA, int* doneB, int lane) {\nunsigned sa0 = 0, sa1 = 0, sb = 0;\nwhile (true) {\nconst unsigned fin'+_SB116+'fin);\nconst unsigned a0'+_SB116+'a + lane), a1'+_SB116+'a + lane + 32);\nconst unsigned b'+_SB116+'b + lane);\nconst bool any = '+_SP208+"""a0 != sa0 || a1 != sa1 || b != sb);
if (any) {
fence_acq_rel_gpu();
if (a0 != sa0) atomicAdd(doneA + lane, (int)(a0 - sa0));
if (a1 != sa1) atomicAdd(doneA + lane + 32, (int)(a1 - sa1));
if (b != sb) atomicAdd(doneB + lane, (int)(b - sb));
sa0 = a0; sa1 = a1; sb = b;
} else if (fin) {
break;
} else {
__nanosleep(32);
}
}
}
""")+_SY6+r"""one_bf16r""")+_SP442+(('long long one_gt() { long long t; '+_SX188+')); return t; }\nconstexpr int ONE_NOMMA = 0, ONE_NOW = 0, ONE_TL = 0;\n')+_SB0+('unsigned one_sf_pair(unsigned word) {\nunsigned v;\n'+_SX520+('return v;\n}\n'+_SB9+'ONE_THREADS, 1) tiny_one1(Args args) {\nconst int ep = __ldcg(args.ticket) & 1;   \nint* const dA = args.doneA + ep * 64;\nint* const dB = args.doneB + ep * 64;\nconst bool early1 = '+_SB64+'(args.mode_hi & 16384);   \nif ('+_SB64+'!early1) DL_PDL_ENTRY();\n__shared__ int t_slot_e[TOPK], t_nsl, t_pdok;\n__shared__ uint32_t t_valid;\n'+_SY34+'uint64_t full[MAX_STAGES], empty[MAX_STAGES], rfull[ONE_NB], rempty[ONE_NB], irfull[4], irempty[2];\n__shared__ float red[ONE_NB][NCONS * 16];\n__shared__ unsigned rel_a[64], rel_b[32], rel_fin')))+_SY30+'buffer[];\nconst int ns = args.stages;\nuint8_t* xrow = buffer + ns * ITEM_BYTES;\nuint8_t* irow = xrow + 8192;\nconst __nv_bfloat16* nrow'+_SY18+r"""irow + 16384);
"""+_SB34+_SY428+"""int id_raw = 0;
int pdg_spins = 0;
if (lane < TOPK) {
if (early1) {
const long long spin0 = one_gt();
while (true) {
"""+_SP21+(r"""\n" : "=r"(id_raw) : "l"(args.topk_ids + lane) : "memory");
if (id_raw >= 0) break;
if (one_gt() - spin0 > 200000LL) __trap();
__nanosleep(20);
++pdg_spins;
}
} else id_raw = __ldg(args.topk_ids + lane);
}
const int e = lane < TOPK ? local_of(id_raw, start) : 255;
"""+_SP233+'const bool pdg_waited = '+_SP208+'pdg_spins > 0);\nif (lane == 0) t_pdok = early1 && pdg_waited;\n'+_SP395+((("""if (lane == 0) { t_nsl = __popc(valid); t_valid = valid; }
}
if (warp == 1) {
rel_a[lane] = 0; rel_a[lane + 32] = 0; rel_b[lane] = 0;
if (lane == 0) rel_fin = 0;
}
if (tid == 32) {
for (int i = 0; i < ns; ++i) {
mbar_init(smem_u32(full + i), MOE_TMA ? 1 : 32);
mbar_init(smem_u32(empty + i), NCONS * 32);
}
for (int i = 0; i < ONE_NB; ++i) {
mbar_init(smem_u32(rfull + i), NCONS * 32);
mbar_init(smem_u32(rempty + i), 1);
}
"""+_SP197+' mbar_init(smem_u32(irfull + i), MOE_TMA ? 1 : 32);\nfor (int i = 0; i < 2; ++i) mbar_init(smem_u32(irempty + i), NCONS * 32);\nfence_mbar_init();\n')+_SB6+('const int nsl = t_nsl, total = nsl * (STRIPS_A + STRIPS_B), G = gridDim.x;\nuint4 one_wpre ='+_SY81+'if (warp < NCONS && total > 0 && args.pre_w) one_wpre = __ldg('))+_SX1+("""args.pre_w) + tid);
if (early1 && warp > NCONS) DL_PDL_ENTRY();
const int dmode = args.mode;
long long* TL = (dmode & ONE_TL) ? reinterpret_cast<long long*>(args.part) + blockIdx.x * 128 : nullptr;
if (warp == NCONS) {
#if MOE_TMA
if (lane == 0) {
const uint64_t pol = policy_evict_first();
int s = 0, r = 0, ui = 0;
bool entered = !early1;
"""+_SY158+' u += G, ++ui) {\n'))))+_SY541+(r"""#pragma unroll
"""+_SX89+'if (r > 0 && !entered) { DL_PDL_ENTRY(); entered = true; }   \n'+_SX414+("""if (dmode & ONE_NOW) mbar_arrive(smem_u32(full + s));
else {
mbar_arrive_expect_tx(smem_u32(full + s), ITEM_BYTES);
tma_load_1d_hint(smem_u32(buffer + s * ITEM_BYTES), src + h * ITEM_BYTES, ITEM_BYTES, smem_u32(full + s), pol);
}
if (TL && h == 0 && ui < 30) TL[8 + 4 * ui] = one_gt();
if (++s == ns) { s = 0; ++r; }
}
}
if (!entered) DL_PDL_ENTRY();
}
#else
int s = 0, r = 0;
"""+_SY158+' u += G) {\n'))+_SY541+(_SX89+_SX414+(_SX72+('\ncp_async16(smem_u32(buffer + s * ITEM_BYTES + c * 16), src + h * ITEM_BYTES + c * 16);\n'+_SY120+"""smem_u32(full + s));
if (++s == ns) { s = 0; ++r; }
}
}
#endif
return;
}
if (warp == NCONS + 3) {
one_release_warp(rel_a, rel_b, &rel_fin, dA, dB, lane);
return;
}
if (warp == NCONS + 2) {
#if MOE_TMA
if (lane == 0) {
""")))+_SB533+((_SX0+'hh = 0; hh < 2; ++hh) {\n')+_SY444+(_SX16+('mbar_arrive_expect_tx('+_SY212+', 4096);\ntma_load_1d(smem_u32(irow + b * 8192 + hh * 4096), args.inter + (size_t)sl * I + hh * 2048, 4096,\n'+_SY212+""");
if (TL && bi < 14) TL[100 + 2 * bi + hh] = one_gt();
}
++bi;
}
}
#else
""")))+_SB533+('for (int hh = 0; hh < 2; ++hh) {\nif (lane == 0) '+_SY444+(('__syncwarp();\nfor (int c = lane; c < 256; c += 32)\ncp_async16(smem_u32(irow + b * 8192 + hh * 4096 + c * 16), args.inter + (size_t)sl * I + hh * 2048 + c * 8);\n'+_SY120+_SY212+""");
}
++bi;
}
#endif
return;
}
if (warp == NCONS + 1) {
for (int c = lane; c < H / 8; c += 32) cp_async16(smem_u32(nrow) + c * 16, args.norm_w + c * 8);
""")+_SX233+'__syncwarp();\nconst float g13 = lane < nsl ? args.gs13[t_slot_e[lane]] : 0.f;\nconst float g2 = lane < nsl ? args.gs2[t_slot_e[lane]] : 0.f;\nint it = 0;\n'+_SY158+' u += G, ++it) {\nconst int b = it & (ONE_NB - 1);\nconst uint32_t rpar = (uint32_t)(it / ONE_NB) & 1u;\n'+_SX224+(('const float gs = '+_SX13+""" ph ? g2 : g13, sl);
mbar_wait(smem_u32(rfull + b), rpar);
const float* rb = red[b];
float v = 0.f, v2 = 0.f;
if (!ph) {
if (lane < 8) {
""")+_SX0+'w = 0; w < NCONS; ++w) { v += rb[w * 16 + lane * 2]; v2 += rb[w * 16 + lane * 2 + 1]; }\n}\n} else if (lane < 16) {\nconst int ri = (lane & 7) * 2 + (lane >> 3);\n'+_SX0+('w = 0; w < NCONS; ++w) v += rb[w * 16 + ri];\n}'+_SB51+'mbar_arrive(smem_u32(rempty + b));\nif (!ph) {\nif (lane < 8) {\n'))+_SY414+(_SX191))+_SX19+(('}\nif (st == 0 && lane == 8) args.sumsq[sl] = 0.f;'+_SB51+"""red_release_cta_shared(rel_a + sl * 2 + (st >> 8), 1u);
} else {
float q = 0.f;
if (lane < 16) {
const int col = st * 16 + lane;
const float y = one_bf16r(v * gs) * (1.f + """)+_SB1+'nrow[col]));\nargs.ybuf[(size_t)sl * H + col] = y;\nq = y * y;\n}\n'+_SX0+(('m = 8; m; m >>= 1) q += '+_SY25+' q, m);\nif (lane == 0) red_add_f32(args.sumsq + sl, q);\n')+_SY96+'if (u + G >= total) { fence_acq_rel_gpu(); atomicAdd(dB + sl, 1); } else red_release_cta_shared(rel_b + sl, 1u);\n}\n}\nif (TL && lane == 0 && it < 30) TL[11 + 4 * it] = one_gt();\n}'+_SB51+'asm volatile("st'+_SX126+r"""u32 [%0], %1;\n" :: "r"(smem_u32(&rel_fin)), "r"(1u) : "memory");
const uint32_t valid = t_valid;
const float gate = lane < TOPK ? __ldg(args.topk_w + lane) : 0.f;
if (lane < nsl) while (ld_acquire(dB + lane) < STRIPS_B) __nanosleep(32);
__syncwarp();
if (TL && lane == 0) { TL[1] = one_gt(); TL[3] = it; }
"""+_SB450+_SP452+_SX166+'\nconst int col = c00 + (lane >> 4) * G * 16 + (lane & 15);\nconst bool on = col < H;\nfloat yv[TOPK]'))+_SX27+'\nyv[k] = (on && ((valid >> k) & 1u)) ? __ldcg(args.ybuf + (size_t)__popc(valid & ((1u << k) - 1u)) * H + col) : 0.f;\nfloat acc = 0.f'+_SX27+((' acc += '+_SX13+""" coef, k) * yv[k];
if (on) args.out[col] = __float2bfloat16(acc);
}
if (TL && lane == 0) TL[2] = one_gt();
__syncwarp();
if (blockIdx.x == 0) {   
for (int i = lane; i < 64; i += 32) { args.doneA[(ep ^ 1) * 64 + i] = 0; args.doneB[(ep ^ 1) * 64 + i] = 0; }"""+_SB51+"""*args.ticket = ep ^ 1;
}
return;
}
uint32_t pda[8][4];
const uint32_t pdb = smem_u32(buffer + ns * ITEM_BYTES + ONE_EXTRA) + (uint32_t)((warp * 8 * 32 + lane) * 16);
const bool pd = __all_sync(0xffffffffu, total > 0 && t_pdok != 0) && !(dmode & ONE_NOMMA);
if (pd) {
const LaneOff po = lane_offsets(warp, lane);
#pragma unroll
""")+_SX89+"""mbar_wait(smem_u32(full + h), 0);
const uint32_t packed = smem_u32(buffer + h * ITEM_BYTES);
const uint4 c0 = lds128_a(packed + po.code);
const uint4 c1 = lds128_a(packed + po.code + 512);
const uint4 sc = lds128_a(packed + po.scale);
"""+_SX226+r"""uint32_t a[4];
frag_step(c0, c1, sc, kk, a);
if (h == 0) asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(pdb + kk * 512), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
else { pda[kk][0] = a[0]; pda[kk][1] = a[1]; pda[kk][2] = a[2]; pda[kk][3] = a[3]; }
}
mbar_arrive(smem_u32(empty + h));
}
}
if (early1) DL_PDL_ENTRY();
if (total > 0 && args.pre_w) {
"""))+_SB620+'if (lane == 0) red[0][warp] = ss;\nconsumer_bar();\nfloat tot = lane < 16 ? red[0][lane] : 0.f;\n'+_SB543+'const uint4 wraw = one_wpre;\n'+_SB526+((r"""*"""+_SP2+'xrow + tid * 16) = res;\n} else if (total > 0) {\ncp_async16(smem_u32(xrow + tid * 16), args.x + tid * 8);\n')+_SX233+(_SP61+'if (TL && tid == 0) TL[0] = one_gt();\nconst LaneOff o = lane_offsets(warp, lane);\nuint32_t c_full = smem_u32(full), c_empty = smem_u32(empty), c_irfull = smem_u32(irfull), c_irempty = smem_u32(irempty);\nuint32_t c_rfull = smem_u32(rfull), c_rempty = smem_u32(rempty), c_buf = smem_u32(buffer)'+_SP124+"""_full), "+r"(c_empty), "+r"(c_irfull), "+r"(c_irempty), "+r"(c_rfull), "+r"(c_rempty), "+r"(c_buf));
const uint32_t xb = smem_u32(xrow + (lane >> 3) * 16 + warp * 256);
const uint32_t ib = smem_u32(irow + (lane >> 3) * 16 + warp * 256);
int s = 0, it = 0, bi = 0;
uint32_t par = 0;
int ns_sf = ns; asm volatile("" : "+r"(ns_sf));
const uint32_t c_red = smem_u32(&red[0]["""+_SX83+r"""]);
uint32_t o_code = o.code, o_raw = o.rawscale, xb_p = xb, ib_p = ib;
asm volatile("" : "+r"(o_code), "+r"(o_raw), "+r"(xb_p), "+r"(ib_p));
#define o_code_sf o_code
#define o_raw_sf o_raw
#define xb_sf xb_p
#define ib_sf ib_p
#define ONE_SF_WAIT(BAR, PAR) mbar_wait((BAR), (PAR))
#define ONE_SF_ITEM(SLOT, PAR, BB) { \
ONE_SF_WAIT((c_full + 8u * (uint32_t)(SLOT)), (PAR)); \
const uint32_t packed = (c_buf + (uint32_t)((SLOT) * ITEM_BYTES)); \
const uint4 c0 = lds128_a(packed + o_code_sf); \
const uint4 c1 = lds128_a(packed + o_code_sf + 512); \
uint32_t sw_q; \
"""+_SX165+(r"""" : "=r"(sw_q) : "r"(packed + o_raw_sf)); \
const uint32_t sp_lo = one_sf_pair(sw_q), sp_hi = one_sf_pair(sw_q >> 6); \
uint32_t bq[4]; \
_Pragma("unroll") \
for (int k = 0; k < 8; ++k) { \
uint32_t a[4]; \
if (!(k & 1)) ldmatrix_x4((BB) + k * 32"""+_SX40+' \\\nconst uint32_t sp = '+_SX13+r""" (k & 1) ? sp_hi : sp_lo, k >> 1, 4); \
dequant8(word_of(k < 4 ? c0 : c1, k & 3), sp, a); \
mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]); \
} \
mbar_arrive((c_empty + 8u * (uint32_t)(SLOT))); \
}
#define ONE_SF_END() { \
const int b = it & (ONE_NB - 1); \
if (it >= ONE_NB) ONE_SF_WAIT((c_rempty + 8u * (uint32_t)b), ((it / ONE_NB) - 1) & 1); \
""")))+_SX534+r"""s += 2; if (s == ns_sf) { s = 0; par ^= 1u; } \
}
#define ONE_SF_END4(B) { \
const int b = (B); \
if (rw4) ONE_SF_WAIT((c_rempty + 8u * (uint32_t)b), rpar4); \
"""+_SX534+('}\nint u0 = blockIdx.x;\nif (pd) {\nif (TL && tid == 0) TL[9] = one_gt();\n'+_SX138+r"""uint32_t bq[4];
"""+_SX226+'if (!(kk & 1)) ldmatrix_x4(xb + kk * 32'+_SX40+"""
const uint4 av = lds128_a(pdb + kk * 512);
mma_bf16(acc, av.x, av.y, av.z, av.w, bq[(kk & 1) * 2], bq[(kk & 1) * 2 + 1]);
}
if (TL && tid == 0) TL[10] = one_gt();
"""+_SX226+('if (!(kk & 1)) ldmatrix_x4(xb + 4096u + kk * 32'+_SX40+'\nmma_bf16(acc, pda[kk][0], pda[kk][1], pda[kk][2], pda[kk][3], bq[(kk & 1) * 2], bq[(kk & 1) * 2 + 1]);\n}\nif ((lane & 3) == 0) {\nred[0]['+_SX83+'] = acc[0];\nred[0]['+_SX83+""" + 1] = acc[2];
}
mbar_arrive(smem_u32(rfull + 0));
s = 2;
if (s >= ns) { s -= ns; par ^= 1u; }
it = 1;
u0 += G;
}
const int ta_sf = min(nsl * STRIPS_A, total);
int u = u0;
for (; u < ta_sf && ns_sf == 4 && (s != 0 || (it & 3) != 0); u += G, ++it) {
"""))+_SB549+"""if (ns_sf == 4) {
const uint32_t npar = par ^ 1u;
for (; u + 3 * G < ta_sf; u += 4 * G, it += 4) {
const bool rw4 = it >= ONE_NB;
const uint32_t rpar4 = (uint32_t)(((it >> 2) - 1) & 1);
"""+_SB157+' ONE_SF_ITEM(0, par, xb_sf) ONE_SF_ITEM(1, par, xb_sf + 4096u) ONE_SF_END4(0) }\n'+_SB157+' ONE_SF_ITEM(2, par, xb_sf) ONE_SF_ITEM(3, par, xb_sf + 4096u) ONE_SF_END4(1) }\n'+_SB157+' ONE_SF_ITEM(0, npar, xb_sf) ONE_SF_ITEM(1, npar, xb_sf + 4096u) ONE_SF_END4(2) }\n'+_SB157+' ONE_SF_ITEM(2, npar, xb_sf) ONE_SF_ITEM(3, npar, xb_sf + 4096u) ONE_SF_END4(3) }\n}\n}\nfor (; u < ta_sf; u += G, ++it) {\n'+_SB549+('for (; u < total; u += G, ++it) {\nconst uint32_t bb = ib_sf + (uint32_t)(bi & 1) * 8192u;\nfloat acc[4] = {0.f, 0.f, 0.f, 0.f};'+_SP446+')), (bi >> 1) & 1);\nONE_SF_ITEM(s, par, bb)'+_SP446+((""" + 1)), (bi >> 1) & 1);
ONE_SF_ITEM(s + 1, par, bb + 4096u)
mbar_arrive((c_irempty + 8u * (uint32_t)(bi & 1)));
++bi;
ONE_SF_END()
}
#undef ONE_SF_WAIT
#undef ONE_SF_ITEM
#undef ONE_SF_END
#undef ONE_SF_END4
#undef o_code_sf
#undef o_raw_sf
#undef xb_sf
#undef ib_sf
}
"""+_SY73+'\n')+_SP235))+_SP609+_SP235+_SP608+_SP235+_SX608+'return (size_t)((R + 15) & ~15) + 4 * (size_t)((R + 7) & ~7) + 3 * MAX_STAGES * sizeof(uint64_t);\n'+_SB548+'return '+_SX127+_SP355+_SX351+' + tables_bytes(R);\n'+_SY524+((_SY332+'16<1>));\n'+_SB2+'tiny_phase16<1>')+_SB37+'phase8_joined));\n'+_SB2+'tiny_phase8_joined'+_SB37+'phase8_joined_e));\n'+_SB2+'tiny_phase8_joined_e'+_SB37+'phase8<0>));\n'+_SB2+'tiny_phase8<0>'+_SB37+'phase8<1>));\n'+_SB2+'tiny_phase8<1>'+_SB37+'phase_single<0>));\n'+_SB2+'tiny_phase_single<0>'+_SB37+'one1));\n'+_SB2+'tiny_one1'+_SB37+'phase_single<1>));\n'+_SB2+'tiny_phase_single<1>'+_SB37+'phase8_three<0>));\n'+_SB2+'tiny_phase8_three<0>'+_SB37+((('phase8_three<1>));\n'+_SB2+'tiny_phase8_three<1>, ')+_SY24+r""",
""")+_SY137))+_SY601+'TORCH_CHECK(!(MOE_WIDE && WIDE_MFL && !MOE_WG) || ((int)nmax * RB - SC_ITEM_BYTES >= 32 * BROW && (((mode >> 4) & 15) == 0 || ((mode >> 4) & 15) <= 5)),\n"v154 wide scale scratch: needs nmax >= 48 and wgmma for every slot of >= 5 n8 tiles (MOE_WG_NT <= 5)");\n'+_SB608+(('a.stage_bytes = MOE_TINY ? '+_SB126+'TROW : PAIR * ('+_SB126+'RB);\na.mode = (int)mode;\n')+_SX173+'\n')+_SB617+r"""#endif
"""+_SY604+"""if (a.mode_hi & 512) {
TORCH_CHECK(a.M == 1 && stages >= 2 && (stages & 1) == 0, "tiny_one1: one token, an even number (>= 2) of item slots");
cudaLaunchConfig_t c1 = cfg;
c1.blockDim = dim3(ONE_THREADS);
c1.dynamicSmemBytes = (size_t)stages * ITEM_BYTES + ONE_EXTRA + 65536;
c1.numAttrs = (a.mode & (1 << 30)) ? cfg.numAttrs : 0;
"""+_SX9+'1, tiny_one1, a));\nreturn;\n}\n'+_SB600
BFM_CUDA_SRC=((_SX54+('static int dl_bfm_pdl = 0;\nstatic int dl_qp_c[2] = {0, 0}, dl_qp_carve[2] = {-1, -1}, dl_qp_pol[2] = {0, 0}, dl_qp_ok[2] = {1, 1};\ntemplate<class F, class PP> static int dl_qp_launch(F fn, PP p, int id, int g, int threads, int smem, cudaStream_t st) {\nint qc = dl_qp_c[id] > 1 && dl_qp_ok[id] && g % dl_qp_c[id] == 0 ? dl_qp_c[id] : 1;\ncudaLaunchConfig_t cfg{}; '+_SP10+'[4]; int na = 0;\ncfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = st;\nif (qc > 1) {\nif (qc > 8 && cudaFuncSetAttribute(fn, '))+_SP24+' 1) != cudaSuccess) qc = 1;\nif (qc > 1) {\ncudaLaunchConfig_t q{}; q.gridDim = dim3((g + qc - 1) / qc * qc); q.blockDim = cfg.blockDim; q.dynamicSmemBytes = smem;\ncudaLaunchAttribute a{}; a.id = '+_SY185+""" a.val.clusterDim.x = qc; a.val.clusterDim.y = 1; a.val.clusterDim.z = 1;
q.attrs = &a; q.numAttrs = 1; int n = 0;
if (cudaOccupancyMaxActiveClusters(&n, fn, &q) != cudaSuccess || n < 1) { (void)cudaGetLastError(); dl_qp_ok[id] = 0; qc = 1; }
}
}
if (dl_bfm_pdl) { attr[na].id = """+_SP6+r""" attr[na"""+_SP8+(' = 1; na++; }\nif (qc > 1) {\ng = (g + qc - 1) / qc * qc;\nattr[na].id = '+_SY185+' attr[na].val.clusterDim.x = qc; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1; na++;\nif (dl_qp_pol[id]) { attr[na'+_SB340+'na'+_SY38+' = dl_qp_pol[id] == 1 ? '+_SB18+'Spread : '+_SB18+'LoadBalancing; na++; }\n}\nif (dl_qp_carve[id] >= 0) { attr[na].id = '+_SX77+' attr'+_SX84+' = (unsigned)dl_qp_carve[id]; na++; }\ncfg.gridDim = dim3(g); '+_SB63+'na;\nreturn (int)'+_SB76+' fn, p);\n}\n')+_SP30+'#define DL_BFM_ENTRY() do { '+_SX6+r""" """+_SB3+('" ::: "memory"); } while (0)\n#else\n#define DL_BFM_ENTRY() do { } while (0)\n#endif\n'+_SY382+'namespace bfm_core_0 {\n'))+_SB624+(('extern "C" int bfm_run_0'+_SB69+r"""0"""+_SP70+('1,n,xk};\nauto fn=bfm_core_0::kernel<1,8192,1,32,32,2,3,0,2,0,0,0>;\nreturn dl_qp_launch(fn,p,0,n/32*1,1024,2192,st);}\n'+_SY128+'0'+_SB61+'0::kernel<1,8192,1,32,32,2,3'))+_SB99+(('2192'+_SY105+'1024,2192);')+_SB100))+_SB161+'namespace bfm_core_1 {\n'+_SX625+'constexpr int XBYTES=0,RSTR=ROW*(KG+1)+4,RBYTES=MT*RSTR*4,IBYTES=(C==1||RED==2?0:(RED==0?C:1)*MT*ROW*4);\n'+_SP560+((_SB358+r"""bx[s][0]=bx[s""")+_SY164+_SB375)+_SB566+_SY301+'T*ROW:MT*ROW/C)*4*(C-1)):"memory");}}\n'+_SP561+_SX561+'uint4 v=bx[it+d][j/2];\n'+_SX560+'for(int r=0;r<4;r++){unsigned tok=t*8+2*(lane%4)+(r&1),row=rw*16+lane/4+(r/2)*8;red[tok*RSTR+row*(KG+1)+kg]=acc[t][r];}}\n'+_SX564+'constexpr int VALUES=(MT*ROW+NT-1)/NT;float values[VALUES];\n'+_SP0+'j=0;j<VALUES;j++){int oi=ti+j*NT;if(oi<MT*ROW){int src=(oi/ROW)*RSTR+(oi%ROW)*(KG+1);float v=red[src];\n'+_SB568+'for(int j=0;j<VALUES;j++){int oi=ti+j*NT;if(oi<MT*ROW)red[oi]=values[j];}\n'+_SX559+'for(int oi=ti;oi<MT*ROW;oi+=NT){const int tok=oi/ROW,row=oi%ROW,src=tok*RSTR+row*(KG+1);float v=red[src];\n'+_SP0+'q=1;q<KG;q++)v+=red[src+q];\nconst int owner=RED==0?0:oi%C;const int slot=RED==0?oi:oi/C;constexpr int SPAN=RED==0?MT*ROW:MT*ROW/C;\n'+_SB559+'for(int oi=ti;oi<M*ROW;oi+=NT)if(RED==0||oi%C==sp){constexpr int SPAN=RED==0?MT*ROW:MT*ROW/C;const int slot=RED==0?oi:oi/C;float v=0;\n'+_SY559+(('extern "C" int bfm_run_1'+_SB69+r"""1"""+_SP70+('8,n,xk};\nauto fn=bfm_core_1::kernel<8,8192,1,16,16,1,3,0,2,0,0,0>;\nreturn dl_qp_launch(fn,p,1,n/16*1,512,8832,st);}\n'+_SY128+'1'+_SB61+'1::kernel<8,8192,1,16,16,1,3'))+_SB99+(('8832'+_SY105+'512,8832);')+_SB100))+_SB161+'namespace bfm_core_2 {\n'+_SB624+(((_SB127)+_SB69+r"""2"""+_SP70+'1,n,xk};\n'+_SB502+'\n'+_SP18+('n/64*1);'+_SX76+'cfg.dynamicSmemBytes=1296'))+_SY595+'2'+_SB61+'2::kernel<1,1024,1,64,16,1,3'+_SB99+(('1296'+_SY105+'512,1296);')+_SB100))+_SB161+'namespace bfm_core_4 {\n'+_SX625+_SB137+_SP560+((_SY221+r"""bx[d][0]=bx[d""")+_SY164+((r"""d][0]=__ldg("""+_SX1+r"""q));
""")+_SB414+(r"""};
"""+_SP0+'d=0;d<D;d++)if(d<STEPS)issue_x(d,d);\n')))+_SB566+_SY301+'*ROW:M*ROW/C)*4*(C-1)):"memory");}}\n'+_SP561+'uint4 current_x[2]={bx[d][0],bx[d][1]};\nif(it+d+D<STEPS)issue_x(d,it+d+D);\n'+_SX561+'uint4 v=current_x[j/2];\n'+_SX560+_SY405+_SX564+_SY376+_SB568+_SB405+_SX559+_SY359+_SB559+_SP406+_SY559+(('extern "C" int bfm_run_4'+_SB69+r"""4"""+_SP70+'1,n,xk};\nauto fn=bfm_core_4::kernel<1,8192,1,16,16,1,1,0,2,0,0,0>;\n'+_SP18+('n/16*1);'+_SX76+'cfg.dynamicSmemBytes=1104'))+_SY595+'4'+_SB61+'4::kernel<1,8192,1,16,16,1,1'+_SB99+(('1104'+_SY105+'512,1104);')+_SB100))+_SB161+((_SP229+(_SX311+('\nvoid dl_qp_set(int64_t c0, int64_t c1, int64_t v0, int64_t v1, int64_t p0, int64_t p1) {\ndl_qp_c[0] = (int)c0; dl_qp_c[1] = (int)c1; dl_qp_carve[0] = (int)v0; dl_qp_carve[1] = (int)v1; dl_qp_pol[0] = (int)p0; dl_qp_pol[1] = (int)p1; }\n'+_SX355+_SP23+"""y, int64_t id) {
static bool inited[6] = {};
int r = 0, b = 0, c = 0, e = 0;
TORCH_CHECK(id >= 0 && id < 6 && id != 3 && id != 5 && x.is_contiguous() && y.is_contiguous(), "dl_bfm");
if (!inited[id]) {
e = id == 0 ? bfm_init_0(&r, &b, &c) : id == 1 ? bfm_init_1(&r, &b, &c) : id == 2 ? bfm_init_2(&r, &b, &c) : bfm_init_4(&r, &b, &c);
TORCH_CHECK(e == 0, "BF-F attributes");
inited[id] = true;
}
auto st = """)))+_SY4+""";
auto run = id == 0 ? bfm_run_0 : id == 1 ? bfm_run_1 : id == 2 ? bfm_run_2 : bfm_run_4;
e = run(w.data_ptr(), h.data_ptr(), raw.data_ptr(), x.data_ptr(), y.data_ptr(), nullptr, (int)y.size(1), (int)x.size(1), st);
TORCH_CHECK(e == 0, "BF-F launch");
}
""")
CX_CUDA_SRC='static int dl_cx_pdl = 0;\n'+_SX178+_SP551+((_SX61+"""#include <stdint.h>
namespace cx64 {
constexpr int NT = 128;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG_BIG = -1e30f;
""")+_SP225+'const int* cache_seqlens;\nconst int64_t* cache_loc;\nconst int* page_table;\n')+_SX553+"""float* ws;            
unsigned* counters;   
int B, Hq, Hkv, max_pages, page, window;
float rope_theta;
float inv_freq[32];
float qk_scale;       
int C;                
int G;                
unsigned long long* stamps;  
int trig_early;
"""+_SB550+((_SY0+('cp16'+_SX64+') {\n'))+_SP13+' [%1], 16;\\n" ::"r"(dst), "l"(src) : "m'+_SY3+(('cp_commit() { '+_SY156+'\\n" ::: "memory"); }\ntemplate <int N>\n')+_SY0+'cp_wait() { '+_SY33+'group %0;\\n" ::"n"(N) : "memory"); }\n'+_SB0+'uint16_t f2_to_e4m3x2(float lo, float hi) {\nuint16_t r;\nasm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo))')+_SB70+'uint32_t pack_h2(float lo, float hi) {\nuint32_t r;\nasm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo))'+_SB70+'void mma'+_SY188+' uint32_t a3, uint32_t b0,\nuint32_t b1) {\nasm'+_SB55+_SB438)+_SB567+(_SY0+('mma8'+_SY188+'\nuint32_t a3, '+_SP41+'asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3'+_SY106+'"\n'))+_SB567+((_SX234+('float r;\n'+_SP103+'" : "=f"(r) : "f"(x))'))+_SB70+'int swz(int r) { return ((((r >> 1) & 3) << 1) ^ ((r & 1) << 2)); }\n'+_SY7+'mapa(uint32_t a, int rank) {\nuint32_t r;\n'+_SB145+'" : "=r"(r) : "r"(a), "r"(rank));\nreturn r;\n}\n')+_SP558+(_SX246+'" : "=r"(v) : "l"(p) : "memory")'+_SB35+('rope_sincos(float ang, float* sn, float* cs) {\n'+_SP369+(r"""}
"""+_SB0+'int vg8(int r, int d) {\nreturn r * 64 + (((d >> 4) ^ ((r >> 1) & 3)) << 4) + (d & 15);\n}'))+_SB8+(_SB0+'uint64_t vg_desc8(uint32_t a) {\nreturn uint64_t((a & 0x3ffff) >> 4) | (uint64_t(1) << 16) | (uint64_t(32) << 32) | (uint64_t(2) << 62);\n}\n'+_SY0+'vg_fence() { '+_SY110+' ::: "memory"); }\n'+_SY0+'vg_'+_SP516+_SY0+'vg_wait() { '+_SX62+'0;" ::: "memory"); }\n#endif\n'+_SB0+'int vd_v(int r, int d) {\nreturn r * 64 + (((d >> 4) ^ (r & 3)) << 4) + (d & 15);\n}\n'+_SY0+('vd_ldsm(uint32_t* a, const void* p'+_SY189+'4.trans.shared.b16 {%0,%1,%2,%3},[%4];"\n: "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_u32(p)));\n}'))+_SB8+((_SY0+'vd_qk(float* d,uint64_t a,uint64_t b){\n')+_SY234)+_SP71+_SP64+'%4,%5,no,1,1;"\n"'+_SB22+'8k'+_SP64+'%6,%7,yes,1,1;}"\n:"+'+_SP144+(('"l"(a),"l"(b),"l"(a+2),"l"(b+2));}\n'+_SY0+'vd_pv(float* d,const uint32_t (&a)[2][4],uint64_t b){\n')+_SY234)+_SP71+(_SP64+'{%4,%5,%6,%7},%12,yes,1,1;"\n"'+_SB22+'8k'+_SP64+'{%8,%9,%10,%11},%13,yes,1,1;}"\n'))+_SY542+(('"l"(b),"l"(b+2));}\n#endif\ntemplate<int C>\n'+_SY460+'template<int C>\n'+_SB287+' if (p.trig_early) ')+_SB3+r"""" ::: "memory");
"""+_SP30+(_SB453+_SY9+(_SP508+_SX153))+_SX11+_SX96+_SY13+_SB150)+_SP98+((_SY250+'{\n')+_SX0+_SB74+_SY269+_SX255+_SX0+'j = 0; j < 4; ++j)\n'+_SB267+'}\n}\n'+_SX0+('i = 0; i < K/32; ++i) {\n'+_SP258))+_SP554+_SX467+'} else {\n'+_SP13+'[%1],16,%2;" ::\n'+_SX467+'}\n'+_SP554+(r""""r"("""+_SP436+r""" else {
"""+_SP13+'[%1],16,%2;" ::\n"r"('+_SP436+r"""
}
}
cp_commit();
"""+_SX6+' if (!p.trig_early) '+_SB3+('" ::: "memory");   \n'+_SB622+_SB54+(_SX0+'q = 0; q < 2; ++q) {\nconst float2 xy = '+_SP4+r"""*"""))+_SX3+('&qr[q]'+_SP114+'y;\n'))+_SP547+((_SY152+_SY220+('if (rank == C-1 && w == 0) {\nconst float2 xy = '+_SP4+r"""*"""))+_SX3+'&nkraw));\nconst float2 vv = '+_SP4+r"""*"""+_SX3+(('&nvraw'+_SP114+'y;\n')+_SY398+'const float norm = rsqrtf(ss*(1.f/64.f)+1e-5f)/ks;\n'+_SY152+_SX229+('}\ncp_wait<0>();\n'+_SY478+_SP465+_SX465+_SB6+_SB519)))+_SB47+_SP253+'vg_commit(); vg_wait();\n#else\n'+_SB98+(((_SX449+'float m0 = NEG_BIG, m1 = NEG_BIG;\n')+_SX382+(('for (int '+_SP513+_SX497+_SY497+'}\n')+_SX0+_SP101+'m0 = fmaxf(m0,'+_SP1+'m0,d));\nm1 = fmaxf(m1,'+_SP1+('m1,d));\n}\n'+_SX314+' '+_SB6+'m0 = m1 = NEG_BIG')))+_SY10+((_SX477+'float den0 = 0.f, den1 = 0.f;\n')+_SX0+'j = 0; j < NK; ++j) {\n'+_SX447+_SX0+_SP101+'den0 += '+_SP1+r"""den0,d); den1 += """+_SP1+('den1,d);\n}\n'+_SX306+' '+_SB6+'float out[4] = {};\nuint32_t all_a[NK][2][4];\n')))+_SB98+'const int key = j*64+z*32+(lane/8)*8+(lane&7);\nuint32_t x[4]; vd_ldsm(x,mem+K*64+vd_v(key,w*16));\n'+_SX26+'6420;" : "=r"(all_a[j][z][0]) : "r"(x[0]),"r"(x[1]));\n'+_SX26+'7531;" : "=r"(all_a[j][z][1]) : "r"(x[0]),"r"(x[1]));\n'+_SX26+'6420;" : "=r"(all_a[j][z][2]) : "r"(x[2]),"r"(x[3]));\n'+_SX26+'7531;" : "=r"(all_a[j][z][3]) : "r"(x[2]),"r"(x[3]));\n}\n}\n'+_SB47+'for (int j = 0; j < NK; ++j)\n'+_SX150+'vg_commit(); vg_wait();\n'+_SB98+((_SX0+_SY147+'}\n}\n#else\n'+_SX0+'j = 0; j < NK; ++j) {\n'+_SX100+_SX0+(_SP146+'#endif'))+_SP57+r"""den0 = den1 = 0.f"""+_SY10+(_SP72+_SX0+(_SX37+_SX154+_SX473+_SP148))+_SX15+_SB147+'if (dim == 0) {\n'+_SB260+_SX15+_SB148+_SY515+_SP31+(('done,[%0],0,%1;\\n @!done bra RXWAIT_%=;\\n}\\n"\n'+_SB275+'float lm[C], ax[C], ay[C], mx = NEG_BIG;\n')+_SX0+_SP448+_SX0+(_SB475+'float ss = x*x+y*y;\n')))+_SP547+((r"""const float2 gf = """+_SP4+r"""*""")+_SX3+(r"""&gate));
*"""+_SY8+'p.out+(size_t)b*p.Hq*64+(h*8+rank)*64+2*lane) =\n'+_SP3+(_SX280+"""}
#endif
}
}
static cx64::Params make_params(torch::Tensor qkv, torch::Tensor cache_seqlens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache,
torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int B, int Hq, int Hkv,
int page, int window, double rope_theta, double qk_scale) {
cx64::Params p;
p.qkv"""))+_SY18+'qkv.data_ptr());\np.cache_seqlens = cache_seqlens.data_ptr<int>();\np.cache_loc = cache_loc.data_ptr<int64_t>();\np.page_table = page_table.data_ptr<int>();\n')+_SB529+(("""p.ws = nullptr;
p.counters = nullptr;
p.B = B;
p.Hq = Hq;
p.Hkv = Hkv;
p.max_pages = (int)page_table.size(1);
p.page = page;
p.window = window;
p.rope_theta = (float)rope_theta;
for (int d = 0; d < 32; ++d)
p.inv_freq[d] = rope_theta ? 1.f / powf((float)rope_theta, float(d) / 32.f) : 1.f;
p.qk_scale = (float)qk_scale;
p.C = 1;
p.G = 1;
p.stamps = nullptr;
return p;
}
template<int C>
"""+_SP521+'auto kernel = cx64::vd_kernel<C>;\n'+_SB152+(_SX63+','))+_SY1+_SX288+_SP24+(_SX452+('attrs[1'+_SY38+' = dl_cx_qp_pol ? (dl_cx_qp_pol == 1 ? '+_SB18+'Spread : '+_SB18+'LoadBalancing)\n: p.B*(p.Hkv/2)>16 ? '+_SB18+'LoadBalancing : '+_SB18+'Spread;\nint na = 2;\nif (dl_cx_pdl) { attrs[na].id = '))+_SP6+r""" attrs[na"""+_SP8+' = 1; na++; }\nif (dl_cx_qp_carve >= 0) { attrs[na].id = '+_SX77+' attrs'+_SX84+' = (unsigned)dl_cx_qp_carve; na++; }\ncfg.attrs = attrs; cfg.numAttrs = na;\n'+_SB184+'\n'+_SB76+'kernel,q);\n}\nvoid cx'+_SP27+_SB509+_SP244+(' {\n'+_SX461+_SY272+('if (split == 16) launch_vd<16>(p,stream);\nelse launch_vd<8>(p,stream);\n}\n'+_SX333+'void cx_qp_set(int64_t pol, int64_t carve, int64_t trig) { dl_cx_qp_pol = (int)pol; dl_cx_qp_carve = (int)carve; dl_cx_qp_trig = (int)trig; }\n')))
CX_CPP_SRC=(('void cx'+_SY65+'cx'+_SY202+');\nvoid cx')+_SP27+_SP431+_SP244+r""";
""")
Q128_CUDA_SRC=(('static int dl_q128_pdl = 0;\n'+_SP229+_SP138+'#include <cuda.h>\n#include <cudaTypedefs.h>\n'+_SB26+_SX54+('#include <cstdint>\nnamespace q128t {\nconstexpr int KT=64, BM=128, THREADS=288;\nstruct P {void* y; int m,n,k; unsigned long long* st;};\n'+_SY7+'addr(const void* p) {return uint32_t('+_SY39+');}\n'+_SY0+'init(uint32_t p,int n) {\n'))+_SX11+'%1;"::"r"(p),"r"(n):"m'+_SY3+'expect(uint32_t p,int n) {\n'+_SY13+'[%0],%1;"::"r"(p),"r"(n):"m'+_SY3+(('wait(uint32_t p,int phase) {\nunsigned done;\ndo {'+_SX29+'q; '+_SY62+'q,[%1],%2; selp.u32 %0,1,0,q;}"\n:"=r"(done):"r"(p),"r"(phase'+_SX85+';\n}\n')+_SY0+'arrive(uint32_t p) {\n')+_SP143+r"""[%0];"::"r"(p):"m"""+_SY3+_SX507+_SB247+(('[%1,{%2,%3}],[%4];"\n'+_SY487+'}\ntemplate<int N> struct Mma;\ntemplate<> struct Mma<80> {\n')+_SB0+'static void run(float (&d)[40],uint64_t a,uint64_t b) ')+_SY141+(('"\n"'+_SB22+'80k16.f32.bf16.b'+_SP104+',%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p,1,1,0,0; }"\n'+_SP176+' : "l"(a),"l"(b));\n}\n};\ntemplate<int N> ')+_SY0+'wgwait() {\n'+_SX62+'%0;"::"n"(N):"memory");\n}\n'+_SY7+'remote(uint32_t a,int rank) {\nuint32_t out;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(out):"r"(a),"r"(rank));return out;\n}\n'+_SY0+"""push2(uint32_t a,int rank,int own,uint32_t bar,float x,float y) {
if(rank==own){
asm volatile("st.shared::cta.v2.f32 [%0],{%1,%2};"::"r"(a),"f"(x),"f"(y):"memory");
}else{
uint32_t dst=remote(a,rank),b=remote(bar,rank);
""")+_SX15+'v2.f32 [%0],{%1,%2},[%3];"\n::"r"(dst),"f"(x),"f"(y),"r"(b):"memory");\n}\n}\n'+_SY0+'push4(uint32_t dst,uint32_t b,float x,float y,float z,float w) {\n'+_SX15+'v4.f32 [%0],{%1,%2,%3,%4},[%5];"\n::"r"(dst),"f"(x),"f"(y),"f"(z),"f"(w),"r"(b):"memory");\n}\n'+_SB0+'float4 lds4(uint32_t a) {\nfloat4 v;'+_SP318+'":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;\n}\n'+_SY0+'sts4(uint32_t a,float x,float y,float z,float w) {\nasm volatile("st.shared.v4.f32 [%0],{%1,%2,%3,%4};"::"r"(a),"f"(x),"f"(y),"f"(z),"f"(w):"m'+_SY3+'wait_rx(uint32_t bar){\n')+_SB546+((':"=r"(done):"r"(bar'+_SX85)+_SB92+('long long gtime(){\nunsigned long long t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t)::"memory");return t;\n}\n'+_SY0+'st_bf2(void* y,int n,int m,int r,int c,float a,float b){\nif(r<m && c+1<n){\n__nv_bfloat162 v='+_SP3+r"""a,b);
*"""+_SY8+((_SX118+"""y)+size_t(r)*n+c)=v;
}
}
template<int BN,int S,int ST,int MODE> struct Shape {
static constexpr bool IB=(MODE==4||MODE==5||MODE==6||MODE==7);
static constexpr bool BULK=(MODE==5||MODE==7);
static constexpr bool NOLOOP=(MODE==2||MODE==6||MODE==7);
static constexpr bool IBR=(MODE==8);
static constexpr bool PUSH=IB||IBR;
static constexpr int SL=(BM/S)*BN*4;
static constexpr int A=BM*KT*2,B=BN*KT*2,SLOT=A+B,RING=ST*SLOT,INBOX=IB?(S-1)*SL:0;
static constexpr int NIB=((S-1)*SL+SLOT-1)/SLOT;
static constexpr int SMEM=RING+INBOX+ST*16+16+1024;
};
""")+_SB155+_SY262))+_SB8+_SX6+r""" """+_SB3+(('" ::: "memory");\nusing Q=Shape<BN,S,ST,MODE>;\nstatic_assert(BM/S==32 && BN%8==0, "one owner per consumer warp pair");\nunsigned long long t0=0,t1=0,t2=0;'+_SB42+'hreadIdx.x==0)t0=gtime();}\nif constexpr(MODE==1){'+_SB42+"""hreadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0,%%smid;":"=r"(sm));
unsigned long long* s=p.st+blockIdx.x*8;s[0]=t0;s[1]=t0;s[2]=t0;s[3]=t0;s[4]=gtime();s[5]=sm;}}
return;
}
extern __shared__ uint8_t raw[];
uint32_t rb=addr(raw),sb=(rb+1023)&~1023u;
uint32_t inb=Q::IBR?sb:sb+Q::RING,full=sb+Q::RING+Q::INBOX,empty=full+ST*8,rx=empty+ST*8,ready=rx+8;
"""+_SY80+""",warp=tid/32;
int part=blockIdx.x%S,tile=blockIdx.x/S;
int tn=tile%(((p.n+BN-1)/BN)),tm=tile/(((p.n+BN-1)/BN)),steps=Q::NOLOOP?0:p.k/KT/S,k0=part*(p.k/KT/S);
if(tid==256){
for(int j=0;j<ST;j++){init(full+j*8,1);init(empty+j*8,8);}
if constexpr(MODE!=3){init(rx,1);expect(rx,Q::SL*(S-1));}
""")+_SY280)+_SP17+'":::"memory");\n'+_SB6+'if constexpr(Q::PUSH) '+_SX22+('":::"memory");\nfloat acc[BN/2]={0};\nif(tid==256){\n'+_SX136+((_SP262+_SP157+'}\nif constexpr(Q::IBR){\n')+_SP0+"""j=0;j<Q::NIB;j++){int l=steps-1-((steps-1-j)%ST);wait(empty+j*8,(l/ST)&1);}
asm volatile("barrier.cluster.wait;":::"memory");
for(int r=0;r<S;r++)if(r!=part)
asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _,[%0];"::"r"(remote(ready,r)):"memory");
}
}else if(tid<256){
""")+_SX136+(('wait(full+slot*8,(it/ST)&1);\nuint32_t a=sb+slot*Q::SLOT;\nuint32_t common=(a&0x3ffffu)>>4,da=common+(tid/128)*512,db=common+(Q::A/16);\nconstexpr uint64_t flags=(uint64_t(1)<<16)|(uint64_t(64)<<32)|(uint64_t(1)<<62);\n'+_SY110+':::"memory");\n')+_SP0+"""kk=0;kk<4;kk++)Mma<BN>::run(acc,flags|uint64_t(da+kk*2),flags|uint64_t(db+kk*2));
asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
if(it>=2){wgwait<2>();if(lane==0)arrive(empty+((it-2)%ST)*8);}
}
wgwait<0>();
"""+_SP0+('j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");\n}'+_SB42+'id==0)t1=gtime();}\nint row=warp*16+lane/4,col=2*(lane%4);\nif constexpr(MODE==0||MODE==2){\n__syncthreads();\n')))+_SX22+(((' barrier.cluster.wait.aligned;":::"memory");'+_SB42+'id==0)t2=gtime();}\nif(tid<256){\n')+_SP0+"""j=0;j<BN/8;j++){
int r0=row,r1=row+8;
uint32_t a0=sb+4*((part*(BM/S)+r0%(BM/S))*BN+8*j+col);
uint32_t a1=sb+4*((part*(BM/S)+r1%(BM/S))*BN+8*j+col);
push2(a0,r0/(BM/S),part,rx,acc[4*j],acc[4*j+1]);
push2(a1,r1/(BM/S),part,rx,acc[4*j+2],acc[4*j+3]);
""")+_SY29+(('wait_rx(rx);\nunsigned long long t3=0;'+_SB42+'id==0)t3=gtime();}\nconst float4* inbox=')+_SX4+'raw+sb-rb);\nfor(int i=tid;i<(BM/S)*BN/4;i+=THREADS){\nfloat4 sum=make_float4(0,0,0,0);\n'+_SP0+"""s=0;s<S;s++){
float4 v=inbox[s*((BM/S)*BN/4)+i];
sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
}
int r=tm*BM+part*(BM/S)+i/(BN/4),c=tn*BN+(i%(BN/4))*4;
if(r<p.m && c+3<p.n){
__nv_bfloat162 lo="""+_SP3+r"""sum.x,sum.y),hi="""+_SP3+('sum.z,sum.w);\n'+_SP51+_SX118+'p.y)+size_t(r)*p.n+c)=\nmake_uint2(*'+_SB28+'&lo),*'+_SB28+'&hi));\n'))))+_SX554+(_SP243+('2;s[3]=t3;s[4]=gtime();s[5]=sm;}}\n}else if constexpr(MODE==3){\nif(tid<256 && (warp>>1)==part){\n'+_SP0+'c=0;c<BN/8;c++){\nst_bf2(p.y,p.n,p.m,tm*BM+row,tn*BN+8*c+col,acc[4*c],acc[4*c+1]);\nst_bf2(p.y,p.n,p.m,tm*BM+row+8,tn*BN+8*c+col,acc[4*c+2],acc[4*c+3]);\n'))+_SX554+_SP243+'1;s[3]=t1;s[4]=gtime();s[5]=sm;}}\n}else{\nif constexpr(!Q::IBR){__syncwarp();'+_SP44+r"""}
else if(tid<256)"""+_SP44+"""
int o=warp>>1,t=tid&63;
if(tid<256 && o!=part){
int slot=part<o?part:part-1;
if constexpr(!Q::BULK){
if constexpr(Q::IBR){
"""+_SB546+(((':"=r"(done):"r"(ready'+_SX85+';\n}\nuint32_t dst=remote(inb+slot*Q::SL,o)+t*16,b=remote(rx,o);\n')+_SP0+'c=0;c<BN/8;c++)push4(dst+c*64*16,b,acc[4*c],acc[4*c+1],acc[4*c+2],acc[4*c+3]);\n}else{\n'+_SB12+',256;":::"memory");\nuint32_t stg=sb+o*Q::SL;\n'+_SP0+'c=0;c<BN/8;c++)sts4(stg+(c*64+t)*16,acc[4*c],acc[4*c+1],acc[4*c+2],acc[4*c+3]);\n')+_SB140+'asm volatile("bar.sync %0,64;"::"r"(2+o):"memory");\nif(t==0){'+_SP430+(('%2,[%3];"\n::"r"(remote(inb+slot*Q::SL,o)),"r"(stg),"r"(Q::SL),"r"(remote(rx,o)):"memory");\n}\n}'+_SB42+'id==0)t2=gtime();}\n}else if(tid<256){\nif constexpr(Q::BULK) '+_SB12+',256;":::"memory");\nwait_rx(rx);\nunsigned long long t3=0;'+_SB42+'==0)t3=gtime();}\n')+_SP0+'c=0;c<BN/8;c++){\nfloat4 v=make_float4(0.f,0.f,0.f,0.f);\n'+_SP0+("""s=0;s<S;s++){
float4 u;
if(s==part)u=make_float4(acc[4*c],acc[4*c+1],acc[4*c+2],acc[4*c+3]);
else u=lds4(inb+(s<part?s:s-1)*Q::SL+(c*64+t)*16);
v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;
}
st_bf2(p.y,p.n,p.m,tm*BM+row,tn*BN+8*c+col,v.x,v.y);
st_bf2(p.y,p.n,p.m,tm*BM+row+8,tn*BN+8*c+col,v.z,v.w);
}"""+_SB42+'==0){unsigned long long* s=p.st+blockIdx.x*8;s[3]=t3;s[4]=gtime();}}\n}\nif constexpr(Q::BULK){\n__syncwarp();\n'))+_SX22+' barrier.cluster.wait.aligned;":::"memory");\n'+_SB398+_SP243+'2;s[5]=sm;}}\n}\n#endif\n}\n'+_SX320+_SX267+'if(!encode){'+_SY91+_SB249+_SP450+_SY257+'}\n'+_SB155+_SX249+_SB504+_SY1+_SY165+_SY256+_SP278+_SY4+_SP290+_SP45+_SB256+'attrs[1].id='+_SP6+r"""attrs[1"""+_SP8+'=1;\n'+_SP277+_SX31+('ernel<BN,S,ST,MODE,STAMP>,amap,bmap,p));\n}\n}\n'+_SY485+_SX457+'\n'))
Q128_CPP_SRC='void dl_q128'+_SY65+'qkv128_run('+_SB80+'w,torch::Tensor y,int64_t config);\n'
ORES_CUDA_SRC=_SP551+(("""#include <stdint.h>
static int dl_ores_pdl = 0;
#ifndef ORES_PF_LATE
#define ORES_PF_LATE 0
#endif
#ifndef ORES_T8
#define ORES_T8 1
#endif
#ifndef ORES_LATE
#define ORES_LATE 0
#endif
namespace ores {
constexpr int K = 1024, ROWS = 16, NT = 128;
constexpr int TILE = ROWS * K * 2;   
"""+_SY7+_SB327+_SB0+('uint4 ldx(const __nv_bfloat16* p) {\nuint4 v;\n'+_SY15+'nc.'+_SP34+'4];" '+_SY49+'l"(p))'))+_SB35+'mma(float (&d)[4], const uint4& a, '+_SP41+_SY89+((('"\n'+_SX108+']) ')+_SX167+('}\ntemplate <int NTILE>\n'+_SB9+'NT) '+_SB215+'p, const '+_SB25+'x,\n'+_SB25+'out, int M, int N) {\n'))+_SX32+('uint8_t sm[];\n'+_SY34+'uint64_t bar;\n'))+_SB34+','+_SP118+';\n'+_SX346+_SP30+'const uint32_t b = su32(&bar);\n#if ORES_LATE\n'+_SX6+'   \n#endif\nif (tid == 0) {\n'+_SX11+' 1;" :: "r"(b) : "memory");\n'+_SP17+r"""" ::: "memory");
"""+_SY13+' [%0], %1;" :: "r"(b), "r"(TILE) : "memory");\n'+_SX0+r"""q = 0; q < 4; ++q)"""+_SP240+'su32(sm + q * (TILE / 4))), "l"(src + q * (TILE / 4)), "r"(TILE / 4), "r"(b) : "memory");\n#if ORES_PF_LATE\nif (blockIdx.x < gridDim.x / 2)   \n'+_SB46+'" :: "l"(wp + (size_t)(blockIdx.x + gridDim.x / 2) * TILE), "r"(TILE) : "memory");\n#endif\n'+_SB6+'#if !ORES_LATE\n'+_SX6+r"""
#endif
"""+_SB3+('" ::: "memory");\n#else\nfor (int i = tid; i < TILE / 16; i += NT) '+_SP2+r"""sm)[i] = """+_SX1+'src)[i];\n__syncthreads();\n#endif\nfloat acc[NTILE][4];\n'+_SX0+'j = 0; j < NTILE; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;\n'+_SX0+'half = 0; half < 2; ++half) {\nuint4 xv[4][NTILE];\n#pragma unroll\n'))+_SX556+(('for (int j = 0; j < NTILE; ++j) {\nconst int tok = 8 * j + g;\nxv[i][j] = tok < M ? ldx(x + (size_t)tok * K + 32 * u + 8 * t) :'+_SY81+'}\n}\n')+_SP30+('if (half == 0)\n'+_SP58+('\\n W: '+_SY62+'p, [%0], 0;\\n @!p bra W;\\n}" :: "r"(b) : "memory");\n#endif\n#pragma unroll\n')))+_SX556+((_SX89+r"""const uint4 a = *"""+_SX1+'sm + ((2 * u + h) * 32 + lane) * 16);\n'+_SX0+'j = 0; j < NTILE; ++j) mma(acc[j], a, h ? xv[i][j].z : xv[i][j].x, h ? xv[i][j].w : xv[i][j].y);\n}\n'+_SY29+r"""float* red = """+_SY9+r"""sm);
"""+_SX0+'j = 0; j < NTILE; ++j)\n'+_SX0+"""r = 0; r < 4; ++r) red[((warp * NTILE + j) * 32 + lane) * 4 + r] = acc[j][r];
__syncthreads();
const int tok = tid >> 2;
if (tok < M && tok < 8 * NTILE) {
const int j = tok >> 3, c = tok & 7;
__align__(8) __nv_bfloat16 o4[4];
"""+_SB53+'const int r = 4 * (tid & 3) + q;\nconst int idx = (j * 32 + (r & 7) * 4 + (c >> 1)) * 4 + (r >> 3) * 2 + (c & 1);\n'+_SX133+('for (int w = 0; w < 4; ++w) s += red[w * NTILE * 128 + idx];\no4[q] = __float2bfloat16(s);\n}\n'+_SP51+_SB355+_SX5+'2*>(o4);\n}\n}\n}  \nvoid dl_ores'+_SY111+'ores_pdl = (int)on; }\nvoid ores_run(torch::Tensor wp, '+_SP23+'out) {\n'+_SB347+'TORCH_CHECK(x'+_SX109+'x'+_SB39+' && out'+_SB39+'\n&& x.size(1) == ores::K && M >= 1 && M <= 32 && out.size(0) == M && N % ores::ROWS == 0\n&& wp.numel() * wp.element_size() == (int64_t)N * ores::K * 2, "ores_run shape");'))+_SB43+'(N / ores::ROWS));\ncfg.blockDim = dim3(ores::NT'+_SX124+'ores::TILE;\ncfg.stream = '+_SY4+r""";
""")+_SX565+((_SB113+'dl_ores_pdl ? 1 : 0;\nconst uint8_t* w = '+_SX5+'8_t*>(wp.data_ptr())'+_SX86+'p')+_SY18+'x.data_ptr());\n__nv_bfloat16* o = '+_SX17+';\nif (ORES_T8 && M <= 8) '+_SP12+'ores::kernel<1>, w, xp, o, M, N));\nelse if (M <= 16) '+_SP12+'ores::kernel<2>, w, xp, o, M, N));\nelse '+_SP12+('ores::kernel<4>, w, xp, o, M, N));\n'+_SY20))
ORES_CPP_SRC='void dl_ores'+_SY65+'ores_run(torch::Tensor wp, '+_SP23+'out);\n'
BFM_CPP_SRC='void dl_bfm'+_SY65+'dl'+_SY202+', int64_t, int64_t, int64_t);\n'+_SX355+_SP23+'y, int64_t id);\n'
MOE_WIDE_SRC=_SY530+'constexpr int ITEM_CODE_BYTES = MOE_TINY ? 16384 : 32768, ITEM_BYTES = MOE_TINY ? 18432 : 36864;\nconstexpr int KCH = MOE_TINY ? 32 : 16, RT_A = 32, RT_B = 16, ITEMS_A = MOE_TINY ? 1024 : 512, EXPERT_ITEMS = MOE_TINY ? 1536 : 768;\nconstexpr int KCI = MOE_TINY ? 128 : 256;\n'+_SP368+'constexpr int NWARP = 16;\nconstexpr int SPW = 16 / NWARP;\n'+_SP540+"""#ifndef MF_ALIAS_TABLES
#define MF_ALIAS_TABLES 1
#endif
#ifndef MF_CTA_MIN
#define MF_CTA_MIN 1
#endif
#ifndef MF_CANONICAL_CAP
#define MF_CANONICAL_CAP 1
#endif
#ifndef MF_SCALE
#define MF_SCALE 0
#endif
#ifndef MF_HOT_MIN
#define MF_HOT_MIN 3
"""+_SY556+'#define MF_SM (!MOE_TINY ? 1 : 0)\n'+_SP532+'constexpr int SC_ITEM_BYTES = MOE_TINY ? 4096 : 8192;\n'+_SX544+'constexpr int BROW = MOE_TINY ? 272 : 528;\n'+_SX535+'constexpr int ROW_BYTES = 2 * KCI;\n'+_SX529+_SP553+_SB554+'constexpr int WGH_BOX = MF_BOX;\nconstexpr uint32_t WGH_BYTES = (KCI/8) * WGH_BOX * 16u;\n'+_SP611+_SX605+_SY626+_SB603+_SP619+_SB540+((_SY0+('sts128'+_SP85+'a, uint32_t b, uint32_t c, uint32_t d) {'))+_SP56+(r"""%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
#if !MOE_TINY
struct LaneOff {
uint32_t scale;
uint32_t code;
uint32_t sraw;
uint32_t pwr;
uint32_t prd;
uint32_t lb1;
uint32_t lb4;
uint32_t lb2;
uint32_t msk, sbase;
};
"""+_SY0+'pin(uint32_t& v) { asm volatile("" : "+r"(v)); }\n'+_SB0+"""LaneOff lane_offsets(int w, int lane, uint32_t kmsk=0x0ff00ff0u, uint32_t ksb=0x60006000u) {
const uint32_t pairs_w=w*512;
LaneOff L;
L.code = (uint32_t)(w * 1024 + lane * 16);
L.sraw = (uint32_t)(16384 + w*128 + (lane>>2)*16 + (lane&1)*8 + ((lane>>1)&1)*18432);
L.pwr = pairs_w + (uint32_t)((lane & 3) * 128 + (lane >> 2) * 16);
L.prd = pairs_w + (uint32_t)((lane >> 2) * 16);
"""+_SY482+_SY461+_SY477+"""L.msk = kmsk; L.sbase = ksb;
pin(L.code); pin(L.sraw); pin(L.pwr); pin(L.prd); pin(L.lb1); pin(L.lb4); pin(L.lb2); pin(L.msk); pin(L.sbase);
return L;
}
#else
#endif
__host__ """+_SB0+'int mf_rows_bytes(int nmax) {\nconst int cold=nmax<(MF_HOT_MIN-1)*8?nmax:(MF_HOT_MIN-1)*8;\nreturn MOE_WIDE && MF_CANONICAL_CAP ? max(nmax*ROW_BYTES,cold*BROW) : nmax*RB;\n}\n__host__ '+_SB0+(('int mf_scratch_bytes(int R) {\nconst int prologue=((R+15)&~15)+NWARP*NLOCAL*4;\nreturn '+_SX81+'max(SC_ITEM_BYTES,prologue) : (MF_LOCAL?SC_ITEM_BYTES:0);\n}\n#if !MOE_TINY\n')+_SX28)+_SY0+(_SX277+'const uint32_t bb=st+ITEM_BYTES;\n')))+_SX548+'const uint32_t fs0=((sb.x << 4) & L.msk) | L.sbase, fs1=((sb.x >> 4) & L.msk) | L.sbase;\nconst uint32_t fs2=((sb.y << 4) & L.msk) | L.sbase, fs3=((sb.y >> 4) & L.msk) | L.sbase;\n'+_SX293+(('const uint32_t cb = st + L.code;\n'+_SY471+'uint32_t bq[4];\n')+_SX0+'ig = 0; ig < 4; ++ig) {\nconst uint4 cw = lds128_a(cb + (ig/2)*18432 + (ig%2)*512);\n')+_SX555+_SB112+'{\nconst int j = ig * 4 + q;\n'+_SX523+'dequant8(word_of(cw, q), word_of(pp, q), a);\n'+_SX567+r"""}
#else
"""+_SP620+'uint32_t kmsk, ksb;\nint slot_cap;\n'+_SB368+'CUtensorMap tm_x[8], tm_in[8];\n'+_SY540+'constexpr int PART_TILES = PART_SLOTS * (RT_A + RT_B);\n'+_SB531+r"""int mix;
"""+_SB611+'const int slot = S.mix ? r % n : r / S.ra, off = S.mix ? r / n :'+_SB341+'nm = n - S.ntail, q = r - na, nbm = nm * S.rb;\nif (q < nbm) {\nconst int slot = S.mix ? q % nm : q / S.rb, off = S.mix ? q / nm : q - slot * S.rb;\n'+_SY550+'const int o0 = q - nbm;\nconst int ts = S.mix ? o0 % S.ntail : o0 / S.rbt, off = S.mix ? o0 / S.ntail : o0 - ts * S.rbt;\n'+_SB496+_SP528+'ItemId d; const int TA=S.nsl*ITEMS_A; d.phase=code>=TA;\n'+_SY511+_SY466+_SY531+_SY625+(_SP170+_SY71+(('expr int GK=MF_GK;\n'+_SX508+('\nconstexpr uint32_t lbo=NT*8*16;\nconst uint32_t pairsbase=smem0+stages*STAGE;\nuint32_t A[2][GK][4];'+_SB124+'i=0;i<count;i+=PAIR) {\nmbar_wait(full0+8*s,ph);\n'))+_SP0+'h=0;h<PAIR;++h) {\nconst uint32_t st=smem0+s*STAGE+h*(STAGE/PAIR);\n'))+_SX548+'const uint32_t fs0=((sb.x<<4)&L.msk)|L.sbase,fs1=((sb.x>>4)&L.msk)|L.sbase;\nconst uint32_t fs2=((sb.y<<4)&L.msk)|L.sbase,fs3=((sb.y>>4)&L.msk)|L.sbase;\n'+_SX293+((_SB511+'\n')+_SP0+('ig=0;ig<4;++ig) {\n'+_SY480))+_SX555+('for(int g=0;g<4/GK;++g) {\n'+_SP0+'q=0;q<GK;++q) dequant8(word_of(cw,GK*g+q),word_of(pp,GK*g+q),A[g&1][q]);\nwg_fence();\n'+_SP0+('q=0;q<GK;++q) wg_mma<NT*8>(&acc[0][0],A[g&1][q],\nwgx_desc_add(d0,(2*(ig*4+GK*g+q)*lbo)>>4));\n'+_SP97+"""}
}
}
wg_wait<0>();
__syncwarp();
if(lane==0)mbar_arrive(full0+8*s+8*MAX_STAGES);
if(++s==stages){s=0;ph^=1u;}
"""))+_SY533+_SP203+'scale);\n'+_SB539+'wg_mma<NT * 8>(&acc[0][0], a[j & 1], wg_desc(rows + 2 * j * lbo, lbo, 128));\n'+_SX526+'run_range_wgh<NT>(count, s, ph, stages, STAGE, smem0, full0, o, lane, acc); return;\n'+_SY545+'if (NT >= MF_HOT_MIN) {\n'+_SB534+((_SB333+', (MF_LOCAL ? sc0'+_SY333+'sc0 : ')+_SP168+'\n')+_SB561+_SB190+'\n'+_SY605+_SP524+_SB602+(((_SP156+_SB72)+_SY0+'smr23_end(const Args& args, const ItemId& id, const Slot& sl, int runtime_nt, int runtime_items,\nint w')+_SY71+' int NT=FIXED_NT ? FIXED_NT : runtime_nt;\nconst int items=WHOLE_TILE ? KCH : runtime_items;\n')+_SY605+_SP415+_SP524+_SX415+_SB602+r"""#endif
"""+_SP414+'const int chunk = args.slot_cap;\n'+_SY525+r"""#pragma unroll
"""+_SY607+'S.mix = (args.mode_hi >> 4) & 1;\n'+_SY615+((_SB9+'THREADS, MOE_TINY ? 2 : MF_CTA_MIN) moe_stream_kernel'+_SX7+'Args args) {\n')+_SX32+r"""uint8_t smem[];
""")+_SP613+(('uint8_t* tab = smem + stages * STAGE + (MOE_HELPER ? stages*PAIR*SC_ITEM_BYTES : mf_scratch_bytes(R));\nuint8_t* loc8 = '+_SX81+'smem + stages*STAGE : tab;\nint16_t* route_tok = reinterpret_cast<int16_t*>(tab + ('+_SX81+'0 : ((R+15)&~15)));\n')+_SP497+(_SP347+_SX81+'0 : ((R+15)&~15)) + 4 * ((R + 7) & ~7));\n'))+_SX613+'if (MOE_HELPER) mbar_init(ready0 + 8 * s, 1u);\n'+_SY551+'for (int base = warp * 32; base < R; base += 4 * THREADS) {\nint idv[4];\n'+_SY384+'idv[j] = r < R ? __ldg(args.topk_ids + r) : 0;\n}\n'+_SY384+'const uint8_t l = r < R ? local_of(idv[j] ^ alter, start) : (uint8_t)255;\nif (r < R) loc8[r] = l;\nconst uint32_t m = __match_any_sync(0xffffffffu, (unsigned)l);\nif (l != 255 && lane == __ffs(m) - 1) atomicAdd(&S.cnt[l], __popc(m));\n'+_SY29+_SP604+': (MOE_WGHOT && ((n0'+_SY85+') ? ((n0 + 7) & ~7) * ROW'+_SY340+_SX607+(('if (((n0'+_SY85+') {\nif (lane == 0) {\nif (bad) tma_load_1d')+_SY17+' + ITEM_BYTES, args.bank, ((n0+7)&~7)*ROW_BYTES, full0 + 8 * st);\nelse tma_load_4d'+_SY17+(_SB485+'\n'))+_SX606+_SY611+_SP539+_SP567+'const int npw = (wsl.n + 7) & ~7;'+_SY341+'wg_row_off(id.slot, id.kc, 0, 0, npw);\nconst size_t rstep = 8192;\nconst uint32_t rbytes = (uint32_t)npw * RB;\n'+_SY526+'const bool hot = ((wsl.n'+_SY85+';\nif (hot) rbytes = ((wsl.n+7)&~7)*ROW_BYTES;\n'+_SY612+_SP539+_SY555+'if (rnd > 0'+_SY56+_SX493+_SY277+'#if MOE_TMA\nif (lane == 0) {\n'+_SY619+_SB493+_SY493+'}\n'+_SP615+_SY603+"""#if MF_ALIAS_TABLES && MOE_WIDE
int (*tb_cnt)[NLOCAL]=reinterpret_cast<int(*)[NLOCAL]>(smem+stages*STAGE+((R+15)&~15));
#else
__shared__ int tb_cnt[NWARP][NLOCAL];
#endif
"""+_SP601+'#if !MOE_WG && !MOE_W8 && 0\n'+_SP603+(r"""*"""+_SP2+(_SP337+'v[h];\n'))+_SB601+'const LaneOff lo_off = lane_offsets(w, lane,args.kmsk,args.ksb);\n'+_SB618+(_SP156+('if (args.mode & 1) {\nrun_range<0>(go'+_SP33+'\n'))+_SP59+(((('else if (NT==1) {\nrun_range<1>(go'+_SP33+'\n')+_SP503+'\n')+_SP0+r"""a=0;a<1;++a) {
"""+_SP0+'b=0;b<4;++b) acc[a][b]=0.f;\n}\n}\nelse if (NT==2) {\n')+_SX56)+_SP59+'else if (NT==3) {\nrun_range<3>(go'+_SP33+'\n'+_SP59+'#if MOE_WIDE\nelse if (NT==4) {\n'+_SX530+'else if (NT==5) {\n'+_SP505+_SP59+'else if (NT==6) {\n'+_SX505+_SP59+'else if (NT==7) {\n'+_SY505+_SP59+'else {\n'+_SB505+_SP59+r"""#else
else {
"""+_SX530+r"""#endif
#else
"""+_SB291+_SP236+_SB303+_SB293+'tile_end(args, id, sl, NT, got, w, lane, acc);\n'+_SP568+r"""#endif
}
"""+_SX600+'__shared__ float red[NCONS * 16], sq[16];\n'+_SB609+_SX617+'if (PH == 0 && total > 0) {\n'+_SY535+'for (int r = begin; r < end; r += stride) {\n'+_SX541+_SY606+'if ((lane & 3) == 0) {\nfloat* rw = red + '+_SX83+';\n'+_SP542+'gt += red[w * 16 + tid * 2];\nup += red[w * 16 + tid * 2 + 1];\n'+_SB532+_SP617+_SX49+'}\ntemplate <int PH>\n'+_SX624+_SY600+_SY73+'\n'+_SP609+_SP608+_SX608+'return ('+_SX81+'0 : (size_t)((R+15)&~15)) + 4*(size_t)((R+7)&~7) + (MOE_HELPER?3:2)*MAX_STAGES*sizeof(uint64_t);\n'+_SB548+'return '+_SX127+'ITEM_BYTES + (size_t)mf_rows_bytes(nmax) + (MOE_HELPER ? SC_ITEM_BYTES : 0)) + mf_scratch_bytes(R) + tables_bytes(R);\n'+_SY524+_SY601+_SB608+(('a.slot_cap=(int)nmax; a.stage_bytes = MOE_TINY ? '+_SB126+'TROW : PAIR * (ITEM_BYTES + mf_rows_bytes((int)nmax));\na.mode = (int)mode;\n')+_SB471)+_SB617+((('if ('+_SP349+') {\ntypedef CUresult (*EncFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\nconst cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n')+_SY320+'static EncFn enc = nullptr;\nif (!enc) {\nvoid* fn = nullptr;\n')+_SY91+('("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q));\nenc = reinterpret_cast<EncFn>(fn);\n}\nTORCH_CHECK(a.rcap >= WGH_BOX, "hot-slot tensor maps need >= 64 gathered routes");\n'+_SP460+_SP459+_SY310+_SY496+('\nfor (int b = 0; b < 2; ++b) {\nvoid* base = b ? (void*)inter.data_ptr() : (void*)xn->data_ptr();\nconst CUresult r = enc(b ? &a.tm_in[nt-1] : &a.tm_x[nt-1], '+_SY63+'4'+_SB206)))+_SX547+_SX383+r"""}
#endif
"""+_SY604+_SB600
MOE_V73_CPP_DECLS=((_SX24+('int64_t moe_init();\nint64_t '+_SB128+_SP218+';'+_SP216+';\nint64_t moe_static_smem();\nint64_t moe_sm_count();\nint64_t moe_smem_per_sm();\n'))+_SX588+_SY404+(_SY40+'pre_w, '+_SY40+'xn, double pre_eps);\nvoid moe_set_l2pf(int64_t ptr, int64_t bytes);\n'))
PDL_MACRO_SRC=_SY584+r"""#endif
"""
def _moe_variant(ns:str,gather:int,wide:int,tiny:int,pair,pdl_entry:bool=True,src:str=None)->tuple[str,str]:
 funcs=["moe_init","moe_smem_bytes","moe_occupancy","moe_static_smem","moe_sm_count","moe_smem_per_sm","moe_stream","moe_set_l2pf"]
 def once(text,old,new):
  assert text.count(old)==1,(ns,old);return text.replace(old,new)
 cu=(f"#define MOE_GATHER {gather}\n#define MOE_WIDE {wide}\n#define MOE_TINY {tiny}\n#define MOE_PAIR {pair}\n" "#define MOE_OPTS 0\n#define MOE_WG 0\n#define MOE_W8 0\n")+(MOE_V73_CUDA_SRC if src is None else src);cpp=MOE_V73_CPP_DECLS
 if pdl_entry:
  cu=PDL_MACRO_SRC+cu;cu=once(cu,' moe_stream_kernel'+_SX7+'Args args) {',(' moe_stream_kernel'+_SX7+'Args args) {\n  if ('+_SB64+'!(args.mode_hi & 4096)) DL_PDL_ENTRY();'));cu=once(cu,_SX151+'__syncthreads();\n#if MOE_OPTS\n',(_SX151+'__syncthreads();\n'+_SX470+'#if MOE_OPTS\n'))
  for k in("tiny_phase_single","tiny_phase16","tiny_phase8","tiny_phase8_three"):
   if f" {k}(Args args) {{" not in cu:
    continue
   ie=" && !(args.mode_hi & 32)" if k=="tiny_phase_single" else "";cu=once(cu,f" {k}(Args args) {{",f" {k}(Args args) {{\n  if (PH == 0 && (args.mode & (1 << 30)){ie}) DL_PDL_ENTRY();")
  cu=once(cu,"if (a.mode & FLAG_PDL) {\n","if (a.mode & (FLAG_PDL | (1 << 30))) {\n")
  if(_SP205)in cu:
   cu=once(cu,_SP205,_SP205+'\n  if (args.mode & (1 << 30)) DL_PDL_ENTRY();')
  for k,nt in(("tiny_phase_single<0>",512),("tiny_phase16<0>",512),("tiny_phase8_three<0>",256),("tiny_phase8_joined",256)):
   if f"{k}<<<(unsigned)grid, {nt}, smem, stream>>>(a);" not in cu:
    continue
   cu=once(cu,f"{k}<<<(unsigned)grid, {nt}, smem, stream>>>(a);",f"    {{ cudaLaunchConfig_t c0 = cfg; c0.blockDim = dim3({nt}); c0.numAttrs = (a.mode & (1 << 30)) ? cfg.numAttrs : 0;" f" C10_CUDA_CHECK(cudaLaunchKernelEx(&c0, {k}, a)); }}")
  if "tiny_phase8_joined_e" in cu:
   cu=cu.replace(_SP522,_SB277+' else '+_SP522)
 cu=once(cu,"namespace moe {",f"namespace {ns} {{");cu=once(cu,'}\n#define DL_MOE_NS_END\n',f"}}  // namespace {ns}\n");head,tail=cu.split(f"}}  // namespace {ns}");tail=tail.replace("moe::",f"{ns}::")
 for f in funcs:
  new=f.replace("moe_",ns+"_",1);tail=once(tail,f" {f}(",f" {new}(");cpp=once(cpp,f" {f}(",f" {new}(")
 return head+f"}}  // namespace {ns}"+tail+"\n",cpp.replace(_SX24,"")+"\n"
_S9_DECODER='\n'+_SB0+'unsigned s9_pair(unsigned word) {\n unsigned v;\n '+_SX520+' return v;\n}\n'
def _s9_source(src,wide):
 at=src.index('\n',src.index('constexpr int THREADS ='));guard=('static_assert(MF_LOCAL && !MOE_HELPER && MOE_WIDE && !MOE_TINY && !MOE_PAIR, "S9 active wide reader");' if wide else(_SX336+', "S9 active helper reader");'));src=src[:at]+'\n'+guard+'\n'+_S9_DECODER+src[at:]
 if not wide:
  old='for (int '+_SY502;assert src.count(old)==1;src=src.replace(old,'for (int j = 0; j < 8; ++j) o[j] = s9_pair(word_of(b,j>>1) >> ((j&1)*6));')
 else:
  for _ in range(2):
   begin=src.index('const uint2 packed_sc=lds64(st+L.sraw);');end=src.index('const uint32_t smr27_base=',begin);assert 'fs3' in src[begin:end];src=src[:begin]+'const uint2 s9_sc=lds64(st+L.sraw);\n'+_SP480+_SX480+src[end:]
 return src
def _tecnt_small(src):
 def one(s,old,new,n=1):
  assert s.count(old)==n,(old[:60],s.count(old));return s.replace(old,new)
 rel=_SP135+_SY456;new=_SX95+_SB153+_SB495+'}\n';sig=_SB190;sig_te=_SY282
 def te_body(body):
  body=one(body,sig,sig_te)
  for tgt in(_SX209,"doneB + id.slot"):
   body=one(body,rel%tgt,new%tgt)
  return body
 h_te=_SY0+_SB279;h_s2=_SX28+_SY0+_SP517;i,j=src.index(h_te),src.index(h_s2);assert i<j;k=j+len(h_s2);nxt=min(x for x in(src.find("\n__device__ ",k),src.find("\ntemplate",k))if x>0)+1;helper=_SB0+_SB286+_SY252+'return old == NCONS - 1;\n}\n';te_old=src[i:j];src=src[:i]+helper+te_old+te_body(te_old)+te_body(src[j:nxt])+src[nxt:];src=one(src,_SY94,_SY94+_SP73);a=src.index(_SY46,src.index("__shared__ unsigned te_cnt[16];"));src=src[:a]+_SX73+src[a:];disp=_SY468;d=src.index(disp);b=src.rindex(_SB96,0,d);src=src[:b]+_SY153+src[b+len(_SB96):];src=one(src,disp,disp.replace("w, lane, acc);","w, lane, acc, te_cnt, te_seq);")+"++te_seq;\n");return src
for _tecnt_f in(_tecnt_small,):
 MOE_V73_CUDA_SRC=_tecnt_f(MOE_V73_CUDA_SRC)
del _tecnt_small,_tecnt_f
for _rel_old,_rel_new,_rel_n in(((_SP96+(_SP113)),_SP96+'red_release_add(',4),):
 assert MOE_V73_CUDA_SRC.count(_rel_old)==_rel_n,_rel_old;MOE_V73_CUDA_SRC=MOE_V73_CUDA_SRC.replace(_rel_old,_rel_new)
del _rel_old,_rel_new,_rel_n
SM_CUDA_SRC,SM_CPP_SRC=_moe_variant("smoe",0,0,0,0)
QM_CUDA_SRC,QM_CPP_SRC=_moe_variant("qmoe",0,0,0,0)
QM_CUDA_SRC="#define MOE_S2 1\n"+QM_CUDA_SRC
GM_CUDA_SRC,GM_CPP_SRC=_moe_variant("gmoe",1,0,0,0)
for _wide_old,_wide_new in(('#endif\n'+_SY0+'cp_async16',_SY0+'tma_load_3d(uint32_t'+_SB115+'int k, int route, int kc'+_SP93+'.tensor.3d'+_SX57+', {%2, %3, %4}], [%5];\\n"\n:: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(route), "r"(kc), "r"(bar'+_SB65+_SY0+'cp_async16'),(_SY0+'wg_fence()','// SW128 is anchored at the 1024-byte boundary: WGMMA base field is zero.\n'+_SB0+'uint64_t wg_desc_sw128_k256(uint32_t rows) {\n'+_SY307+'       | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n'+_SP16+'wg_fence()'),(_SB511,'const uint64_t d0=wg_desc_sw128_k256(st+ITEM_BYTES);'),('wgx_desc_add(d0,(2*(ig*4+GK*g+q)*lbo)>>4)',_SX339),('else tma_load_4d'+_SY17+_SB485,(('else {\n'+_SB357+_SP39+';\n')+_SX0+'q = 0; q < 4; ++q)\ntma_load_3d(dst + q * ((n0+7)&~7) * 128, &args.tm_x[(n0-1)/8], q*64, route00, kc0+i, full0+8*st);\n}')),((_SB493+('0, wsl.route0, '+_SY216)),(('if (lane == 0) {\nconst uint32_t dst = sbase'+_SP39+';\nconst CUtensorMap* map = id.phase ? &args.tm_in[(wsl.n-1)/8] : &args.tm_x[(wsl.n-1)/8];\n')+_SX0+'q = 0; q < 4; ++q)\n'+_SB476+'\n}')),(_SP460+_SP459+_SY310+_SY496,'const cuuint64_t dims[3] = {(cuuint64_t)KCI, (cuuint64_t)a.rcap, (cuuint64_t)KCH};\nconst cuuint64_t strides[2] = {(cuuint64_t)RPITCH * 2, (cuuint64_t)a.rcap * RPITCH * 2};\nconst cuuint32_t es[3]={1,1,1};\nfor(int nt=1;nt<=8;++nt){\nconst cuuint32_t box[3]={64,(cuuint32_t)(nt*8),1};'),(_SY63+'4'+_SB206+_SP77+'NONE, '+_SY51+'L2_128B,',_SY63+'3'+_SB206+_SP77+'128B, '+_SY51+'L2_128B,')):
 assert MOE_WIDE_SRC.count(_wide_old)==1;MOE_WIDE_SRC=MOE_WIDE_SRC.replace(_wide_old,_wide_new,1)
del _wide_old,_wide_new
def _tecnt_port(src):
 def one(s,old,new,n=1):
  assert s.count(old)==n,(old[:60],s.count(old));return s.replace(old,new)
 head=_SB72+_SY0+'smr23_end(';i=src.index(head);j=src.index(_SY0+'plan_sched(',i);body=src[i:j];body=one(body,_SB190,_SY282);rel=_SP135+_SY456;new=_SX95+_SB153+_SB495+'}\n'
 for tgt in(_SX209,"doneB + id.slot"):
  body=one(body,rel%tgt,new%tgt)
 helper=_SB0+_SB286+_SY252+'return old == NCONS - 1;\n}\n';src=src[:i]+helper+body+src[j:];src=one(src,_SY94,(_SY94+_SP73));k=src.index("__shared__ unsigned te_cnt[16];");a=src.index(_SY46,k);src=src[:a]+_SY46+_SX73+src[a+len(_SY46):];c1=src.index(_SP484);b=src.rindex(_SB96,0,c1);src=src[:b]+_SY153+src[b+len(_SB96):];src=one(src,_SP484,_SB468,9);src=one(src,_SP503,'smr23_end<1'+_SY351+'cnt, te_seq);');last=src.rindex(_SB468);e=src.index('}\n#endif\n'+_SY291,last);src=src[:e]+'}\n#endif\n++te_seq;\n'+_SY291+src[e+len('}\n#endif\n'+_SY291):];return src
for _tecnt_f in(_tecnt_port,):
 MOE_WIDE_SRC=_tecnt_f(MOE_WIDE_SRC)
del _tecnt_port,_tecnt_f
for _rel_old,_rel_new,_rel_n in(((_SP96+(_SP113)),_SP96+'red_release_add(',2),(_SX263,_SB467,1),("__nanosleep(128);","__nanosleep(32);",2),(_SX148,_SX94,1)):
 assert MOE_WIDE_SRC.count(_rel_old)==_rel_n,_rel_old;MOE_WIDE_SRC=MOE_WIDE_SRC.replace(_rel_old,_rel_new)
del _rel_old,_rel_new,_rel_n
WM_CUDA_SRC,WM_CPP_SRC=_moe_variant("wmoe",1,1,0,0,src=MOE_WIDE_SRC)
Q9_CUDA_SRC=_s9_source(QM_CUDA_SRC,False).replace('qmoe','q9me')
Q9_CPP_SRC=QM_CPP_SRC.replace('qmoe','q9me')
S9_CUDA_SRC=_s9_source(SM_CUDA_SRC,False).replace('smoe','s9me')
S9_CPP_SRC=SM_CPP_SRC.replace('smoe','s9me')
def _pf_moe(src):
 def one(t,old,new):
  assert t.count(old)==1,(t.count(old),old[:80]);return t.replace(old,new)
 src=one(src,_SY95+'\nconst int wg_nt_min =',('float pf_x = 0.f;   // posto_fold v06\nif (args.pre_w != nullptr) {\n'+_SX6+'\nif (lane < M) pf_x = __ldc'+_SB50+'float*>(args.pre_w) + lane);\n}\n'+_SY95+'\nconst int wg_nt_min ='));disp='#if MOE_S2 && !MOE_WIDE\n'+_SY465;src=one(src,disp,((_SB335+'\nconst float pr = rsqrtf(pf_x * (1.f / H) + args.pre_eps);\n')+_SX0+("""nt = 0; nt < NTMAX; ++nt) {
if (nt < NT) {
const int tok = nt * 8 + 2 * (lane & 3);
const int k0 = tok < sl.n ? (int)route_tok[sl.route0 + tok] : 0;
const int k1 = tok + 1 < sl.n ? (int)route_tok[sl.route0 + tok + 1] : 0;
const float r0 = """+_SX13+' pr, k0), r1 = '+_SX13+""" pr, k1);
acc[nt][0] *= r0; acc[nt][2] *= r0; acc[nt][1] *= r1; acc[nt][3] *= r1;
}
}
}
"""))+disp);return src
Q9_CUDA_SRC=_pf_moe(Q9_CUDA_SRC)
del _pf_moe
W9_CUDA_SRC=_s9_source(WM_CUDA_SRC,True).replace('wmoe','w9me')
_V54P={True:((_SP624+(('mix = (args.mode_hi >> 4) & 1;\n    '+_SX307)+_SB384)),_SB571,(_SB621+_SX388)),False:((_SP624+('tail_code = nsl * ITEMS_A + (nsl - S.ntail) * (RT_B * KCH);\n'+_SB384)),_SB571,(_SB621+_SX388)),}
def _v54p_plan(src,wide):
 plan,fin,host=_V54P[wide]
 def rep(t,old,new,n=1):
  assert t.count(old)==n,old;return t.replace(old,new)
 i=src.index(_SY0+'plan_sched(Sched& S, const Args& args, int M, int lane) {');d,k=0,src.index("{",i)
 while True:
  d+={"{":1,"}":-1}.get(src[k],0)
  if d==0:
   break
  k+=1
 src=src[:i]+plan+src[k+1:];fields="int plan_chunk, plan_forced_log;\nuint32_t plan_chunk_inv, plan_grid_inv;\nint plan_geometry[6][6];\n"
 if wide:
  src=rep(src,"int slot_cap;\n","int slot_cap;\n"+fields);pro=_SY46+_SX73;hst=_SB471
 else:
  src=rep(src,"int mode_hi;\n","int mode_hi;\n"+fields);pro=_SX73+_SY46;hst='a.mode = (int)mode;\n'+_SX173+'\n'
 src=rep(src,pro,fin+"\n"+pro);src=rep(src,hst,hst+host+"\n");src=rep(src,"plan_sched(S, args, M, lane);","plan_sched(S, args, M, warp, lane);",src.count("plan_sched(S, args, M, lane);"));src=src.replace("if (warp == 0) plan_sched(S, args, M, warp, lane);","if (warp < NWARP) plan_sched(S, args, M, warp, lane);");assert "if (warp == 0) plan_sched" not in src and "S.f_lo = range_lo(j" not in src;return src
W9_CUDA_SRC=_v54p_plan(W9_CUDA_SRC,True)
S9_CUDA_SRC=_v54p_plan(S9_CUDA_SRC,False)
Q9_CUDA_SRC=_v54p_plan(Q9_CUDA_SRC,False)
W9_CPP_SRC=WM_CPP_SRC.replace('wmoe','w9me')
W168_HELPERS=('// (decode_wide w168 = MoE-board v168) first range only: eight route rows per warp iteration, four lanes per row.\n'+_SY0+'first_rows(uint32_t dst, const __nv_bfloat16* x, const int16_t* routes, int route0, int n, int kc,\n'+_SX206+') {\nconst int rows = hot ? ((n + 7) & ~7) : n;\nconst uint32_t col = (lane & 3) * 16, plane = rows * 128;\n'+_SB13+"""first = 0; first < rows; first += 8) {
const int row = first + (lane >> 2);
if (row < rows) {
const bool valid = row < n;
const uint32_t input_row = valid ? (uint16_t)routes[route0 + row] : 0;
const char* srow = reinterpret_cast<const char*>(x) + (size_t)input_row * (H * 2) + (size_t)kc * (KCI * 2) + col;
// SWIZZLE_128B permutes 16 B chunks by smem ADDRESS bits [7:9] (TMA and the wgmma descriptors both use the absolute address);
// the layer's stage row buffers are only 128 B aligned, so the phase is ((dst >> 7) + row) & 7, not row & 7 (v168's board stages)
const uint32_t base = hot ? row * 128 + (col ^ ((((dst >> 7) + row) & 7) * 16)) : row * BROW + col;
"""+_SX0+_SY197+'\nconst uint32_t offset = hot ? (base ^ ((sector & 1) * 64)) + (sector >> 1) * plane : base + sector * 64;\n'+_SP13+_SY473+"""
}
}
}
// raise the pending count before the deferred copy-completion arrival
"""+_SB156+'\\n" :: "r"(bar) : "m'+_SY3+'first_expect_weight(uint32_t bar, uint32_t bytes) {\n'+_SY453+'}\n')
W168_GATHER=("""} else if (DW_FG && warp == NWARP + 1) {
// (decode_wide w168 = v168's gather warp; body = the layer's W03g gather warp, ext 6398) this CTA's routes -> xn, then xn_ready
while (!tables_ready) __nanosleep(32);
"""+_SX75+'if (MOE_GATHER && !prenorm) {\nconst int nrg = S.off[NLOCAL];\nint gdone = 0;\n'+_SB13+'r = blockIdx.x; r < nrg; r += args.grid) {\nconst uint4* xr = '+_SX1+'args.x + (size_t)route_tok[r] * H);\n#pragma unroll 1\n'+_SX89+'uint4 v[8];\n'+_SX0+'j = 0; j < 8; ++j) v[j] = xr[lane + 32 * (8 * h + j)];\n'+_SX0+'j = 0; j < 8; ++j) {\nconst int vt = lane + 32 * (8 * h + j);\n*'+_SP2+_SP337+"""[j];
}
}
++gdone;
}
if (gdone) {
"""+_SX16+'__syncwarp();\n'+_SY259+'}\n}\n')
def _dw_w168(src):
 def rep(t,old,new):
  assert t.count(old)==1,(t.count(old),old[:80]);return t.replace(old,new,1)
 src=rep(src,_SX492,'#define DW_FG (MOE_GATHER && MOE_WIDE && !MOE_OPTS && !MOE_PAIR && !MOE_WG && !MOE_TINY && !MOE_W8)   // decode_wide w168\nconstexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER + DW_FG) * 32;');src=rep(src,_SB9+'THREADS',W168_HELPERS+(_SB9+'THREADS'));src=rep(src,"const bool pre_direct = MOE_SLOTROWS && MOE_TMA && !prenorm && !ids_early;",(_SP467+'const bool first_direct = DW_FG && MOE_TMA && !prenorm && !ids_early;   // (v168) first range rows straight from x'));src=rep(src,_SY181,('if (first_'+_SX121+'(full0 + 8 * st, PAIR * '+_SX106+');\nelse '+_SY181));src=rep(src,_SB491,"const int rows_target = first_direct ? 0 : MOE_GATHER ? S.off[NLOCAL] : (prenorm ? M : 0);");src=rep(src,'if (pre_direct) {\nif (lane < n0)\ntma_load_1d'+_SY17+' + ITEM_BYTES + lane * BROW,',('if (first_direct) {   // (v168) per-row cp.async into the stage, registered on its mbarrier; lane 0 = the sole producer arrival\nfirst_rows'+_SY17+' + ITEM_BYTES, args.x, route_tok, route00, bad ? 0 : n0, kc0 + i,\n'+_SY467+'__syncwarp();\n'+_SB151+'} else if (pre_direct) {\nif (lane < n0)\ntma_load_1d'+_SY17+' + ITEM_BYTES + lane * BROW,'));src=rep(src,_SX16+'}\n}\n'+_SP311,(_SX16+'}\n}\n#if DW_FG\n'+_SB460+_SX16+'rows_slot = 0;\n}\n#endif\n'+_SP311));src=rep(src,"int rbeg = blockIdx.x;","int rbeg = DW_FG ? nr : (int)blockIdx.x;   // (v168) the gather warp gathers");src=rep(src,_SY108+' {',W168_GATHER+(_SY108+' {'));return src
W9_CUDA_SRC=_dw_w168(W9_CUDA_SRC)
def _dw_w9bk(src,gk,pin):
 def rep(t,old,new):
  assert t.count(old)==1,(t.count(old),old[:90]);return t.replace(old,new,1)
 a=src.index(_SY0+'run_range_wgh(');b=src.index("template <int NT>",a);f=src[a:b];f=rep(f,_SX508,_SY263);f=f.replace("A[g&1]","A[(ig*(4/GK)+g)&1]")
 if pin:
  f=rep(f,"uint32_t A[2][GK][4];\n",_SP454);f=rep(f,_SP482,"");f=rep(f,_SP502,"sts128(pin_st,fs0,fs1,fs2,fs3);");f=rep(f,_SX265,"const uint4 pp=lds128_a(pin_ld+ig*16);")
 src=src[:a]+f+src[b:]
 if gk!=2:
  src="#define MF_GK %d\n"%gk+src
 return src
W9_CUDA_SRC=_dw_w9bk(W9_CUDA_SRC,2,True)
def _dw_w163(src):
 def rep(t,old,new,cnt=1):
  assert t.count(old)==cnt,(t.count(old),old[:80]);return t.replace(old,new)
 src=rep(src,(_SB0+(_SB286+_SY252+'return old == NCONS - 1;\n}')),_SB0+r"""bool te_last_arrival(unsigned* ready, int w, int lane, int seq) {
const unsigned epoch = (unsigned)seq + 1u;
unsigned leader;
// (v163) full-warp entry; the owner predicate and the vote result are warp-uniform.
asm volatile("{ .reg .u32 seen; .reg .pred lane0, owner, ready, all_ready;\n"
" setp.eq.u32 lane0, %3, 0;\n"
" @lane0 st"""+_SX126+r"""u32 [%1], %4;\n"
" bar.warp.sync 0xffffffff;\n"
" setp.eq.u32 owner, %2, %5;\n"
" @!owner bra.uni te_flags_done;\n"
"te_flags_retry:\n"
" ld"""+_SY126+'u32 seen, [%6];\\n"\n" setp.ge.u32 ready, seen, %4;\\n"\n'+_SX268+r"""" @!all_ready bra.uni te_flags_retry;\n"
" bar.warp.sync 0xffffffff;\n"
"te_flags_done: selp.u32 %0, 1, 0, owner; }\n"
: "=r"(leader) : "r"(smem_u32(ready + w)), "r"(w), "r"(lane), "r"(epoch),
"r"(seq & (NCONS - 1)), "r"(smem_u32(ready + (lane & (NCONS - 1)))) : "memory");
return leader != 0;
}""");src=rep(src,_SB153,_SY285,2);return src
W9_CUDA_SRC=_dw_w163(W9_CUDA_SRC)
def _kp_um(src):
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old,t.count(old));return t.replace(old,new)
 src=rep(src,_SB0+_SB316,(_SB0+'uint64_t wgx_mk(uint32_t lo, uint32_t hi) { uint64_t d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(hi)); return d; }\n'+_SB0+_SB316));src=rep(src,_SP170+_SY71+'expr int GK=MF_GK;\n',(_SP170+_SY71+' uint32_t um_hi=L.sbase;\nconstexpr int GK=MF_GK;\n'));src=rep(src,_SX339+');',"wgx_mk((uint32_t)d0+((((ig*4+GK*g+q)/4)*(NT*8*128)+((ig*4+GK*g+q)%4)*32)>>4),um_hi));");src=rep(src,"a.ksb=0x60006000u;","a.ksb=0x40000040u;");return src
W9_CUDA_SRC=_kp_um(W9_CUDA_SRC)
def _kp_gk(src):
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old,t.count(old));return t.replace(old,new)
 src=rep(src,'constexpr int GK=MF_GK;\n'+_SY263,'constexpr int GK=NT<=4?4:2;\n'+_SY263);return src
W9_CUDA_SRC=_kp_gk(W9_CUDA_SRC)
def _kp_k3(src):
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old,t.count(old));return t.replace(old,new)
 src=rep(src,_SY482+_SY461+_SY477+'L.msk = kmsk;',('L.lb1'+_SB107+'lane >> 3) * 16);\nL'+_SY335+'L.lb2'+_SB107+'(lane >> 3) & 1) * 16);\nL.msk = kmsk;'));src=rep(src,"const uint32_t bb=st+ITEM_BYTES;\n","");src=rep(src,_SY471,"const uint32_t lb1 = st + L.lb1, lb4 = st + L.lb4, lb2 = st + L.lb2;\n");src=rep(src,_SX28+_SY0+_SX277,(_SB0+"""unsigned s9_pairb(unsigned word, unsigned b) {
 unsigned v;
 asm("lop3.b32 %0,%1,0x03f003f0,%2,0xea;":"=r"(v):"r"(word),"r"(b));
 return v;
}
"""+_SX28+_SY0+_SX277));src=rep(src,_SP480+_SX480,"const uint32_t fs0=s9_pairb(s9_sc.x,L.msk),fs1=s9_pairb(s9_sc.x>>6,L.msk);\nconst uint32_t fs2=s9_pairb(s9_sc.y,L.msk),fs3=s9_pairb(s9_sc.y>>6,L.msk);\n",2);src=rep(src,"a.kmsk=0x0ff00ff0u;","a.kmsk=0x64006400u;");src=rep(src,_SY307,"return (uint64_t)(rows >> 4) | ((uint64_t)1 << 16)\n");return src
W9_CUDA_SRC=_kp_k3(W9_CUDA_SRC)
def _kp_mx(src):
 old=(((_SX87)+_SX468));new=_SB328+'\n';assert src.count(old)==2,src.count(old);return src.replace(old,new)
W9_CUDA_SRC=_kp_mx(W9_CUDA_SRC)
W9_CUDA_SRC='#define MF_HOT_MIN 2\n'+W9_CUDA_SRC
TAIL_HELPERS=('struct TailQ { uint64_t full, empty;'+_SX291+' };\nconstexpr int TJ_PART = 0, TJ_DONEA = 1, TJ_DONEB = 2;\n'+_SB0+'int tail_job(int kind, int idx, int v) { return (idx << 10) | (kind << 8) | v; }\n// Warp-uniform waits (as te_last_arrival): a divergent spin inside the range loop would cost it its uniform registers.\n'+_SY0+r"""tail_post(TailQ* q, int w, int lane, int job) {   // this CTA's gather warp does the gpu-scope release
const int j = q->seq[w];
asm volatile("{ .reg .pred first, done, all_done;\n"
" setp.eq.s32 first, %0, 0;\n"
" @first bra.uni tp_ready;\n"
"tp_retry:\n"
" """+_SY62+r"""done, [%1], %2;\n"
" vote.sync.all.pred all_done, done, 0xffffffff;\n"
" @!all_done bra.uni tp_retry;\n"
"tp_ready: setp.eq.s32 first, %0, 0; }\n"
:: "r"(j), "r"(smem_u32(&q->empty)), "r"((j - 1) & 1) : "memory");
if (lane == 0) {
if (w == 0) q->job = job;
q->seq[w] = j + 1;
mbar_arrive(smem_u32(&q->full));
}
}
// The tile's last K group: the owner warp waits for the other groups' count, clears it and releases the other warps of the CTA.
"""+_SY0+r"""tail_gate(int* cnt, int target, unsigned* go, int w, int lane, int seq) {
asm volatile("{ .reg .u32 seen, zero; .reg .pred lane0, owner, ready, all_ready;\n"
" setp.eq.u32 lane0, %1, 0;\n"
" setp.eq.u32 owner, %0, %2;\n"
" @!owner bra.uni tg_wait_go;\n"
"tg_wait_cnt:\n"
" ld.acquire.gpu.global.b32 seen, [%3];\n"
" setp.ge.s32 ready, seen, %4;\n"
"""+_SX268+r"""" @!all_ready bra.uni tg_wait_cnt;\n"
" mov.u32 zero, 0;\n"
" @lane0 st.global.b32 [%3], zero;\n"
" @lane0 st"""+_SX126+r"""u32 [%5], %6;\n"
" bra.uni tg_done;\n"
"tg_wait_go:\n"
" ld"""+_SY126+'u32 seen, [%5];\\n"\n" setp.ge.u32 ready, seen, %6;\\n"\n'+_SX268+r"""" @!all_ready bra.uni tg_wait_go;\n"
"tg_done: bar.warp.sync 0xffffffff; }\n"
:: "r"(w), "r"(lane), "r"(seq & (NCONS - 1)), "l"(cnt), "r"(target), "r"(smem_u32(go)), "r"((unsigned)seq + 1u) : "memory");
}
""")
def _w9x_a1_worker(src,whole,cold):
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old[:90],t.count(old));return t.replace(old,new)
 src=rep(src,_SB72+_SY0+'smr23_end(',TAIL_HELPERS+(_SB72+_SY0+'smr23_end('));a=src.index(_SY0+'smr23_end(');b=src.index(_SY0+'plan_sched(',a);f=src[a:b];f=rep(f,_SP129+'unsigned* tcnt, int tseq) {',(_SP129+'int tseq, TailQ* tq) {')if whole else(_SP129+'unsigned* tcnt, int tseq, TailQ* tq) {'));f=rep(f,'__syncwarp();\nint old = 0;\n'+_SP472+_SX519,'__syncwarp();\nif (id.kc + items != KCH) { '+("" if whole else(_SP198+'PART, gid * NCONS, items)); '))+'return; }\ntail_gate(args.part_cnt + gid * NCONS, KCH - items, &tq->go, w, lane, tseq);\n');f=rep(f,"const int pslot = id.gid * NCONS + w;\n","const int gid = id.gid;\nconst int pslot = gid * NCONS + w;\n");f=rep(f,"if (lane == 0) args.part_cnt[pslot] = 0;\n","")
 if whole:
  f=rep(f,_SX16+_SX95+_SY285+'red_release_add(args.'+_SX209+', NCONS);\n}\n'+_SX47+_SB469+'}\n',_SX16);f=rep(f,_SX95+_SY285+_SY273+'}\n'+_SX47+_SP150+'}\n',"")
 elif not cold:
  f=rep(f,_SY314,"if (!MOE_W8 && !(args.mode_hi & 1)) {",2)
 else:
  f=rep(f,_SY314,"if (!MOE_W8 && (args.mode_hi & 1)) {",2);f=rep(f,_SX47+_SB469+'}\n',(_SX47+(_SP198+'DONEA, id.slot * RT_A + id.rt, NCONS));\n}\n')));f=rep(f,_SX47+_SP150+'}\n',(_SX47+(_SP198+'DONEB, id.slot, NCONS));\n}\n')))
 src=src[:a]+f+src[b:];src=rep(src,_SP73,(_SY34+'TailQ tq;\n')+("" if whole else _SP73));src=rep(src,_SX73,"if (tid < NCONS) tq.seq[tid] = 0;\n"+("" if whole else _SX73));src=rep(src,_SP263,(_SP263+'tq.go = 0;\nmbar_init(smem_u32(&tq.full), NCONS);\nmbar_init(smem_u32(&tq.empty), 1u);\n'));src=src.replace("acc, te_cnt, te_seq);","acc, te_seq, &tq);" if whole else "acc, te_cnt, te_seq, &tq);");src=rep(src,_SY259+'}\n}\n#if MOE_HELPER\n',(_SY259+'}\n}\n'+_SB13+'j = 0; ; ++j) {\nmbar_wait(smem_u32(&tq.full), j & 1);\nconst int job = tq.job;\nif (job < 0) break;\n'+_SY96+_SB168+_SB270+_SX252+'}\n}\n#if MOE_HELPER\n'))
 if whole:
  src=rep(src,"++te_seq;\n#else\n",(_SP344+' ? tail_job(TJ_PART, id.gid * NCONS, got)\n: id.phase ? tail_job(TJ_DONEB, id.slot, NCONS) : tail_job(TJ_DONEA, id.slot * RT_A + id.rt, NCONS));\n++te_seq;\n#else\n'))
 src=rep(src,'}\n#endif\n{\n'+_SP149,('}\n#endif\ntail_post(&tq, warp, lane, -1);\n{\n'+_SP149));return src
W9_CUDA_SRC=_w9x_a1_worker(W9_CUDA_SRC,True,False)
def _w9x_a1_pred(src):
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old[:90],t.count(old));return t.replace(old,new)
 a=src.index(_SY0+'smr23_end(');b=src.index(_SY0+'plan_sched(',a);f=src[a:b];f=rep(f,(('if (tok < n) {\nconst float gt = '+_SX2+'acc[nt][0] * gsv)), up = '+_SX2+'acc[nt][2] * gsv));\n#if MOE_WG\n')+_SP415+(((_SP196+'(col / KCI)'+_SP40+') * RPITCH + (col & (KCI-1))')+_SX19+_SY57+') * I + col'+_SX19+'#endif\n}\nif (tok + 1 < n) {\nconst float gt = ')+_SX2+'acc[nt][1] * gsv)), up = '+_SX2+'acc[nt][3] * gsv));\n#if MOE_WG\n')+_SX415+(_SY501+_SX19+_SY57+' + 1) * I + col'+_SX19+'#endif\n}\n')),(_SX369+(('__nv_bfloat16* row0 = args.inter + (((uint32_t)col / KCI)'+_SP40+') * (uint32_t)RPITCH + (col & (KCI-1));\nif (tok < n) *row0 = v0;\n')+_SP167+'\n')));f=rep(f,_SP162+_SB371,_SP385+'float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;\ns0 = tok < n ? s0 : 0.f; s1 = tok + 1 < n ? s1 : 0.f;\n');return src[:a]+f+src[b:]
W9_CUDA_SRC=_w9x_a1_pred(W9_CUDA_SRC)
def _w9x_a1_one(src):
 import re
 def rep(t,old,new,n=1):
  assert t.count(old)==n,(old[:90],t.count(old));return t.replace(old,new)
 a=src.index(_SY153);a=src.index(_SP156+'if (args.mode & 1) {\nrun_range<0>(',a);b=src.index(_SP344,a);f=src[a:b];RUN='run_range<%d>(go'+_SP33+'\n';new=_SP156+'float acc[NTMAX][4];\n'
 def zero(n):
  return(_SP0+'a=0;a<%d;++a) {\n'+_SP0+'b=0;b<4;++b) acc[a][b]=0.f;\n}\n')%n
 new+="if (args.mode & 1) {\n"+zero(8)+RUN%0+"}\n"
 for k in range(1,9):
  new+=("else if (NT==%d) {\n"%k if k<8 else "else {\n")+zero(k)+RUN%k+"}\n"
 new+=('smr23_end<0'+_SY351+'seq, &tq);\n');src=src[:a]+new+src[b:];src=rep(src,'const int w = warp;\nfloat acc[NTMAX][4];\n'+_SY219+'int s = 0;\n',"const int w = warp;\nint s = 0;\n");a=src.index(_SY0+'smr23_end(');b=src.index(_SY0+'plan_sched(',a);f=rep(src[a:b],"for (int nt = 0; nt < NTMAX; ++nt) {\nif (nt < NT) {\n","for (int nt = 0; nt < NTMAX; ++nt) {\nif (nt >= NT) break;\n{\n",4);return src[:a]+f+src[b:]
W9_CUDA_SRC=_w9x_a1_one(W9_CUDA_SRC)
def _w9xs_min(s):
 for o,n in((_SY511+_SY466,'const int x=d.phase?code-TA:code, tile=x>>(KCH==32?5:4);\nd.kc=x&(KCH-1);\nd.slot=tile>>(d.phase?4:5); d.rt=tile&((d.phase?RT_B:RT_A)-1); d.gid=d.phase?S.nsl*RT_A+tile:tile; return d;\n'),(_SX206+') {\n',(_SX206+', bool bind = true) {\n')),((_SB156+('\\n'+_SY83)),('if (bind) '+_SB156+('\\n'+_SY83))),(_SX157+_SY271,(_SX157+'const int w9f = 9, w9early = 1 + ((w9f >> 4) & 3);\nconst uint8_t* ws_late = nullptr;\n'+_SY271)),(_SB494,('if (!(w9f & 128) && '+_SB209+'icAdd(work, 1);\n')),(_SB252+'if (lane == 0) {\n',(_SB252+'ws_late = ws0;\nif (lane == 0) {\n')),('if (!skip_w) tma_load_1d_hint'+_SY17+_SY170,('if (!skip_w && !(first_direct && (w9f & 8) && i >= w9early)) tma_load_1d_hint'+_SY17+_SY170)),('__syncwarp();\nif (lane == 0) spec_pre = 1;\n',('__syncwarp();\nif ((w9f & 128) && '+_SB209+'icAdd(work, 1);\nif (lane == 0) spec_pre = 1;\n')),(_SX16+'#if MOE_TMA\n',('if (!(first_direct && (w9f & 4))) '+_SX16+'if (first_direct && (w9f & 1) && lane == 0) spec_skip = 0;\n#if MOE_TMA\n')),(_SY467,('!bad && MOE_WGHOT && ((n0'+_SY85+', full0 + 8 * st, lane, !(w9f & 2));\nif (!(w9f & 2)) {\n')),(_SB151+'} else if (pre_direct) {\n',(_SB151+'}\n} else if (pre_direct) {\n')),('#endif\n}\n(void)rt0;\n',('#endif\nif (first_direct && (w9f & 2)) {\nfor (int i = 0; i < k; i += PAIR) {\nconst int st = i / PAIR;\n'+_SB156+'\\n" :: "r"(full0 + 8 * st) : "memory");\n__syncwarp();\n'+_SB151+"""}
}
if (first_direct && (w9f & 8) && lane == 0 && !skip_w) {
for (int i = w9early; i < k; ++i) {
const int st = i / PAIR, sub = i % PAIR;
tma_load_1d_hint"""+_SY17+""", ws_late + (size_t)i * ITEM_BYTES, ITEM_BYTES, full0 + 8 * st, pol);
}
}
}
(void)rt0;
""")),(_SB460+_SX16+'rows_slot = 0;\n',("if (!id.phase && rows_slot < 0 && i0 > 0 && ((9) & 64)) direct = true;\nelse if (!id.phase && rows_slot < 0) {   // (w169) gathered rows published? else this range's rows come straight from x\nint v = 0;\nif (lane == 0) v = ld_acquire(xn_ready);\nv = "+_SX13+' v, 0);\nif (v >= S.off[NLOCAL]) { fence_proxy_async_global(); rows_slot = 0; }\nelse direct = true;\n')),(_SP282,(('if (DW_FG && '+_SX121+'(full0 + 8 * s, PAIR * '+_SX106+');   // (w169) rows by cp.async\nelse ')+_SP282)),('if (direct) {\n'+_SP74+_SB56+_SB71,(('if (direct) {\n#if DW_FG\nfirst_rows(sbase'+_SP39+', args.x, route_tok, wsl.route0, wsl.n, id.kc + i + sub,\nMOE_WGHOT && ((wsl.n'+_SY85+', full0 + 8 * s, lane);   // (w169)\n#else\n')+_SP74+_SB56+_SB71)),(_SP74+_SB56+_SB71+'}\n',(_SP74+_SB56+_SB71+'#endif\n}\n')),('}\n#else\nif (!skip_w)\n',('}\n#if DW_FG\nif (direct) { __syncwarp(); if (lane == 0) '+_SP125+"); }   // (w169) after every lane's cp.async registration\n#endif\n#else\nif (!skip_w)\n")),):
  assert s.count(o)==1,o[:60];s=s.replace(o,n)
 return s
W9_CUDA_SRC=_w9xs_min(W9_CUDA_SRC)
def _a4_gtw(t,on):
 nf=_SX469+_SX75
 if "NF" in on and "if (!tabs) {\n"+nf not in t:
  t=t.replace(nf,"if (!tabs) {\n"+nf+"}\n")
 p='if ('+_SB64+'!(args.mode_hi & 4096)) DL_PDL_ENTRY();\n'
 for k,o,n in(("W2","  "+p,""),("W2",'fence_mbar_init();\n'+_SB6,('fence_mbar_init();\n'+_SB6)+p),("G2","const int nrg = S.off[NLOCAL];","const int nrg = 0;"),("G2",_SX274+'const int tk',_SB13+'r0 = blockIdx.x; r0 < nr; r0 += 4 * args.grid) {\nuint4 v[4];\n'+_SX0+_SB351+'v[b]'+_SY36+'x + (size_t)route_tok[r0 + b * args.grid] * H + tid * 8);\n'+_SX0+_SB351+'{ *'+_SP2+'args.xn + ((size_t)warp * args.rcap + r0 + b * args.grid) * RPITCH + lane * 8) = v[b]; ++done; }\n}\n'+_SX274+'const int tk'),("TZ",_SX235+_SP464+'consumer_bar();\n',"tb_cnt[warp][lane] = 0;\n__syncwarp();\n"),("TZ",_SY67+'pos;\n}\n__syncwarp();\n',_SY67+'pos;\n} else if (r < R) tok_route[r] = -1;\n__syncwarp();\n')):
  if k in on:
   assert t.count(o)==1,(o[:60],t.count(o));t=t.replace(o,n)
 assert "NF" not in on or t.count("if (!tabs) {\n"+nf)==1;return t
W9_CUDA_SRC=_a4_gtw(W9_CUDA_SRC,"NF,W2,G2")
def _s20_source(src):
 at=src.index('\n',src.index('constexpr int THREADS ='));src=src[:at]+'\nstatic_assert(MOE_TINY && !MOE_WIDE && !MOE_HELPER && !MF_LOCAL && !MOE_PAIR,"S20 actual tiny reader");\n'+_S9_DECODER+src[at:];old=_SY481;assert src.count(old)==1;return src.replace(old,'const uint32_t sp = s9_pair(sw >> ((j & 1) * 6));')
TM_CUDA_SRC,TM_CPP_SRC=_moe_variant("tmoe",0,0,1,0)
T20_CUDA_SRC=_s20_source(TM_CUDA_SRC).replace("tmoe","t20e")
T20_CPP_SRC=TM_CPP_SRC.replace("tmoe","t20e")
_FIN1=(_SB450+_SP452+_SX166,('const bool fin1 = 32 * G >= H && !((args.mode_hi >> 23) & 1);\nif (fin1) {\nconst int col0 = blockIdx.x * 16 + (lane >> 4) * G * 16 + (lane & 15);\nconst bool on0 = col0 < H;\nfloat yv0[TOPK]'+_SX27+' yv0[k] = __ldcg(args.ybuf + (size_t)(((valid >> k) & 1u) ? __popc(valid & ((1u << k) - 1u)) : 0) * H + (on0 ? col0 : 0));\nconst bool sl ='+_SP215+';\nconst float s0 = __ldcg(args.sumsq + (sl ? __popc(valid & ((1u << lane) - 1u)) : 0));\nconst float c0 = sl ? gate * rsqrtf(s0'+_SP78+'float a0 = 0.f'+_SX27+' a0 += '+_SX13+' c0, k) * (((valid >> k) & 1u) ? yv0[k] : 0.f);\nif (on0) args.out[col0] = __float2bfloat16(a0);\n}\nconst float sq = (!fin1 &&'+_SP215+') ? __ldcg(args.sumsq + __popc(valid & ((1u << lane) - 1u))) : 0.f;\nconst float coef = (!fin1 &&'+_SP215+') ? gate * rsqrtf(sq'+_SP78+'if (!fin1) '+_SX166))
assert T20_CUDA_SRC.count(_FIN1[0])==1,"tail FIN1 anchor"
T20_CUDA_SRC=T20_CUDA_SRC.replace(*_FIN1)
PM_CUDA_SRC,PM_CPP_SRC=_moe_variant("pmoe",0,0,0,"__PM_PAIR__")
DL_CUDA_SRC=r""""""+_SY548+_SB224+'#include <algorithm>\nnamespace dlglue {\n'+_SY0+r"""pdl_wait() {
"""+_SY54+_SP552+((_SP30+_SB3+'" ::: "memory");\n#endif\n}\ntemplate <int H>\n'+_SB9+'H / 8) rmsnorm_kernel(const '+_SB25+'x, '+_SY84+'w1,\n'+_SB25+'out, float eps, int early) {\nconstexpr int NT = H / 8;\n__shared__ float red[NT / 32];\nconst int row = blockIdx.x,'+_SB90+('if (early) pdl_trigger();   \n'+_SX134+(r"""const uint4 raw = *"""+_SX1+('x + (size_t)row * H + tid * 8);\n'+_SX101)))+_SX3+r"""&raw);
float v[8]"""+_SY10+r"""{
const float2 f = """+_SP4+'h[i]);\nv[2 * i] = f.x;\nv[2 * i + 1] = f.y;\n}\nfloat ss = 0.f;'+_SB11+r"""ss += v[i] * v[i];"""+_SY35+(_SY230+(_SP341+'NT / 32 ? red[lane] : 0.f;'))+_SY35+(('tot += '+_SY25+' tot, o);\nconst float rstd = rsqrtf(tot * (1.0f / H) + eps);\nconst float4 wa = *')+_SX4+'w1 + tid * 8);\nconst float4 wb = *'+_SX4+'w1 + tid * 8 + 4);\nconst float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\nuint4 o4;\n__nv_bfloat162* ob = '+_SY8+r"""&o4)""")+_SY10+(r"""ob[i] = """+_SP3+'v[2 * i] * rstd * wv[2 * i], v[2 * i + 1] * rstd * wv[2 * i + 1]);\n*'+_SP2+('out + (size_t)row * H + tid * 8) = o4;\n}\ntemplate <int ROWS, int MT, int UNROLL, int NT = 256>\n'+_SB9+'NT) router_f32'))+_SY426+((('tail, int* __restrict__ sent) {\nconstexpr int NW = NT / 32'+_SB130+'[ROWS * MT];\n')+_SX514+('   \n'+_SB345+' && !early) {\n'))+_SX134+('}'+_SX217+';\nconst int'))+_SB90+r"""float acc[ROWS][MT]"""+_SX35+(_SX385+'const int K4 = K / 4;\nconst float4* W4 = '+_SX4+r"""W);
"""+_SY415+('float4 w[UNROLL][ROWS];\nauto loadw = [&](int k0) {\n'+_SX0+(_SY348)))+_SX35+' {\nif (k < K4) {\nconst float4* src = W4 + (size_t)(r0 + r) * K4 + k;\n'+_SB10+("""v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(w[u][r].x), "=f"(w[u][r].y), "=f"(w[u][r].z), "=f"(w[u][r].w) : "l"(src));
} else {
w[u][r] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
}
};
int kfirst = tid;
if (early) {
loadw(tid);
"""+_SX134+('}\nfor (int k0 = tid; k0 < K4; k0 += NT * UNROLL) {\nif (!(early && k0 == kfirst)) loadw(k0);\n'+_SX0+(_SY348+';\nif (k >= K4) break;\n'))+_SY385+'const float4 xv = __ldg(X4 + (size_t)t * K4 + k)')+_SX35+(' {\nacc[r][t] = fmaf(w[u][r].x, xv.x'+_SX33+'[u][r].y, xv.y'+_SX33+'[u][r].z, xv.z'+_SX33+'[u][r].w, xv.w, acc[r][t]);\n}'))+_SB599)+_SX552+_SY369+'const int r = tid / MT, t = tid % MT;\n'+_SY547+(('}\ntemplate <int ROWS, int KC, int NS>\n'+_SB9+'KC / 4) router_tma')+_SY426+'pdl, int* __restrict__ sent) {\n'+_SP30+'if (sent != nullptr && blockIdx.x == 0 && threadIdx.x < 64) sent[threadIdx.x] = -1;   \nconstexpr int NT = KC / 4, NW = NT / 32;\n'+_SY44+('rt_smem[];\nfloat* wring = '+_SY9+('rt_smem);\nfloat* xs = wring + NS * ROWS * KC;\n'+_SY34+'unsigned long long full[NS]'+_SB130+'[ROWS * 8];'+_SX217+','))+_SB90+'const int nch = K / KC;\nauto sa = []'+_SP79+'(unsigned)'+_SY39+'; };\nif (tid == 0) {\nfor (int i = 0; i < NS; ++i) '+_SX11+' 1;" :: "r"(sa(&full[i])) : "memory");\n'+_SP17+'\\nfence.proxy.async.shared::cta;" ::: "memory");\n'+_SB6+'auto issue = [&](int c) {\nconst int s = c % NS;\n'+_SY13+' [%0], %1;" :: "r"(sa(&full[s])), "r"(ROWS * KC * 4) : "memory");\nfor (int r = 0; r < ROWS; ++r)'+_SP240+"""sa(wring + (s * ROWS + r) * KC)), "l"(W + (size_t)(r0 + r) * K + (size_t)c * KC), "r"(KC * 4),
"r"(sa(&full[s])) : "memory");
};
if (tid == 0)
for (int c = 0; c < NS && c < nch; ++c) issue(c);
if (pdl) {
"""+_SX6+r"""
"""+_SB3+"""" ::: "memory");
}
auto stage_x = [&](int c, int b) {
for (int i = tid; i < M * NT; i += NT) {
const int t = i / NT, q = i - t * NT;
"""+_SP13+' [%1], 16;" :: "r"(sa(xs + (b * 8 + t) * KC + q * 4)),\n"l"(x + (size_t)t * K + (size_t)c * KC + q * 4) : "memory");\n}\n'+_SX630+'};\nfloat acc[ROWS][8]'+_SX35+(r"""
"""+_SX0+("""t = 0; t < 8; ++t) acc[r][t] = 0.f;
stage_x(0, 0);
for (int c = 0; c < nch; ++c) {
if (c + 1 < nch) {
stage_x(c + 1, (c + 1) & 1);
"""+_SY33+'group 1;" ::: "memory");\n} else {\n'))+_SX245+'\n'+_SB6+'{\nconst unsigned bar = sa(&full[c % NS]), par = (unsigned)((c / NS) & 1);\nunsigned done = 0;\ndo {\n'+_SP58+_SY142+((_SP287+': "=r"(done) : "r"(bar), "r"(par) : "memory");\n} while (!done);\n}\nconst float4* xb = ')+_SX4+'xs + ((c & 1) * 8) * KC);\nfloat4 xv[8];\n'+_SX0+'t = 0; t < 8; ++t) xv[t] = t < M ? xb[t * (KC / 4) + tid] : make_float4(0.f, 0.f, 0.f, 0.f);\nconst float4* wb = '+_SX4+'wring + (c % NS) * ROWS * KC)')+_SX35+((' {\nconst float4 w = wb[r * (KC / 4) + tid];\n'+_SX0+('t = 0; t < 8; ++t) {\nacc[r][t] = fmaf(w.x, xv[t].x'+_SX33+'.y, xv[t].y'+_SX33+'.z, xv[t].z'+_SX33+'.w, xv[t].w, acc[r][t]);\n'))+_SY29+'if (tid == 0 && c + NS < nch) {\n')+_SY16+(r"""issue(c + NS);
}
}
"""+_SY374+'for (int t = 0; t < 8; ++t) {\n'))+_SX552+'if (lane == 0) red[warp][r * 8 + t] = v;\n'+_SB6+'if (tid < ROWS * 8) {\nconst int r = tid / 8, t = tid % 8;\n'+_SY547+(("""#else
__trap();
#endif
}
}
namespace dlgvs {
"""+_SB0+(('uint4 current_v4'+_SX66)+_SX504+(':'+_SX25)))+_SY243+'int4 ldg_stream'+_SX66+'\n'+_SB10+'L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\\n"\n'+_SY49+'l"(p))'+_SB35+'mma16816(float (&d)[4], const uint4& a, '+_SP41+_SY89+_SX91+(('\n'+_SX167+('}\ntemplate <int WPC, int D>\n'+_SB9+'WPC * 32, 1) '+_SB215+', const '+_SB25+'x,\n'+_SB25+"""out, int m, int N, int K, int ld,
int pdl, int trigger) {
__shared__ float red[WPC][32][4];
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int gq = lane >> 2, tq = lane & 3;
const int rt = blockIdx.x, KB = K / 64;
const int b0 = KB * warp / WPC, b1 = KB * (warp + 1) / WPC;
const bool tok_ok = gq < m"""+_SX86+'row = x + (size_t)gq * K + 16 * tq;\nconst uint8_t* wrow = w + (size_t)rt * KB * 2048 + lane * 16;\n'))+_SX138+('uint4 a[D][4], xv[D][2];\nauto issue_w = [&](int d, int kb) {\nconst uint8_t* bp = wrow + (size_t)kb * 2048;\n'+_SX0+"""q = 0; q < 4; ++q) a[d][q] = ldg_stream(bp + q * 512);
};
auto issue_x = [&](int d, int kb) {
if (tok_ok) {
xv[d][0] = current_v4(xrow + kb * 64);
xv[d][1] = current_v4(xrow + kb * 64 + 8);
} else {
xv[d][0] = xv[d][1] = make_uint4(0, 0, 0, 0);
}
};
"""+_SX0+'d = 0; d < D; ++d) if (b0 + d < b1) issue_w(d, b0 + d);\nif (pdl) dlglue::pdl_wait();\nif (trigger) dlglue::pdl_trigger();\n'+_SX0+'d = 0; d < D; ++d) if (b0 + d < b1) issue_x(d, b0 + d);\nfor (int base = b0; base < b1; base += D) {\n'+_SX0+"""d = 0; d < D; ++d) {
const int kb = base + d;
if (kb < b1) {
mma16816(acc, a[d][0], xv[d][0].x, xv[d][0].y);
mma16816(acc, a[d][1], xv[d][0].z, xv[d][0].w);
mma16816(acc, a[d][2], xv[d][1].x, xv[d][1].y);
mma16816(acc, a[d][3], xv[d][1].z, xv[d][1].w);
if (kb + D < b1) { issue_w(d, kb + D); issue_x(d, kb + D); }
}
}
}
const int chunks = (ld - N) / 8;
for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < m * chunks; idx += gridDim.x * blockDim.x) {
const int t = idx / chunks, j = idx - t * chunks;
*"""+_SP2+"""out + (size_t)t * ld + N + (size_t)j * 8) = make_uint4(0, 0, 0, 0);
}
red[warp][lane][0] = acc[0]; red[warp][lane][1] = acc[1]; red[warp][lane][2] = acc[2]; red[warp][lane][3] = acc[3];
__syncthreads();
if (warp != 0) return;
float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
"""+_SX0+'v = 0; v < WPC; ++v) { s0 += red[v][lane][0]; s1 += red[v][lane][1]; s2 += red[v][lane][2]; s3 += red[v][lane][3]; }\nconst size_t c = (size_t)rt * 16 + gq;\nconst int n0 = 2 * tq;\nif (n0 < m) { out[(size_t)n0 * ld + c] = '+_SB5+'s0); out[(size_t)n0 * ld + c + 8] = '+_SB5+'s2); }\nif (n0 + 1 < m) { out[(size_t)(n0 + 1) * ld + c] = '+_SB5+'s1); out[(size_t)(n0 + 1) * ld + c + 8] = '+_SB5+('s3); }\n}\n}\nvoid dl_gvs_slice(torch::Tensor w, '+_SP23+_SX357+' {\nconst int m = (int)x.size(0), K = (int)x.size(1), N = (int)ncols, ld = (int)out.stride(0);\nTORCH_CHECK(m >= 1 && m <= 8 && K % 64 == 0 && N % 16 == 0 && x.is_contiguous() && out.stride(1) == 1 &&\nout.size(0) == m && ld >= N && (ld - N) % 8 == 0 && w.numel() == (int64_t)N * K * 2, "dl_gvs_slice: shape");')))+_SB43+'(N / 16));\ncfg.blockDim = dim3(512);\n')+_SP160+(_SP12+'dlgvs::kernel<16, 4>, (const uint8_t*)w.data_ptr(),\n'+_SX198+' '+_SP111+' m, N, K, ld,\n(int)pdl, (int)trigger));\n}\nstatic void dl_router_f32_impl'+_SB24+'rows, int64_t nt, int* sent);\nstatic void dl_router_tma_impl'+_SB24+"""cfgid, int* sent);
static int* dl_sentinel(torch::Tensor t, int64_t n) {
TORCH_CHECK(t.scalar_type() == torch::kInt32 && t.numel() >= n && t.is_contiguous(), "routing-ids sentinel buffer");
return t.data_ptr<int>();
}
void dl_router_f32"""+_SB24+'rows, int64_t nt) {\ndl_router_f32_impl(x, w, out, pdl, rows, nt, nullptr);\n}\nvoid dl_router_f32s'+_SB24+'rows, int64_t nt, torch::Tensor sent) {\nTORCH_CHECK(x.size(0) == 1, "dl_router_f32s: T = 1");\ndl_router_f32_impl(x, w, out, pdl, rows, nt, dl_sentinel(sent, 8));\n}\nvoid dl_router_tma'+_SB24+'cfgid) {\ndl_router_tma_impl(x, w, out, pdl, cfgid, nullptr);\n}\nvoid dl_router_tmas'+_SB24+'cfgid, torch::Tensor sent) {\nTORCH_CHECK(x.size(0) == 8, "dl_router_tmas: T = 8");\ndl_router_tma_impl(x, w, out, pdl, cfgid, dl_sentinel(sent, 64));\n}\nstatic void dl_router_f32_impl'+_SB24+'rows, int64_t nt, int* sent) {\n')+_SX533+('TORCH_CHECK(M >= 1 && M <= 8 && K % 4 == 0 && w.size(1) == K && (rows == 2 || rows == 4 || rows == 8) && N % rows == 0 &&\n(nt == 256 || nt == 512));\n'+_SB88+('cfg.gridDim = dim3((unsigned)(N / rows'+_SB201+'nt);\n'))+_SP160+('auto launch = [&](auto kern) {\n'+_SP12+_SB441+("""
out.data_ptr<float>(), M, N, K, (int)(pdl >> 1), sent));
};
if (nt == 256) {
if (rows == 2) {
"""+_SB503+('\nelse if (M <= 2)'+_SY78+'2, 2, 4>);\nelse '))+_SP91+'2, 4, 4>);\nelse'+_SY78+'2, 8, 2>);\n} else if (rows == 4) {\nif (M <= 2)'+_SY78+'4, 2, 2>);\nelse '+_SP91+'4, 4, 2>);\nelse'+_SY78+'4, 8, 1>);\n} else {\n'+_SP91+'8, 4, 1>);\nelse'+_SY78+'8, 8, 1>);\n}\n} else if (nt == 512) {\nTORCH_CHECK(rows == 4 || rows == 8, "512 threads: 4 or 8 rows");\nif (rows == 4) { '+_SP91+r"""4"""+_SX446+'4, 8, 1, 512>); }\nelse { '+_SP91+r"""8"""+_SX446+"""8, 8, 1, 512>); }
} else {
TORCH_CHECK(false, "1024-thread router CTAs are not built (64 registers per thread cannot hold 8 x 8 accumulators)");
}
}
static void dl_router_tma_impl"""+_SB24+'cfgid, int* sent) {\n')+_SX533+('TORCH_CHECK(M >= 1 && M <= 8 && w.size(1) == K && N % 8 == 0 && K % 1024 == 0, "dl_router_tma shape");\nauto go = [&](auto kern, int kc, int ns) {\nconst int smem = ns * 8 * kc * 4 + 2 * 8 * kc * 4;\n'+_SP9+r""" """+_SY1+r""" smem));"""+_SB43+('(N / 8'+_SB201+'(kc / 4)'+_SX124+'smem;\n'))+_SP160+(_SP12+_SB441+((""" out.data_ptr<float>(),
M, N, K, (int)(pdl ? 1 : 0), sent));
};
if (cfgid == 1) go(dlglue::router_tma_kernel<8, 512, 4>, 512, 4);
else if (cfgid == 2) go(dlglue::router_tma_kernel<8, 512, 6>, 512, 6);
else go(dlglue::router_tma_kernel<8, 1024, 4>, 1024, 4);
}
#include <cooperative_groups.h>
namespace dlbnd {
namespace cg = cooperative_groups;
constexpr int H = 8192;
struct P {
"""+_SX327+"""
const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
float post_eps, pre_eps; int gate_cw;
int input_scale;
int trig_early;
float* pf_zero; int pf_nzero;
int pf_l2;
};
""")+_SY6+r"""rbf""")+_SP442+('uint32_t bx_sa(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }\n'+_SY7+('bx_mapa'+_SP85+'rank) {\nuint32_t out; '))+_SB145+'" : "=r"(out) : "r"(addr), "r"(rank)); return out;\n}\n'+_SY0+r"""bx_wait(uint32_t bar) {
uint32_t done;
do {
asm volatile("{\n.reg .pred q;\n"""+_SP31+(r"""q, [%1], 0;\nselp.u32 %0, 1, 0, q;\n}\n"
: "=r"(done) : "r"(bar) : "memory");
} while (!done);
}
"""+_SB169+'\n'+_SB289+("""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__trap();
#else
if constexpr (XM != 0) {
constexpr int NX = XM == 2 ? 1 : 2, NV = XM == 2 ? 4 : 1;
"""+_SY34+'unsigned long long xbar[NX];\n'+_SP87+' float xred[NX][C][NV];\n'+_SP87+' float xw[NX][NT / 32][NV];\n')))+_SY529+((r"""if (tid == 0) {
"""+_SX0+'k = 0; k < NX; ++k) ')+_SX11+' 1;" :: "r"(bx_sa(&xbar[k])) : "memory");\n'+_SP17+r"""" ::: "memory");
"""+_SX0+'k = 0; k < NX; ++k)\n'+_SY13+' [%0], %1;" :: "r"(bx_sa(&xbar[k])), "r"(C * NV * 4) : "memory");\n}\n'+_SX22+r"""" ::: "memory");
""")+_SB604+((_SB212+'\n')+_SB46+_SY329+'\n'+_SY264)+_SX619+('auto xsum = [&](float (&x)[NV], float (&tot)[NV], const int k) {'+_SY35+r"""{
"""+_SX0+'j = 0; j < NV; ++j) x[j] += '+_SY25+' x[j], o);\n}\nif (lane == 0) {\n'+_SX0+'j = 0; j < NV; ++j) xw[k][warp][j] = x[j];\n'+_SB6+'if (tid < C) {\nfloat c[NV];\n'+_SX0+'j = 0; j < NV; ++j) c[j] = 0.f;\n'+_SX0+'w = 0; w < NT / 32; ++w) {\n'+_SX0+'j = 0; j < NV; ++j) c[j] += xw[k][w][j];\n}\nconst uint32_t dst = bx_mapa(bx_sa(&xred[k][rank][0]), (uint32_t)tid), bar = bx_mapa(bx_sa(&xbar[k]), (uint32_t)tid);\nif constexpr (NV == 4) {\n'+_SX15+'v4.b32 [%0], {%1, %2, %3, %4}, [%5];"\n:: "r"(dst'+_SB85+'0])'+_SB85+'1])'+_SB85+'2])'+_SB85+'3])), "r"(bar)\n: "memory");\n} else {\n'+_SX15+(('b32 [%0], %1, [%2];" :: "r"(dst'+_SB85+"""0])), "r"(bar)
: "memory");
}
}
bx_wait(bx_sa(&xbar[k]));
""")+_SX0+'j = 0; j < NV; ++j) tot[j] = 0.f;\n'+_SX0+'r = 0; r < C; ++r) {\n'+_SX0+"""j = 0; j < NV; ++j) tot[j] += xred[k][r][j];
}
};
float r1, r2, ns[8];
if constexpr (XM == 2) {
float m[NV] = {0.f, 0.f, 0.f, 0.f}, t[NV];""")+_SB11+(r"""{
"""+_SX409+('m[0] = fmaf(v[i], v[i], m[0]);\nconst float u = (!p.input_scale && p.post_w) ? v[i] * pw[i] : v[i];\n'+_SX512+"""
const float b = p.gate_cw ? be[i] * u : u;
m[1] = fmaf(a, a, m[1]);
m[2] = fmaf(a, b, m[2]);
m[3] = fmaf(b, b, m[3]);
}
xsum(m, t, 0);
r1 = rsqrtf(t[0] / (float)H + p.post_eps);
r2 = rsqrtf(fmaxf(fmaf(r1, fmaf(r1, t[3], 2.f * t[2]), t[1]), 0.f) / (float)H + p.pre_eps);"""))+_SB11+(r"""{
"""+_SX365+_SY380+r"""} else {
"""))+_SP544+'float x1[NV] = {ss}, t1[NV];\nxsum(x1, t1, 0);\nr1 = rsqrtf(t1[0] / (float)H + p.post_eps);\nfloat ps = 0.f;\n'+_SP525+'float x2[NV] = {ps}, t2[NV];\nxsum(x2, t2, NX - 1);\nr2 = rsqrtf(t2[0] / (float)H + p.pre_eps);\n}\n'+_SX615+'} else {\n__shared__ float red1[C], red2[C], wsum[NT / 32];\n'+_SY529+_SB604+_SX619+_SP544+('auto cluster_sum = [&](float x, float* dst) -> float {'+_SY35+(('x += '+_SY25+""" x, o);
if (lane == 0) wsum[warp] = x;
__syncthreads();
if (tid < C) {
float c = 0.f;
""")+_SX0+"""w = 0; w < NT / 32; ++w) c += wsum[w];
float* peer = cluster.map_shared_rank(dst, tid);
peer[rank] = c;
}
cluster.sync();
float tot = 0.f;
"""+_SX0+"""r = 0; r < C; ++r) tot += dst[r];
return tot;
};
const float r1 = rsqrtf(cluster_sum(ss, red1) / (float)H + p.post_eps);
float ns[8], ps = 0.f;
"""))+_SP525+'__syncthreads();\nconst float r2 = rsqrtf(cluster_sum(ps, red2) / (float)H + p.pre_eps);\n'+_SX615+((r"""}
#endif
}
}
"""+_SB385+(_SB354+_SY40+'pf_zero) {\nconst int M = (int)branch.size(0);\n'+_SY26+'.size(1) == dlbnd::H && branch.is_contiguous() && stream.is_contiguous() && out.is_contiguous() &&\n'+_SY326+'\nif (M == 0) return;\ndlbnd::P p{};\np.branch'))+_SY18+'branch.data_ptr());\np.stream = stream.data_ptr<float>();\np.out = '+_SX17+((_SX197+'<float>();\np.router = router.has_value() ? router'+_SY204+'post_w = post_w.has_value() ? ')+_SY12+'post_w->data_ptr()) : nullptr;\np.pre_w = pre_w.has_value() ? '+_SY12+('pre_w->data_ptr()) : nullptr;\np.alpha = alpha.has_value() ? alpha'+_SY204+'beta = beta.has_value() ? beta'+_SY204+"""gate_cw = !alpha.has_value() ? 0 : (alpha->numel() == dlbnd::H ? 2 : 1);
p.post_eps = (float)post_eps;
p.pre_eps = (float)pre_eps;
p.input_scale = (int)input_scale;
p.trig_early = (int)((pdl >> 1) & 1);
const int xm = (int)((pdl >> 2) & 7);
p.pf_l2 = (int)((pdl >> 5) & 1);
if (pf_zero.has_value()) { TORCH_CHECK(pf_zero->scalar_type() == torch::kFloat32 && """+_SX195+'7));\np.pf_zero = pf_zero->data_ptr<float>(); p.pf_nzero = (int)pf_zero->numel(); }'))+_SB43+'(M * C'+_SB201+'(dlbnd::H / (8 * C)));\ncfg.stream = '+_SY4+(';\n'+_SP10+'[2];\n'))+_SX543+(r"""attr[1].id = """+_SP6+r"""
attr[1"""+_SP8+' = 1;\n'+_SB113+'(pdl & 1) ? 2 : 1;\nauto go = [&](auto kern) { '+_SP12+('kern, p)); };\n'+_SY151+_SY100+(_SB323+'\n}\nvoid dl_rmsnorm('+_SP23+'w1, torch::Tensor out, double eps, int64_t pdl) {\nTORCH_CHECK(x'+_SX109+'x.size(1) == 4096 && w1.numel() == 4096);\nconst int M = (int)x.size(0);\nif (M == 0) return;'))+_SB43+('M);\ncfg.blockDim = dim3(512'+_SX124+'0;\n'))+_SP160+(_SP12+'dlglue::rmsnorm_kernel<4096>,\n'+_SY12+'x.data_ptr()), w1.data_ptr<float>(),\n'+_SX17+(', (float)eps, (int)(pdl >> 1)));\n}\nnamespace ddrouteparallel {\n'+_SB0+'bool better(float ra, int ia, float rb, int ib) { return ra > rb || (ra == rb && ia < ib); }\n'+_SY0+'cs(float (&r)[8], int (&x)[8], int a, int b) {\nif (better(r[b], x[b], r[a], x[a])) { float t = r[a]; r[a] = r[b]; r[b] = t; int u = x[a]; x[a] = x[b]; x[b] = u; }\n}\n'+_SB0+'size_t gaddr'+_SP79+'__cvta_generic_to_global(p); }\n'+_SY0+('ldcg16(const float* p, float (&v)[16]) {\nasm volatile("{ld.global.'+_SP131+r"""[%16];\n ld.global.cg.v4.f32 {%4,%5,%6,%7}, [%16+16];\n"
" ld.global.cg.v4.f32 {%8,%9,%10,%11}, [%16+32];\n ld.global.cg.v4.f32 {%12,%13,%14,%15}, [%16+48];}"
: "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
"=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15]) : "l"(gaddr(p)) : "m"""))+_SY3+(('ldcg8(const float* p, float (&v)[8]) {\nasm volatile("{ld.global.'+_SP131+'[%8];\\n ld.global.cg.v4.f32 {%4,%5,%6,%7}, [%8+16];}"\n: "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]) : "l"(gaddr(p)) : "memory");\n}\n'+_SP5+'288) void kernel(const float* y,int ld,'+_SY84+'w1,\n'+_SY84+'bias,'+_SB25+"""out,int* __restrict__ ids,float* __restrict__ weights,
float eps,float mult,float route_eps,int pdl) {
constexpr int H=4096;
__shared__ float red[8];
__shared__ float sscore[256];
int row=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const float* yr=y+size_t(row)*ld;
if(tid<256){
float wv[16];
""")+_SP0+'j=0;j<4;j++){float4 w=*'+_SX4+'w1+tid*16+j*4);wv[j*4]=w.x;wv[j*4+1]=w.y;wv[j*4+2]=w.z;wv[j*4+3]=w.w;}\n'))+_SB542+('float v[16];\nldcg16(yr+tid*16,v);\n'+_SP0+r"""i=0;i<16;i++)v[i]="""+_SX2+'v[i]));\nfloat ss=0.f;\n'+_SP0+'i=0;i<16;i++)ss+=v[i]*v[i];\n'+_SP0+r"""o=16;o;o>>=1)ss+="""+_SP1+'ss,o);\nif(lane==0)red[warp]=ss;\n'+_SB12+', 256;":::"memory");\nfloat tot=lane<8?red[lane]:0.f;\n'+_SP0+r"""o=16;o;o>>=1)tot+="""+_SP1+'tot,o);\nfloat rstd=rsqrtf(tot*(1.f/H)+eps);\n'+_SP0+'j=0;j<2;j++){\nuint4 o4;\n__nv_bfloat162* ob='+_SY8+r"""&o4);
"""+_SP0+r"""i=0;i<4;i++)ob[i]="""+_SP3+'v[j*8+2*i]*rstd*wv[j*8+2*i],v[j*8+2*i+1]*rstd*wv[j*8+2*i+1]);\n*'+_SP2+"""out+size_t(row)*H+tid*16+j*8)=o4;
}
return;
}
float bb[8];
"""+_SP0+'i=0;i<8;i++)bb[i]=__ldg(bias+lane*8+i);\n')+_SB542+(('float r[8];int x[8];\nfloat ya[8],yb[8];\nldcg8(yr+H+lane*8,ya);ldcg8(yr+H+256+lane*8,yb);\n'+_SP0+'i=0;i<8;i++){\nint e=lane*8+i;float logit=(ya[i]+yb[i])*mult;\n'+_SY281+'sscore[e]=s;r[i]=s+bb[i];x[i]=e;\n}\n'+_SB497+_SP498+'cs(r,x,1,2);cs(r,x,5,6);\n'+_SX498+'cs(r,x,2,4);cs(r,x,3,5);\ncs(r,x,1,2);cs(r,x,3,4);cs(r,x,5,6);\n'+_SP0+'m=1;m<32;m<<=1){\nfloat pr[8];int px[8];\n'+_SP0+r"""i=0;i<8;i++){pr[i]="""+_SP1+r"""r[i],m);px[i]="""+_SP1+r"""x[i],m);}
"""+_SP0+'i=0;i<8;i++)if(better(pr[7-i],px[7-i],r[i],x[i])){r[i]=pr[7-i];x[i]=px[7-i];}\n'+_SX498+_SP498+_SB497+'}\n__syncwarp();\nif(lane==0){\nfloat sel[8],sum=0.f;\n'+_SP0+'k=0;k<8;k++){sel[k]=sscore[x[k]];sum+=sel[k];}\n'+_SP0+(_SP269+'\n}\n}\n}\n'+_SY76+"""torch::Tensor y,torch::Tensor w1,torch::Tensor bias,torch::Tensor out,torch::Tensor ids,torch::Tensor weights,
double eps,double mult,double route_eps,int64_t pdl){
TORCH_CHECK(y.is_contiguous()&&y.scalar_type()==at::kFloat&&y.size(1)==4608&&w1.numel()==4096&&bias.numel()==256,"shape");
TORCH_CHECK((reinterpret_cast<uintptr_t>(y.data_ptr())&15)==0,"y 16B alignment");
TORCH_CHECK(out.is_contiguous()&&ids.is_contiguous()&&weights.is_contiguous(),"outputs");
"""))+_SP18+'y.size(0));cfg.blockDim=dim3(288);cfg.stream='+_SY4+';\n'+_SP10+'{};attr.id='+_SP6+_SY245+(('cfg.attrs=&attr;cfg.numAttrs=pdl?1:0;\n'+_SX9+'fg,ddrouteparallel::kernel,y.data_ptr<float>(),(int)y.size(1),w1.data_ptr<float>(),bias.data_ptr<float>(),\n'+_SP111+'ids.data_ptr<int>(),weights.data_ptr<float>(),(float)eps,(float)mult,(float)route_eps,(int)pdl));\n')+_SY20))
DL_CPP_SRC=(('void dl_rmsnorm('+_SP23+'w1, torch::Tensor out, double eps, int64_t pdl);\nvoid dl_router_f32')+_SB24+'rows, int64_t nt);\nvoid dl_router_f32s'+_SB24+'rows, int64_t nt, torch::Tensor sent);\nvoid dl_router_tmas'+_SB24+'cfgid, torch::Tensor sent);\nvoid dl_router_tma'+_SB24+'cfgid);\n'+_SY76+_SY27+((_SB208)+_SB385+(_SB354+_SY40+'pf_zero);\nvoid dl_gvs_slice(torch::Tensor w, '+_SP23+_SX357+';\n')))
EXT_FUNCTIONS=["attn_run","attn_workspace_floats","attn_max_active_clusters","verify64_run","rs_merge_run","verifykb_run","verifykb_ok","snode2_run","snode2_active_ctas","verify_run","verify_small_run","resident_run","resident_capacity","legacy_medium_run","legacy_medium_capacity","producer_run","producer_capacity","old_medium_run","old_medium_capacity","smoe_init","smoe_smem_bytes","smoe_occupancy","smoe_static_smem","smoe_sm_count","smoe_smem_per_sm","smoe_stream","dl_rmsnorm","dl_router_f32","dl_router_tma","crs_decode","crs_run","gmoe_init","gmoe_smem_bytes","gmoe_occupancy","gmoe_static_smem","gmoe_sm_count","gmoe_smem_per_sm","gmoe_stream","wmoe_init","wmoe_smem_bytes","wmoe_occupancy","wmoe_static_smem","wmoe_sm_count","wmoe_smem_per_sm","wmoe_stream","tmoe_init","tmoe_smem_bytes","tmoe_occupancy","tmoe_static_smem","tmoe_sm_count","tmoe_smem_per_sm","tmoe_stream","smoe_set_l2pf","gmoe_set_l2pf","wmoe_set_l2pf","tmoe_set_l2pf","pmoe_set_l2pf","pmoe_init","pmoe_smem_bytes","pmoe_occupancy","pmoe_static_smem","pmoe_sm_count","pmoe_smem_per_sm","pmoe_stream","qmoe_init","qmoe_smem_bytes","qmoe_occupancy","qmoe_static_smem","qmoe_sm_count","qmoe_smem_per_sm","qmoe_stream","qmoe_set_l2pf","dl_gvs_slice","dl_router_f32s","dl_router_tmas","dl_route_parallel","dl_boundary","dl_bfm","dl_bfm_set_pdl","dl_qp_set","cx_qp_set","at_qp_set","qkv128_run","dl_q128_set_pdl","ores_run","dl_ores_set_pdl","cx_run","cx_set_pdl","at_set_pdl","at_set_pdl2","bf_set_pdl2_host","bg_set_pdl","bg_set_qkv16_carve","bg_set_o_fixed","bg_set_policy","at_set_policy","bgraw_run","raw16_run","out11_20_run","pool16i_run","round5_tail_run","round6_pool8_run","round6_qkv16_run","router2_run","round4_1_run"]
EXT_FUNCTIONS+=[f.replace(ns,ns[0]+"9me",1)for f in EXT_FUNCTIONS[:]for ns in("qmoe","smoe","wmoe")if f.startswith(ns+"_")]
EXT_FUNCTIONS+=[f.replace("tmoe","t20e",1)for f in EXT_FUNCTIONS[:]if f.startswith("tmoe_")]
BG_CUDA_SRC=_SY528+((_SY0+'dl_bg_prefetch(const char* pf, long long pfb) {\n')+_SP30+("""if (pfb > 0 && threadIdx.x == 0) {
const long long q = pfb / 4;
const char* s = pf + (long long)(blockIdx.x >> 2) * pfb + (long long)(blockIdx.x & 3) * q;
for (long long o = 0; o < q; o += 32768) {
const unsigned sz = (unsigned)(q - o < 32768 ? q - o : 32768) & ~15u;
if (sz) """+_SB46+("""" :: "l"(s + o), "r"(sz) : "memory");
}
}
#endif
}
static int dl_bg_pdl = 0;
static int dl_qkv16_carve = -1;   
void bg"""+_SY111+"""bg_pdl = (int)on; }
void bg_set_qkv16_carve(int64_t v) { dl_qkv16_carve = (int)v; }
static bool mg188_full_o = false;  
void bg_set_o_fixed(int64_t on) { mg188_full_o = (on != 0); }
static int dl_bg_policy = 0;   
void bg_set_policy(int64_t v) { dl_bg_policy = (int)v; }
""")))+_SB97+r"""namespace bgraw {
"""+_SY543+'uint4 v; '+_SB10+_SY79+'\n'+_SB310+_SB570+'unsigned h0=((e&0x07070707u)|((e<<4)&0x80808080u))+b;\nunsigned h1=(((e>>4)&0x07070707u)|(e&0x80808080u))+b;\n'+_SP571+(_SY594+(_SX241+r"""int kb,int tid) {
"""+_SX443+'\na[1][0]=z.b.x;a[1][1]=z.b.y;a[1][2]=z.b.z;a[1][3]=z.b.w;\na[2][0]=z.c.x;a[2][1]=z.c.y;a[2][2]=z.c.z;a[2][3]=z.c.w;\na[3][0]=z.h.x;a[3][1]=z.h.y;a[3][2]=z.h.z;a[3][3]=z.h.w;\n'))+_SP537+_SB498+' DL_PDL_ENTRY();\n'+_SX612+_SY401+_SX162+_SB607+_SP563+_SP52+'> void launch(P p,cudaStream_t st) {\n'+_SP204+_SB560+(('}\n}\nvoid bgraw_run'+_SX36+'\n')+_SY138+('bgraw'+_SX55+'\n'))+_SB523+'TORCH_CHECK(p.M<=8 && S==1 && D==1,"small stream shape");\nif(NG==8)bgraw::launch<8,8,1>(p,st);else bgraw::launch<8,16,1>(p,st);\n'+_SY160+'namespace bgraw16 {\n'+_SX602+_SY491+' \n'+_SX610+_SB415+_SY523+_SY560+_SB233+_SB32+'kernel<MT,NG,D,true>,p));}\n'+_SX304+(('void raw16_run'+_SX36+'\n')+_SY138+('bgraw16'+_SX55+'\n'))+_SB523+((_SB518+'if(NG==8)bgraw16::launch<16,8,1>(p,st);else bgraw16::launch<16,16,1>(p,st);\n')+_SY20+(_SP187+'OUT11_16_SRC ----\n'))+_SB97+'namespace bgout11_16 {\n'+_SP559+(_SB89+_SB443+(';uint2 c;unsigned sign,h,extra;};\nstruct Header {uint4 v;unsigned plane;};\n'+_SP416+('const unsigned* h=p.h+size_t(kb)*(16+4*16)+(tid/32)*(4+16);\nHeader z;z.v=__ldg('+_SX1+'h));z.plane=0;\nif(tid%32<16)z.plane=__ldg(h+4+tid%32);\n')))+_SB556+(_SP409+'Packet z;z.h=raw?255:max(0,int(v.w)-3+int((v.y>>lane)&1)-int(wide)*4);\n'+_SB401+(_SY309+('\nunsigned rank=__popc(v.x&((1u<<lane)-1));unsigned plane='+_SX13+'hdr.plane,rank);\nz.extra=wide?plane:0;\n')))+_SY608+_SB498+' \n'+_SX612+((_SB415+r"""DL_PDL_ENTRY()""")+_SB141+r"""{"""+_SP142+'d*NG)*64+16*(lane%4);xv[d][0'+_SB30+r"""));xv[d][1"""+_SB30+r"""+8));}
""")+_SX563+_SB607+(('  float v=0;\n  for(int q=0;q<SPLIT;q++)v+=__ldcg(p.part+(size_t(g)*SPLIT+q)*MT*16+i);\n  '+_SB36+_SX145+((' }\n '+_SP66+'7);\n')+_SY226+(' '+_SP204+' if(p.S==1) {\n  '+_SB2+'kernel<MT,NG,D,true>,'))+_SY1+r"""bytes));
  """+_SX44+_SY442)+_SB32+(('kernel<MT,NG,D,true>,p));}\n }else {\n  '+_SB2+'kernel<MT,NG,D,false>,')+_SY24+(',bytes));\n  '+_SX44+_SY306))+_SB32+('kernel<MT,NG,D,false>,p));}\n }\n}\n}\nvoid out11_16_run'+_SX36+'\n '+_SY138+' bgout11_16'+_SX55+r"""
 """+_SY90+'\n trace.numel()?(unsigned long long*)trace.data_ptr():nullptr,(int)x.size(0),(int)y.size(1),(int)x.size(1),S,1,nullptr,0};\n '+_SB175+_SY283+'\n '+_SY235+' auto st='+_SY4+(';\n TORCH_CHECK(p.M<=8&&S==1&&NG==8&&D==1,"codec11 shape");bgout11_16::launch<8,8,1>(p,st);\n '+_SY20)))+_SB97+'namespace bgpool16i {\n'+_SY543+' uint4 v; '+_SB10+_SY79+'\n '+_SB310+_SB570+'unsigned e1;'+_SB211+'4;":"=r"(e1):"r"(e));\nunsigned h0=(e&0x87878787u)+b;\nunsigned h1=(e1&0x87878787u)+b;\n'+_SP571+(_SB89+'const uint4* aux;unsigned auxstride;const char* pf;long long pfb;const float* pf_g;float* pf_rsum;};\nstruct Packet {uint4 a,b,c;unsigned h;};\ntemplate<int MODE> '+_SY143+'int kb,int tid) {'+_SP209+'384'+_SP249+'\nif constexpr(MODE==2){unsigned h;'+_SB10+(('u32 %0,[%1];":"=r"(h):"l"(p.h+size_t(kb)*32+tid/4));z.h=(h>>(8*(tid&3)))&255;}\nelse z.h=__ld'+_SB50+'unsigned char*>(p.h)+size_t(kb)*128+tid);return z;\n}\ntemplate<int J,int MODE> ')+_SY0+('decode4(unsigned (&a)[4],Packet z,P p,int kb,int tid,unsigned base) {\nif(z.h&128) {uint4 v;\nif constexpr(MODE==0'+_SP352+'if(z.h==255'+_SP352+'{'))+_SY44+('mem[];unsigned ad=smem(mem)+32768+(threadIdx.x>>5)*p.auxstride+(z.h&127)*64+J*16;\n'+_SX318+('":'+_SX25+"""):"r"(ad));}
a[0]=v.x;a[1]=v.y;a[2]=v.z;a[3]=v.w;return;}
if constexpr(J==0)decode8(a,z.a.x,z.a.y,z.a.z,base);
if constexpr(J==1)decode8(a,z.a.w,z.b.x,z.b.y,base);
if constexpr(J==2)decode8(a,z.b.z,z.b.w,z.c.x,base);
if constexpr(J==3)decode8(a,z.c.y,z.c.z,z.c.w,base);
""")))+_SP537+_SP52+',bool ONE,int MODE> '+_SP5+'32*NG,(NG<=16?2:1)) void kernel(P p) {'+_SP117+'\n'+_SP296+(('const int batches=(p.M+15)/16,mb=blockIdx.x%batches,block=blockIdx.x/batches;\np.x+=size_t(mb)*16*p.K;\np.y='+_SX118+"""p.y)+size_t(mb)*16*p.N;
p.part+=size_t(mb)*(p.N/16)*SPLIT*MT*16;
p.count+=mb*(p.N/16);
p.M=min(16,p.M-mb*16);
const int g=block/SPLIT,sp=block%SPLIT;
const float pf_w=p.pf_rsum!=nullptr?__ldg(p.pf_g+g*16+threadIdx.x%16):1.f;
""")+_SY140+_SB230)+_SY566+('if constexpr(MODE>0){unsigned ad=smem(mem)+32768+ng*p.auxstride;\nfor(unsigned q=lane;q<p.auxstride/16;q+=32)cp16(ad+q*16,p.aux+(size_t(g)*16+ng)*(p.auxstride/16)+q);\n'+_SB245+('\nPacket z[D];uint4 xv[D][MT/8][2];\n'+_SY136+'z[d]=load<MODE>(p,tile0+ng+it*NG,t);\n'))+_SY569+((_SP191+'p.K+(kb0+ng+it*NG')+_SB596+' z[d]=load<MODE>(p,tile0+ng+d*NG,t);   \n')+_SY523+'if constexpr(MODE>0){'+_SY33+'group 0;":::"memory");__syncwarp();}\n'+_SX632+(('const unsigned base=(z[d].h&127)*0x01010101u;\nauto consume=[&]<int J>() {\nunsigned a[4];decode4<J,MODE>(a,z[d],p,tile0+ng+(it+d)*NG,t,base);\n'+_SB572+_SB136+'constexpr int STRIDE=16*(NG+1)+4;\nfloat* red='+_SY9+r"""mem);
"""+_SY299)+_SX243+('\nred[tok*STRIDE+row*(NG+1)+ng]=acc[j][r];\n'+_SY29+("""constexpr int RP=1;
const int oi=ti/RP,qp=ti%RP;
if(oi<p.M*16) {
const int src=(oi/16)*STRIDE+(oi%16)*(NG+1);
float v=red[src+qp];
"""+_SP0+'q=1;q<NG/RP;q++)v+=red[src+qp+q*RP];\n'+_SP0+("""d=RP/2;d;d/=2)v+=__shfl_down_sync(0xffffffffu,v,d,RP);
if(qp==0) {
if(SPLIT==1){
if(p.pf_rsum!=nullptr){
float s2=v*v;const unsigned m=__activemask();
"""+_SP127+'8);'+_SP127+'4);'+_SP127+'2);'+_SP127+'1);\nif((ti&15)==0)atomicAdd(p.pf_rsum+mb*16+oi/16,s2);\nv*=pf_w;\n}\n')))+_SB36+'oi/16)*p.N+g*16+oi%16]=__float2bfloat16(v);\n}\nelse __stcg(p.part+size_t(block)*MT*16+oi,v);\n}'+_SB444)+_SX566+'__syncthreads();'+_SP66+'5);\nif(last)for(int i=ti;i<p.M*16;i+=NT) {\n'+_SP563+((('template<int MODE> void launch(P p,cudaStream_t st){auto fn=kernel<16,16,1,true,MODE>;'+_SP69)+_SY24+((',81920));\n'+_SP109+'p.N/16);')+_SX76+'cfg.dynamicSmemBytes=81920'))+_SB32+('fn,p));}\n}\nvoid pool16i_run'+_SX36+_SX140+','+_SY40+'pf_g,'+_SY40+'pf_rsum) {\nbgpool16i'+_SX55+((_SX198+'y.data_ptr(),nullptr,nullptr,nullptr,int(x.size(0)),int(y.size(1)),int(x.size(1)),1,1,(const uint4*)count.data_ptr(),unsigned(count.size(2)*4),nullptr,0};\n')+_SB175+_SY283+'   \nTORCH_CHECK(p.M>8&&p.M<=16&&p.K%1024==0&&p.N%64==0&&p.auxstride<=2048&&S==1&&NG==16&&D==1,"pool16 inline geometry");\n'+_SX353+_SY5+'32&&pf_rsum->'+_SY5+'32);'+_SP520+'bgpool16i::launch<2>(p,')+_SY4+(');'+_SY20+(_SP187+'ROUTER_NEW_SRC (v48) ----\n'))))+_SB97+'namespace bgrouter2 {\n'+_SX602+_SY491+' if(p.H!=7){DL_PDL_ENTRY();}\n'+_SP296+_SY610+_SY613+_SP66+'4);__syncthreads();\n'+_SY295+_SX614+((_SP66+'7);\n')+_SY226+(_SP204+'if(p.S==1) {\n'))+_SB560+_SX304+'namespace bgrouter2 {\ntemplate<int MT,int NG> __global__ __maxnreg__(96) void kernel_hl(P p) {'+_SP117+' if(p.H!=7){DL_PDL_ENTRY();}\nconstexpr int NT=32*NG;\nconst int SPLIT=p.S;\n'+_SY571+_SY563+"""const int steps=(kb1-kb0)/(2*NG);
const int tile0=(g/4)*(p.K/64)+kb0;
stamp(p,0);
float acc[MT/8][4]={};
for(int it=0;it<steps;it++) {
const int kh=2*(ng+it*NG);
const Packet zh=load(p,tile0+kh,t),zl=load(p,tile0+kh+1,t);
uint4 xv[MT/8][2];
"""+_SY569+((_SP191+'(p.K/2)+((kb0+kh)/2)*64+16*(lane%4);\nxv[tok][0')+_SB30+r"""));
xv[tok][1"""+_SB30+'+8));\n}else {xv[tok][0]=xv[tok][1]=make_uint4(0,0,0,0);}\n}\nif(it==0)stamp(p,1);\n'+_SP0+'hl=0;hl<2;hl++) {\nconst Packet& z=hl?zl:zh;\n'+_SP0+'J=0;J<4;J++) {\nconst uint4 w=J==0?z.a:J==1?z.b:J==2?z.c:z.h;\nconst unsigned a[4]={w.x,w.y,w.z,w.w};\n'+_SP0+"""tok=0;tok<MT/8;tok++) {
const uint4 v=xv[tok][J/2];
if(J%2==0)mma(acc[tok],a,v.x,v.y);else mma(acc[tok],a,v.z,v.w);
}
}
}
}
"""+_SP30+(_SB395+'stamp(p,4);__syncthreads();\n'))+_SY295+(_SY99+('float*>(p.y)[size_t(i/16)*p.N+g*16+i%16]=v;\nelse if(p.H==3)atomicAdd(static_cast<float*>(p.y)+size_t(i/16)*p.N+g*16+i%16,v);\n'+_SY510+'\n}\nif(SPLIT==1||p.H==3){stamp(p,7);return;}\n'))+_SX566+((r"""__syncthreads();"""+_SP445+'stamp(p,7);\n}\ntemplate<int MT,int NG> void launch_hl(P p,cudaStream_t st) {\nconst int bytes=NG*MT*20*4;auto fn=kernel_hl<MT,NG>;\n'+_SP69+_SY1+(('bytes));\n'+_SP109)+_SY306+(';cfg.stream=st;'+_SP10+'[1];\nattr[0].id='))+_SP6+r"""attr[0"""+_SP8+_SX80+'dl_bg_pdl;\n'+_SX9+'fg,fn,p));\n}\n}\nvoid router2_run'+_SX36+_SX140+r""") {
bgrouter2""")+_SP595+',nullptr,0};\nconst int hl=(D>>12)&1;\nif(D>>9&1)p.H=7; if(D>>17&1)p.H=3; D&=255;\n')+_SX296+'TORCH_CHECK(p.M>8&&p.M<=32&&S==8&&NG==(p.M<=16?16:8)&&D==1,"router stream shape");if(p.M<=16)bgrouter2::launch<16,16,1>(p,st);else if(hl&&(p.K/64)%(2*8*S)==0)bgrouter2::launch_hl<32,8>(p,st);\nelse bgrouter2::launch<32,8,1>(p,st);\n'+_SY160+r"""namespace bg15_1 {
"""+_SY602+_SP52+',int CS> '+_SP5+'32*NG,(NG<=8?2:1)) void kernel(P p) { if(p.H!=7){DL_PDL_ENTRY();}\np.trace=nullptr;\nconstexpr int NT=32*NG;\nconstexpr int SPLIT=CS;constexpr bool ONE=CS==1;\n'+_SY571+_SY34+'unsigned long long rxbar;\n'+_SY610+((_SX43+'if constexpr(!ONE){\nif(ti==0){unsigned b=smem(&rxbar);\n')+_SX11+'1;"::"r"(b):"memory");\n'+_SP17+r"""":::"memory");
"""+_SY13+'[%0],%1;"::"r"(b),"r"((MT*16/CS)*4*(CS-1)):"memory");\n}\n'+_SX22+'":::"memory");\n}\n#endif\n')+_SY613+_SB136+_SY295+((_SX43+('if constexpr(!ONE) {\nfloat* inbound=red+NG*MT*20;constexpr int SPAN=MT*16/CS,NV=(MT*16+NT-1)/NT;float value[NV]={};\n'+_SP0+'v=0;v<NV;v++){\nconst int i=ti+v*NT;if(i<MT*16){const int src=(i/16)*20+i%16;value[v]=red[src];\n'+_SP0+'q=1;q<NG;q++)value[v]+=red[q*MT*20+src];}\n}\nstamp(p,5);\n'))+_SP44+r"""
""")+_SB553+('if(i<MT*16&&dest!=sp){unsigned peer;const unsigned local=smem(inbound+sp*SPAN+slot);\nasm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(peer):"r"(local),"r"(dest));\nunsigned bar;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(bar):"r"(smem(&rxbar)),"r"(dest));\n'+_SX15+'b32 [%0],%1,[%2];"::"r"(peer),"f"(value[v]),"r"(bar):"memory");}\n}\nunsigned done;const unsigned b=smem(&rxbar);\ndo{'+_SX29+'p; '+_SP31+('p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(done):"r"(b'+_SX85+';\nstamp(p,6);\n'))+_SB553+'if(i<p.M*16&&dest==sp){\n'+_SP0+"""q=0;q<CS;q++)if(q!=sp)value[v]+=inbound[q*SPAN+slot];
static_cast<float*>(p.y)[size_t(i/16)*p.N+g*16+i%16]=value[v];
}
}
}else
#endif
{
"""+_SX614+((_SB440+',int CS> void launch_one(P p,cudaStream_t st) {\nint bytes=NG*MT*20*4+(CS>1?MT*16*4:0);auto fn=kernel<MT,NG,D,CS>;\n'+_SP69+_SY1+'bytes));\nint dev,major;C10_CUDA_CHECK(cudaGetDevice(&dev));'+_SB62+'major,cudaDevAttrComputeCapabilityMajor,dev));\nif(CS>1&&major>=9){'+_SP18+_SP441+';cfg.stream=st;\n'+_SP10+'[3]{};attr[0'+_SP45+'[0].val.clusterDim.x=CS;attr[0].val.clusterDim.y=attr[0].val.clusterDim.z=1;attr[1'+_SX242+'1'+_SY38+'=('+_SB18+')dl_bg_policy;attr[2].id='+_SP6+r"""attr[2"""+_SP8+_SX80+'2+dl_bg_pdl;\n'+_SX9+'fg,fn,p));\n}else{'+_SP18+_SP441)+_SB32+((r"""fn,p));}
"""+_SY226+"""if(p.S==1)launch_one<MT,NG,D,1>(p,st);
else if(p.S==2)launch_one<MT,NG,D,2>(p,st);
else if(p.S==4)launch_one<MT,NG,D,4>(p,st);
else launch_one<MT,NG,D,8>(p,st);
}
}
void round4_1_run""")+_SX36+_SX140+r""") {
bg15_1""")+_SP595+'};\nif(D>>9&1)p.H=7; D&=255;\nTORCH_CHECK((S==1||S==2||S==4||S==8),"cluster split must be one, two, four or eight");\n')+_SX296+'TORCH_CHECK(p.M<=16&&S==8&&NG==16&&D==1,"round4 shape");bg15_1::launch_one<16,16,1,8>(p,st);\n'+_SY20+_SX568+(((_SB26+('namespace bgr5wide {\n'+_SB0+'uint4 ld4(const void* p) {uint4 v;'))+_SB10+_SX432+(('template<bool FP,int NW,int W,int D>'+_SP5+"""NW*32,2) void gemv(const void* weight,const __nv_bfloat16* x,void* y,int N,int K) {
const bool early=!FP&&(K&1);K=FP?8192:4096;   
constexpr int V=FP?4:8,R=NW/W;
int lane=threadIdx.x%32,warp=threadIdx.x/32,row=blockIdx.x*R+warp/W,wr=warp%W;
float acc[4]={};uint4 a[D],xv[D];
if(early) {
""")+_SP0+'j=0;j<D;j++) {int k=j*32*W*V+(wr*32+lane)*V;'+_SX335+'}\n}\nDL_PDL_ENTRY();\nfor(int base=0;base<K;base+=32*W*V*D) {\n'+_SP0+'j=0;j<D;j++) {\nint k=base+j*32*W*V+(wr*32+lane)*V;\nif(!(early&&base==0))'+_SX335+'\nif(k<K) {\nif constexpr(FP){uint2 v=__ldg('+_SX5+'2*>(x+k));xv[j]=make_uint4(v.x,v.y,0,0);}\nelse xv[j]=__ldg('+_SX1+'x+k));\n}else xv[j]=make_uint4(0,0,0,0);\n}\n'+_SP0+'j=0;j<D;j++) {\nif constexpr(FP) {\nfloat2 x0')+_SP141+'xv[j].x));\nfloat2 x1'+_SP141+(('xv[j].y));\nacc[0'+_SY118+'x),x0.x,acc[0]);acc[1'+_SY118+'y),x0.y,acc[1]);\nacc[2'+_SY118+'z),x1.x,acc[2]);acc[3'+_SY118+'w),x1.y,acc[3]);\n}else {\nunsigned aw[4]={a[j].x,a[j].y,a[j].z,a[j].w},xx[4]={xv[j].x,xv[j].y,xv[j].z,xv[j].w};\n')+_SP0+'q=0;q<4;q++){float2 av')+_SP141+r"""aw[q]));float2 bv"""+_SP141+("""xx[q]));acc[q]=fmaf(av.x,bv.x,acc[q]);acc[q]=fmaf(av.y,bv.y,acc[q]);}
}
}
}
float v=(acc[0]+acc[1])+(acc[2]+acc[3]);
"""+_SP0+'d=16;d;d/=2)v+=__shfl_down_sync(0xffffffff,v,d)'+_SB130+';if(lane==0)red[warp]=v;__syncthreads();\nif(threadIdx.x<R) {int r=blockIdx.x*R+threadIdx.x;float z=0;\n'+_SP0+('j=0;j<W;j++)z+=red[threadIdx.x*W+j];\nif(r<N){if constexpr(FP)static_cast<float*>(y)[r]=z;else '+_SX118+'y)[r]=__float2bfloat16(z);}\n}\n}\n}\nvoid round5_tail_run(torch::Tensor w,'+_SB80+'y,int64_t early){   \nconst int N=y.size(1),K=x.size(1);auto st='))+_SY4+';\nTORCH_CHECK(x.size(0)==1,"single-token tail");\nTORCH_CHECK(w.scalar_type()!=at::kFloat&&K==4096,"bf16 slice, K 4096");\n{\n'+_SX44+('(N+1)/2);'+_SX76+'cfg.dynamicSmemBytes=0'))+_SB32+('bgr5wide::gemv<false,16,8,2>,w.data_ptr(),'+_SX198+'y.data_ptr(),N,K|(early&&dl_bg_pdl?1:0)));}\n}\n'))+_SY160+('namespace bgr6_pool8 {\n'+_SB0+('uint4 mg134_current'+_SX66+_SY15+'ca.'+_SY79+'\n:'+_SX25+'):"l"(p):"memory");return v;\n}\n'))+_SP559+(_SB89+('};\nstruct Packet {uint4 a,b;uint2 c;unsigned sign,h,extra;};\nstruct Header {uint4 v;};\n'+_SP416+('return Header{__ldg('+_SX1+'p.h)+size_t(kb)*4+tid/32)};\n}\n'+_SB0+('uint4 mg135_first4'+_SX66+'asm volatile("ld.volatile.global.'+_SY79+'\n:'+_SX25)))+_SY243+'int2 mg135_first2(const void* p) {\nuint2 v;asm volatile("ld.volatile.global.v2.b32 {%0,%1},[%2];"\n:"=r"(v.x),"=r"(v.y'+_SY243+('nsigned mg135_first1(const void* p) {\nunsigned v;asm volatile("ld.volatile.global.b32 %0,[%1];"\n:"=r"(v):"l"(p):"memory");return v;\n}\n'+_SB0+('Packet mg135_first(P p,int kb,int tid,Header hdr) {\nPacket z;'+_SP209+'352;\nz.a=mg135_first4(q+tid);z.b=mg135_first4(q+128+tid);z.c=mg135_first2('+_SX5+'2*>(q+256)+tid);\nz.sign=mg135_first1(reinterpret_cast<const unsigned*>(q+320)+tid);z.extra=0;\n')))+_SP543+_SY318+'z.extra=mg135_first1(p.h+(v.w&0x1ffffffu)+rank);}\n'+_SB556+(r"""Packet z;
"""+_SB401+(_SY309+'z.extra=0;\n'))+_SP543+_SY318+'z.extra=__ldg(p.h+(v.w&0x1ffffffu)+rank);}\n'+_SY608+_SP52+',bool ONE> '+_SP5+'32*NG,2) void kernel(P p,int dependencies) { \np.M=8;p.K=8192;p.trace=nullptr;\n'+_SP296+_SY563+_SY566+('Packet z[D];uint4 xv[D][2];\n'+_SY431+_SY136+'z[d]=load(p,tile0+ng+it*NG,t,head);'+_SP142+'it*NG)*64+16*(lane%4);'+_SP261+_SY45+r"""}"""+_SB141+'z[d]=mg135_first(p,tile0+ng+d*NG,t,head);\nif(dependencies) DL_PDL_ENTRY()'+_SB141+r"""{"""+_SP142+('d*NG)*64+16*(lane%4);'+_SP261))+_SX563+(_SB594+('{head=next;'+_SP280+'}\n'))+_SB633+(_SB233+_SB32+'kernel<MT,NG,D,true>,p,dl_bg_pdl));}\n'+_SX380+_SB32+('kernel<MT,NG,D,false>,p,dl_bg_pdl));}\n}\n}\n}\nvoid round6_pool8_run'+_SX36+_SX140+r""") {
bgr6_pool8"""+_SX55+r"""
"""))+_SP534+_SX296+'TORCH_CHECK(p.M==8&&p.K==8192&&S==1&&(NG==16||NG==8)&&D==1,"codec11 shape");\nif(NG==8)bgr6_pool8::launch<8,8,1>(p,st);else bgr6_pool8::launch<8,16,1>(p,st);   \n'+_SY160+'namespace bgr6_qkv16 {\n'+_SY602+_SP52+',bool ONE> '+_SP5+'32*NG,(NG<=8?2:1)) void kernel(P p) { DL_PDL_ENTRY();\np.trace=nullptr;p.K=8192;\n'+_SX610+_SY401+_SY560+_SX44+_SY442+';cfg.stream=st;'+_SP10+'[2];attr[0].id='+_SP6+r"""attr[0"""+_SP8+'=1;int na=dl_bg_pdl;if(dl_qkv16_carve>=0){attr[na].id='+_SX77+'attr'+_SX84+'=(unsigned)dl_qkv16_carve;na++;}'+_SY86+'na;'+_SX31+'ernel<MT,NG,D,true>,p));}\n'+_SX304+(('void round6_qkv16_run'+_SX36+'\n')+_SY138+('bgr6_qkv16'+_SX55+'\n'))+_SP534+('TORCH_CHECK(p.K%(64*S*NG)==0&&p.N%64==0&&p.M<=16&&p.K==8192,"bg shape");\nauto st='+_SY4+((';\n'+_SB518+'if(NG==8)bgr6_qkv16::launch<16,8,1>(p,st);else bgr6_qkv16::launch<16,16,1>(p,st);\n')+_SY20))
BG_CPP_SRC=(('void bg'+_SY65+'bg_set_o_fixed(int64_t on);\nvoid bg_set_qkv16_carve(int64_t v);\nvoid bg_set_policy(int64_t v);\nvoid bgraw')+_SB59+r"""void raw16"""+_SB59+r"""void out11_20"""+_SB59+('void pool16i_run('+_SY27+_SX41+',int,int,int'+_SX309+('\nvoid round5_tail_run('+_SX41+',torch::Tensor,int64_t);\nvoid round6_pool8'))+_SB59+r"""void round6_qkv16"""+_SB59+r"""void router2"""+_SB59+r"""void round4_1"""+_SB59)
def _bg_cuda_src():
 i=BG_CUDA_SRC.index(_SP187+'OUT11_16_SRC ----');j=BG_CUDA_SRC.index("// ---- ",i+10);o20=BG_CUDA_SRC[i:j].replace("out11_16","out11_20").replace("(16+4*16)+(tid/32)*(4+16)","(16+4*20)+(tid/32)*(4+20)");o20=o20.replace("if(tid%32<16)z.plane","if(tid%32<20)z.plane");o20=o20.replace("stamp(p,4);__syncthreads();","stamp(p,4);   /* v57: v21 drops this barrier */",1);o20=o20.replace(_SP52+',bool ONE> __global__',(_SP52+',bool ONE,bool FIXED=false> __global__'),1);entry='void kernel(P p) {'+_SP117+' ';assert o20.count(entry)==1;o20=o20.replace(entry,'void kernel(P p) { const int mg166_preload_steps=p.K/(64*NG); if constexpr(FIXED){p.M=8;p.N=8192;p.K=1024;}'+_SP117+' ',1);marker=' if(p.S==1) {\n';assert o20.count(marker)==1;o20=o20.replace(marker,marker+'  auto mg163_kernel=(mg188_full_o && p.M==8 && p.N==8192 && p.K==1024) ? kernel<MT,NG,D,true,true> : kernel<MT,NG,D,true,false>;\n',1);o20=o20.replace(_SX63+'<MT,NG,D,true>,','cudaFuncSetAttribute(mg163_kernel,');o20=o20.replace(_SB76+'kernel<MT,NG,D,true>,p)',_SB76+'mg163_kernel,p)');first_packet='for(int d=0;d<D;d++) if(d<steps) '+_SX219;assert o20.count(first_packet)==1;o20=o20.replace(first_packet,'for(int d=0;d<D;d++) if(d<(FIXED?mg166_preload_steps:steps)) '+_SX219,1);return BG_CUDA_SRC[:i]+o20+BG_CUDA_SRC[j:]
def _bg_raw_small_pack(w):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();return dict(data=tiles,header=torch.empty(0,device=w.device,dtype=torch.int32),raw=torch.empty(0,device=w.device,dtype=torch.bfloat16),bytes=tiles.numel()*2,count=torch.zeros(n//16,device=w.device,dtype=torch.int32))
def _bg_pack_pool11(w,base=None):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();bits=tiles.view(torch.int16).reshape(-1,4,128,8).permute(0,2,1,3).reshape(-1,128,32).to(torch.int64)&65535;hi=(bits>>8)&127;amax=hi.amax(-1);span=amax-hi.amin(-1);wide=span>3;freq=torch.bincount(amax.flatten(),minlength=128);mode=int((freq[:-1]+freq[1:]).argmax());rawmask=(span>7)|(amax<mode)|(amax>mode+1);bas=(hi.amax(-1)-torch.where(wide,7,3)).clamp(min=0);code=(hi-bas[:,:,None]).clamp(0,7);hdr=torch.where(rawmask,255,bas|(wide.long()<<7)).to(torch.uint8);nt=bits.shape[0];sh8=torch.arange(4,device=w.device)*8;lo=((bits&255).reshape(nt,128,8,4)<<sh8).sum(-1);low=lo.reshape(nt,128,2,4).permute(0,2,1,3).reshape(nt,1024);cv=code.reshape(nt,128,4,2,4);sg=((bits>>15)&1).reshape(nt,128,4,2,4);pair=(cv[:,:,:,0,:]&3)|((cv[:,:,:,1,:]&3)<<4)|(sg[:,:,:,0,:]<<7)|(torch.roll(sg[:,:,:,1,:],1,-1)<<3);c=(pair<<sh8).sum(-1);common=torch.stack((c[:,:,0]|((c[:,:,3]&0x11111111)<<2),c[:,:,1]|((c[:,:,3]&0x22222222)<<1),c[:,:,2]|((c[:,:,3]&0x88888888)>>1)),2);code2=common[:,:,:2].reshape(nt,256);sign=common[:,:,2];third=(((cv[:,:,:,0,:]>>2)&1)<<2)|(((cv[:,:,:,1,:]>>2)&1)<<6);e=(third<<sh8).sum(-1);extra=e[:,:,0]|(e[:,:,1]<<1)|(e[:,:,2]>>2)|(e[:,:,3]>>1);data=torch.cat((low,code2,sign),1).to(torch.int32).contiguous();active=wide&~rawmask;counts=active.reshape(-1,32).sum(-1);offset=counts.cumsum(0)-counts+nt*16;assert int(offset[-1]+counts[-1])<(1<<25),'metadata offset exceeds format';shlane=torch.arange(32,device=w.device);wm=(active.reshape(-1,32).long()<<shlane).sum(-1);bm=((amax==mode+1).reshape(-1,32).long()<<shlane).sum(-1);rm=(rawmask.reshape(-1,32).long()<<shlane).sum(-1);header=torch.stack((wm,bm,rm,offset|(mode<<25)),1).to(torch.int32).flatten();header=torch.cat((header,extra[active].to(torch.int32))).contiguous();return dict(data=data,header=header,raw=tiles,bytes=data.numel()*4+header.numel()*4+int(rawmask.sum())*64,count=torch.zeros(n//16,device=w.device,dtype=torch.int32))
def _bg_pack_out11(w,cap):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();bits=tiles.view(torch.int16).reshape(-1,4,128,8).permute(0,2,1,3).reshape(-1,128,32).to(torch.int64)&65535;hi=(bits>>8)&127;amax=hi.amax(-1);span=amax-hi.amin(-1);wide=span>3;freq=torch.bincount(amax.flatten(),minlength=128);mode=int((freq[:-1]+freq[1:]).argmax());rawmask=(span>7)|(amax<mode)|(amax>mode+1);bas=(hi.amax(-1)-torch.where(wide,7,3)).clamp(min=0);code=(hi-bas[:,:,None]).clamp(0,7);hdr=torch.where(rawmask,255,bas|(wide.long()<<7)).to(torch.uint8);nt=bits.shape[0];sh8=torch.arange(4,device=w.device)*8;lo=((bits&255).reshape(nt,128,8,4)<<sh8).sum(-1);low=lo.reshape(nt,128,2,4).permute(0,2,1,3).reshape(nt,1024);cv=code.reshape(nt,128,4,2,4);sg=((bits>>15)&1).reshape(nt,128,4,2,4);pair=(cv[:,:,:,0,:]&3)|((cv[:,:,:,1,:]&3)<<4)|(sg[:,:,:,0,:]<<7)|(torch.roll(sg[:,:,:,1,:],1,-1)<<3);c=(pair<<sh8).sum(-1);common=torch.stack((c[:,:,0]|((c[:,:,3]&0x11111111)<<2),c[:,:,1]|((c[:,:,3]&0x22222222)<<1),c[:,:,2]|((c[:,:,3]&0x88888888)>>1)),2);code2=common[:,:,:2].reshape(nt,256);sign=common[:,:,2];third=(((cv[:,:,:,0,:]>>2)&1)<<2)|(((cv[:,:,:,1,:]>>2)&1)<<6);e=(third<<sh8).sum(-1);extra=e[:,:,0]|(e[:,:,1]<<1)|(e[:,:,2]>>2)|(e[:,:,3]>>1);data=torch.cat((low,code2,sign),1).to(torch.int32).contiguous();active=(wide&~rawmask).reshape(-1,32);rank=active.cumsum(-1)-1;overflow=active&(rank>=cap);rawmask=rawmask|overflow.reshape(nt,128);active=active&~overflow;shlane=torch.arange(32,device=w.device);wm=(active.long()<<shlane).sum(-1);bm=((amax==mode+1).reshape(-1,32).long()<<shlane).sum(-1);rm=(rawmask.reshape(-1,32).long()<<shlane).sum(-1);head=torch.stack((wm,bm,rm,torch.full_like(wm,mode)),1).to(torch.int32);plane=torch.zeros((nt*4,cap),device=w.device,dtype=torch.int32);warp=torch.arange(nt*4,device=w.device)[:,None].expand(nt*4,32);plane[warp[active],rank[active]]=extra.reshape(-1,32)[active].to(torch.int32);header=torch.cat((head,plane),1).flatten().contiguous();return dict(data=data,header=header,raw=tiles,bytes=data.numel()*4+header.numel()*4+int(rawmask.sum())*64,count=torch.zeros(n//16,device=w.device,dtype=torch.int32))
def _bg_pool16_pack_original(w,base):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();bits=tiles.view(torch.int16).reshape(-1,4,128,8).to(torch.int64)&65535;hi=(bits>>8)&127;bas=(hi.amax((1,3))-7).clamp(min=0);code=hi-bas[:,None,:,None];rawmask=(code<0).any((1,3));header=(bas|(rawmask.long()<<7)).to(torch.uint8).contiguous();lo=bits&255;code=code.clamp(0,7)|((bits>>12)&8);s8=torch.arange(4,device=w.device)*8;s4=torch.tensor([0,8,16,24,4,12,20,28],device=w.device);planes=torch.stack(((lo[...,:4]<<s8).sum(-1),(lo[...,4:]<<s8).sum(-1),(code<<s4).sum(-1)),2);data=planes.permute(0,3,1,2).reshape(-1,128,3,4).permute(0,2,1,3).contiguous().to(torch.int32);return dict(data=data,header=header,raw=tiles,bytes=data.numel()*4+header.numel()+int(rawmask.sum())*64,count=torch.zeros(n//16*2,device=w.device,dtype=torch.int32))
def _bg_pool16_pack(w):
 pk=_bg_pool16_pack_original(w,None);z=pk['data'].to(torch.int64)&0xffffffff;v=z.permute(0,2,1,3).reshape(-1,128,4,3);e=v[:,:,:,2];sign=e&0x80808080;v[:,:,:,2]=(e&0x77777777)|((e&0x08080808)<<4)|((sign<<4)&0xffffffff)|(sign>>28);pk['data']=v.reshape(-1,128,3,4).permute(0,2,1,3).contiguous().to(torch.int32);return pk
def _inline_pack243(pk,k,cap=32):
 ngrp=pk['header'].numel()//(k//64*32);steps=k//1024;oldh=pk['header'].reshape(-1,k//64,4,32).permute(0,2,1,3).reshape(ngrp,steps,16,32).permute(0,2,1,3).reshape(ngrp,16,steps*32).long();raw=pk['raw'].view(torch.int32).reshape(-1,k//64,4,4,32,4).permute(0,3,1,4,2,5).reshape(ngrp,steps,16,32,16).permute(0,2,1,3,4).reshape(ngrp,16,steps*32,16);mask=(oldh&128)!=0;rank=mask.int().cumsum(-1)-1;keep=mask&(rank<cap);maxcount=min(cap,int(mask.sum(-1).max()));stride=max(128,((maxcount*64+127)//128)*128);aux=torch.zeros((ngrp,16,stride//4),device=oldh.device,dtype=torch.int32);g,ng,lane=keep.nonzero(as_tuple=True);cols=rank[g,ng,lane,None]*16+torch.arange(16,device=oldh.device);aux[g[:,None],ng[:,None],cols]=raw[g,ng,lane];hdr=torch.where(mask,torch.where(keep,128+rank,255),oldh).to(torch.uint8);h=hdr.reshape(ngrp,16,steps,32).permute(0,2,1,3).reshape(-1,4,k//64,32).permute(0,2,1,3).reshape(-1,128).contiguous();return dict(data=pk['data'],header=h,raw=pk['raw'],count=aux)
def _bfm_bg_pool16_pack_original(w,base):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();bits=tiles.view(torch.int16).reshape(-1,4,128,8).to(torch.int64)&65535;hi=(bits>>8)&127;bas=(hi.amax((1,3))-7).clamp(min=0);code=hi-bas[:,None,:,None];rawmask=(code<0).any((1,3));header=(bas|(rawmask.long()<<7)).to(torch.uint8).contiguous();lo=bits&255;code=code.clamp(0,7)|((bits>>12)&8);s8=torch.arange(4,device=w.device)*8;s4=torch.tensor([0,8,16,24,4,12,20,28],device=w.device);planes=torch.stack(((lo[...,:4]<<s8).sum(-1),(lo[...,4:]<<s8).sum(-1),(code<<s4).sum(-1)),2);data=planes.permute(0,3,1,2).reshape(-1,128,3,4).permute(0,2,1,3).contiguous().to(torch.int32);return dict(data=data,header=header,raw=tiles,bytes=data.numel()*4+header.numel()+int(rawmask.sum())*64,count=torch.zeros(n//16*2,device=w.device,dtype=torch.int32))
def _bfm_pack_comp12(w):
 pk=_bfm_bg_pool16_pack_original(w,None);z=pk['data'].to(torch.int64)&0xffffffff;v=z.permute(0,2,1,3).reshape(-1,128,4,3);e=v[:,:,:,2];sign=e&0x80808080;v[:,:,:,2]=(e&0x77777777)|((e&0x08080808)<<4)|((sign<<4)&0xffffffff)|(sign>>28);pk['data']=v.reshape(-1,128,3,4).permute(0,2,1,3).contiguous().to(torch.int32);return pk
def _bfm_pack_pool11(w,base=None):
 n,k=w.shape;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];j,r,e=idx//8,(idx%8)//2,idx%2;row=(lane//4+8*(r&1)).expand(32,32);kk=(16*(lane%4)+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().reshape(n//16,16,k//64,64).permute(0,2,1,3)[:,:,row,kk];tiles=vals.reshape(n//64,4,k//64,32,4,8).permute(0,2,4,1,3,5).contiguous();bits=tiles.view(torch.int16).reshape(-1,4,128,8).permute(0,2,1,3).reshape(-1,128,32).to(torch.int64)&65535;hi=(bits>>8)&127;amax=hi.amax(-1);span=amax-hi.amin(-1);wide=span>3;freq=torch.bincount(amax.flatten(),minlength=128);mode=int((freq[:-1]+freq[1:]).argmax());rawmask=(span>7)|(amax<mode)|(amax>mode+1);bas=(hi.amax(-1)-torch.where(wide,7,3)).clamp(min=0);code=(hi-bas[:,:,None]).clamp(0,7);hdr=torch.where(rawmask,255,bas|(wide.long()<<7)).to(torch.uint8);nt=bits.shape[0];sh8=torch.arange(4,device=w.device)*8;lo=((bits&255).reshape(nt,128,8,4)<<sh8).sum(-1);low=lo.reshape(nt,128,2,4).permute(0,2,1,3).reshape(nt,1024);cv=code.reshape(nt,128,4,2,4);sg=((bits>>15)&1).reshape(nt,128,4,2,4);pair=(cv[:,:,:,0,:]&3)|((cv[:,:,:,1,:]&3)<<4)|(sg[:,:,:,0,:]<<7)|(torch.roll(sg[:,:,:,1,:],1,-1)<<3);c=(pair<<sh8).sum(-1);common=torch.stack((c[:,:,0]|((c[:,:,3]&0x11111111)<<2),c[:,:,1]|((c[:,:,3]&0x22222222)<<1),c[:,:,2]|((c[:,:,3]&0x88888888)>>1)),2);code2=common[:,:,:2].reshape(nt,256);sign=common[:,:,2];third=(((cv[:,:,:,0,:]>>2)&1)<<2)|(((cv[:,:,:,1,:]>>2)&1)<<6);e=(third<<sh8).sum(-1);extra=e[:,:,0]|(e[:,:,1]<<1)|(e[:,:,2]>>2)|(e[:,:,3]>>1);data=torch.cat((low,code2,sign),1).to(torch.int32).contiguous();active=wide&~rawmask;counts=active.reshape(-1,32).sum(-1);offset=counts.cumsum(0)-counts+nt*16;assert int(offset[-1]+counts[-1])<(1<<25),'metadata offset exceeds format';shlane=torch.arange(32,device=w.device);wm=(active.reshape(-1,32).long()<<shlane).sum(-1);bm=((amax==mode+1).reshape(-1,32).long()<<shlane).sum(-1);rm=(rawmask.reshape(-1,32).long()<<shlane).sum(-1);header=torch.stack((wm,bm,rm,offset|(mode<<25)),1).to(torch.int32).flatten();header=torch.cat((header,extra[active].to(torch.int32))).contiguous();return dict(data=data,header=header,raw=tiles,bytes=data.numel()*4+header.numel()*4+int(rawmask.sum())*64,count=torch.zeros(n//16,device=w.device,dtype=torch.int32))
def _bg_prepare(weights,st,device):
 bg={"empty_f":torch.empty(0,device=device,dtype=torch.float32),"empty_l":torch.empty(0,device=device,dtype=torch.int64)};bg["qkv"]=_bg_raw_small_pack(st["qkv_gate"])
 if _DEV.get("sm90"):
  if{"qkv_gate1","qkv_gate8"}&DL_BFM:
   bg["bfm_qkv_gate"]=_bfm_pack_comp12(st["qkv_gate"]);bg["bfm_qkv_gate"]["n"]=st["qkv_gate"].shape[0]
  bg["bfm_o1"]=_bfm_pack_comp12(st["o"]);bg["bfm_o1"]["n"]=st["o"].shape[0]
 bg["o8"]=_bg_pack_out11(st["o"],20);bg["o16"]=_bg_raw_small_pack(st["o"]);bg["o16"]["count"]=torch.zeros(st["o"].shape[0]//16*4,device=device,dtype=torch.int32)
 if _DEV.get("sm90"):
  bg["bfm_pooler"]=_bfm_pack_pool11(st["pooler"]);bg["bfm_pooler"]["n"]=st["pooler"].shape[0]
 bg["pool8"]=_bg_pack_pool11(st["pooler"]);bg["pool16"]=_bg_pool16_pack(st["pooler"]);bg["pool16i"]=_inline_pack243(bg["pool16"],st["pooler"].shape[1]);n,k=st["router_hi"].shape;virtual=torch.stack((st["router_hi"].reshape(n,k//64,64),st["router_lo"].reshape(n,k//64,64)),2).reshape(n,k*2);bg["router"]=_bg_raw_small_pack(virtual.contiguous());gen=torch.Generator(device=device).manual_seed(48)
 for m in(9,16,17,32):
  if m>DL_BG_ROUTER_MAX_T:
   continue
  x=torch.randn((m,k),generator=gen,device=device,dtype=torch.float32).to(torch.bfloat16);y=_bg_router(x,m,bg);ref=torch.nn.functional.linear(x.float(),st["router_hi"].float()+st["router_lo"].float());err=(y-ref).abs().max().item()/max(ref.abs().max().item(),1e-6)
  if not err<1e-4:
   print(f"[v48] bf16_ldg router2 m={m} rejected: rel err {err:.3g}",flush=True);bg.pop("router",None);break
 gen=torch.Generator(device=device).manual_seed(46)
 for layer in("qkv_gate","o","pooler"):
  w=st[layer]
  for m in(1,3,8,9,16):
   if m>DL_BG_MAX_T:
    continue
   x=torch.randn((m,w.shape[1]),generator=gen,device=device,dtype=torch.float32).to(torch.bfloat16);y=_bg_run(x,layer,m,bg)
   if y is None:
    continue
   ref=torch.nn.functional.linear(x.float(),w.float());err=(y.float()-ref).abs().max().item()/max(ref.abs().max().item(),1e-6)
   if not err<2e-2:
    print(f"[v46] bf16_ldg small path {layer} m={m} rejected: rel err {err:.3g}",flush=True)
    for key in{"qkv_gate":("qkv",),"o":("o8","o16"),"pooler":("pool8","pool16","pool16i","bfm_pooler")}[layer]:
     bg.pop(key,None)
 return bg
_BG_TAIL=0
def _bg_router(x,m,bg):
 pk=bg.get("router")
 if pk is None or not 8<m<=min(32,DL_BG_ROUTER_MAX_T)or not x.is_contiguous():
  return None
 n=pk["count"].numel()*16;mt=16 if m<=16 else 32;out=torch.empty((m,n),device=x.device,dtype=torch.float32);_h1y=_H1R.pop("y",None)
 if _h1y is not None:
  assert tuple(_h1y.shape)==(m,n),("h1chain RA shape",_h1y.shape,(m,n));out=_h1y
 if m<=16:
  idx,split=(1,8)if m<=16 else(2,4);part=torch.empty((n//16*split,mt,16),device=x.device,dtype=torch.float32);getattr(_EXT,f"round4_{idx}_run")(pk["data"],pk["header"],pk["raw"],x,out,part,pk["count"],bg["empty_l"],split,16,1|_BG_TAIL);return out
 part=torch.empty((n//16*8*2,mt,16),device=x.device,dtype=torch.float32);_H1R["logits"]=out;_EXT.router2_run(pk["data"],pk["header"],pk["raw"],x,out,part,pk["count"],bg["empty_l"],8,16 if m<=16 else 8,1|_BG_TAIL|(4096 if m>16 else 0)|(131072 if(_H1R["ra"]and m>16)else 0));return out
def _bg_run(x,layer,m,bg):
 if layer=="pooler" and m==1 and x.is_contiguous()and x.shape[1]==8192:
  pk=bg.get("bfm_pooler")
  if pk is not None:
   out=torch.empty((m,pk["n"]),device=x.device,dtype=torch.bfloat16);_EXT.dl_bfm(pk["data"],pk["header"],pk["raw"],x,out,4);return out
 if m in(1,8)and f"{layer}{m}" in DL_BFM and x.is_contiguous():
  pk=bg.get("bfm_qkv_gate" if layer=="qkv_gate" else "bfm_o1" if m==1 else "bfm_o8")
  if pk is not None and x.shape[1]==(8192 if layer=="qkv_gate" else 1024):
   out=torch.empty((m,pk["n"]),device=x.device,dtype=torch.bfloat16);_EXT.dl_bfm(pk["data"],pk["header"],pk["raw"],x,out,(0 if m==1 else 1)if layer=="qkv_gate" else(2 if m==1 else 3));return out
 if m>DL_BG_MAX_T or not x.is_contiguous():
  return None
 r6=None
 if layer=="pooler" and m==8:
  r6=(bg.get("pool8"),_EXT.round6_pool8_run,1,DL_POOL8_NG)
 elif layer=="qkv_gate" and 8<m<=16:
  r6=(bg.get("qkv"),_EXT.round6_qkv16_run,1,16)
 if r6 is not None and r6[0]is not None and x.shape[1]==8192:
  pk,run,split,ng=r6;n=pk["count"].numel()*16;out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16);run(pk["data"],pk["header"],pk["raw"],x,out,bg["empty_f"],pk["count"],bg["empty_l"],split,ng,1);return out
 if layer=="qkv_gate":
  pk=bg.get("qkv")
  if pk is None:
   return None
  out=torch.empty((m,pk["count"].numel()*16),device=x.device,dtype=torch.bfloat16);fn=_EXT.bgraw_run if m<=8 else _EXT.raw16_run;fn(pk["data"],pk["header"],pk["raw"],x,out,bg["empty_f"],pk["count"],bg["empty_l"],1,16,1|(int("qkv" in DL_BG_PF)<<8));return out
 if layer=="o":
  pk=bg.get("o8" if m<=8 else "o16")
  if pk is None:
   return None
  n=pk["count"].numel()*16//(4 if m>8 else 1);out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16);fn=_EXT.out11_20_run if m<=8 else _EXT.raw16_run;fn(pk["data"],pk["header"],pk["raw"],x,out,bg["empty_f"],pk["count"],bg["empty_l"],1,8,1|(int("o" in DL_BG_PF)<<8));return out
 if layer=="pooler":
  pk=bg.get("pool8" if m<=8 else "pool16")
  if pk is None:
   return None
  n=pk["count"].numel()*16//(1 if m<=8 else 2);out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  if m<=8:
   return None
  else:
   part=torch.empty((n//16*2,16,16),device=x.device,dtype=torch.float32);pki=bg.get("pool16i")
   if pki is None:
    return None
   _EXT.pool16i_run(pki["data"],pki["header"],pki["raw"],x,out,part,pki["count"],bg["empty_l"],1,16,1|(int("pool" in DL_BG_PF)<<8),_PF["g"],_PF["rs"])
   if _PF["rs"]is not None:
    _PF["ran"]=True
  return out
 return None
LT_CPP_SRC=(("""#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
#include <set>
#include <string>
#define LTCK(x) TORCH_CHECK((x)==CUBLAS_STATUS_SUCCESS,"cuBLASLt: ",#x)
struct LTPlan {
cublasLtHandle_t h;
cublasLtMatmulDesc_t op;
cublasLtMatrixLayout_t a,b,c;
std::vector<cublasLtMatmulAlgo_t> algos;
std::vector<std::vector<int64_t>> configs;
bool swap,fp32;
size_t workspace;
static const std::vector<cublasLtMatmulAlgoConfigAttributes_t>& attrs(){
static std::vector<cublasLtMatmulAlgoConfigAttributes_t> a={CUBLASLT_ALGO_CONFIG_ID,
CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};return a;
}
std::vector<int64_t> config(const cublasLtMatmulAlgo_t& algo){
std::vector<int64_t> v;size_t sz;
for(auto attr:attrs()){int val=0;size_t bytes=(attr==CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID||attr==CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)?2:4;
auto st=cublasLtMatmulAlgoConfigGetAttribute(&algo,attr,&val,bytes,&sz);
v.push_back(st==CUBLAS_STATUS_SUCCESS?val:0);}
return v;
}
LTPlan(int m,int n,int k,bool sw,bool wt,bool fp,size_t ws,int request,std::vector<int64_t> chosen):swap(sw),fp32(fp),workspace(ws){
LTCK(cublasLtCreate(&h));LTCK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
cublasOperation_t ta=swap?(wt?CUBLAS_OP_T:CUBLAS_OP_N):CUBLAS_OP_N;
cublasOperation_t tb=swap?CUBLAS_OP_T:(wt?CUBLAS_OP_N:CUBLAS_OP_T);
LTCK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
LTCK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
int wr=wt?k:n,wc=wt?n:k"""+_SX199+'a,CUDA_R_16BF,swap?wr:m,swap?wc:k,swap?wc:k))'+_SX199+'b,CUDA_R_16BF,swap?m:wr,swap?k:wc,swap?k:wc));\nauto row=CUBLASLT_ORDER_ROW;\n'+_SX215+'a'+_SY357+_SX215+'b,CUBLASLT_MATRIX_LAYOUT_ORDER,&row,sizeof(row)))'+_SX199+'c,fp?CUDA_R_32F:CUDA_R_16BF,swap?n:m,swap?m:n,n));\nif(!swap)'+_SX215+'c'+_SY357+"""if(!chosen.empty()){
cublasLtMatmulAlgo_t alg;
LTCK(cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,
fp?CUDA_R_32F:CUDA_R_16BF,fp?CUDA_R_32F:CUDA_R_16BF,chosen[0],&alg));
for(size_t j=1;j<chosen.size();j++){int v=chosen[j];LTCK(cublasLtMatmulAlgoConfigSetAttribute(&alg,attrs()[j],&v,j>=7?2:4));}
"""+_SX208+""" check;
LTCK(cublasLtMatmulAlgoCheck(h,op,a,b,c,c,&alg,&check));
TORCH_CHECK(check.state==CUBLAS_STATUS_SUCCESS && check.workspaceSize<=ws,"invalid fixed algo");
algos.push_back(alg);configs.push_back(config(alg));return;
}
cublasLtMatmulPreference_t pref;LTCK(cublasLtMatmulPreferenceCreate(&pref));
LTCK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
std::vector<"""+_SX208+"""> res(request);int found=0;
LTCK(cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,c,pref,request,res.data(),&found));
std::set<std::vector<int64_t>> seen;
for(int i=0;i<found;i++)if(res[i].state==CUBLAS_STATUS_SUCCESS){auto cf=config(res[i].algo);
if(seen.insert(cf).second){algos.push_back(res[i].algo);configs.push_back(cf);}}
cublasLtMatmulPreferenceDestroy(pref);
}
void expand(){
std::set<std::vector<int64_t>> seen(configs.begin(),configs.end());
auto seeds=algos;
for(auto seed:seeds){
auto conf=config(seed);
auto caps=[&](cublasLtMatmulAlgoCapAttributes_t attr){
size_t sz=0;cublasLtMatmulAlgoCapGetAttribute(&seed,attr,nullptr,0,&sz);
std::vector<int> vals(sz/4);
if(sz)cublasLtMatmulAlgoCapGetAttribute(&seed,attr,vals.data(),sz,&sz);
return vals;
};
auto tiles=caps(CUBLASLT_ALGO_CAP_TILE_IDS);if(tiles.empty())tiles.push_back(conf[1]);
auto stages=caps(CUBLASLT_ALGO_CAP_STAGES_IDS);if(stages.empty())stages.push_back(conf[2]);
auto cm=caps(CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
auto rm=caps(CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK);
auto sk=caps(CUBLASLT_ALGO_CAP_SPLITK_SUPPORT);
int custom=cm.empty()?0:cm[0],red=rm.empty()?0:rm[0];
for(int tile:tiles)for(int stage:stages)for(int co=0;co<=custom;co++)
for(int split:std::vector<int>{1,2,3,4,6,8,12,16,32})for(int reduction:std::vector<int>{0,1,2,4}){
if(split>1&&(sk.empty()||!sk[0]||!(red&reduction)))continue;
if(split==1&&reduction)continue;
int axes=(tile!=conf[1])+(stage!=conf[2])+(co!=conf[6])+((split!=conf[3])||(reduction!=conf[4]));
if(axes>1)continue;
auto al=seed;bool good=true;
int vals[]={tile,stage,split,reduction,0,co};
for(int j=1;j<=6;j++)if(cublasLtMatmulAlgoConfigSetAttribute(&al,attrs()[j],&vals[j-1],4)!=CUBLAS_STATUS_SUCCESS)good=false;
if(!good)continue;
auto cf=config(al);if(seen.count(cf))continue;
"""+_SX208+""" ck;
if(cublasLtMatmulAlgoCheck(h,op,a,b,c,c,&al,&ck)!=CUBLAS_STATUS_SUCCESS||ck.state!=CUBLAS_STATUS_SUCCESS||ck.workspaceSize>workspace)continue;
seen.insert(cf);algos.push_back(al);configs.push_back(cf);
}
}
}
~LTPlan(){cublasLtMatrixLayoutDestroy(a);cublasLtMatrixLayoutDestroy(b);cublasLtMatrixLayoutDestroy(c);cublasLtMatmulDescDestroy(op);cublasLtDestroy(h);}
void run(torch::Tensor w,"""+_SB80+'out,torch::Tensor ws,int i,float beta){\nfloat alpha=1;\nLTCK(cublasLtMatmul(h,op,&alpha,swap?w.data_ptr():x.data_ptr(),a,swap?x.data_ptr():w.data_ptr(),b,\n&beta,out.data_ptr(),c,out.data_ptr(),c,&algos.at(i),ws.data_ptr(),workspace,')+_SY4+r"""));
}
};
""")
LT_BIND='pybind11::class_<LTPlan>(m, "LtPlan", pybind11::module_local())\n.def(pybind11::init<int, int, int, bool, bool, bool, size_t, int, std::vector<int64_t>>())\n.def_readonly("configs", &LTPlan::configs).def("run", &LTPlan::run).def("expand", &LTPlan::expand);\n'
LT_CHOICES={('qkv_gate',128):(True,True,[66,15,35,1,0,0,3,0,7]),('qkv_gate',256):(False,False,[66,134,35,1,0,0,2,0,9]),('o',128):(True,False,[66,17,35,1,0,0,0,0,2]if S51_A113_LT_OPR else[66,18,35,1,0,0,0,0,5]),('o',256):((False,True,[66,17,35,1,0,0,0,0,2])if S51_A113_LT_OPR else(False,False,[66,21,35,1,0,0,6,0,5])),('unpooler',256):(False,True,[66,20,35,1,0,0,4,0,3])}
DL_LT71={int(v)for v in(os.environ.get("DL_LT71")if os.environ.get("DL_LT71")is not None else "128").split(",")if v}
if 128 in DL_LT71:
 LT_CHOICES[("unpooler",128)]=(False,True,[66,18,35,1,0,0,4,0,5])
if 256 in DL_LT71:
 LT_CHOICES[("unpooler",256)]=(True,False,[66,20,35,1,0,0,4,0,2])
DL_LT_PR={int(v)for v in(os.environ.get("DL_LT_PR")if os.environ.get("DL_LT_PR")is not None else "128,256").split(",")if v}
if 128 in DL_LT_PR:
 LT_CHOICES[("poolrouter",128)]=(False,False,[66,134,35,1,0,0,2,0,7])
if 256 in DL_LT_PR:
 LT_CHOICES[("poolrouter",256)]=(True,False,[66,183,35,1,0,0,0,0,2])
LT_WS_BYTES=32*1024*1024
LT_SHAPES={"qkv_gate":(2304,8192),"o":(8192,1024),"unpooler":(8192,4096),"poolrouter":(4608,8192)}
def _lt_prepare(st,device):
 st["lt"]={}
 if not(DL_LT and LT_CHOICES and _DEV.get("wgmma")):
  return
 st["lt_ws"]=torch.empty(LT_WS_BYTES,dtype=torch.uint8,device=device)
 for(layer,m),(swap,wt,cfg)in LT_CHOICES.items():
  n,k=LT_SHAPES[layer];w=st["poolrouter_w"]if layer=="poolrouter" else st[layer]
  if w is None or tuple(w.shape)!=(n,k):
   continue
  try:
   plan=_EXT.LtPlan(m,n,k,swap,wt,layer=="poolrouter",LT_WS_BYTES,1,cfg)
  except RuntimeError as e:
   print(f"[v50] cuBLASLt plan {layer} T={m} dropped: {e}",flush=True);continue
  if wt:
   key=layer+"_lt_t"
   if key not in st:
    st[key]=w.t().contiguous()
   w=st[key]
  st["lt"][(layer,m)]=(plan,w)
def lt_proj(x,layer,st):
 ent=st.get("lt",{}).get((layer,x.shape[0]))
 if ent is None or not x.is_contiguous():
  return None
 plan,w=ent;n=LT_SHAPES[layer][0];out=torch.empty((x.shape[0],n),dtype=torch.float32 if layer=="poolrouter" else torch.bfloat16,device=x.device);plan.run(w,x,out,st["lt_ws"],0,0.0);return out
_EXT=None
_DEV={}
def _arch_flags():
 major,minor=torch.cuda.get_device_capability()
 if(major,minor)==(9,0):
  arch=[_SP37]
 elif major>=10:
  arch=[f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a"]
 else:
  arch=[f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"]
 optin=torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin;big=optin>=200*1024;flags=["-O3","-std=c++20"]+arch+[f"-DATTN_L1_STAGES={6 if big else 4}","-DATTN_L8_STAGES=3"];flags=["--ftz=false","--prec-div=false"]+flags
 if major>=9:
  flags.append("-DATTN_CLUSTER_OK=1")
 return flags,major>=9
def _write_if_changed(path:str,text:str):
 try:
  with open(path)as f:
   if f.read()==text:
    return
 except OSError:
  pass
 with open(path,"w")as f:
  f.write(text)
MG157_CUDA_SRC=_SX568+((_SP80+"""
namespace sglang::device {
template<bool PDL> SGL_DEVICE void mg157_entry_wait() {
PDLTriggerSecondary<PDL>();
PDLWaitPrimary<PDL>();
}
template<bool PDL> SGL_DEVICE void mg157_late_trigger() {}
}
#define PDLWaitPrimary mg157_entry_wait
#define PDLTriggerSecondary mg157_late_trigger
#include <muse_spark_v12/norm_residual.cuh>
#undef PDLWaitPrimary
#undef PDLTriggerSecondary
namespace sglang {
template <
int64_t kHidden,
int kNumThreads,
int kClusterSize,
bool kUsePDL,
bool kPrefetchWeights,
bool kPostNormIsInputScale,
bool kHasRouter,
"""+_SX82+'>\n'+_SB9+'kNumThreads)\n'+_SB110+_SX7+"""NormResidualParams params) {
using namespace device;
using namespace device::norm_residual;
using namespace device::norm_residual_cluster;
constexpr int kTotalThreads = kNumThreads * kClusterSize;
constexpr int kPacks = kHidden / (kTotalThreads * kVec);
constexpr int kNumWarps = kNumThreads / kWarpThreads;
constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
""")+_SB472+'\nstatic_assert(kHidden % (kTotalThreads * kVec) == 0);\nusing BF16Vec = AlignedVector<bf16x2_t, kPairs>;\nusing F32Vec = AlignedVector<fp32x2_t, kFPairs>;\n'+_SP490+('\nconst int row = static_cast<int>(blockIdx.x) / kClusterSize;\nconst int64_t base = static_cast<int64_t>(row) * kHidden;\nconst auto branch'+_SY215+'branch) + base;\n'+_SP328+'const auto out = static_cast<bf16_t*>(params.output) + base;\n'+_SY327+'const auto router = static_cast<fp32_t*>(params.router_out) + (kHasRouter ? base : 0);\nconst auto post_weight'+_SY215+'post_weight);\nconst auto pre_weight'+_SY215+"""pre_weight);
const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
const auto beta_ptr = static_cast<const fp32_t*>(params.beta);
const bool channel_wise = kGate && params.gate_channel_wise;
const bool has_pre_weight = params.has_pre_weight;
__shared__ ReductionStorage4<kClusterSize, kNumWarps> reduction;
if (threadIdx.x == 0) {
ptx::mbar_init(&reduction.barrier, 1);
ptx::mbar_arrive_expect_tx(&reduction.barrier, (kClusterSize - 1) * sizeof(float4));
ptx::publish_cluster_barriers();
}
ptx::cluster_arrive_relaxed();
fp32x2_t values[kPacks][kPairs];
fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
fp32x2_t residual_terms[kPacks][kPairs];
fp32x2_t beta_values[kPacks][kPairs];
BF16Vec pre_w_pf[kPreSlots];
"""+_SB79+"""
float branch_sum = 0.0f;
float residual_sum = 0.0f;
float cross_sum = 0.0f;
float scaled_branch_sum = 0.0f;
fp32x2_t gate_a = {1.0f, 1.0f};
fp32x2_t gate_b = {1.0f, 1.0f};
if constexpr (kGate) {
if (!channel_wise) {
gate_a.x = gate_a.y = *alpha_ptr;
gate_b.x = gate_b.y = *beta_ptr;
}
}
F32Vec mg159_stream_pf[kPacks][kFParts];
F32Vec mg159_alpha_pf[kPreSlots][kFParts], mg159_beta_pf[kPreSlots][kFParts];
BF16Vec mg159_post_pf[kPostWeight ? kPacks : 1];
"""+_SX328))+_SX59+'if constexpr (kPostWeight) mg159_post_pf[pack].load(post_weight, index);\n'+_SY330+_SP161+(_SP506+('\nif constexpr (kGate) {\nif (channel_wise) {\n'+_SY331+_SX345+'}\n}\n}\n}\n'+_SB83+'\n'))+_SX59+_SB189+_SY178+_SX332+_SB198+'#pragma unroll\n'+_SX98+_SP178+_SB337+'value = round_bf16(value);\n'+_SB210+_SY98+(('moment_value.x *= weight.x;\nmoment_value.y *= weight.y;\n}\nconst auto stream_value = stream_values'+_SY179+_SY355+"""const fp32x2_t residual = {
alpha_value.x * stream_value.x,
alpha_value.y * stream_value.y,
};
const fp32x2_t scaled_branch = {
beta_value.x * moment_value.x,
beta_value.y * moment_value.y,
};
values[pack][pair] = value;
"""+_SB182+_SB187+'branch_sum = fmaf(value.x, value.x, branch_sum);\nbranch_sum = fmaf(value.y, value.y, branch_sum);\n'+_SB178+_SP179+"""cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
}
}
""")+_SP155+'\nptx::cluster_wait();\n'+_SP475+('\nconst float post_rstd = math::rsqrt(branch_sum * kInvHidden + params.post_eps);\nconst float pre_sum = fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);\n'+_SP326))+_SX59+_SX334+'if constexpr (kPrefetchWeights)\nweight_v = pre_w_pf[pack];\nelse\n'+_SP358+_SX98+_SP338+_SY98+('normed.x *= weight.x;\nnormed.y *= weight.y;\n}\n'+_SY97+(_SB324+_SY324+'const fp32x2_t updated = {\nfmaf(beta_value.x, normed.x, residual.x),\nfmaf(beta_value.y, normed.y, residual.y),\n};\n'+_SX110+_SP324))+_SP161+((_SB331+_SP327+"""}
}
}
}
void mg157_boundary_run(torch::Tensor branch,torch::Tensor stream,
torch::Tensor out,torch::Tensor new_stream,torch::Tensor router,
torch::Tensor pre""")+_SX437+(('int C,int pdl) {\n'+_SB176+_SX177+_SY26+_SP25+'BFloat16 && stream.'+_SY5+_SB86+'\nTORCH_CHECK(pre'+_SP25+'BFloat16,"MG157 norm type");\nTORCH_CHECK(alpha.'+_SY5+'32 && beta.'+_SY5+'32,"MG157 gate types");\nsglang::NormResidualParams p{};\np.branch=branch.data_ptr();p.stream=stream.data_ptr();p.output=out.data_ptr();\np.new_stream=new_stream.data_ptr();p.router_out=router.data_ptr();\n')+_SP510+'\np.alpha=alpha.data_ptr();p.beta=beta.data_ptr();\np.post_eps=float(post_eps);p.pre_eps=float(pre_eps);p.num_rows=int(branch.size(0));\np.gate_channel_wise=alpha.numel()==8192;p.has_pre_weight=true;p.pre_norm_bf16=false;\ncudaLaunchConfig_t cfg{};cfg.stream=')+_SY4+';\n'+_SP10+'s[2]{};\nattrs[0].id='+_SP6+r"""
attrs[0"""+_SP8+((('=1;\ncfg.attrs=attrs;cfg.numAttrs=pdl?1:0;\nauto launch=[&]<bool PDL>() {\n'+_SP325+_SX9+'fg,\n'+_SB330+'\nreturn;\n}\n#endif\n'+_SX330+'cfg.gridDim=dim3(p.num_rows);')+_SB58+('\n'+_SX9+'fg,\n'+_SY353+',p));\n};\nif(pdl)'+_SP65+'true>();else '+_SP65+'false>();\n'))+_SY20))
DL_CPP_SRC+=(('void mg157_boundary_run('+_SX41+','+_SX41+',\ntorch::Tensor,')+_SX522)
EXT_FUNCTIONS.append("mg157_boundary_run")
def _t8_scale_pairs():
 global TM_CUDA_SRC,T20_CUDA_SRC;helpers='\n// (moe_lead v06) scale pairs: lane t of a 4-lane row group builds the pairs of k steps 2t, 2t+1 from its scale word;\n// the warp shares them through 256 B of shared memory (row group g at g * 32, step j at + 4 j).\n'+_SY0+r"""pairs_expand(uint32_t scr, uint32_t w, int lane) {
const uint32_t pe = prmt(w, 0u, 0x4140u) * 16u + SCALE_BASE2, po = prmt(w, 0u, 0x4342u) * 16u + SCALE_BASE2;
__syncwarp();   // every lane has read the previous pairs
asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(scr + (lane >> 2) * 32 + (lane & 3) * 8), "r"(pe), "r"(po) : "memory");
__syncwarp();
}
"""+_SY7+'pair_at(uint32_t scr, int lane, int j) {\nuint32_t v;\n'+_SX165+'\\n" : "=r"(v) : "r"(scr + (lane >> 2) * 32 + j * 4) : "memory")'+_SB35+'frag_step_p(const uint4& c0, const uint4& c1, uint32_t sp, int j, uint32_t* a) {\n'+_SP495+'}\n'+_SY7+_SY290+_SB10+_SY278+'return r;\n}\n';edits=[(_SY167,(_SY167+(_SP87+' uint32_t pscr[8 * 64];\n')),1),('uint4 code0[4], code1[4], scales[4];\n','uint4 code0[4], code1[4];\nuint32_t scales[4];\nconst uint32_t pbase = smem_u32(pscr + warp * 64);\n',1),('scales[h] = tiny_ldg4(ph + o.scale + (h % 2) * 1024);',_SX494,1),(_SX506,_SY494,1),('uint32_t bq[4];\n'+_SX0+'k = 0; k < 8; ++k) {','uint32_t bq[4];\npairs_expand(pbase, scales[h], lane);\n'+_SX0+'k = 0; k < 8; ++k) {',1),('frag_step(code0[h], code1[h], scales[h], k, a);','frag_step_p(code0[h], code1[h], pair_at(pbase, lane, k), k, a);',1)]
 def transform(src,sf6):
  assert src.count("struct LaneOff {")==1;active_helpers=helpers
  if sf6:
   active_helpers=active_helpers.replace("prmt(w, 0u, 0x4140u) * 16u + SCALE_BASE2","s9_pair(w)");active_helpers=active_helpers.replace("prmt(w, 0u, 0x4342u) * 16u + SCALE_BASE2","s9_pair(w >> 6)")
  src=src.replace("struct LaneOff {",active_helpers+"struct LaneOff {",1);start=src.index(_SY0+'tiny_phase8_body(');stop=src.index(_SY166,start);body=src[start:stop]
  for old,new,count in edits:
   assert body.count(old)==count,(old[:70],body.count(old));body=body.replace(old,new)
  return src[:start]+body+src[stop:]
 TM_CUDA_SRC=transform(TM_CUDA_SRC,False);T20_CUDA_SRC=transform(T20_CUDA_SRC,True)
_t8_scale_pairs()
del _t8_scale_pairs
def _dl_v156_rep(t,old,new):
 assert t.count(old)==1,old[:80];return t.replace(old,new,1)
S9_CUDA_SRC=_dl_v156_rep(S9_CUDA_SRC,_SP153+_SB291+'#if MOE_S2\nelse if (NT == 3) '+_SX56+'#else\n'+_SP236+'#endif\n'+_SB303+'#elif MOE_S2\nelse '+_SX56+_SB293+'#if MOE_S2 && !MOE_WIDE',_SP153+_SB446+'else if (NT == 4) run_range<4>(cn'+_SP33+'\n'+_SP447+'else run_range<4>(cn'+_SP33+'\n#endif\n};\n'+_SY475+'#pragma unroll 1\n'+_SB264+'\n#if MOE_S2 && !MOE_WIDE')
def _s9pre(src):
 def one(s,old,new,n=1):
  assert s.count(old)==n,(old[:90],s.count(old));return s.replace(old,new)
 src=one(src,_SX470+_SB281,(('const int pre_k = ('+_SB64+'(args.mode_hi & 4096)) ? ((args.mode_hi >> 24) & 7) : 0;   // decode_end: pre-wait first-ring weights\nif ('+_SB64+'(args.mode_hi & 4096) && !(pre_k && warp == NWARP)) DL_PDL_ENTRY();\n')+_SB281));src=one(src,_SY260+_SX272+'Slot wsl{};\n',(_SY260+_SX272+'Slot wsl{};\nint pre_n = 0;   // decode_end: items of the first range whose weights went out before the PDL wait\n#if MOE_TMA\nif (pre_k) {\nconst int rp = '+_SX13+""" nxt, 0);
if (rp < S.nranges) {
const int cp = range_first_code(S, rp);
const ItemId dp = decode_code(S, cp);
wsl = decode_slot(S, dp.slot); w_slot = dp.slot;
const uint8_t* wsp"""+_SX358+'dp.phase ? ITEMS_A : 0) + (size_t)dp.rt * KCH + dp.kc) * ITEM_BYTES;\n'+_SX180+'if (lane == 0) {\nfor (int i = 0; i < pre_n; ++i) {\nstage_code[i] = cp + i;\n'+_SY184+'i, '+_SX515+'if (!skip_w)'+_SB143+"""smem_u32(smem + i * STAGE) + sub * (STAGE / PAIR), wsp + (size_t)(i * PAIR + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * i, pol);
}
}
__syncwarp();
}
DL_PDL_ENTRY();
}
#else
if (pre_k) DL_PDL_ENTRY();
#endif
"""));src=one(src,_SB57+_SB288,(_SB57+'if (lane == 0 && pre_n == 0) {\nstage_code[s] = code0 + i0;\n'));src=one(src,_SP453,"const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0) || i < pre_n;\n");src=one(src,_SB507,('if (lane == 0'+_SP183+' && i >= pre_n) {\n'));src=one(src,_SB274,(_SB274+'pre_n = 0;\n'));return src
def _q9e16(src):
 def one(s,old,new,n=1):
  assert s.count(old)==n,(old[:90],s.count(old));return s.replace(old,new)
 src=one(src,_SP73,_SP73+'__shared__ int e16_ids_s[128];   // decode_end E16: the polled routing ids\n');src=one(src,_SB94+_SP260,((_SX352+""" && R <= 128;   // decode_end E16: ids polled before the PDL wait
if (e16) {
if (warp * 32 < R) {
const bool act = tid < R;
int v = -1;
long long t0;
""")+_SB27+'" : "=l"(t0));\nwhile (true) {\nif (act) '+_SP21+'\\n" : "=r"(v) : "l"(args.topk_ids + tid) : "memory");\nif ('+_SY122+' act && v < 0) == 0u) break;   // warp-uniform poll (no lane-subset spin)\nlong long t1;\n'+_SB27+"""" : "=l"(t1));
if (t1 - t0 > 200000LL) __trap();   // spin bound: the sentinel was never replaced by an id
__nanosleep(32);
}
if (act) e16_ids_s[tid] = v;
if (act && blockIdx.x == 0 && args.xn != nullptr) reinterpret_cast<int*>(args.xn)[tid] = v;"""+_SY313+_SB6+'}\n'+_SB94+'const uint8_t l = local_of((e16 ? e16_ids_s[r] : __ldg(args.topk_ids + r)) ^ alter, start);\n'));src=one(src,_SP94+_SB93,(_SP94+_SB93+_SB501+'   // decode_end E16: sentinel for the next call\n'));return src
_COMP_C1_KERNEL=(((('template <int ROWS, int MT, int NT = 256>\n'+_SB9+'NT, 8) router_f32_sm('+_SY84+'x, '+_SY84+'W,\nfloat* __restrict__ out, int M, int N, int K, int tail, int* __restrict__ sent) {\nconstexpr int NW = NT / 32;\n')+_SX32+(('float4 comp_wsm[]'+_SB130+'[ROWS * MT];\n'+_SY34+'unsigned long long comp_bar;\n')+_SX514+(_SX217+';\nconst int')))+_SB90+'const int K4 = K / 4;\nconst unsigned bar = (unsigned)__cvta_generic_to_shared(&comp_bar);\nif (tid == 0) {\n'+_SX11+' 1;'+_SY83+_SP17+r"""" ::: "memory");
"""+_SY13+' [%0], %1;" :: "r"(bar), "r"(ROWS * K * 4) : "memory")'+_SX35+_SP240+(('(unsigned)__cvta_generic_to_shared(comp_wsm + (size_t)r * K4)), "l"(W + (size_t)(r0 + r) * K), "r"(K * 4), "r"(bar) : "memory");\n'+_SB6+(_SB345+') {\n'))+_SX134+'}\nfloat acc[ROWS][MT]')+_SX35+(_SX385+('(void)early;\n'+_SP58+'\\n CW_%=:'))+_SY142+(('0], 0;\\n @!p bra CW_%=;\\n}'+_SY83)+_SY415+'#pragma unroll 4\nfor (int k = tid; k < K4; k += NT) {\nfloat4 w[ROWS]')+_SX35+' w[r] = comp_wsm[(size_t)r * K4 + k];\n'+_SY385+'const float4 xv = __ldcg(X4 + (size_t)t * K4 + k)'+_SX35+(' {\nacc[r][t] = fmaf(w[r].x, xv.x'+_SX33+'[r].y, xv.y'+_SX33+'[r].z, xv.z'+_SX33+'[r].w, xv.w, acc[r][t]);'))+_SB599+('float v = acc[r][t];'+_SY35+(('v += '+_SY25+' v, o);\n')+_SY369+'const int r = tid / MT, t = tid % MT;\nif (t < M')+_SP247+"""w8 = 0; w8 < NW; ++w8) s += red[w8][tid];
out[(size_t)t * N + r0 + r] = s;
}
}
}
"""))
def _comp_c1_srcs(srcs):
 out=dict(srcs)
 def one(s,old,new):
  assert s.count(old)==1,("comp C1 anchor",old[:80],s.count(old));return s.replace(old,new)
 g=out["dl_glue.cu"];anchor=_SY507;g=one(g,anchor,_COMP_C1_KERNEL+anchor);g=one(g,_SB503,(('if (M <= 1) {   // comp C1: weights staged in smem before the PDL wait (bit-identical sums)\nauto k1 = dlglue::router_f32_sm<2, 1>;\nstatic bool comp_c1_attr = false;\nif (!comp_c1_attr) { '+_SB2+'k1, ')+_SY1+(' 2 * K * 4)); comp_c1_attr = true; }\ncfg.dynamicSmemBytes = 2 * K * 4;\nlaunch(k1'+_SX124+'0;\n}')));out["dl_glue.cu"]=g;b=out["bfm_small.cu"];i=b.index("namespace bfm_core_4 {");j=b.index('extern "C" int bfm_run_4(',i);seg=one(b[i:j],_SP5+'WARPS*32,2'+_SB216,_SP501);out["bfm_small.cu"]=b[:i]+seg+b[j:];return _t8_srcs(out)
HELPER_OLD=_SY284+'if (code >= 0) {\n'+_SX0+'sub = 0; sub < PAIR; ++sub'
HELPER_NEW=_SY284+_SP350+"""
static_assert(PAIR == 1 && !MF_DUP, "helperx ILP helper");
const uint32_t src = smem0 + s * STAGE + ITEM_CODE_BYTES;
const uint32_t dst = sc0 + s * SC_ITEM_BYTES;
uint4 hb[4];
"""+_SX0+'q = 0; q < 4; ++q) hb[q] = lds128_a(src + (q * 32 + lane) * 16);\n'+_SB53+_SX159+'uint32_t o[8];\n'+_SX0+'j = 0; j < 8; ++j) o[j] = s9_pair(word_of(hb[q],j>>1) >> ((j&1)*6));'+_SP56+_SY458+_SP56+_SY455+'}\n} else if (code >= 0 && !(hx_arm & 1)) {\n'+_SX0+'sub = 0; sub < PAIR; ++sub'
def _hx_final(src):
 assert src.count(_SX336)==1;new=HELPER_NEW.replace(_SP350,"if (code >= 0) {");new=new[:new.index("} else if (code >= 0 && !(hx_arm & 1)) {")]+"}\n";tail=_SY311;i=src.index(HELPER_OLD);assert src.count(HELPER_OLD)==1 and src.count(tail)==1 and src.index(tail)>i;return src[:i]+new+src[src.index(tail):]
def _s43b_dead_moe_stubs():
 sig=SM_CPP_SRC[SM_CPP_SRC.index("void smoe_stream("):SM_CPP_SRC.index(");",SM_CPP_SRC.index("void smoe_stream("))+1];o=["#include <algorithm>\n"]
 for a,b,st in(("smoe","s9me",1),("qmoe","q9me",0),("tmoe","t20e",0)):
  o.append(f"int64_t {a}_init(){{return {b+'_init()'if st else '0'};}}\nint64_t {a}_smem_bytes(int64_t x,int64_t y,int64_t z){{return {b}_smem_bytes(x,y,z);}}\nint64_t {a}_occupancy(int64_t x){{return {b}_occupancy(x);}}\nint64_t {a}_static_smem(){{return 1920;}}\nint64_t {a}_sm_count(){{return {b}_sm_count();}}\nint64_t {a}_smem_per_sm(){{return {b}_smem_per_sm();}}\nvoid {a}_set_l2pf(int64_t,int64_t){{}}\n"+sig.replace("smoe_stream",f"{a}_stream")+f'{{TORCH_CHECK(false,"dead_{a}");}}\n')
 o.append(('int64_t wmoe_init(){return 0;}\nint64_t w'+_SB128+""",int64_t s,int64_t R){int64_t c=n<16?n:16;return s*(36864+std::max(n*512,c*528))+std::max<int64_t>(8192,((R+15)&~15)+2048)+4*((R+7)&~7)+128;}
int64_t wmoe_occupancy(int64_t x){return(x>=0&&x+1920<=s9me_init())?1:0;}
int64_t wmoe_static_smem(){return 1920;}
int64_t wmoe_sm_count(){return 0;}
int64_t wmoe_smem_per_sm(){return 0;}
void wmoe_set_l2pf(int64_t,int64_t){}
""")+sig.replace("smoe_stream","wmoe_stream")+'{TORCH_CHECK(false,"dead_moe");}\n')
 for a in("gmoe","pmoe","w9me","w9sq"):
  o.append(f"int64_t {a}_init(){{return 0;}}\nint64_t {a}_smem_bytes(int64_t,int64_t,int64_t){{return 0;}}\nint64_t {a}_occupancy(int64_t){{return 0;}}\nint64_t {a}_static_smem(){{return 1920;}}\nint64_t {a}_sm_count(){{return 0;}}\nint64_t {a}_smem_per_sm(){{return 0;}}\nvoid {a}_set_l2pf(int64_t,int64_t){{}}\n"+sig.replace("smoe_stream",f"{a}_stream")+'{TORCH_CHECK(false,"dead_moe");}\n')
 o.append("void w9sq_set_ssq(int64_t){}\n");return "".join(o)
_S43B_TH="""#ifndef S43B_TH_G
#define S43B_TH_G
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <cmath>
namespace torch{using at::Tensor;inline constexpr auto kFloat32=at::kFloat,kFloat16=at::kHalf,kBFloat16=at::kBFloat16,kInt32=at::kInt;}
#endif
"""
_S43B_PH="#include <torch/csrc/utils/pybind.h>\n#include <pybind11/stl.h>\n"+_S43B_TH
def _s43b_slim(s):
 if "sgl_kernel" in s:return s
 return s.replace("#include <torch/extension.h>",_S43B_PH if "PYBIND11_MODULE" in s else _S43B_TH).replace("#include <torch/types.h>",_S43B_TH)
def _s43b_fast_inline(name,cpp_sources="",cuda_sources="",functions=None,extra_cflags=None,extra_cuda_cflags=None,verbose=False,with_cuda=True,**kw):
 from torch.utils.cpp_extension import load,_get_build_directory;cs="\n".join(cpp_sources)if isinstance(cpp_sources,(list,tuple))else(cpp_sources or "");cu="\n".join(cuda_sources)if isinstance(cuda_sources,(list,tuple))else(cuda_sources or "");cu=_S43B_TH+'#include <cuda.h>\n'+_SX54+_s43b_slim(cu);nm=name+"f";bd=_get_build_directory(nm,verbose);ps=[os.path.join(bd,"cuda.cu")];_write_if_changed(ps[0],cu)
 if functions or "PYBIND11_MODULE" not in cu:
  if functions:
   fns={f:f for f in functions}if isinstance(functions,(list,tuple))else functions;cp=_S43B_PH+_s43b_slim(cs)+"\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){"+"".join(f'm.def("{k}",&{v});' for k,v in fns.items())+"}\n"
  else:cp=_s43b_slim(cs)
  mp=os.path.join(bd,"main.cpp");_write_if_changed(mp,cp);ps.append(mp)
 return load(name=nm,sources=ps,extra_cflags=extra_cflags or["-O3"],extra_cuda_cflags=extra_cuda_cflags,build_directory=bd,verbose=verbose,with_cuda=with_cuda,**kw)
def _s43b_prep_c1(srcs):
 for _df in("moe_stream.cu","moe_stream_q.cu","moe_stream_gather.cu","moe_stream_wide.cu","moe_stream_tiny.cu","moe_stream_pair.cu","moe_s9_w.cu","moe_s9_ssq.cu"):srcs.pop(_df,None)
 at=srcs.pop("attention.cu");s0=at.index("static int dl_at_pdl = 0;");s1=at.index("#include <torch/extension.h>",s0);k0=at.index(_SB77+'>\n__global__ void __launch_bounds__');v0=at.index("namespace verify_m218 {");vk=at.index(_SP5+'512,1) void kernel'+_SX7+'Params p) {',v0);v6=at.index("namespace verify64_m218 {");v6k=at.index(_SP5+'512,1) void kernel'+_SX7+'Params p) {',v6);aw=at.index("namespace awtrans_m218 {");vb=at.index("#ifndef VMG_DEF");sc=at.index(_SY0+'asres_sincos');sp=at.index("using P=asmed_m218::P;",sc);o2=at.index("namespace os4_exp {",at.index("namespace asold_m218 {"));sn=at.index(_SB48,o2);xu=at.index('namespace attn_m218 {\n'+_SB0+'uint4 xu_global_vec');hc=at[:s0]+"extern int dl_at_pdl,dl_at_qp_pol,dl_at_qp_carve,dl_at_qp_trig,dl_at_pdl2,dl_cluster_policy;\n"+at[s1:k0]+"}\n";hv=at[v0:vk]+"}\n";h6=at[v6:v6k]+"}\n";hr="namespace asres_m218{"+at[sc:sp]+"}\n"+at[o2:sn];out={"mg157_boundary.cu":srcs.pop("mg157_boundary.cu"),"attention_s3.cu":hc+hv+hr+at[vb:xu],"attention_s2.cu":hc+hv+h6+at[aw:vb],"attention.cu":at[:s0]+at[s0:s1].replace("static int ","int ")+at[s1:v0]+at[xu:],"attention_s1.cu":hc+at[v0:aw]}
 for _k in("moe_tiny_s20.cu","moe_s9_q.cu","moe_s9_s.cu","dl_glue.cu","bg_small.cu","bf16_proj.cu"):
  if _k in srcs:out[_k]=srcs.pop(_k)
 out.update(srcs);return{k:_s43b_slim(v)for k,v in out.items()}
def _build():
 global _EXT;_ef=_s43b_eff_cpus();os.environ.setdefault('MAX_JOBS',str(max(2,min(16,(_ef*3)//4))))
 if _EXT is not None:
  return _EXT
 from torch.utils.cpp_extension import _get_build_directory,load;from sglang.kernels.jit.utils.compile.paths import DEFAULT_INCLUDE,KERNEL_PATH;import tvm_ffi.libinfo;norm_includes=list(DEFAULT_INCLUDE)+[str(KERNEL_PATH/"csrc")]+[tvm_ffi.libinfo.find_include_path(),tvm_ffi.libinfo.find_dlpack_include_path()];flags,cluster_ok=_arch_flags()
 if torch.cuda.get_device_capability()[0]<9:
  flags=flags+["-DMF_CANONICAL_CAP=0"]
 flags=flags+[f"-DSGL_CUDA_ARCH={100 * torch.cuda.get_device_capability()[0] + 10 * torch.cuda.get_device_capability()[1]}"];srcs={"mg157_boundary.cu":MG157_CUDA_SRC,"bf16_proj.cu":BF_CUDA_SRC,"attention.cu":AT_CUDA_SRC,"bfm_small.cu":BFM_CUDA_SRC,"bg_qkv128.cu":Q128_CUDA_SRC,"dl_ores.cu":ORES_CUDA_SRC,"attention_cx.cu":CX_CUDA_SRC,"moe_stream.cu":SM_CUDA_SRC,"moe_stream_q.cu":QM_CUDA_SRC,"moe_stream_gather.cu":GM_CUDA_SRC,"moe_stream_wide.cu":WM_CUDA_SRC.replace("__WM_PAIR__",str(int(torch.cuda.get_device_capability()[0]>=9))),"moe_stream_tiny.cu":TM_CUDA_SRC,"moe_stream_pair.cu":PM_CUDA_SRC.replace("__PM_PAIR__",str(int(torch.cuda.get_device_capability()[0]>=9))),"dl_glue.cu":DL_CUDA_SRC,"bg_small.cu":_bg_cuda_src()};srcs.update({"moe_s9_q.cu":_hx_final(_q9e16(_s9pre(Q9_CUDA_SRC))),"moe_s9_s.cu":_s9e16(S9_CUDA_SRC),"moe_s9_w.cu":W9_CUDA_SRC,"moe_s9_ssq.cu":W9SQ_CUDA_SRC});srcs["moe_tiny_s20.cu"]=T20_CUDA_SRC;srcs=_s43b_prep_c1(_comp_c1_srcs(srcs));bind=_s43b_slim(BF_CPP_SRC+T20_CPP_SRC+Q9_CPP_SRC+S9_CPP_SRC+W9_CPP_SRC+BG_CPP_SRC+AT_CPP_SRC+BFM_CPP_SRC+Q128_CPP_SRC+ORES_CPP_SRC+CX_CPP_SRC+SM_CPP_SRC+QM_CPP_SRC+GM_CPP_SRC+WM_CPP_SRC+TM_CPP_SRC+PM_CPP_SRC+DL_CPP_SRC+LT_CPP_SRC+_s43b_dead_moe_stubs()+'\n'+_SB515+"".join(f'  m.def("{f}", &{f});\n' for f in EXT_FUNCTIONS)+LT_BIND+"}\n");tag=hashlib.sha1(("".join(srcs.values())+bind+" ".join(flags)).encode()).hexdigest()[:12];name=f"okc_decode_layer_v51_{tag}";verbose=bool(os.environ.get("DL_VERBOSE_BUILD"));bdir=_get_build_directory(name,verbose);paths=[]
 for fname,text in list(srcs.items())+[("bind.cpp",bind)]:
  p=os.path.join(bdir,fname);_write_if_changed(p,text);paths.append(p)
 _EXT=load(name=name,sources=paths,extra_cflags=["-O3","-fno-gnu-unique"],extra_cuda_cflags=flags+["-Xcompiler","-fno-gnu-unique"],build_directory=bdir,verbose=verbose,with_cuda=True,extra_ldflags=["-lcublasLt"],extra_include_paths=norm_includes);props=torch.cuda.get_device_properties(torch.cuda.current_device());_DEV.update(sm90=props.major>=9,sms=props.multi_processor_count,optin=props.shared_memory_per_block_optin,cluster_ok=cluster_ok and not os.environ.get("ATTN_NO_CLUSTER"),wgmma=(props.major,props.minor)==(9,0));_DEV.update(sm_limit=int(_EXT.smoe_init()),sm_sms=int(_EXT.smoe_sm_count()),sm_per_sm=int(_EXT.smoe_smem_per_sm()),sm_static=int(_EXT.smoe_static_smem()));_EXT.gmoe_init();_DEV["gm_static"]=int(_EXT.gmoe_static_smem());_EXT.q9me_init();_EXT.s9me_init();_EXT.w9me_init();_EXT.wmoe_init();_DEV["wm_static"]=int(_EXT.wmoe_static_smem());_EXT.tmoe_init();_EXT.t20e_init();_EXT.pmoe_init();_EXT.qmoe_init();_DEV["qm_static"]=int(_EXT.qmoe_static_smem());_DEV["pm_static"]=int(_EXT.pmoe_static_smem());_DEV["tm_static"]=int(_EXT.tmoe_static_smem());_DEV["pdl_cap"]=torch.cuda.get_device_capability()[0]>=9;return _EXT
BF_WS_FLOATS=8<<20
def _bf_pack(w:torch.Tensor)->torch.Tensor:
 n,k=w.shape;v=w.reshape(n//16,2,8,k//16,2,4,2);return v.permute(0,3,2,5,4,1,6).contiguous().reshape(n//16,k//16,256)
BF_CRS_LAYERS=("qkv_gate","pooler","unpooler","o")
BF_CRS_WS_FLOATS=1024*32*64
def _bf_pack_crs(w):
 n,k=w.shape;return _bf_pack(w).reshape(n//64,4,k//64,4,32,8).permute(0,2,3,1,4,5).contiguous()
def _bf_compress_crs(tiles):
 bits=tiles.contiguous().view(torch.int16).reshape(-1,4,128,8).permute(0,2,1,3).reshape(-1,32).to(torch.int64)&65535
 if bool((((bits>>7)&255)>=251).any()):return None
 high=(bits>>8)&127;bad=((high<54)|(high>61)).any(1);v=bits.reshape(-1,4,8);low=v&255;code=(((v>>8)&127)-54)&7;sg=v>>15;shift8=torch.arange(4,device=bits.device,dtype=torch.int64)*8;l0=(low[:,:,:4]<<shift8).sum(-1);l1=(low[:,:,4:]<<shift8).sum(-1);e0=((code[:,:,:4]|(sg[:,:,:4]<<7))<<shift8).sum(-1);e1=((code[:,:,4:]|(sg[:,:,4:]<<7))<<shift8).sum(-1);encoded=e0|(((e1<<4)|(e1>>28))&0xffffffff);primary=torch.stack((l0,l1,encoded),-1).reshape(-1,1536).to(torch.int32);flags=(bad.reshape(-1,32).to(torch.int64)<<torch.arange(32,device=bits.device,dtype=torch.int64)).sum(-1);counts=bad.reshape(-1,32).sum(-1);offsets=counts.cumsum(0)-counts;directory=torch.stack((flags,offsets),-1).reshape(-1,8).to(torch.int32);fullraw=(bits[bad].to(torch.int16).view(torch.bfloat16).float()*16).bfloat16().contiguous();primary.view(-1,12)[bad]=fullraw[:,:24].contiguous().view(torch.int32);raw=fullraw[:,24:].contiguous();data=torch.cat((primary,directory),1).contiguous();return dict(data=data,raw=raw,exceptions=torch.empty(0,dtype=torch.int32,device=bits.device),shape=tiles.shape,bytes=data.numel()*4+raw.numel()*2,gauge=4)
def _bf_crs(x,layer,m,n,k,st):
 pk=st.get(layer+"_crs")
 if pk is None or n%64 or k%256 or x.stride(-1)!=1 or x.stride(0)%8 or m>32 or n!=st[layer].shape[0]:
  return None
 splits=DL_CRS_SPLITS.get(layer)or max(1,min(8,k//256,_DEV["sms"]//(n//64)));out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);pf=256 if(layer in DL_C12_PF and _DEV.get("pdl2"))else 0;t32=16<m<=32;fl=(512 if t32 and layer in("pooler","o")else 0)|(1024 if t32 and splits>1 and layer in("pooler","qkv_gate")else 0)|(2048 if pk.get("smj")else 0)
 if layer=="unpooler" and pk.get("smj"):
  fl|=(CU_UNP&3)<<12
 pfa=(_PF["g"],_PF["rs"])if layer=="pooler" else(None,None);_EXT.crs_run(pk["data"],pk["exceptions"],pk["raw"],x,out,st[layer+"_crs_ws"],st[layer+"_crs_cnt"],splits|pf|fl,*pfa)
 if pfa[1]is not None:
  _PF["ran"]=True
 return out
def _gvs_pack(w:torch.Tensor)->torch.Tensor:
 N,K=w.shape;RT,KB=N//16,K//64;lane=torch.arange(32,device=w.device)[:,None];idx=torch.arange(32,device=w.device)[None,:];g,t=lane//4,lane%4;j,r,e=idx//8,(idx%8)//2,idx%2;row=(g+8*(r&1)).expand(32,32);kk=(16*t+4*j+e+2*(r>>1)).expand(32,32);vals=w.contiguous().view(RT,16,KB,64).permute(0,2,1,3)[:,:,row,kk];vals=vals.reshape(RT,KB,32,4,8).permute(0,1,3,2,4).contiguous();return vals.view(torch.uint8).view(-1)
def _ores_pack(w:torch.Tensor)->torch.Tensor:
 N,K=w.shape;dev=w.device;ks=torch.arange(64,device=dev).view(64,1,1,1);lane=torch.arange(32,device=dev).view(1,32,1,1);q=torch.arange(4,device=dev).view(1,1,4,1);e=torch.arange(2,device=dev).view(1,1,1,2);rows=(lane//4+8*(q&1)).expand(64,32,4,2);cols=(32*(ks//2)+8*(lane%4)+4*(ks%2)+2*(q>>1)+e).expand(64,32,4,2);return w.contiguous().view(N//16,16,K)[:,rows,cols].contiguous().view(-1)
def _bf_prepare(weights,device)->dict:
 st={}
 for name in("qkv_gate","o","pooler","unpooler"):
  w=weights[name].contiguous();st[name]=w
 for name in BF_CRS_LAYERS:
  tiles=_bf_pack_crs(st[name]);pk=_bf_compress_crs(tiles)
  if pk is None or pk["bytes"]>=st[name].numel()*2:
   continue
  dec=torch.empty(pk["shape"],dtype=torch.bfloat16,device=device);_EXT.crs_decode(pk["data"],pk["exceptions"],pk["raw"],dec)
  if not torch.equal(dec.view(torch.int16),(tiles.float()*16).bfloat16().view(torch.int16)):
   raise RuntimeError("compressed bank: device decoder mismatch: "+name)
  if not _DEV.get("wgmma"):
   continue
  if name=="unpooler":
   n_,k_=st[name].shape;pk=dict(pk,data=pk["data"].reshape(n_//64,k_//256,4,-1).permute(1,0,2,3).reshape(pk["data"].shape).contiguous(),smj=True)
  st[name+"_crs"]=pk;st[name+"_crs_ws"]=torch.empty(BF_CRS_WS_FLOATS,dtype=torch.float32,device=device);st[name+"_crs_cnt"]=torch.zeros(256,dtype=torch.int32,device=device)
 r32=weights["router"].contiguous();rhi=r32.to(torch.bfloat16);rlo=(r32-rhi.float()).to(torch.bfloat16);st["poolrouter_w"]=torch.cat([st["pooler"],rhi,rlo],0).contiguous()
 if st["unpooler"].shape[0]>=UNPOOL_SLICE and st["unpooler"].shape[1]%64==0:
  st["gvs_slice"]=_gvs_pack(st["unpooler"][:UNPOOL_SLICE])
 r=weights["router"].contiguous();hi=r.to(torch.bfloat16);lo=(r-hi.float()).to(torch.bfloat16);st["router_hi"],st["router_lo"]=hi,lo
 if st["o"].shape[1]==1024 and st["o"].shape[0]%16==0:
  st["ores"]=_ores_pack(st["o"])
 st["bg"]=_bg_prepare(weights,st,device);st.setdefault("poolrouter_w",None);_lt_prepare(st,device)
 for suffix in("","_side"):
  st["ws"+suffix]=torch.empty(BF_WS_FLOATS,dtype=torch.float32,device=device)
 return st
def _bf_cublas(x,layer,n,st):
 if layer in LT_SHAPES and n==LT_SHAPES[layer][0]:
  res=lt_proj(x,layer,st)
  if res is not None:
   return res
 if layer=="router":
  acc=torch.mm(x,st["router_hi"].t(),out_dtype=torch.float32);acc+=torch.mm(x,st["router_lo"].t(),out_dtype=torch.float32);return acc
 return torch.nn.functional.linear(x,st[layer][:n])
BF_IMPL_TRITON,BF_IMPL_CUBLAS=1,2
BF_IMPL={("router",0):1,("qkv_gate",8):1,("qkv_gate",16):1,("qkv_gate",32):1,("o",8):1,("o",16):1,("o",32):1,}
def bf_proj(x:torch.Tensor,layer:str,st,n:int=None,side:bool=False,out:torch.Tensor=None,ores_t1=False):
 m,k=x.shape
 if n is None:
  n=st[layer].shape[0]if layer!="router" else st["router_hi"].shape[0]
 cls=8 if m<=8 else 16 if m<=16 else 32 if m<=32 else 0;name="unpooler_slice" if(layer=="unpooler" and n==1024 and m<=8)else layer
 if x.stride(-1)!=1 or x.stride(0)%8!=0 or x.data_ptr()%16!=0:
  x=x.contiguous()
 ws=st["ws_side"]if side else st["ws"];impl=BF_IMPL.get((name,cls),BF_IMPL_CUBLAS)
 if(out is None and layer=="qkv_gate" and m==128 and n==2304 and k==8192 and _DEV.get("sm90")and x.is_contiguous()and st[layer].is_contiguous()):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);_EXT.qkv128_run(x,st[layer],y,DL_Q128T);return y
 if(out is None and layer=="o" and(DL_ORES_MIN_T<=m<=32 or(ores_t1 and m==1))and st.get("ores")is not None and _DEV.get("sm90")and x.is_contiguous()and k==1024 and n==st["o"].shape[0]):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);_EXT.ores_run(st["ores"],x,y);return y
 if out is None and layer=="router" and st.get("bg"):
  res=_bg_router(x,m,st["bg"])
  if res is not None:
   return res
 if out is None and m<=DL_BG_MAX_T and st.get("bg")and layer in("qkv_gate","o","pooler"):
  res=_bg_run(x,layer,m,st["bg"])
  if res is not None:
   return res
 if out is None and((layer=="pooler" and m<=32)or(layer=="unpooler" and 8<m<=32)or(layer=="qkv_gate" and m<=32 and DL_QKV=="crs")or(layer=="o" and 16<m<=32)):
  res=_bf_crs(x,layer,m,n,k,st)
  if res is not None:
   return res
 res=_bf_cublas(x,layer,n,st)
 if out is not None:
  out[:,:n].copy_(res)
  if out.shape[1]>n:
   out[:,n:].zero_()
  return out
 return res
AT_HEAD_DIM=64
AT_WS_FLOATS=64*16*16*66
AT_V64_WS_FLOATS=160*128*68
def _at_pow2_floor(x:int)->int:
 x=max(int(x),1);return 1<<(x.bit_length()-1)
def _at_max_active_clusters(L:int,C:int)->int:
 key=("at_occ",L>1,C)
 if key not in _DEV:
  try:
   _DEV[key]=int(_EXT.attn_max_active_clusters(8 if L>1 else 1,C))
  except Exception:
   _DEV[key]=-2
 return _DEV[key]
def _at_splits(units:int,window:int,cluster:bool,L:int)->tuple[int,int]:
 verify=L>1
 if cluster and(verify or units<=8):
  best=None
  for C in((16,8,4,2)if window else(8,4,2)):
   occ=_at_max_active_clusters(L,C)
   if occ<=0:
    continue
   G=1 if window else min(16,_at_pow2_floor(min(128//(units*C),occ//units)))if 128//(units*C)>=1 else 0
   if G<1 or units*G>occ or C*G*units>128:
    continue
   key=(C*G,C)
   if best is None or key>best[0]:
    best=(key,C,G)
  if best is not None:
   return best[1],best[2]
 max_ctas=128 if verify else 256;return 1,max(1,min(16,_at_pow2_floor(max_ctas//units)))
def _at_prepare(device)->dict:
 inv=1.0/(ROPE_THETA**(torch.arange(0,AT_HEAD_DIM,2,device=device).float()/AT_HEAD_DIM));st={"ws":torch.empty(AT_WS_FLOATS,dtype=torch.float32,device=device),"ctr":torch.zeros(1024,dtype=torch.int32,device=device),"tl":torch.empty(0,dtype=torch.int64,device=device),"inv_freq":inv.cpu().contiguous(),"ones32":torch.ones(32),"v64_ws":torch.empty(AT_V64_WS_FLOATS,dtype=torch.float32,device=device),"v64_ctr":torch.zeros(2*1024,dtype=torch.int32,device=device)};st["cluster_cap"]={};st["kb_g"]=0
 if _DEV["wgmma"]:
  try:
   st["kb_g"]=int(_EXT.verifykb_ok(torch.cuda.current_device()))
  except Exception:
   st["kb_g"]=0
 if st["kb_g"]:
  st["kb_ws"]=torch.empty((st["kb_g"]+33)*128*36,dtype=torch.float32,device=device);st["kb_ctr"]=torch.zeros(2,dtype=torch.int32,device=device)
 st["snode2_ok"]={}
 if _DEV["wgmma"]:
  for c in(8,4):
   try:
    st["snode2_ok"][c]=int(_EXT.snode2_active_ctas(c))>=2
   except Exception:
    st["snode2_ok"][c]=False
 if _DEV["cluster_ok"]:
  for C in(16,8,4,2):
   _at_max_active_clusters(1,C)
 if _DEV["wgmma"]:
  for kind,fn,cs in(("resident",_EXT.resident_capacity,(16,)),("producer",_EXT.producer_capacity,(8,16)),("legacy",_EXT.legacy_medium_capacity,(4,2)),("old_medium",_EXT.old_medium_capacity,(8,4))):
   for c in cs:
    try:
     st["cluster_cap"][(kind,c)]=int(fn(c))
    except Exception:
     st["cluster_cap"][(kind,c)]=0
 return st
_AT_MERGE=None
def _at_merge_kernels():
 global _AT_MERGE
 if _AT_MERGE is not None:
  return _AT_MERGE
 import triton as tr;import triton.language as tl
 @tr.jit
 def _verify_merge(QKV,Part,VS,Out,HQ:tl.constexpr,HK:tl.constexpr,STR:tl.constexpr,SPL:tl.constexpr,
  SB:tl.constexpr):
  u=tl.program_id(0);rg=tl.program_id(1);b=u//(HK//2);pair=u%(HK//2)
  s=tl.arange(0,SB);r=rg*4+tl.arange(0,4);d=tl.arange(0,64)
  base=((u*SPL+s[:,None])*128+r[None,:])*68
  m=tl.load(Part+base,s[:,None]<SPL,float('-inf'));den=tl.load(Part+base+1,s[:,None]<SPL,0.)
  o=tl.load(Part+base[:,:,None]+4+d[None,None,:],s[:,None,None]<SPL,0.)
  j=(r%64)//8;h=pair*16+(r//64)*8+r%8
  gate=tl.load(QKV+(b*8+j[:,None])*STR+(HQ+2*HK)*64+h[:,None]*64+d[None,:]).to(tl.float32)
  mx=tl.max(m,0);p=tl.exp2(m-mx[None,:]);ds=tl.sum(den*p,0)
  o=tl.sum(o*p[:,:,None],0)*(tl.load(VS)/ds)[:,None]
  norm=tl.rsqrt(tl.sum(o*o,1)/64+1.e-5)
  o=o*norm[:,None]/(1+tl.exp(-gate))
  tl.store(Out+((b*8+j[:,None])*HQ+h[:,None])*64+d[None,:],o.to(tl.bfloat16))
 @tr.jit
 def _verify_merge_rp(QKV,Part,PartB,VS,Out,HQ:tl.constexpr,HK:tl.constexpr,STR:tl.constexpr,SPL:tl.constexpr,
  SB:tl.constexpr,RP:tl.constexpr,USE_GDC:tl.constexpr):
  if USE_GDC:
   tl.extra.cuda.gdc_launch_dependents()
  u=tl.program_id(0);rg=tl.program_id(1);b=u//(HK//2);pair=u%(HK//2)
  s=tl.arange(0,SB);r=rg*RP+tl.arange(0,RP);d=tl.arange(0,64)
  base=((u*SPL+s[:,None])*128+r[None,:])*36
  j=(r%64)//8;h=pair*16+(r//64)*8+r%8
  gate=tl.load(QKV+(b*8+j[:,None])*STR+(HQ+2*HK)*64+h[:,None]*64+d[None,:]).to(tl.float32)
  if USE_GDC:
   tl.extra.cuda.gdc_wait()
  m=tl.load(Part+base,s[:,None]<SPL,float('-inf'));den=tl.load(Part+base+1,s[:,None]<SPL,0.)
  o=tl.load(PartB+base[:,:,None]*2+8+d[None,None,:],s[:,None,None]<SPL,0.).to(tl.float32)
  mx=tl.max(m,0);p=tl.exp2(m-mx[None,:]);ds=tl.sum(den*p,0)
  o=tl.sum(o*p[:,:,None],0)*(tl.load(VS)/ds)[:,None]
  norm=tl.rsqrt(tl.sum(o*o,1)/64+1.e-5)
  o=o*norm[:,None]/(1+tl.exp(-gate))
  tl.store(Out+((b*8+j[:,None])*HQ+h[:,None])*64+d[None,:],o.to(tl.bfloat16))
 @tr.jit
 def _verify_merge16(QKV,Part,Part16,VS,Out,HQ:tl.constexpr,HK:tl.constexpr,STR:tl.constexpr,
  SPL:tl.constexpr,SB:tl.constexpr,USE_GDC:tl.constexpr,RP:tl.constexpr=4):
  u=tl.program_id(0);rg=tl.program_id(1);b=u//(HK//2);pair=u%(HK//2)
  s=tl.arange(0,SB);r=rg*RP+tl.arange(0,RP);d=tl.arange(0,64)
  base=((u*SPL+s[:,None])*128+r[None,:])*34
  j=(r%64)//8;h=pair*16+(r//64)*8+r%8
  gate=tl.load(QKV+(b*8+j[:,None])*STR+(HQ+2*HK)*64+h[:,None]*64+d[None,:]).to(tl.float32)
  vsc=tl.load(VS)
  if USE_GDC:
   tl.extra.cuda.gdc_wait()
  m=tl.load(Part+base,s[:,None]<SPL,float('-inf'));den=tl.load(Part+base+1,s[:,None]<SPL,0.)
  on=tl.load(Part16+base[:,:,None]*2+4+d[None,None,:],s[:,None,None]<SPL,0.).to(tl.float32)
  mx=tl.max(m,0);p=tl.exp2(m-mx[None,:])*den;ds=tl.sum(p,0)
  o=tl.sum(on*p[:,:,None],0)*(vsc/ds)[:,None]
  norm=tl.rsqrt(tl.sum(o*o,1)/64+1.e-5)
  o=o*norm[:,None]/(1+tl.exp(-gate))
  tl.store(Out+((b*8+j[:,None])*HQ+h[:,None])*64+d[None,:],o.to(tl.bfloat16))
 @tr.jit
 def _decode_merge(QKV,Part,VS,Out,L:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,STR:tl.constexpr,
  SPL:tl.constexpr,SB:tl.constexpr,RP:tl.constexpr=4,USE_GDC:tl.constexpr=False):
  if USE_GDC:
   tl.extra.cuda.gdc_launch_dependents()
  u=tl.program_id(0);rg=tl.program_id(1);b=u//(HK//2);pair=u%(HK//2)
  s=tl.arange(0,SB);r=rg*RP+tl.arange(0,RP);d=tl.arange(0,64)
  base=(u*SPL+s[:,None])*(16*L*66)
  j=(r%(8*L))//8;h=pair*16+(r//(8*L))*8+r%8
  gate=tl.load(QKV+(b*L+j[:,None])*STR+(HQ+2*HK)*64+h[:,None]*64+d[None,:]).to(tl.float32)
  vsc=tl.load(VS)
  if USE_GDC:
   tl.extra.cuda.gdc_wait()
  m=tl.load(Part+base+r[None,:],s[:,None]<SPL,float('-inf'))
  den=tl.load(Part+base+16*L+r[None,:],s[:,None]<SPL,0.)
  o=tl.load(Part+base[:,:,None]+32*L+r[None,:,None]*64+d[None,None,:],s[:,None,None]<SPL,0.)
  mx=tl.max(m,0);p=tl.exp2(m-mx[None,:]);ds=tl.sum(den*p,0)
  o=tl.sum(o*p[:,:,None],0)*(vsc/ds)[:,None]
  norm=tl.rsqrt(tl.sum(o*o,1)/64+1.e-5)
  o=o*norm[:,None]/(1+tl.exp(-gate))
  tl.store(Out+((b*L+j[:,None])*HQ+h[:,None])*64+d[None,:],o.to(tl.bfloat16))
 _AT_MERGE=(tr,_verify_merge16,_verify_merge_rp,_decode_merge);return _AT_MERGE
def _at_cluster_args(qkv,data,cfg,out,inv_freq,page_table,theta,tl):
 return(qkv,data["seq_lens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,inv_freq,tl,cfg["num_q_heads"],cfg["num_kv_heads"],cfg["page_size"],cfg["window"],float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),float(theta))
def _at_ref_fallback(qkv:torch.Tensor,data,cfg)->torch.Tensor:
 B,L,hq,hkv,d,pg=cfg["batch"],cfg["q_len"],cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"];q,k,v,g=qkv.float().split([hq*d,hkv*d,hkv*d,hq*d],dim=-1);pos=data["positions"];q=q.view(-1,hq,d);q=q*torch.rsqrt(q.pow(2).mean(-1,keepdim=True)+1e-5);k=k.view(-1,hkv,d);k=k*torch.rsqrt(k.pow(2).mean(-1,keepdim=True)+1e-5);th=cfg["rope_theta"]
 if th:
  iv=1.0/(th**(torch.arange(0,d,2,device=qkv.device,dtype=torch.float32)/d));an=pos.float()[:,None,None]*iv;cs,sn=an.cos(),an.sin();q=torch.stack([q[...,0::2]*cs-q[...,1::2]*sn,q[...,0::2]*sn+q[...,1::2]*cs],-1).flatten(-2);k=torch.stack([k[...,0::2]*cs-k[...,1::2]*sn,k[...,0::2]*sn+k[...,1::2]*cs],-1).flatten(-2)
 q=(q*cfg["qk_scale_factor"]).to(torch.bfloat16).view(B,L,hkv,hq//hkv,d).float();sl,kc,vc,ks,vs=data["cache_loc"],data["k_cache"].view(-1,hkv,d),data["v_cache"].view(-1,hkv,d),data["k_scale"],data["v_scale"];kc[sl]=(k/ks).to(torch.float8_e4m3fn);vc[sl]=(v.view(-1,hkv,d)/vs).to(torch.float8_e4m3fn);tb=data["page_table"].long();t=torch.arange(tb.shape[1]*pg,device=qkv.device);pos=pos.view(B,L);out=torch.empty((B,L,hq,d),device=qkv.device,dtype=torch.float32)
 for b in range(B):
  rw=tb[b].clamp(min=0)[t//pg]*pg+t%pg;kk,vv=kc[rw].float()*ks,vc[rw].float()*vs
  for c in range(0,L,512):
   j=slice(c,min(c+512,L));vis=t[None,:]<=pos[b,j][:,None]
   if cfg["window"]:vis&=t[None,:]>pos[b,j][:,None]-cfg["window"]
   at=(torch.einsum("lkgd,skd->lkgs",q[b,j],kk)*cfg["sm_scale"]).masked_fill(~vis[:,None,None,:],float("-inf")).softmax(-1);out[b,j]=torch.einsum("lkgs,skd->lkgd",at,vv).reshape(-1,hq,d)
 out=out*torch.rsqrt(out.pow(2).mean(-1,keepdim=True)+1e-5);return(out.reshape(B*L,hq*d)*torch.sigmoid(g)).to(torch.bfloat16)
def at_attention(qkv:torch.Tensor,data,cfg,st)->torch.Tensor:
 B,L=cfg["batch"],cfg["q_len"];hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 if not(d==AT_HEAD_DIM and hkv%2==0 and hq==8*hkv and L in(1,8)):
  if S51_HELD_OUT_GUARDS:return _at_ref_fallback(qkv,data,cfg)
  assert False
 tr,verify_merge,verify_merge_rp,decode_merge=_at_merge_kernels()
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 page_table=data["page_table"]
 if not page_table.is_contiguous():
  page_table=page_table.contiguous()
 units=B*(hkv//2);units2=B*hkv;window=cfg["window"];theta=cfg["rope_theta"]or 0.0;inv_freq=st["inv_freq"]if theta else st["ones32"];out=torch.empty((B,L,hq*d),dtype=torch.bfloat16,device=qkv.device);cap=st["cluster_cap"];sliding_clusters=bool(cap)and 0<window<=2048
 if L>1:
  if sliding_clusters and units2<=4 and units2<=cap.get(("resident",16),0):
   _EXT.resident_run(*_at_cluster_args(qkv,data,cfg,out,inv_freq,page_table,theta,st["tl"]),16);return out.view(B*L,hq*d)
  splits=min(16 if window else(128 if units<8 else 64),max(1,128//units));vbal=DL_ATTN_VBAL and not window and 8<=units<=32;need=units*(splits+int(vbal))*128*68;ws=st["v64_ws"]if st["v64_ws"].numel()>=need else torch.empty(need,dtype=torch.float32,device=qkv.device);ctr=st["v64_ctr"]if st["v64_ctr"].numel()>=2*units else torch.zeros(2*units,dtype=torch.int32,device=qkv.device)
  if not window and 8<=units<=32 and st["kb_g"]:
   _EXT.verifykb_run(qkv,data["seq_lens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,st["kb_ws"],st["kb_ctr"],inv_freq,st["tl"],hq,hkv,cfg["page_size"],float(theta),float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]));return out.view(B*L,hq*d)
  sn_c=8 if units<=16 else 4;pg=int(cfg["page_size"])
  if window and 0<window<=2048 and 5<=units<=32 and pg>=1 and not pg&(pg-1)and st["snode2_ok"].get(sn_c):
   ws=st["v64_ws"];_EXT.snode2_run(qkv,data["seq_lens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,inv_freq,hq,hkv,cfg["page_size"],window,float(theta),float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),sn_c);_EXT.rs_merge_run(qkv.view(B,L,-1),ws,data["v_scale"],out,hq,hkv,sn_c,8);return out.view(B*L,hq*d)
  run=_EXT.verify64_run if window else _EXT.verify_small_run if units<8 else _EXT.verify_run;run(qkv,data["seq_lens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,ctr,inv_freq,st["tl"],hq,hkv,cfg["page_size"],window,float(theta),float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),-splits if vbal else splits)
  if window:
   gdc=bool(_DEV["sm90"]);verify_merge[(units,32)](qkv,ws,ws.view(torch.float16),data["v_scale"],out,hq,hkv,qkv.shape[-1],splits,tr.next_power_of_2(splits),USE_GDC=gdc,num_warps=8 if splits>=64 else 4,**({"launch_pdl":True}if gdc else{}))
  elif units<8:
   if(0 if S35_ALL_OFF else int(os.environ.get("OS7_P4_V1F_MERGE","7"))&1)and L==8 and splits in(16,128)and _DEV.get("sm90"):
    _EXT.rs_merge_run(qkv.view(B,L,-1),ws,data["v_scale"],out,hq,hkv,splits,8)
   else:
    gdc=bool(_DEV["sm90"]);v1f_rp=V1F_RP if B==1 else 1;v1f_nw=V1F_NW if B==1 else 4;verify_merge_rp[(units,128//v1f_rp)](qkv,ws,ws.view(torch.bfloat16),data["v_scale"],out,hq,hkv,qkv.shape[-1],splits,tr.next_power_of_2(splits),RP=v1f_rp,USE_GDC=gdc,num_warps=v1f_nw,**({"launch_pdl":True}if gdc else{}))
  return out.view(B*L,hq*d)
 if(B in DL_ATCX and _DEV.get("sm90")and int(cfg["page_size"])==1 and 0<window<=2048 and hq==8*hkv and hkv%2==0 and 1<=units<=32 and d==64):
  _EXT.cx_run(qkv,data["cache_seqlens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,B,hq,hkv,window,float(theta),float(cfg["sm_scale"])*float(cfg["qk_scale_factor"]),16 if units<=32 else 8);return out.view(B,hq*d)
 if sliding_clusters and B not in DL_ATTN_PARSL:
  args=_at_cluster_args(qkv,data,cfg,out,inv_freq,page_table,theta,st["tl"])
  if units2<=4:
   for c in(16,8):
    if units2<=cap.get(("producer",c),0)and units2*c<=132:
     _EXT.producer_run(*args,c);return out.view(B,hq*d)
  elif units*8>=_DEV["sms"]//2:
   for c in(8,4):
    if units<=cap.get(("old_medium",c),0)and units*c<=264:
     _EXT.old_medium_run(*args,c);return out.view(B,hq*d)
  else:
   c=4 if units2<=32 else 2
   if units2<=cap.get(("legacy",c),0)and units2*c<=132:
    _EXT.legacy_medium_run(*args,c);return out.view(B,hq*d)
 parallel=(not window)or units>8
 if parallel:
  C,G=1,max(1,min(16,_at_pow2_floor(256//units)))
 else:
  C,G=_at_splits(units,window,bool(_DEV["cluster_ok"]),L)
 if not window:
  C,G=1,max(1,_at_pow2_floor(256//units))
  if units>8:
   G=max(1,384//units)
 aligned=bool(window and parallel and G in(4,8,16)and _DEV["sm90"]);use_cluster=-3 if aligned else-1 if parallel else int(_DEV["cluster_ok"]and C>1);need=int(_EXT.attn_workspace_floats(units,G,L));ws=st["ws"]if st["ws"].numel()>=need else torch.empty(need,dtype=torch.float32,device=qkv.device);ctr=st["ctr"]if st["ctr"].numel()>=2*units else torch.zeros(2*units,dtype=torch.int32,device=qkv.device);_EXT.attn_run(qkv,data["seq_lens"],data["cache_loc"],page_table,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,ctr,inv_freq,st["tl"],B,L,hq,hkv,cfg["page_size"],window,float(theta),float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),C,G,use_cluster)
 if aligned:
  _EXT.rs_merge_run(qkv,ws,data["v_scale"],out,hq,hkv,G,1)
 elif parallel and G>1:
  gdc=bool(_DEV["sm90"]);decode_merge[(units,16 if G>=64 else 4)](qkv,ws,data["v_scale"],out,1,hq,hkv,qkv.shape[-1],G,SB=tr.next_power_of_2(G),RP=1 if G>=64 else 4,USE_GDC=gdc,num_warps=8 if G>=64 else 4,**({"launch_pdl":True}if gdc else{}))
 return out.view(B*L,hq*d)
def _mo_unpack_codes(packed:torch.Tensor)->torch.Tensor:
 lo=packed&0x0F;hi=packed>>4;return torch.stack((lo,hi),dim=-1).flatten(-2)
def _mo_w13_row_perm(device)->torch.Tensor:
 idx=torch.arange(2*D_EXPERT,device=device);t,r=idx//16,idx%16;return torch.where(r<8,8*t+r,D_EXPERT+8*t+(r-8))
SM_TROWS,SM_KCI=256,128
SM_KSTEPS=SM_KCI//16
SM_ITEM_CODE_BYTES=SM_TROWS*SM_KCI//2
SM_ITEM_SCALE_BYTES=SM_TROWS*SM_KSTEPS
SM_ITEM_BYTES=SM_ITEM_CODE_BYTES+SM_ITEM_SCALE_BYTES
SM_ITEMS_A=(2*D_EXPERT//SM_TROWS)*(D_EXPERT//SM_KCI)
SM_ITEMS_B=(HIDDEN//2//SM_TROWS)*(D_EXPERT//SM_KCI)
SM_EXPERT_ITEMS=SM_ITEMS_A+SM_ITEMS_B
SM_SCALE_K,SM_SCALE_BASE=75,0x6000
SM_GS_FIX=2.0**(126-SM_SCALE_K)
SM_MAX_TOKENS=1024
SM_MAX_STAGES=8
SM_MAX_GRID=2*132+64
SM_PART_TILES=48*48
SM_MAX_SLOTS=320
SM_RT_A=2*D_EXPERT//SM_TROWS
SM_FLAG_PDL,SM_FLAG_IDS_EARLY,SM_FLAG_PRENORM=1<<16,1<<17,1<<18
_SM_PAIR_BITS=[[(15,8,7,6),(31,24,23,22)],[(19,12,11,10),(3,28,27,26)],[(9,2,1,0),(25,18,17,16)],[(13,14,5,4),(29,30,21,20)],]
_SM_PLANS={}
def _sm_encode_scales(sf:torch.Tensor,codes:torch.Tensor):
 s=sf.float();neg=(s<0).unsqueeze(-1).expand(*s.shape,16).reshape(codes.shape);codes=torch.where(neg,codes^0x8,codes);zero=(s==0).unsqueeze(-1).expand(*s.shape,16).reshape(codes.shape);codes=torch.where(zero,torch.zeros_like(codes),codes);scaled=(s.abs()*(2.0**SM_SCALE_K)).to(torch.bfloat16).view(torch.int16).to(torch.int32)&0xFFFF;b=(scaled-SM_SCALE_BASE)>>4;b=torch.where(s==0,torch.zeros_like(b),b)
 if bool(((b<0)|(b>255)|(((scaled&0xF)!=0)&(s!=0))).any())or not bool(torch.isfinite(s).all()):
  raise ValueError("block scale outside the lossless E4M3 range")
 return b.to(torch.uint8),codes
def _sm_repack_matrix(packed:torch.Tensor,sf:torch.Tensor,row_perm)->torch.Tensor:
 R,K=packed.shape[0],packed.shape[1]*2;assert R%SM_TROWS==0 and K%SM_KCI==0
 if row_perm is not None:
  packed=packed[row_perm];sf=sf[row_perm]
 codes=_mo_unpack_codes(packed);sbytes,codes=_sm_encode_scales(sf,codes);nrt,nkc=R//SM_TROWS,K//SM_KCI;c=codes.view(nrt,16,2,8,nkc,SM_KSTEPS,2,4,2).to(torch.int32);sgn,e1,e0,m=c>>3,(c>>2)&1,(c>>1)&1,c&1;words=torch.zeros((nrt,16,8,nkc,SM_KSTEPS,4),dtype=torch.int32,device=packed.device)
 for half in range(2):
  for khalf in range(2):
   pp=half+2*khalf
   for e in range(2):
    bs_,be1,be0,bm=_SM_PAIR_BITS[pp][e];sel=(slice(None),slice(None),half,slice(None),slice(None),slice(None),khalf,slice(None),e);words+=(sgn[sel]<<bs_)+(e1[sel]<<be1)+(e0[sel]<<be0)+(m[sel]<<bm)
 del c,sgn,e1,e0,m;w=words.view(nrt,16,8,nkc,2,4,4);w=w.permute(0,3,1,4,2,6,5).contiguous();code_bytes=w.view(nrt,nkc,SM_ITEM_CODE_BYTES//4).view(torch.uint8);s=sbytes.view(nrt,16,2,8,nkc,SM_KSTEPS);s=s.permute(0,4,1,3,5,2).contiguous();scale_bytes=s.view(nrt,nkc,SM_ITEM_SCALE_BYTES);items=torch.cat((code_bytes,scale_bytes),dim=-1);return items.view(nrt*nkc,SM_ITEM_BYTES)
def sm_pair(M:int,g:bool)->bool:
 return bool(DL_MOE_PAIR_MIN)and M>=DL_MOE_PAIR_MIN and not g and bool(_DEV.get("sm90"))
def _sm_plan(M:int)->tuple[int,int,int]:
 if M in _SM_PLANS:
  return _SM_PLANS[M]
 wd=M>=SM_WIDE_MIN_T;g=M>=SM_GATHER_MIN_T or wd;pr=sm_pair(M,g);pre="wmoe" if wd else "gmoe" if g else "pmoe" if pr else "qmoe" if M<=DL_S2_MAX_T else "smoe";smem_bytes,occupancy=getattr(_EXT,pre+"_smem_bytes"),getattr(_EXT,pre+"_occupancy");cap=64 if wd else 32;nmax=min(cap,((min(M,cap)+7)//8)*8)
 if not wd and DL_MOE_NMAX.get(M,0)>=8:
  nmax=min(nmax,DL_MOE_NMAX[M]//8*8)
 if pr and DL_MOE_PNMAX.get(M,0)>=8:
  nmax=min(nmax,DL_MOE_PNMAX[M]//8*8)
 R=M*TOP_K;limit,per_sm,sms=_DEV["sm_limit"],_DEV["sm_per_sm"],_DEV["sm_sms"];static=_DEV[{"wmoe":"wm_static","gmoe":"gm_static","pmoe":"pm_static","smoe":"sm_static","qmoe":"qm_static"}[pre]];best=None
 for ctas in((1,)if wd else(2,1)):
  per_cta=min(limit,per_sm//ctas-1024)-static;stages=0
  for st in range(1,SM_MAX_STAGES+1):
   if int(smem_bytes(nmax,st,R))<=per_cta:
    stages=st
  if stages<((2 if pr else 3)if ctas==2 else 1):
   continue
  occ=int(occupancy(int(smem_bytes(nmax,stages,R))))
  if occ>=ctas:
   best=(nmax,stages,ctas*sms);break
 if best is None:
  raise RuntimeError(f"streaming moe kernel does not fit (M={M})")
 assert best[2]<=SM_MAX_GRID;_SM_PLANS[M]=best;return best
def _sm_tiny_bank(bank:torch.Tensor)->torch.Tensor:
 kch=D_EXPERT//SM_KCI;out=torch.empty_like(bank)
 for e in range(bank.shape[0]):
  for lo,nrt in((0,SM_RT_A),(SM_ITEMS_A,SM_ITEMS_B//kch)):
   part=bank[e,lo:lo+nrt*kch];codes=part[:,:SM_ITEM_CODE_BYTES].reshape(nrt,2,16,16,1024).permute(0,3,1,2,4);scales=part[:,SM_ITEM_CODE_BYTES:].reshape(nrt,2,16,16,128).permute(0,3,1,2,4);out[e,lo:lo+nrt*kch,:SM_ITEM_CODE_BYTES]=codes.reshape(nrt*32,SM_ITEM_CODE_BYTES);out[e,lo:lo+nrt*kch,SM_ITEM_CODE_BYTES:]=scales.reshape(nrt*32,SM_ITEM_BYTES-SM_ITEM_CODE_BYTES)
 return out
_SM_TINY_PLANS={}
def _sm_plan_tiny(M:int):
 if M not in _SM_TINY_PLANS:
  occ=int(_EXT.tmoe_occupancy(int(_EXT.tmoe_smem_bytes(M,2,M*TOP_K))));ctas=min(3 if 4<=M<=6 else 2,occ);_SM_TINY_PLANS[M]=(M,2,ctas*_DEV["sm_sms"])if ctas>0 else None
 return _SM_TINY_PLANS[M]
def sm_tiny_ok(M:int,st)->bool:
 return(not S51_HELD_OUT_GUARDS or bool(st.get("tiny_sf6")))and st["tiny_bank"]is not None and M<=SM_TINY_MAX_T and _SM_TINY_PLANS.get(M)is not None
def _s9_pack_bank(bank):
 import numpy as np;host=bank.cpu();sf=host.reshape(-1,18432)[:,16384:]
 if not bool(((sf>=96)&(sf<=159)).all()):
  return bank,False
 for expert in host:
  c=expert[:,16384:].numpy().astype(np.uint32).reshape(-1,512,4)-np.uint32(96);words=(c[:,:,0]<<4)|(c[:,:,1]<<20)|(c[:,:,2]<<10)|(c[:,:,3]<<26);expert[:,16384:]=torch.from_numpy(words.view(np.uint8).reshape(-1,2048))
 return host.to(device=bank.device),True
def _s20_pack_bank(bank,gs13,gs2):
 import numpy as np;host=bank.cpu();sf=host.reshape(-1,18432)[:,16384:];g=torch.stack((gs13,gs2),1)
 if not bool(((sf>=96)&(sf<=159)).all()):return bank,False
 if not bool(torch.isfinite(g*16).all()and(g>0).all()and torch.equal((g*16)/16,g)):return bank,False
 out=host.clone();c=sf.numpy().astype(np.uint32).reshape(-1,512,4)-np.uint32(96);words=(c[:,:,0]<<4)|(c[:,:,1]<<20)|(c[:,:,2]<<10)|(c[:,:,3]<<26);out.reshape(-1,18432)[:,16384:]=torch.from_numpy(words.view(np.uint8).reshape(-1,2048));return out.to(bank.device),True
_SM_PAIR_BITS_MX=[[(15,8,7,6),(31,24,23,22)],[(18,11,10,9),(2,27,26,25)],[(21,14,13,12),(5,30,29,28)],[(3,1,0,4),(19,17,16,20)],]
def _kp_mx_bank(bank):
 moves=[(a,b)for pa,pb in zip(_SM_PAIR_BITS,_SM_PAIR_BITS_MX)for ea,eb in zip(pa,pb)for a,b in zip(ea,eb)];assert sorted(a for a,_ in moves)==list(range(32))and sorted(b for _,b in moves)==list(range(32));out=bank.clone()
 for e in range(bank.shape[0]):
  w=bank[e,:,:SM_ITEM_CODE_BYTES].contiguous().view(torch.int32);n=torch.zeros_like(w)
  for a,b in moves:
   n|=((w>>a)&1)<<b
  out[e,:,:SM_ITEM_CODE_BYTES]=n.view(torch.uint8)
 return out
PLACE_SQ_PIN=int(os.environ.get("PLACE_SQ_PIN")or "3584")
def _sq_pin(st):
 buf=st.get("sumsq_buf")
 if buf is None or PLACE_SQ_PIN<0:
  return st["sumsq"]
 n=SM_MAX_TOKENS*TOP_K;k=((PLACE_SQ_PIN-buf.data_ptr())%4096)//buf.element_size();return buf[k:k+n]
def _sm_prepare(weights,device)->dict:
 bank=torch.empty((LOCAL_EXPERTS,SM_EXPERT_ITEMS,SM_ITEM_BYTES),dtype=torch.uint8,device=device);perm=_mo_w13_row_perm(device)
 for e in range(LOCAL_EXPERTS):
  bank[e,:SM_ITEMS_A]=_sm_repack_matrix(weights["w13"][e],weights["w13_sf"][e],perm);bank[e,SM_ITEMS_A:]=_sm_repack_matrix(weights["w2"][e],weights["w2_sf"][e],None)
 for m in(1,2,4,8,16,32,64,128,256):
  _sm_plan(m)
 tiny=None
 for m in range(1,min(SM_TINY_MAX_T,8)+1):
  _sm_plan_tiny(m)
 if any(_SM_TINY_PLANS.get(m)for m in range(1,9)):
  tiny=_sm_tiny_bank(bank)
 bank0=bank;bank,sf6=_s9_pack_bank(bank);bank_w=_kp_mx_bank(bank)if sf6 else None;tiny_gs13=(weights["w13_gs"].float()*SM_GS_FIX).contiguous();tiny_gs2=(weights["w2_gs"].float()*SM_GS_FIX).contiguous();factor=16 if sf6 else 1;tiny_sf6=False
 if tiny is not None:
  tiny,tiny_sf6=_s20_pack_bank(tiny,tiny_gs13,tiny_gs2)
 tiny_factor=16 if tiny_sf6 else 1;sm={"bank":bank,"bank_w":bank_w,"tiny_bank":tiny,"sf6":sf6,"bank0":bank0 if(sf6 and DL_S9_OFF_T)else None,"tiny_sf6":tiny_sf6,"tiny6_gs13":(tiny_gs13*tiny_factor).contiguous(),"tiny6_gs2":(tiny_gs2*tiny_factor).contiguous(),"gs13":(tiny_gs13*factor).contiguous(),"gs2":(tiny_gs2*factor).contiguous(),"tiny_gs13":tiny_gs13,"tiny_gs2":tiny_gs2,"norm_w":weights["post_expert_norm"].to(torch.bfloat16).contiguous(),"pre_w":weights["pre_expert_norm"].to(torch.bfloat16).contiguous(),"part":torch.zeros(SM_PART_TILES*16*64*16,dtype=torch.float32,device=device),"part_cnt":torch.zeros(SM_PART_TILES*16,dtype=torch.int32,device=device),"doneA":torch.zeros(SM_MAX_SLOTS*SM_RT_A,dtype=torch.int32,device=device),"doneB":torch.zeros(SM_MAX_SLOTS,dtype=torch.int32,device=device),"sumsq_buf":torch.zeros(SM_MAX_TOKENS*TOP_K+1024,dtype=torch.float32,device=device),"ticket":torch.zeros(3+SM_MAX_SLOTS,dtype=torch.int32,device=device),"one_doneA":torch.zeros(SM_MAX_SLOTS*SM_RT_A,dtype=torch.int32,device=device),"one_doneB":torch.zeros(SM_MAX_SLOTS,dtype=torch.int32,device=device),"one_ticket":torch.zeros(3+SM_MAX_SLOTS,dtype=torch.int32,device=device)};sm["sumsq"]=_sq_pin(sm);return sm
def _sm_launch(x,ids,w,st,ls_dev,ls_int,mode,pre_w):
 M=x.shape[0];R=M*TOP_K
 if sm_tiny_ok(M,st):
  assert(mode&~(SM_MODE_TEAM_PDL|SM_MODE_ROUND|SM_MODE_FIN_TRIGGER|SM_MODE_T1_IDS_EARLY|SM_MODE_T1_RING|SM_MODE_T1_RING13|SM_MODE_T1_ONEBAR|SM_MODE_T1_ONE|SM_MODE_T1_EARLY))==0 and(pre_w is None or M==1 or 7<=M<=8);inter=torch.empty((R,D_EXPERT),dtype=torch.bfloat16,device=x.device);ybuf=torch.empty((R,D_EXPERT),dtype=torch.float32,device=x.device);out=torch.empty((M,D_EXPERT),dtype=torch.bfloat16,device=x.device);route_map=torch.empty(SM_MAX_SLOTS*SM_RT_A,dtype=torch.int32,device=x.device);tiny_sumsq=torch.empty(R,dtype=torch.float32,device=x.device);nmax,stages,grid=_SM_TINY_PLANS[M]
  if mode&SM_MODE_T1_ONE:
   if(_V1E["armed"]and(mode&SM_MODE_TEAM_PDL)and ids.data_ptr()==_V1E.get("ptr")and ids.shape[0]==1):
    mode|=SM_MODE_T1_EARLY
   (_EXT.t20e_stream if st["tiny_sf6"]else _EXT.tmoe_stream)(st["tiny_bank"],st["tiny6_gs13"],st["tiny6_gs2"],x,ids,w,ls_dev,ls_int,inter,ybuf,st["norm_w"],out,st["part"],st["part_cnt"],st["one_doneA"],st["one_doneB"],tiny_sumsq,st["one_ticket"],1,DL_T1_ONE_NS or(4 if _DEV.get("sm90")else 3),_DEV["sm_sms"],mode,pre_w,None,RMS_EPS);return out
  if _V1E["armed8"]and M==8 and(mode&SM_MODE_TEAM_PDL)and ids.data_ptr()==_V1E.get("ptr")and ids.shape[0]==8:
   mode|=SM_MODE_T1_EARLY
  if _T8T.get("arm")and M==8 and st["tiny_sf6"]:
   mode|=1<<52;_T8T.update(arm=False,go=True,keep=(inter,route_map,out,ybuf,tiny_sumsq,w,x),y=ybuf,sq=tiny_sumsq,w=w,pc=st["part_cnt"],ids=ids,ld=ls_dev.data_ptr()if ls_dev is not None else 0,li=ls_int)
  (_EXT.t20e_stream if st["tiny_sf6"]else _EXT.tmoe_stream)(st["tiny_bank"],st["tiny6_gs13"],st["tiny6_gs2"],x,ids,w,ls_dev,ls_int,inter,ybuf,st["norm_w"],out,st["part"],st["part_cnt"],route_map,st["doneB"],tiny_sumsq,st["ticket"],nmax,stages,grid,mode,pre_w,_p4_input(x),RMS_EPS);return out
 assert(mode&~(SM_MODE_TEAM_PDL|SM_MODE_ROUND))==0 and(pre_w is None or(pre_w.dtype==torch.float32 and pre_w.numel()>=M)),"v67 is embedded in its plain builds (posto_fold: pre_w = the pooler's per-token sum of squares)";wd=M>=SM_WIDE_MIN_T;g=M>=SM_GATHER_MIN_T or wd;ybuf=torch.empty((R,D_EXPERT),dtype=torch.float32,device=x.device);out=torch.empty((M,D_EXPERT),dtype=torch.bfloat16,device=x.device)
 if wd:
  inter=torch.empty((16,R,264),dtype=torch.bfloat16,device=x.device);xn=torch.empty_like(inter)
 elif g:
  kch=D_EXPERT//SM_KCI;inter=torch.empty((kch,R,136),dtype=torch.bfloat16,device=x.device);xn=torch.empty((kch,R,136),dtype=torch.bfloat16,device=x.device)
 else:
  inter=torch.empty((R,D_EXPERT),dtype=torch.bfloat16,device=x.device);xn=None
 nmax,stages,grid=_sm_plan(M);pr=sm_pair(M,g)
 if pr:
  if M in DL_MOE_PMODE:
   rg,tdiv,tk,gk=DL_MOE_PMODE[M];mode|=(rg<<8)|(tdiv<<24)|(tk<<27)|(gk<<20)
 elif M in DL_MOE_MODE:
  rg,tdiv,tk=DL_MOE_MODE[M];mode|=(rg<<8)|(tdiv<<24)|(tk<<27)
 if wd:
  mode|=(DL_MOE_WG_NT&15)<<4
 if not wd and not g:
  mode|=1<<3
 if wd:
  mode|=1<<3
 if wd:
  mode|=1<<36
 if wd or(M>16 and OS3_S9_STATIC):
  mode|=1<<2
 if wd:
  mode|=1<<20
 _pre="wmoe" if wd else "gmoe" if g else "pmoe" if pr else "qmoe" if M<=DL_S2_MAX_T else "smoe";_s9=st["sf6"]and M not in DL_S9_OFF_T;_impl=_pre[0]+"9me" if _s9 else _pre
 if _impl=="s9me" and DL_R6 and 16<M<=32 and M not in DL_MOE_PLAN and _r6_plan(M)is not None:
  nmax,stages,grid=_r6_plan(M)
 assert pre_w is None or _impl in("q9me","s9me"),"posto_fold: only the q9me build reads the sums"
 if not wd and not g and M>8 and mode&SM_MODE_TEAM_PDL and pre_w is None:
  mode|=1<<44
 if _H1N["lw0"]and _impl=="s9me":
  mode&=~(1<<44)
 e16_reset=None
 if _E16["armed"]:
  _E16["armed"]=False
  if ids.data_ptr()==_E16["ptr"]and((_impl=="q9me" and 8<M<=16)or(_impl=="s9me" and 16<M<=32 and not wd and not g))and(mode&SM_MODE_TEAM_PDL)and ids.shape[0]==M:
   mode|=(1<<44)|(1<<59);xn=torch.empty((M,ids.shape[1]),dtype=torch.int32,device=x.device);_E16["out"]=xn
  else:
   e16_reset=_E16["buf"];_E16["out"]=ids.clone()
 if not wd and not g and(mode>>59)&1 and _impl=="q9me":
  mode|=(DL_S9_PRE&7)<<56
 pa,pn=st.get("l2pf",{}).get(_pre,(0,0))
 if CU_UNP&1 and pa and _pre=="smoe" and M<=32 and "sb" in st["l2pf"]:
  pa+=st["l2pf"]["sb"]
 getattr(_EXT,_impl+"_set_l2pf")(pa,pn);getattr(_EXT,_impl+"_stream")((st["bank_w"]if _impl=="w9me" else st["bank"])if(_s9 or not st["sf6"])else st["bank0"],st["gs13"]if(_s9 or not st["sf6"])else st["tiny_gs13"],st["gs2"]if(_s9 or not st["sf6"])else st["tiny_gs2"],x,ids,w,ls_dev,ls_int,inter,ybuf,st["norm_w"],out,st["part"],st["part_cnt"],st["doneA"],st["doneB"],_sq_pin(st),st["ticket"],nmax,stages,grid,mode,pre_w,xn,RMS_EPS)
 if e16_reset is not None:
  e16_reset.fill_(-1)
 return out
SM_MODE_TEAM_PDL=1<<30
SM_MODE_FIN_TRIGGER=1<<21
SM_MODE_T1_ONE=1<<41
SM_MODE_T1_EARLY=1<<46
SM_MODE_T1_ONEBAR=1<<40
SM_MODE_T1_RING13=1<<39
SM_MODE_T1_RING=1<<38
SM_MODE_T1_IDS_EARLY=1<<37
SM_MODE_ROUND=1<<31
def _sm_ref_moe_fallback(x,ids,w,st,ls):
 rw=st["raw_w"];lut=rw["lut"]
 def deq(pk,sf,gs):
  p=pk.view(torch.uint8);v=lut[torch.stack((p&15,p>>4),-1).flatten(-2).long()];return(v.view(*v.shape[:-1],v.shape[-1]//16,16)*(sf.float()*gs.float()).unsqueeze(-1)).view_as(v).to(torch.bfloat16)
 loc=(ids-(ls.view(1,1)if isinstance(ls,torch.Tensor)else int(ls)))&255;out=torch.zeros(x.shape,dtype=torch.float32,device=x.device);nw=1.0+st["norm_w"].float()
 for e in range(32):
  g=(w.float()*(loc==e)).sum(-1);h=x@deq(rw["w13"][e],rw["w13_sf"][e],rw["w13_gs"][e]).T;it=F.silu(h[:,:D_EXPERT].float())*h[:,D_EXPERT:].float();y=((it.to(torch.bfloat16)@deq(rw["w2"][e],rw["w2_sf"][e],rw["w2_gs"][e]).T).float()*nw).to(torch.bfloat16).float();out=out+g[:,None]*(y*torch.rsqrt(y.pow(2).mean(-1,keepdim=True)+POST_NORM_EPS))
 return out.to(torch.bfloat16)
def sm_forward(x:torch.Tensor,topk_ids:torch.Tensor,topk_weights:torch.Tensor,st,local_start,fused:bool=False,tiny_prenorm:bool=False,mg25:bool=False,ids_full:bool=False,pf_rsum=None)->torch.Tensor:
 if st.get("raw_w")is not None and(not st.get("sf6")or(x.shape[0]<=8 and not st.get("tiny_sf6"))):
  return _sm_ref_moe_fallback(x.contiguous(),topk_ids,topk_weights,st,local_start)
 assert x.dtype==torch.bfloat16 and x.shape[1]==D_EXPERT;x=x.contiguous();ids=(topk_ids if topk_ids.dtype==torch.int32 else topk_ids.to(torch.int32)).contiguous();w=(topk_weights if topk_weights.dtype==torch.float32 else topk_weights.float()).contiguous()
 if isinstance(local_start,torch.Tensor):
  ls_dev,ls_int=local_start,0
 else:
  ls_dev,ls_int=None,int(local_start)
 M=x.shape[0];mode,pre_w=(0),None
 if _DEV.get("pdl_all")and sm_tiny_ok(x.shape[0],st)and x.shape[0]<=DL_PDL_TINY_MAX_T:
  mode|=SM_MODE_TEAM_PDL
 elif _DEV.get("pdl2")and not fused and not tiny_prenorm:
  mode|=SM_MODE_TEAM_PDL
 assert not tiny_prenorm,'v35: the folded tiny pre-norm (ext v18 only) is gone'
 if mg25:
  assert(M==1 or 7<=M<=8)and sm_tiny_ok(M,st);pre_w=st["pre_w"]
 if M==1 and sm_tiny_ok(M,st):
  mode|=SM_MODE_T1_ONE
 if((M==1 and DL_TAIL_EARLY)or(7<=M<=8 and DL_TAIL_EARLY8))and _DEV.get("pdl_all")and sm_tiny_ok(M,st):
  mode|=SM_MODE_FIN_TRIGGER
 if pf_rsum is not None:
  assert not fused and not mg25 and 8<M<=32;pre_w=pf_rsum
 if fused:
  pre_w=st["pre_w"];mode|=SM_FLAG_PRENORM
  if _DEV["sm90"]:
   mode|=SM_FLAG_PDL|SM_FLAG_IDS_EARLY
 if M<=SM_MAX_TOKENS:
  return _sm_launch(x,ids,w,st,ls_dev,ls_int,mode,pre_w)
 return torch.cat([_sm_launch(x[i:i+SM_MAX_TOKENS],ids[i:i+SM_MAX_TOKENS],w[i:i+SM_MAX_TOKENS],st,ls_dev,ls_int,mode,pre_w)for i in range(0,M,SM_MAX_TOKENS)],dim=0)
def _pf_eligible(T,L,state):
 if not(DL_PF and L==1 and 8<T<=32 and state.get("pf_rsum")is not None and _DEV.get("sm90")):
  return False
 if T in DL_S9_OFF_T or not state["sm"].get("sf6")or sm_pair(T,False):
  return False
 if T>=SM_GATHER_MIN_T or T>=SM_WIDE_MIN_T or not _DEV.get("pdl2"):
  return False
 bg=state["bf"].get("bg")or{}
 if T<=16:
  return T<=DL_BG_MAX_T and bg.get("pool16i")is not None and bg.get("pool16")is not None
 return state["bf"].get("pooler_crs")is not None
def dl_pre_expert_norm(p:torch.Tensor,w1:torch.Tensor,early:bool=False)->torch.Tensor:
 if P4_ON and _P4.get("active")and p is _P4["p"]and early:return p
 p=p.contiguous();out=torch.empty_like(p);_EXT.dl_rmsnorm(p,w1,out,RMS_EPS,int(_DEV["sm90"])|(2 if early else 0));return out
CM_ITEM_CODE_BYTES,CM_ITEM_SCALE_BYTES=16384,2048
def _param(w):
 return nn.Parameter(w.contiguous(),requires_grad=False)
def _norm(cls,w,size,eps,**kw):
 norm=cls(size,eps=eps,has_weight=w is not None,zero_centered_gamma=True,**kw)
 if w is not None:
  norm.weight=_param(w);norm.precompute_effective_weight()
 return norm
def _residual(w):
 gate=MuseSpark1xNormPreservingResidualConnection(HIDDEN,temperature=0.3);gate.gate=_param(w);gate.precompute_coefficients();return gate
_B2_GATE_EXT=None
def _b2_gate_build():
 global _B2_GATE_EXT
 if _B2_GATE_EXT is not None:
  return _B2_GATE_EXT
 from torch.utils.cpp_extension import load,_get_build_directory;from sglang.kernels.jit.utils.compile.paths import DEFAULT_INCLUDE,KERNEL_PATH;import tvm_ffi.libinfo;src=MG157_CUDA_SRC
 def replace(old,new):
  nonlocal src;assert src.count(old)==1,(old,src.count(old));src=src.replace(old,new,1)
 replace(_SB472,'static_assert(kClusterSize == 1 || kClusterSize == 8);');replace(_SP490,'int cluster_rank = 0;\n#ifdef ATTN_CLUSTER_OK\nif constexpr(kClusterSize>1) cluster_rank = cooperative_groups::this_cluster().block_rank();\n#endif');start=src.index('if (threadIdx.x == 0) {\nptx::mbar_init');end=src.index('fp32x2_t values[kPacks][kPairs];',start);src=src[:start]+'if constexpr(kClusterSize>1) {\n'+src[start:end]+'}\n'+src[end:];marker='ptx::cluster_wait();\n'+_SP475;replace(marker,'if constexpr(kClusterSize>1) {\n'+marker+'\n}');replace(_SP506,'');replace(_SB79,'');marker=_SP155;replace(marker,(_SB79+'\n')+marker);marker=_SB83;replace(marker,marker+('\n'+_SP0+'pack=0;pack<kPacks;++pack) {\n    const int index=cluster_rank*kNumThreads+threadIdx.x+pack*kTotalThreads;\n'+_SY2+'for(int part=0;part<kFParts;++part)\n        mg159_stream_pf[pack][part].load(stream,index*kFParts+part);\n}\n'));src=src.replace(_SB110,'b2_gate_norm').replace('mg157_','b2gate_');replace(_SY206+'alpha,torch::Tensor beta,',(_SY206+'post,torch::Tensor alpha,torch::Tensor beta,'));replace(_SP510,'p.post_weight=post.data_ptr();p.pre_weight=pre.data_ptr();');replace('sglang::b2_gate_norm'+_SX184+'>',(_SB114+'128,8'+_SY115+'>'));replace(_SY353,(_SB114+'256,1'+_SY115+'>'));replace('value.x *= weight.x;\nvalue.y *= weight.y;\nvalue = round_bf16(value);','value = cast<fp32x2_t>(__hmul2(branch_values[pair], post_weights[pair]));')
 if not S43_ALL_OFF:
  src=_s43_patch_b2gate(src)
 bind='#include <torch/csrc/utils/pybind.h>\nnamespace torch {using at::Tensor;}\n';bind+=('void b2gate_boundary_run('+_SY27+_SX522);bind+=(_SY77+'run",&b2gate_boundary_run);}\n');flags,_=_arch_flags();flags+=[f'-DSGL_CUDA_ARCH={100*torch.cuda.get_device_capability()[0]+10*torch.cuda.get_device_capability()[1]}'];includes=list(DEFAULT_INCLUDE)+[str(KERNEL_PATH/'csrc'),tvm_ffi.libinfo.find_include_path(),tvm_ffi.libinfo.find_dlpack_include_path()];name='b2gate_'+hashlib.sha1((src+bind+str(flags)).encode()).hexdigest()[:12];directory=_get_build_directory(name,False);paths=[]
 for filename,contents in[('boundary.cu',src),('bind.cpp',bind)]:
  path=os.path.join(directory,filename);_write_if_changed(path,contents);paths.append(path)
 _B2_GATE_EXT=load(name=name,sources=paths,build_directory=directory,extra_cuda_cflags=flags,extra_cflags=['-O3'],extra_include_paths=includes,with_cuda=True);return _B2_GATE_EXT
def _boundary(mod,stream:torch.Tensor,branch:torch.Tensor,want_router:bool,early:bool=False,use_own:bool=True,prefetch_gate:bool=True,pf_zero=None):
 T=branch.shape[0];_ns_dt=_s43_ns_dtype(mod,T)
 if((prefetch_gate or stream.dtype==torch.float16)and T in(1,8)and pf_zero is None and not want_router and branch.dtype==torch.bfloat16 and branch.shape[1]==HIDDEN and mod.jit_selected()and mod._post_norm.has_weight and mod._pre_norm.has_weight and mod._use_residual_gate and mod._post_norm_is_input_scale):
  mod._ensure_cached_weights(torch.bfloat16);from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_size_for_shape;cs=min(_cluster_size_for_shape(HIDDEN,T),DL_BOUNDARY_CLUSTER)if _DEV["cluster_ok"]else 1
  if cs in(1,8):
   out,new_stream=torch.empty_like(branch),torch.empty((T,HIDDEN),dtype=torch.float32,device=branch.device);cs_arg=cs|(16 if(not S43_ALL_OFF and int(os.environ.get("OS6_B1_B2_SLICE","1"))and T==1)else 0);_B2_GATE_EXT.run(branch.contiguous(),stream.contiguous(),out,new_stream,new_stream,mod._cc_pre_weight,mod._cc_post_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),cs_arg,int(_DEV.get("pdl_all",False)));return out,new_stream,None
 if(early and T in(1,8)and pf_zero is None and want_router and branch.dtype==torch.bfloat16 and branch.shape[1]==HIDDEN and mod.jit_selected()and not mod._post_norm.has_weight and mod._pre_norm.has_weight and mod._use_residual_gate and not mod._post_norm_is_input_scale):
  mod._ensure_cached_weights(torch.bfloat16);from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_size_for_shape;cs=min(_cluster_size_for_shape(HIDDEN,T),DL_BOUNDARY_CLUSTER)if _DEV["cluster_ok"]else 1
  if cs in(1,8):
   out,new_stream,router=torch.empty_like(branch),torch.empty((T,HIDDEN),dtype=_ns_dt if cs==8 else torch.float32,device=branch.device),torch.empty((T,HIDDEN),dtype=torch.float32,device=branch.device);_EXT.mg157_boundary_run(branch.contiguous(),stream.contiguous(),out,new_stream,router,mod._cc_pre_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),cs,int(_DEV.get("pdl_all",False)));return out,new_stream,router
 _force_dl=(_ns_dt==torch.float16)or(stream.dtype==torch.float16)
 if(use_own or _force_dl)and _DEV["sm90"]and branch.dtype==torch.bfloat16 and branch.shape[1]==HIDDEN and mod.jit_selected():
  from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_size_for_shape;cs=8 if(use_own and T==32)else DL_BND_BIG_C if(T>=128 and DL_BND_BIG_C)else max(1,min(_cluster_size_for_shape(HIDDEN,T),DL_BOUNDARY_CLUSTER,8))
  if cs not in(1,2,4,8):cs=1
  _bx=bool(use_own and(9<=T<=32));mod._ensure_cached_weights(torch.bfloat16);gate=mod._use_residual_gate;assert(not gate or(mod._cc_alpha.dtype==torch.float32 and mod._cc_beta.dtype==torch.float32))and(not mod._post_norm.has_weight or mod._cc_post_weight.dtype==torch.bfloat16)and(not mod._pre_norm.has_weight or mod._cc_pre_weight.dtype==torch.bfloat16),"boundary weight dtypes";branch=branch.contiguous();stream=stream.contiguous();out=torch.empty_like(branch);new_stream=torch.empty((T,HIDDEN),dtype=_ns_dt,device=branch.device);router=torch.empty((T,HIDDEN),dtype=torch.float32,device=branch.device)if want_router else None;_EXT.dl_boundary(branch,stream,out,new_stream,router,mod._cc_post_weight if mod._post_norm.has_weight else None,mod._cc_pre_weight if mod._pre_norm.has_weight else None,mod._cc_alpha if mod._use_residual_gate else None,mod._cc_beta if mod._use_residual_gate else None,float(mod._post_norm.eps),float(mod._pre_norm.eps),int(bool(mod._post_norm_is_input_scale)),cs,int(bool(early and DL_BOUNDARY_EARLY)),1|(2)|((((DL_BNDX&7)<<2)|((DL_BNDX_PF&1)<<5))if _bx else 0),pf_zero)
  if pf_zero is not None:
   _PF["zeroed"]=True
  return out,new_stream,router
 if stream.dtype!=torch.float32:stream=stream.float()
 if _DEV["sm90"]and branch.dtype==torch.bfloat16 and mod.jit_selected():
  from sglang.kernels.ops.muse_spark_v12.norm_residual import(_cluster_size_for_shape,fused_norm_residual);cs=min(_cluster_size_for_shape(HIDDEN,T),DL_BOUNDARY_CLUSTER)
  if cs>1:
   mod._ensure_cached_weights(torch.bfloat16);return fused_norm_residual(branch.contiguous(),stream.contiguous(),mod._post_norm.eps,mod._pre_norm.eps,post_norm_is_input_scale=mod._post_norm_is_input_scale,post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,alpha=mod._cc_alpha if mod._use_residual_gate else None,beta=mod._cc_beta if mod._use_residual_gate else None,want_router=want_router,cluster_size=cs)
 return mod(stream,branch,branch_dtype=torch.bfloat16,router_dtype=torch.float32 if want_router else None)
def prepare(weights:Weights):
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(max_workers=1)as pool:
  norm_build=pool.submit(_b2_gate_build);state=_prepare_parent(weights);norm_build.result();return state
def _prepare_parent(weights:Weights):
 _build();device=weights["qkv_gate"].device;state={"bf":_bf_prepare(weights,device),"at":_at_prepare(device),"pre_w1":(weights["pre_expert_norm"].float()+1.0).contiguous(),"pf_rsum":torch.zeros(32,dtype=torch.float32,device=device),"h1_y":torch.zeros((32,N_EXPERTS),dtype=torch.float32,device=device)};state["dd_router_bias"]=weights["router_bias"].float().contiguous();state["router32"]=weights["router"].contiguous()
 if isinstance(state.get("bf"),dict)and isinstance(state["bf"].get("bg"),dict):
  state["bf"]["bg"]["router32"]=state["router32"]
 pre_ffn=_norm(MuseSpark1xRMSNorm,weights["pre_ffn_norm"],HIDDEN,RMS_EPS);next_pre_attn=_norm(MuseSpark1xRMSNorm,weights["next_pre_attn_norm"],HIDDEN,RMS_EPS);post_attn=_norm(MuseSpark1xRMSNorm,None,HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=1);post_ffn=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_ffn_norm"],HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2);post_expert=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_expert_norm"],D_EXPERT,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2);state.update({"routing":FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(),route_scale=1.0,router_output_multiplier=ROUTER_MULTIPLIER,router_score_division_eps=ROUTE_EPS),"attn_boundary":FusedPostNormResidualPreNorm(post_attn,_residual(weights["attn_residual_gate"]),pre_ffn),"ffn_boundary":FusedPostNormResidualPreNorm(post_ffn,_residual(weights["ffn_residual_gate"]),next_pre_attn),"pre_expert_norm":_norm(MuseSpark1xRMSNorm,weights["pre_expert_norm"],D_EXPERT,RMS_EPS),"post_expert_w":post_expert._get_effective_weight().detach().to(torch.bfloat16),"side_stream":torch.cuda.Stream(device),"router_stream":_green_stream(DL_GREEN_SMS),"_modules":(pre_ffn,next_pre_attn,post_attn,post_ffn,post_expert),});state["v64"]=bool(_DEV["wgmma"])and DL_ATTN8=="auto";state["v1e_ids"]=torch.zeros((8,TOP_K),dtype=torch.int32,device=device);state["e16_ids"]=torch.full((16,TOP_K),-1,dtype=torch.int32,device=device);state["e32_ids"]=torch.full((32,TOP_K),-1,dtype=torch.int32,device=device);state["unpool_t1"]=torch.zeros((1,HIDDEN),dtype=torch.bfloat16,device=device);state["fused_router"]=None;state["fused_router16"]=None;state["sm"]=_sm_prepare(weights,device)
 if state["sm"]is not None:
  state["sm"]["l2pf"]=_moe_l2pf_targets(state["bf"])
 torch.cuda.synchronize(device);return state
def _moe_l2pf_targets(bf):
 frac=DL_MOE_L2PF if _DEV.get("sm90")else 0.0;tg={};c=bf.get("unpooler_crs")
 if c is not None:
  d=c["data"];nb=int(d.numel()*d.element_size()*(DL_MOE_L2PF_SMALL if _DEV.get("sm90")else 0.0))&~15;tg["smoe"]=tg["pmoe"]=tg["qmoe"]=(d.data_ptr()if nb else 0,nb)
  if nb and c.get("smj"):
   sb=d.numel()*d.element_size()//16;tg["qmoe"],tg["smoe"]=(d.data_ptr()+6*sb,nb),(d.data_ptr()+4*sb,nb);tg["sb"]=sb
 ent=bf.get("lt",{}).get(("unpooler",128))or bf.get("lt",{}).get(("unpooler",256));w=ent[1]if ent is not None else bf.get("unpooler")
 if w is not None:
  nb=int(w.numel()*w.element_size()*frac)&~15;tg["gmoe"]=tg["wmoe"]=(w.data_ptr()if nb else 0,nb)
 return tg
def _green_stream(sms:int):
 if not sms:
  return None
 try:
  from torch.cuda.green_contexts import GreenContext;ctx=GreenContext(num_sms=sms);_DEV["green_ctx"]=ctx;_DEV.setdefault("green_ctxs",[]).append(ctx);return ctx.Stream()
 except Exception as e:
  print(f"[v52] green context of {sms} SMs unavailable: {type(e).__name__}: {e}",flush=True);return None
HP3=int(os.environ.get("HP3")or "1")
def kernel_fn(data:Inputs,state):
 cfg=data["config"];L,T=cfg["q_len"],cfg["tokens"];bf=state["bf"];x=data["attn_input"];_DEV["pdl_all"]=bool(_DEV.get("pdl_cap")and DL_PDL);_T8T.clear();_T8T["arm"]=bool(DL_TAIL_T8 and T==8 and state.get("t8")is not None);_V1E["armed"]=False;_V1E["ptr"]=None;_V1E["armed8"]=False;_DEV["pdl2"]=bool(_DEV["pdl_all"]and DL_PDL2 and(DL_PDL2_MIN_T<=T<=DL_PDL2_MAX_T or T in DL_PDL2_EXTRA));_atp=int(_DEV["pdl_all"]and T<=DL_PDL_ATTN_MAX_T);_EXT.at_set_pdl(_atp);_EXT.cx_set_pdl(_atp);_EXT.bf_set_pdl2_host(int(_DEV["pdl2"]));_EXT.at_set_pdl2(int(_DEV["pdl2"]or(DL_ATP8 and _DEV["pdl_all"]and((T==8 and not cfg["window"])or T==128))));_EXT.bg_set_pdl(int(_DEV["pdl_all"]));_EXT.dl_bfm_set_pdl(int(_DEV["pdl_all"]));_EXT.dl_q128_set_pdl(int(_DEV["pdl_all"]));_EXT.dl_ores_set_pdl(int(_DEV["pdl_all"]));_EXT.bg_set_o_fixed(int(L==8 and T==8 and(HP3 or not cfg["window"])));_EXT.at_set_policy(DL_CLUSTER_POLICY);_EXT.bg_set_policy(DL_CLUSTER_POLICY);_sl=bool(cfg["window"]);_EXT.dl_qp_set(QP_C1,QP_C8,QP_V1 if(_sl and L==1)else-1,QP_V8 if(_sl and L>1)else-1,QP_P1,QP_P8);_cv16=DL_CV16 if(_sl and T==16 and L==1)else-1;_EXT.bg_set_qkv16_carve(_cv16);_cvx=_cv16 if _cv16>=0 else DL_CV32 if(_sl and T==32 and L==1)else-1;_EXT.cx_qp_set(QP_AP1 if(_sl and T==1)else(2 if _cv16>=0 else 0),QP_AV1 if(_sl and T==1)else _cvx,QP_AT1 if(_sl and T==1)else 0);_EXT.at_qp_set(QP_AP8 if(_sl and T==8)else 0,QP_AV8 if(_sl and T==8)else-1,QP_AT8 if(_sl and T==8)else 0);qkv=bf_proj(x,"qkv_gate",bf);_tpf_after_qkv(T,state);units=cfg["batch"]*(cfg["num_kv_heads"]//2);assert L!=8 or state["v64"],"ship dce: q_len 8 attention needs the v64 kernels (H200)";o=at_attention(qkv,data,cfg,state["at"]);attn_output=bf_proj(o,"o",bf,ores_t1=bool(T==1 and cfg["window"]and DL_ORES_T1S));fp32_router=T<=ROUTER_FP32_MAX_TOKENS;pf_on=_pf_eligible(T,L,state);_PF.pop("zeroed",None);_H1R.pop("y",None);_H1R["ra"]=bool(PL_RA and PL_HL and 16<T<=32 and L==1 and _DEV.get("sm90")and state.get("h1_y")is not None and DL_BOUNDARY_IMPL=="own")
 if _H1R["ra"]:
  _H1R["y"]=state["h1_y"][:T]
 ffn_input,stream,router_input=_boundary(state["attn_boundary"],data["stream"],attn_output,fp32_router,early=True,use_own=(L==1 and 8<T<=32)or(T>=128 and bool(DL_BND_BIG_C)),pf_zero=state["h17c_zero"]if(pf_on and _H1R["ra"])else(state["pf_rsum"][:T]if pf_on else(state["h1_y"][:T].reshape(-1)if _H1R["ra"]else None)));assert not(pf_on or _H1R["ra"])or _PF.pop("zeroed",False),"h17c: boundary 1 did not zero the joint buffer"
 def router(side,logits_only=False,tail=False):
  if not fp32_router:
   global _BG_TAIL;_BG_TAIL=(1<<9)if tail else 0;logits=bf_proj(ffn_input,"router",bf,side=side);_BG_TAIL=0
  elif T in DL_RTMA and _DEV.get("sm90")and not tail and(cfg["window"]or not DL_RTMA_SL):
   logits=torch.empty((T,N_EXPERTS),dtype=torch.float32,device=x.device);_V1E["armed8"]=bool(DL_V1E8 and T==8 and _DEV["sm90"]and _DEV.get("pdl_all"))
   if _V1E["armed8"]:
    _EXT.dl_router_tmas(router_input.contiguous(),state["router32"],logits,1,DL_RTMA[T],state["v1e_ids"]);_V1E["ptr"]=state["v1e_ids"].data_ptr()
   else:
    _EXT.dl_router_tma(router_input.contiguous(),state["router32"],logits,1,DL_RTMA[T])
  else:
   logits=torch.empty((T,N_EXPERTS),dtype=torch.float32,device=x.device);_V1E["armed"]=bool(DL_V1E and T==1 and _DEV["sm90"]and _DEV.get("pdl_all")and not tail);_rf=(router_input.contiguous(),state["router32"],logits,int(_DEV["sm90"])*((2 if tail else 1)|(4 if(T in DL_ROUTER_EARLY and not tail)else 0)),*DL_ROUTER_F32_CFG.get(T,(2,256)))
   if _V1E["armed"]:
    _EXT.dl_router_f32s(*_rf,state["v1e_ids"]);_V1E["ptr"]=state["v1e_ids"].data_ptr()
   else:
    _EXT.dl_router_f32(*_rf)
  if logits_only:
   return logits
  _E16["armed"]=bool(DL_S9_E16 and pf_on and 8<T<=16 and not tail and _DEV.get("sm90")and _DEV.get("pdl_all")and not(_V1E["armed"]or _V1E["armed8"]));_E16["e32"]=bool(PL_E32 and 16<T<=32 and L==1 and not tail and _DEV.get("sm90")and _DEV.get("pdl_all")and _DEV.get("pdl2")and not(_V1E["armed"]or _V1E["armed8"]))
  if _E16["e32"]:
   _E16["armed"]=True
  _E16["ptr"],_E16["buf"]=(state["e32_ids"]if _E16["e32"]else state["e16_ids"]).data_ptr(),(state["e32_ids"]if _E16["e32"]else state["e16_ids"]);state["routing"].sol_topk_out=state["v1e_ids"]if(_V1E["armed"]or _V1E["armed8"])else(_E16["buf"]if _E16["armed"]else None);return state["routing"](None,logits,TOP_K,True)
 prenormed=False;ids_full=False;_h1n=False;_H1N["lw0"]=False
 if not fp32_router and T>=DL_POOLROUTER_MIN_T and bf.get("poolrouter_w")is not None:
  y=lt_proj(ffn_input,"poolrouter",bf)
  if y is None:
   y=torch.mm(ffn_input,bf["poolrouter_w"].t(),out_dtype=torch.float32)
  expert_input=torch.empty((T,D_EXPERT),dtype=torch.bfloat16,device=x.device);topk_ids=torch.empty((T,TOP_K),dtype=torch.int32,device=x.device);topk_weights=torch.empty((T,TOP_K),dtype=torch.float32,device=x.device);_EXT.dl_route_parallel(y,state["pre_w1"],state["dd_router_bias"],expert_input,topk_ids,topk_weights,1e-5,0.1767766952966369,1e-15,int(_DEV["sm90"]));prenormed=True
 elif T==8 and F2_MODE and state.get("f2")is not None and(not S51_HELD_OUT_GUARDS or state["sm"].get("tiny_sf6")):
  expert_input,topk_weights,topk_ids=_f2_front(ffn_input,router_input,state);ids_full=True
 else:
  main_stream=torch.cuda.current_stream();side_stream=state.get("router_stream")or state["side_stream"];side_stream.wait_stream(main_stream);rt_out=[];pfirst=16<T<=32
  def rt():
   with torch.cuda.stream(side_stream):
    rt_out.extend(router(True))
  if not pfirst:
   rt()
  if pf_on:
   _PF["g"],_PF["rs"],_PF["ran"]=state["pre_w1"],state["pf_rsum"],False
  try:
   expert_input=bf_proj(ffn_input,"pooler",bf)
  finally:
   _PF["g"]=_PF["rs"]=None
  assert not pf_on or _PF["ran"],"posto_fold: the pooler did not run a folding kernel"
  if pfirst:
   rt()
  topk_weights,topk_ids=rt_out;_h1n=bool(PL_EN and 16<T<=32 and L==1 and not pf_on and not prenormed and _DEV.get("pdl2"))
  if _h1n and PL_EN3 and not torch.cuda.is_current_stream_capturing():
   _h1n=False
  _H1N["lw0"]=bool(_h1n and not(PL_E32 and _E16.get("e32")))
  if _h1n:
   expert_input=dl_pre_expert_norm(expert_input,state["pre_w1"],bool(PL_ENT))
  main_stream.wait_stream(side_stream);ids_full=True
  if not torch.cuda.is_current_stream_capturing():
   for tensor in(topk_weights,topk_ids):
    tensor.record_stream(main_stream)
 impl="stream"
 if(T==1 or(7<=T<=8 and DL_MG25_T8))and not prenormed and sm_tiny_ok(T,state["sm"]):
  expert_output=sm_forward(expert_input,topk_ids,topk_weights,state["sm"],data["local_start"],mg25=True,ids_full=ids_full);impl="done"
 elif pf_on:
  expert_output=sm_forward(expert_input,topk_ids,topk_weights,state["sm"],data["local_start"],pf_rsum=state["pf_rsum"]);_e16o=_E16.pop("out",None)
  if _e16o is not None:
   topk_ids=_e16o
  impl="done"
 elif not prenormed and not _h1n:
  expert_input=dl_pre_expert_norm(expert_input,state["pre_w1"],bool(_V1E["armed8"]and DL_V1E8>=2 and T==8))
 if impl!="done":
  expert_output=sm_forward(expert_input,topk_ids,topk_weights,state["sm"],data["local_start"]);_e32o=_E16.pop("out",None)
  if _e32o is not None:
   topk_ids=_e32o
 assert _H1R.get("y")is None,"h1chain RA: the router did not take the accumulator"
 if _T8T.pop("go",False):return _t8_tail(state,stream,topk_ids)
 if T<=SLICED_MAX_TOKENS:
  if T==1 and state.get("unpool_t1")is not None:
   ffn_output=state["unpool_t1"];_EXT.round5_tail_run(bf["unpooler"],expert_output.contiguous(),ffn_output[:,:UNPOOL_SLICE],int(DL_TAIL_EARLY))
  elif DL_GVS_MIN_T<=T<=DL_GVS_MAX_T and bf.get("gvs_slice")is not None:
   ffn_output=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=x.device);_EXT.dl_gvs_slice(bf["gvs_slice"],expert_output.contiguous(),ffn_output,UNPOOL_SLICE,int(_DEV["sm90"]),int(DL_GVS_TRIGGER and _DEV.get("pdl_all",False)))
  else:
   ffn_output=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=x.device);bf_proj(expert_output,"unpooler",bf,n=UNPOOL_SLICE,out=ffn_output)
 else:
  ffn_output=bf_proj(expert_output,"unpooler",bf)
 next_attn_input,stream,_=_boundary(state["ffn_boundary"],stream,ffn_output,False,use_own=(L==1 and 8<=T<=32)or(T>=128 and bool(DL_BND_BIG_C)),prefetch_gate=(bool(cfg["window"])or(R17_B2_FULL and T==1 and L==1)or(T==8 and not S35_ALL_OFF and(int(os.environ.get("OS7_P4_V1F_MERGE","7"))&4)!=0)));return next_attn_input,stream,topk_ids
_D146_CUDA=(_SB139+(r"""uda_runtime.h>
"""+_SB26+('namespace dense146 {\nconstexpr int Threads=512,Warps=Threads/32,Packs=8192/(4*Threads);\nunion BF4 {uint2 u;__nv_bfloat16 b[4];};\n'+_SB0+'float4 cg4(const float* p){float4 v;\n'+_SY15+_SP131+_SP188+'p):"memory");return v;}\n'+_SB0+(('uint2 cg2(const __nv_bfloat16* p){uint2 v;\n'+_SY15+'cg.v2.u32 {%0,%1}, [%2];')+_SB320)+_SB0+(('uint2 weight2(const __nv_bfloat16* p){uint2 v;\n'+_SY15+'ca.v2.u32 {%0,%1}, [%2];')+_SB320)+_SY6+'rnd(float v){return '+_SX2+r"""v));}
"""+_SY6+'sum(float v,float* scratch){\n')+_SP402+'int lane=threadIdx.x&31,warp=threadIdx.x>>5;\nif(lane==0)scratch[warp]=v;\n__syncthreads();\nv=lane<Warps?scratch[lane]:0.f;\n'+_SP402+'return v;\n}\n'+_SX52+'>\n'+_SP5+'Threads,2) void row'+_SX182+"""
const __nv_bfloat16* pre,const __nv_bfloat16* post,const float* alpha,const float* beta,
float post_eps,float pre_eps){
__shared__ float scratch[2*Warps];
const int base=blockIdx.x*8192;
"""+_SX43+('if constexpr(PDL)asm volatile("'+_SY28+_SB60+(_SP184+'\nfloat prior[Packs][4],gate[Packs][4];float sx=0.f,sy=0.f;\n'))+_SB134+((_SX74+'\nconst float4 s=cg4(residual+base+col);\nconst float4 a=*')+_SX4+'alpha+col);\nconst float4 b=*'+_SX4+'beta+col);\nprior[p][0]=a.x*s.x;prior[p][1]=a.y*s.y;\nprior[p][2]=a.z*s.z;prior[p][3]=a.w*s.w;\ngate[p][0]=b.x;gate[p][1]=b.y;gate[p][2]=b.z;gate[p][3]=b.w;\n'+_SB273+'if constexpr(Scale)w.u=weight2(post+col);\n'+_SP0+'i=0;i<4;++i){\nfloat x='+_SB1+_SP207+'{x=rnd(x*'+_SB1+'w.b[i]));value.b[i]='+_SB5+('x);}\n'+_SB181+"""}
branch_values[p]=value;
}
const float post_rstd=rsqrtf(sum(sx+sy,scratch)*(1.f/8192.f)+post_eps);
sx=sy=0.f;
"""))+_SB134+((_SX74+(_SP343))+_SY9+r"""&out);
"""+_SP0+'i=0;i<4;++i){\nconst float x=rnd('+_SB1+(('value.b[i])*post_rstd);\n'+_SP334+_SY183+_SX179+'}\n')+_SP271+_SX113+'\n}\n'+_SB488+'\n'))+_SB134+((_SX74+'BF4 w=pre_values[p],out;\n')+_SP0+'i=0;i<4;++i)out.b[i]='+_SB5+'(prior[p][i]*pre_rstd)*'+_SB1+('w.b[i]));\n'+_SP512+'\n}\n'))+_SX43+r"""if constexpr(PDL)""")+_SB3+(_SB60+('}\n}\nvoid boundary146(torch::Tensor branch,torch::Tensor stream,torch::Tensor out,torch::Tensor next,\n'+_SY206+'post'))+_SX437+('bool scale,bool pdl){\n'+_SY26+'.is_cuda()&&branch.is_contiguous()&&stream.is_contiguous());\n'+_SY26+_SP25+'BFloat16&&stream.'+_SY5+'32);\n'+_SY26+'.dim()==2&&branch.size(1)==8192&&branch.sizes()==stream.sizes());\nTORCH_CHECK(pre'+_SP25+'BFloat16&&alpha.'+_SY5+'32&&beta.'+_SY5+'32);\nTORCH_CHECK(pre.numel()==8192&&alpha.numel()==8192&&beta.numel()==8192);\nTORCH_CHECK(!scale||(post'+_SP25+'BFloat16&&post.numel()==8192));\n')+_SP18+'branch.size(0));cfg.blockDim=dim3(dense146::Threads);cfg.stream='+_SY4+';\n'+_SP10+'{};attr.id='+_SP6+_SY245+(('if(pdl){'+_SB171+('}\nauto run=[&](auto fn){'+_SX9+'fg,fn,\n'))+_SY12+(_SY200+'<float>(),\n'))+_SX17+(',next.data_ptr<float>(),\n'+_SY12+r"""pre.data_ptr()),"""+_SY12+('post.data_ptr()),\nalpha.data_ptr<float>(),beta.data_ptr<float>(),'+_SY210+'));};\n'+_SX326+_SX337+'\n}\n')))
_D146_BIND=(_SX24+'void boundary146('+_SY27+_SB487+(_SY77+'run",&boundary146);}\n'))
_D146_MOD=None
def _d146_build():
 global _D146_MOD
 if _D146_MOD is not None:return _D146_MOD
 load_inline=_s43b_fast_inline;major,minor=torch.cuda.get_device_capability();arch="90a" if(major,minor)==(9,0)else str(major)+str(minor)+("a" if major>=10 else "");flags=["-O3","-std=c++20","-gencode=arch=compute_"+arch+",code=sm_"+arch,"-Xcompiler=-fno-gnu-unique","-Xptxas=-v"];name='dense146_'+hashlib.sha1((_D146_CUDA+str(flags)).encode()).hexdigest()[:12];_D146_MOD=load_inline(name=name,cpp_sources=_D146_BIND,cuda_sources=_D146_CUDA,extra_cuda_cflags=flags,extra_cflags=['-O3','-fno-gnu-unique'],with_cuda=True);return _D146_MOD
_d146_parent_build=_build
def _build():
 _d146_build();return _d146_parent_build()
_d146_parent_boundary=_boundary
def _boundary(mod,stream,branch,want_router,early=False,use_own=True,prefetch_gate=True,pf_zero=None):
 if(193<=branch.shape[0]<=256 and not want_router and pf_zero is None and branch.dtype==torch.bfloat16 and branch.shape[1]==8192 and mod.jit_selected()and mod._pre_norm.has_weight and mod._use_residual_gate and mod._post_norm.has_weight==bool(mod._post_norm_is_input_scale)):
  mod._ensure_cached_weights(torch.bfloat16)
  if mod._cc_alpha.numel()==8192 and mod._cc_beta.numel()==8192:
   out,next_stream=torch.empty_like(branch),torch.empty((branch.shape[0],8192),dtype=_s43_ns_dtype(mod,branch.shape[0]),device=branch.device);scale=bool(mod._post_norm_is_input_scale);_D146_MOD.run(branch.contiguous(),stream.contiguous(),out,next_stream,mod._cc_pre_weight,mod._cc_post_weight if scale else mod._cc_pre_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),scale,bool(_DEV.get('pdl_all',False)));return out,next_stream,None
 return _d146_parent_boundary(mod,stream,branch,want_router,early,use_own,prefetch_gate,pf_zero)
AT_CUDA_SRC+=((('namespace attn_m218 {\n'+_SB0+(('uint4 xu_global_vec'+_SX66+'\n')+_SX504+(': '+_SX25+') : "l"(p) : "memory");\nreturn v;\n}\nstruct XUPlan { int start, stop, total, first, last, active; unsigned mask; };\n'))+_SB0+'XUPlan xu_partition(const int* lengths,int batch,int cta) {\nint lane=threadIdx.x&31;\nint count=lane<batch ? max(1,(lengths[lane]+63)/64)+8 : 0;\nint end=count;\n'+_SP0+'d=1;d<32;d*=2) {\nint other='+_SY125+',end,d);\nif(lane>=d)end+=other;\n}\nint total'+_SB15+"""end,31);
int active=min(264,total);
int lo=int((int64_t(total)*cta)/active);
int hi=int((int64_t(total)*(cta+1))/active);
int start=end-count;
unsigned mask=__ballot_sync(0xffffffff,lane<batch && cta<active && end>lo && start<hi);
return {start,end,total,lo,hi,active,mask};
}
"""+_SB0+('uint4 xu_packet_load(const uint8_t* p,int offset) {\nuint4 v;\n'+_SX318+('"\n: '+_SX25+')\n: "r"(smem_u32(p+offset)) : "memory")')))+_SB35+(("""xu_prepare_query(const Params& p,int unit,bool owner,
__half* q_s,__half* kn_s,__half* vn_s,const uint8_t* raw_input) {
constexpr int LMAX=1,ROWS_H=8,ROWS=16;
const int tid=threadIdx.x&127,t=tid&3;
const int b=unit/p.pairs,pair=unit-b*p.pairs,L=p.L;
const int hkv_base=pair*2,qh_base=hkv_base*(p.hq/p.hkv);
const int q_off=0,k_off=p.hq*64,v_off=(p.hq+p.hkv)*64;
const float kscale=*p.k_scale,vscale=*p.v_scale;
const bool rope=false;
float2* ang_s=nullptr;
uint8_t* kn_s8="""+_SP26+'kn_s);\nconstexpr int QITER = (ROWS + 63) / 64;\nuint4 qraw[QITER][2];\n')+_SB382+"""if (qR < ROWS && ((qR % ROWS_H) >> 3) < L) {
const int hp_r = qR / ROWS_H, r = qR % ROWS_H, j = r >> 3, gh = r & 7;
const int64_t tok = (int64_t)b * L + j;
const __nv_bfloat16* src = p.qkv + tok * p.row_stride + q_off + (qh_base + hp_r * 8 + gh) * 64 + 16 * t;
if(raw_input) {
qraw[qi][0"""+_SX65+'qR*128+32*t);\nqraw[qi][1'+_SX65+"""qR*128+32*t+16);
} else {
qraw[qi][0] = xu_global_vec(src);
qraw[qi][1] = xu_global_vec(src + 8);
}
}
}
"""+_SP573)+_SY18+r"""qraw[qi]);"""+_SY14+_SB246+_SY14+_SP238+_SY14+'x[i] *= inv;\n#if ATTN_FP8_QK\nuint16_t q8[8];'+_SB11+_SP237+r"""uint32_t packed[8];"""+_SB11+_SB236+_SX237+('if(raw_input) {\nconst int offset=2048+n_h*128+32*t;\nkraw[0'+_SX65+'offset);\nkraw[1'+_SX65+'offset+16);\nvraw[0'+_SX65+'offset+256);\nvraw[1'+_SX65+'offset+272)'+_SB123+"""b64 %0,[%1];" : "=l"(new_row)
: "r"(smem_u32(raw_input+2560)) : "memory");
} else {
kraw[0] = xu_global_vec(ksrc);
kraw[1] = xu_global_vec(ksrc + 8);
vraw[0] = xu_global_vec(vsrc);
vraw[1] = xu_global_vec(vsrc + 8);
"""+_SB119+'\n}'))+_SY591+(_SP389+_SB11+(_SY575+_SB402+(r"""*"""+_SP2+'p.k_cache+boff)=kqv;\n*'+_SP2+'p.v_cache+boff)=vqv;\nuint32_t kf[8], vf[8]'))+_SY10+r"""{
"""+_SB575+_SX372+r"""}"""+_SY429+(('128+PRODUCERS, 2)\n'+_SB282+'DL_PDL_ENTRY();\n')+_SX299+_SB232+'constexpr int KSLOTS = 2 / ROW_HALVES;\n'+_SP299)+_SY30+_SY239+_SB34+_SY238+((_SP86+"""xu_plan[69];
if(tid<32) {
XUPlan initial=xu_partition(p.seq_lens,p.B,blockIdx.x);
xu_plan[2*lane]=initial.start;xu_plan[2*lane+1]=initial.stop;
if(lane==0) {
xu_plan[64]=initial.total;xu_plan[65]=initial.active;
xu_plan[66]=initial.first;xu_plan[67]=initial.last;
xu_plan[68]=initial.mask;
}
}
const uint32_t future_bars=smem_u32(rx_s+ROWS*68)+2*STAGES*8;
static_assert(LMAX==1 && STAGES==4,"query packet layout is decode-only");
uint8_t* future_query=ring+77824;
const uint32_t query_free=future_bars+16;
const uint32_t query_full=query_free+8;
const uint32_t normal_bars=future_bars-2*STAGES*8;
if(tid<STAGES) {
pipe_init(normal_bars+tid*8,PRODUCERS);
pipe_init(normal_bars+(STAGES+tid)*8,128/KSLOTS);
}
if(tid==0){pipe_init(future_bars,PRODUCERS);pipe_init(future_bars+8,128/KSLOTS);
pipe_init(query_free,128);pipe_init(query_full,PRODUCERS);""")+_SB6+'if(tid>=128) {')+_SB8+_SX10+(r"""%0;" :: "n"(80));
"""+_SX621+_SY585+'const bool xu_first=xu_qfirst && my_tiles>'))+_SX164+(_SX436+(('\nconst int ptid=tid-128;\nif(!xu_first)'+_SX284)+_SP383)+_SB241+_SB426+""" && !xu_first)addresses(0);
for(int j=0;j<my_tiles;++j) {
if(xu_first && j==0) {
if(my_tiles>1)addresses(1);
continue;
}
const int bias=xu_first && j%STAGES==0;
if(j>=STAGES && !(xu_first && j==STAGES))
pipe_wait(bars+(STAGES+j%STAGES)*8,((((j/STAGES)-1-bias)&1)^((xu_epoch>>(j%STAGES))&1)));
"""+_SX574+_SX223+_SB20+r"""" """+_SP437+(""" && !(xu_first && j+1==STAGES)) {
const int previous=j+1-STAGES;
const int previous_bias=xu_first && previous%STAGES==0;
pipe_wait(bars+(previous%STAGES)*8,((((previous/STAGES)-previous_bias)&1)^((xu_epoch>>(previous%STAGES))&1)));
}
addresses(j+1);
"""+_SB366+"""if(my_tiles) {
const int last_tile=my_tiles-1;
if(xu_first && last_tile==0)pipe_wait(future_bars,xu_phase);
else pipe_wait(bars+(last_tile%STAGES)*8,
((((last_tile/STAGES)-(xu_first && last_tile%STAGES==0))&1)^((xu_epoch>>(last_tile%STAGES))&1)));
}
if(xu_first)pipe_wait(future_bars+8,xu_phase);
"""+_SB272+_SY279+'\n'+_SP386+('const bool next_owner=xu_plan[66]<=next_begin && next_begin<xu_plan[67];\nconst int next_b=next_unit/p.pairs;\nconst uint8_t* input='+_SX5+"""8_t*>(
p.qkv+(int64_t)next_b*p.L*p.row_stride);
const int bytes=next_owner?2560:2048;
for(int offset=ptid*16;offset<bytes;offset+=PRODUCERS*16)
cp_async16(smem_u32(future_query)+offset,input+offset,true,0ull);
if(ptid==0 && next_owner)
*reinterpret_cast<int64_t*>(future_query+2560)=p.cache_loc[(int64_t)next_b*p.L];
"""))+_SB20+('"\n:: "r"(query_full) : "memory");\n}\nbool next_first=false;\n'+_SP386+("""const int next_end=xu_plan[2*next_unit+1];
const int next_b=next_unit/p.pairs,next_pair=next_unit-next_b*p.pairs;
const int next_seq=p.seq_lens[next_b];
const int next_t0=max(xu_plan[66],next_begin+8)-(next_begin+8);
const int next_t1=max(0,min(xu_plan[67],next_end)-(next_begin+8));
const int next_tiles=next_seq>0?next_t1-next_t0:0;
next_first=next_tiles>0;
if(next_first) {
const int* next_pt=p.page_table+(int64_t)next_b*p.max_pages;
for(int i=ptid;i<(STAGES+1)*TILE;i+=PRODUCERS) {
const int j=i/TILE,pos=(next_t0+j)*TILE+i%TILE;
pt_s[i]=(j<next_tiles && pos<next_seq)?next_pt[pos]:0;
}
"""+_SB12+'3,%0;" :: "n"(PRODUCERS) : "memory")'))+_SX433+"""ey=e>>3,c=e&7;
const int pos=next_t0*TILE+key;
const bool valid=pos<next_seq;
const int64_t row=valid?(int64_t)pt_s[key]:0;
const int64_t offset=row*p.kv_row_bytes+next_pair*ROWB+c*16;
const uint32_t at=smem_u32(ring+5*STAGE_BYTES)+key*ROWB+((c^swz(key))<<4);
cp_async16(at,p.k_cache+offset,valid,pol);
cp_async16(at+TILE*ROWB,p.v_cache+offset,valid,pol);
}
"""+_SB20+'" :: "r"(future_bars) : "memory");\n}\n}\n'+_SY574+r"""} else {"""+_SB8+_SB14+(r"""120;");
"""+_SX621+_SY585+'const bool xu_first=xu_qfirst && my_tiles>'))+_SX164+(_SX436+_SX431+(('const float sfold=p.qk_scale*p.sm_scale*LOG2E*kscale;\nuint8_t* q_s8='+_SP26+"""q_s);
const int rows_per = ROWS / C;
if(tid<8)misc_s[tid]=0;
if(xu_qfirst)pipe_wait(query_full,xu_qphase);
xu_prepare_query(p,unit,owner,q_s,kn_s,vn_s,xu_qfirst?future_query:nullptr);
if(xu_qfirst)pipe_arrive(query_free);
""")+_SY399))+_SB304+(('bool grow = mn_lo > m_lo[lm];\n'+_SY587+_SY373+_SX581+r"""pr[n][0""")+_SX71+_SY443+_SX71+_SX425+_SY572+r"""uint2 v[4]"""+_SY10+_SB418+_SX12)+_SY162+(r"""}
}
if (mask) {"""+_SX12+_SB589+_SX12+_SB417+_SX12+_SX417+"""for (int j = ks; j < my_tiles; j += KSLOTS) {
const bool first=xu_first && j==0;
if(first)pipe_wait(future_bars,xu_phase);
else pipe_wait(bars+(j%STAGES)*8,((((j/STAGES)-(xu_first && j%STAGES==0))&1)^((xu_epoch>>(j%STAGES))&1)));
if(j==0)TL_STAMP(6);
"""+_SY298+"""if constexpr (KSLOTS == 2) {
const int stage=first?5:j%STAGES;
subtile2(stage, 0, mask, idx0, nkeys);
subtile2(stage, 16, mask, idx0, nkeys);
}
"""+_SB298+'pipe_arrive(first?future_bars+8:bars+(STAGES+j%STAGES)*8);\n}\n'+_SX297+_SP232+_SY70+_SX239+_SY70+_SB238+_SX12+_SP241)+_SY162+_SX301+_SB12+'4,128'+_SX591+r"""128"""+_SP591+((_SX575+_SP43+r"""TL_STAMP(8);
"""+_SP581+_SX43+'if (threadIdx.x == 0) ')+_SB3+(('");\n#endif\nfloat* wsu = p.ws + ((int64_t)unit + grp) * ROWS * 66;\n'+_SP159+' i += 4) {\n')+_SX371+_SB585+'if (lane == 0) { wsu[R] = M; wsu[ROWS + R] = Ls; }\n*'+_SY32+'wsu + 2 * ROWS + R * 64 + 2 * lane) = make_float2(o0, o1);\n}\nTL_STAMP(10);\n'+_SY574+r"""}
}
}
"""+_SX416+_SB578)+_SY18+_SP424+_SB365+r"""p.out = """+_SX17+r""";
"""+_SX622+'cudaStream_t stream = '+_SY4+""";
p.C=1;p.G=264;p.parallel=1;p.tl=nullptr;
TORCH_CHECK(B==16||B==32);
TORCH_CHECK(L==1&&hq==16&&hkv==2&&page_size==1&&window==0&&rope_theta==0.);
constexpr int smem=110592;
"""+_SP486+_SP46+r"""{"""+_SP9+_SY1+_SP128+'\ncudaLaunchConfig_t config = {};\n'+_SP348+'\nconfig.dynamicSmemBytes=smem;config.stream=stream;\n'+_SP10+'ibute[1];\nattribute[0].id='+_SP6+r"""
attribute[0"""+_SP8+('=1;\nconfig.attrs=attribute;config.numAttrs=dl_at_pdl;\n'+_SX9+'onfig,kern,p));\n}')))
AT_CPP_SRC+=(_SX416+_SB367+_SX413)
EXT_FUNCTIONS.append("xu_balanced_run")
_XU_LAYER_MERGE=None
def _xu_layer_merge():
 global _XU_LAYER_MERGE
 if _XU_LAYER_MERGE is not None:
  return _XU_LAYER_MERGE
 import triton as tr;import triton.language as tl
 @tr.jit
 def _xu_decode_merge(QKV,Seq,Part,VS,Out,B:tl.constexpr,STR:tl.constexpr,WAIT:tl.constexpr=True):
  u=tl.program_id(0);rg=tl.program_id(1)
  ids=tl.arange(0,32)
  lengths=tl.load(Seq+ids,ids<B,0)
  tiles=tl.where(ids<B,tl.maximum(1,(lengths+63)//64)+8,0).to(tl.int64)
  total=tl.sum(tiles,0);active=tl.minimum(total,264)
  begin=tl.sum(tl.where(ids<u,tiles,0),0)
  end=begin+tl.sum(tl.where(ids==u,tiles,0),0)
  first=((begin+1)*active-1)//total
  last=(end*active-1)//total
  count=last-first+1
  r=rg*4+tl.arange(0,4);d=tl.arange(0,64)
  if WAIT:
   tl.extra.cuda.gdc_launch_dependents()
   tl.extra.cuda.gdc_wait()
  gate=tl.load(QKV+u*STR+1280+r[:,None]*64+d[None,:]).to(tl.float32)
  vsc=tl.load(VS)
  if count<=32:
   s=tl.arange(0,32)
   base=(u+first+s[:,None])*1056
   ms=tl.load(Part+base+r[None,:],s[:,None]<count,float('-inf'),cache_modifier='.cg')
   ls=tl.load(Part+base+16+r[None,:],s[:,None]<count,0.,cache_modifier='.cg')
   os=tl.load(Part+base[:,:,None]+32+r[None,:,None]*64+d[None,None,:],
    s[:,None,None]<count,0.,cache_modifier='.cg')
   m=tl.max(ms,0)
   weights=tl.where(ms==float('-inf'),0.,tl.exp2(ms-m[None,:]))
   den=tl.sum(ls*weights,0)
   acc=tl.sum(os*weights[:,:,None],0)
  else:
   m=tl.full((4,),float('-inf'),tl.float32)
   den=tl.full((4,),0.,tl.float32)
   acc=tl.full((4,64),0.,tl.float32)
   for start in range(0,count,32):
    s=start+tl.arange(0,32)
    base=(u+first+s[:,None])*1056
    ms=tl.load(Part+base+r[None,:],s[:,None]<count,float('-inf'),cache_modifier='.cg')
    ls=tl.load(Part+base+16+r[None,:],s[:,None]<count,0.,cache_modifier='.cg')
    os=tl.load(Part+base[:,:,None]+32+r[None,:,None]*64+d[None,None,:],
     s[:,None,None]<count,0.,cache_modifier='.cg')
    nm=tl.maximum(m,tl.max(ms,0))
    old=tl.where(m==float('-inf'),0.,tl.exp2(m-nm))
    weights=tl.where(ms==float('-inf'),0.,tl.exp2(ms-nm[None,:]))
    den=den*old+tl.sum(ls*weights,0)
    acc=acc*old[:,None]+tl.sum(os*weights[:,:,None],0)
    m=nm
  o=acc*(vsc/den)[:,None]
  norm=tl.rsqrt(tl.sum(o*o,1)/64+1.e-5)
  o=o*norm[:,None]/(1+tl.exp(-gate))
  tl.store(Out+u*1024+r[:,None]*64+d[None,:],o.to(tl.bfloat16))
 _XU_LAYER_MERGE=_xu_decode_merge;return _XU_LAYER_MERGE
_xu_previous_attention=at_attention
def at_attention(qkv,data,cfg,st):
 B,L=cfg["batch"],cfg["q_len"]
 if not(B in(16,32)and L==1 and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["page_size"]==1 and cfg["window"]==0 and float(cfg["rope_theta"]or 0.)==0. and _DEV.get("sm90")):
  return _xu_previous_attention(qkv,data,cfg,st)
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 if "_xu_balanced_ws" not in st:
  st["_xu_balanced_ws"]=torch.empty((264+32)*1056,dtype=torch.float32,device=qkv.device)
 workspace=st["_xu_balanced_ws"];out=torch.empty((B,1,1024),dtype=torch.bfloat16,device=qkv.device);_EXT.xu_balanced_run(qkv,data["seq_lens"],data["cache_loc"],data["page_table"],data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,workspace,st["ctr"],st["ones32"],st["tl"],B,1,16,2,1,0,0.,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),1,264,-1);_xu_layer_merge()[(B,4)](qkv,data["seq_lens"],workspace,data["v_scale"],out,B,qkv.shape[-1],WAIT=True,num_warps=4,launch_pdl=True);return out.view(B,1024)
DL_TAIL_T8=int(os.environ.get("DL_TAIL_T8")or "1")
_T8T={}
_T8_CUDA=(_SB139+'uda_bf16.h>\n#include <cstdint>\nnamespace t8t{constexpr int H=4096,HID=8192,NT=128,U=20,SS=68,WS=32;constexpr int SMEM=8192+8*SS*4+512*4;struct P{const uint8_t*wb;const float*y;const float*sq;const float*tw;int*pc;const float*s;const __nv_bfloat16*pw;const __nv_bfloat16*qw;const float*al;const float*be;__nv_bfloat16*hid;float*ns;unsigned long long*slots;unsigned*epoch;float peps,qeps;const int*ids;const int*lsd;int lsi;};'+_SB0+'unsigned su(const void*p){return(unsigned)'+_SY39+';}'+_SB0+'unsigned pk(float a,float b){__nv_bfloat162 h='+_SP3+'a,b);return*'+_SB28+'&h);}'+_SB0+'unsigned long long gtime(){unsigned long long t;'+_SB27+'":"=l"(t));return t;}'+_SB0+'uint4 ldw(const void*p){uint4 v;'+_SB10+(('L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\\n":'+_SX25+'):"l"(p));return v;}')+_SY0+'mma(float(&d)[4],const uint4&a,unsigned b0,unsigned b1){')+_SY89+r"""":"+"""+_SP144+(('"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));}'+_SP214+_SX7+'P p){'+_SX193+'28)uint8_t sm[];uint2*moe=reinterpret_cast<uint2*>(sm);float*send=')+_SY9+('sm+8192);float4*recv='+_SX14+'sm+8192+8*SS*4);__shared__ __align__(8)unsigned long long rbw;__shared__ int cnt[32],lr[64],ln;__shared__ float part[4],tot[8];__shared__ __align__(8)float lc[128];'+_SP87+'float rsq[64],rtw[64];__shared__ unsigned tag;const '+_SY80+',warp=tid>>5,b=blockIdx.x,g=b>>3,j=b&7;const unsigned rbar=su(&rbw);if(tid==0){'))+_SX11+' 1;"::"r"(rbar):"memory");'+_SP17+r"""":::"memory");"""+_SY13+' [%0], %1;"::"r"(rbar),"r"(7*256):"memory");'+_SP469+_SX22+('":::"memory");uint4 aw[32];{const uint8_t*wp=p.wb+(size_t)b*65536+warp*16384+lane*16;\n'+_SP0+'s=0;s<32;++s)aw[s]=ldw(wp+s*512);}const int c=tid<16?64*g+4*tid:1024+448*g+4*(tid-16);const uint2 qw2= *'+_SX5+'2*>(p.qw+c);float r[4],be4[4]={0.f,0.f,0.f,0.f};uint2 pw2=make_uint2(0u,0u);{const float4 a4= *'+_SX4+'p.al+c);const float4 s4=__ldcg('+_SX4+'p.s+j*HID+c));'+_SB185+'if(tid<16){const float4 b4= *'+_SX4+'p.be+c);be4[0]=b4.x;be4[1]=b4.y;be4[2]=b4.z;be4[3]=b4.w;pw2= *'+_SX5+'2*>(p.pw+c);}else{*'+_SX14+'p.ns+j*HID+c)=make_float4(r[0],r[1],r[2],r[3]);}{float x=0.f;\n'+_SP0+'e=0;e<4;++e)x=fmaf(r[e],r[e],x);\n'+_SP0+'o=16;o;o>>=1)x+=__shfl_xor_sync(~0u,x,o);if(lane==0)part[warp]=x;}for(int i=tid;i<1024;i+=NT)moe[i]=make_uint2(0u,0u);if(warp==0){if(lane>=16){')+_SP13+' [%1], 16;"::"r"(su(rtw+4*(lane-16))),"l"(p.tw+4*(lane-16)):"memory");'+_SB245+'const int st=p.lsd?*p.lsd:p.lsi;int ia,ib;do{'+_SP21+_SP489+_SP21+((_SB499+'const int la=(ia-st)&255,lb=(ib-st)&255,ea=la<32?la:255,eb=lb<32?lb:255;const unsigned ca=__match_any_sync(~0u,ea),cb=__match_any_sync(~0u,eb),lo=(1u<<lane)-1u;cnt[lane]=0;__syncwarp();if(ea!=255&&lane==__ffs(ca)-1)cnt[ea]=__popc(ca);__syncwarp();const int c0=cnt[lane];__syncwarp();if(eb!=255&&lane==__ffs(cb)-1)cnt[eb]+=__popc(cb);__syncwarp();const int cc=cnt[lane];int incl=cc;\n')+_SP0+('o=1;o<32;o<<=1){const int v=__shfl_up_sync(~0u,incl,o);if(lane>=o)incl+=v;}const int off=incl-cc;const int ra=__shfl_sync(~0u,off,ea&31)+__popc(ca&lo);const int rb=__shfl_sync(~0u,off,eb&31)+__shfl_sync(~0u,c0,eb&31)+__popc(cb&lo);const unsigned ma=__ballot_sync(~0u,ea!=255),mb=__ballot_sync(~0u,eb!=255);const unsigned tk=0xffu<<(lane&24),up=~((2u<<lane)-1u);if(ea!=255){const int k=__popc(ma&lo);lr[k]=(ra<<14)|lane;lc[2*k+1]=__int_as_float((ma&tk&up)?-1:lane>>3);}if(eb!=255){const int k=__popc(ma)+__popc(mb&lo);lr[k]=(rb<<14)|(lane+32);lc[2*k+1]=__int_as_float((mb&tk&up)?-1:(lane+32)>>3);}'+_SB314+'if(tid==0){const float x=(part[0]+part[1])+(part[2]+part[3]);const unsigned long long w=((unsigned long long)tag<<32)|__float_as_uint(x);'+_SX156+'"::"l"(p.slots+(j*16+g)*WS+3),"l"(w):"memory");}'))+_SP44+'const int n=ln,un=U;asm volatile("'+_SY28+'":::"memory");if(tid<16){'+_SP13+' [%1], 16;"::"r"(su(rsq+4*tid)),"l"(p.sq+4*tid):"memory");'+_SB245+(('if(b==0&&tid<32)p.pc[tid]=0;{const uint8_t*yb='+_SX5+'8_t*>(p.y+512*j+4*tid);unsigned ma=su(moe)+(tid>>2)*256+((tid>>1)&1)*4+(tid&1)*16;unsigned ca=su(lc);asm volatile("":"+r"(ma),"+r"(ca));float a0=0.f,a1=0.f,a2=0.f,a3=0.f;'+_SB124+'base=0;base<n;base+=un){float4 v[U];const int en=min(n-base,un);\n')+_SP0+'u=0;u<U;++u)if(u<en)v[u]=__ldcg('+_SX4+'yb+(unsigned)(lr[base+u]&~255)));if(base==0){if(warp==0)'+_SY33+'all;":::"memory");__syncthreads();if(tid<n){const int q=lr[tid];lc[2*tid]=rtw[q&255]*rsqrtf(rsq[q>>14]*(1.f/H)+1e-8f);}__syncthreads();}\n'+_SP0+'u=0;u<U;++u){if(u<en){float cf;int ft;asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=f"(cf),"=r"(ft):"r"(ca+8*(base+u)):"memory");a0=fmaf(cf,v[u].x,a0);a1=fmaf(cf,v[u].y,a1);a2=fmaf(cf,v[u].z,a2);a3=fmaf(cf,v[u].w,a3);if(__all_sync(~0u,ft>=0)){const unsigned u0=pk(a0,a1),u1=pk(a2,a3),d=ma+ft*32;asm volatile("st.shared.u32 [%0], %1;"::"r"(d),"r"(u0):"memory");asm volatile("st.shared.u32 [%0], %1;"::"r"(d+8),"r"(u1):"memory");a0=a1=a2=a3=0.f;}}}}if(n==0){if(warp==0)'+_SY33+'all;":::"memory");__syncthreads();}}__syncthreads();{const int gl=lane>>2,t4=lane&3;float acc[4][4];\n'+_SP0+r"""i=0;i<4;++i)
"""+_SP0+'q=0;q<4;++q)acc[i][q]=0.f;const uint2*mb=moe+lane;\n'+_SP0+'s=0;s<32;++s){const uint2 bb=mb[32*s];mma(acc[s&3],aw[s],bb.x,bb.y);}float*s0=send+2*t4*SS+16*warp+gl;s0[0]=(acc[0][0]+acc[1][0])+(acc[2][0]+acc[3][0]);s0[SS]=(acc[0][1]+acc[1][1])+(acc[2][1]+acc[3][1]);s0[8]=(acc[0][2]+acc[1][2])+(acc[2][2]+acc[3][2]);s0[SS+8]=(acc[0][3]+acc[1][3])+(acc[2][3]+acc[3][3]);}__syncthreads();{const int dd=tid>>4,ch=tid&15;if(dd!=j){const float4 v= *'+_SX4+'send+dd*SS+4*ch);unsigned ra,rb;')+_SB145+'":"=r"(ra):"r"(su(recv+j*16+ch)),"r"(dd));'+_SB145+'":"=r"(rb):"r"(rbar),"r"(dd));'+_SX15+('v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rb):"memory");}}float vf[4]={0.f,0.f,0.f,0.f};if(tid<16){const float4 own= *'+_SX4+('send+j*SS+4*tid);recv[j*16+tid]=own;'+_SP58+'\\n T8R_%=:\\n '))+_SP31+'p, [%0], 0;\\n @!p bra T8R_%=;\\n}"::"r"(rbar):"memory");float4 f=recv[tid];\n'+_SP0+'i=1;i<8;++i){const float4 o=recv[i*16+tid];f.x+=o.x;f.y+=o.y;f.z+=o.z;f.w+=o.w;}const __nv_bfloat162*pwh='+_SX3+('&pw2);const float2 v01='+_SP4+r"""__hmul2("""+_SP3+'f.x,f.y),pwh[0]));const float2 v23='+_SP4+r"""__hmul2("""+_SP3+_SP500+'float x0=0.f,x1=0.f,x2=0.f;\n'+_SP0+'e=0;e<4;++e){const float sc=be4[e]*vf[e];x0=fmaf(vf[e],vf[e],x0);x1=fmaf(r[e],sc,x1);x2=fmaf(sc,sc,x2);}\n'+_SP0+('o=8;o;o>>=1){x0+=__shfl_xor_sync(0xffffu,x0,o);x1+=__shfl_xor_sync(0xffffu,x1,o);x2+=__shfl_xor_sync(0xffffu,x2,o);}if(tid==0){const unsigned long long hi=(unsigned long long)tag<<32;unsigned long long*d=p.slots+(j*16+g)*WS;'+_SX156+'"::"l"(d),"l"(hi|__float_as_uint(x0)):"memory");'+_SX156+'"::"l"(d+1),"l"(hi|__float_as_uint(x1)):"memory");'+_SX156+('"::"l"(d+2),"l"(hi|__float_as_uint(x2)):"memory");}}const unsigned tg=tag;if(warp<2){const unsigned long long*src=p.slots+(j*16+8*warp+(lane>>2))*WS+(lane&3);const unsigned long long t0=gtime();unsigned long long w;while(true){asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];":"=l"(w):"l"(src):"memory");if(__all_sync(~0u,(unsigned)(w>>32)==tg))break;__nanosleep(32);if(gtime()-t0>500000000ull)__trap();}float tv=__uint_as_float((unsigned)w'+_SP213+'4'+_SP213+'8'+_SP213+'16);if(lane<4)tot[warp*4+lane]=tv;}__syncthreads();if(b==0&&tid==0)'+_SX189+'%1;"::"l"(p.epoch),"r"(tg):"memory");const float s0=tot[0]+tot[4],s1=tot[1]+tot[5],s2=tot[2]+tot[6],s3=tot[3]+tot[7];const float post_rstd=rsqrtf(s0*(1.f/HID)+p.peps);const float pre_sum=fmaf(post_rstd,fmaf(post_rstd,s2,2.f*s1),s3);const float pre_rstd=rsqrtf(fmaxf(pre_sum,0.f)*(1.f/HID)+p.qeps);float up[4]={r[0],r[1],r[2],r[3]};if(tid<16){\n'))+_SP0+'e=0;e<4;++e){const float nm='+_SX2+('vf[e]*post_rstd));up[e]=fmaf(be4[e],nm,r[e]);}*'+_SX14+'p.ns+j*HID+c)=make_float4(up[0],up[1],up[2],up[3]);}const __nv_bfloat162*qh='))+_SX3+('&qw2);const float2 w01='+_SP4+r"""qh[0]),w23="""+_SP4+('qh[1]);'+_SP51+'p.hid+j*HID+c)=make_uint2(pk((up[0]*pre_rstd)*w01.x,(up[1]*pre_rstd)*w01.y),pk((up[2]*pre_rstd)*w23.x,(up[3]*pre_rstd)*w23.y));}}void t8_tail(torch::Tensor wb,torch::Tensor y,torch::Tensor sq,torch::Tensor tw,torch::Tensor pc,torch::Tensor s,torch::Tensor pw,torch::Tensor qw,torch::Tensor al,torch::Tensor be,torch::Tensor hid,torch::Tensor ns,torch::Tensor slots,torch::Tensor epoch,double peps,double qeps,int64_t pdl,torch::Tensor ids,int64_t lsd,int64_t lsi){TORCH_CHECK(s.dim()==2&&s.size(0)==8&&s.size(1)==8192&&s.is_contiguous()&&hid.is_contiguous()&&ns.is_contiguous()&&y.size(1)==4096&&y.size(0)<=64&&sq.numel()>=64&&tw.numel()==64&&ids.numel()==64&&wb.numel()==128*65536&&slots.numel()>=128*t8t::WS&&pc.numel()>=32,"t8_tail: shapes");'+_SP217+_SB2+'t8t::tail,'))+_SY1+'t8t::SMEM));attr=true;}t8t::P p{(const uint8_t*)wb.data_ptr(),y.data_ptr<float>(),sq.data_ptr<float>(),tw.data_ptr<float>(),'+_SX213+'<float>(),(const __nv_bfloat16*)pw.data_ptr(),(const __nv_bfloat16*)qw.data_ptr(),al.data_ptr<float>(),be.data_ptr<float>(),(__nv_bfloat16*)hid.data_ptr(),ns.data_ptr<float>(),(unsigned long long*)slots.data_ptr(),(unsigned*)epoch.data_ptr(),(float)peps,(float)qeps,ids.data_ptr<int>(),(const int*)lsd,(int)lsi};'+_SP18+_SY145+r"""cfg.stream="""+_SY4+';cudaLaunchAttribute a[1];a[0].id='+_SP6+r"""a[0"""+_SP8+'=1;cfg.attrs=a;cfg.numAttrs=pdl?1:0;'+_SX9+'fg,t8t::tail,p));}int64_t t8_max_clusters(){'+_SB2+'t8t::tail,'+_SY1+r"""t8t::SMEM));"""+_SP18+_SY145+(_SX185+',&cfg));return n;}\n'))
DL_CPP_SRC+="void t8_tail("+",".join(["torch::Tensor"]*14+["double"]*2+["int64_t","torch::Tensor"]+["int64_t"]*2)+");\nint64_t t8_max_clusters();\n"
EXT_FUNCTIONS+=["t8_tail","t8_max_clusters"]
def _t8_srcs(s):
 t,a=s["moe_tiny_s20.cu"],'if (a.M >= 7)\n'+_SP12+'tiny_finalize_scheduled, a));';assert t.count(a)==1;s["moe_tiny_s20.cu"]=t.replace(a,"if (a.M >= 7) { if (!(a.mode_hi & (1 << 20)))\n"+a[14:]+" }");s["dl_t8tail.cu"]=_T8_CUDA;return s
def _t8_pack(w):
 d=w.device;l=torch.arange(32,device=d).view(32,1,1);q=torch.arange(4,device=d).view(1,4,1);e=torch.arange(2,device=d).view(1,1,2);r=(l//4+8*(q&1)).expand(32,4,2);c=(2*(l%4)+e+8*(q>>1)).expand(32,4,2);return w.contiguous().view(16,4,16,8,32,16).permute(0,3,1,4,2,5)[:,:,:,:,r,c].contiguous().view(torch.uint8).view(-1)
def _t8_prepare(weights,state):
 try:
  if not(DL_TAIL_T8 and _DEV.get("sm90")and _DEV.get("cluster_ok")and state.get("sm")and state["sm"].get("tiny_sf6")):return None
  m=state["ffn_boundary"];m._ensure_cached_weights(torch.bfloat16);w=weights["unpooler"]
  if not(m.jit_selected()and m._post_norm.has_weight and m._pre_norm.has_weight and m._use_residual_gate and m._post_norm_is_input_scale and all(x.numel()==HIDDEN and x.dtype==torch.float32 for x in(m._cc_alpha,m._cc_beta))and m._cc_post_weight.dtype==m._cc_pre_weight.dtype==torch.bfloat16 and tuple(w.shape)==(HIDDEN,D_EXPERT)and int(_EXT.t8_max_clusters())>=16):return None
  z=lambda n,t:torch.zeros(n,dtype=t,device=w.device);return{"wb":_t8_pack(w[:UNPOOL_SLICE].to(torch.bfloat16)),"mod":m,"slots":z(4096,torch.int64),"epoch":z(4,torch.int32)}
 except Exception as x:
  print("[tail-t8] off:",type(x).__name__,x,flush=True)
def _t8_tail(state,stream,ids):
 t,c=state["t8"],_T8T;m=t["mod"];m._ensure_cached_weights(torch.bfloat16);s=stream.contiguous();h=torch.empty((8,HIDDEN),dtype=torch.bfloat16,device=s.device);n=torch.empty((8,HIDDEN),dtype=torch.float32,device=s.device);_EXT.t8_tail(t["wb"],c.pop("y"),c.pop("sq"),c.pop("w"),c.pop("pc"),s,m._cc_post_weight,m._cc_pre_weight,m._cc_alpha,m._cc_beta,h,n,t["slots"],t["epoch"],float(m._post_norm.eps),float(m._pre_norm.eps),int(bool(_DEV.get("pdl_all",False))),c.pop("ids"),c.pop("ld"),c.pop("li"));return h,n,ids
_t8_pp=prepare
def prepare(weights:Weights):
 s=_t8_pp(weights);s["t8"]=_t8_prepare(weights,s);torch.cuda.synchronize();return s
F2_MODE=int(os.environ.get("F2_MODE")or "37")
_F2_I=BG_CUDA_SRC.index("namespace bgr6_pool8 {")
_F2_P8=BG_CUDA_SRC[_F2_I:BG_CUDA_SRC.index(_SY0+'stamp(P p,int s)',_F2_I)]
_F2_CUDA=_SX220+_SB224+_F2_P8+((_SY0+"""stamp(P,int){}
}
namespace f2 {
using namespace bgr6_pool8;
struct FP {P p;const float* xr;const float* W;float* logits;const float* bias;float* tw;int* ids;unsigned* ticket;float mult,scale,eps;int nr,pf;};
"""+_SY0+'pfl2(const void* q){asm volatile("prefetch.global.L2 [%0];"::"l"(q));}\n'+_SY0+r"""go(){""")+_SB3+r"""":::"m"""+_SX45+(('wait_go(int late=0){asm volatile("'+_SY28+'":::"memory");if(!late)go();}\n')+_SB0+'float4 ldw(const float4* q){float4 v;')+_SB10+((('v4.f32 {%0,%1,%2,%3},'+_SP188+'q));return v;}\n')+_SY6+'f2x_ex2(float x){float r;asm("ex2.approx'+_SP192+_SY6+_SB253+_SY6+_SY512+"\n// row: this token's 256 fp32 logits; tw / ids: this token's 8 outputs; the calling warp is converged\n"+_SY0+'f2x_route8(const float* row,const float* bias,float* tw,int* ids,float mult,float scale,float eps){\n constexpr int kEPL=8,kTopK=8,kG=128,kV=2;\n const float kNegInf=-__int_as_float(0x7f800000);\n const int lane=threadIdx.x&31;\n float score[kEPL],biased[kEPL],key[kEPL];int expert[kEPL];'+_SX23+'v=0;v<kV;++v){const int base=v*kG+lane*4;const float4 g=__ldcg('+_SX4+'row+base));\n  score[v*4+0]=g.x;score[v*4+1]=g.y;score[v*4+2]=g.z;score[v*4+3]=g.w;'+_SB21+'j=0;j<4;++j)expert[v*4+j]=base+j;}'+_SX23+'s=0;s<kEPL;++s)score[s]*=mult;'+_SX23+'s=0;s<kEPL;++s)score[s]=f2x_sigmoid(score[s]);'+_SX23+'v=0;v<kV;++v){const float4 b=__ldg('+_SX4+('bias+v*kG+lane*4));\n  biased[v*4+0]=b.x;biased[v*4+1]=b.y;biased[v*4+2]=b.z;biased[v*4+3]=b.w;}'+_SX23+"s=0;s<kEPL;++s)key[s]=biased[s]+score[s];\n // stable odd-even transposition sort (descending): equal keys keep slot order = expert order (tl.argmax's lowest index)"+_SX23+'r=0;r<kEPL;++r){'+_SB21+'i=r%2;i+1<kEPL;i+=2){const bool sw=key[i+1]>key[i];\n   const float k0=sw?key[i+1]:key[i],k1=sw?key[i]:key[i+1];const int e0=sw?expert[i+1]:expert[i],e1=sw?expert[i]:expert[i+1];\n   const float s0=sw?score[i+1]:score[i],s1=sw?score[i]:score[i+1];\n   key[i]=k0;key[i+1]=k1;expert[i]=e0;expert[i+1]=e1;score[i]=s0;score[i+1]=s1;}}\n float sum=0.f,osc=0.f;int oid=0;'+_SX23+'k=0;k<kTopK;++k){\n  float rmax=key[0];'+_SB21+'o=16;o>=1;o>>=1)rmax=fmaxf(rmax,'+_SY25+"rmax,o,32));\n  const bool head=key[0]==rmax;\n  // lowest expert id among the tied heads: lowest non-empty group's ballot, lowest lane in it\n  unsigned owners=0u;"+_SB21+'g=kV-1;g>=0;--g){const unsigned m='+_SY122+'head&&expert[0]/kG==g);owners=(m!=0u)?m:owners;}\n  const int owner=__ffs(owners)-1;\n  const int win='+_SX13+'expert[0],owner);\n  const float sel='+_SX13+'score[0],owner);\n  // tapered pop: exactly the one lane holding the winner advances its head\n  const bool pop=expert[0]==win;'+_SB21+"""s=0;s+1<kEPL;++s)
   if(s+k<=kTopK-2){key[s]=pop?key[s+1]:key[s];expert[s]=pop?expert[s+1]:expert[s];score[s]=pop?score[s+1]:score[s];}
  if(kEPL-1+k<=kTopK-2)key[kEPL-1]=pop?kNegInf:key[kEPL-1];
  sum+=sel;
  if(lane==k){oid=win;osc=sel;}
 }
 if(lane<kTopK)asm volatile("st.release.gpu.global.s32 [%0], %1;"::"l"(ids+lane),"r"(oid):"memory");
 sum+=eps;
 const float inv=f2x_div(scale,sum);
 if(lane<kTopK)tw[lane]=osc*inv;

}

// top-8 of 256 per token (one warp per token, the last router CTA): today's routing_kernel, see ROUTE8_SRC
__device__ __noinline__ void routing(const FP& f){
 const int t=threadIdx.x>>5;
 f2x_route8(f.logits+t*256,f.bias,f.tw+t*8,f.ids+t*8,f.mult,f.scale,f.eps);
}
template<int RR,int PD> """)+_SY0+"""router(const FP& f){
 // RR logit rows per CTA, the two 128-thread halves split the 8 tokens; w and x ring-buffered PD steps ahead
 __shared__ float red[8*RR*4];__shared__ unsigned last;
 const int tid=threadIdx.x,grp=tid>>7,o=tid&127,lane=tid&31,wq=o>>5,r0=blockIdx.x*RR;
 if(blockIdx.x==0&&tid<64)f.ids[tid]=-1;
 const float4* W4="""+_SX4+'f.W)+size_t(r0)*2048+o;\n const float4* X4='+_SX4+('f.xr)+size_t(4*grp)*2048+o;\n if(f.pf&1){'+_SB21+'r=0;r<RR;r++)if(tid*32<8192)pfl2(f.W+size_t(r0+r)*8192+tid*32);}   // router rows into L2 before the wait (immutable)\n float4 w[PD][RR],xv[PD][4];\n'))+_SX386+'  for(int r=0;r<RR;r++)w[s][r]=ldw(W4+r*2048+s*128);\n wait_go(f.pf&4);\n'+_SX386+'  for(int q=0;q<4;q++)xv[s][q]=__ldcg(X4+q*2048+s*128);\n float acc[RR][4];\n'+_SY386+(('  for(int q=0;q<4;q++)acc[r][q]=0.f;'+_SX23+'i=0;i<16;i++){\n  const int cb=i%PD;'+_SB21+'q=0;q<4;q++)\n')+_SP49+'   for(int r=0;r<RR;r++){acc[r][q]=fmaf(w[cb][r].x,xv[cb][q].x,acc[r][q]);acc[r][q]=fmaf(w[cb][r].y,xv[cb][q].y,acc[r][q]);\n    acc[r][q]=fmaf(w[cb][r].z,xv[cb][q].z,acc[r][q]);acc[r][q]=fmaf(w[cb][r].w,xv[cb][q].w,acc[r][q]);}\n  if(i+PD<16){\n'+_SP49+'   for(int r=0;r<RR;r++)w[cb][r]=ldw(W4+r*2048+(i+PD)*128);\n'+_SP49+'   for(int q=0;q<4;q++)xv[cb][q]=__ldcg(X4+q*2048+(i+PD)*128);}\n }\n')+_SY386+(('  for(int q=0;q<4;q++){float v=acc[r][q];\n'+_SP49+('   for(int s=16;s;s>>=1)v+=__shfl_xor_sync(~0u,v,s);\n   if(lane==0)red[(grp*4+wq)*(RR*4)+r*4+q]=v;}\n __syncthreads();\n if(tid<RR*8){const int r=tid>>3,t=tid&7,g2=t>>2,q=t&3;float s=0.f;'+_SB21+"""k=0;k<4;k++)s+=red[(g2*4+k)*(RR*4)+r*4+q];
  f.logits[t*256+r0+r]=s;}
 __threadfence();__syncthreads();
 if(tid==0)last=atomicAdd(f.ticket,1u)==unsigned(f.nr-1);
 __syncthreads();
 if(last){__threadfence();routing(f);if(tid==0)atomicExch(f.ticket,0u);}
 if(f.pf&4)go();
}
template<int PM> """))+_SY0+('pool(const FP& f,const int g,unsigned char* mem){\n P p=f.p;p.M=8;p.K=8192;p.trace=nullptr;\n '+_SX203+'1;\n ')))+_SY140+' const int kb0=0,steps=(p.K/64)/NG,tile0=(g/4)*(p.K/64);\n if constexpr(PM==2){wait_go();if(ti<128)'+_SB36+(('ti/16)*p.N+g*16+ti%16]=__float2bfloat16(0.f);return;}\n if constexpr(PM==1){\n  constexpr int DD=4;Packet z[DD];uint4 xv[DD][2];unsigned acc=0;'+_SB21+'d=0;d<DD;d++)'+_SX219+'\n  wait_go();\n  for(int it=0;it<steps;it+=DD){\n')+_SP49+'   for(int d=0;d<DD;d++){\n  '+_SY354+'(it+d)*NG)*64+16*(lane%4);'+_SP261+'    ')+_SY45+'    acc^=z[d].a.x^z[d].a.y^z[d].a.z^z[d].a.w^z[d].b.x^z[d].b.y^z[d].b.z^z[d].b.w^z[d].c.x^z[d].c.y^z[d].sign^z[d].extra^xv[d][0].x^xv[d][1].w;\n    if(it+d+DD<steps)z[d]=load(p,tile0+ng+(it+d+DD)*NG,t);\n   }\n  }\n  if(ti<128)'+_SB36+'ti/16)*p.N+g*16+ti%16]=__float2bfloat16(acc==0x9e3779b9u?1.f:0.f);\n  return;\n }\n Packet z[D];uint4 xv[D][2];\n '+_SY431+' auto issue=[&](int d,int it){\n  z[d]=load(p,tile0+ng+it*NG,t,head);\n'+_SY447+'  '+_SY45+' };\n #pragma unroll\n'+_SP468+_SY522+_SB447+'  '+_SY45+(((' }\n float acc[MT/8][4]={};\n for(int it=0;it<steps;it+=D){'+_SB21+'d=0;d<D;d++)if(it+d<steps){\n')+_SB265+_SY462+_SP483+'\n  }\n  #pragma unroll\n'+_SP321+_SP280+'}\n'+_SX450+_SX503+'   // packet it+4 into L2\n }\n if(f.pf&4)go();\n float* red=')+_SY9+('mem);'+_SX23+'j=0;j<MT/8;j++)'+_SB21+'r=0;r<4;r++){'))+_SX243+'red[(ng*MT+tok)*20+row]=acc[j][r];}\n __syncthreads();\n for(int i=ti;i<p.M*16;i+=NT){\n  int src=(i/16)*20+i%16;float v=red[src];'+_SB21+'q=1;q<NG;q++)v+=red[q*MT*20+src];\n  '+_SB36+_SX145+' }\n}\ntemplate<int PM,int RR> '+_SB9+'256,3) front'+_SX7+'FP f){\n '+_SY44+'mem[];\n'+_SX321+'else pool<PM>(f,int(blockIdx.x)-f.nr,mem);\n}\n}\nvoid f2_front'+_SX36+_SB202+'count,\n torch::Tensor xr,torch::Tensor W,torch::Tensor logits,torch::Tensor bias,torch::Tensor tw,torch::Tensor ids,torch::Tensor ticket,\n double mult,double scale,double eps,int64_t nr,int64_t mode,int64_t pdl){\n TORCH_CHECK(x.size(0)==8&&x.size(1)==8192&&y.size(0)==8&&y.size(1)==4096&&xr.size(0)==8&&xr.size(1)==8192&&W.size(0)==256&&W.size(1)==8192,"f2_front shape");\n '+_SB186+'&&xr.is_contiguous()&&W.is_contiguous()&&y.is_contiguous()&&(nr==64||nr==128),"f2_front layout");\n f2::FP f{};\n f.p=bgr6_pool8::P{(const uint4*)w.data_ptr(),(const unsigned*)h.data_ptr(),(const uint16_t*)raw.data_ptr(),\n  '+_SY90+(('nullptr,8,4096,8192,1,1};\n f.xr=xr.data_ptr<float>();f.W=W.data_ptr<float>();f.logits=logits.data_ptr<float>();f.bias=bias.data_ptr<float>();\n f.tw=tw.data_ptr<float>();f.ids=ids.data_ptr<int>();f.ticket=(unsigned*)ticket.data_ptr();\n f.mult=(float)mult;f.scale=(float)scale;f.eps=(float)eps;f.nr=(int)nr;f.pf=(int)(mode>>2);mode&=3;\n '+_SP109+'unsigned(nr+256));')+_SB58+'cfg.dynamicSmemBytes=8*8*20*4;\n cfg.stream=')+_SY4+';\n cudaLaunchAttribute at[1];at[0].id='+_SP6+r"""at[0"""+_SP8+'=1;\n cfg.attrs=at;cfg.numAttrs=pdl?1:0;\n auto run=[&](auto k){'+_SX31+',f));};\n if(nr==128){if(mode==1)run(f2::front<1,2>);else if(mode==2)run(f2::front<2,2>);else run(f2::front<0,2>);}\n else{if(mode==1)run(f2::front<1,4>);else if(mode==2)run(f2::front<2,4>);else run(f2::front<0,4>);}\n}\n')
_F2_BIND=_SX24+'void f2_front('+','.join(['torch::Tensor']*14+['double']*3+['int64_t']*3)+');\n'+_SY77+'front",&f2_front);}\n'
_F2_MOD=None
def _f2_build():
 global _F2_MOD
 if _F2_MOD is None:
  load_inline=_s43b_fast_inline;flags=["-O3","-std=c++20",_SP37,"-Xcompiler=-fno-gnu-unique","-Xptxas=-v"];_F2_MOD=load_inline(name="fuse2x_"+hashlib.sha1((_F2_CUDA+str(flags)).encode()).hexdigest()[:12],cpp_sources=_F2_BIND,cuda_sources=_F2_CUDA,extra_cuda_cflags=flags,extra_cflags=["-O3","-fno-gnu-unique"],with_cuda=True)
 return _F2_MOD
_f2_parent_build=_build
def _build():
 _f2_build();return _f2_parent_build()
def _f2_front(h,hr,state):
 if P4_ON:
  assert _DEV.get("pdl_all")and state["sm"]["tiny_sf6"]and sm_tiny_ok(8,state["sm"]);_P4.update(active=True,p=state["f2"]["p"],ss=state["f2"]["p4_ss"],w=state["pre_w1"])
 f,bg=state["f2"],state["bf"]["bg"];pk,ids=bg["pool8"],state["v1e_ids"];p=f["p"];logits=f["logits"];tw=f["tw"];_V1E["armed8"]=bool(DL_V1E8 and _DEV.get("sm90")and _DEV.get("pdl_all"));_V1E["ptr"]=ids.data_ptr();_F2_MOD.front(pk["data"],pk["header"],pk["raw"],h.contiguous(),p,bg["empty_f"],pk["count"],hr.contiguous(),state["router32"],logits,f["bias"],tw,ids,f["ticket"],ROUTER_MULTIPLIER,1.0,ROUTE_EPS,128 if F2_MODE&32 else 64,((F2_MODE-1)&3)|(F2_MODE&28),int(bool(_DEV.get("pdl_all"))));return p,tw,ids
_f2_pp=prepare
def prepare(weights:Weights):
 s=_f2_pp(weights)
 try:
  ok=(_F2_MOD is not None and _DEV.get("sm90")and(s["bf"].get("bg")or{}).get("pool8")is not None and s.get("router32")is not None and s.get("v1e_ids")is not None);s["f2"]={"ticket":torch.zeros(4,dtype=torch.int32,device=s["v1e_ids"].device),"logits":torch.zeros((8,N_EXPERTS),dtype=torch.float32,device=s["v1e_ids"].device),"p":torch.zeros((8,s["bf"]["bg"]["pool8"]["count"].numel()*16),dtype=torch.bfloat16,device=s["v1e_ids"].device),"tw":torch.zeros((8,TOP_K),dtype=torch.float32,device=s["v1e_ids"].device),"bias":s["routing"].expert_bias.float().contiguous()}if ok else None
 except Exception as x:
  print("[fuse2] off:",type(x).__name__,x,flush=True);s["f2"]=None
 torch.cuda.synchronize()
 if P4_ON and s.get("f2")is not None:
  s["f2"]["p4_ss"]=torch.empty((8,256),dtype=torch.float32,device=s["f2"]["p"].device)
 return s
def _r6_s9(src):
 def rep(s,old,new,n=None):
  c=s.count(old);assert c>=1 and(n is None or c==n),("ring6 anchor",old[:72],c,n);return s.replace(old,new)
 g='"S9 active helper reader");';assert src.count(g)==1;at=src.index("\n",src.index(g));src=(src[:at]+'\nconstexpr int R6_XOFF = ITEM_CODE_BYTES + SC_ITEM_BYTES;   // ring6: x rows after the stage\'s in-place scale area\nstatic_assert(R6_XOFF == 20480 && R6_XOFF > ITEM_BYTES, "ring6 stage layout");\n'+src[at:])
 for f in("lb1","lb4","lb2"):
  src=rep(src,"o.%s = (uint32_t)(ITEM_BYTES + "%f,"o.%s = (uint32_t)(R6_XOFF + "%f)
 src=rep(src,"sub * (STAGE / PAIR) + ITEM_BYTES","sub * (STAGE / PAIR) + R6_XOFF");src=rep(src,_SX205,"cp_async16(sbase + R6_XOFF + ");src=rep(src,_SY194,"const uint32_t rows = st + R6_XOFF");src=rep(src,"sc0 + s * (PAIR * SC_ITEM_BYTES)), o, acc);","smem0 + s * STAGE + ITEM_CODE_BYTES), o, acc);");src=rep(src,_SP168,_SY130+'/ 2 + ITEM_CODE_BYTES), o, acc);');src=rep(src,_SB479+_SB53+_SX159+'const uint4 b = lds128_a(src + grp * 16);\n',('const uint32_t dst = src;   // ring6: expanded in place: every lane loads its packed words before any lane stores\nuint4 r6b[4];\n'+_SX0+'q = 0; q < 4; ++q)\n'+_SY155+'" : "=r"(r6b[q].x), "=r"(r6b[q].y), "=r"(r6b[q].z), "=r"(r6b[q].w) : "r"(src + (q * 32 + lane) * 16) : "memory");\n__syncwarp();\n'+_SB53+_SX159+'const uint4 b = r6b[q];\n'));src=rep(src,_SX127+_SP355,(_SX127+'R6_XOFF + (size_t)nmax * RB)'));src=rep(src,': PAIR * ('+_SB126+'RB);',": PAIR * (R6_XOFF + (int)nmax * RB);");src=rep(src,"(MOE_HELPER ? stages * PAIR * SC_ITEM_BYTES : 0)","0");assert "sc0 + (s * PAIR" not in src and "SC_ITEM_BYTES : 0))" not in src;return src
DL_R6=int(os.environ.get("DL_R6")if os.environ.get("DL_R6")is not None else "1")
R6_NMAX=24
_R6_PLANS={}
def _r6_plan(M):
 if M not in _R6_PLANS:
  nmax=min(R6_NMAX,((M+7)//8)*8);R=M*TOP_K;tables=((R+15)&~15)+4*((R+7)&~7)+3*8*8;per_cta=min(_DEV["sm_limit"],_DEV["sm_per_sm"]//2-1024)-_DEV["sm_static"];stages=max([st for st in range(1,SM_MAX_STAGES+1)if st*(20480+nmax*272)+tables<=per_cta]or[0]);_R6_PLANS[M]=(nmax,stages,2*_DEV["sm_sms"])if stages>=3 and 2*_DEV["sm_sms"]<=SM_MAX_GRID else None
 return _R6_PLANS[M]
S9_CUDA_SRC=_r6_s9(S9_CUDA_SRC)
_F1_DEV=('\n'+_SX517+(_SP86+'f1_last[2];\n'))
_F1_TE=_SY0+_SB279+_SP305
_F1_SIG=_SP305
_F1_REPL=[('__syncwarp();\nint old = 0;\n'+_SP472+_SX519,("""__syncwarp();
consumer_bar();
if (w == (id.gid & (NWARP - 1)) && lane == 0) {
const int o_ = atom_add_acq_rel(args.part_cnt + id.gid * NCONS, items);
const int l_ = (o_ + items == KCH) ? 1 : 0;
if (l_) args.part_cnt[id.gid * NCONS] = 0;
f1_last[tseq & 1] = l_;
"""+_SP61+('int old = '+_SX13+' f1_last[tseq & 1], 0);\nif (!old) return;\n')),2),('if (lane == 0) args.part_cnt[pslot] = 0;\n}\n','}\n',2),(_SX95+'if (lane == 0 && te_last_arrival(',_SB318+'if (lane == 0 && te_last_arrival(',4)]
def _f1_ticket(s):
 i=s.index(_F1_TE);s=s[:i]+_F1_DEV+s[i:];j=s.index(_F1_SIG);head,tail=s[:j],s[j:]
 for old,new,n in _F1_REPL:
  assert tail.count(old)==n,('F1 anchor',old[:60],tail.count(old));tail=tail.replace(old,new)
 return head+tail
S9_CUDA_SRC=_f1_ticket(S9_CUDA_SRC)
Q9_CUDA_SRC=_f1_ticket(Q9_CUDA_SRC)
def _s9e16(src):
 def one(s,old,new,n=1):
  assert s.count(old)==n,("E32 anchor",old[:90],s.count(old));return s.replace(old,new)
 src=one(src,_SB94+_SP260,((_SX352+";   // h1chain E32 (decode_end E16 on s9me): each route's id polled in the ids loop (sentinel -1), before the PDL wait\n")+_SB94+'int e16_v;\nif (e16) {\nlong long t0;\n'+_SB27+'" : "=l"(t0));\nwhile (true) {\n'+_SP21+_SB313+'\nif (e16_v >= 0) break;\nlong long t1;\n'+_SB27+'" : "=l"(t1));\nif (t1 - t0 > 200000LL) { '+_SX6+' '+_SP21+_SB313+" break; }   // the routing grid has completed: today's ordering, never a trap\n__nanosleep(32);\n}\nif (blockIdx.x == 0 && args.xn != nullptr) reinterpret_cast<int*>(args.xn)[r] = e16_v;"+_SY313+'} else e16_v = __ldg(args.topk_ids + r);\nconst uint8_t l = local_of(e16_v ^ alter, start);\n'));src=one(src,_SP94+_SB93,(_SP94+_SB93+_SB501+'   // h1chain E32: sentinel for the next call\n'));return src
for _old,_new in((_SX69+_SP317+_SB282+'DL_PDL_ENTRY();',((_SB77+',int PRODUCERS,int FA=0>\n')+_SP317+_SB282+'if constexpr((FA&1)==0){DL_PDL_ENTRY();}')),(_SX10+'%0;" :: "n"(80));\n#endif\n'+_SP152+'while(xu_pending) {',(_SX10+'%0;" :: "n"(80));\n#endif\nbool fa_waited=false;\n'+_SP152+'while(xu_pending) {')),(_SB272+_SY279,(_SB272+'if constexpr((FA&1)!=0){if(remaining && !fa_waited){DL_PDL_WAIT_ONLY();fa_waited=true;}}   // fixedattn: first qkv read\n'+_SY279)),(_SB14+'120;");\n#endif\n'+_SP152+'while(xu_pending) {',(_SB14+'120;");\n#endif\nif constexpr((FA&1)!=0){DL_PDL_WAIT_ONLY();if(tid==0){DL_PDL_TRIGGER_ONLY();}}   // fixedattn: consumers wait before the query\n'+_SP152+'while(xu_pending) {')),((_SP486+_SP46+'{'+_SP9+_SY1+(_SP128)),('auto kern=xu_raw_query_pipeline_kernel<1,4,false,128,1>;\n'+_SP46+'{'+_SP9+_SY1+(_SP128))),(((_SY52+'>\n')+_SY451),(_SY52+',int FA=0>\n'+_SP5+'512,1) void kernel'+_SX7+'Params p,bool reuse_meta) { if constexpr(FA==0){DL_PDL_ENTRY();}')),('  } else {\n'+_SX275,('  } else {\n    if constexpr(FA!=0){DL_PDL_WAIT_ONLY();}   // fixedattn: qprep reads the qkv\n'+_SX275)),(_SB154+_SY1+_SX8+'    configured=true;',(_SB154+_SY1+_SX8+_SP281+_SY1+_SX8+'    configured=true;')),(_SX472,_SB456),(_SB271+_SY4+'));',('  if(page==1 && hkv==2 && hq==16) {   // fixedattn: PDL edge to the qkv GEMM (verifykb has no inter-CTA wait: cooperative launch not needed)\n    cudaLaunchConfig_t fa_cfg{};fa_cfg.gridDim=dim3(sm_count);fa_'+_SX76+'fa_cfg.dynamicSmemBytes=verifykb_m218::SMEM_BYTES;fa_cfg.stream='+_SY4+';\n    cudaLaunchAttribute fa_attr[1];fa_attr[0].id='+_SP6+'fa_attr[0'+_SP8+'=1;fa_cfg.attrs=fa_attr;fa_cfg.numAttrs=1;\n    '+_SY103+'KernelExC(&fa_cfg,entry,args));\n  } else\n'+_SB271+_SY4+'));')),):
 assert AT_CUDA_SRC.count(_old)==1,_old[:90];AT_CUDA_SRC=AT_CUDA_SRC.replace(_old,_new)
del _old,_new
for _old,_new in(('if(tid==0){'+_SX11+' 1;"::"r"(rbar):"memory");',('unsigned r2e=0u;int r2st=0,r2ia=0,r2ib=0;if(tid==0){'+_SX11+' 1;"::"r"(rbar):"memory");')),(_SP469+_SX22+'":::"memory");',((_SX350+'":"=r"(r2e):"l"(p.epoch):"memory");}if(warp==0){r2st=p.lsd?*p.lsd:p.lsi;')+_SP21+'":"=r"(r2ia):"l"(p.ids+lane):"memory");'+_SP21+'":"=r"(r2ib):"l"(p.ids+lane+32):"memory");}'+_SX22+'":::"memory");')),('const int st=p.lsd?*p.lsd:p.lsi;int ia,ib;do{'+_SP21+_SP489+_SP21+_SB499,('const int st=r2st;int ia=r2ia,ib=r2ib;while(ia<0){'+_SP21+'":"=r"(ia):"l"(p.ids+lane):"memory");}while(ib<0){'+_SP21+'":"=r"(ib):"l"(p.ids+lane+32):"memory");}__syncwarp();')),(_SB314,'if(lane==0)ln=__popc(ma)+__popc(mb);}if(tid==0)tag=r2e+1u;__syncthreads();'),):
 assert _T8_CUDA.count(_old)==1,_old[:90];_T8_CUDA=_T8_CUDA.replace(_old,_new)
del _old,_new
TPF_G=int(os.environ.get("TPF_G")or "1")
TPF_G_CTAS,TPF_G_BLK,TPF_G_TAKE=64,65536,16384
_TPF={}
_TPF_SIDE_CUDA=(_SB139+(('stdint>\nnamespace tpf {\n'+_SB0+('long long gt() { long long t; '+_SB27+("""" : "=l"(t)); return t; }
__global__ void side(const uint8_t* base, long long bytes, const void* ids, const int* ls, long long ebytes, long long* st, int i64,
long long blk, long long take) {
if (threadIdx.x != 0) return;
if (st) st[2 * blockIdx.x] = gt();
const uint8_t* b = base;
if (ids) {
const int start = ls ? __ldcg(ls) : 0;
int e0 = -1;
for (int k = 0; k < 8 && e0 < 0; ++k) {
const int id = i64 ? (int)__ldc"""+_SB50+'long long*>(ids) + k) : __ldc'+_SB50+"""int*>(ids) + k);
const int l = (id - start) & 255;
if (l < 32) e0 = l;
}
if (e0 < 0) return;
b += (long long)e0 * ebytes;
}
const int nparts = gridDim.x, part = blockIdx.x;
if (blk > 0) {
for (long long i = part; i * blk < bytes; i += nparts) {
const long long o0 = i * blk, o1 = (o0 + take < bytes) ? o0 + take : bytes;
""")))+_SB369+"""}
if (st) st[2 * blockIdx.x + 1] = gt();
return;
}
const long long per = ((bytes + nparts - 1) / nparts + 127) & ~127LL;
const long long o0 = per * part, o1 = (o0 + per < bytes) ? o0 + per : bytes;
"""+_SB369+"""if (st) st[2 * blockIdx.x + 1] = gt();
}
}
void tpf_side(int64_t base, int64_t bytes, int64_t ids, int64_t ls, int64_t ebytes, int64_t nctas, int64_t st, int64_t i64,
int64_t blk, int64_t take) {
tpf::side<<<(unsigned)nctas, 32, 0, """)+_SY4+('>>>((const uint8_t*)base, (long long)bytes,\n(const void*)ids, (const int*)ls, (long long)ebytes, (long long*)st, (int)i64, (long long)blk, (long long)take);\n'+_SY20))
_TPF_SIDE_BIND=(_SX24+('void tpf_side('+_SY82+_SY82+_SY82+'int64_t);\n'+_SY77+'side",&tpf_side);}\n'))
_TPF_MOD=None
def _tpf_mod():
 global _TPF_MOD
 if _TPF_MOD is not None:
  return _TPF_MOD
 load_inline=_s43b_fast_inline;major,minor=torch.cuda.get_device_capability();arch="90a" if(major,minor)==(9,0)else str(major)+str(minor);flags=["-O3","-std=c++20","-gencode=arch=compute_"+arch+",code=sm_"+arch,"-Xcompiler=-fno-gnu-unique"];name="t1tailpf_"+hashlib.sha1((_TPF_SIDE_CUDA+str(flags)).encode()).hexdigest()[:12];_TPF_MOD=load_inline(name=name,cpp_sources=_TPF_SIDE_BIND,cuda_sources=_TPF_SIDE_CUDA,extra_cuda_cflags=flags,extra_cflags=["-O3","-fno-gnu-unique"],with_cuda=True);return _TPF_MOD
_tpf_parent_build=_build
def _build():
 try:
  return _tpf_parent_build()
 finally:
  if TPF_G:
   _tpf_mod()
def _tpf_after_qkv(T,state):
 if not(TPF_G and T==8 and _DEV.get("sm90")):
  return
 pk=(state["bf"].get("bg")or{}).get("pool8")
 if state.get("f2")is None or pk is None:
  return
 d=pk["data"];nb=(d.numel()*d.element_size())&~15;main=torch.cuda.current_stream();side=state.get("router_stream")or state["side_stream"];side.wait_stream(main)
 with torch.cuda.stream(side):
  _tpf_mod().side(d.data_ptr(),nb,0,0,0,TPF_G_CTAS,0,0,TPF_G_BLK,TPF_G_TAKE)
 _TPF["fork"]=side
_tpf_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _TPF["fork"]=None;out=_tpf_prev_kernel_fn(data,state);side=_TPF.pop("fork",None)
 if side is not None:
  torch.cuda.current_stream().wait_stream(side)
 return out
_EVF1_POL='0x12F0000000000000ull'
_EVF1_LD4=((_SB10+(_SY79+':'+_SX25+'):"l"(p));')),(_SB10+('L2::cache_hint.v4.b32 {%0,%1,%2,%3},[%4],%5;":'+_SX25+'):"l"(p),"l"('))+_EVF1_POL+'));')
_EVF1_LD1=(_SB10+'b32 %0,[%1];":"=r"(v):"l"(p));',(_SB10+'L2::cache_hint.b32 %0,[%1],%2;":"=r"(v):"l"(p),"l"(')+_EVF1_POL+'));')
_EVF1_CC=('uint2 cc=__ldg('+_SX5+'2*>(q+256)+tid);',('uint2 cc;'+_SY15+'nc.L2::cache_hint.v2.u32 {%0,%1},[%2],%3;":"=r"(cc.x),"=r"(cc.y):"l"('+_SX5+'2*>(q+256)+tid),"l"(')+_EVF1_POL+'));')
_EVF1_BULK=(((_SP29)+_SX57+'], %2, [%3];"\n'),('asm volatile("{.reg .b64 t1p;'+_SB49+_SB352+_SX105+' [%1], %2, [%3],t1p;}"\n'))
def _evf1_seg(s,start,end,edits):
 i=s.index(start);j=s.index(end,i+len(start))if end else len(s);seg=s[i:j]
 for old,new in edits:
  assert seg.count(old)==1,("evf1 anchor",start[:48],old[:64],seg.count(old));seg=seg.replace(old,new)
 return s[:i]+seg+s[j:]
def _evf1_srcs(srcs):
 out=dict(srcs);b=out["bfm_small.cu"]
 for k in(0,2,4):
  b=_evf1_seg(b,"namespace bfm_core_%d {"%k,'extern "C" int bfm_run_%d('%k,[_EVF1_LD4,_EVF1_LD1,_EVF1_CC])
 out["bfm_small.cu"]=b;out["bg_small.cu"]=_evf1_seg(out["bg_small.cu"],"namespace bgr5wide {","void round5_tail_run(",[_EVF1_LD4]);out["dl_ores.cu"]=_evf1_seg(out["dl_ores.cu"],"namespace ores {",None,[_EVF1_BULK]);out["dl_glue.cu"]=_evf1_seg(out["dl_glue.cu"],('template <int ROWS, int MT, int NT = 256>\n'+_SB9+'NT, 8) router_f32_sm('),_SY507,[_EVF1_BULK]);return out
_evf1_prev_srcs=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 return _evf1_srcs(_evf1_prev_srcs(srcs))
_H17C_NATIVE_SOURCES=(BF_CUDA_SRC,BF_CPP_SRC,S9_CUDA_SRC,DL_CUDA_SRC.replace(_SX195+'7)',_SX195+'6)'))
def _h17c_s9_fold(src):
 def rep(a,b):
  nonlocal src;assert src.count(a)==1,("h17c s9 fold",a[:80],src.count(a));src=src.replace(a,b)
 rep("__shared__ int sync_flag;\n","__shared__ int sync_flag;\n__shared__ float h17c_pf_rt[32];\n");rep(_SP265,(_SP265+'if(args.pre_w!=nullptr){\nasm volatile("'+_SY28+('"::: "memory");\nfor(int t=tid;t<M;t+=NWARP*32)h17c_pf_rt[t]=rsqrtf(__ldc'+_SB50+'float*>(args.pre_w)+t)*(1.f/H)+args.pre_eps);\nconsumer_bar();\n}\n')));anchor='#if MOE_S2 && !MOE_WIDE\n'+_SY465;rep(anchor,('if(args.pre_w!=nullptr && id.phase==0){\n'+_SP0+"""nt=0;nt<NTMAX;++nt)if(nt<NT){
const int tok=nt*8+2*(lane&3);
const float r0=tok<sl.n?h17c_pf_rt[route_tok[sl.route0+tok]]:0.f;
const float r1=tok+1<sl.n?h17c_pf_rt[route_tok[sl.route0+tok+1]]:0.f;
acc[nt][0]*=r0;acc[nt][2]*=r0;acc[nt][1]*=r1;acc[nt][3]*=r1;
}}
""")+anchor);return src
S9_CUDA_SRC=_h17c_s9_fold(S9_CUDA_SRC)
def _h17c_fold_source(src):
 def rep(a,b,n=1):
  nonlocal src;assert src.count(a)==n,("h17c fold",a[:80],src.count(a));src=src.replace(a,b)
 rep("int cap,cl,smj,pre2,ur;\n};","int cap,cl,smj,pre2,ur;\nconst float* pf_g; float* pf_rsum;\n};\n"+(r"""
"""+_SY0+'h17c_pf_fold(const P& p,float4& v,int i,int g) {\n    if(p.pf_rsum==nullptr)return;\n    float s=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;\n    const unsigned mask=__activemask();\n    '+_SP123+'8);'+_SP123+'4);\n    '+_SP123+'2);'+_SP123+'1);\n    if((threadIdx.x&15)==0)atomicAdd(p.pf_rsum+i/64,s);\n    const float4 w=__ldg('+_SX4+'p.pf_g+g*64+i%64));\n    v.x*=w.x;v.y*=w.y;v.z*=w.z;v.w*=w.w;\n}\n'));rep('__nv_bfloat162 a='+_SP3+'v.x*.0625f,v.y*.0625f),b='+_SP3+'v.z*.0625f,v.w*.0625f);\n',('v.x*=.0625f;v.y*=.0625f;v.z*=.0625f;v.w*=.0625f;h17c_pf_fold(p,v,i,g);\n__nv_bfloat162 a='+_SP3+'v.x,v.y),b='+_SP3+'v.z,v.w);\n'),2);rep(_SY213+') {\nusing namespace comp12;',(_SY213+','+_SY40+'pf_g,'+_SY40+'pf_rsum) {\nusing namespace comp12;'));rep(_SY267,(_SY267+_SX353+_SY5+'32&&pf_rsum->'+_SY5+'32&&p.M<=32);'+_SP520));return src
BF_CUDA_SRC=_h17c_fold_source(BF_CUDA_SRC)
_h17c_decl='void crs_run('+_SY27+'torch::Tensor,int64_t);'
assert BF_CPP_SRC.count(_h17c_decl)==1
BF_CPP_SRC=BF_CPP_SRC.replace(_h17c_decl,_h17c_decl[:-2]+_SX309)
_H17C_FOLD_SOURCES=(BF_CUDA_SRC,BF_CPP_SRC,S9_CUDA_SRC,DL_CUDA_SRC)
_H17C_S9=None
def _h17c_s9_source(src):
 source=_s9e16(src);a="if(args.pre_w!=nullptr){\nasm volatile";b="if(args.pre_w!=nullptr && id.phase==0){";assert source.count(a)==source.count(b)==1;source=source.replace(a,"{\nasm volatile").replace(b,"if(id.phase==0){");assert source.count(_SX282)==1;source=source.replace(_SX282,"constexpr int NTMAX = 3;");source=source.replace("run_range<4>","run_range<3>");return source
def _h17c_s9_build():
 global _H17C_S9
 if _H17C_S9 is not None:return _H17C_S9
 from torch.utils.cpp_extension import load,_get_build_directory;source=_h17c_s9_source(S9_CUDA_SRC);functions=[f for f in EXT_FUNCTIONS if f.startswith("s9me_")];bind=_SX24+S9_CPP_SRC+_SX290+"".join('m.def("'+f+'",&'+f+');\n' for f in functions)+"}\n";flags,_=_arch_flags();flags=flags+["-DSGL_CUDA_ARCH=900"];name="h17c_fold_"+hashlib.sha1((source+bind+str(flags)).encode()).hexdigest()[:12];directory=_get_build_directory(name,False);paths=[]
 for filename,text in(("fold.cu",source),("bind.cpp",bind)):
  path=os.path.join(directory,filename);_write_if_changed(path,text);paths.append(path)
 _H17C_S9=load(name=name,sources=paths,extra_cflags=["-O3","-fno-gnu-unique"],extra_cuda_cflags=flags+["-Xcompiler","-fno-gnu-unique"],with_cuda=True);return _H17C_S9
class _H17cFoldExtension:
 def __init__(self,native,fold):self.native,self.fold=native,fold
 def __getattr__(self,name):return getattr(self.native,name)
 def s9me_stream(self,*args):
  return(self.fold if args[-3]is not None and args[18]<=24 else self.native).s9me_stream(*args)
 def s9me_set_l2pf(self,*args):
  self.native.s9me_set_l2pf(*args);self.fold.s9me_set_l2pf(*args)
_h17c_parent_build=_build
def _build():
 global _EXT;ready=False
 try:
  result=_h17c_parent_build();ready=True
 finally:
  if _EXT is not None and not isinstance(_EXT,_H17cFoldExtension):
   side=_h17c_s9_build()
   if ready:side.s9me_init()
   _EXT=_H17cFoldExtension(_EXT,side)
 return _EXT
def _h17c_layout(state):
 zero=state["h17c_zero"];state["h1_y"]=zero[:32*N_EXPERTS].view(32,N_EXPERTS);state["pf_rsum"]=zero[32*N_EXPERTS:];return state
_h17c_parent_prepare=prepare
def prepare(weights):
 state=_h17c_parent_prepare(weights);state["h17c_zero"]=torch.zeros(32*(N_EXPERTS+1),device=weights["qkv_gate"].device,dtype=torch.float32);return _h17c_layout(state)
_h17c_parent_kernel=kernel_fn
def kernel_fn(data,state):
 _h17c_layout(state);return _h17c_parent_kernel(data,state)
BF_CUDA_SRC,BF_CPP_SRC,S9_CUDA_SRC,DL_CUDA_SRC=_H17C_NATIVE_SOURCES
def _h17c_s9_build():
 global _H17C_S9
 if _H17C_S9 is not None:return _H17C_S9
 from torch.utils.cpp_extension import load,_get_build_directory;from sglang.kernels.jit.utils.compile.paths import DEFAULT_INCLUDE,KERNEL_PATH;import tvm_ffi.libinfo;includes=list(DEFAULT_INCLUDE)+[str(KERNEL_PATH/"csrc"),tvm_ffi.libinfo.find_include_path(),tvm_ffi.libinfo.find_dlpack_include_path()];bf,cpp,s9,dl=_H17C_FOLD_SOURCES;sources={"fold.cu":_h17c_s9_source(s9),"bf16_proj.cu":bf,"dl_glue.cu":dl};functions=[f for f in EXT_FUNCTIONS if f.startswith("s9me_")]+["crs_run","bf_set_pdl2_host","dl_boundary"];functions+=[f.replace("s9me_","s9lh_",1)for f in functions if f.startswith("s9me_")];bind=_SX24+cpp+S9_CPP_SRC+S9_CPP_SRC.replace("s9me_","s9lh_")+DL_CPP_SRC+_SX290+"".join('m.def("'+f+'",&'+f+');\n' for f in functions)+"}\n";flags,_=_arch_flags();flags=flags+["-DSGL_CUDA_ARCH=900"];name="h17c_fold_native_"+hashlib.sha1(("".join(sources.values())+bind+str(flags)).encode()).hexdigest()[:12];directory=_get_build_directory(name,False);paths=[]
 for filename,text in list(sources.items())+[("bind.cpp",bind)]:
  path=os.path.join(directory,filename);_write_if_changed(path,text);paths.append(path)
 _H17C_S9=load(name=name,sources=paths,extra_cflags=["-O3","-fno-gnu-unique"],extra_cuda_cflags=flags+["-Xcompiler","-fno-gnu-unique"],extra_include_paths=includes,extra_ldflags=["-lcublasLt"],with_cuda=True);return _H17C_S9
class _H17cNativeFoldExtension(_H17cFoldExtension):
 def crs_run(self,*args):
  if len(args)==8:return self.native.crs_run(*args)
  if args[-1]is None:return self.native.crs_run(*args[:-2])
  return self.fold.crs_run(*args)
 def bf_set_pdl2_host(self,*args):
  self.native.bf_set_pdl2_host(*args);self.fold.bf_set_pdl2_host(*args)
 def dl_boundary(self,*args):
  if args[-1]is not None and args[-1].numel()>8192:return self.fold.dl_boundary(*args)
  return self.native.dl_boundary(*args)
_H17cFoldExtension=_H17cNativeFoldExtension
_h17c_source_pf_eligible=_pf_eligible
def _pf_eligible(T,L,state):
 if T>16 and(not DL_R6 or T in DL_MOE_PLAN or _r6_plan(T)is None):return False
 return _h17c_source_pf_eligible(T,L,state)
_SGO_CUDA=("""// s_gemm_o: full-K O projection. Own o256_single/v10 lineage; packed
// immutable W uses a single 8-KiB bulk per stage, X uses 2-D TMA.
// packed BF16 [N/64,16,64,64]: dst[row,c ^ ((row&7)*8)] = W[row,c].
// Flags: 1 PDL edges + two W stages before wait; 2 timing-only no MMA;
// 4 raw W through 2-D TMA (same-binary copy control).
#include <cuda.h>
"""+_SX54+_SB26+_SP229+_SP138+'#include <cstdint>\n\nnamespace sgo {\nconstexpr int THREADS = 160, K = 1024, N = 8192, KSTEPS = 16;\n'+_SB0+'unsigned sa'+_SP79+'(unsigned)'+_SY39+'; '+_SP16+'init(unsigned p, int n) {\n  '+_SX11+'%1;" :: "r"(p), "r"(n) : "m'+_SY3+'expect(unsigned p, int n) {\n  '+_SY13+'[%0],%1;" :: "r"(p), "r"(n) : "m'+_SY3+'wait(unsigned p, int phase) {\n  unsigned done;\n  do { '+_SX29+'q; mbarrier.try_wait.parity'+_SY126+'b64 q,[%1],%2; selp.u32 %0,1,0,q;}"\n       : "=r"(done) : "r"(p), "r"(phase) : "memory"); } while (!done);\n'+_SP16+'arrive(unsigned p) {\n  asm volatile("mbarrier.arrive.relaxed.cta'+_SX627+'p) : "m'+_SY3+'copy2d(unsigned'+_SB115+'unsigned bar, int k, int row) {\n  '+_SP29+'.tensor.2d'+_SP329+' [%0],[%1,{%3,%4}],[%2];"\n       :: "r"(dst), "l"(map), "r"(bar), "r"(k), "r"(row) : "m'+_SY3+'copyw(unsigned dst, const __nv_bfloat16* src, unsigned bar) {\n  '+_SP29+_SP329+' [%0],[%1],8192,[%2];"\n       :: "r"(dst), "l"(src), "r"(bar) '+_SB44+'64_t desc(unsigned a) {\n  return uint64_t((a & 0x3ffffu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n'+_SP16+'wgfence() { '+_SY110+' ::: "memory"); '+_SP16+_SP516+'template<int C> '+_SY0+'wgwait() { '+_SX62+'%0;" :: "n"(C) : "memory"); }\ntemplate<int TOK> struct Mma;\ntemplate<> struct Mma<128> {\n  '+_SB0+'static void run(float (&d)[64], uint64_t a, uint64_t b) {\n'+_SX317+' '+_SB22+'128k16.f32.bf16.b'+_SP104+_SY48+'},%64,%65,p,1,1,0,0;}"\n      '+_SP176+_SY352+' : "l"(a), "l"(b));\n  }\n};\ntemplate<> struct Mma<256> {\n  '+_SB0+'static void run(float (&d)[128], uint64_t a, uint64_t b) {\n'+_SX317+' '+_SB22+'256k16.f32.bf16.b'+_SP104+_SY48+_SB626+'%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},%128,%129,p,1,1,0,0;}"\n      '+_SP176+_SY352+',"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(a), "l"(b));\n  }\n};\n\n'+_SB67+'>\n'+_SP5+'THREADS, 1) void kernel(\n    '+_SP333+'weight_map,\n    '+_SP333+'input_map,\n    const __nv_bfloat16* packed, __nv_bfloat16* output, int flags) {'+_SB8+'  constexpr int SLOT = (64 + TOK) * 128, RING = ST * SLOT;\n  '+_SX193+"""024) unsigned char mem[];
  const unsigned base = sa(mem), full = base + RING, empty = full + ST * 8;
  const int tid = threadIdx.x, lane = tid & 31, nt = blockIdx.x;
  const bool pdl = (flags & 1) != 0, transport = (flags & 2) != 0, raww = (flags & 4) != 0;
  if (tid == 128) {
"""+_SY2+'for (int j = 0; j < ST; ++j) { init(full + j * 8, 1); init(empty + j * 8, 1); expect(full + j * 8, SLOT); }\n    '+_SP17+'" ::: "memory");\n    if (pdl) '+_SB3+'" ::: "memory");\n  }\n'+_SX21+'  float acc[TOK / 2];\n  if (tid < 128) {\n'+_SY2+'for (int j = 0; j < TOK / 2; ++j) acc[j] = 0.f;\n#pragma unroll 1\n    for (int step = 0; step < KSTEPS; ++step) {\n      const int slot = step % ST;\n'+_SP284+'\n      const unsigned a = base + slot * SLOT, b = a + 8192;\n      if (!transport) {\n        wgfence();\n'+_SY2+'    for (int kk = 0; kk < 4; ++kk) Mma<TOK>::run(acc, desc(a + kk * 32), desc(b + kk * 32));\n        commit();\n      }\n      wgwait<1>();\n      '+_SB12+',128;" ::: "memory");\n      if (step > 0 && tid == 0) arrive(empty + ((step - 1) % ST) * 8);\n    }\n    wgwait<0>();\n'+_SY2+"""for (int j = 0; j < TOK / 2; ++j) asm volatile("" : "+f"(acc[j]) :: "memory");
  } else {
    if (tid == 128) {
      const int pre = pdl ? 2 : 0;
      for (int j = 0; j < pre; ++j) {
        const unsigned dst = base + j * SLOT;
        if (raww) copy2d(dst, &weight_map, full + j * 8, j * 64, nt * 64);
"""+_SY343+'j) * 4096, full + j * 8);\n      }\n      // X is a predecessor output; no input TMA request is issued before this wait.\n      if (pdl) '+_SX6+"""
#pragma unroll 1
      for (int step = 0; step < KSTEPS; ++step) {
        const int slot = step % ST;
        const unsigned dst = base + slot * SLOT, bar = full + slot * 8;
        if (step >= ST) { wait(empty + slot * 8, ((step / ST) - 1) & 1); expect(bar, SLOT); }
        if (step >= pre) {
          if (raww) copy2d(dst, &weight_map, bar, step * 64, nt * 64);
  """+_SY343+"""step) * 4096, bar);
        }
        copy2d(dst + 8192, &input_map, bar, step * 64, 0);
      }
    }
  }
  // All operand reads and producer writes retire before the ring is reused.
"""+_SX21+'  if (tid < 128) {\n    auto* staged = '+_SB19+'mem);\n    const int col = (tid >> 5) * 16 + (lane >> 2);\n'+_SY2+'for (int j = 0; j < TOK / 8; ++j) {\n      const int row = j * 8 + 2 * (lane & 3);\n      staged[row * 72 + col] = '+_SB5+'acc[4 * j]);\n      staged[(row + 1) * 72 + col] = '+_SB5+'acc[4 * j + 1]);\n      staged[row * 72 + col + 8] = '+_SB5+'acc[4 * j + 2]);\n      staged[(row + 1) * 72 + col + 8] = '+_SB5+'acc[4 * j + 3]);\n    }\n  }\n  // Publish the transpose tile to all 160 copy-out threads.\n'+_SX21+'  const auto* staged = '+_SX1+'mem);\n  for (int q = tid; q < TOK * 8; q += THREADS) {\n    const int row = q / 8, vec = q & 7;\n    *'+_SP2+"""output + (size_t)row * N + nt * 64 + vec * 8) = staged[row * 9 + vec];
  }
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, """+_SY320+"""static CUtensorMap map2d(const void* ptr, int rows, int tile_rows) {
  static EncodeFn encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000, cudaEnableDefault, &q));
    TORCH_CHECK(encode && q == cudaDriverEntryPointSuccess, "sgo tensor map encoder");
  }
  CUtensorMap map;
  const cuuint64_t dims[2] = {K, (cuuint64_t)rows}, stride[1] = {K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)tile_rows}, estr[2] = {1, 1};
  TORCH_CHECK(encode(&map, """+_SY63+'2, const_cast<void*>(ptr), dims, stride, box, estr,\n      '+_SP77+'128B, '+_SY51+'NONE,\n      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "sgo tensor map encode");\n  return map;\n}\n'+_SB67+'> void launch('+_SP23+'wr, torch::Tensor wp, torch::Tensor y, int flags) {\n  constexpr int SMEM = ST * (64 + TOK) * 128 + 1024;\n  auto fn = kernel<TOK, ST>;\n  '+_SP69+' '+_SY1+' SMEM));\n  const CUtensorMap wm = map2d(wr.data_ptr(), N, 64), xm = map2d(x.data_ptr(), TOK, TOK);\n  cudaLaunchConfig_t cfg{};\n  cfg.gridDim = dim3(N / 64); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM;\n  cfg.stream = '+_SY4+';\n  '+_SP10+'[1];\n  attr[0].id = '+_SP6+'\n  attr[0'+_SP8+' = 1;\n  '+_SB63+'(flags & 1) ? 1 : 0;\n  '+_SP12+'fn, wm, xm, '+_SY12+'wp.data_ptr()),\n      '+_SB19+('y.data_ptr()), flags));\n}\n}  // namespace sgo\n\nvoid sgo_run('+_SP23+'w_raw, torch::Tensor w_packed, torch::Tensor y, int64_t flags) {\n  TORCH_CHECK(x.is_cuda() && w_raw.is_cuda() && w_packed.is_cuda() && y.is_cuda(), "sgo CUDA operands");\n  TORCH_CHECK(x'+_SB39+' && w_raw'+_SB39+' && w_packed'+_SB39+' && y'+_SB39+', "sgo BF16 operands");\n  '+_SB186+""" && w_raw.is_contiguous() && w_packed.is_contiguous() && y.is_contiguous(), "sgo contiguous operands");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == sgo::K && (x.size(0) == 128 || x.size(0) == 256), "sgo X shape");
  TORCH_CHECK(w_raw.dim() == 2 && w_raw.size(0) == sgo::N && w_raw.size(1) == sgo::K && w_packed.numel() == w_raw.numel(), "sgo W shape");
  TORCH_CHECK(y.dim() == 2 && y.size(0) == x.size(0) && y.size(1) == sgo::N, "sgo Y shape");
  TORCH_CHECK(x.get_device() == w_raw.get_device() && x.get_device() == w_packed.get_device() && x.get_device() == y.get_device(), "sgo same device");
  if (x.size(0) == 128) sgo::launch<128, 8"""+_SY195+'\n  else sgo::launch<256, 5'+_SY195+'\n}\n'))
SGO_MODE=int(os.environ.get("SGO_MODE","1"))
SGO_FLAGS=int(os.environ.get("SGO_FLAGS","1"))
_SGO_MOD=None
def _sgo_build():
 global _SGO_MOD
 if _SGO_MOD is None:
  load_inline=_s43b_fast_inline;flags=["-O3","-std=c++20",_SP37,"-Xptxas=-v"];name="sgo_"+hashlib.sha1((_SGO_CUDA+str(flags)).encode()).hexdigest()[:12];_SGO_MOD=load_inline(name=name,cpp_sources=_SY484,cuda_sources=_SGO_CUDA,functions=["sgo_run"],extra_cflags=["-O3","-std=c++20"],extra_cuda_cflags=flags,verbose=False)
 return _SGO_MOD
_sgo_parent_build=_build
def _build():
 _sgo_build();return _sgo_parent_build()
def _sgo_pack(w):
 n,k=w.shape;tiles=w.reshape(n//64,64,k//64,64).permute(0,2,1,3).contiguous();r=torch.arange(64,device=w.device,dtype=torch.int64);c=torch.arange(64,device=w.device,dtype=torch.int64);ix=c[None,:]^((r[:,None]&7)*8);return tiles.gather(3,ix[None,None,:,:].expand(n//64,k//64,64,64)).contiguous()
_sgo_parent_prepare=prepare
def prepare(weights):
 st=_sgo_parent_prepare(weights);_sgo_build();w=st["bf"]["o"];st["bf"]["sgo_wp"]=_sgo_pack(w)if tuple(w.shape)==(8192,1024)and _DEV.get("sm90")else None;return st
_sgo_parent_bf=bf_proj
def bf_proj(x,layer,st,n=None,side=False,out=None,ores_t1=False):
 if SGO_MODE and layer=="o" and x.shape[0]in(128,256)and x.shape[1]==1024 and x.is_contiguous()and st.get("sgo_wp")is not None:
  y=torch.empty((x.shape[0],st["o"].shape[0]),device=x.device,dtype=torch.bfloat16);_SGO_MOD.sgo_run(x,st["o"],st["sgo_wp"],y,SGO_FLAGS if _DEV.get("pdl_all")else(SGO_FLAGS&~1));return y
 return _sgo_parent_bf(x,layer,st,n,side,out,ores_t1)
_W9SQ_NS={}
exec(compile(('"""W9 W2 norm reduction on the existing tail warp. Runtime native OFF.\n\nConsumers retain their existing square/shuffle math but store 16 warp partials\nin 4 KiB shared scratch. The tail warp sums them and emits one atomic per\nroute (16x fewer). A prior-job EMPTY wait before writes and EMPTY release\nonly after tail reads prevent scratch reuse races. No accumulator deferral.\nAtomic addition order changes: numerics class; BF16 activations unchanged.\n"""\ndef rep(s,old,new,n=1):\n    assert s.count(old)==n,(s.count(old),n,old[:100]);return s.replace(old,new)\n\ndef patch(src):\n    src=rep(src,\'namespace w9me {\',\'namespace w9me {\\n__device__ int ssq_mode = 0;\')\n    src=rep(src,\'struct TailQ { uint64_t full, empty;'+_SX291+" };',\n        'struct TailQ { uint64_t full, empty;"+_SX291+""" float sq[NCONS * CHUNK]; };')
    a=src.index('const int j = q->seq[w];',src.index('void tail_post('))
    b=src.index('if (lane == 0) {',a)
    wait=src[a:b]
    anchor="// The tile's last K group:"
    src=rep(src,anchor,'"""+_SY0+"tail_sq_wait(TailQ* q, int w) {\\n'+wait+'}\\n'+anchor)\n    # Wait before the first shared SQ store. Previous helper must finish all\n    # reads before releasing EMPTY; tail_post alone is too late to protect it.\n    a=src.index('"+_SY0+"smr23_end(')\n    b=src.index('#endif\\n"+_SY0+"plan_sched',a)\n    endpart=src[a:b]\n    endpart=rep(endpart,'const float f1 = 1.f + "+_SB1+"args.norm_w[h1]);\\n#pragma unroll\\n',\n        'const float f1 = 1.f + "+_SB1+"args.norm_w[h1]);\\nif (ssq_mode) tail_sq_wait(tq, w);\\n#pragma unroll\\n')\n    old='''if (g == 0) {\n"+_SB149+_SY148+"""}
'''
    new='''if (g == 0) {
if (ssq_mode) {
if (tok < n) tq->sq[w * CHUNK + tok] = s0;
if (tok + 1 < n) tq->sq[w * CHUNK + tok + 1] = s1;
} else {
"""+_SB149+_SY148+"""}
}
'''
    endpart=rep(endpart,old,new)
    src=src[:a]+endpart+src[b:]
    old='''const int job = tq.job;
if (job < 0) break;
"""+_SY96+_SB168+_SB270+_SX252+"}\n'''\n    new='''const int job = tq.job;\nif (job < 0) break;\n"+_SB270+'if (ssq_mode && kind == TJ_DONEB) {\nconst Slot ss = decode_slot(S, idx);\nfor (int r = lane; r < ss.n; r += 32) {\nfloat total = 0.f;\n'+_SX0+'sw = 0; sw < NCONS; ++sw) total += tq.sq[sw * CHUNK + r'+_SY123+'ss.route0 + r, total);\n}\n}\n'+_SY96+'// All scratch reads and warp atomics precede reuse and DONEB publication.\n'+_SB168+_SX252+("}\n'''\n    src=rep(src,old,new)\n    src=rep(src,'"+_SP351+',\n        \'void w9me_set_ssq(int64_t mode) { TORCH_CHECK(mode == 0 || mode == 1, "ssq mode"); int value=(int)mode; C10_CUDA_CHECK(cudaMemcpyToSymbol(w9me::ssq_mode,&value,sizeof(value))); }\\n'+_SP351+')\n    return src\n')),"w9sq_patch","exec"),_W9SQ_NS)
W9SQ_CUDA_SRC=_W9SQ_NS["patch"](W9_CUDA_SRC).replace("w9me","w9sq")
W9_CPP_SRC+=W9_CPP_SRC.replace("w9me","w9sq")+"void w9sq_set_ssq(int64_t);\n"
EXT_FUNCTIONS+=["w9sq_init","w9sq_stream","w9sq_set_l2pf","w9sq_set_ssq"]
DL_W9SSQ=int(os.environ.get("DL_W9SSQ","1"))
DL_W9SSQ_MIN_M=int(os.environ.get("DL_W9SSQ_MIN_M","128"))
_w9sq_prepare=prepare
def prepare(weights):
 state=_w9sq_prepare(weights);_EXT.w9sq_init();_EXT.w9sq_set_ssq(1)
 if not getattr(_EXT,"_w9sq_routed",False):
  native_stream,native_pf=_EXT.w9me_stream,_EXT.w9me_set_l2pf
  def stream(*args):
   if DL_W9SSQ and args[3].shape[0]>=DL_W9SSQ_MIN_M:
    return _EXT.w9sq_stream(*args)
   return native_stream(*args)
  def pf(ptr,n):
   native_pf(ptr,n);_EXT.w9sq_set_l2pf(ptr,n)
  _EXT.w9me_stream=stream;_EXT.w9me_set_l2pf=pf;_EXT._w9sq_routed=True
 return state
_PK_PEEL='\nbool nan_score = false;\n'+_SX0+'i=0;i<8;i++) nan_score |= isnan(r[i]);\nif ('+_SP208+'nan_score)) {\nMERGE\n} else {\nunsigned hi[8];\n'+_SX0+"""i=0;i<8;i++) {
unsigned bits = r[i] == 0.f ? 0u : __float_as_uint(r[i]);
hi[i] = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
int picked[8];
"""+_SX0+"""k=0;k<8;k++) {
unsigned best_score = __reduce_max_sync(0xffffffffu, hi[0]);
unsigned candidate = hi[0] == best_score ? ~unsigned(x[0]) : 0u;
int winner = int(~__reduce_max_sync(0xffffffffu, candidate));
picked[k] = winner;
if (x[0] == winner) {
"""+_SX0+'i=0;i<7;i++) {hi[i]=hi[i+1];x[i]=x[i+1];}\nhi[7]=0u;x[7]=0x7fffffff;\n}\n}\n'+_SX0+'i=0;i<8;i++) x[i]=picked[i];\n}\n'
_PK_MOD=None
_PK_ON=int(os.environ.get('DL_TOP8_PEEL','1'))
def _pk_source():
 s=DL_CUDA_SRC;start=s.index('namespace ddrouteparallel {');host=s.index(_SY76,start);end=s.index('\n}',host)+2;original=s[start:end];local=original.index('cs(r,x,0,1);');merge=original.index(_SP0+'m=1;m<32;m<<=1)',local);stop=original.index('\n__syncwarp();',merge);selected=original[:merge]+_PK_PEEL.replace('MERGE',original[merge:stop])+original[stop:];native=original.replace(_SY76,'void dl_route_native(');selected=selected.replace('ddrouteparallel','ddroutepeel').replace(_SY76,'void dl_route_peel(');headers=_SX220+_SB26+'#include <stdint.h>\n#include <cmath>\n';return headers+native+'\n'+selected
def _pk_build():
 global _PK_MOD
 if _PK_MOD is None:
  load_inline=_s43b_fast_inline;src=_pk_source();flags=_arch_flags()[0];decl=('void FN('+_SY27+(_SB208));_PK_MOD=load_inline(name='sattn32b_top8_'+hashlib.sha1((src+str(flags)).encode()).hexdigest()[:12],cpp_sources=_SX24+decl.replace('FN','dl_route_native')+decl.replace('FN','dl_route_peel'),cuda_sources=src,functions=['dl_route_native','dl_route_peel'],extra_cflags=['-O3'],extra_cuda_cflags=flags,with_cuda=True)
 return _PK_MOD
_pk_prepare=prepare
def prepare(weights):
 global _EXT;st=_pk_prepare(weights);ext=_pk_build();base=_EXT
 class Proxy:
  def __getattr__(self,name):
   if name!='dl_route_parallel' or not _PK_ON:return getattr(base,name)
   def run(*args):
    t=int(args[0].shape[0])
    if 128<=t<=192 or(NG7_PEEL256 and t==256):return ext.dl_route_peel(*args)
    return base.dl_route_parallel(*args)
   return run
 _EXT=Proxy();return st
_pk_parent_build=_build
def _build():
 _pk_build();return _pk_parent_build()
def _diet_patch(src,form='elect'):
 start=src.index('if (warp == NWARP) {\n#if MOE_TMA\n');end=src.index('} else if (DW_FG && warp == NWARP + 1) {',start);region=src[start:end];anchor='if (warp == NWARP) {\n';election='unsigned diet_issue;'+_SY517+'}" : "=r"(diet_issue));\n';assert region.count(anchor)==1;region=region.replace(anchor,anchor+election,1);substitutions=[(_SY277+'#if MOE_TMA',_SY277+'__syncwarp(); // publish lane-0 metadata before the elected lane releases FULL\n#if MOE_TMA'),('if (lane == 0) {\nif (DW_FG && '+_SX121,'if (diet_issue) {\nif (DW_FG && '+_SX121),('else if (hot) {\nif (lane == 0) {','else if (hot) {\nif (diet_issue) {'),(_SX464,_SB451)]
 for old,new in substitutions:
  assert region.count(old)==1,(region.count(old),old[:80]);region=region.replace(old,new,1)
 return src[:start]+region+src[end:]
_DIET_FORM='elect'
_DIET_LIB=None
DL_W9_DIET=int(os.environ.get('DL_W9_DIET','1'))
def _diet_build():
 global _DIET_LIB
 if _DIET_LIB is None:
  import types
  def _de(*a):raise RuntimeError("dead_diet")
  _dz=lambda*a:0;_dn={}
  for _p in(f"wdn{DL_W9_DIET}",f"wds{DL_W9_DIET}"):
   _dn[f"{_p}_init"]=_dn[f"{_p}_set_l2pf"]=_dn[f"{_p}_set_ssq"]=_dz;_dn[f"{_p}_stream"]=_de
  _DIET_LIB=types.SimpleNamespace(**_dn)
 return _DIET_LIB
_dpb=_build
def _build():
 _diet_build();return _dpb()
_dpp=prepare
def prepare(weights):
 state=_dpp(weights);lib=_DIET_LIB
 for prefix in('wdn'+str(DL_W9_DIET),'wds'+str(DL_W9_DIET)):
  getattr(lib,prefix+'_init')()
  if prefix.startswith('wds'):
   getattr(lib,prefix+'_set_ssq')(1)
 if not getattr(_EXT,'_diet_routed',False):
  old_pf=_EXT.w9me_set_l2pf
  def route(*args):
   ssq=DL_W9SSQ and args[3].shape[0]>=DL_W9SSQ_MIN_M;return getattr(lib,('wds' if ssq else 'wdn')+str(DL_W9_DIET)+'_stream')(*args)
  def pf(ptr,size):
   old_pf(ptr,size)
   for prefix in('wdn'+str(DL_W9_DIET),'wds'+str(DL_W9_DIET)):
    getattr(lib,prefix+'_set_l2pf')(ptr,size)
  _EXT.w9me_stream=route;_EXT.w9me_set_l2pf=pf;_EXT._diet_routed=True
 return state
V1F_RP=int(os.environ.get("V1F_RP","4"))
V1F_NW=int(os.environ.get("V1F_NW","8"))
assert V1F_RP in(1,2,4,8)and V1F_NW in(4,8)
_SPCX_SRC=(CX_CUDA_SRC[CX_CUDA_SRC.index("#include"):CX_CUDA_SRC.index("template<int C>")].replace("int trig_early;\n","")+(('template<int C>\n'+_SY460+'template<int C>\n'+_SP5+'128, 2) void vd_preload_kernel'+_SX7+'Params p) {\n'+_SY54+'static_assert(C == 8);\n'+_SB453+_SY9+_SP508+_SX153+_SX11+_SX96+_SY13+_SB150+_SP98+_SY250+'const int lane_pos = 8*w+(lane&7)+32*(lane/8);\nconst int pos0 = k0+lane_pos, pos1 = k0+128+lane_pos;\nconst bool valid0 = pos0 < min(k1,seq), valid1 = pos1 < min(k1,seq);\nconst int* entry0'+_SB191+'alid0 ? pos0 : 0);\nconst int* entry1'+_SB191+'alid1 ? pos1 : 0);\nconst uint32_t entry_slot = smem_u32(red+tid);\n'+_SX29+"""ignore; setp.eq.u32 ignore,%2,0; "
"cp.async.ca.shared.global [%0],[%1],4,ignore;}"
:: "r"(entry_slot), "l"(entry1), "r"(int(valid1)) : "memory");
cp_commit();
int index0;
"""+_SX29+'p0; mov.u32 %0,0; setp.ne.u32 p0,%2,0; "\n"@p0 ld.global.nc.u32 %0,[%1];}"\n: "=&r"(index0) : "l"(entry0), "r"(int(valid0)) : "memory");\n'+_SX0+'j = 0; j < 4; ++j) rows['+_SB213+'ndex0,lane/4+8*j)'+_SY10+'{\n'+_SP258+'if constexpr (C == 8)')+_SY31+_SP427+_SY31+_SB425+_SY31+_SP426+_SY31+_SY425+(('cp_wait<1>();\nint index1'+_SB123+'u32 %0,[%1];" : "=r"(index1) : "r"(entry_slot) : "memory");\n')+_SX0+'j = 0; j < 4; ++j) rows[4+'+_SB213+'ndex1,lane/4+8*j);\n'+_SX0+'i = 4; i < K/32; ++i) {\n'+_SP258+'if constexpr (C == 8)')+_SY31+_SP427+_SY31+_SB425+_SY31+_SP426+_SY31+_SY425+_SX6+'\n'+_SB3+_SX460+_SX0+_SX448+_SP102+_SB54+_SX0+'q = 0; q < 2; ++q) {\nconst float2 xy'+_SX141+'qr[q]'+_SP114+_SP239+';\n'+_SY152+_SY220+'if (rank == C-1 && w == 0) {\nconst float2 xy'+_SX141+'nkraw));\nconst float2 vv'+_SX141+'nvraw'+_SP114+_SP239+('/ks;\n'+_SY152+_SX229+'}\n'+_SY478+'}\ncp_wait<1>();\n__syncthreads();\n'+_SB519+'uint32_t all_a[NK][2][4];\n'+_SB47+'for (int j = 0; j < NK/2;'+_SP456+'vg_commit();\n#endif\ncp_wait<0>();\nif (rank == C-1 && w == 0) {\n'+_SP465+_SX465+_SB6+_SB47+'for (int j = NK/2; j < NK;'+_SP456+(_SB121+'C == 8) {'))+_SB17+_SX70+_SB17+_SY424+r'''vg_wait();
#else'''+_SB17+' {\n'+_SX0+_SX37+_SX449+'#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)\nif constexpr (C == 8) {'+_SB17+_SX70+_SB17+_SY424+'#endif\nfloat m0 = NEG_BIG, m1 = NEG_BIG;'+_SB17+(' {\n'+_SX0+_SP513+_SX497+_SY497+'}\n'+_SX0+_SP101+'m0 = fmaxf(m0,'+_SP1+'m0,d));\nm1 = fmaxf(m1,'+_SP1+'m1,d));\n}\n'+_SX314+' '+_SB6+'m0 = m1 = NEG_BIG'+_SY10+_SX477+'float den0 = 0.f, den1 = 0.f;')+_SB17+' {\n'+_SX447+_SX0+_SP101+'den0 += '+_SP1+'den0,d); den1 += '+_SP1+'den1,d);\n}\n'+_SX306+' }\n__syncthreads();'+_SB8+'constexpr bool MERGE_OVERLAP = C == 8;\n#else\nconstexpr bool MERGE_OVERLAP = false;\n#endif\n'+_SB307+'if constexpr (C != 8) {'+_SB17+_SX70+'\n}'+_SB8+_SX137+'vg_fence();'+_SB17+('\n'+_SX150+_SB121+'MERGE_OVERLAP) {\nden0 = den1 = 0.f'+_SY10+_SP72+_SX0+_SB473+_SB343+'\n'+_SY321+_SP57+'if (w == 0 && g == 0) {\n'+_SX0+_SX37+_SX481+'const uint32_t rmb = mapa(rxbar,col+z);\n'+_SX15+'f32 [%0],%1,[%2];"\n'+_SP488+'}\n}\n}\nvg_wait();')+_SB17+' {\n'+_SX0+_SX37+_SX0+_SY147+'}\n}\n#else'+_SB17+(' {\n'+_SX100+_SX0+_SP146+'#endif\nif constexpr (!MERGE_OVERLAP) {'+_SP57+'}\nif constexpr (!MERGE_OVERLAP) {\nden0 = den1 = 0.f'+_SY10+_SP72+'}\n'+_SX0+_SX37+_SX154+_SY347+'MERGE_OVERLAP ? merge_inv[z] : (den > 0.f ? 1.f/den : 0.f);\n'+_SP148+_SX15+_SB147+'if constexpr (!MERGE_OVERLAP) {\nif (dim == 0) {\nconst float lse = MERGE_OVERLAP ? merge_lse[z] : (den > 0.f ? (z ? m1 : m0)+__log2f(den) : NEG_BIG);\n'+_SX15+_SB148+'}\n'+_SY515+_SP31+'done,[%0],0,%1;\\n @!done bra RXWAIT_%=;\\n}\\n"\n'+_SB275+'float lm[C], ax[C], ay[C], mx = NEG_BIG;\n'+_SX0+_SP448+_SX0+_SB475+'float ss = x*x+y*')+_SP239+r''';
const float2 gf'''+_SX141+('gate));\n*'+_SY8+'p.out+(size_t)b*p.Hq*64+(h*8+rank)*64+2*lane) =\n'+_SP3+_SX280+'}\n#endif\n}\n}\n'))+CX_CUDA_SRC[CX_CUDA_SRC.index('static cx64::Params make_params('):CX_CUDA_SRC.index('template<int C>\nstatic void launch_vd')]+('static int SPCX_POL=0,SPCX_CARVE=-1;\ntemplate<int C, bool PIPE = false, bool PRELOAD = false>\n'+_SP521+'auto kernel=cx64::vd_preload_kernel<C>;\n'+_SB152+_SX63+','+_SY1+_SX288+_SP24+_SX452+'attrs[1'+_SY38+' = p.B*(p.Hkv/2)>16 ? '+_SB18+'LoadBalancing : '+_SB18+'Spread;\nif(SPCX_POL)attrs[1'+_SY38+'=SPCX_POL==1?'+_SB18+'Spread:'+_SB18+'LoadBalancing;\nattrs[2].id='+_SP6+'attrs[2'+_SP8+'=1;\nint na=3;if(SPCX_CARVE>=0){attrs[na].id='+_SX77+'attrs'+_SX84+'=SPCX_CARVE;++na;}\ncfg.attrs=attrs;cfg.numAttrs=na;\n'+_SB76+'kernel,p);\n}\nvoid cx'+_SP27+_SB509+_SP244+' {\n'+_SX461+_SY272+("""if (B * (Hkv / 2) > 8 && B * (Hkv / 2) <= 16) launch_vd<8,true,true>(p,stream);
else if (B * (Hkv / 2) > 16) launch_vd<8,true>(p,stream);
else launch_vd<8,true>(p,stream);
}
void spcx_set(int64_t pol,int64_t carve){SPCX_POL=pol;SPCX_CARVE=carve;}
"""+_SY77+'run",&cx_run);m.def("set",&spcx_set);}\n')))
_SPCX_MOD=None
def _spcx_build():
 global _SPCX_MOD
 if _SPCX_MOD is None:
  load_inline=_s43b_fast_inline;flags=['-O3',_SP37,'--prec-div=false'];name='spcx_'+hashlib.sha256((_SPCX_SRC+str(flags)).encode()).hexdigest()[:12];_SPCX_MOD=load_inline(name=name,cpp_sources='',cuda_sources=_SPCX_SRC,extra_cuda_cflags=flags)
 return _SPCX_MOD
_spcx_parent_build=_build
def _build():
 _spcx_build();return _spcx_parent_build()
_spcx_parent_attention=at_attention
def at_attention(qkv,data,cfg,st):
 b=cfg['batch']
 if not(int(os.environ.get('SP_REVERSE','1'))and b==16 and cfg['q_len']==1 and cfg['page_size']==1 and cfg['window']==2048 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and _DEV.get('sm90')):
  return _spcx_parent_attention(qkv,data,cfg,st)
 qkv=qkv.contiguous();out=torch.empty((b,1,1024),dtype=torch.bfloat16,device=qkv.device);carve=DL_CV16 if b==16 else DL_CV32;m=_spcx_build();m.set(2 if b==16 and carve>=0 else 0,carve);m.run(qkv,data['cache_seqlens'],data['cache_loc'],data['page_table'],data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,b,16,2,2048,float(cfg['rope_theta']),float(cfg['sm_scale']*cfg['qk_scale_factor']),8);return out.view(b,1024)
_PAR_BUILDERS=("_spcx_build","_d146_build","_f2_build","_pk_build","_sgo_build","_h17c_s9_build","_tpf_mod","_b2_gate_build")
_PAR_WAIT=("_h17c_s9_build",)
def _s43b_eff_cpus():
 try:c=len(os.sched_getaffinity(0))
 except Exception:c=os.cpu_count()or 8
 try:
  q,p=open("/sys/fs/cgroup/cpu.max").read().split()[:2]
  if q!="max" and int(q)>0 and int(p)>0:c=min(c,max(1,(int(q)+int(p)-1)//int(p)))
 except Exception:pass
 try:
  q,p=int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()),int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
  if q>0 and p>0:c=min(c,max(1,(q+p-1)//p))
 except Exception:pass
 return max(1,c)
_par_parent_prepare=prepare
def prepare(weights):
 g=globals();eff=_s43b_eff_cpus();workers=max(1,min(4,eff//4));os.environ.setdefault("MAX_JOBS",str(max(2,min(16,(eff*3)//4))))
 if isinstance(g.get("_EXT"),_H17cFoldExtension):
  return _par_parent_prepare(weights)
 from concurrent.futures import ThreadPoolExecutor;todo=[n for n in _PAR_BUILDERS if n in g and(n!="_tpf_mod" or TPF_G)];orig={n:g[n]for n in todo}
 with ThreadPoolExecutor(max_workers=workers)as pool:
  futs={n:pool.submit(orig[n])for n in todo}
  for n in todo:
   g[n]=(lambda f=futs[n]:f.result())if n in _PAR_WAIT else(lambda f=futs[n]:None)
  try:
   _build()
  finally:
   for n in todo:
    g[n]=orig[n]
  for f in futs.values():
   f.result()
 return _par_parent_prepare(weights)
_PM_CPP=_SX24+'void pm_run('+_SY27+_SY27+'torch::Tensor,double);\nstd::vector<int64_t> pm_resources();\n'
_PM_CUDA=('// NOTICE: Apache-2.0; attention algorithm adapted from keell0renz/muse-open-kernel-challenge.\n'+_SB139+(('uda_bf16.h>\n'+_SX61+'#include <cuda_fp8.h>\n')+_SX54+("""#include <cstdint>

namespace pm_att {
constexpr int PIPE=3, ROW_BYTES=128, TILE_BYTES=8192, NT=128, NP=128;
struct Args {
  const __nv_bfloat16* proj;
  const int* lens;
  const int64_t* loc;
  const int* pages;
  uint8_t *kc,*vc;
  const float *ks,*vs,*freq;
  __nv_bfloat16* dst;
  float *acc,*den;
  int* cnt;
  int batch,width,stride;
  float logscale;
};

// Keep the selected source specialization's shared layout, including inactive fields.
struct Shared {
  uint8_t k[PIPE*TILE_BYTES],v[PIPE*TILE_BYTES];
  uint64_t transfer[8],page_ready[4];
  int page_epoch,diag,slot;
  alignas(128) int page_rows[4][80];
  uint64_t ready[8],free[8],vt_ready[2],vt_free[2],q_done;
  int claims[2],next[4][2];
  int idx[2*PIPE*64];
  alignas(1024) uint8_t q[2048];
  alignas(1024) uint8_t q8[16];
  __nv_bfloat16 kv[256],gate[256];
  uint8_t fresh_k[128],fresh_v[128];
  float cosv[32],sinv[32],invfreq[32],scales[4];
  int64_t write_loc[1];
  int finish,sense,prefix[513],segments[64][3],segment_count,begin,end;
  int producer_segments[64][3],producer_count,chunk,queue[16][4];
  uint64_t queue_ready[16],queue_free[16];
};

"""+_SB0+'unsigned smaddr(const void* p) {return unsigned('+_SY39+');}\n'+_SY0+'copy16(unsigned d,const void* s,int bytes=16) {\n  '))+_SP13+' [%1], 16, %2;" :: "r"(d),"l"(s),"r"(bytes));\n}\n'+_SY0+'copy4(void* d,const void* s) {\n '+_SY93+('4;" :: "r"(smaddr(d)),"l"(s));\n}\n'+_SY0+'commit() {'+_SY156+'");}\n'+_SY0+'drain() {'+_SY33+'group 0;");}\n'+_SY0+('consumer_sync() {'+_SB12+', 128;" ::: "m'))+_SX45+'producer_sync() {asm volatile("bar.sync 2, 128;" ::: "m'+_SX45+'init_bar(uint64_t* p,int n) {\n  '+_SX11+' %1;" :: "r"(smaddr(p)),"r"(n):"m'+_SY3+r"""init_fence() {"""+_SP17+r"""" ::: "m"""+_SX45+'arrive(uint64_t* p) {\n  '+_SP143+' [%0];" :: "r"(smaddr(p)):"m'+_SY3+'async_arrive(uint64_t* p) {\n  '+_SB20+'" :: "r"(smaddr(p)):"m'+_SY3+'await_bar(uint64_t* p,int phase) {\n  asm volatile("{ .reg .pred done;\\nagain_%=:\\n'+_SY62+'done, [%0], %1;\\n@!done bra again_%=;\\n}"\n               :: "r"(smaddr(p)),"r"(phase):"m'+_SY3+"""fetch_pages(Shared& s,const Args& a,int b,int first,int tiles,int x) {
  if(threadIdx.x==NT && x<tiles) {
    int64_t lo=int64_t(b)*a.width+first+x*64;
    int64_t start=lo&~int64_t(3),limit=(int64_t(a.batch)*a.width+3)&~int64_t(3);
    int bytes=int((min(limit,(lo+67)&~int64_t(3))-start)*4);
    uint64_t* bar=&s.page_ready[x%4];
    """+_SY13+' [%0], %1;" :: "r"(smaddr(bar)),"r"(bytes):"memory");\n    '+_SP29+_SX57+('], %2, [%3];"\n                 :: "r"(smaddr(s.page_rows[x%4])),"l"(a.pages+start),"r"(bytes),"r"(smaddr(bar)):"memory");\n  }\n}\n'+_SY6+'exp2fast(float x) {\n  float y;'+_SP103+'":"=f"(y):"f"(x));return y;\n}\n'+_SY6+'sum4(float x) {\n  x+='+_SP1+r"""x,1);x+="""+_SP1+r"""x,2);return x;
}
"""+_SY6+'sum8(float x) {x=sum4(x);return x+'+_SP1+r"""x,4);}
"""+_SY6+'max4(float x) {\n  x=fmaxf(x,'+_SP1+'x,1));return fmaxf(x,'+_SP1+r"""x,2))""")+_SB92+(('halfpair(float x,float y) {\n  __half2 z=__floats2half2_rn(x,y);return *'+_SB28+'&z);\n}\ntemplate<bool HIGH> ')+_SB0+'unsigned widen(unsigned x) {\n  unsigned y;\n  if constexpr(HIGH) asm("{.reg .b16 h; mov.b32 {_,h}, %1; cvt.rn.f16x2.e4m3x2 %0,h;}":"=r"(y):"r"(x));\n  else asm("{.reg .b16 h; mov.b32 {h,_}, %1; cvt.rn.f16x2.e4m3x2 %0,h;}":"=r"(y):"r"(x));\n  return y')+_SB92+'shuffle_bytes(unsigned x,unsigned y,unsigned sel) {\n  unsigned z;asm("prmt.b32 %0,%1,%2,%3;":"=r"(z):"r"(x),"r"(y),"r"(sel));return z;\n}\n'+_SY0+'mma(float* c,unsigned a,unsigned b,unsigned d,unsigned e,unsigned f,unsigned g) {\n  asm volatile'+_SB55+_SB438+(('               :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a),"r"(b),"r"(d),"r"(e),"r"(f),"r"(g));\n}\n'+_SY0+'v_frag(const uint8_t* p,int first,int head,int group,int sub,unsigned* lo,unsigned* hi) {\n  int chunk=head*4+group/2,within=(group%2)*8,row=first+2*sub;\n')+_SB574+("""    lo[4*u]=widen<false>(a);lo[4*u+1]=widen<true>(a);
    lo[4*u+2]=widen<false>(b);lo[4*u+3]=widen<true>(b);
    hi[4*u]=widen<false>(c);hi[4*u+1]=widen<true>(c);
    hi[4*u+2]=widen<false>(d);hi[4*u+3]=widen<true>(d);
  }
}
"""+_SY0+'add4(float* p,float a,float b,float c,float d) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p),"f"(a),"f"(b),"f"(c),"f"(d):"m'))+_SY3+(('finish(const Args& a,int b,float vscale) {\n  int t=threadIdx.x,head=t/8,part=t%8;\n  float* p=a.acc+b*1024+head*64+part*8;\n  float4 lo=__ldcg('+_SX14+'p)),hi=__ldcg('+_SX14+'p)+1);\n  float den=__ldcg(a.den+b*16+head);\n  uint4 raw=__ldcg(')+_SX1+('a.proj+b*a.stride+1280+head*64+part*8));\n  *'+_SX14+'p)=make_float4(0,0,0,0);\n  *('+_SX14+"""p)+1)=make_float4(0,0,0,0);
  if(part==0) a.den[b*16+head]=0;
  float inv=den>0?__fdividef(vscale,den):0;
  float y[8]={lo.x*inv,lo.y*inv,lo.z*inv,lo.w*inv,hi.x*inv,hi.y*inv,hi.z*inv,hi.w*inv};
  float square=0;
#pragma unroll
  for(int e=0;e<8;++e) square+=y[e]*y[e];
  float norm=rsqrtf(sum8(square)/64.f+1e-5f);
  const auto* gate="""))+_SX3+(('&raw);\n  uint4 out;auto* words='+_SB28+'&out);\n#pragma unroll\n  for(int e=0;e<4;++e) {\n    float2 f=')+_SP4+'gate[e]);\n    auto h='+_SP3+'y[2*e]*norm*__fdividef(1.f,1.f+__expf(-f.x)),\n'+_SB120+'     y[2*e+1]*norm*__fdividef(1.f,1.f+__expf(-f.y)));\n    words[e]=*'+_SB28+'&h);\n  }\n  *'+_SP2+'a.dst+b*1024+head*64+part*8)=out;\n}\n\ntemplate<bool PRODUCER>\n'+_SY0+(('segment(const Args& a,Shared& s,int req,int first,int last,int seq,bool initial) {\n  int b'+_SB15+'req,0),begin'+_SB15+'first,0);\n  int end'+_SB15+'last,0),length'+_SB15+"""seq,0);
  int t=threadIdx.x,tiles=(end-begin+63)/64;
  if(!initial) {
    if(t==0) {
#pragma unroll
""")+_SP75+'st<PIPE;++st) {init_bar(&s.ready[st],NP);init_bar(&s.free[st],NT);}\n      init_fence();\n    }\n  '+_SX21+'  }\n  if constexpr(PRODUCER) {\n'+_SX486+'    if(q==0) {\n'+_SY2+'  for(int j=0;j<4;++j) init_bar(&s.page_ready[j],1);\n      init_fence();\n    }\n    producer_sync();\n'+_SY2+"""for(int x=0;x<3;++x) fetch_pages(s,a,b,begin,tiles,x);
    unsigned offset=row*128+((chunk^(row&7))*16),col=chunk*16;
    for(int x=0;x<tiles;++x) {
      fetch_pages(s,a,b,begin,tiles,x+3);
      await_bar(&s.page_ready[x%4],(x/4)&1);
      int page[4],align=(b*a.width+begin+x*64)&3;
"""+_SY2+"""  for(int u=0;u<4;++u) {
        int pos=begin+x*64+row+16*u;
        page[u]=pos<stop?s.page_rows[x%4][row+16*u+align]:0;
      }
      int slot=x%PIPE;
      if(x>=PIPE) await_bar(&s.free[slot],(x/PIPE-1)&1);
"""+_SB465+'      if(begin+x*64+64<=stop) {\n'+_SY2+'    for(int u=0;u<4;++u) {\n'+_SP319+_SB514+'        }\n      } else {\n'+_SY2+'    for(int u=0;u<4;++u) {\n          int pos=begin+x*64+row+16*u;\n          if(pos<stop) {\n  '+_SP319+'  '+_SB514+'          } else if(pos>=end) {\n            copy16(ka+offset+u*2048,a.kc,0);copy16(va+offset+u*2048,a.vc,0);\n'+_SB75+("""      }
      async_arrive(&s.ready[slot]);producer_sync();
    }
    drain();__syncthreads();
  } else {
    int part=t%8,head=t/8,warp"""+_SB15+'t/32,0),lane=t%32;\n    int group=lane/4,sub=lane%4;\n    commit();\n    ')))+_SX6+r"""
    """+_SB3+_SB455+_SY93+((_SP151+'    commit();\n    if(begin==0 && t<16) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.proj+b*a.stride+1280+t*64));\n    drain();consumer_sync();\n    uint4 raw=*')+_SP2+'s.q+t*16);\n    auto* h=')+_SX3+((('&raw);\n    float vals[8],square=0;\n'+_SY2+'for(int e=0;e<4;++e) {float2 f=')+_SP4+('h[e]);vals[2*e]=f.x;vals[2*e+1]=f.y;}\n'+_SY2+'for(int e=0;e<8;++e) square+=vals[e]*vals[e];\n'))+_SP370+(r"""    *"""+_SP2+_SY500+'\n    if(end>length) {\n      bool live=head<4;int kind=head/2;\n      uint4 kvraw=live?*'+_SP2+'s.kv+head*64+part*8):make_uint4(0,0,0,0);\n      auto* kh='))+_SX3+((('&kvraw);\n      float x[8],ss=0;\n'+_SY2+'  for(int e=0;e<4;++e) {float2 f=')+_SP4+('kh[e]);x[2*e]=f.x;x[2*e+1]=f.y;}\n'+_SY2+"""  for(int e=0;e<8;++e) ss+=x[e]*x[e];
      ss=sum8(ss);float norm=kind==0?rsqrtf(ss/64.f+1e-5f):1.f;
      float sc=__fdividef(1.f,s.scales[kind==0?0:1]);
      if(live) {
        unsigned w[2]={0,0};
"""+_SY2+('    for(int e=0;e<8;++e) w[e/4]|=unsigned(__nv_cvt_float_to_fp8(x[e]*norm*sc,__NV_SATFINITE,__NV_E4M3))<<(8*(e%4));\n        uint2 packed=make_uint2(w[0],w[1]);\n        '+_SP51+'(kind==0?s.fresh_k:s.fresh_v)+(head%2)*64+part*8)=packed;\n        if(length>=begin && length<end) {\n          auto* base=kind==0?a.kc:a.vc;\n          '+_SP51+'base+(unsigned(s.write_loc[0])<<7)+(head%2)*64+part*8)=packed;\n        }\n      }\n    }\n'+_SY66+'int hk'+_SB15+'warp%2,0),half'+_SB15+'warp/2,0);\n')))+_SX370+((_SX501+'\n    float acc[8][4];\n'+_SY2+"""for(int n=0;n<8;++n) for(int e=0;e<4;++e) acc[n][e]=0;
    float maximum=-INFINITY,den=0;
    for(int x=0;x<tiles;++x) {
      int slot=x%PIPE;await_bar(&s.ready[slot],(x/PIPE)&1);
      int low=max(begin+x*64,length),high=min(begin+(x+1)*64,end);
      if(low<high) {
        for(int e=t;e<(high-low)*8;e+=NT) {
          int pos=low+e/8,c=e%8,row=pos-begin-x*64;
          int off=row*128+((c^(row&7))*16);
          *""")+_SP2+'s.k+slot*TILE_BYTES+off)=*'+_SP2+'s.fresh_k+(pos-length)*128+c*16);\n          *'+_SP2+'s.v+slot*TILE_BYTES+off)=*'+_SP2+(('s.fresh_v+(pos-length)*128+c*16);\n        }\n    '+_SY66+'  }\n      auto* kt=s.k+slot*TILE_BYTES;auto* vt=s.v+slot*TILE_BYTES;\n      unsigned words[4][4];float scores[4][2];\n')+_SY2+'  for(int n=0;n<4;++n) {\n        int row=half*32+n*8+group;\n        uint4 v=*')+_SX1+'kt+row*128+(((hk*4+sub)^(row&7))*16));\n        words[n][0]=v.x;words[n][1]=v.y;words[n][2]=v.z;words[n][3]=v.w;\n      }\n')+_SX579+_SY416+('      }\n      if(begin+(x+1)*64-1>min(end-1,length)) {\n'+_SY2+'    for(int n=0;'+_SX102+'++e)\n          if(begin+x*64+half*32+n*8+sub*2+e>=end) scores[n][e]=-INFINITY;\n      }\n'+_SB290+_SB258+(_SX201))+_SY296+_SY229+('      }\n      __syncwarp();arrive(&s.free[slot]);\n    }\n    drain();consumer_sync();\n    float* exchange='+_SY9+('s.k)+(hk*32+lane)*18;\n    if(half==1) {\n      exchange[0]=maximum;exchange[1]=den;\n'+_SY2+_SB66+'exchange[2+2*n]=acc[n][0];exchange[3+2*n]=acc[n][1];}\n    }\n'+_SY66+'if(half==0) {\n      float mx=fmaxf(maximum,exchange[0]);\n      float f0'+_SY203+'maximum-mx),f1=exchange[0]==-INFINITY?0.f:exp2fast(exchange[0]-mx);\n      maximum=mx;den=den*f0+exchange[1]*f1;\n'+_SY2+_SB66+'acc[n][0]=acc[n][0]*f0+exchange[2+2*n]*f1;acc[n][1]=acc[n][1]*f0+exchange[3+2*n]*f1;}\n      '+_SY274+'\n      float* dest=a.acc+b*1024+(hk*8+group)*64;\n'+_SY2+"""  for(int c=0;c<2;++c) for(int n=0;n<8;n+=4)
        add4(dest+sub*16+c*8+n,acc[n][c]*factor,acc[n+1][c]*factor,acc[n+2][c]*factor,acc[n+3][c]*factor);
      float lsum=sum4(den)*factor;
      if(sub==0) asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a.den+b*16+hk*8+group),"f"(lsum):"memory");
    }
    __threadfence();
"""+_SY66+"""if(t==0) {
      int before;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;":"=r"(before):"l"(a.cnt+b),"r"(end-begin):"memory");
      s.finish=(before+end-begin==length+1);
    }
"""+_SY66+'if(s.finish) {\n      finish(a,b,s.scales[1]);\n      __threadfence();\n  '+_SY66+'  if(t==0) a.cnt[b]=0;\n    }\n  '+_SX21+'  }\n}\n\n'+_SP5+'256,2) void flat_main'+_SX7+'Args a) {\n'+_SB269+_SP257+'  int t=threadIdx.x;\n  if(t==32) {\n'+_SY2+"""for(int slot=0;slot<PIPE;++slot) {init_bar(&s.ready[slot],NP);init_bar(&s.free[slot],NT);}
    init_fence();
  }
  if(t<32) {
    int total=0;
    for(int b0=0;b0<a.batch;b0+=32) {
      int b=b0+t,n=b<a.batch?__ldg(a.lens+b)+1:0,inc=n;
"""+_SY2+'  for(int off=1;off<32;off*=2) {int v='+_SY125+',inc,off);if(t>=off) inc+=v;}\n      if(b<a.batch) s.prefix[b+1]=total+inc;\n      total+'+_SB15+'inc,31);\n    }\n    if(t==0) s.prefix[0]=0;\n  }\n'+_SX21+_SB334+"""
  int lo=int(int64_t(blockIdx.x)*total/gridDim.x),hi=int(int64_t(blockIdx.x+1)*total/gridDim.x);
  auto real_position=[&](int v) {
    int l=0,r=a.batch-1;
    while(l<r) {int mid=(l+r+1)/2;if(s.prefix[mid]+400*mid<=v) l=mid;else r=mid-1;}
    return min(v-400*l,s.prefix[l+1]);
  };
  lo=real_position(lo);hi=real_position(hi);
  if(lo>=hi) return;
  if(t==0) {
    int b=0,n=0;while(s.prefix[b+1]<=lo) ++b;
    for(;b<a.batch && s.prefix[b]<hi && n<64;++b,++n) {
      s.segments[n][0]=b;s.segments[n][1]=max(lo,s.prefix[b])-s.prefix[b];
      s.segments[n][2]=min(hi,s.prefix[b+1])-s.prefix[b];
    }
    s.segment_count=n;
  }
"""+_SX21+'  if(t>=NT) {\n    ')))+_SX10+(r"""56;");
"""+_SP68+('      segment<true'+_SB109+'__ldg(a.lens+b),k==0);\n    }\n  } else {\n    '))+_SB14+(r"""200;");
"""+_SP68+((_SB461+"""    }
  }
}
}

void pm_run(torch::Tensor q,torch::Tensor lens,torch::Tensor loc,torch::Tensor pt,
            torch::Tensor kc,torch::Tensor vc,torch::Tensor ks,torch::Tensor vs,torch::Tensor freq,
            torch::Tensor out,torch::Tensor acc,torch::Tensor den,torch::Tensor ctr,double logscale) {
  pm_att::Args a{};
  a.proj=""")+_SY12+('q.data_ptr());a.lens=lens.data_ptr<int>();\n  a.loc=loc.data_ptr<int64_t>();a.pages=pt.data_ptr<int>();\n  a.kc='+_SP26+'kc.data_ptr());a.vc='+_SP26+'vc.data_ptr());\n  a.ks=ks.data_ptr<float>();a.vs=vs.data_ptr<float>();a.freq=freq.data_ptr<float>();\n  a.dst=')))+_SX17+(';a.acc=acc.data_ptr<float>();\n  a.den=den.data_ptr<float>();a.cnt=ctr.data_ptr<int>();\n  a.batch=lens.numel();a.width=pt.size(1);a.stride=q.size(-1);a.logscale=float(logscale);\n'+_SX271+('  '+_SB2+'pm_att::flat_main,'))+_SY1+'smem));\n  cudaLaunchConfig_t config{};\n  '+_SP348+'config.dynamicSmemBytes=smem;\n  config.stream=at::cuda::getCurrentCUDAStream();\n  '+_SP10+'{};attr.id='+_SP6+(('\n  attr'+_SY338+'=1;config.attrs=&attr;config.numAttrs=1;\n  '+_SX9+'onfig,pm_att::flat_main,a));\n  ')+_SY20+'std::vector<int64_t> pm_resources() {\n  cudaFuncAttributes a;C10_CUDA_CHECK(cudaFuncGetAttributes(&a,pm_att::flat_main));\n  int occ=0;')+_SB16+'occ,pm_att::flat_main,256,sizeof(pm_att::Shared)+1024));\n  return {a.numRegs,int64_t(a.sharedSizeBytes),int64_t(a.localSizeBytes),int64_t(sizeof(pm_att::Shared)+1024),occ,264,256,3,400,1,0,1024};\n}\n')
_PM_EXT=None
_PM_LAYER_ON=os.environ.get('PM_ATTN','on')=='on'
def _pm_build():
 global _PM_EXT
 if _PM_EXT is None:
  load_inline=_s43b_fast_inline;flags=['-O3',_SP37,_SX103,'-Xptxas=-v'];name='pm_layer_'+hashlib.sha256((_PM_CPP+_PM_CUDA+str(flags)).encode()).hexdigest()[:10];_PM_EXT=load_inline(name=name,cpp_sources=_PM_CPP,cuda_sources=_PM_CUDA,functions=['pm_run','pm_resources'],extra_cuda_cflags=flags)
 return _PM_EXT
_pm_parent_build=_build
def _build():
 _pm_build();return _pm_parent_build()
_PAR_BUILDERS=(*_PAR_BUILDERS,'_pm_build')
_pm_parent_attention=at_attention
def at_attention(qkv,data,cfg,st):
 b=cfg['batch']
 if not(_PM_LAYER_ON and b in(16,32)and cfg['q_len']==1 and cfg['head_dim']==64 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['page_size']==1 and cfg['window']==0 and float(cfg['rope_theta']or 0.)==0. and data['k_cache'].numel()<(1<<32)and data['v_cache'].numel()<(1<<32)and _DEV.get('sm90')):
  return _pm_parent_attention(qkv,data,cfg,st)
 qkv=qkv.contiguous()
 if '_pm_mem' not in st:
  st['_pm_mem']=(torch.zeros(32768*64,dtype=torch.float32,device=qkv.device),torch.zeros(32768,dtype=torch.float32,device=qkv.device),torch.zeros(32768,dtype=torch.int32,device=qkv.device),torch.zeros(1<<20,dtype=torch.float32,device=qkv.device),torch.zeros(1<<12,dtype=torch.int32,device=qkv.device),torch.ones(32,dtype=torch.float32,device=qkv.device))
 mem=st['_pm_mem'];out=torch.empty((b,1,1024),dtype=torch.bfloat16,device=qkv.device);_pm_build().pm_run(qkv,data['seq_lens'],data['cache_loc'],data['page_table'],data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],mem[5],out,mem[0],mem[1],mem[2],cfg['sm_scale']*cfg['qk_scale_factor']*1.4426950408889634);return out.view(b,1024)
V32_COLUMNS=int(os.environ.get('V32_COLUMNS','1'))
V32_WHOLE_ROW=int(os.environ.get('V32_WHOLE_ROW','2'))
def _lv32_stage_pack_np(items,rows,kdim,paired,old_fields,new_fields,cache=None):
 import numpy as np;assert rows%256==0 and kdim%256==0;nrt,nk=rows//256,kdim//128;assert items.shape==(nrt*nk,18432)and items.dtype==np.uint8;cache={}if cache is None else cache;slot=(nk,bool(paired))
 if slot not in cache:
  x=np.arange(nk*4096,dtype=np.uint32);j=x%4;t=(x//4)%4;g=(x//16)%8;group=(x//128)%2;warp=(x//256)%16;kc=x//4096;half=(kc%2).astype(bool);maps=[]
  for parity in range(2 if paired else 1):
   entries=[]
   for side in range(2):
    row=parity*256+warp*16+side*8+g
    if paired:
     f=(row//16)*8+row%8;s,c=np.divmod(f,16);lg,js=np.divmod(s,4);q=(c//2)%4;i=c%2+2*(c//8);f=q*64+js*16+lg*4+i;row=(f//8)*16+side*8+f%8
    for kh in range(2):
     idx=((((((row//256)*nk+(kc//2)*2+t//2)*16+(row%256)//16)*2+t%2)*8+row%8)*4+2*group+kh)*4+j
     for e in range(2):
      ops=[(np.where(half,b1,b0).astype(np.uint32),dst)for b0,b1,dst in zip(old_fields[side][e],old_fields[side+2][e],new_fields[side+2*kh][e])];entries.append((idx,ops))
   maps.append(entries)
  cache[slot]=maps
 maps=cache[slot];original=np.ascontiguousarray(items[:,:16384]).view('<u4').reshape(-1);result=np.empty_like(original).reshape(nrt,nk*4096)
 for rt in range(nrt):
  entries=maps[rt%2 if paired else 0];base=((rt//2)*2 if paired else rt)*nk*4096;word=np.zeros(nk*4096,dtype=np.uint32)
  for idx,ops in entries:
   src=original[base+idx]
   for shift,dst in ops:
    word|=((src>>shift)&np.uint32(1))<<np.uint32(dst)
  result[rt]=word
 out=items.copy();out[:,:16384]=result.reshape(-1,4096).view(np.uint8)
 if paired:
  scales=np.ascontiguousarray(items[:,16384:]).view('<u4').reshape(nrt,nk,16,8,4);matrix=scales.transpose(0,2,3,1,4).reshape(rows//2,nk,4);f=np.arange(rows//2,dtype=np.uint32);base,inside=np.divmod(f,256);step,c=np.divmod(inside,16);lg,j=np.divmod(step,4);order=base*256+64*((c//2)%4)+16*j+4*lg+c%2+2*(c//8);packed=matrix[order].reshape(nrt,16,8,nk,4).transpose(0,3,1,2,4).copy();out[:,16384:]=packed.reshape(-1,512).view(np.uint8)
 return out
_LV32_MAPS={}
def _lv32_pack_maps(nk,paired,old_fields,new_fields,device):
 import numpy as np;key=(nk,bool(paired),str(device))
 if key not in _LV32_MAPS:
  x=np.arange(nk*4096,dtype=np.int64);j=x%4;t=(x//4)%4;g=(x//16)%8;group=(x//128)%2;warp=(x//256)%16;kc=x//4096;half=(kc%2).astype(bool);maps=[]
  for parity in range(2 if paired else 1):
   entries=[]
   for side in range(2):
    row=parity*256+warp*16+side*8+g
    if paired:
     f=(row//16)*8+row%8;s,c=np.divmod(f,16);lg,js=np.divmod(s,4);q=(c//2)%4;i=c%2+2*(c//8);f=q*64+js*16+lg*4+i;row=(f//8)*16+side*8+f%8
    for kh in range(2):
     idx=((((((row//256)*nk+(kc//2)*2+t//2)*16+(row%256)//16)*2+t%2)*8+row%8)*4+2*group+kh)*4+j
     for e in range(2):
      ops=[(torch.from_numpy(np.where(half,b1,b0).astype(np.int64)).to(device),int(dst))for b0,b1,dst in zip(old_fields[side][e],old_fields[side+2][e],new_fields[side+2*kh][e])];entries.append((torch.from_numpy(idx).to(device),ops))
   maps.append(entries)
  _LV32_MAPS[key]=maps
 return _LV32_MAPS[key]
def _lv32_stage_pack_t(items,rows,kdim,paired,old_fields,new_fields):
 assert rows%256==0 and kdim%256==0;nrt,nk=rows//256,kdim//128;E=items.shape[0];assert items.shape[1:]==(nrt*nk,18432)and items.dtype==torch.uint8;N=nk*4096;device=items.device;maps=_lv32_pack_maps(nk,paired,old_fields,new_fields,device);codes=items[:,:,:16384].contiguous().view(torch.int32).reshape(E,nrt*N).to(torch.int64)&0xffffffff;rt=torch.arange(nrt,device=device,dtype=torch.int64);base=(((rt//2)*2)if paired else rt)*N;word=torch.zeros((E,nrt,N),dtype=torch.int64,device=device)
 for k in range(len(maps[0])):
  if paired:
   idx=torch.where((rt%2==0)[:,None],base[:,None]+maps[0][k][0][None,:],base[:,None]+maps[1][k][0][None,:])
  else:
   idx=base[:,None]+maps[0][k][0][None,:]
  src=codes[:,idx.reshape(-1)].reshape(E,nrt,N)
  for shift,dst in maps[0][k][1]:
   word|=((src>>shift[None,None,:])&1)<<dst
 out=items.clone();out[:,:,:16384]=(word&0xffffffff).to(torch.int32).reshape(E,nrt*nk,4096).view(torch.uint8)
 if paired:
  scales=items[:,:,16384:].contiguous().view(torch.int32).reshape(E,nrt,nk,16,8,4);matrix=scales.permute(0,1,3,4,2,5).reshape(E,rows//2,nk,4);f=torch.arange(rows//2,device=device,dtype=torch.int64);b,inside=f//256,f%256;step,c=inside//16,inside%16;lg,jj=step//4,step%4;order=b*256+64*((c//2)%4)+16*jj+4*lg+c%2+2*(c//8);packed=matrix[:,order].reshape(E,nrt,16,8,nk,4).permute(0,1,4,2,3,5).contiguous();out[:,:,16384:]=packed.reshape(E,nrt*nk,512).view(torch.uint8)
 return out
def _lv32_stage_bank_pack_t(bank):
 out=torch.empty_like(bank);start=0
 for rows,paired in((2*D_EXPERT,True),(HIDDEN//2,False)):
  count=(rows//256)*(D_EXPERT//128);out[:,start:start+count]=_lv32_stage_pack_t(bank[:,start:start+count],rows,D_EXPERT,paired,_SM_PAIR_BITS,_SM_PAIR_BITS);start+=count
 assert start==bank.shape[1];return out
def _lv32_stage_bank_pack(bank):
 if bank.is_cuda:
  return _lv32_stage_bank_pack_t(bank)
 host=bank.cpu();out=torch.empty_like(host);cache={}
 for e in range(bank.shape[0]):
  start=0
  for rows,paired in((2*D_EXPERT,True),(HIDDEN//2,False)):
   count=(rows//256)*(D_EXPERT//128);part=host[e,start:start+count].numpy();packed=_lv32_stage_pack_np(part,rows,D_EXPERT,paired,_SM_PAIR_BITS,_SM_PAIR_BITS,cache);out[e,start:start+count]=torch.from_numpy(packed);start+=count
  assert start==bank.shape[1]
 return out.to(bank.device)
def _lv32_columns_patch(src,ssq=False):
 def one(old,new,n=1):
  nonlocal src;assert src.count(old)==n,(src.count(old),n,old[:90]);src=src.replace(old,new)
 pairs=_SB284;one(_SX293,'');one(_SX265,pairs);one('const uint32_t pairsbase=smem0+stages*STAGE;\n'+_SP454,'uint32_t A[2][GK][4];\n');one('__syncwarp();\nsts128(pin_st,fs0,fs1,fs2,fs3);\n__syncwarp();\n','');one('const uint4 pp=lds128_a(pin_ld+ig*16);',pairs);assert 'pin_ld' not in src and 'smr27_base' not in src;one(_SY0+'first_rows(',_SY0+'stage_store(uint4* dst,uint4 v,int lane,uint32_t scratch) {\nconst uint32_t s=scratch+(threadIdx.x>>5)*512;\nconst uint32_t at=4*(((lane>>3)&3)|((lane&6)<<2)|((lane&1)<<6));\n__syncwarp();\n'+_SX46+'\\n" :: "r"(s+at),"r"(v.x):"memory");\n'+_SX46+'\\n" :: "r"(s+at+16),"r"(v.y):"memory");\n'+_SX46+'\\n" :: "r"(s+at+128),"r"(v.z):"memory");\n'+_SX46+'\\n" :: "r"(s+at+144),"r"(v.w):"memory");\n__syncwarp();\n*dst=lds128_a(s+lane*16);\n'+_SP16+'first_rows(');one(_SP13+_SY473,('const uint32_t u=(col+sector*64)/4;\nconst uint32_t z=8*((u>>3)&3)+2*((u>>5)&3)+((u>>2)&1);\n'+_SP0+('q=0;q<4;++q'+_SX343+', %2;\\n" :: "r"(dst+offset+4*q), "l"(srow-col+4*z+128*q), "r"(valid?4:0) : "memory");\n}')));one((_SX0+(_SY197)),(_SB13+(_SY197)));import re;lines=src.splitlines(keepends=True);changed=0
 for i,line in enumerate(lines):
  if('*'+_SP2+'args.xn +')in line:
   line,n=re.subn(r'\*reinterpret_cast<uint4\*>\((args\.xn [^;]+)\) = (v\[j\]|v\[b\]|vv\[h\]|o);',lambda m:('stage_store('+_SP2)+m[1]+'),'+m[2]+',lane,sc0);',line);changed+=n;lines[i]=line
 assert changed==5,changed;return ''.join(lines)
def _lv32_whole_row_patch(src):
 def one(old,new):
  nonlocal src;assert src.count(old)==1,(src.count(old),old[:90]);src=src.replace(old,new,1)
 one(_SB386,(_SX236+('if (tok < n) { yr[0] = '+_SB5+r"""y00); yr[8] = """+_SB5+'y10); }\nif (tok + 1 < n) { yr[H] = '+_SB5+r"""y01); yr[H + 8] = """+_SB5+r"""y11); }""")));begin=src.index('{\nint* fin_r = '+_SX53+'em);');depth=0;end=begin
 for end in range(src.index('{',begin),len(src)):
  depth+={'{':1,'}':-1}.get(src[end],0)
  if depth==0:
   break
 final=src[begin:end+1]
 def fone(old,new):
  nonlocal final;assert final.count(old)==1,(final.count(old),old[:90]);final=final.replace(old,new,1)
 fone('const int nf = S.f_hi - S.f_lo;',_SB506+'\nconst int nf = row_hi - row_lo;');fone(_SP270,_SP499);start=final.index(_SB13+'i = 0; i < nf; i += 2)');final=final[:start]+((_SP387+r"""uint4 values[TOPK]""")+_SX27+r""" {
"""+_SB627+r"""float accum[8] = {}"""+_SX27+(r""" {
"""+_SY627+('const float2 value = '+_SP4+r"""*"""))+_SX3+(r"""packed + p));
"""+_SB221+_SB220+_SB159+_SP3+_SY169+_SX387+r"""}
}"""));return src[:begin]+final+src[end+1:]
def _lv32_select(source,arm,ssq):
 selected=source if arm==0 else _diet_patch(source,_DIET_FORM)
 if V32_COLUMNS:
  selected=_lv32_columns_patch(selected,ssq)
 if V32_WHOLE_ROW and(ssq or V32_WHOLE_ROW>1):
  selected=_lv32_whole_row_patch(selected)
 return selected
_lv32_native_bank=_kp_mx_bank
def _kp_mx_bank(bank):
 return _lv32_stage_bank_pack(bank)if V32_COLUMNS else _lv32_native_bank(bank)
_PW2_SGO_MODE=1
def _pw2_sgo_source(src):
 def one(a,b,n=1):
  nonlocal src;assert src.count(a)==n,("sgo placement anchor",a[:80],src.count(a));src=src.replace(a,b)
 one(_SB67+'>\n__global__',_SB67+', int PW>\n__global__');one('    if (pdl) '+_SB3+'" ::: "memory");',('    if constexpr(PW==0) { if (pdl) '+_SB3+'" ::: "memory"); }'));one(_SP284,(_SP284+'\n      if constexpr(PW==1) { if(pdl && step==KSTEPS-2 && tid==0) '+_SB3+'" ::: "memory"); }'));one(_SB67+'> void launch(',_SB67+', int PW> void launch(');one('auto fn = kernel<TOK, ST>;','auto fn = kernel<TOK, ST, PW>;');one('void sgo_run(torch::Tensor x,','static int PW2_SGO_MODE=1;\nvoid sgo_set(int mode) { PW2_SGO_MODE=mode; }\nvoid sgo_run(torch::Tensor x,')
 for rows,stages in((128,8),(256,5)):
  old=('sgo::launch<%d, %d'+_SY195)%(rows,stages);new=('{ if(PW2_SGO_MODE==1) sgo::launch<%d,%d,1'+_SB200+'else if(PW2_SGO_MODE==2) sgo::launch<%d,%d,2'+_SB200+'else sgo::launch<%d,%d,0'+_SB200+'}')%(rows,stages,rows,stages,rows,stages);one(old,new)
 return src
_SGO_CUDA=_pw2_sgo_source(_SGO_CUDA)
class _Pw2Sgo:
 def __init__(self,native):self.native=native
 def __getattr__(self,name):return getattr(self.native,name)
 def sgo_run(self,*args):
  self.native.sgo_set(_PW2_SGO_MODE if _PW2_SGO_CELL else 0);return self.native.sgo_run(*args)
def _sgo_build():
 global _SGO_MOD
 if _SGO_MOD is None:
  load_inline=_s43b_fast_inline;flags=["-O3","-std=c++20",_SP37,"-Xptxas=-v"];cp=_SY484+' using T=torch::Tensor; void sgo_set(int); void rsb_run(T,T,T,T,T,int64_t,int64_t,int64_t);';name="pwsgo_"+hashlib.sha1((_SGO_CUDA+cp+str(flags)).encode()).hexdigest()[:12];native=load_inline(name=name,cpp_sources=cp,cuda_sources=_SGO_CUDA,functions=["sgo_run","sgo_set","rsb_run"],extra_cflags=["-O3","-std=c++20"],extra_cuda_cflags=flags,verbose=False);_SGO_MOD=_Pw2Sgo(native)
 return _SGO_MOD
_PW2_SGO_CELL=False
_pw2_sgo_cell_parent=kernel_fn
def kernel_fn(data,state):
 global _PW2_SGO_CELL;c=data["config"];_PW2_SGO_CELL=(c["batch"]==16 and c["q_len"]==8 and c["window"]==0 and c["head_dim"]==64 and c["num_q_heads"]==16 and c["num_kv_heads"]==2 and c["page_size"]==1);return _pw2_sgo_cell_parent(data,state)
F2_DEPTH=int(os.environ.get('F2_DEPTH','1'))
def _f2_depth_patch(src):
 start=src.index('template<int PM> '+_SY0+'pool(');end=src.index('template<int PM,int RR> __global__',start);body=src[start:end]
 def one(old,new):
  nonlocal body;assert body.count(old)==1,(body.count(old),old[:80]);body=body.replace(old,new)
 one('void pool(','void pool_depth(');one(_SX203+'1;',_SX203+'2;');one('Packet z[D];uint4 xv[D][2];','Packet z[D];uint4 xv[2];');one(_SY447+'  '+_SY45,'');one(' #pragma unroll\n'+_SP468+_SY522+_SB447+'  '+_SY45+' }\n',' z[0]=mg135_first(p,tile0+ng,t,head);\n z[1]=load(p,tile0+ng+NG,t,next);\n Header nxt[D];'+_SX23+'d=0;d<D;d++)nxt[d]=load_header(p,tile0+ng+(D+d)*NG,t);\n auto row_issue=[&](int it){\n'+_SY354+"""it*NG)*64+16*(lane%4);
   xv[0]=mg134_current(xx);xv[1]=mg134_current(xx+8);}
  else{xv[0]=xv[1]=make_uint4(0,0,0,0);}
 };
 wait_go(f.pf&4);
 row_issue(0);
""");one(_SB265+_SY462+_SP483,_SB265+'   mma(acc[0],a[0],xv[0].x,xv[0].y);mma(acc[0],a[1],xv[0].z,xv[0].w);\n   mma(acc[0],a[2],xv[1].x,xv[1].y);mma(acc[0],a[3],xv[1].z,xv[1].w);\n   if(d==0||it+D<steps)row_issue(it+d+1);');one('  #pragma unroll\n'+_SP321+_SP280+'}','  if(it+D<steps){\n'+_SP49+'   for(int d=0;d<D;d++){head=nxt[d];issue(d,it+d+D);}\n  }\n  if(it+2*D<steps){\n'+_SP49+'   for(int d=0;d<D;d++)nxt[d]=load_header(p,tile0+ng+(it+d+2*D)*NG,t);\n  }');one(_SX450+_SX503,('  if((f.pf&2)&&lane<11&&it+4<steps){\n   unsigned bi;asm volatile("mov.u32 %0,%%ctaid.x;":"=r"(bi));\n   const int pg=(int(bi)-f.nr)%4;\n   const char* q'+_SP62+'char*>(p.w+size_t(tile0+ng+(it+4)*NG)*352)+pg*512;\n   pfl2(lane<8?q+(lane>>2)*2048+(lane&3)*128:lane<10?q+4096-pg*256+(lane-8)*128:q+5120-pg*384);}').replace('%%ctaid','%ctaid'));body+=(('template<int PM,int RR> '+_SB9+'256,3) front_depth'+_SX7+'FP f){\n ')+_SY44+'mem[];\n'+_SX321+'else pool_depth<PM>(f,int(blockIdx.x)-f.nr,mem);\n}\n');src=src[:start]+body+src[start:];old=' if(nr==128){if(mode==1)run(f2::front<1,2>);';assert src.count(old)==1;return src.replace(old,' if((f.pf&8)&&nr==128&&mode==0){f.pf&=~8;run(f2::front_depth<0,2>);return;}\n'+old)
_F2_CUDA=_f2_depth_patch(_F2_CUDA)
class _F2DepthDispatch:
 def __init__(self,ext):
  self.ext=ext
 def __getattr__(self,name):
  return getattr(self.ext,name)
 def front(self,*args):
  values=list(args)
  if F2_DEPTH and getattr(self,'depth_on',True):
   values[-2]|=32
  if P4_ON:values[5]=_P4["ss"];values.append(_P4["w"])
  return self.ext.front(*values)
_f2_depth_build_parent=_f2_build
def _f2_build():
 global _F2_MOD;ext=_f2_depth_build_parent()
 if not isinstance(ext,_F2DepthDispatch):
  _F2_MOD=_F2DepthDispatch(ext)
 return _F2_MOD
_f2_depth_call_parent=kernel_fn
def kernel_fn(data,state):
 if isinstance(_F2_MOD,_F2DepthDispatch):
  _F2_MOD.depth_on=bool(data['config']['window'])
 return _f2_depth_call_parent(data,state)
_SW_F2_TPF_DEFAULT=(F2_MODE,TPF_G,TPF_G_CTAS,TPF_G_TAKE)
_SW_F2_TPF_SETTINGS=((33,64,16384),(33,64,16384))
_SW_F2_TPF_PARENT=kernel_fn
def kernel_fn(data,state):
 global F2_MODE,TPF_G,TPF_G_CTAS,TPF_G_TAKE;F2_MODE,TPF_G,TPF_G_CTAS,TPF_G_TAKE=_SW_F2_TPF_DEFAULT;cfg=data['config']
 if(os.environ.get('SW_F2_TPF','1')!='0' and cfg['batch']==1 and cfg['q_len']==8 and cfg['head_dim']==64 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['page_size']==1):
  mode,ctas,take=_SW_F2_TPF_SETTINGS[0 if cfg['window']else 1];F2_MODE,TPF_G,TPF_G_CTAS,TPF_G_TAKE=mode,int(ctas>0),ctas,take
 return _SW_F2_TPF_PARENT(data,state)
def _lh_patch(src,triplet=True,pin=False):
 assert 'static_assert(MOE_HELPER && !MF_LOCAL' in src
 if pin and pin not in('scale','range','range_code','volatile'):
  old='o.code = (uint32_t)(((w * 2) * 32 + lane) * 16);';assert src.count(old)==1;src=src.replace(old,_SB478)
 if pin and pin not in('code','range','range_code','volatile'):
  old='o.scale = (uint32_t)((w * 8 + (lane >> 2)) * (MF_DUP ? 64 : 32));';assert src.count(old)==1;src=src.replace(old,_SP466)
 begin=src.index(_SX28+'#if (MOE_GATHER || MOE_HELPER)');end=src.index('\n#else',begin);body=src[begin:end];helper=('\ntemplate<int OFFSET>\n'+_SB0+'uint4 sdq_lds(uint32_t addr) {\nuint4 v'+_SB123+_SP34+'4 + %5];"\n : '+_SX25+') : "r"(addr),"n"(OFFSET));\nreturn v;\n}\ntemplate<int CODE_OFF, int SCALE_OFF>\n'+_SY0+('sdq_triplet(uint32_t ca, uint32_t sa, uint32_t ba,\n uint4& c, uint4& s, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) {\nasm volatile(\n "ld.shared.'+_SP34+r"""12 + %15];\n"
 "ld.shared.v4.b32 {%4,%5,%6,%7}, [%13 + %16];\n"
 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%8,%9,%10,%11}, [%14];\n"
 : "=&r"(c.x),"=&r"(c.y),"=&r"(c.z),"=&r"(c.w),
   "=&r"(s.x),"=&r"(s.y),"=&r"(s.z),"=&r"(s.w),
   "=&r"(b0),"=&r"(b1),"=&r"(b2),"=&r"(b3)
 : "r"(ca),"r"(sa),"r"(ba),"n"(CODE_OFF),"n"(SCALE_OFF));
}
"""))
 for co,so,col in((0,0,0),(512,16,128)):
  old=f'const uint4 cw = lds128_a(st + o.code + {co});\nconst uint4 sw = lds128_a(sct + o.scale + {so});';assert body.count(old)==1
  if not triplet:
   new=f'const uint4 cw = sdq_lds<{co}>(st + o.code);\nconst uint4 sw = sdq_lds<ITEM_CODE_BYTES + {so}>(st + o.scale);'
  else:
   new='uint4 cw, sw;'
   for address,outs in((f'lb1 + {col}','bq[0], bq[1], bq[2], bq[3]'),(f'lb4 + np * 16 * BROW + {col}','b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]')):
    anchor=f'ldmatrix_x4({address}, {outs});';assert body.count(anchor)==1;body=body.replace(anchor,f'sdq_triplet<{co}, ITEM_CODE_BYTES + {so}>(st + o.code, st + o.scale, {address}, cw, sw, {outs});')
  body=body.replace(old,new)
 if pin=='volatile':helper=helper.replace('ld.shared.v4.b32','ld.volatile.shared.v4.b32')
 result=src[:begin]+helper+body+src[end:]
 if pin in('range','range_code'):
  begin=result.index(_SY0+'run_range(int count');end=result.index('#if MOE_WGHOT',begin);sig=result[begin:end];assert sig.count('const LaneOff& o,')==1;sig=sig.replace('const LaneOff& o,','const LaneOff& input_o,');extra='LaneOff o = input_o;\n';extra+='asm volatile("shf.l.wrap.b32 %0, %1, %1, 4;" : "=r"(o.code) : "r"(input_o.code >> 4));\n'
  if pin=='range':
   extra+='asm volatile("shf.l.wrap.b32 %0, %1, %1, 5;" : "=r"(o.scale) : "r"(input_o.scale >> 5));\n'
  result=result[:begin]+sig+extra+result[end:]
 return result
def post_patch(src,redecode=False):
 old=_SY153+'Slot sl{};';assert src.count(old)==1;src=src.replace(old,'int NT = 1, te_seq = 0;');old=((_SP130+');\n')+_SP504);assert src.count(old)==1;src=src.replace(old,'NT = (decode_slot(S, decode_code(S, code).slot).n + 7) >> 3;');anchor=_SB264;after=(('\nint code_post = code'+_SP124+'ode_post));\n'+_SP130+'_post);\n')+_SX278)
 if src.count(anchor)==1:
  src=src.replace(anchor,anchor+after)
 else:
  assert 'namespace q9me {' in src;anchor=_SB335;assert src.count(anchor)==1;src=src.replace(anchor,after+'\n'+anchor)
 if redecode:
  begin=src.index(_SX278,src.index('int code_post = code;'));end=src.index('++te_seq;',begin);tail=src[begin:end];import re;tail=re.sub(r'\bNT\b','NT_post',tail);tail=re.sub(r'\bgot\b','got_post',tail);anchor=_SX278;tail=tail.replace(anchor,anchor+'\nconst int NT_post = (sl.n + 7) >> 3;\nconst int rs_post = range_size(S, code_post);\nconst int got_post = rs_post - (code_post & (rs_post - 1));');src=src[:begin]+tail+src[end:]
 return src
def code_pack(src):
 old='int NT = 1, te_seq = 0;';assert src.count(old)==1;src=src.replace(old,'int NT = 1;\nstatic_assert(MAX_SLOTS * (ITEMS_A + RT_B * KCH) < (1u << 28), "code packing bound");\nuint32_t code_seq = 0;');old='const int got = rs - (code & (rs - 1));';assert src.count(old)==1;src=src.replace(old,(_SP153+('code_seq = (uint32_t(code) << 4) | (code_seq & 15u)'+_SP124+'ode_seq));\n')));old='int code_post = code'+_SP124+'ode_post));';assert src.count(old)==1;src=src.replace(old,'asm volatile("" : "+r"(code_seq));\nconst int code_post = int(code_seq >> 4);');assert src.count('te_cnt, te_seq)')==3;src=src.replace('te_cnt, te_seq)','te_cnt, int(code_seq & 15u))');assert src.count('++te_seq;')==1;src=src.replace('++te_seq;','code_seq = (code_seq + 1u) & 15u;');return src
LH_ON=int(os.environ.get("LH_ON","1"))
_lh_source_parent=_h17c_s9_source
def _h17c_s9_source(src):
 native=_lh_source_parent(src);return native+"\n"+code_pack(post_patch(_lh_patch(native,triplet=True,pin=None))).replace("s9me","s9lh")
class _LhFold:
 def __init__(self,module):self.module=module
 def __getattr__(self,name):return getattr(self.module,name)
 def s9me_init(self):
  result=self.module.s9me_init();self.module.s9lh_init();return result
 def s9me_set_l2pf(self,*args):
  self.module.s9me_set_l2pf(*args);self.module.s9lh_set_l2pf(*args)
 def s9me_stream(self,*args):
  return(self.module.s9lh_stream if LH_ON else self.module.s9me_stream)(*args)
_lh_build_parent=_h17c_s9_build
def _h17c_s9_build():
 global _H17C_S9;result=_lh_build_parent()
 if not isinstance(result,_LhFold):
  result=_LhFold(result);_H17C_S9=result
 return result
_QP4_ENABLED=int(os.environ.get('DL_QP4','1'))
if _QP4_ENABLED:
 _qp4_parent=kernel_fn;_qp4_defaults=(QP_C1,QP_P1)
 def kernel_fn(data,state):
  global QP_C1,QP_P1;cfg=data['config'];active=cfg['tokens']==1 and cfg['q_len']==1 and cfg['window']>0;QP_C1,QP_P1=(4,1)if active else _qp4_defaults
  try:
   return _qp4_parent(data,state)
  finally:
   QP_C1,QP_P1=_qp4_defaults
_PM_EVICT=int(os.environ.get('PM_EVICT','1'))
def _pm_evict_source(src):
 def one(old,new):
  nonlocal src;assert src.count(old)==1,('pm evict anchor',old[:80],src.count(old));src=src.replace(old,new)
 lo=src.index(_SP5+'256,2) void flat_main(');hi=src.index('\n}\n}\n\nvoid pm_run',lo)+2;entry=src[lo:hi].replace('void flat_main(','void flat_evict(');entry=entry.replace('segment<true>(','segment<true,true>(');src=src[:hi]+'\n'+entry+src[hi:];one('template<bool PRODUCER>\n',_SB192+'>\n');helper=('\ntemplate<bool EVICT> '+_SY0+('kv_copy16(unsigned d,const void* s,uint64_t policy,int bytes=16) {\n  if constexpr(EVICT) {\n    '+_SP190+'cache_hint [%0], [%1], 16, %2, %3;"\n      :: "r"(d),"l"(s),"r"(bytes),"l"(policy));\n  } else copy16(d,s,bytes);\n}\n'));one(_SY0+'copy4(',helper+('\n'+_SY0+'copy4('));assert src.count('copy16(ka+offset+u*2048,a.kc')==3;assert src.count('copy16(va+offset+u*2048,a.vc')==3;src=src.replace('copy16(ka+offset+u*2048,a.kc','kv_copy16<EVICT>(ka+offset+u*2048,a.kc');src=src.replace('copy16(va+offset+u*2048,a.vc','kv_copy16<EVICT>(va+offset+u*2048,a.vc');one('    int q=t-NT,chunk=q%8,row=q/8,stop=min(end,length);',(_SX486+('    uint64_t kv_policy=0;\n    if constexpr(EVICT) asm("'+_SB49+'first.L2::evict_first.b64 %0, 1.0;" : "=l"(kv_policy));')));src=src.replace('a.kc+src);','a.kc+src,kv_policy);').replace('a.vc+src);','a.vc+src,kv_policy);');src=src.replace('a.kc,0);','a.kc,kv_policy,0);').replace('a.vc,0);','a.vc,kv_policy,0);');one('      unsigned ka=smaddr(s.k+slot*TILE_BYTES),va=smaddr(s.v+slot*TILE_BYTES);',(_SB465+'      if constexpr(EVICT) {ka+=offset; asm volatile("" : "+r"(ka)); va=ka+PIPE*TILE_BYTES;}\n      constexpr bool pm_inline_gpr=true; // PM_EVICT_INLINE_BOTH\n      const unsigned kv_offset=EVICT?0:offset;'));src=src.replace('ka+offset+u*2048','ka+kv_offset+u*2048').replace('va+offset+u*2048','va+kv_offset+u*2048');one('void pm_run(torch::Tensor q,','static int pm_evict_mode=0;\nvoid pm_set(int mode) {pm_evict_mode=mode;}\nvoid pm_run(torch::Tensor q,');one(_SX271,('  '+_SP307+'\n'+_SX271));one('cudaFuncSetAttribute(pm_att::flat_main,','cudaFuncSetAttribute(entry,');one('cudaLaunchKernelEx(&config,pm_att::flat_main,a)','cudaLaunchKernelEx(&config,entry,a)');return src
_PM_CUDA=_pm_evict_source(_PM_CUDA)
_PM_CPP+='\nvoid pm_set(int);\n'
class _PmEvictModule:
 def __init__(self,native):self.native=native
 def __getattr__(self,name):return getattr(self.native,name)
 def pm_run(self,*args):
  self.native.pm_set(_PM_EVICT);return self.native.pm_run(*args)
def _pm_build():
 global _PM_EXT
 if _PM_EXT is None:
  load_inline=_s43b_fast_inline;flags=['-O3',_SP37,_SX103,'-Xptxas=-v'];name='pm_layer_'+hashlib.sha256((_PM_CPP+_PM_CUDA+str(flags)).encode()).hexdigest()[:10];_PM_EXT=load_inline(name=name,cpp_sources=_PM_CPP,cuda_sources=_PM_CUDA,functions=['pm_run','pm_resources','pm_set'],extra_cuda_cflags=flags)
 return _PmEvictModule(_PM_EXT)
PDL_D32_CODE=int(os.environ.get('PDL_D32_CODE','1'))
PDL_D32_MODE=int(os.environ.get('PDL_D32_MODE','1'))
assert PDL_D32_CODE in(0,1)and PDL_D32_MODE in(0,1)
assert PDL_D32_CODE or not PDL_D32_MODE
if PDL_D32_CODE:
 _pdm_bf,_pdm_cpp,_pdm_s9,_pdm_dl=_H17C_FOLD_SOURCES
 def _pdm_once(s,a,b):
  assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
 _pdm_dl=_pdm_once(_pdm_dl,_SB169,_SX168);_pdm_old=_SX281;assert _pdm_dl.count(_pdm_old)==2;_pdm_dl=_pdm_dl.replace(_pdm_old,'if constexpr (!pdm_entry) '+_pdm_old);_pdm_old='const uint4 r = *'+_SX1+'p.branch + base);';assert _pdm_dl.count(_pdm_old)==2;_pdm_dl=_pdm_dl.replace(_pdm_old,'uint4 r; if constexpr (pdm_entry) r = __ldcg('+_SX1+'p.branch + base)); else r = *'+_SX1+'p.branch + base);');_pdm_entry=_SB289;_pdm_dl=_pdm_once(_pdm_dl,_pdm_entry,_pdm_entry+('\n'+_SB261+_SY275+_SY470));_H17C_FOLD_SOURCES=(_pdm_bf,_pdm_cpp,_pdm_s9,_pdm_dl)
_pdm_active=False
_pdm_parent_boundary=_boundary
def _boundary(*args,**kwargs):
 global DL_BNDX;saved=DL_BNDX;early=kwargs.get('early',args[4]if len(args)>4 else False)
 if _pdm_active and early and saved==1:DL_BNDX=2
 try:return _pdm_parent_boundary(*args,**kwargs)
 finally:DL_BNDX=saved
_pdm_parent_kernel=kernel_fn
def kernel_fn(data,state):
 global _pdm_active;cfg=data['config'];_pdm_active=bool(PDL_D32_MODE and cfg['tokens']==32 and cfg['q_len']==1 and cfg['window'])
 try:return _pdm_parent_kernel(data,state)
 finally:_pdm_active=False
def _evf_vkb_source(src):
 def one(old,new):
  nonlocal src;assert src.count(old)==1,(old[:80],src.count(old));src=src.replace(old,new)
 one(_SY52+',int FA=0>\n',(_SY52+',int FA=0,bool EVF=false>\n'));start=src.index('            const int key0=tid>>3,c=tid&7;');stop=src.index('#endif',start)+len('#endif');native=src[start:stop];hinted=native[:native.index('#if KB_EVF')]+native.split('#if KB_EVF\n',1)[1].split('#else',1)[0];old=_SX456+_SX479;new='''            uint32_t z;
            asm volatile("shr.u32 %0, %1, 31;" : "=r"(z) : "r"(tid));
            const uint32_t base=smem_u32(sm+slot*32768)^z;
            const uint32_t kd=base+(c>>2)*8192+key0*64+((c&3)^((key0>>1)&3))*16;
            const uint32_t vd=base+16384+key0*128+((c^(key0&7))*16);''';assert hinted.count(old)==1;hinted=hinted.replace(old,new).replace('0x12F0000000000000ull','0x13F0000000000000ull');src=src[:start]+'if constexpr(EVF) {\n'+hinted+'\n} else {\n'+native+'\n}\n'+src[stop:];one(_SP281+_SY1+_SP47,(_SP281+_SY1+_SX8+'    '+_SB2+_SP20+',1,true>,'+_SY1+_SP47));one(_SB456,('  '+_SP462));one(_SB483,'if(c==8)snode2_m218::launch<8,1>(p,heads);else if(std::getenv("VKB_SNODE") && std::atoi(std::getenv("VKB_SNODE")))snode2_m218::launch<4,1>(p,heads);else snode2_m218::launch<4>(p,heads);');return '#include <cstdlib>\n'+src
AT_CUDA_SRC=_evf_vkb_source(AT_CUDA_SRC)
def q9_sc0_interleave_patch(src:str)->str:
 assert "namespace q9me {" in src
 for off in(0,16):
  old=f"sdq_lds<ITEM_CODE_BYTES + {off}>(st + o.scale)";new=f"sdq_lds<{off}>(st + o.scale)";assert src.count(old)==1;src=src.replace(old,new,1)
 old_stage=_SY395+_SX459;new_stage='const uint32_t STAGE = (uint32_t)args.stage_bytes + (MOE_HELPER ? PAIR * SC_ITEM_BYTES : 0);\nconst uint32_t sc0 = smem_u32(smem);\nuint8_t* tab = smem + stages * STAGE'+_SX351+';';assert src.count(old_stage)==1;src=src.replace(old_stage,new_stage,1);old_dst="const uint32_t dst = sc0 + s * SC_ITEM_BYTES;";new_dst="const uint32_t dst = smem0 + s * STAGE + (STAGE - SC_ITEM_BYTES);";assert src.count(old_dst)==1;src=src.replace(old_dst,new_dst,1);old_lo=_SY95;new_lo=((_SY344+'STAGE - SC_ITEM_BYTES;\n')+_SP474);assert src.count(old_lo)==1;src=src.replace(old_lo,new_lo,1);return src
Q9_EXACT=int(os.environ.get("Q9_EXACT","1"))
_q8_final_parent=_hx_final
def _hx_final(src):
 native=_q8_final_parent(src)
 if not Q9_EXACT or "namespace q9me {" not in native:return native
 return code_pack(post_patch(q9_sc0_interleave_patch(_lh_patch(native,triplet=False,pin=True))))
P4_ON=int(os.environ.get('P4_ON','1'))
_P4={}
def _p4_once(s,old,new):
 assert s.count(old)==1,(s.count(old),old[:80]);return s.replace(old,new)
if P4_ON:
 _F2_CUDA=_p4_once(_F2_CUDA,'int nr,pf;};','int nr,pf;const float* pw;};');_p4_store='  '+_SB36+'i/16)*p.N+g*16+i%16]=__float2bfloat16(v);';assert _F2_CUDA.count(_p4_store)==2;_F2_CUDA=_F2_CUDA.replace(_p4_store,'  const float b='+_SX2+'v));\n  float ss=b*b;'+_SB21+'d=8;d;d>>=1)ss+='+_SY25+'ss,d,16);\n  if((i&15)==0)p.part[(i/16)*256+g]=ss;\n  '+_SB36+'i/16)*p.N+g*16+i%16]='+_SB5+'b*__ldg(f.pw+g*16+i%16));');_F2_CUDA=_p4_once(_F2_CUDA,'int64_t mode,int64_t pdl){','int64_t mode,int64_t pdl,torch::Tensor pw){');_F2_CUDA=_p4_once(_F2_CUDA,' f.xr=xr.data_ptr<float>();',' f.pw=pw.data_ptr<float>();\n f.xr=xr.data_ptr<float>();');_F2_BIND=_p4_once(_F2_BIND,'int64_t,int64_t,int64_t);',_SY82+'torch::Tensor);')
_p4_parent_srcs=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 srcs=_p4_parent_srcs(srcs)
 if not P4_ON:return srcs
 s=srcs['moe_tiny_s20.cu'];a=s.index(_SY107+'>');b=s.index(_SY166,a);body=s[a:b];body=_p4_once(body,'bool EARLY = false>','bool EARLY = false, bool FOLD = false>');body=_p4_once(body,_SB13+'r = begin; r < end; ++r) {',(('if constexpr(FOLD){\n float sum=0.f;'+_SX23+'j=0;j<8;++j)sum+=__ldc'+_SB50+'float*>(args.xn)+warp*256+j*32+lane);'+_SX23+'d=16;d;d>>=1)sum+='+_SY25+'sum,d);\n if(lane==0)t_slot_of[warp]=__float_as_int(rsqrtf(sum*(1.f/H)+args.pre_eps));\n ')+_SX49+_SB13+'r = begin; r < end; ++r) {'));body=_p4_once(body,_SP126+'args.pre_w) {',_SP126+'!FOLD && args.pre_w) {');body=_p4_once(body,'gt'+_SB4+'gt * gE)); up'+_SB4+'up * gE));','float gain=gE;\nif constexpr(FOLD)gain*=__int_as_float(t_slot_of[t_route_tok[route0+tok]]);\ngt'+_SB4+'gt * gain)); up'+_SB4+'up * gain));');s=s[:a]+body+s[b:];a=s.index(_SB9+'256, 2) tiny_phase8_joined_e(');b=s.index('\n}',a)+2;entry=s[a:b].replace('tiny_phase8_joined_e(','tiny_phase8_joined_p4(').replace(_SB108+'>',_SB108+', true>');s=s[:b]+'\n'+entry+s[b:];init=((_SY332+'8_joined_e));\n'+_SB2+'tiny_phase8_joined_e, ')+_SY1+'\n'+_SY286);s=_p4_once(s,init,init+'\n'+init.replace('tiny_phase8_joined_e','tiny_phase8_joined_p4'));s=_p4_once(s,_SB277,_SX466+' else '+_SB277);srcs['moe_tiny_s20.cu']=s;return srcs
def _p4_input(x):
 if P4_ON and _P4.get('active')and x is _P4['p']:
  _P4['active']=False;return _P4['ss']
 return None
R17_B2_FULL=int(os.environ.get('R17_B2_FULL','1'))
_W9NS_RG16=int(os.environ.get("DL_W9NS_RG16","1"))
DL_MOE_MODE=dict(DL_MOE_MODE)
DL_MOE_MODE[128]=(16 if _W9NS_RG16 else 0,4,1)
DL_MOE_256_ON=int(os.environ.get("DL_MOE_256_ON","1" if(S51_A94_PLUS_ORESC or S51_A103_V32_RSB)else "0"))
if DL_MOE_256_ON:
 DL_MOE_MODE[256]=(16,4,1)
def _q9_fin1_patch(src):
 anchor='for (int i = 0; i < nf; i += 2) {';assert src.count(anchor)==1;start=src.index(anchor);end=src.index('{',start)+1;depth=1
 while depth:
  depth+=(src[end]=='{')-(src[end]=='}');end+=1
 body='for (int i = 0; i < nf; ++i) {'+_SY55+'float2 v0[TOPK];\nconst int f0 = S.f_lo + i;\n'+_SX478+_SY68+_SB227+_SY124+';\n'+_SY68+_SP228+_SX228+'}\n}';return src[:start]+body+src[end:]
Q9_FIN1_ON=int(os.environ.get("Q9_FIN1_ON","1"))
_q9_fin1_parent=_hx_final
def _hx_final(src):
 native=_q9_fin1_parent(src);return _q9_fin1_patch(native)if Q9_FIN1_ON and "namespace q9me {" in native else native
_CJQ_F1=_SY282
_CJQ_SQ='if (g == 0) {\n'+_SB149+_SY148+'}'
_CJQ_SQ_ON='if (g == 0) {\n'+_SX312+_SP491+'} else {\n'+_SB149+_SY148+'}\n}'
_CJQ_REL=_SB318+_SB153+_SY273+'}\n'+_SX47+_SP150+'}'
_CJQ_REL_ON=((('if (!MOE_W8) {\n__syncwarp();\nint cjq_last = 0;\nif (lane == 0) cjq_last = te_last_arrival(tcnt + (tseq & 15)) ? 1 : 0;\ncjq_last = '+_SX13+' cjq_last, 0);\nif (cjq_last) {\nif (lane < n) {\nfloat cjq_tot = 0.f;\n')+_SX0+'sw = 0; sw < NWARP; ++sw) cjq_tot += cjq_sq[tseq & 1][sw][lane'+_SY123+'sl.route0 + lane, cjq_tot);\n}\n'+_SY96+_SP96+_SY273+'}\n}\n'+_SX47+_SP150+'}'))
_CJQ_F0='const float f1 = 1.f + '+_SB1+'args.norm_w[h1]);\n'
_CJQ_DECL=(_SX517+(_SP86+'f1_last[2];'))
def _cjq_rep(text,old,new,count):
 assert text.count(old)==count,("cjq anchor",old[:80],text.count(old),count);return text.replace(old,new)
def _cjq_lq(full):
 start=full.index("\n#ifndef DL_PDL_ENTRY",full.index("}  // namespace s9me"));lq=full[start:];assert "namespace s9lh {" in lq and "namespace s9me {" not in lq;lq=lq.replace("s9lh","s9lq");lq=_cjq_rep(lq,_CJQ_DECL,_CJQ_DECL+('\n__shared__ '+_SB218),1);cut=lq.index(_CJQ_F1);head,tail=lq[:cut],lq[cut:];tail=_cjq_rep(tail,_CJQ_F0,_CJQ_F0+"const bool cjq_sm = !MOE_W8;\n",2);tail=_cjq_rep(tail,_CJQ_SQ,_CJQ_SQ_ON,2);tail=_cjq_rep(tail,_CJQ_REL,_CJQ_REL_ON,2);return head+tail
_cjq_source_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_cjq_source_parent(src);return full+"\n"+_cjq_lq(full)
class _CjqFold(_LhFold):
 def s9me_init(self):return self.module.s9lq_init()
 def s9me_set_l2pf(self,*args):self.module.s9lq_set_l2pf(*args)
 def s9me_stream(self,*args):return self.module.s9lq_stream(*args)
def _h17c_s9_build():
 global _H17C_S9
 if _H17C_S9 is not None:return _H17C_S9
 from torch.utils.cpp_extension import load,_get_build_directory;from sglang.kernels.jit.utils.compile.paths import DEFAULT_INCLUDE,KERNEL_PATH;import tvm_ffi.libinfo;includes=list(DEFAULT_INCLUDE)+[str(KERNEL_PATH/"csrc"),tvm_ffi.libinfo.find_include_path(),tvm_ffi.libinfo.find_dlpack_include_path()];bf,cpp,s9,dl=_H17C_FOLD_SOURCES;fd=_h17c_s9_source(s9);fd=fd[:fd.index("namespace s9me {")]+fd[fd.index("namespace s9lq {"):];dl2=dl[:dl.index("template <int H>")]+"}\n#include <cooperative_groups.h>\n"+dl[dl.index("namespace dlbnd {"):dl.index("void dl_rmsnorm(")];sources={"fold.cu":_s43b_slim(fd),"bf16_proj.cu":_s43b_slim(bf),"dl_glue.cu":_s43b_slim(dl2)};functions=[f.replace("s9me_","s9lq_",1)for f in EXT_FUNCTIONS if f.startswith("s9me_")]+["crs_run","bf_set_pdl2_host","dl_boundary"];bind=_s43b_slim(_SX24+cpp+S9_CPP_SRC.replace("s9me_","s9lq_")+DL_CPP_SRC+_SX290+"".join('m.def("'+f+'",&'+f+');\n' for f in functions)+"}\n");flags,_=_arch_flags();flags=flags+["-DSGL_CUDA_ARCH=900"];name="h17c_fold_native_"+hashlib.sha1(("".join(sources.values())+bind+str(flags)).encode()).hexdigest()[:12];directory=_get_build_directory(name,False);paths=[]
 for filename,text in list(sources.items())+[("bind.cpp",bind)]:
  path=os.path.join(directory,filename);_write_if_changed(path,text);paths.append(path)
 module=load(name=name,sources=paths,extra_cflags=["-O3","-fno-gnu-unique"],extra_cuda_cflags=flags+["-Xcompiler","-fno-gnu-unique"],extra_include_paths=includes,extra_ldflags=["-lcublasLt"],with_cuda=True);_H17C_S9=_CjqFold(module);return _H17C_S9
WDS_PB_ON=int(os.environ.get('WDS_PB_ON','1'))
def _wds_pb_patch(src):
 def one(old,new):
  nonlocal src;assert src.count(old)==1,('WDS_PB anchor',src.count(old),old[:90]);src=src.replace(old,new,1)
 first='const int rs0 = range_size(S, code0);\nconst uint32_t need = (rs0 == 32 ? 0xffffffffu : ((1u << rs0) - 1u)) << id.kc;\nif (!bitem && (rdy_mask & need) != need) {\nwhile (true) {\n'+_SP298+_SP234+r"""__nanosleep(32);
}
"""+_SX16+r"""}
""";one(first,'');begin=src.index('if (bitem && id.phase) {');end=src.index('if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);',begin);old=src[begin:end];assert old.count('ld_acquire(args.doneA')==1;one(old,'');wait="""// Weight bytes are already in flight; inter reads still require doneA.
if (id.phase && (bitem || i == i0)) {
const uint32_t nb = bitem ? (((1u << PAIR) - 1u) << (id.kc + i))
  : ((rs == 32 ? 0xffffffffu : ((1u << rs) - 1u)) << id.kc);
if ((rdy_mask & nb) != nb) {
while (true) {
"""+_SP298+'if ((rdy_mask & nb) == nb) break;\n__nanosleep(32);\n}\n'+_SX16+r"""}
}
""";anchor='tma_load_1d_hint('+_SP507+'}\n__syncwarp();\n';one(anchor,anchor+wait);one('#else\nif (!skip_w)\n'+_SX72,'#else\n'+wait+('if (!skip_w)\n'+_SX72));return src
_wds_pb_select=_lv32_select
def _lv32_select(source,arm,ssq):
 src=_wds_pb_select(source,arm,ssq);return _wds_pb_patch(src)if ssq and arm==1 and WDS_PB_ON else src
NG7_PEEL256=int(os.environ.get('NG7_PEEL256','1'))
import os
NG1_MODE=int(os.environ.get('NG1_MODE','2'))
def _ng1_patch(src,mode):
 assert mode in(0,1,2,3)
 if not mode:
  return src
 split,pipe=bool(mode&1),bool(mode&2)
 def one(old,new):
  nonlocal src;assert src.count(old)==1,('NG1 anchor',src.count(old),old[:100]);src=src.replace(old,new,1)
 start=src.index(_SX28+_SY0+'run_range_wgh(');end=src.index(_SX28+_SY0+'compute_item_wgh(',start);hot=src[start:end];load='const uint4 cw=lds128_a(st+L.code+(ig/2)*18432+(ig%2)*512);';assert hot.count(load)==1
 if pipe:
  hot=hot.replace(_SP0+'ig=0;ig<4;++ig) {',('uint4 cw=lds128_a(st+L.code);\n'+_SP0+'ig=0;ig<4;++ig) {'),1);hot=hot.replace(load,_SP479,1);anchor=_SP97+'}\n}\n}';assert hot.count(anchor)==1;tail='\ncw=cw_next;\n';hot=hot.replace(anchor,(_SP97+'}')+tail+'}\n}',1)
 if split:
  hot=hot.replace('wg_commit();wg_wait<1>();','wg_commit();\nif (h == PAIR-1 && ig == 3 && g == 4/GK-1) {\n__syncwarp();\n'+_SY483+'}\nwg_wait<1>();',1)
 src=src[:start]+hot+src[end:]
 if split:
  one(_SP275,('const uint32_t wempty0 = ready0;\nstatic_assert(!MOE_HELPER, "NG1 owns the third barrier bank");\n'+_SP275));one(_SP202,(_SP202+'\nmbar_init(wempty0 + 8 * s, NCONS);'));one('(MOE_HELPER?3:2)*MAX_STAGES*sizeof(uint64_t)','3*MAX_STAGES*sizeof(uint64_t)');old=_SX476;one(old,_SY483+old);one('if (lane == 0) mbar_arrive(empty0 + 8 * s);\nif (++s == stages)','if (lane == 0) { mbar_arrive(wempty0 + 8*s); mbar_arrive(empty0 + 8*s); }\nif (++s == stages)');one('if (rnd > 0'+_SY56+'const uint32_t sbase','if (rnd > 0) mbar_wait(wempty0 + 8 * s, (rnd - 1) & 1);\nconst uint32_t sbase');one(_SY135+'#if MOE_GATHER',('if (rnd > 0'+_SY56+_SY135+'#if MOE_GATHER'));one('if (!skip_w)\n'+_SX72,('if (rnd > 0) mbar_wait(empty0 + 8*s, (rnd-1)&1);\nif (!skip_w)\n'+_SX72))
 src+=('\nextern "C" int ng1_args_layout(int k) {\nswitch(k) {\ncase 0: return sizeof(w9sq::Args);\ncase 1'+_SP116+'rcap);\ncase 2'+_SP116+'l2pf);\ncase 3'+_SP116+'mode_hi);\ncase 4'+_SP116+'mode);\ndefault: return -1;\n}\n}\n');return src
_ng1_parent_select=_lv32_select
def _lv32_select(source,arm,ssq):
 src=_ng1_parent_select(source,arm,ssq);return _ng1_patch(src,NG1_MODE)if ssq and arm==1 else src
S33_ALL_OFF=int(os.environ.get("S33_ALL_OFF","0"))
S33_OS3_S9_PEEL=0 if S33_ALL_OFF else int(os.environ.get("OS3_S9_PEEL","1"))
S33_OS3_S9_LDS_PIPE=0 if S33_ALL_OFF else int(os.environ.get("OS3_S9_LDS_PIPE","1"))
S33_OS3_Q9_PEEL=0 if S33_ALL_OFF else int(os.environ.get("OS3_Q9_PEEL","0"))
S33_OS3_Q9_LDS_PIPE=0 if S33_ALL_OFF else int(os.environ.get("OS3_Q9_LDS_PIPE","0"))
S33_OS5_SMALL_ELECT=0 if S33_ALL_OFF else int(os.environ.get("OS5_SMALL_ELECT","3"))
S33_OS4_LUT=0 if S33_ALL_OFF else int(os.environ.get("OS4_O1_TILE_LUT","1"))
S33_OS4_EPI=0 if S33_ALL_OFF else int(os.environ.get("OS4_EPILOGUE_OPT","1"))
S33_OS2_S9=0 if S33_ALL_OFF else int(os.environ.get("OS2_S9_EARLY_LAUNCH","1"))
S33_OS2_Q9=0 if S33_ALL_OFF else int(os.environ.get("OS2_Q9_EARLY_LAUNCH","2"))
S33_WDS_92_ON=0 if S33_ALL_OFF else int(os.environ.get("S33_WDS_92_ON","1"))
OS1_NG40_V32=0 if S33_ALL_OFF else int(os.environ.get("OS1_NG40_V32","1"))
def _s33_once(s:str,old:str,new:str,label:str="s33")->str:
 assert s.count(old)==1,(label,s.count(old),old[:100]);return s.replace(old,new,1)
def _s33_replace_exact(text:str,old:str,new:str,count:int=1,label:str="")->str:
 found=text.count(old);assert found==count,f"{label}: expected {count} occurrences, found {found}\nOLD:\n{old[:240]}";return text.replace(old,new,count)
def _s33_seg(s:str,start:str,end:str,fn)->str:
 i=s.index(start);j=s.index(end,i)if end else len(s);return s[:i]+fn(s[i:j])+s[j:]
def _os3_apply_peel_q9_s9(part:str,ns:str)->str:
 old_p0=_SP623+r"""#endif
}""";new_p0=(_SX369+(('#if MOE_GATHER\n__nv_bfloat16* row0 = args.inter + (uint32_t)(((id.rt'+_SP40+') * RPITCH) + (col & 127));\nif (tok < n) row0[0] = v0;\n')+_SP167+"""
#else
__nv_bfloat16* row0 = args.inter + (uint32_t)((sl.route0 + tok) * I + col);
if (tok < n) row0[0] = v0;
if (tok + 1 < n) row0[I] = v1;
#endif"""));part=_s33_replace_exact(part,old_p0,new_p0,count=3,label=f"{ns}:p0_swiglu");old_p1=_SP162+_SY387;new_p1=_SP385+_SX402;part=_s33_replace_exact(part,old_p1,new_p1,count=3,label=f"{ns}:p1_ybuf")
 if ns=="s9lq":
  part=_s33_replace_exact(part,('__shared__ '+_SB218+'\n'),(_SY34+_SB218+'\n'),count=1,label="s9lq:cjq_align",);old_cjq_store=_SX312+_SP491+'} else {';new_cjq_store=r"""if (cjq_sm) {
*"""+_SY32+'&cjq_sq[tseq & 1][w][tok]) = make_float2(s0, s1);\n} else {';part=_s33_replace_exact(part,old_cjq_store,new_cjq_store,count=2,label="s9lq:cjq_float2")
 old_pre_donea=_SY583+_SX399+_SP234+_SP300+r"""}""";new_pre_donea='} else {\nif (id.slot != rdy_slot) { rdy_slot = id.slot; rdy_mask = 0; }\n}';part=_s33_replace_exact(part,old_pre_donea,new_pre_donea,count=1,label=f"{ns}:pre_donea");ie_suffix=" || i < pre_n" if ns=="q9me" else "";ie_cond=" && i >= pre_n" if ns=="q9me" else "";old_loop_donea=f"""for (int i = i0; i < rs; i += PAIR) {{
if (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) {{ if (lane == 0) nxt = claim0 + atom_grab(work, grab_lim); grabbed = true; }}
if (bitem && id.phase) {{
const uint32_t nb = ((1u << PAIR) - 1u) << (id.kc + i);
if ((rdy_mask & nb) != nb) {{
while (true) {{
const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
if ((rdy_mask & nb) == nb) break;
__nanosleep(128);
}}
fence_proxy_async_global();
}}
}}
const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0){ie_suffix};
if (rnd > 0 && !issued_early) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
const uint32_t sbase = smem_u32(smem + s * STAGE);
if (lane == 0 && !issued_early) stage_code[s] = code0 + i;
#if MOE_TMA
if (lane == 0 && early_g && i == i0) mbar_arrive_expect_tx(full0 + 8 * s, PAIR * (tx - (skip_w ? 0u : (uint32_t)ITEM_BYTES)));
if (lane == 0 && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0){ie_cond}) {{
mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);
if (!skip_w)
for (int sub = 0; sub < PAIR; ++sub)
tma_load_1d_hint(sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
}}
__syncwarp();""";new_loop_donea=f"""for (int i = i0; i < rs; i += PAIR) {{
if (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) {{ if (lane == 0) nxt = claim0 + atom_grab(work, grab_lim); grabbed = true; }}
const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0){ie_suffix};
if (rnd > 0 && !issued_early) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
const uint32_t sbase = smem_u32(smem + s * STAGE);
if (lane == 0 && !issued_early) stage_code[s] = code0 + i;
#if MOE_TMA
if (lane == 0 && early_g && i == i0) mbar_arrive_expect_tx(full0 + 8 * s, PAIR * (tx - (skip_w ? 0u : (uint32_t)ITEM_BYTES)));
if (lane == 0 && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0){ie_cond}) {{
mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);
if (!skip_w)
for (int sub = 0; sub < PAIR; ++sub)
tma_load_1d_hint(sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
}}
__syncwarp();
if (bitem && id.phase) {{
const uint32_t nb = ((1u << PAIR) - 1u) << (id.kc + i);
if ((rdy_mask & nb) != nb) {{
while (true) {{
const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
if ((rdy_mask & nb) == nb) break;
__nanosleep(32);
}}
fence_proxy_async_global();
}}
}}""";part=_s33_replace_exact(part,old_loop_donea,new_loop_donea,count=1,label=f"{ns}:loop_donea");part=_s33_replace_exact(part,_SX148,_SX94,count=1,label=f"{ns}:doneb_poll",);part=_s33_replace_exact(part,_SX263,_SB467,count=1,label=f"{ns}:xn_poll",)
 if ns=="s9lq":
  old_s_rr=_SB446+'else if (NT == 4) run_range<3>(cn'+_SP33+'\n'+_SP447+'else run_range<3>(cn'+_SP33+'\n#endif\n};\n'+_SY475+'#pragma unroll 1\n'+_SB264;new_s_rr=(_SB397+('else if (NT == 2) '+_SX56+('else run_range<3>(go'+_SP33)));part=_s33_replace_exact(part,old_s_rr,new_s_rr,count=1,label="s9lq:collapse_rr")
 return part
def _os3_apply_lds_pipe_q9_s9(part:str,ns:str)->str:
 if ns=="s9lq":
  old_lane=_SX585+_SB416+_SP476;new_lane=((_SB478+'\n#if MOE_HELPER || MF_LOCAL\n'+_SP466+('\n#else\no.scale'+_SP356+'#endif\n'))+_SB416+(_SP476+'\nasm volatile("shf.l.wrap.b32 %0, %0, %0, 0;" : "+r"(o.lb1));\nasm volatile("shf.l.wrap.b32 %0, %0, %0, 0;" : "+r"(o.lb4));'));part=_s33_replace_exact(part,old_lane,new_lane,count=1,label="s9lq:pin_lane_off");old_ci0=(_SY370+_SX341+'1 + 0, cw, sw'+_SX40+'\n'+_SP99+(_SX341+'4 + np * 16 * BROW + 0, cw, sw'+_SP38+'0'+_SX42+'}'));new_ci0='const uint4 cw = sdq_lds<0>(st + o.code);\nconst uint4 sw = sdq_lds<0>(st + o.scale);\n'+_SX368+_SP99+_SP401+r"""}""";part=_s33_replace_exact(part,old_ci0,new_ci0,count=1,label="s9lq:ci_h0");old_ci1=(_SY370+_SP340+'1 + 128, cw, sw'+_SX40+'\n'+_SP99+(_SP340+'4 + np * 16 * BROW + 128, cw, sw'+_SP38+'128'+_SX42+'}'));new_ci1='const uint4 cw = sdq_lds<512>(st + o.code);\nconst uint4 sw = sdq_lds<16>(st + o.scale);\n'+_SY368+_SP99+_SX401+r"""}""";part=_s33_replace_exact(part,old_ci1,new_ci1,count=1,label="s9lq:ci_h1");part=_s33_replace_exact(part,_SY95,((_SY344+'ITEM_CODE_BYTES;\n')+_SP474),count=1,label="s9lq:lo_off_scale",)
 return part
def _os3_patch_q9_s9(src:str,ns:str,peel:int,lds_pipe:int)->str:
 if not peel and not lds_pipe:
  return src
 start=src.index("namespace "+ns+" {");end=src.index('\n#else\n'+_SB0+'uint4 tiny_ldg4',start);part=src[start:end]
 if peel:
  part=_os3_apply_peel_q9_s9(part,ns)
 if lds_pipe:
  part=_os3_apply_lds_pipe_q9_s9(part,ns)
 return src[:start]+part+src[end:]
def _os5_small_elect_patch(src:str,label:str="small")->str:
 start=src.index("if (warp == NWARP) {\n#if MOE_TMA\n");end=src.index(_SY108,start);region=src[start:end];anchor="if (warp == NWARP) {\n";election='unsigned smp_issue;'+_SY517+'}" : "=r"(smp_issue));\n';region=_s33_once(region,anchor,anchor+election,f"os5_{label}_elect_decl");subs=[(_SX502,"if (smp_issue && !issued_early) stage_code[s] = code0 + i;",),("if (lane == 0 && early_g && i == i0) mbar_arrive_expect_tx","if (smp_issue && early_g && i == i0) mbar_arrive_expect_tx",),(('if (lane == 0'+_SP183),('if (smp_issue'+_SP183),),("else if (hot) {\nif (lane == 0) {","else if (hot) {\nif (smp_issue) {",),("else {\nif (lane == 0) tma_load_1d(","else {\nif (smp_issue) tma_load_1d(",),]
 for idx,(old,new)in enumerate(subs):
  region=_s33_once(region,old,new,f"os5_{label}_sub_{idx}")
 return src[:start]+region+src[end:]
def _os4_lut_patch(src:str,is_wds:bool=False)->str:
 src=_s33_once(src,"uint8_t se[MAX_SLOTS];\n};","uint32_t se[MAX_SLOTS / 4];\n};","os4_sched_se",);old_decode=((_SB0+_SB482+'r.route0 = S.off[e] + r.c * S.chunk;\nreturn r;\n}'));new_decode=((_SB0+"""Slot decode_slot(const Sched& S, int slot) {
const uint32_t m = S.se[slot];
Slot r;
r.e = (int)(m & 31u);
r.c = 0;
r.n = (int)((m >> 5) & 127u);
r.route0 = (int)(m >> 12);
return r;
}"""));src=_s33_once(src,old_decode,new_decode,"os4_decode_slot");old_plan=((_SX342+'; q += 32)\n      S.se[q] = (uint8_t)expert;'));new_plan=((_SX342+""" / 4; q += 32) {
      const int c_idx = q - pre_n;
      const int n_q = min(chunk, ce - c_idx * chunk);
      const int r0_q = off + c_idx * chunk;
      S.se[q] = (uint32_t)expert | ((uint32_t)n_q << 5) | ((uint32_t)r0_q << 12);
    }"""));src=_s33_once(src,old_plan,new_plan,"os4_plan_sched")
 if is_wds:
  src=_s33_once(src,(_SY270+_SY154+(_SY67+'pos;')),(_SY270+_SY154+(_SY67+'((uint16_t)pos | ((uint16_t)l << 11));')),"os4_wds_bt_gather",);src=_s33_once(src,(_SP266+_SY154+(_SY67+'pos;')),(_SP266+_SY154+(_SY67+'((uint16_t)pos | ((uint16_t)e << 11));')),"os4_wds_bt_nogather",);old_fin_bsearch=((_SP519+_SX135+_SP274));new_fin_bsearch=(("""const uint16_t tr = (uint16_t)tok_route[tok * TOPK + k];
const int r = tr != 0xFFFFu ? (int)(tr & 2047u) : -1;
float coef = 0.f;
if (r >= 0) {
const int lo = (int)(tr >> 11);
const uint32_t rel = (uint32_t)(r - S.off[lo]);
"""+_SY486+_SY459));src=_s33_once(src,old_fin_bsearch,new_fin_bsearch,"os4_wds_fin_bsearch")
 else:
  old_fin_bsearch=((_SX135+_SP274));new_fin_bsearch=(('const int lo = (int)loc8[tok * TOPK + k];\nconst uint32_t rel = (uint32_t)(r - S.off[lo]);\n'+_SY486+_SY459));src=_s33_once(src,old_fin_bsearch,new_fin_bsearch,"os4_qs_fin_bsearch")
 return src
def _os4_epilogue_clean_patch(src:str,kind:str)->str:
 if kind=="s9lq":
  src=_q9_fin1_patch(src)
 if kind in("q9me","s9lq"):
  old_poll=_SX148
  if old_poll in src:
   src=_s33_once(src,old_poll,_SX94,f"os4_{kind}_doneb_sleep",)
 return src
def _os2_patch_tail_ns(src:str,ns:str,mode:int)->str:
 assert mode in(0,1,2,3),f"invalid early/clean mode={mode}"
 if not mode:
  return src
 ns_start=src.index("namespace "+ns+" {")if("namespace "+ns+" {")in src else 0;ns_end=src.index('\n#else\n'+_SB0+'uint4 tiny_ldg4',ns_start);part=src[ns_start:ns_end];begin=part.index('{\nint* fin_r = '+_SX53+'em);');split=part.index('consumer_bar();\n'+_SB13+'i = 0; i < nf;',begin);tail=part.index("\n__syncthreads();\nif (tid == 0) {\n__threadfence();\nconst int old = atomicAdd(args.ticket, 1);",split);prep=part[begin:split]+"}\n}\n";gather=part[split+len("consumer_bar();\n"):tail];assert gather.endswith("\n}\n}");gather=gather[:-len("\n}\n}")];decls=_SP149+'float* fin_c = '+_SY9+_SB466
 if _SB506 in prep:
  decls+=_SP230
 else:
  decls+=_SP315
 has_topk_sentinel=(_SX207)in part[tail:]
 if mode==1:
  topk_clean=""
  if has_topk_sentinel:
   topk_clean=(_SY402+('for (int i = tid; i < (R >> 2); i += THREADS) '+_SP2+(_SX207+')[i] = m1;\n}\n')))
  new_tail=f"""__syncthreads();
int os2_old = 0;
if (tid < NWARP * 32) {{
{decls}{gather}
griddep_launch_dependents();
}} else if (tid == NWARP * 32) {{
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
             : "=r"(os2_old) : "l"(args.ticket) : "memory");
sync_flag = (os2_old == args.grid - 1);
}}
__syncthreads();
#if MOE_TMA
if (tid == NWARP * 32 && args.l2pf && os2_old < (args.grid >> 1)) {{
const long long nsl = args.grid >> 1;
const long long per = ((args.l2pf_bytes + nsl - 1) / nsl + 15) & ~15LL;
const long long o0 = per * os2_old, o1 = (o0 + per < args.l2pf_bytes) ? o0 + per : args.l2pf_bytes;
for (long long o = o0; o < o1; o += 32768) {{
const uint32_t n = (uint32_t)((o1 - o < 32768 ? o1 - o : 32768)) & ~15u;
if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(args.l2pf + o), "r"(n) : "memory");
}}
}}
#endif
if (sync_flag) {{
const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
for (int i = tid; i < S.nsl * (RT_A / 4); i += THREADS) reinterpret_cast<uint4*>(args.doneA)[i] = zero4;
for (int i = tid; i < S.nsl; i += THREADS) args.doneB[i] = 0;
#if MOE_SLOTROWS
for (int i = tid; i < S.nsl; i += THREADS) rows_rdy[i] = 0;
#endif
for (int i = tid; i < (R >> 2); i += THREADS) reinterpret_cast<uint4*>(args.sumsq)[i] = zero4;
if (tid == 0) {{ *work = 0; *xn_ready = 0; *args.ticket = 0; }}
{topk_clean}}}
}}"""
 elif mode==2:
  topk_clean=""
  if has_topk_sentinel:
   topk_clean=(_SY402+('for (int i = ctid; i < (R >> 2); i += CLEAN_THREADS) '+_SP2+(_SX207+')[i] = m1;\n}\n')))
  new_tail=f"""__syncthreads();
if (tid < NWARP * 32) {{
{decls}{gather}
griddep_launch_dependents();
}} else {{
constexpr int CLEAN_THREADS = THREADS - NWARP * 32;
static_assert(CLEAN_THREADS == 64, "OS2 expects 64 cleanup threads");
const int ctid = tid - NWARP * 32;
int os2_old = 0;
if (ctid == 0) {{
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
             : "=r"(os2_old) : "l"(args.ticket) : "memory");
sync_flag = (os2_old == args.grid - 1);
}}
asm volatile("bar.sync 13, 64;" ::: "memory");
if (sync_flag) {{
const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
for (int i = ctid; i < S.nsl * (RT_A / 4); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.doneA)[i] = zero4;
for (int i = ctid; i < S.nsl; i += CLEAN_THREADS) args.doneB[i] = 0;
#if MOE_SLOTROWS
for (int i = ctid; i < S.nsl; i += CLEAN_THREADS) rows_rdy[i] = 0;
#endif
for (int i = ctid; i < (R >> 2); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.sumsq)[i] = zero4;
if (ctid == 0) {{ *work = 0; *xn_ready = 0; *args.ticket = 0; }}
{topk_clean}}}
#if MOE_TMA
else if (ctid == 0 && args.l2pf && os2_old < (args.grid >> 1)) {{
const long long nsl = args.grid >> 1;
const long long per = ((args.l2pf_bytes + nsl - 1) / nsl + 15) & ~15LL;
const long long o0 = per * os2_old, o1 = (o0 + per < args.l2pf_bytes) ? o0 + per : args.l2pf_bytes;
for (long long o = o0; o < o1; o += 32768) {{
const uint32_t n = (uint32_t)((o1 - o < 32768 ? o1 - o : 32768)) & ~15u;
if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(args.l2pf + o), "r"(n) : "memory");
}}
}}
#endif
}}
}}"""
 patched_part=part[:begin]+prep+new_tail;return src[:ns_start]+patched_part+src[ns_end:]
_s33_wds_parent=_lv32_select
_s33_s9_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_s33_s9_parent(src)
 if S33_ALL_OFF:
  return full
 os3_peel=int(os.environ.get("OS3_S9_PEEL",str(S33_OS3_S9_PEEL)));os3_lds_pipe=int(os.environ.get("OS3_S9_LDS_PIPE",str(S33_OS3_S9_LDS_PIPE)))
 if os3_peel or os3_lds_pipe:
  full=_os3_patch_q9_s9(full,"s9lq",os3_peel,os3_lds_pipe)
 start=full.index("namespace s9lq {");end=full.index(_SY60,start)+len(_SY60);seg=full[start:end];small_elect=int(os.environ.get("OS5_SMALL_ELECT",str(S33_OS5_SMALL_ELECT)))
 if small_elect&1:
  seg=_os5_small_elect_patch(seg,"s9lq")
 if int(os.environ.get("OS4_O1_TILE_LUT",str(S33_OS4_LUT))):
  seg=_os4_lut_patch(seg,is_wds=False)
 if int(os.environ.get("OS4_EPILOGUE_OPT",str(S33_OS4_EPI))):
  seg=_os4_epilogue_clean_patch(seg,"s9lq")
 os2_s9=int(os.environ.get("OS2_S9_EARLY_LAUNCH",str(S33_OS2_S9)))
 if os2_s9:
  seg=_os2_patch_tail_ns(seg,"s9lq",os2_s9)
 return full[:start]+seg+full[end:]
_s33_hx_parent=_hx_final
def _hx_final(src):
 out=_s33_hx_parent(src)
 if S33_ALL_OFF or "namespace q9me {" not in out:
  return out
 os3_peel=int(os.environ.get("OS3_Q9_PEEL",str(S33_OS3_Q9_PEEL)));os3_lds_pipe=int(os.environ.get("OS3_Q9_LDS_PIPE",str(S33_OS3_Q9_LDS_PIPE)))
 if os3_peel or os3_lds_pipe:
  out=_os3_patch_q9_s9(out,"q9me",os3_peel,os3_lds_pipe)
 small_elect=int(os.environ.get("OS5_SMALL_ELECT",str(S33_OS5_SMALL_ELECT)))
 if small_elect&2:
  out=_os5_small_elect_patch(out,"q9me")
 if int(os.environ.get("OS4_O1_TILE_LUT",str(S33_OS4_LUT))):
  out=_os4_lut_patch(out,is_wds=False)
 if int(os.environ.get("OS4_EPILOGUE_OPT",str(S33_OS4_EPI))):
  out=_os4_epilogue_clean_patch(out,"q9me")
 os2_q9=int(os.environ.get("OS2_Q9_EARLY_LAUNCH",str(S33_OS2_Q9)))
 if os2_q9:
  out=_os2_patch_tail_ns(out,"q9me",os2_q9)
 return out
def _ng40_patch_source(src:str,ns:str,arm:str="ON")->str:
 assert arm in("OFF","ON","SERIAL")
 if arm=="OFF":
  return src
 start=src.index("namespace "+ns+" {");stop=src.index('\n#else\n'+_SB0+'uint4 tiny_ldg4',start);part=src[start:stop];tail=_SB577+r"""}
}
#endif""";sentinel=(_SX583+(_SP125+');\n#endif'));assert part.count(tail)==part.count(sentinel)==1,(ns,"prefetch/sentinel anchors");idle=tail.replace("old <","(int)blockIdx.x <").replace("per * old","per * (int)blockIdx.x")
 if arm=="ON":
  idle=idle.replace("o = o0;","o = o0 + (long long)lane * 32768;").replace("o += 32768","o += 32LL * 32768")
 else:
  idle=idle.replace("if (args.l2pf &&","if (lane == 0 && args.l2pf &&")
 changed=part.replace(tail,"").replace(sentinel,sentinel+"\n"+idle);return src[:start]+changed+src[stop:]
_OS4_LIB=None
def _os4_sources():
 wd_base=_s33_wds_parent(W9SQ_CUDA_SRC,1,True);srcs,names,cpp={},[],""
 for sfx in("o1","on"):
  w_src=_os4_lut_patch(wd_base,is_wds=True)
  if sfx=="on":
   w_src=_ng40_patch_source(w_src,"w9sq","ON")
  w_name="wd"+sfx;srcs[w_name+".cu"]=w_src.replace("w9sq",w_name).replace("ng1_args_layout",w_name+"_ng1_args_layout");cpp+=WM_CPP_SRC.replace("wmoe",w_name)+f"\nvoid {w_name}_set_ssq(int64_t);\n";names.append((w_name,True))
 bind=_SX24+cpp+_SB515
 for name,ssq in names:
  for fn in("init","stream","set_l2pf")+(("set_ssq",)if ssq else()):
   bind+=f'm.def("{name}_{fn}", &{name}_{fn});\n'
 bind+="}\n";return srcs,bind
def _os4_build():
 global _OS4_LIB
 if _OS4_LIB is not None:
  return _OS4_LIB
 from torch.utils.cpp_extension import _get_build_directory,load;flags,_=_arch_flags();flags+=["-DSGL_CUDA_ARCH=900"];srcs,bind=_os4_sources();srcs={k:_s43b_slim(v)for k,v in srcs.items()};bind=_s43b_slim(bind);tag=hashlib.sha1(("".join(srcs.values())+bind+" ".join(flags)).encode()).hexdigest()[:12];name="os4_moe_"+tag;bdir=_get_build_directory(name,False);paths=[]
 for fname,text in list(srcs.items())+[("bind.cpp",bind)]:
  path=os.path.join(bdir,fname);_write_if_changed(path,text);paths.append(path)
 _OS4_LIB=load(name=name,sources=paths,extra_cflags=["-O3","-fno-gnu-unique"],extra_cuda_cflags=flags+["-Xcompiler","-fno-gnu-unique"],build_directory=bdir,verbose=False,with_cuda=True,);return _OS4_LIB
if not S33_ALL_OFF:
 _PAR_BUILDERS=_PAR_BUILDERS+("_os4_build",);_s33_parent_build=_build
 def _build():
  _os4_build();return _s33_parent_build()
 _s33_parent_prepare=prepare
 def prepare(weights):
  state=_s33_parent_prepare(weights);lib=_os4_build()
  for sfx in("o1","on"):
   getattr(lib,"wd"+sfx+"_init")();getattr(lib,"wd"+sfx+"_set_ssq")(1)
  if not getattr(_EXT,"_s33_w9_routed",False):
   old_w9_stream,old_w9_pf=_EXT.w9me_stream,_EXT.w9me_set_l2pf
   def w9_route(*args):
    if not int(os.environ.get("S33_WDS_92_ON",str(S33_WDS_92_ON))):
     return old_w9_stream(*args)
    M=int(args[3].shape[0]);lut=int(os.environ.get("OS4_O1_TILE_LUT",str(S33_OS4_LUT)));ng40=int(os.environ.get("OS1_NG40_V32",str(OS1_NG40_V32)));o1_ok=_s34_window_gt_0 or bool(int(os.environ.get("OS4_O1_V16F","1")));sfx="on" if(lut and ng40 and M==256)else("o1" if(lut and o1_ok)else "");ssq=DL_W9SSQ and M>=DL_W9SSQ_MIN_M
    if sfx and ssq and DL_W9_DIET==1:
     return getattr(lib,"wd"+sfx+"_stream")(*args)
    return old_w9_stream(*args)
   def w9_pf(ptr,size):
    old_w9_pf(ptr,size)
    for sfx in("o1","on"):
     getattr(lib,"wd"+sfx+"_set_l2pf")(ptr,size)
   _EXT.w9me_stream=w9_route;_EXT.w9me_set_l2pf=w9_pf;_EXT._s33_w9_routed=True
  return state
def _ng38_replace(src,old,new,count=1):
 assert src.count(old)==count,("NG38 anchor",src.count(old),old[:100]);return src.replace(old,new)
def _ng38_dense_source():
 src=_D146_CUDA;wait=_SX43+'if constexpr(PDL)asm volatile("'+_SY28+_SB60;src=_ng38_replace(src,wait,"");src=_ng38_replace(src,(_SP184),(_SP330),);anchor=_SB273+'if constexpr(Scale)w.u=weight2(post+col);';src=_ng38_replace(src,anchor,('if(p==0)'+_SX113+'\nif constexpr(Scale)post_values[p].u=weight2(post+col);\n}\nasm volatile("membar.cta;":::"memory");\n')+wait+(_SB134+_SX74+'\n'+_SB273+'if constexpr(Scale)w=post_values[p];'),);src=_ng38_replace(src,(_SP271+(_SX113)),(_SP271+('if(p!=0)'+_SX113)),);signal=_SX43+'if constexpr(PDL)'+_SB3+_SB60;src=_ng38_replace(src,signal,"");anchor=_SB488;src=_ng38_replace(src,anchor,anchor+"\n"+signal);return src
def _ng38_add_prewait(native,changed):
 start=changed.index(_SX52+'>');stop=changed.index("\n}\n}\nvoid boundary146(",start)+2;kernel=changed[start:stop].replace("void row(","void row_prewait(",1);host=changed[stop+3:].replace("void boundary146(",_SY102,1);host=host.replace("dense146::row<","dense146::row_prewait<");anchor="\n}\nvoid boundary146(";assert native.count(anchor)==1;return native.replace(anchor,"\n"+kernel+anchor,1)+"\n"+host
if not S33_ALL_OFF:
 _D146_CUDA=_ng38_add_prewait(_D146_CUDA,_ng38_dense_source());_D146_BIND=_ng38_replace(_D146_BIND,"PYBIND11_MODULE(",(_SY102+_SY27+_SB487+'PYBIND11_MODULE('),);_D146_BIND=_ng38_replace(_D146_BIND,'m.def("run",&boundary146);','m.def("run",&boundary146);m.def("run_prewait",&boundary146_prewait);',)
NG38_MODE="OFF" if S33_ALL_OFF else os.environ.get("NG38_MODE","D146_T256_ONLY")
NG38_BOTH=bool(int(os.environ.get("NG38_BOTH","0")))
_ng38_active=False
_ng38_attn=None
_ng38_ffn=None
OS1_D32F_ENTRY=0 if S33_ALL_OFF else int(os.environ.get("OS1_D32F_ENTRY","1"))
OS1_D1F_BFM=0 if S33_ALL_OFF else int(os.environ.get("OS1_D1F_BFM","1"))
OS1_D32_COMP12=0 if S33_ALL_OFF else int(os.environ.get("OS1_D32_COMP12","1"))
def _os1_patch_dl_glue(s:str)->str:
 s=_s33_once(s,_SB169,_SX168,"os1_dl_glue_tpl",);old_trig=_SX281;assert s.count(old_trig)==2;s=s.replace(old_trig,"if constexpr (!pdm_entry) "+old_trig);old_br='const uint4 r = *'+_SX1+'p.branch + base);';assert s.count(old_br)==2;s=s.replace(old_br,('uint4 r; if constexpr (pdm_entry) r = __ldcg('+_SX1+'p.branch + base)); else r = *'+_SX1+'p.branch + base);'),);entry=_SB289;s=_s33_once(s,entry,entry+('\n'+_SB261+_SY275+_SY470),"os1_dl_glue_entry",);return s
def _os1_patch_bfm(s:str)->str:
 def edit_core2(b:str)->str:
  b=_s33_once(b,(_SY180+'>\n'+_SP5+'WARPS*32,1'+_SB216),(_SY180+',bool PREWAIT=false>\n'+_SP5+'WARPS*32,1) void kernel(P p){ if constexpr(!PREWAIT){DL_BFM_ENTRY();}'),"os1_bfm_c2_tpl",);pkt="for(int d=0;d<D;d++)if(d<STEPS)z[d]=load<CODEC,HEADER>(p,tile0+kg+d*KG,tid);";b=_s33_once(b,pkt,pkt+'\nif constexpr(PREWAIT){asm volatile("membar.cta;" ::: "memory");DL_BFM_ENTRY();}',"os1_bfm_c2_pkt",);b=_s33_once(b,('bx[s][0]=__ldg('+_SX1+'q));\nbx[s][1]=__ldg('+_SX1+'q+8));'),('bx[s][0]=PREWAIT?__ldcg('+_SX1+'q)):__ldg('+_SX1+'q));\nbx[s][1]=PREWAIT?__ldcg('+_SX1+'q+8)):__ldg('+_SX1+'q+8));'),"os1_bfm_c2_bx",);return b
 s=_s33_seg(s,"namespace bfm_core_2 {",_SB127+'(',edit_core2);s=_s33_once(s,((_SB127)+_SB69+'2'+_SP70+'1,n,xk};\n'+_SB502),(('static int os1_bfm_prewait = 1;\n'+_SB127)+_SB69+'2'+_SP70+('1,n,xk};\nauto fn=os1_bfm_prewait?'+_SX183+',0,2,0,0,0,true>:'+_SX183+',0,2,0,0,0,false>;')),"os1_bfm_run2",);s=_s33_once(s,((_SY128+'2'+_SB61+'2::kernel<1,1024,1,64,16,1,3')+_SB99+'1296);if(e)return e;'),((_SY128+'2'+_SB61+'2::kernel<1,1024,1,64,16,1,3,0,2,0,0,0,false>;auto fn2='+_SX183+',0,2,0,0,0,true>;cudaFuncAttributes a{};cudaError_t e=cudaFuncGetAttributes(&a,fn);if(e)return e;*regs=a.numRegs;\ne=cudaFuncSetAttribute(fn,')+_SY1+'1296);if(e)return e;\ne=cudaFuncSetAttribute(fn2,'+_SY1+'1296);if(e)return e;'),"os1_bfm_init2",);s=_s33_once(s,_SX311,"void dl_bfm_set_pdl(int64_t on) { if (on >= 256) os1_bfm_prewait = (int)(on & 255); else dl_bfm_pdl = (int)on; }","os1_bfm_set_pdl",);return s
def _os1_patch_bf16_proj(s:str)->str:
 def edit_kbody(b:str)->str:
  b=_s33_once(b,(_SX210+'?2:NS);'),(_SX210+'==1?2:NS);'),"os1_bf16_pre",);b=_s33_once(b,_SX6,(('if(p.pre2==2)'+_SP106)+_SX6),"os1_bf16_wait",);b=_s33_once(b,((_SP63+'> ')+_SY0+'kbody'),((_SP63+',bool ONCE=false> ')+_SY0+'kbody'),"ng147_kbody_tpl",);b=_s33_once(b,(_SY177+'}\nif(p.S==1||p.cl)return;'),(_SY177+'if constexpr(ONCE)break;\n}\nif(p.S==1||p.cl)return;'),"ng147_kbody_ep1",);b=_s33_once(b,(_SY199+'continue;}'),(_SY199+'if constexpr(ONCE)break;continue;}'),"ng147_kbody_cl",);b=_s33_once(b,(_SX176+'}\n#endif\n}'),(_SX176+'if constexpr(ONCE)break;\n}\n#endif\n}'),"ng147_kbody_ep2",);return b
 s=_s33_seg(s,((_SP63+'> ')+_SY0+'kbody'),"template<int MT> __global__",edit_kbody,);s=_s33_once(s,(_SY61+') {'),('template<int MT> __global__ __maxnreg__(64) void ng147_tail_ud'+_SY92+'5,false,true>(xm,p);}\n'+_SY61+',bool ng_once=false) {'),"ng147_launch_sig",);s=_s33_once(s,(_SP105),('if constexpr(MT==32){if(ng_once&&p.S==1&&!p.cl&&p.ur==1)fn=ng147_tail_ud<MT>;}\n'+_SP105),"ng147_launch_fn",);s=_s33_once(s,_SP463,"const int pf=(int)((S>>8)&1),cap=(int)((S>>9)&1),cl=(int)((S>>10)&1),smj=(int)((S>>11)&1),ur=(int)((S>>12)&3),os1_pre=(int)((S>>14)&1),ng_once=(int)((S>>15)&1);S&=255;","os1_bf16_sflag",);s=_s33_once(s,"p.pre2=cap;","p.pre2=os1_pre?2:cap;","os1_bf16_pre2",);s=_s33_once(s,(_SB329),('if(MT==8)launch<8>(xm,p,st,ng_once);else if(MT==16)launch<16>(xm,p,st,ng_once);'+_SY208+');'),"ng147_crs_run_launch",);return s
_s33_parent_srcs=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=_s33_parent_srcs(srcs)
 if S33_ALL_OFF:
  return out
 out["dl_glue.cu"]=_os1_patch_dl_glue(out["dl_glue.cu"]);out["bfm_small.cu"]=_os1_patch_bfm(out["bfm_small.cu"]);out["bf16_proj.cu"]=_os1_patch_bf16_proj(out["bf16_proj.cu"]);return out
_os1_d32f_decode=False
_os1_d32_comp12_active=False
_ng147_tail_active=False
_s33_boundary_parent=_boundary
def _boundary(mod,stream,branch,want_router,early=False,use_own=True,prefetch_gate=True,pf_zero=None):
 selected=mod is _ng38_attn or(NG38_BOTH and mod is _ng38_ffn)
 if(_ng38_active and selected and not want_router and pf_zero is None and branch.dtype==torch.bfloat16 and branch.shape[1]==8192 and mod.jit_selected()and mod._pre_norm.has_weight and mod._use_residual_gate and mod._post_norm.has_weight==bool(mod._post_norm_is_input_scale)):
  mod._ensure_cached_weights(torch.bfloat16)
  if mod._cc_alpha.numel()==8192 and mod._cc_beta.numel()==8192:
   out,next_stream=torch.empty_like(branch),torch.empty((branch.shape[0],8192),dtype=_s43_ns_dtype(mod,branch.shape[0]),device=branch.device);scale=bool(mod._post_norm_is_input_scale);_D146_MOD.run_prewait(branch.contiguous(),stream.contiguous(),out,next_stream,mod._cc_pre_weight,mod._cc_post_weight if scale else mod._cc_pre_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),scale,bool(_DEV.get("pdl_all",False)),);return out,next_stream,None
 global DL_BNDX;saved=DL_BNDX;T=branch.shape[0]
 if _os1_d32f_decode and T in(16,32):
  DL_BNDX=2;early=True
 try:
  return _s33_boundary_parent(mod,stream,branch,want_router,early,use_own,prefetch_gate,pf_zero)
 finally:
  DL_BNDX=saved
def _bf_crs(x,layer,m,n,k,st):
 pk=st.get(layer+"_crs")
 if pk is None or n%64 or k%256 or x.stride(-1)!=1 or x.stride(0)%8 or m>32 or n!=st[layer].shape[0]:
  return None
 splits=DL_CRS_SPLITS.get(layer)or max(1,min(8,k//256,_DEV["sms"]//(n//64)));out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);pf=256 if(layer in DL_C12_PF and _DEV.get("pdl2"))else 0;t32=16<m<=32;fl=((512 if t32 and layer in("pooler","o")else 0)|(1024 if t32 and splits>1 and layer in("pooler","qkv_gate")else 0)|(2048 if pk.get("smj")else 0))
 if layer=="unpooler" and pk.get("smj"):
  fl|=(CU_UNP&3)<<12
  if _ng147_tail_active and m==32:
   fl|=1<<15
 if _os1_d32_comp12_active and t32 and layer=="o":
  fl|=16384
 pfa=(_PF["g"],_PF["rs"])if layer=="pooler" else(None,None);_EXT.crs_run(pk["data"],pk["exceptions"],pk["raw"],x,out,st[layer+"_crs_ws"],st[layer+"_crs_cnt"],splits|pf|fl,*pfa)
 if pfa[1]is not None:
  _PF["ran"]=True
 return out
_s33_kernel_parent=kernel_fn
def kernel_fn(data,state):
 global _ng38_active,_ng38_attn,_ng38_ffn,_os1_d32f_decode,_os1_d32_comp12_active,_ng147_tail_active
 if S33_ALL_OFF:
  return _s33_kernel_parent(data,state)
 cfg=data["config"];t=cfg["tokens"];geometry=(cfg["head_dim"]==64 and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["page_size"]==1 and cfg["q_len"]==8);ng38_mode=os.environ.get("NG38_MODE",NG38_MODE);enabled=((ng38_mode=="D146_T256_ONLY" and 193<=t<=256)or(ng38_mode=="D146_V32S_ONLY" and cfg["batch"]==32 and cfg["q_len"]==8 and cfg["window"]>0)or(ng38_mode=="D146_T128_T256" and(t==128 or 193<=t<=256)));_ng38_active=bool(geometry and enabled);_ng38_attn=state["attn_boundary"];_ng38_ffn=state["ffn_boundary"];d32f_flag=int(os.environ.get("OS1_D32F_ENTRY",str(OS1_D32F_ENTRY)));d1f_flag=int(os.environ.get("OS1_D1F_BFM",str(OS1_D1F_BFM)));d32_c12_flag=int(os.environ.get("OS1_D32_COMP12",str(OS1_D32_COMP12)));is_d1f=(cfg["batch"]==1 and cfg["q_len"]==1 and not cfg["window"]);is_d32=(cfg["q_len"]==1 and t==32);is_d32f=(is_d32 and not cfg["window"]);_os1_d32f_decode=bool(d32f_flag and is_d32f);_os1_d32_comp12_active=bool((d32_c12_flag==1 and is_d32f)or(d32_c12_flag>=2 and is_d32));_ng147_tail_active=bool(is_d32 and cfg["window"])
 if _EXT is not None:
  _EXT.dl_bfm_set_pdl(256|int(bool(d1f_flag and is_d1f)))
 try:
  return _s33_kernel_parent(data,state)
 finally:
  _ng38_active=False;_ng38_attn=None;_ng38_ffn=None;_os1_d32f_decode=False;_os1_d32_comp12_active=False;_ng147_tail_active=False
_OS1_ASRES_OLD_HEAD=_SB229
_OS1_ASRES_NEW_HEAD=((_SY0+'asres_sincos(float ang, float* sn, float* cs) {\n')+_SP369+r"""}
"""+_SB229)
_OS1_ASRES_OLD_BODY=_SX68+_SB131+_SP221+_SY622+'}\nfor(int i=tid;i<64;i+=128)*(uint4*)(mem+L::VRAW+144*64+i*16)=make_uint4(0,0,0,0);'
_OS1_ASRES_NEW_BODY=(_SY412+_SY74+_SB268+_SY23+_SY255+_SP54+r"""#else
"""+_SY23+(('#endif\nstamp(13);\nuint32_t nk=0,nv=0;\nif(own){const auto* ki'+_SX34+'kin;const auto* vi'+_SX34+'vin;\nfloat x[4],ss=0;\n')+_SP0+r"""d=0;d<4;++d){x[d]="""+_SB1+'ki[d]);ss+=x[d]*x[d];}\nunsigned active=__activemask();\n'+_SP0+'d=1;d<16;d*=2)ss+=__shfl_xor_sync(active,ss,d);\nfloat norm=rsqrtf(ss/64+1e-5f);uint16_t kk[2],vv[2];\n'+_SP0+'d=0;d<2;++d){float2 angle=angles[nj*32+nc*2+d];float a=x[2*d]*norm,bb=x[2*d+1]*norm;\nkk[d]=cvt_f32x2_e4m3((a*angle.x-bb*angle.y)/ks,(a*angle.y+bb*angle.x)/ks);\nvv[d]=cvt_f32x2_e4m3('+_SB1+r"""vi[2*d])/vs,"""+_SB1+'vi[2*d+1])/vs);\n}\nnk=uint32_t(kk[0])|(uint32_t(kk[1])<<16);nv=uint32_t(vv[0])|(uint32_t(vv[1])<<16);\n}'))
_OS1_ASRES_OLD_ELSE=r"""} else {
"""+_SX68+_SP221+_SP579+_SB370+_SB234+_SY506
_OS1_ASRES_NEW_ELSE=((_SP291+_SP0+_SB454)+_SY23+_SX68+_SP54+_SP268+_SP0+_SP496+_SB370+_SB234+r"""stamp(13);""")
_OS1_BFM4_OLD=((_SP501+'\n')+_SX227+_SB137+_SX32+'unsigned char mem[];\n'+_SB297+_SP227+_SY221+'bx[d][0]=bx[d][1]=make_uint4(0,0,0,0);\n'+_SP405+r"""bx[d][0]=__ldg("""+_SX1+r"""q));
"""+_SB414+r"""};""")
_OS1_BFM4_NEW='__global__ __maxnreg__(56) void kernel(P p){\n'+_SX227+_SB137+_SY44+'mem[];\n'+_SB297+'asm volatile("membar.cta;\\n" ::: "memory");\nDL_BFM_ENTRY();\n'+_SP227+_SY221+'bx[d][0]=bx[d'+_SY164+'d][0]=__ldcg('+_SX1+'q));\nbx[d][1]=__ldcg('+_SX1+'q+8));}\n};'
_OS1_CX_OLD=(('cp_commit();\n'+_SX6+' if (!p.trig_early) '+_SB3+'" ::: "memory");   \n')+_SB622+_SB54+_SY579+_SY220+_SB579+_SX229+r"""}""")
_OS1_CX_NEW=(('cp_commit();\n'+_SP102)+_SB54+((('int64_t loc = (rank == C-1 && w == 0) ? p.cache_loc[b] : 0;\n'+_SP106)+_SX6+' if (!p.trig_early) '+_SB3+_SX460)+_SX0+_SX448)+_SY579+_SY116+'sq+vg8(w+4*q,2*lane)) = f2_to_e4m3x2(x*co-y*si,x*si+y*co);\n}\nuint16_t nk = 0, nv = 0;\n'+_SB579+'nk = f2_to_e4m3x2(x*co-y*si,x*si+y*co); nv = f2_to_e4m3x2(vv.x/vs,vv.y/vs);\n}')
_OS1_SNODE2_OLD_SINCOS=_SB510
_OS1_SNODE2_NEW_SINCOS="if(p.theta)asres_m218::asres_sincos(float(seq+i/32)*invl,&sn,&cs);"
_OS1_VKB_OLD_SINCOS='float sn,cs;'+_SB319+_SB95
_OS1_VKB_NEW_SINCOS='float sn,cs;asres_m218::asres_sincos(float(x.seq+(i>>5))*p.inv[i&31],&sn,&cs);'+_SB95
_s34_parent_srcs=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_s34_parent_srcs(srcs))
 if S33_ALL_OFF:
  return out
 if os.environ.get("OS1_ASRES_NOSPILL","1")=="1":
  at=out["attention.cu"];i=at.index("namespace asres_m218 {");j=at.index(_SB194,i);seg=at[i:j]
  for old,new in((_OS1_ASRES_OLD_HEAD,_OS1_ASRES_NEW_HEAD),(_OS1_ASRES_OLD_BODY,_OS1_ASRES_NEW_BODY),(_OS1_ASRES_OLD_ELSE,_OS1_ASRES_NEW_ELSE),):
   assert seg.count(old)==1,("OS1_ASRES_NOSPILL anchor",seg.count(old),old[:80]);seg=seg.replace(old,new,1)
  out["attention.cu"]=at[:i]+seg+at[j:]
  if os.environ.get("OS1_SNODE2_KB_SINCOS","1")=="1":
   at=out["attention.cu"];assert at.count(_OS1_SNODE2_OLD_SINCOS)==1,"snode2 sincos anchor";assert at.count(_OS1_VKB_OLD_SINCOS)==1,"verifykb sincos anchor";at=at.replace(_OS1_SNODE2_OLD_SINCOS,_OS1_SNODE2_NEW_SINCOS,1);at=at.replace(_OS1_VKB_OLD_SINCOS,_OS1_VKB_NEW_SINCOS,1);out["attention.cu"]=at
 if os.environ.get("OS1_BFM4_PREWAIT","1")=="1":
  bfm=out["bfm_small.cu"];bi=bfm.index("namespace bfm_core_4 {");bj=bfm.index('extern "C" int bfm_run_4(',bi);bseg=bfm[bi:bj];assert bseg.count(_OS1_BFM4_OLD)==1,("OS1_BFM4 anchor",bseg.count(_OS1_BFM4_OLD));bseg=bseg.replace(_OS1_BFM4_OLD,_OS1_BFM4_NEW,1);out["bfm_small.cu"]=bfm[:bi]+bseg+bfm[bj:]
 if os.environ.get("OS1_CX_PREWAIT","1")=="1":
  cx=out["attention_cx.cu"];assert cx.count(_OS1_CX_OLD)==1,("OS1_CX anchor",cx.count(_OS1_CX_OLD));out["attention_cx.cu"]=cx.replace(_OS1_CX_OLD,_OS1_CX_NEW,1)
 return out
PM_FP8_QK=0 if S33_ALL_OFF else int(os.environ.get("PM_FP8_QK","1"))
PM_FP8_PV=0 if S33_ALL_OFF else int(os.environ.get("PM_FP8_PV","0"))
_PM_CUDA_NATIVE=_PM_CUDA
def _pm_fp8_patch(src:str,fp8_qk:int,fp8_pv:int)->str:
 if not fp8_qk and not fp8_pv:
  return src
 def one(old:str,new:str):
  nonlocal src;assert src.count(old)==1,("PM_FP8 anchor",src.count(old),old[:120]);src=src.replace(old,new,1)
 helpers=((_SB0+"""unsigned pack_e4m3x2(float a, float b) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
  return r;
}
"""+_SB0+'unsigned pack_e4m3x4(float a, float b, float c, float d) {\n  return pack_e4m3x2(a, b) | (pack_e4m3x2(c, d) << 16);\n}\n'+_SY0+(('mma8(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {\n  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3'+_SX344+'\\n"\n               '+_SX108+'])\n               ')+_SB311+'}\n')+_SY0+('v_frag_e4m3(unsigned vt, int row_base, int hk, int group, int sub, unsigned (&out)[8]) {\n  int row = row_base + sub * 2, chunk = hk * 4 + (group >> 1), within = (group & 1) * 8;\n  const uint8_t* p = '+_SX5+'8_t*>(static_cast<uintptr_t>(vt));\n'))+_SB574+"""    out[4*u+0]=shuffle_bytes(a,c,0x5410);
    out[4*u+1]=shuffle_bytes(a,c,0x7632);
    out[4*u+2]=shuffle_bytes(b,d,0x5410);
    out[4*u+3]=shuffle_bytes(b,d,0x7632);
  }
}
""");one(_SY0+'v_frag(',helpers+(_SY0+'v_frag('))
 if fp8_qk:
  old_q_store=(_SP370+(r"""    *"""+_SP2+_SY500))
  if fp8_qk>=2:
   new_q_store='    float r=rsqrtf(sum8(square)/64.f+1e-5f),scale=a.logscale*s.scales[0];\n'+_SB387
  else:
   new_q_store='    float r=rsqrtf(sum8(square)*(1.f/65536.f)+(1e-5f/1024.f)),scale=(a.logscale*0.03125f)*s.scales[0];\n'+_SB387
  one(old_q_store,new_q_store);old_q_load=_SX370+_SX501;new_q_load='    uint2 q0=*'+_SX5+'2*>(s.q+(hk*8+group)*128+sub*32);\n    uint2 q1=*'+_SX5+'2*>(s.q+(hk*8+group)*128+sub*32+16);';one(old_q_load,new_q_load);old_qk_mma=_SX579+_SY416+r"""      }""";new_qk_mma=_SY2+"""  for(int n=0;n<4;++n) {
        float even[4]={0,0,0,0};
        mma8(even,q0.x,0,q0.y,0,words[n][0],words[n][1]);
        mma8(even,q1.x,0,q1.y,0,words[n][2],words[n][3]);
        scores[n][0]=even[0]*scale;scores[n][1]=even[1]*scale;
      }""";one(old_qk_mma,new_qk_mma)
 if fp8_pv:
  old_pv=_SY296+_SY229+r"""      }""";new_pv='      if(mx!=-INFINITY) {\n        float alpha=exp2fast(maximum-mx),ls=0,mx8=mx-8.f;maximum=mx;\n'+_SY2+'    for(int n=0;'+_SX102+'++e) {scores[n][e]=exp2fast(scores[n][e]-mx8);ls+=scores[n][e];}\n        den=den*alpha+ls;\n'+_SY2+'  '+_SB66+"""acc[n][0]*=alpha;acc[n][1]*=alpha;}
        unsigned vl[8],vh[8];
        v_frag_e4m3(vt,half*32,hk,group,sub,vl);
        v_frag_e4m3(vt,half*32+16,hk,group,sub,vh);
        unsigned pa=pack_e4m3x4(scores[0][0],scores[0][1],scores[1][0],scores[1][1]);
        unsigned pb=pack_e4m3x4(scores[2][0],scores[2][1],scores[3][0],scores[3][1]);
"""+_SY2+'    for(int n=0;n<8;++n) mma8(acc[n],pa,0,pb,0,vl[n],vh[n]);\n      }';one(old_pv,new_pv);one(_SY274,('float factor'+_SY203+'fminf(maximum,126.f)-8.f);'))
 return src
_PM_CUDA=_pm_fp8_patch(_PM_CUDA_NATIVE,PM_FP8_QK,PM_FP8_PV)
_PM_EXT_CACHE={}
def _pm_build():
 global _PM_EXT,_PM_CUDA;qk=0 if S33_ALL_OFF else int(os.environ.get("PM_FP8_QK",str(PM_FP8_QK)));pv=0 if S33_ALL_OFF else int(os.environ.get("PM_FP8_PV",str(PM_FP8_PV)));key=(qk,pv)
 if key not in _PM_EXT_CACHE:
  load_inline=_s43b_fast_inline;src=_pm_fp8_patch(_PM_CUDA_NATIVE,key[0],key[1]);_PM_CUDA=src;flags=["-O3",_SP37,_SX103,"-Xptxas=-v"];name="pm_layer_"+hashlib.sha256((_PM_CPP+src+str(flags)).encode()).hexdigest()[:10];ext=load_inline(name=name,cpp_sources=_PM_CPP,cuda_sources=src,functions=["pm_run","pm_resources","pm_set"],extra_cuda_cflags=flags,);_PM_EXT_CACHE[key]=_PmEvictModule(ext)
 _PM_EXT=_PM_EXT_CACHE[key];return _PM_EXT
_s34_window_gt_0=False
_s34_kernel_parent=kernel_fn
def kernel_fn(data,state):
 global _s34_window_gt_0
 if S33_ALL_OFF:
  return _s34_kernel_parent(data,state)
 _s34_window_gt_0=bool(data["config"]["window"]>0)
 try:
  return _s34_kernel_parent(data,state)
 finally:
  _s34_window_gt_0=False
S35_ALL_OFF=bool(int(os.environ.get("S35_ALL_OFF","0"))or S33_ALL_OFF)
OS6_P1_P2_FASTMATH=0 if S35_ALL_OFF else int(os.environ.get("OS6_P1_P2_FASTMATH","1"))
OS4_ATTN_ARM=0 if S35_ALL_OFF else int(os.environ.get("OS4_ATTN_ARM","5"))
OS3_S9_WHOLE_ROW_BF16=0 if S35_ALL_OFF else int(os.environ.get("OS3_S9_WHOLE_ROW_BF16","1"))
OS3_Q9_WHOLE_ROW_BF16=0 if S35_ALL_OFF else int(os.environ.get("OS3_Q9_WHOLE_ROW_BF16","1"))
OS3_WHOLE_ROW_PREFETCH=int(os.environ.get("OS3_WHOLE_ROW_PREFETCH","1"))
OS2_VS_MODE=0 if S35_ALL_OFF else int(os.environ.get("OS2_VS_MODE","1"))
OS7_P4_V1F_MERGE=0 if S35_ALL_OFF else int(os.environ.get("OS7_P4_V1F_MERGE","7"))
OS7_VKB_SNODE=0 if S35_ALL_OFF else int(os.environ.get("OS7_VKB_SNODE","1"))
OS7_D146_T128=0 if S35_ALL_OFF else int(os.environ.get("OS7_D146_T128","1"))
NG81_L2_ON=False if S35_ALL_OFF else bool(int(os.environ.get("NG81_L2_ON","1")))
_ng81_l2_active=False
_s35_green_stream_parent=_green_stream
def _green_stream(sms:int):
 if not sms:
  return None
 cache=_DEV.setdefault("green_stream_cache",{})
 if sms not in cache:
  st=_s35_green_stream_parent(sms);ctx=_DEV.get("green_ctx")
  if ctx is not None:
   _DEV.setdefault("green_ctxs",[]).append(ctx)
  cache[sms]=st
 return cache[sms]
def _os3_whole_row_bf16_qs_patch(part:str,ns:str)->str:
 is_q9=(ns=="q9me")
 if is_q9:
  sp=part.index(_SB0+'uint64_t policy_evict_first() {');ep=part.index("\n}",sp)+2;assert(_SB49+'first.b64')in part[sp:ep];part=part[:sp]+_SB0+_SP478+part[ep:];old_f01=((_SY227+';'));new_f01=(('const float f0 = gsv * (1.f + '+_SB1+'args.norm_w[h0]));\nconst float f1 = gsv * (1.f + '+_SB1+'args.norm_w[h1]));'));part=_s33_replace_exact(part,old_f01,new_f01,count=3,label=f"{ns}:wr_bf16_f01")
 old_y_line='const float y00'+_SB4+'acc[nt][0] * gsv)) * f0, y01'+_SB4+'acc[nt][1] * gsv)) * f0, y10'+_SB4+'acc[nt][2] * gsv)) * f1, y11'+_SB4+'acc[nt][3] * gsv)) * f1;\n';old_store_s9=old_y_line+_SB386;old_store_q9=old_y_line+_SP162+_SY387;new_store_bf16=(('const float y00 = acc[nt][0] * f0, y01 = acc[nt][1] * f0, y10 = acc[nt][2] * f1, y11 = acc[nt][3] * f1;\n'+_SX236+'if (tok < n) { yr[0] = '+_SB5+'y00); yr[8] = '+_SB5+'y10); }\nif (tok + 1 < n) { yr[H] = '+_SB5+'y01); yr[H + 8] = '+_SB5+'y11); }'))if is_q9 else((_SX146+'\nconst __nv_bfloat16 d00 = '+_SB5+'acc[nt][0] * gsv), d01 = '+_SB5+'acc[nt][1] * gsv), d10 = '+_SB5+'acc[nt][2] * gsv), d11 = '+_SB5+'acc[nt][3] * gsv);\n'+_SX236+'if (tok < n) { yr[0] = d00; yr[8] = d10; }\nif (tok + 1 < n) { yr[H] = d01; yr[H + 8] = d11; }'))
 if old_store_s9 in part:
  part=_s33_replace_exact(part,old_store_s9,new_store_bf16,count=3,label=f"{ns}:wr_bf16_s9")
 else:
  new_store_q9=new_store_bf16+"\n"+_SX402;part=_s33_replace_exact(part,old_store_q9,new_store_q9,count=3,label=f"{ns}:wr_bf16_q9")
 old_setup=_SX378+_SP270;new_setup=(_SP230+(_SB13+('p = tid; p < nf * TOPK; p += NWARP * 32) {\n'+_SP499)));part=_s33_replace_exact(part,old_setup,new_setup,count=1,label=f"{ns}:wr_bf16_setup");old_fin=((_SP315+_SB13+'i = 0; i < nf; ++i) {\n'+_SX0+('h = 0; h < SPW; ++h) {\nfloat2 v0[TOPK];\nconst int f0 = S.f_lo + i;\n'+_SX478))+_SY68+_SB227+_SY124+';\n'+_SY68+_SP228+_SX228+r"""}
}""");new_fin=((_SP230+_SP387+'float accum[8] = {};\n'+_SX0+_SB517+_SX0+_SP122+'int r = fin_r[i * TOPK + k_base + j];\nvalues[j] = r >= 0 ? __ldcg('+_SX1+_SY12+_SB199+' :'+_SY81+'}\n'+_SX0+_SP122+'float coeff = fin_c[i * TOPK + k_base + j];\n'+_SP470+_SX0+'p = 0; p < 4; ++p) {\nconst float2 value = '+_SP4+'*'+_SY21+'packed + p));\n'+_SB221+'}\n')+("" if is_q9 else(('const uint4 nw_vec'+_SY36+'norm_w + tid * 8);\nconst unsigned* nw_packed = reinterpret_cast<const unsigned*>(&nw_vec);\n')))+_SB220+((_SB159+_SP3+_SY169)if is_q9 else('const float2 nw = '+_SP4+'*'+_SY21+'nw_packed + p));\n'+_SB159+_SP3+'fmaf(accum[2 * p], nw.x, accum[2 * p]), fmaf(accum[2 * p + 1], nw.y, accum[2 * p + 1]));\n'))+(_SX387+'}'));part=_s33_replace_exact(part,old_fin,new_fin,count=1,label=f"{ns}:wr_bf16_fin");old_fin_kern=((_SX491+'const int col0 = b * 256 + threadIdx.x * 4;\n'+_SB486+_SX496+'float4 v[TOPK];\nfloat s[TOPK];\n'+_SY68+'const int r = row[k];\nv[k] = r >= 0 ? __ldcg('+_SX4+'args.ybuf + (size_t)r * H + col0)) : make_float4(0.f, 0.f, 0.f, 0.f);\ns[k] = r >= 0 ? __ldcg(args.sumsq + r) : 0.f;\n'+_SY124+', a2 = 0.f, a3 = 0.f;\n'+_SY68+'const float c = row[k] >= 0 ? tw[k] * rsqrtf(s[k]'+_SP78+'a0 += c * v[k].x; a1 += c * v[k].y; a2 += c * v[k].z; a3 += c * v[k].w;\n}\n__nv_bfloat16* out = args.out + (size_t)m * H + col0;\n*'+_SY8+'out) = '+_SP3+'a0, a1);\n*'+_SY8+'out + 2) = '+_SP3+'a2, a3);\n}'));new_fin_kern=((_SX491+'const int col0 = b * 512 + threadIdx.x * 8;\nif (col0 >= H) return;\n'+_SB486+_SX496+'float accum[8] = {};\n'+_SX0+_SB517+'float s[4];\n'+_SX0+_SP122+'int r = row[k_base + j];\nvalues[j] = r >= 0 ? __ldcg('+_SX1+_SY12+'args.ybuf) + (size_t)r * H + col0)) :'+_SY81+'s[j] = r >= 0 ? __ldcg(args.sumsq + r) : 0.f;\n}\n'+_SX0+_SP122+'float coeff = row[k_base + j] >= 0 ? tw[k_base + j] * rsqrtf(s[j]'+_SP78+_SP470+_SX0+'p = 0; p < 4; ++p) {\nconst float2 value = '+_SP4+'*'+_SY21+'packed + p));\n'+_SB221+'}\n'+_SB220+_SB159+_SP3+_SY169+'packed[p] = '+_SX104+'unsigned*>(&value);\n}\n*'+_SP2+'args.out + (size_t)m * H + col0) = result;\n}'))
 if old_fin_kern in part:
  part=_s33_replace_exact(part,old_fin_kern,new_fin_kern,count=1,label=f"{ns}:wr_bf16_fin_kern");part=_s33_replace_exact(part,"cf.gridDim = dim3(M, H / 256);","cf.gridDim = dim3(M, H / 512);",count=1,label=f"{ns}:wr_bf16_fin_grid",)
 return part
_os3_wr_s9_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_os3_wr_s9_parent(src)
 if S35_ALL_OFF or not int(os.environ.get("OS3_S9_WHOLE_ROW_BF16",str(OS3_S9_WHOLE_ROW_BF16))):
  return full
 start=full.index("namespace s9lq {");end=full.index(_SY60,start)+len(_SY60);seg=_os3_whole_row_bf16_qs_patch(full[start:end],"s9lq");return full[:start]+seg+full[end:]
_os3_wr_hx_parent=_hx_final
def _hx_final(src):
 out=_os3_wr_hx_parent(src)
 if S35_ALL_OFF or "namespace q9me {" not in out or not int(os.environ.get("OS3_Q9_WHOLE_ROW_BF16",str(OS3_Q9_WHOLE_ROW_BF16))):
  return out
 start=out.index("namespace q9me {");end=out.index("}  // namespace q9me",start)+len("}  // namespace q9me");seg=_os3_whole_row_bf16_qs_patch(out[start:end],"q9me");return out[:start]+seg+out[end:]
_OS6_SWIGLU_HELPER=r"""
"""+_SB0+'__nv_bfloat16 os6_swiglu_bf16(float gt, float up) {\n  float e, inv;\n  '+_SP103+'" : "=f"(e) : "f"(-1.4426950408889634f * gt));\n  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));\n  return '+_SB5+'(gt * inv) * up);\n}\n'
def _os6_patch_peeled_moe_epilogue(src:str,ns_marker:str,count:int,label:str,patch_w2:bool=True)->str:
 src=_s33_replace_exact(src,ns_marker,ns_marker+_OS6_SWIGLU_HELPER,count=1,label=f"{label}:helper");old_w13=r"""const float gt0 = """+_SX2+'acc[nt][0] * gsv)), up0 = '+_SX2+'acc[nt][2] * gsv));\nconst __nv_bfloat16 v0 = __float2bfloat16(gt0 / (1.f + __expf(-gt0)) * up0);\nconst float gt1 = '+_SX2+'acc[nt][1] * gsv)), up1 = '+_SX2+'acc[nt][3] * gsv));\nconst __nv_bfloat16 v1 = __float2bfloat16(gt1 / (1.f + __expf(-gt1)) * up1);';new_w13=_SP417+_SP487;src=_s33_replace_exact(src,old_w13,new_w13,count=count,label=f"{label}:w13");old_w2='const float y00'+_SB4+'acc[nt][0] * gsv)) * f0, y01'+_SB4+'acc[nt][1] * gsv)) * f0, y10'+_SB4+'acc[nt][2] * gsv)) * f1, y11'+_SB4+'acc[nt][3] * gsv)) * f1;';new_w2=_SX146
 if patch_w2 and old_w2 in src:
  src=_s33_replace_exact(src,old_w2,new_w2,count=count,label=f"{label}:w2")
 return src
def _os6_patch_unpeeled_moe_epilogue(src:str,ns_marker:str,label:str,patch_w2:bool=True)->str:
 src=_s33_replace_exact(src,ns_marker,ns_marker+_OS6_SWIGLU_HELPER,count=1,label=f"{label}:helper");old_w13=_SP623+r"""#endif
}""";new_w13=(r"""if (tok < n) {
"""+_SP417+_SB133+(('args.inter[((size_t)id.rt'+_SP40+') * RPITCH + (col & 127)] = v0;\n')+_SY57+') * I + col] = v0;\n#endif\n}\nif (tok + 1 < n) {\n'+_SP487+'\n')+_SB133+(('args.inter[((size_t)id.rt'+_SP40+' + 1) * RPITCH + (col & 127)] = v1;\n')+_SY57+' + 1) * I + col] = v1;\n#endif\n}'));src=_s33_replace_exact(src,old_w13,new_w13,count=3,label=f"{label}:w13");old_w2='const float y00'+_SB4+'acc[nt][0] * gsv)) * f0, y01'+_SB4+'acc[nt][1] * gsv)) * f0, y10'+_SB4+'acc[nt][2] * gsv)) * f1, y11'+_SB4+'acc[nt][3] * gsv)) * f1;';new_w2=_SX146
 if patch_w2 and old_w2 in src:
  src=_s33_replace_exact(src,old_w2,new_w2,count=3,label=f"{label}:w2")
 return src
def _os6_patch_tiny_s20(s:str)->str:
 s=_s33_replace_exact(s,"namespace t20e {","namespace t20e {"+_OS6_SWIGLU_HELPER,count=1,label="t20e:helper");s=_s33_replace_exact(s,(_SY6+'one_bf16r(float v) { return '+_SX2+'v)); }'),(_SY6+'one_bf16r(float v) { return v; }'),count=1,label="t20e:one_bf16r",);old_one1_w13=(_SY414+(_SX191+_SY356));new_one1_w13=_SX191+'] = os6_swiglu_bf16(v * gs, v2 * gs);';s=_s33_replace_exact(s,old_one1_w13,new_one1_w13,count=1,label="t20e:one1_w13");old_p8_w13=(r"""gt = """+_SX2+r"""gt * gain)); up = """+_SX2+('up * gain));\nargs.inter[(size_t)(route0 + tok) * I + st * 8 + g'+_SY356));new_p8_w13='args.inter[(size_t)(route0 + tok) * I + st * 8 + g] = os6_swiglu_bf16(gt * gain, up * gain);';s=_s33_replace_exact(s,old_p8_w13,new_p8_w13,count=1,label="t20e:p8_w13");old_p8_w2='const float y'+_SB4+'v * gE)'+_SY211+_SB1+_SB170+_SB1+'args.norm_w[col])));';new_p8_w2=(('const float y = (v * gE'+_SY211)+_SB1+_SB170+_SB1+'args.norm_w[col])));');s=_s33_replace_exact(s,old_p8_w2,new_p8_w2,count=1,label="t20e:p8_w2");return s
if not S35_ALL_OFF and OS6_P1_P2_FASTMATH:
 _F2_CUDA=_s33_replace_exact(_F2_CUDA,(_SY6+_SB253+_SY6+'f2x_sigmoid(float x){return f2x_div(1.0f,f2x_ex2((0.0f-x)*1.442695040889634f)+1.0f);}')if "1.442695040889634f" in _F2_CUDA else(_SY6+_SB253+_SY6+_SY512),(_SY6+'f2x_rcp(float x){float r;asm("rcp.approx.ftz'+_SP192+_SY6+'f2x_sigmoid(float x){return f2x_rcp(f2x_ex2((0.0f-x)*1.4426950408889634f)+1.0f);}'),count=1,label="os6_f2_sigmoid",);_F2_CUDA=_s33_replace_exact(_F2_CUDA,"const float inv=f2x_div(scale,sum);","const float inv=scale*f2x_rcp(sum);",count=1,label="os6_f2_inv");_F2_CUDA=_s33_replace_exact(_F2_CUDA,'const float b='+_SX2+'v));',"const float b=v;",count=2,label="os6_f2_nobf16_ss");_D146_CUDA=_s33_replace_exact(_D146_CUDA,(_SY6+'rnd(float v){return '+_SX2+'v));}'),(_SY6+'rnd(float v){return v;}'),count=1,label="os6_d146_rnd",);_T8_CUDA=_s33_replace_exact(_T8_CUDA,('const float2 v01='+_SP4+'__hmul2('+_SP3+'f.x,f.y),pwh[0]));const float2 v23='+_SP4+'__hmul2('+_SP3+_SP500),('const float2 pw01='+_SP4+'pwh[0]),pw23='+_SP4+'pwh[1]);vf[0]=f.x*pw01.x;vf[1]=f.y*pw01.y;vf[2]=f.z*pw23.x;vf[3]=f.w*pw23.y;'),count=1,label="os6_t8_pw",);_T8_CUDA=_s33_replace_exact(_T8_CUDA,('const float nm='+_SX2+'vf[e]*post_rstd));'),"const float nm=vf[e]*post_rstd;",count=1,label="os6_t8_nm",);_os6_pk_source_parent=_pk_source
 def _pk_source():
  src=_os6_pk_source_parent();src=_s33_replace_exact(src,(_SY101+_SX2+'v[i]));'),"/* os6 */",count=2,label="os6_pk_nobf16",);src=_s33_replace_exact(src,_SY281,_SP449,count=2,label="os6_pk_sigmoid",);src=_s33_replace_exact(src,(_SP0+_SP269),(_SY463+_SP0+_SP477),count=2,label="os6_pk_rcp_sum",);return src
 _os6_s9_parent=_h17c_s9_source
 def _h17c_s9_source(src):
  full=_os6_s9_parent(src);start=full.index("namespace s9lq {");end=full.index(_SY60,start)+len(_SY60);seg=_os6_patch_peeled_moe_epilogue(full[start:end],"namespace s9lq {",count=3,label="os6_s9lq");return full[:start]+seg+full[end:]
 _os6_hx_parent=_hx_final
 def _hx_final(src):
  out=_os6_hx_parent(src)
  if "namespace q9me {" not in out:
   return out
  if int(os.environ.get("OS3_Q9_PEEL",str(S33_OS3_Q9_PEEL))):
   return _os6_patch_peeled_moe_epilogue(out,"namespace q9me {",count=3,label="os6_q9me_peel",patch_w2=True)
  return _os6_patch_unpeeled_moe_epilogue(out,"namespace q9me {",label="os6_q9me",patch_w2=True)
 _os6_wds_parent=_lv32_select
 def _lv32_select(source,arm,ssq):
  src=_os6_wds_parent(source,arm,ssq)
  if ssq and arm==1:
   start=src.index(_SB72+_SY0+'smr23_end(');end=src.index('#endif\n'+_SY0+'plan_sched',start);seg=_os6_patch_peeled_moe_epilogue("/*os6*/"+src[start:end],"/*os6*/",count=1,label="os6_wds1")[7:];src=src[:start]+seg+src[end:];src=src.replace("__ldg(args.topk_ids","__ldcg(args.topk_ids").replace("__ldg(args.topk_w","__ldcg(args.topk_w")
  return src
 _os6_os4_sources_parent=_os4_sources
 def _os4_sources():
  srcs,bind=_os6_os4_sources_parent()
  for w_name in("wdo1","wdon"):
   w_src=srcs[w_name+".cu"];start=w_src.index(_SB72+_SY0+'smr23_end(');end=w_src.index('#endif\n'+_SY0+'plan_sched',start);seg=_os6_patch_peeled_moe_epilogue("/*os6*/"+w_src[start:end],"/*os6*/",count=1,label=f"os6_{w_name}")[7:];w_src=w_src[:start]+seg+w_src[end:];srcs[w_name+".cu"]=w_src.replace("__ldg(args.topk_ids","__ldcg(args.topk_ids").replace("__ldg(args.topk_w","__ldcg(args.topk_w")
  return srcs,bind
_OS4_EXP_HELPERS=(('namespace os4_exp {\n'+_SY6+'ex2_lea_fma(float s, float scale, float off_m) {\n  const float w = fmaf(s, scale, off_m);\n')+_SB226+_SY6+'ex2_lea_sn(float x) {\n  const float w = fmaxf(x, -126.0f) + 383.942688f;\n'+_SB226+_SY6+'ex2_lea_sn_fma(float s, float scale, float off_m) {\n  const float w = fmaxf(fmaf(s, scale, off_m), 258.0f);\n'+_SB226+r"""}
""")
def _s35_patch_attention_os4(at:str)->str:
 at=_s33_once(at,_SB48,_OS4_EXP_HELPERS+_SB48,"os4_helpers");sn_start=at.index(_SB48);sn_end=at.index("#ifndef VMG_DEF",sn_start);sn=at[sn_start:sn_end];sn=_s33_once(sn,(_SY193),(_SX248+('const int pl_inv=seq+2*w, ph_inv=pl_inv+1;\nconst int lo_inv=p.window?max(0,pl_inv-p.window+1):0, hi_inv=p.window?max(0,ph_inv-p.window+1):0;\n'+_SY193)),"os4_sn_hoist",);sn=_s33_once(sn,(_SB228+'uint64_t ds[2],qa[2];'),"uint64_t ds[2],qa[2];","os4_sn_score_bar",);old_sm_pack=('auto softmax=[&](int j,float2& alpha) {\n#pragma unroll\n'+_SY408+'const bool own=false;\nconst int kb=k0+(t0+j)*64;\n'+_SP363+'for(int n=0;n<8;++n) {\n'+_SP297+_SP580+_SB581+'for(int st=0;st<4;++st) {\n'+_SX374+_SX363+_SB228+_SX587+'for(int z=0;z<32'+_SX30+_SB87+_SP367+_SB299+r"""};""");new_sm_pack=(('auto softmax_pack=[&](int j,float2& alpha) {\nif constexpr (C == 8) {\n'+_SP0+'z=0;z<32;++z)s[z]*=score_scale;\n}\nconst int kb=k0+(t0+j)*64;\nif(kb+63>=seq || kb<hi_inv) {\n')+_SY87+_SP224+"""const int key=8*n+2*t+(z&1),pos=kb+key;
const bool ok=pos<seq && pos>=((z<2)?lo_inv:hi_inv);
if(!ok)s[4*n+z]=-INFINITY;
}
}
"""+_SP580+'if constexpr (C != 8) { '+_SB205+' }\nconst float nl=fmaxf(ml,xl),nh=fmaxf(mh,xh);\nconst float al=nl==-INFINITY?1.f:ex2(ml-nl),ah=nh==-INFINITY?1.f:ex2(mh-nh);\nml=nl;mh=nh;\n'+_SP413+'if(j>0){'+_SX196+'}\nfloat sl=0,sh=0;\nif constexpr (C == 8) {\n'+_SB87+_SP323+_SY325+'\n'+_SP371+'} else {\nconst float offl_b=383.942688f-offl,offh_b=383.942688f-offh;\n'+_SB87+'const float a=ex2(fmaf(s[8*st],score_scale,-offl)),bb'+_SY114+'1],score_scale,offl_b),c=ex2(fmaf(s[8*st+2],score_scale,-offh)),d'+_SY114+'3],score_scale,offh_b'+_SX194+'ore_scale,-offl)),f'+_SY114+'5],score_scale,offl_b),gg=ex2(fmaf(s[8*st+6],score_scale,-offh)),h'+_SY114+'7],score_scale,offh_b);\n'+_SP371+'}\nll=ll*al+sl;lh=lh*ah+sh;\n#pragma unroll\n'+_SB299+(_SX123+'};'));sn=_s33_once(sn,old_sm_pack,new_sm_pack,"os4_sn_sm_pack");old_loops=(_SP384+_SX580+_SX367+(_SX196+'pack_p();'));new_loops='if(count){\nmb_wait(RF(0),0);score(s,0);wait<0>();mb_arrive(RE(0));\nfloat2 alpha;softmax_pack(0,alpha);\n'+_SX580+'mb_wait(RF(j%RING),(j/RING)&1);\nmb_wait(VF((j-1)%RING),((j-1)/RING)&1);\nscore(s,j);pv(j-1);wait<1>();mb_arrive(RE(j%RING));\nfloat2 alpha;softmax_pack(j,alpha);';sn=_s33_once(sn,old_loops,new_loops,"os4_sn_loops");at=at[:sn_start]+sn+at[sn_end:];vkb_start=at.index("#ifndef VMG_DEF",sn_start);vkb_end=at.index("int64_t verifykb_ok(",vkb_start);vkb=at[vkb_start:vkb_end];vkb=_s33_once(vkb,(_SY52+',int FA=0,bool EVF=false>'),_SY520,"os4_vkb_tpl",);old_nm=((_SP289+_SB158)+_SP220+_SP388);new_nm=((_SP289+'      constexpr float kBias = V32 ? 384.0f : 383.942688f;\n      const float offl_m=kBias-ml,offh_m=kBias-mh;\n')+_SB225+'        const float a'+_SB40+'],score_scale,offl_m),bb'+_SB40+'+1],score_scale,offl_m),c'+_SB40+'+2],score_scale,offh_m),d'+_SB40+'+3],score_scale,offh_m);\n        const float e'+_SB40+'+4],score_scale,offl_m),f'+_SB40+'+5],score_scale,offl_m),gg'+_SB40+'+6],score_scale,offh_m),h'+_SB40+'+7],score_scale,offh_m);\n'+_SP388);vkb=_s33_once(vkb,old_nm,new_nm,"os4_vkb_nm");vkb=_s33_once(vkb,((_SB2+_SP20+',1,true>,')+_SY1+_SP47),((_SB2+_SP20+',1,true,false>,')+_SY1+_SX8+_SX513+_SY1+_SP47),"os4_vkb_cfg",);vkb=_s33_once(vkb,_SP462,_SY446,"os4_vkb_entry",);return at[:vkb_start]+vkb+at[vkb_end:]
def _s35_patch_attention_os2(src:str)->str:
 vs_helpers=((_SY7+'v'+_SX349+_SY228+_SY0+'mma3'+_SP110+'3'+_SB41+'3]) {\n'+_SX221+_SP7+'}, {%32,%33,%34,%35}, %44, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%36,%37,%38,%39}, %45, yes, 1, 1;\\n"\n'+_SP32+_SP7+'}, {%40,%41,%42,%43}, %46, yes, 1, 1;\\n"\n'+_SY47+(_SY334+'r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "l"(ds[0]), "l"(ds[1]), "l"(ds[2]));\n}\n')));vs_ns=src.index("namespace verify_small_m218 {");vs_end=src.index("namespace awtrans_m218 {",vs_ns);vs=src[vs_ns:vs_end];vs=_s33_once(vs,"#endif\nstruct Params {",vs_helpers+"#endif\nstruct Params {","vs_helpers");ks_start=vs.index('template<bool STATIC_FULL> '+_SP5+'384,2) void kernel_static(');ks_end=vs.index("void verify_small_run(",ks_start);ks=vs[ks_start:ks_end];ks=_s33_once(ks,_SB457,('template<bool STATIC_FULL, bool FP8_PV = false> '+_SP5+'384,2) void kernel_static'+_SX7+'Params p) { if(p.coop!=2){DL_PDL_TRIGGER_ONLY();}'),"ks_tpl",);ks=_s33_once(ks,(_SX319+_SX147+('*'+_SX20+'ns+512+j*64+c*16+2*d)=vf;')),(_SX58+_SX147+_SY116+_SP26+'ns)+512+j*64+c*16+2*d)=v8;\n} else {\n'+_SX319+_SX147+_SP485+'}'),"ks_new_v8",);ks=_s33_once(ks,(_SP50+'12288+6144+key*64+c*16),vc+off,valid,0);'),(_SX58+_SP50+'12288+6144+key*64+(c^((key>>1)&3))*16),vc+off,valid,0);\n} else {\n'+_SB463+'}'),"ks_v_swiz",);ks=_s33_once(ks,(_SX92+_SX259+'*'+_SP2+('sm+(j%RAW_STAGES)*12288'+_SB78)),(_SX92+_SX259+'*'+_SP2+_SX483+_SX58+'const uint4 v8=key<8 ? *'+_SX1+_SX5+'8_t*>(ns)+512+key'+_SY217+'*'+_SP2+'sm+(j%RAW_STAGES)*12288+6144+key*64+(cc^((key>>1)&3))*16)=v8;\n}'),"ks_own_v8",);ks=_s33_once(ks,(_SX270+'if(j<past_tiles) {'),(_SX270+_SX58+'const int u=tid-128, wv=u>>5, ks=wv&1, g=lane>>2, t=lane&3;\nconst uint8_t* vsrc=sm+(j%RAW_STAGES)*12288+6144;\n'+_SP0+'T=0;T<2;++T) {\nif(T==1 && ks) '+_SY337+'vsrc'+_SP189+'half)+uint32_t(T*4096);\n'+_SP0+'cc=0;cc<2;++cc) {\nconst int Cc=2*(wv>>1)+cc;\n'+_SP294+_SB248+_SX509+_SY449+_SB449+_SP304+'} else if(j<past_tiles) {'),"ks_ldmatrix_v",);ks=_s33_once(ks,"uint32_t pp[6][4] = {};","uint32_t pp[FP8_PV ? 3 : 6][4] = {};","ks_pp_decl");ks=_s33_once(ks,('uint64_t ds[6];\n'+_SP0+'st=0;st<6'+_SB144+'6;++st) {'+_SB45+_SP0+'st=0;st<6'+_SB31+_SP145+'6;++st) {\n'+_SP0+_SB263+'}'),(_SX58+'uint64_t ds[3];\n'+_SP0+'st=0;st<3;++st)ds[st]=desc8(vb+uint32_t((st>>1)*4096))+uint64_t(2*(st&1));\n'+_SP0+'st=0;st<3;++st) {'+_SB45+_SP0+'st=0;st<3'+_SB31+'3_pv8(o,pp,ds);\ncommit();\nTILE_STAMP(j,8);\n'+_SP0+'st=0;st<3;++st) {'+_SB45+'} else {\nuint64_t ds[6];\n'+_SP0+'st=0;st<6'+_SB144+'6;++st) {'+_SB45+_SP0+'st=0;st<6'+_SB31+_SP145+'6;++st) {'+_SB45+'}'),"ks_pv",);ks=_s33_once(ks,_SP283,"const float offl=ml==-INFINITY?0.f:(FP8_PV ? ml-4.f : ml),offh=mh==-INFINITY?0.f:(FP8_PV ? mh-4.f : mh);","ks_off",);ks=_s33_once(ks,(_SP0+'st=0;st<6;++st) {\n'+_SB135+_SP0+_SB263+'}'),(_SX58+_SP0+"""st=0;st<3;++st) {
const float* p = s + 16 * st;
pp[st][0]=vs8_pack4(p[0],p[1],p[4],p[5]);
pp[st][1]=vs8_pack4(p[2],p[3],p[6],p[7]);
pp[st][2]=vs8_pack4(p[8],p[9],p[12],p[13]);
pp[st][3]=vs8_pack4(p[10],p[11],p[14],p[15]);"""+_SB45+'} else {\n'+_SP0+'st=0;st<6;++st) {\n'+_SB135+_SX132+'}'),"ks_pack_p",);ks=_s33_once(ks,(_SY173+'uint32_t l[6],h[6];\n'+_SP0+_SY251+_SP15+'lq)),fh'+_SP15+'hq));\n'+_SY268+'};'),(_SY173+_SX58+'float fl=0.f,fh=0.f;\n'+_SP0+"""st=0;st<6;++st){
fl+=(s[8*st]+s[8*st+1])+(s[8*st+4]+s[8*st+5]);
fh+=(s[8*st+2]+s[8*st+3])+(s[8*st+6]+s[8*st+7]);
}
ll=ll*alpha.x+fl;lh=lh*alpha.y+fh;
} else {
uint32_t l[6],h[6];
"""+_SP0+_SY251+_SP15+'lq)),fh'+_SP15+'hq));\n'+_SY268+'}\n};'),"ks_psum",);vs=vs[:ks_start]+ks+vs[ks_end:];vs=_s33_once(vs,(_SX463+_SY1+_SY308+'}'),(_SP630+_SY630+_SY1+_SB631),"ks_dispatch",);vs=_s33_once(vs,(_SP264+'p.coop=0;\nif(p.coop) {'),(_SP264+('p.coop=(!std::getenv("OS7_P4_V1F_MERGE")||('+_SP22+'7_P4_V1F_MERGE"))&2))?2:0;\nif(p.coop==1) {')),"ks_coop_pdl",);out=src[:vs_ns]+vs+src[vs_end:];out=_s33_once(out,(_SY134+'}'),(_SY134+((('template<int S>\n'+_SP5+'128) void merge_s128(Params p) {\n__shared__ float sm_mx[4],sm_den[4],sm_acc[4][64];\nconst int tid=threadIdx.x,warp=tid>>5,lane=tid&31,sg=tid>>3,c=tid&7;\n')+_SY489+'\nconst int j=(r%64)/8,h=pair*16+(r/64)*8+(r%8);\n'+_SY176+_SP353+_SB193+_SY28+'":::"memory");\n'+_SB3+_SB60+'constexpr int N=S/16;\nfloat ms[N],ls[N];uint4 raw[N];\n')+_SP0+'i=0;i<N;++i){\nconst int s=i*16+sg;\nconst float* sp=p.part+((size_t(unit)*S+s)*128+r)*36;\nfloat2 st=*'+_SP14+'sp);\nms[i]=st.x;ls[i]=st.y;\nraw[i]=*'+_SX1+r"""sp+4+4*c);
""")+_SY367+(r"""mx=fmaxf(mx,"""+_SP1+'mx,8));\nmx=fmaxf(mx,'+_SP1+"""mx,16));
if(lane==0)sm_mx[warp]=mx;
__syncthreads();
mx=fmaxf(fmaxf(sm_mx[0],sm_mx[1]),fmaxf(sm_mx[2],sm_mx[3]));
float denom=0.f,acc[8]={};
"""+_SP0+'i=0;i<N;++i){\n'+_SP493+"""denom+=w*ls[i];
float2 v0=bf2(raw[i].x),v1=bf2(raw[i].y),v2=bf2(raw[i].z),v3=bf2(raw[i].w);
acc[0]=fmaf(w,v0.x,acc[0]);acc[1]=fmaf(w,v0.y,acc[1]);
acc[2]=fmaf(w,v1.x,acc[2]);acc[3]=fmaf(w,v1.y,acc[3]);
acc[4]=fmaf(w,v2.x,acc[4]);acc[5]=fmaf(w,v2.y,acc[5]);
acc[6]=fmaf(w,v3.x,acc[6]);acc[7]=fmaf(w,v3.y,acc[7]);
}
"""+_SP0+'step=8;step<=16;step<<=1){\ndenom+='+_SP1+r"""denom,step);
"""+_SP0+'k=0;k<8;++k)acc[k]+='+_SP1+(('acc[k],step);\n}\nif(lane<8){\n*'+_SX14+'&sm_acc[warp][8*lane])=make_float4(acc[0],acc[1],acc[2],acc[3]);\n*'+_SX14+'&sm_acc[warp][8*lane+4])=make_float4(acc[4],acc[5],acc[6],acc[7]);\nif(lane==0)sm_den[warp]=denom;\n')+_SB6+'if(tid<32){\nfloat f=scale*rcp(sm_den[0]+sm_den[1]+sm_den[2]+sm_den[3]);\nfloat2 s0=*')+_SP14+'&sm_acc[0][2*tid]);\nfloat2 s1=*'+_SP14+'&sm_acc[1][2*tid]);\nfloat2 s2=*'+_SP14+'&sm_acc[2][2*tid]);\nfloat2 s3=*'+_SP14+'&sm_acc[3][2*tid]);\nfloat x=(s0.x+s1.x+s2.x+s3.x)*f,y=(s0.y+s1.y+s2.y+s3.y)*f;\nfloat ss=fmaf(x,x,y*y);\n'+_SP0+'step=16;step;step>>=1)ss+='+_SP1+_SP320+'*'+_SY8+'p.out+((size_t(b)*8+j)*p.hq+h)*64+2*tid)='+_SP3+("""(x*norm)*gate.x,(y*norm)*gate.y);
}
}
template<int S>
cudaError_t launch_s128(Params p,int batch,cudaStream_t stream,bool pdl) {
auto k=merge_s128<S>;
"""+_SP18+'128,batch*(p.hk/2),1);cfg.blockDim=dim3(128);cfg.stream=stream;\n'+_SP10+'{};\nif(pdl){attr.id='+_SP6+_SX462))+_SY134+r"""}"""),"atrs_merge_s128_def",);out=_s33_once(out,('if(length==8 && splits==4'+_SB82+'8,4,2,4,0'+_SB81),(_SB459+'if(length==8 && splits==128) status=atrs_m218::launch_s128<128>(p,batch,stream,true);'),"atrs_launch_s128",);return out
_s35_comp_c1_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_s35_comp_c1_parent(srcs))
 if S35_ALL_OFF:
  return out
 if OS6_P1_P2_FASTMATH:
  out["moe_tiny_s20.cu"]=_os6_patch_tiny_s20(out["moe_tiny_s20.cu"]);out["dl_t8tail.cu"]=_T8_CUDA
 if OS4_ATTN_ARM==5:
  out["attention.cu"]=_s35_patch_attention_os4(out["attention.cu"])
 if OS2_VS_MODE:
  out["attention.cu"]=_s35_patch_attention_os2(out["attention.cu"])
 return out
_NG81_DENSE_HELPER=(r"""
"""+_SY0+('ng81_hot_store(__nv_bfloat16* p, uint2 v) {\n  unsigned long long policy;\n  asm volatile("'+_SB49+'last.b64 %0,1.0;" : "=l"(policy));\n  asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0],{%1,%2},%3;"\n    :: "l"(p),"r"(v.x),"r"(v.y),"l"(policy) : "memory");\n}\n'))
def _ng81_l2_source(src:str)->str:
 begin=src.index(_SX52+'>\n'+_SP5+'Threads,2) void row_prewait(');end=src.index("\n}\n}\nvoid boundary146(",begin)+2;body=src[begin:end];body=_s33_once(body,"float post_eps,float pre_eps){","float post_eps,float pre_eps,bool hot){","ng81_sig");old=_SP512;body=_s33_once(body,old,"if(hot)ng81_hot_store(output+base+col,out.u);else "+old,"ng81_store");src=src[:begin]+body+src[end:];begin=src.index(_SY102);body=src[begin:];body=_s33_once(body,(_SY349+'){'),(_SY349+',bool hot){'),"ng81_host_sig",);body=_s33_once(body,(_SY210+'));};'),(_SY210+',hot));};'),"ng81_host_call",);src=src[:begin]+body;return _s33_once(src,"namespace dense146 {","namespace dense146 {\n"+_NG81_DENSE_HELPER,"ng81_ns")
if not S35_ALL_OFF and NG81_L2_ON:
 _D146_CUDA=_ng81_l2_source(_D146_CUDA);_ng81_bind_start=_D146_BIND.index(_SY102);_D146_BIND=_D146_BIND[:_ng81_bind_start]+_s33_once(_D146_BIND[_ng81_bind_start:],"double,double,bool,bool);","double,double,bool,bool,bool);","ng81_bind",)
 class _Ng81Dense:
  def __init__(self,native):
   self.native=native
  def __getattr__(self,name):
   return getattr(self.native,name)
  def run_prewait(self,*args):
   return self.native.run_prewait(*args,bool(NG81_L2_ON and _ng81_l2_active))
 _ng81_l2_build_parent=_d146_build
 def _d146_build():
  global _D146_MOD;module=_ng81_l2_build_parent()
  if not isinstance(module,_Ng81Dense):
   _D146_MOD=_Ng81Dense(module)
  return _D146_MOD
 _ng81_l2_kernel_parent=kernel_fn
 def kernel_fn(data,state):
  global _ng81_l2_active;c=data["config"];t=c["tokens"];t128_on=bool(int(os.environ.get("OS7_D146_T128",str(OS7_D146_T128))));snode_on=bool(int(os.environ.get("OS7_VKB_SNODE",str(OS7_VKB_SNODE))));os.environ["VKB_SNODE"]="1" if(not S35_ALL_OFF and snode_on)else "0";os.environ["NG38_MODE"]="D146_T128_T256" if(not S35_ALL_OFF and t128_on)else "D146_T256_ONLY";_ng81_l2_active=bool(c["q_len"]==8 and((t128_on and t==128)or 193<=t<=256))
  try:
   return _ng81_l2_kernel_parent(data,state)
  finally:
   _ng81_l2_active=False
def _os2_one(s:str,old:str,new:str,label:str)->str:
 cnt=s.count(old);assert cnt==1,f"OS2 M7 patch {label}: count={cnt}";return s.replace(old,new,1)
def _os2_patch_cx_m7(cx:str)->str:
 cx=_os2_one(cx,('template<int C>\n'+_SB287),('template<int C, int CX_MODE = 0>\n'+_SB287),"vd_kernel template",);old_pro='if (tid == 0) {\n'+_SX153+_SX11+_SX96+_SY13+_SB150+_SP98+_SY250+'{\n'+_SX0+_SB74+_SY269+_SX255+_SX0+'j = 0; j < 4; ++j)\n'+_SB267+'}\n}';new_pro=(('int seq_raw;\nfloat ks, vs;\nif constexpr (CX_MODE >= 1) {\n'+_SY15+'nc.b32 %0,[%1];" : "=r"(seq_raw) : "l"(p.cache_seqlens + b) : "memory");\n')+_SX97+'" : "=f"(ks) : "l"(p.k_scale) : "memory");\n'+_SX97+'" : "=f"(vs) : "l"(p.v_scale) : "memory");\n}\nif (tid == 0) {\n'+_SX153+_SX11+_SX96+_SY13+_SB150+_SP98+"""float inv_early;
asm volatile("shfl.sync.idx.b32 %0,%1,%2,31,-1;"
: "=f"(inv_early) : "f"(p.inv_freq[lane]), "r"(lane) : "memory");
int rows[K/32];
int seq, hi, lo, k0, k1, n;
float sc;
"""+_SP102+'if constexpr (CX_MODE == 0) {\nseq = p.cache_seqlens[b]-1; '+_SB195+_SX260+'ks = *p.k_scale; vs = *p.v_scale; sc = p.qk_scale*ks*LOG2E;\n'+_SX0+_SB74+_SY269+_SX255+_SX0+'j = 0; j < 4; ++j)\n'+_SB267+'}\n} else {\nconst int seq_real = seq_raw - 1;\nseq = (p.B == 1 && p.page == 1 && p.max_pages > 0) ? (p.max_pages - 1) : seq_real;\n'+_SB195+_SX260+'const int lane_pos = 8*w+(lane&7)+32*(lane/8);\nint idx_r[K/128];\n'+_SX0+_SB74+'const int pos = k0+128*i+lane_pos;\nconst bool vld = (pos >= 0 && pos < min(k1,seq) && pos < p.max_pages);\nconst int* ep'+_SB191+'ld ? pos : 0);\n'+_SP458+': "=&r"(idx_r[i]) : "l"(ep), "r"(int(vld)) : "memory");\n}\n'+_SB54+'if (p.B == 1 && '+_SX214+'seq = seq_real; '+_SB195+_SX260+_SB54+_SX0+_SB74+'const int pos = k0+128*i+lane_pos;\nidx_r[i] = pos < min(k1,seq) ? __ldg(p.page_table+(size_t)b*p.max_pages+pos) : 0;\n}\n}\n'+_SX0+_SB74+_SX0+('j = 0; j < 4; ++j)\nrows[4*i+'+_SB213+'dx_r[i],lane/4+8*j);\n}\nsc = p.qk_scale*ks*LOG2E;\n}'));cx=_os2_one(cx,old_pro,new_pro,"vd_kernel prologue");cx=_os2_one(cx,(_SP102+'if (p.rope_theta != 0.f) rope_sincos(__fmul_rn(float(seq),inv_early),&si,&co);'),('if constexpr (CX_MODE == 0) {\n'+_SB54+'}'),"vd_kernel rope_sincos guard",);old_qk='float scores[NK][4] = {};\n'+_SB47+_SP253+'vg_commit(); vg_wait();';new_qk='float scores[NK][4] = {};\nuint32_t all_a[NK][2][4];\n'+_SB47+_SP253+_SB121+'CX_MODE >= 2) {'+_SB17+_SX70+'\n}\nvg_wait();';cx=_os2_one(cx,old_qk,new_qk,"vd_kernel qk overlap");old_pv_merge=('float out[4] = {};\nuint32_t all_a[NK][2][4];'+_SB17+_SX70+'\n'+_SB47+'for (int j = 0; j < NK; ++j)\n'+_SX150+'vg_commit(); vg_wait();\n'+_SB98+_SX0+_SY147+'}\n}\n#else'+_SB17+' {\n'+_SX100+_SX0+_SP146+'#endif'+_SP57+'den0 = den1 = 0.f'+_SY10+_SP72+_SX0+_SX37+_SX154+_SX473+_SP148+_SX15+_SB147+'if (dim == 0) {\n'+_SB260+_SX15+_SB148+'}\n}');new_pv_merge=(_SB307+'if constexpr (CX_MODE < 2) {'+_SB17+_SX70+'\n}\n'+_SB47+'for (int j = 0; j < NK; ++j)\n'+_SX150+_SB121+'CX_MODE >= 3) {\nden0 = den1 = 0.f'+_SY10+_SP72+_SX0+_SB473+_SB343+' '+_SY321+_SP57+'if (w == 0 && g == 0) {\n'+_SX0+_SX37+_SX481+'const uint32_t rmb = mapa(rxbar,col+z);\n'+_SX15+'f32 [%0],%1,[%2];"\n'+_SP488+'}\n}\n}\nvg_wait();\n'+_SB98+_SX0+_SY147+'}\n}\n#else'+_SB17+' {\n'+_SX100+_SX0+_SP146+'#endif\nif constexpr (CX_MODE < 3) {'+_SP57+'den0 = den1 = 0.f'+_SY10+_SP72+'}\n'+_SX0+_SX37+_SX154+_SY347+'(CX_MODE >= 3) ? merge_inv[z] : (den > 0.f ? 1.f/den : 0.f);\n'+_SP148+_SX15+_SB147+'if constexpr (CX_MODE < 3) {\nif (dim == 0) {\n'+_SB260+_SX15+_SB148+'}\n}\n}');cx=_os2_one(cx,old_pv_merge,new_pv_merge,"vd_kernel pv merge_overlap");cx=_os2_one(cx,('auto kernel = cx64::vd_kernel<C>;\n'+_SB152+_SX63+','+_SY1+_SX288+_SP24+'1);'),(('const int spm_b1 = std::getenv("OS2_SPEC_PT") ? '+_SP22+'2_SPEC_PT")) : 1;\nconst int cxm = (p.B == 1) ? (spm_b1 ? 3 : 0) : (std::getenv("OS2_M6_CX") ? '+_SP22+'2_M6_CX")) : 0);\nconst int cidx = (cxm >= 3) ? 3 : (cxm == 2 ? 2 : (cxm == 1 ? 1 : 0));\nauto kernel = (cidx == 3) ? cx64::vd_kernel<C, 3> : ((cidx == 2) ? cx64::vd_kernel<C, 2> : ((cidx == 1) ? cx64::vd_kernel<C, 1> : cx64::vd_kernel<C, 0>));\n')+_SB152+'static bool configured[4]={};\nif (!configured[cidx]) {\n  '+_SX63+','+_SY1+'smem);\n  if (C > 8) '+_SX63+','+_SP24+'1);\n  configured[cidx]=true;\n}'),"launch_vd dispatch",);return cx
def _os2_patch_at_m7(src:str)->str:
 ab_start=src.index(_SX69+_SX155+'abfull_pipe_kernel(');ab_end=src.index(_SX69+_SX316+'gather3_kernel(',ab_start);ab=src[ab_start:ab_end];ab=_os2_one(ab,(_SX69+_SX155+_SX170),((_SB77+',int PRODUCERS, int AB_MODE = 0>\n')+_SX155+_SX170),"abfull template",);old_ab_pro=('const int seq = p.seq_lens[b];\n'+_SX488+'const int k0 = 0 ? max(0, seq - (0 - 1)) : 0;\n'+_SB219+_SY457+_SY454+_SB295+'const uint32_t bars='+_SY129+_SX160+_SX250+_SY161+'if(j<my_tiles && pos<k1)\n'+_SY266+_SB164+_SY69+'cp_async_wait<0>();\n'+_SY479);new_ab_pro='const int seq_real = p.seq_lens[b];\n'+_SX488+"""int seq = (AB_MODE == 1 && p.B == 1 && p.lg_ps == 0 && p.max_pages > 1) ? (p.max_pages - 1) : seq_real;
int k0 = 0 ? max(0, seq - (0 - 1)) : 0;
int k1 = seq;
int nkeys = k1 - k0;
TL_STAMP(2);
int ntiles_all = (nkeys + TILE - 1) / TILE;
int t0 = pow2_nc ? int((int64_t(ntiles_all)*ci)>>lg_nc) : int((int64_t(ntiles_all)*ci)/NC);
int t1 = pow2_nc ? int((int64_t(ntiles_all)*(ci+1))>>lg_nc) : int((int64_t(ntiles_all)*(ci+1))/NC);
int my_tiles = t1 - t"""+_SX164+_SY129+_SX160+_SX250+_SY161+'if(j<my_tiles && pos<k1)\n'+_SY266+_SB164+_SY69+'cp_async_wait<0>();\n'+_SY450+_SY161+'pt_s[i] = (j<my_tiles && pos<k1) ? pt_b[lg>=0?pos>>lg:pos/ps] : 0;\n}\n}\n}\n'+_SY479;ab=_os2_one(ab,old_ab_pro,new_ab_pro,"abfull producer");old_ab_con=_SB160+_SY69+_SY132+_SX295+_SY149+_SP76+_SB283;new_ab_con=(_SB160+_SX300+_SY490+'if constexpr (AB_MODE >= 2) {\nif (new_thread) new_row = p.cache_loc[(int64_t)b * L + n_j];\nif (tid < 8) {\nint thr = 0;\n'+_SY149+_SP76+'}\n'+_SY69+_SY450+'}\n}\n'+_SY132+_SP628+'if constexpr (AB_MODE >= 2) {\n'+_SY300+_SY131+'}\n}\n'+_SX620+"""if (rope && tid < 32 * LMAX) {
const int j = tid >> 5, i = tid & 31;
if (j < L) {
const float a = (float)(seq + j) * p.inv_freq[i];
float s, c;
sincosf(a, &s, &c);
ang_s[j * 32 + i] = make_float2(c, s);
}
}
if constexpr (AB_MODE < 2) {
if (tid < 8) {
int thr = 0;
"""+_SY149+_SP76+_SB23+'} else if (rope) {\n'+_SB23+'}');ab=_os2_one(ab,old_ab_con,new_ab_con,"abfull consumer prewait and kv hoist");old_ab_newkv=(_SX237+_SY131+(_SB119+'\n}'));new_ab_newkv='if constexpr (AB_MODE < 2) {\n'+_SP295+'}';ab=_os2_one(ab,old_ab_newkv,new_ab_newkv,"abfull new_thread guard");ab=_os2_one(ab,(_SB23+_SB283),(_SB23+'if constexpr (AB_MODE < 2) { '+_SB283+' }'),"abfull dedup bar.sync 14",);src=src[:ab_start]+ab+src[ab_end:];old_launch_ab=(_SB101+_SP140+'abfull_'+_SB104+'>;\n'+_SP46+'{'+_SP9+_SY1+(_SP128));new_launch_ab=_SB101+'(const Params& p,int units,cudaStream_t stream) {\nconstexpr int smem=smem_bytes<1,STAGES>()+256;\nconst int ab'+_SX129+'AB") ? '+_SP22+'2_M7_AB")) : 0;\nconst int cidx = (abm >= 2) ? 2 : (abm == 1 ? 1 : 0);\n'+_SX323+'\nstatic bool configured[3]={};\nif(!configured[cidx]){'+_SP9+_SY1+'smem));configured[cidx]=true;}';src=_os2_one(src,old_launch_ab,new_launch_ab,"launch_abfull dispatch");ar_ns=src.index("namespace asres_m218 {");ar_end=src.index("namespace asold_m218 {",ar_ns);ar=src[ar_ns:ar_end];ar=_os2_one(ar,('template<int C> '+_SY58),((_SB203+'> ')+_SY58),"asres template",);old_ar_head=_SY469+_SX482+_SX499;new_ar_head=_SY182+"""
const int b = (SPEC_MODE >= 1 && p.HK == 2) ? (unit >> 1) : (unit / p.HK);
const int h = (SPEC_MODE >= 1 && p.HK == 2) ? (unit & 1)  : (unit % p.HK);
const int seq_real = __ldg(p.seq + b);
int seq = (SPEC_MODE >= 1 && p.PS == 1 && p.MP > 8 && gridDim.x == C * p.HK) ? (p.MP - 8) : seq_real;
int k0=max(0,seq-p.WIN+1),nk=seq+8-k0;
int t0=(nk*split+C-1)/C,t1=(nk*(split+1)+C-1)/C,count=t1-t0;""";ar=_os2_one(ar,old_ar_head,new_ar_head,"asres head speculative seq");old_ar_pt='if(tid<128){\n'+_SB262+_SB131+'#endif\nfor(int i=tid;i<L::N;i+=128){int pos=k0+t0+i;idx[i]=i<count&&pos<seq?p.pt[(size_t)b*p.MP+pos/p.PS]*p.PS+pos%p.PS:0;}';new_ar_pt=(('if(tid<128){\n'+_SY53+""">= 1) {
if (p.PS == 1) {
const int pos0 = k0 + t0 + tid;
const int pos1 = pos0 + 128;
const int pt0 = (tid < count && pos0 >= 0 && pos0 < seq && pos0 < p.MP) ? __ldg(p.pt + (size_t)b * p.MP + pos0) : 0;
const int pt1 = (tid + 128 < L::N && tid + 128 < count && pos1 >= 0 && pos1 < seq && pos1 < p.MP) ? __ldg(p.pt + (size_t)b * p.MP + pos1) : 0;
idx[tid] = pt0;
if (tid + 128 < L::N) idx[tid + 128] = pt1;
} else {
""")+_SY146+'}\nif ('+_SX214+_SX484+_SY476+_SY146+'}\n} else {\n'+_SY146+'}\n'+_SB262+_SB131+'#endif');ar=_os2_one(ar,old_ar_pt,new_ar_pt,"asres tid<128 speculative pt");old_ar_pdl1=_SY74+_SB268+_SY23+_SY255+_SP54+'#else\n'+_SY23+'#endif';new_ar_pdl1=_SY74+_SB268+_SY53+'< 2) { asm volatile("bar.sync 8,256;":::"memory"); }\n'+_SY255+_SP54+_SY53+'>= 2) { asm volatile("bar.sync 8,256;":::"memory"); }\n#else\n'+_SY23+'#endif';ar=_os2_one(ar,old_ar_pdl1,new_ar_pdl1,"asres tid<128 bar8 sink");old_ar_else=_SP291+_SP0+_SB454+_SY23+_SX68+_SP54+_SP268+_SP0+'k=0;k<4;++k)qv[k]=__ldcg((const uint4*)(in+8*k));';new_ar_else=(_SP291+_SP0+'i=tid-128;'+_SB458+'}\n'+_SY53+'>= 1) {\nif ('+_SX214+_SX484+_SY476+'for(int i=tid-128;'+_SB458+'}\n}\n}}\n'+_SY53+'>= 2) {'+_SX50+'6,128;":::"memory");\n'+_SP53+'8,256;":::"memory");\n} else {\n'+_SY23+'}\n'+_SX68+_SY53+'< 2) {\n'+_SP54+'}\n'+_SP268+_SP0+_SP496+_SY74+_SY53+'>= 2) {\n'+_SP54+'}\n#endif');ar=_os2_one(ar,old_ar_else,new_ar_else,"asres tid>=128 speculative sincos + bar8 arrive + qv first");ar=_os2_one(ar,(_SX264+_SP169),(_SX264+('const int ar'+_SX129+'AR") ? '+_SP22+'2_M7_AR")) : ((!std::getenv("OS2_SPEC_PT") || '+_SP22+'2_SPEC_PT")) > 0) ? 1 : 0);\n'+_SB179+_SY323)),"resident_run dispatch",);src=src[:ar_ns]+ar+src[ar_end:];src=_os2_one(src,_SY489,"const int r=blockIdx.x,unit=blockIdx.y,b=(p.hk==2)?unit:unit/(p.hk/2),pair=(p.hk==2)?0:unit%(p.hk/2);","atrs merge_s128 div elim",);sn_start=src.index(_SB48);sn_end=src.index("#ifndef VMG_DEF",sn_start);sn=src[sn_start:sn_end];sn=_os2_one(sn,((_SX212+'>\n')+_SY58),((_SX212+',int SN_OPT=0>\n')+_SY58),"snode2 template",);old_sn_pro=_SB448+_SY32+_SP252+_SP0+_SX254+'}\n'+_SB257+_SP2+_SP154+'__syncthreads();';new_sn_pro=(('const '+_SY80+""",split=blockIdx.x%C;
float invl=0.f;if(tid<128)invl=p.inv[lane];
const int unit=blockIdx.x/C;
const int b=(SN_OPT>=1 && p.hkv==2)?(unit>>1):(unit/p.hkv);
const int head=(SN_OPT>=1 && p.hkv==2)?(unit&1):(unit%p.hkv);
int seq; float ks;
if constexpr (SN_OPT>=1) {
"""+_SY15+'nc.'+_SX356)+_SX97+"""" : "=f"(ks) : "l"(p.ks) : "memory");
} else {
seq=p.seq[b]; ks=*p.ks;
}
uint8_t* qs=sm+Q_OFF;
float2* angles="""+_SY32+_SP252+_SP0+_SX254+'}\nif constexpr (SN_OPT>=1) {\nfor(int i=tid;i<3072/16;i+=256)*'+_SP2+_SP154+"""}
const int k0=max(0,seq-p.window+1);
const int ntiles=(seq-k0+63)/64,t0=ntiles*split/C,t1=ntiles*(split+1)/C;
const int past_tiles=t1-t0,HN=split==0,count=past_tiles;
if constexpr (SN_OPT>=1) {
const int pos0=k0+t0*64+tid;
const bool v0=((tid>>6)<count && pos0<seq);
const int* ep0=p.pt+(size_t)b*p.max_pages+(v0?(p.lg_page==0?pos0:(pos0>>p.lg_page)):0);
int pt0=0, pt1=0;
"""+_SP458+""": "=&r"(pt0) : "l"(ep0), "r"(int(v0)) : "memory");
if(tid<128){
const int i1=tid+256, pos1=k0+t0*64+i1;
const bool v1=((i1>>6)<count && pos1<seq);
const int* ep1=p.pt+(size_t)b*p.max_pages+(v1?(p.lg_page==0?pos1:(pos1>>p.lg_page)):0);
"""+_SX29+"""p1; mov.u32 %0,0; setp.ne.u32 p1,%2,0; @p1 ld.global.nc.u32 %0,[%1];}"
: "=&r"(pt1) : "l"(ep1), "r"(int(v1)) : "memory");
}
indices[tid]=pt0;
if(tid<128)indices[tid+256]=pt1;
} else {
"""+_SB257+_SP2+_SP154+'}\n__syncthreads();');sn=_os2_one(sn,old_sn_pro,new_sn_pro,"snode2 prologue");old_sn_mid=('if(tid>=64&&tid<128){\n'+_SP0+'n=0;n<2;++n){\n'+_SP0+_SX257+_SP139+_SX256+_SP255+'}\nif(n<count)'+_SB20+_SB470+_SY23+_SX152+_SP312+_SX261+_SX253+'const auto* k'+_SX18+'&kr);\nconst auto* v'+_SX18+'&vr);\nfloat x[4],ss=0.f;\n'+_SP0+'d=0;d<4;++d){x[d]='+_SB1+'kb[d]);ss+=x[d]*x[d];}\n'+_SP0+'d=1;d<16;d*=2)ss+='+_SP1+'ss,d);\n'+_SY72+'uint16_t kk[2],vv[2];\n'+_SP0+'d=0;d<2;++d){\n'+_SX258+_SB266+'vv[d]=cvt_f32x2_e4m3('+_SB1+'vb[2*d])/vs,'+_SB1+_SB250+_SP473+_SP256+'}');new_sn_mid=('constexpr int PRE_KV = (SN_OPT >= 4) ? 4 : 2;\nif(tid>=64&&tid<128){\n'+_SP0+'n=0;n<PRE_KV;++n){\n'+_SP0+_SX257+_SP139+_SX256+_SP255+'}\nif(n<count)'+_SB20+_SB470+"""float vs_pre=0.f; size_t dst_pre=0;
if constexpr (SN_OPT >= 3) {
if(HN){
vs_pre=*p.vs;
dst_pre=(size_t)p.loc[(size_t)b*8+(tid/16)]*p.hkv*64+head*64+(tid%16)*4;
}
"""+_SP53+'8,256;":::"memory");\nif(HN) asm volatile("bar.sync 6,128;":::"memory");\n} else {\n'+_SY23+'}\n'+_SX152+'if(HN){\nconst float vs=(SN_OPT>=3)?vs_pre:*p.vs;\nconst int j=tid/16,c=tid%16;\n'+_SX261+_SX253+'const auto* k'+_SX18+'&kr);\nconst auto* v'+_SX18+'&vr);\nfloat x[4],ss=0.f;\n'+_SP0+'d=0;d<4;++d){x[d]='+_SB1+'kb[d]);ss+=x[d]*x[d];}\n'+_SP0+'d=1;d<16;d*=2)ss+='+_SP1+'ss,d);\n'+_SY72+'uint16_t kk[2],vv[2];\n'+_SP0+'d=0;d<2;++d){\n'+_SX258+_SB266+'vv[d]=cvt_f32x2_e4m3('+_SB1+'vb[2*d])/vs,'+_SB1+_SB250+'const size_t dst=(SN_OPT>=3)?dst_pre:((size_t)p.loc[(size_t)b*8+j]*p.hkv*64+head*64+dim);\n'+_SP256+'}');sn=_os2_one(sn,old_sn_mid,new_sn_mid,"snode2 bar8 arrive and prewait vs/loc");sn=_os2_one(sn,('for(int j=2;'+_SY175),('for(int j=PRE_KV;'+_SY175),"snode2 PRE_KV loop start",);sn=_os2_one(sn,(_SX500+_SY1+'SMEM));'),(('template<int C,int MODE=0> void launch(P p,int heads){\nconst int sn'+_SX129+'SN") ? '+_SP22+'2_M7_SN")) : (std::getenv("OS2_M6_SN") ? '+_SP22+'2_M6_SN")) : 1);\nconst int cidx = (snm >= 4) ? 3 : (snm == 3 ? 2 : (snm >= 1 ? 1 : 0));\nauto k = (cidx == 3) ? kernel<64,C,MODE,4> : ((cidx == 2) ? kernel<64,C,MODE,3> : ((cidx == 1) ? kernel<64,C,MODE,1> : kernel<64,C,MODE,0>))'+_SX131+'[4]={};\nif(!configured[cidx]){'+_SB2+'k,')+_SY1+'SMEM));configured[cidx]=true;}'),"snode2 launch dispatch",);src=src[:sn_start]+sn+src[sn_end:];vkb_start=src.index("namespace verifykb_m218 {");vkb_end=src.index("namespace atrs_m218 {",vkb_start);vkb=src[vkb_start:vkb_end];vkb=_os2_one(vkb,_SY520,(_SY52+',int FA=0,bool EVF=false,bool V32=false,int VKB_OPT=1>'),"verifykb kernel template",);old_vkb_w0=(_SY289+'    int w=0;\n'+_SB492+_SX269+_SB166+_SY22+_SY249+_SY22+_SB73+(_SY191+'sb;unsp[lane]=nsp;'));new_vkb_w0=('  float ks_pre=0.f, vs_pre=0.f;\n  if constexpr (VKB_OPT >= 4) {\n    '+_SX97+'" : "=f"(ks_pre) : "l"(p.ks) : "memory");\n    '+_SX97+"""" : "=f"(vs_pre) : "l"(p.vs) : "memory");
  }
  if constexpr (VKB_OPT >= 1) {
    if(tid>=128) {
      const int i=tid-128,hsl=i>>7,h2=(i>>6)&1,q=i&63;
      *"""+_SP2+'sm+RAW_BYTES+hsl*32768+h2*9216+8192+q*16)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);\n    }\n  }\n'+_SY289+'    int sq=0,w=0;\n    if(lane<units){sq=p.seq[lane/pairs];w=(sq+127)/128+1;}\n'+_SX269+_SB166+_SY22+_SY249+_SY22+_SB73+(_SY191+'(VKB_OPT>=1)?sq:sb;unsp[lane]=nsp;'));vkb=_os2_one(vkb,old_vkb_w0,new_vkb_w0,"verifykb warp0 seq cache, ks/vs hoist, and early 0x38383838 init");vkb=_os2_one(vkb,(_SB278+'  const float ks=*p.ks, vs=*p.vs;'),(_SB278+'  const float ks=(VKB_OPT>=4)?ks_pre:*p.ks, vs=(VKB_OPT>=4)?vs_pre:*p.vs;'),"verifykb ks/vs use pre",);vkb=_os2_one(vkb,_SY508,"UInfo x; x.u=sg.x; x.b=sg.x/pairs; x.pair=sg.x%pairs; x.seq=(VKB_OPT>=1)?usb[x.b]:p.seq[x.b]; x.ntl=(x.seq+127)/128;","verifykb uinfo smem seq",);old_vkb_qprep=_SX276+_SY452+'    }\n'+_SP273;new_vkb_qprep=_SX276+_SY452+'    }\n    if(VKB_OPT<2 || p.theta || barid!=11) {\n  '+_SP273+'\n    }';vkb=_os2_one(vkb,old_vkb_qprep,new_vkb_qprep,"verifykb qprep skip bar11 when !theta");old_vkb_qprep_kv='    if(x.e==x.ntl+1 && '+_SX211+'me>>2,c=me&3,j=r>>1,hp=r&1;';new_vkb_qprep_kv='    const int kv_me = (VKB_OPT>=4 && nt==384) ? (me-320) : me;\n    if(x.e==x.ntl+1 && kv_me>=0 && kv_'+_SX211+'kv_me>>2,c=me&3,j=r>>1,hp=r&1;';vkb=_os2_one(vkb,old_vkb_qprep_kv,new_vkb_qprep_kv,"verifykb qprep warp-balance new-kv");vkb=_os2_one(vkb,('for(int i=tid-128;i<HS*2*64;i+=128){const int hsl=i>>7,h2=(i>>6)&1,q=i&63;\n      *'+_SP2+_SY261),('if constexpr (VKB_OPT < 1) {\n'+_SB464+'      *'+_SP2+_SY261+'\n    }'),"verifykb skip post-qprep 0x38383838 init",);old_vkb_merge=_SB452+_SY22+_SP250+_SY22+_SB73+'const int sbv=sinc-nsp_;\n'+_SB259+'}\nconst int b=u/pairs,pair=u%pairs;\n'+_SB294+'const __nv_bfloat162 gt=*'+_SY21+_SY150+'const float vs=*p.vs;';vkb=_os2_one(vkb,('template<bool REUSE_META>\n'+_SB285),('template<bool REUSE_META, bool EARLY_GATE = false>\n'+_SB285),"verifykb merge template",);new_vkb_merge="""  const int pairs=(EARLY_GATE && p.hkv==2)?1:(p.hkv/2),units=p.units;
  const int it=blockIdx.x*8+warp;
  if(it>=units*128)return;
  const int u=it>>7,r=it&127;
  const int b=(EARLY_GATE && p.hkv==2)?u:(u/pairs),pair=(EARLY_GATE && p.hkv==2)?0:(u%pairs);
  """+_SP316+'  const int64_t tok=int64_t(b)*8+j;\n  __nv_bfloat162 gt;\n  float vs;\n  if constexpr(EARLY_GATE) {\n    gt=*'+_SY21+_SY150+"""    vs=*p.vs;
  }
  int sb=0,nsp=0;
  if constexpr(!REUSE_META) {
  int w=0;
  if(lane<units)w=(p.seq[(EARLY_GATE && p.hkv==2)?lane:(lane/pairs)]+127)/128+1;
  const int wv=(lane<units && w>0)?w+KB_BWU:0;
  int incl=wv;
#pragma unroll
  """+_SY22+_SP250+_SY22+_SB73+'const int sbv=sinc-nsp_;\n'+_SB259+'}\n  if constexpr(!EARLY_GATE) {\n    gt=*'+_SY21+_SY150+'    vs=*p.vs;\n  }';vkb=_os2_one(vkb,old_vkb_merge,new_vkb_merge,"verifykb merge div elim and early gate load");old_vkb_cfg=(('    '+_SB2+_SP20+',1,true,false>,')+_SY1+_SX8+_SX513+_SY1+_SP47);new_vkb_cfg=(('    '+_SB2+_SP20+',1,true,false,0>,')+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,true,0>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,false,1>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,true,1>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,false,2>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,true,2>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,false,3>,'+_SY1+_SX8+'    '+_SB2+_SP20+',1,true,true,3>,'+_SY1+_SP47);vkb=_os2_one(vkb,old_vkb_cfg,new_vkb_cfg,"verifykb cfg attributes");old_vkb_entry=_SY446;new_vkb_entry=(('const int vkbo = std::getenv("OS2_M7_VKB") ? '+_SP22+'2_M7_VKB")) : ((!std::getenv("OS2_M6_VKB") || '+_SP22+'2_M6_VKB"))) ? 1 : 0);\n  if(page==1 && hkv==2 && hq==16)entry=(!std::getenv("VKB_EVF") || std::atoi(std::getenv("VKB_EVF")))?(seq.numel()<=16?(vkbo>=3?reinterpret_cast<void*>'+_SX38+',false,3>):(vkbo==2?reinterpret_cast<void*>'+_SX38+',false,2>):(vkbo==1?reinterpret_cast<void*>'+_SX38+',false,1>):reinterpret_cast<void*>'+_SX38+',false,0>)))):(vkbo>=3?reinterpret_cast<void*>'+_SX38+',true,3>):(vkbo==2?reinterpret_cast<void*>'+_SX38+',true,2>):(vkbo==1?reinterpret_cast<void*>'+_SX38+',true,1>):reinterpret_cast<void*>'+_SX38+',true,0>))))):reinterpret_cast<void*>('+_SP20+',1,false,false,0>);'));vkb=_os2_one(vkb,old_vkb_entry,new_vkb_entry,"verifykb entry dispatch");vkb=_os2_one(vkb,_SX510,('else if(vkbo && seq.numel()<=16) '+_SX9+'fg,verifykb_m218::merge<false,true>,p,sm_count,vmg));\n    else '+_SX9+'fg,verifykb_m218::merge<false,false>,p,sm_count,vmg));'),"verifykb merge launch dispatch",);src=src[:vkb_start]+vkb+src[vkb_end:];return src
def _os2_patch_pm_m7(pm:str)->str:
 pm=_os2_one(pm,((_SB192+'>\n')+_SY0+'segment('),((_SB192+',int COND_MODE=0,int PREWAIT_MODE=0>\n')+_SY0+'segment('),"pm segment template",);old_pm_wait='    commit();\n    '+_SX6+'\n    '+_SB3+_SB455+_SY93+_SP151+'    commit();';new_pm_wait=('    if constexpr (PREWAIT_MODE >= 1) {\n      if(end>length && t==16)'+_SY93+_SP151+'      commit();\n      if(initial) {\n        '+_SX6+'\n        '+_SB3+'" ::: "memory");\n      }\n'+_SY488+_SB462+'      commit();\n    } else {\n      commit();\n      '+_SX6+'\n      '+_SB3+'" ::: "memory");\n'+_SY488+_SB462+'      if(t<8) copy16(smaddr(s.invfreq+t*4),a.freq+t*4);\n      if(t==8) copy4(s.scales,a.ks);\n      if(t==9) copy4(s.scales+1,a.vs);\n      if(t==16)'+_SY93+_SP151+'      commit();\n    }');pm=_os2_one(pm,old_pm_wait,new_pm_wait,"pm segment prewait");old_pm_smx=_SB290+_SB258+_SX201+_SY296+_SY229+'      }';new_pm_smx=(_SB290+_SB258+"""      if constexpr (COND_MODE >= 1) {
        constexpr float SLACK = (COND_MODE >= 2) ? 4.0f : 0.0f;
        const unsigned changed = __ballot_sync(0xffffffff, mx > maximum + SLACK);
        if (changed) {
          mx = max4(mx);
          if (mx > maximum + SLACK) {
            if (maximum != -INFINITY) {
              const float alpha = exp2fast(maximum - mx);
              den *= alpha;
"""+_SY2+_SP28+'n<8;++n) { acc[n][0] *= alpha; acc[n][1] *= alpha; }\n            }\n            maximum = mx;\n'+_SB75+'        if (maximum != -INFINITY) {\n          const float off = maximum - SLACK;\n          float ls = 0.f;\n#pragma unroll\n'+_SP28+_SX102+'++e) { scores[n][e] = exp2fast(scores[n][e] - off); ls += scores[n][e]; }\n          den += ls;\n'+_SY2+_SB344+' vh[8]; v_frag(vt, half*32+k*16, hk, group, sub, vl, vh);\n            unsigned pa = halfpair(scores[2*k][0], scores[2*k][1]), pb = halfpair(scores[2*k+1][0], scores[2*k+1][1]);\n#pragma unroll\n  '+_SP28+'n<8;++n) mma(acc[n], pa, 0, pb, 0, vl[n], vh[n]);\n'+_SB75+'      } else {\n  '+_SX201+'        if(mx!=-INFINITY) {\n          float alpha=exp2fast(maximum-mx),ls=0;maximum=mx;\n#pragma unroll\n'+_SP28+_SX102+'++e) {scores[n][e]=exp2fast(scores[n][e]-mx);ls+=scores[n][e];}\n          den=den*alpha+ls;\n#pragma unroll\n'+_SP28+'n<8;++n) {acc[n][0]*=alpha;acc[n][1]*=alpha;}\n'+_SY2+_SB344+'vh[8];v_frag(vt,half*32+k*16,hk,group,sub,vl,vh);\n            unsigned pa=halfpair(scores[2*k][0],scores[2*k][1]),pb=halfpair(scores[2*k+1][0],scores[2*k+1][1]);\n#pragma unroll\n  '+_SP28+'n<8;++n) mma(acc[n],pa,0,pb,0,vl[n],vh[n]);\n'+_SB75+'      }');pm=_os2_one(pm,old_pm_smx,new_pm_smx,"pm segment softmax");pm=_os2_one(pm,_SY274,('constexpr float OFF_SHIFT = (COND_MODE >= 2) ? 4.0f : 0.0f;\n      float factor'+_SY203+'fminf(maximum,126.f)-OFF_SHIFT);'),"pm factor shift",);pm=_os2_one(pm,(_SY513+_SB269+_SP257+'  int t=threadIdx.x;\n  if(t==32) {'),('template<int COND_MODE=0, int PREWAIT_MODE=0>\n'+_SY513+_SB269+_SP257+"""  int t=threadIdx.x;
  if constexpr (PREWAIT_MODE >= 1) {
    if(t==33) s.scales[0] = __ldg(a.ks);
    if(t==34) s.scales[1] = __ldg(a.vs);
  }
  if(t==32) {"""),"flat_evict template and scales init",);old_flat_calls='  if(t>=NT) {\n    '+_SX10+'56;");\n'+_SP68+'      segment<true,true'+_SB109+'__ldg(a.lens+b),k==0);\n    }\n  } else {\n    '+_SB14+'200;");\n'+_SP68+_SB461+'    }\n  }';new_flat_calls=('  if(t>=NT) {\n    '+_SX10+'56;");\n'+_SP68+_SX453+'      segment<true,true,COND_MODE,PREWAIT_MODE'+_SB109+'seq_b,k==0);\n    }\n  } else {\n    '+_SB14+'200;");\n'+_SP68+_SX453+('      segment<false,false,COND_MODE,PREWAIT_MODE'+_SB109+'seq_b,k==0);\n    }\n  }'));pm=_os2_one(pm,old_flat_calls,new_flat_calls,"flat_evict segment calls");old_pm_entry=_SP307;new_pm_entry=(('const int cdm_raw = std::getenv("OS2_COND_RESCALE") ? '+_SP22+'2_COND_RESCALE")) : 2;\n  const int pw'+_SX129+'PM") ? '+_SP22+"""2_M7_PM")) : 0;
  const int cdm = (a.batch <= 16 || pwm >= 2) ? cdm_raw : 0;
  auto entry = !pm_evict_mode ? pm_att::flat_main :
    (cdm == 0 && pwm == 0) ? pm_att::flat_evict<0, 0> :
    (cdm == 0 && pwm >= 1) ? pm_att::flat_evict<0, 1> :
    (cdm >= 1 && pwm == 0) ? pm_att::flat_evict<2, 0> :
"""+_SB120+'  pm_att::flat_evict<2, 1>;'));pm=_os2_one(pm,old_pm_entry,new_pm_entry,"pm_run dispatch");return pm
_os2_m7_parent_srcs=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_os2_m7_parent_srcs(srcs));out["attention.cu"]=_os2_patch_at_m7(out["attention.cu"]);out["attention_cx.cu"]=_os2_patch_cx_m7(out["attention_cx.cu"]);return out
_PM_CUDA_S35=_pm_fp8_patch(_PM_CUDA_NATIVE,1,0)
_PM_CUDA=_os2_patch_pm_m7(_PM_CUDA_S35)
if os.environ.get("NG157_GAP800","1")=="1" and not S35_ALL_OFF:
 _fe_idx=_PM_CUDA.index("void flat_evict");_fe_head,_fe_tail=_PM_CUDA[:_fe_idx],_PM_CUDA[_fe_idx:];assert _fe_tail.count("400")==4,_fe_tail.count("400");_fe_tail=_fe_tail.replace((_SB334),"  constexpr int GAP=(COND_MODE>=1)?800:400;\n  int64_t total=int64_t(s.prefix[a.batch])+(a.batch-1)*GAP;",1,).replace("400*mid","GAP*mid").replace("400*l","GAP*l");assert _fe_tail.count("400")==2;_PM_CUDA=_fe_head+_fe_tail
_OS2_PM_EXT_SINGLE=None
def _pm_build():
 global _PM_EXT,_OS2_PM_EXT_SINGLE
 if _OS2_PM_EXT_SINGLE is None:
  load_inline=_s43b_fast_inline;src=_PM_CUDA;flags=["-O3",_SP37,_SX103,"-Xptxas=-v"];name="pm_layer_"+hashlib.sha256((_PM_CPP+src+str(flags)).encode()).hexdigest()[:10];ext=load_inline(name=name,cpp_sources=_PM_CPP,cuda_sources=src,functions=["pm_run","pm_resources","pm_set"],extra_cuda_cflags=flags,);_OS2_PM_EXT_SINGLE=_PmEvictModule(ext)
 _PM_EXT=_OS2_PM_EXT_SINGLE;return _PM_EXT
_OS2_M7_VKB_USER=os.environ.get("OS2_M7_VKB","auto")
for _ek,_ev in(("OS2_SPEC_PT","1"),("OS2_COND_RESCALE","2"),("OS2_M7_SN","1"),("OS2_M7_PM","1"),("OS2_M7_AR","2"),("OS2_M7_VS","0"),("OS2_M7_AB","2")):
 os.environ.setdefault(_ek,_ev)
_os2_m7_kernel_parent=kernel_fn
def kernel_fn(data,state):
 if _OS2_M7_VKB_USER=="auto":
  os.environ["OS2_M7_VKB"]="1" if int(data["config"]["batch"])<=16 else "3"
 return _os2_m7_kernel_parent(data,state)
S36_ALL_OFF=bool(int(os.environ.get("S36_ALL_OFF","0"))or S35_ALL_OFF)
S37_ALL_OFF=bool(int(os.environ.get("S37_ALL_OFF","0"))or S36_ALL_OFF)
M5_STRIP_ROUNDTRIPS=int(os.environ.get("M5_STRIP_ROUNDTRIPS","1"))
M5_ROUTER_ROUND_KEEP=int(os.environ.get("M5_ROUTER_ROUND_KEEP","0"))
M5_GRID_CONST=int(os.environ.get("M5_GRID_CONST","1"))
M5_DLBND_MODE=int(os.environ.get("M5_DLBND_MODE","1"))
M5_D146_B2_T128=int(os.environ.get("M5_D146_B2_T128","0"))
M5_ATTN_Q_STRIP=int(os.environ.get("M5_ATTN_Q_STRIP","1"))
OS3_V07_QKV128_PDL=int(os.environ.get("OS3_V07_QKV128_PDL","1"))
NG103_LITERAL=int(os.environ.get("NG103_LITERAL","1"))
NG150_ON=int(os.environ.get("NG150_ON","1"))
_v07_qkv128_pdl_active=False
def _m5_must_replace(s:str,old:str,new:str,count:int,label:str)->str:
 actual=s.count(old)
 if actual!=count:
  raise RuntimeError(f"S37/M5 patch mismatch for {label}: expected {count}, got {actual}")
 return s.replace(old,new)
if not S37_ALL_OFF and M5_STRIP_ROUNDTRIPS:
 MG157_CUDA_SRC=_m5_must_replace(MG157_CUDA_SRC,_SY97,('if constexpr (kHasRouter) '+_SY97)if M5_ROUTER_ROUND_KEEP else "",1,"mg157 normed round_bf16 strip",)
def _m5_patch_dl_glue(dl:str,label:str)->str:
 if M5_STRIP_ROUNDTRIPS and not M5_ROUTER_ROUND_KEEP:
  dl=_m5_must_replace(dl,(_SY6+'rbf(float v) { return '+_SX2+'v)); }'),(_SY6+'rbf(float v) { return v; }'),1,f"{label}:dlbnd_rbf",)
  if(_SY101+_SX2+'v[i]));')in dl:
   n_rp=dl.count(_SY101+_SX2+'v[i]));');dl=_m5_must_replace(dl,(_SY101+_SX2+'v[i]));'),"/* m5_strip */",n_rp,f"{label}:ddrouteparallel_nobf16",);dl=_m5_must_replace(dl,_SY281,_SP449,n_rp,f"{label}:ddrouteparallel_sigmoid",);dl=_m5_must_replace(dl,(_SP0+_SP269),(_SY463+_SP0+_SP477),n_rp,f"{label}:ddrouteparallel_rcp_sum",)
 old_pdm_hdr=((_SB261+_SY275+_SP471));new_pdm_hdr=(('constexpr bool pdm_entry = STREAM_EARLY && (PDM_XM >= 2) && C == 8;\nconstexpr bool pdm_opt = STREAM_EARLY && (PDM_XM >= 3) && C == 8;\nconstexpr int XM = (PDM_XM == 2 || PDM_XM == 3) ? 1 : (PDM_XM == 4 ? 2 : PDM_XM);\n'+_SP471));dl=_m5_must_replace(dl,old_pdm_hdr,new_pdm_hdr,1,f"{label}:pdm_hdr");old_wait_blk=((_SY264+'dlglue::pdl_wait();\n'+_SB474+_SB251+('if (!'+_SB117)));new_wait_blk=(('if constexpr (pdm_opt && STREAM_EARLY) {\nif (p.gate_cw) {'+_SB11+"""s[i] *= al[i];
}
}
if constexpr (pdm_opt) {
if (p.pf_zero != nullptr) {
const int gtid = (int)blockIdx.x * NT + tid;
const int gstride = (int)gridDim.x * NT;
for (int z = gtid; z < p.pf_nzero; z += gstride) p.pf_zero[z] = 0.f;
}
}
"""+_SY264+'dlglue::pdl_wait();\n'+_SB474+'if constexpr (!pdm_opt) {\n'+_SB251+('}\nif (!'+_SB117)));dl=_m5_must_replace(dl,old_wait_blk,new_wait_blk,1,f"{label}:wait_blk");dl=_m5_must_replace(dl,_SX512,"const float a = ((!(pdm_opt && STREAM_EARLY)) && p.gate_cw) ? al[i] * s[i] : s[i];",1,f"{label}:xm2_a_al",);dl=_m5_must_replace(dl,"ns[i] = p.gate_cw ? al[i] * s[i] + be[i] * nb : s[i] + nb;","ns[i] = p.gate_cw ? (((pdm_opt && STREAM_EARLY) ? s[i] : al[i] * s[i]) + be[i] * nb) : s[i] + nb;",3,f"{label}:post_s_al",);old_bx_go=_SY151+_SY100+' } while (0)';new_bx_go=_SY151+_SX324+_SY100+' } while (0)';dl=_m5_must_replace(dl,old_bx_go,new_bx_go,1,f"{label}:bx_go");return dl
if not S37_ALL_OFF and PDL_D32_CODE:
 _m5_bf,_m5_cpp,_m5_s9,_m5_dl=_H17C_FOLD_SOURCES;_m5_dl=_m5_patch_dl_glue(_m5_dl,"fold_dl_glue");_H17C_FOLD_SOURCES=(_m5_bf,_m5_cpp,_m5_s9,_m5_dl)
_m5_s9_source_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_m5_s9_source_parent(src)
 if S37_ALL_OFF:
  return full
 if M5_STRIP_ROUNDTRIPS:
  old_wr_y='const float y00 = '+_SB1+'d00) * f0, y01 = '+_SB1+'d01) * f0, y10 = '+_SB1+'d10) * f1, y11 = '+_SB1+'d11) * f1;';new_wr_y=_SX146
  if old_wr_y in full:
   full=_m5_must_replace(full,old_wr_y,new_wr_y,3,"s9lq:wr_bf16_y_strip")
 if M5_GRID_CONST:
  n_tf=full.count(_SY73)
  if n_tf:
   full=_m5_must_replace(full,_SY73,_SY521,n_tf,"s9lq:tiny_finalize_grid_const",)
 return full
_m5_hx_final_parent=_hx_final
def _hx_final(src):
 out=_m5_hx_final_parent(src)
 if S37_ALL_OFF or "namespace q9me {" not in out:
  return out
 if M5_GRID_CONST:
  n_tf=out.count(_SY73)
  if n_tf:
   out=_m5_must_replace(out,_SY73,_SY521,n_tf,"q9me:tiny_finalize_grid_const",)
 return out
def _os3_m4_patch_qkv128(src:str)->str:
 old_copy=_SY0+_SX507+_SB247+'[%1,{%2,%3}],[%4];"\n'+_SY487+'}';new_copy=old_copy+('\n'+_SY0+('copy_evf(uint32_t d,const CUtensorMap* map,int k,int row,uint32_t bar) {\n'+_SP29+'.tensor.2d.shared::cluster.global.tile'+_SX105+'[%1,{%2,%3}],[%4],%5;"\n::"r"(d),"l"(map),"r"(k),"r"(row),"r"(bar),"l"(0x12F0000000000000ULL):"memory");\n}'));src=_s33_once(src,old_copy,new_copy,"os3_m4_q128_copy");old_tpl=_SB155+_SY262+_SB8+_SX6+' '+_SB3+'" ::: "memory");';new_tpl=_SB513+_SY262+_SB8+'if constexpr(!PREWAIT){'+_SX6+' '+_SB3+'" ::: "memory");}';src=_s33_once(src,old_tpl,new_tpl,"os3_m4_q128_tpl");old_mbar=_SY280+_SP17+'":::"memory");\n}';new_mbar=_SY280+_SP17+"""":::"memory");
if constexpr(PREWAIT){
expect(full,Q::SLOT);
if constexpr(EVF)copy_evf(sb+Q::A,&bmap,k0*KT,tn*BN,full);else copy(sb+Q::A,&bmap,k0*KT,tn*BN,full);
copy(sb,&amap,k0*KT,tm*BM,full);
expect(full+8,Q::SLOT);
if constexpr(EVF)copy_evf(sb+Q::SLOT+Q::A,&bmap,(k0+1)*KT,tn*BN,full+8);else copy(sb+Q::SLOT+Q::A,&bmap,(k0+1)*KT,tn*BN,full+8);
"""+_SB3+'" ::: "memory");\n}\n}';src=_s33_once(src,old_mbar,new_mbar,"os3_m4_q128_mbar");old_prod='if(tid==256){\n'+_SX136+_SP262+_SP157+'}';new_prod='if(tid==256){\nif constexpr(PREWAIT){\n'+_SX6+"""
for(unsigned it=1;it<unsigned(steps);it++){
unsigned slot=it%ST;
if(it>=ST)wait(empty+slot*8,((it/ST)-1)&1);
uint32_t dst=sb+slot*Q::SLOT,bar=full+slot*8;
if(it>=2){
expect(bar,Q::SLOT);
"""+_SB477+'else '+_SP157+'}\ncopy(dst,&amap,(k0+it)*KT,tm*BM,bar);\n}\n}else{\n'+_SX136+_SP262+_SB477+'else '+_SP157+'}\n}';src=_s33_once(src,old_prod,new_prod,"os3_m4_q128_prod");old_map=_SX320+_SX267+'if(!encode){'+_SY91+_SB249+_SP450+_SY257+'}';new_map='inline CUtensorMap map(torch::Tensor x,int rows,bool promote=true){\n'+_SX267+'if(!encode){'+_SY91+_SB249+'CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,promote?'+_SY51+'L2_128B:'+_SY51+'NONE,'+_SY287+_SY257+'}';src=_s33_once(src,old_map,new_map,"os3_m4_q128_map");old_launch=(_SB155+_SX249+_SB504+_SY1+_SY165+_SY256+_SP278+_SY4+_SP290+_SP45+_SB256+'attrs[1].id='+_SP6+'attrs[1'+_SP8+'=1;\n'+_SP277+_SX31+'ernel<BN,S,ST,MODE,STAMP>,amap,bmap,p));\n}\n}\n'+_SY485+_SX457);new_launch=(_SB513+_SX249+'auto amap=map(x,BM,true),bmap=map(w,BN,!EVF);\nauto fn=kernel<BN,S,ST,MODE,STAMP,EVF,PREWAIT>;\n'+_SP69+_SY1+_SY165+_SY256+_SP278+_SY4+_SP290+_SP45+_SB256+'attrs[1].id='+_SP6+'attrs[1'+_SP8+'=1;\n'+_SP277+(_SX9+"""fg,fn,amap,bmap,p));
}
}
static int os3_q128_evf = 0;
static int os3_q128_pdl = 0;
void dl_q128_set_pdl(int64_t on){if(on>=256){os3_q128_evf=(int)((on>>8)&1);os3_q128_pdl=(int)((on>>9)&1);}else dl_q128_pdl=(int)on;}
void qkv128_run("""+_SB80+'w,torch::Tensor y,int64_t config){\nif(config==8){\nif(os3_q128_evf&&os3_q128_pdl)'+_SX117+'true,tru'+_SP112+'if(os3_q128_evf)'+_SX117+'true,fals'+_SP112+'if(os3_q128_pdl)'+_SX117+'false,tru'+_SP112+_SX117+'false,false>(x,w,y,nullptr,dl_q128_pdl);\n}else if(config==0)q128t::launch<80,4,8,0,fals'+_SP112+'TORCH_CHECK(false,"qkv128_run: bad config");\n}'));src=_s33_once(src,old_launch,new_launch,"os3_m4_q128_launch");return src
_m8_comp_c1_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_m8_comp_c1_parent(srcs))
 if S37_ALL_OFF:
  return out
 out["dl_glue.cu"]=_m5_patch_dl_glue(out["dl_glue.cu"],"v51_dl_glue");out["bg_qkv128.cu"]=_os3_m4_patch_qkv128(out["bg_qkv128.cu"])
 if M5_STRIP_ROUNDTRIPS and not M5_ROUTER_ROUND_KEEP:
  if _SY97 in out["mg157_boundary.cu"]:
   out["mg157_boundary.cu"]=_m5_must_replace(out["mg157_boundary.cu"],_SY97,"",1,"c1_mg157_normed_strip",)
 if M5_GRID_CONST:
  t20=out["moe_tiny_s20.cu"]
  for fn in("tiny_phase_single","tiny_phase16","tiny_phase8","tiny_phase8_three","tiny_phase8_joined","tiny_phase8_joined_e","tiny_one1","tiny_finalize","tiny_finalize_single_early","tiny_finalize_scheduled",):
   t20=_m5_must_replace(t20,f"{fn}(Args args)",f"{fn}(const __grid_constant__ Args args)",1,f"t20e:{fn}_grid_const",)
  out["moe_tiny_s20.cu"]=t20;at=out["attention.cu"];at=_m5_must_replace(at,"void merge(Params p)",('void merge'+_SX7+'Params p)'),1,"atrs_m218:merge_grid_const",)
  if "void merge_s128(Params p)" in at:
   at=_m5_must_replace(at,"void merge_s128(Params p)",('void merge_s128'+_SX7+'Params p)'),1,"atrs_m218:merge_s128_grid_const",)
  out["attention.cu"]=at
 if M5_ATTN_Q_STRIP:
  at=out["attention.cu"];at=_m5_must_replace(at,('for (int i = 0; i < 16; ++i) x[i]'+_SB4+'x[i])) * (p.sm_scale * LOG2E * kscale);'),"for (int i = 0; i < 16; ++i) x[i] = x[i] * (p.sm_scale * LOG2E * kscale);",4,"attention:q_strip_x16",);at=_m5_must_replace(at,('const float q0='+_SX2+'x[2*d]));\nconst float q1='+_SX2+'x[2*d+1]));'),'const float q0=x[2*d];\nconst float q1=x[2*d+1];',4,"attention:q_strip_x2d",);at=_m5_must_replace(at,((_SB204)+_SX2+_SP314+_SX2+'y))*p.sm*LOG2E*ks);'),(_SB204+'x*(p.sm*LOG2E*ks));\nqs[w'+_SB122+'_rn(y*(p.sm*LOG2E*ks));'),2,"attention:q_strip_qs_w",);at=_m5_must_replace(at,('float a0='+_SX2+'a*cs-bb*sn)),a1='+_SX2+'a*sn+bb*cs));qq[d]=cvt_f32x2_e4m3(a0,a1);'),"float a0=a*cs-bb*sn,a1=a*sn+bb*cs;qq[d]=cvt_f32x2_e4m3(a0,a1);",1,"attention:q_strip_asres",);at=_m5_must_replace(at,((_SX192)+_SX2+_SB308+_SX2+'y))*p.sm*LOG2E*ks);'),(_SX192+'x*(p.sm*LOG2E*ks));\nqs[(w+4*qi)'+_SB122+'_rn(y*(p.sm*LOG2E*ks));'),1,"attention:q_strip_old_medium",);at=_m5_must_replace(at,('const float q0='+_SX2+'e*a.x-o*a.y));\nconst float q1='+_SX2+'e*a.y+o*a.x));'),'const float q0=e*a.x-o*a.y;\nconst float q1=e*a.y+o*a.x;',1,"attention:q_strip_snode2",);at=_m5_must_replace(at,('const float q0='+_SX2+'xv[2*d])),q1='+_SX2+'xv[2*d+1]));'),('const float q0=V32?'+_SX2+'xv[2*d])):xv[2*d],q1=V32?'+_SX2+'xv[2*d+1])):xv[2*d+1];'),1,"attention:q_strip_vkb_gated_v16f",);out["attention.cu"]=at
 if int(os.environ.get("NG151_ON","1")):
  at=out["attention.cu"];a=at.index(_SB48);b=at.index("#ifndef VMG_DEF",a);sn=at[a:b]
  for name,ty in[("ki","uint2"),("ki+p.hkv*64","uint2")]+[(x,"uint4")for x in("in","in+8","in+16","in+24")]:
   sn=_os2_one(sn,(_SX104)+ty+"*>("+name+")",('__ldc'+_SB50)+ty+"*>("+name+"))","ng151 SN load")
  at=at[:a]+sn+at[b:];a=at.index("namespace verifykb_m218 {");b=at.index("namespace atrs_m218 {",a);v=at[a:b];v=v.replace('const '+_SB25+'qkv=p.qkv;',"const __nv_bfloat16* qkv=p.qkv;")
  for name in("in","in+8","ki","ki+8","vi","vi+8"):
   v=_os2_one(v,('*'+_SX1)+name+")",('__ldcg('+_SX1)+name+"))","ng151 VKB load")
  old_gt='gt=*'+_SY21+'qkv+tok*p.stride+(p.hq+2*p.hkv)*64+h*64+2*lane);';assert v.count(old_gt)==2;v=v.replace(old_gt,(('{uint32_t bits=__ldcg('+_SX5+'32_t*>(qkv+tok*p.stride+(p.hq+2*p.hkv)*64+h*64+2*lane));gt=*')+_SY21+'&bits);}'));out["attention.cu"]=at[:a]+v+at[b:]
 if int(os.environ.get("NG154_WAIT_JIT","1")):
  old_wgh=_SP0+'g=0;g<4/GK;++g) {\n'+_SP0+_SP147+'wg_fence();\n'+_SP0+_SX149+_SB146+_SP97+'}';new_wgh=_SP0+'g=0;g<4/GK;++g) {\n'+_SB480+_SP0+_SP147+'wg_fence();\n'+_SP0+_SX149+_SB146+'wg_commit();\n}'
  for wk in("moe_s9_w.cu","moe_s9_ssq.cu"):
   out[wk]=_m5_must_replace(out[wk],old_wgh,new_wgh,1,f"{wk}:ng154_wait_jit")
 return out
def _ng150_patch(s:str,cache:bool=True)->str:
 def one(a:str,b:str):
  nonlocal s;assert s.count(a)==1,("NG150 anchor",s.count(a),a[:80]);s=s.replace(a,b,1)
 one((_SX94+'\ncoef = __ldcg(args.topk_w + tok * TOPK + k) *'),('const float fin_tw = __ldcg(args.topk_w + tok * TOPK + k);\n'+_SX94+'\ncoef = fin_tw *'),)
 if not cache:
  return s
 helper=('\n'+_SB0+'uint64_t ng150_policy() {\nuint64_t p; asm("'+_SB49+'last.b64 %0, 1.0;" : "=l"(p)); return p;\n'+_SP16+'ng150_store(__nv_bfloat16* p, __nv_bfloat16 v) {\nasm volatile("st.global.cg.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(p), "h"(__bfloat16_as_ushort(v)), "l"(ng150_policy()) '+_SB44+'4 ng150_load(const uint4* p) {\nuint4 v; '+_SY15+'cg.L2::cache_hint.'+_SP34+'4], %5;" '+_SY49+'l"(p), "l"(ng150_policy()) : "memory"); return v;\n}\n#if MOE_TMA\n'+_SY0+('ng150_tma3(uint32_t'+_SB115+'int k, int route, int kc, uint32_t bar, bool inter) {\nif (!inter) { tma_load_3d(dst, map, k, route, kc, bar); return; }\n'+_SP29+'.tensor.3d.shared::cluster.global.tile'+_SX105+' [%1, {%2, %3, %4}], [%5], %6;" :: "r"(dst), "l"(map), "r"(k), "r"(route), "r"(kc), "r"(bar), "l"(ng150_policy()'+_SB65));one(_SY0+'cp_async16',helper+('\n'+_SY0+'cp_async16'));one("if (tok < n) *row0 = v0;","if (tok < n) ng150_store(row0, v0);");one(_SP167,"if (tok + 1 < n) ng150_store(row0 + RPITCH, v1);")
 for idx,val in(("0","y00"),("8","y10"),("H","y01"),("H + 8","y11")):
  one(f"yr[{idx}] = __float2bfloat16_rn({val});",f"ng150_store(yr + {idx}, __float2bfloat16_rn({val}));")
 one(('__ldcg('+_SX1+_SY12+(_SB199)),('ng150_load('+_SX1+_SY12+(_SB199)),);one(_SB476,"ng150_tma3(dst + q * ((wsl.n+7)&~7) * 128, map, q*64, wsl.route0, id.kc+i+sub, full0+8*s, id.phase);",);one(_SB451,('if (diet_issue) { if (id.phase) tma_load_1d_hint(sbase'+_SP39+', rsrc + sub * rstep, rbytes, full0 + 8 * s, ng150_policy()); else tma_load_1d(sbase'+_SP39+', rsrc + sub * rstep, rbytes, full0 + 8 * s); }'),);return s
_m8_os4_sources_parent=_os4_sources
def _os4_sources():
 srcs,bind=_m8_os4_sources_parent()
 if S37_ALL_OFF:
  return srcs,bind
 out=dict(srcs)
 if NG103_LITERAL:
  w_src=out["wdon.cu"];start=w_src.index(_SB0+'uint64_t policy_evict_first() {');stop=w_src.index("\n}",start)+2;assert(_SB49+'first.b64')in w_src[start:stop];out["wdon.cu"]=(w_src[:start]+(_SB0+_SP478)+w_src[stop:])
 if NG150_ON:
  out["wdo1.cu"]=_ng150_patch(out["wdo1.cu"])
 if int(os.environ.get("NG154_WAIT_JIT","1")):
  old_wgh='uint4 cw=lds128_a(st+L.code);\n'+_SP0+'ig=0;ig<4;++ig) {\n'+_SP479+'\n'+_SB284+'\n'+_SP0+'g=0;g<4/GK;++g) {\n'+_SP0+_SP147+'wg_fence();\n'+_SP0+_SX149+_SB146+_SP97+'}\ncw=cw_next;\n}';new_wgh=_SP0+'ig=0;ig<4;++ig) {\n'+_SY480+_SB284+'\n'+_SP0+'g=0;g<4/GK;++g) {\n'+_SB480+_SP0+_SP147+'wg_fence();\n'+_SP0+_SX149+_SB146+'wg_commit();\n}\n}'
  for wk in("wdo1.cu","wdon.cu"):
   out[wk]=_m5_must_replace(out[wk],old_wgh,new_wgh,1,f"os4_{wk}:ng154_wait_jit")
 return out,bind
_m8_parent_boundary=_boundary
def _boundary(mod,stream:torch.Tensor,branch:torch.Tensor,want_router:bool,early:bool=False,use_own:bool=True,prefetch_gate:bool=True,pf_zero=None):
 global DL_BNDX;T=int(branch.shape[0]);d146_b2_t128=int(os.environ.get("M5_D146_B2_T128",str(M5_D146_B2_T128)));t128_on=int(os.environ.get("OS7_D146_T128",str(OS7_D146_T128)));_v16_d146_b2=(not S43_ALL_OFF)and int(os.environ.get("OS1_V16_B2_MODE",str(OS1_V16_B2_MODE)))==2
 if(not S37_ALL_OFF and((d146_b2_t128 and t128_on)or _v16_d146_b2)and T==128 and not want_router and not early and pf_zero is None and branch.dtype==torch.bfloat16 and branch.shape[1]==8192 and mod.jit_selected()and mod._pre_norm.has_weight and mod._use_residual_gate and mod._post_norm.has_weight==bool(mod._post_norm_is_input_scale)):
  mod._ensure_cached_weights(torch.bfloat16)
  if mod._cc_alpha.numel()==8192 and mod._cc_beta.numel()==8192:
   out,next_stream=torch.empty_like(branch),torch.empty((T,8192),dtype=_s43_ns_dtype(mod,T),device=branch.device);scale=bool(mod._post_norm_is_input_scale);_D146_MOD.run(branch.contiguous(),stream.contiguous(),out,next_stream,mod._cc_pre_weight,mod._cc_post_weight if scale else mod._cc_pre_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),scale,bool(_DEV.get("pdl_all",False)),);return out,next_stream,None
 dlbnd_mode=int(os.environ.get("M5_DLBND_MODE",str(M5_DLBND_MODE)))
 if not S37_ALL_OFF and dlbnd_mode in(1,2)and T==32:
  saved=DL_BNDX;DL_BNDX=3 if dlbnd_mode==1 else 4
  try:
   return _s33_boundary_parent(mod,stream,branch,want_router,True,use_own,prefetch_gate,pf_zero)
  finally:
   DL_BNDX=saved
 return _m8_parent_boundary(mod,stream,branch,want_router,early,use_own,prefetch_gate,pf_zero)
_m8_parent_kernel=kernel_fn
def kernel_fn(data,state):
 global _v07_qkv128_pdl_active,DL_MOE_MODE
 if S33_ALL_OFF or S37_ALL_OFF:
  return _m8_parent_kernel(data,state)
 cfg=data["config"];qkv_flag=int(os.environ.get("OS3_V07_QKV128_PDL",str(OS3_V07_QKV128_PDL)));_v07_qkv128_pdl_active=bool(qkv_flag)
 if _EXT is not None:
  if OS8_V1S_P4:
   _EXT.t20e_set_l2pf(0,(1<<25)if(cfg["tokens"]==8 and cfg["q_len"]==8 and cfg["window"]>0)else 0)
  q128_bits=(1<<16)|((1 if qkv_flag else 0)<<9);_EXT.dl_q128_set_pdl(q128_bits)
 try:
  return _m8_parent_kernel(data,state)
 finally:
  if _EXT is not None:
   _EXT.dl_q128_set_pdl(1<<16)
  _v07_qkv128_pdl_active=False
OS8_V1S_P4=0 if S37_ALL_OFF else int(os.environ.get("OS8_V1S_P4","1"))
_os8_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_os8_comp_parent(srcs))
 if S37_ALL_OFF or not OS8_V1S_P4:
  return out
 m=out["moe_tiny_s20.cu"]
 for a,b in[((_SY7+_SY290+_SB10+_SY278+'return r;\n}'),('template<bool H=false> '+_SY7+_SY290+'#if MOE_TMA\n'+_SX454+_SB10+'L2::cache_hint.b'+_SY121+'r) : "l"(ptr), "l"(pol)); return r; }\n#endif\n'+_SB10+_SY278+'return r;\n}'),),((_SB0+_SX289+_SB10+_SP34+'4];\\n"\n'+_SP279+'return r;\n}'),('template<bool H=false> '+_SB0+_SX289+'#if MOE_TMA\n'+_SX454+_SB10+'L2::cache_hint.'+_SP34+'4], %5;\\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol)); return r; }\n#endif\n'+_SB10+_SP34+'4];\\n" '+_SP279+'return r;\n}'),),(((_SY107+', bool FOLD = false>\n')+_SY0+_SY518+(_SX120+';')),((_SY107+', bool FOLD = false, int P8M = 0>\n')+_SY0+('tiny_phase8_body(std::conditional_t<P8M != 0, const Args&, Args> args, TinyPhase8Table* joined_tables = nullptr) {\nif constexpr (!JOINED || PH == 0 || P8M == 0) '+_SX120+';')),),((_SB484+_SX455+_SX0+_SX305+'code0[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192);\ncode1[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192 + 512);\n'+_SX494+'\n}\n}'),('constexpr bool LH = (P8M != 0);\n'+_SB484+_SX455+_SX0+_SX305+('code0[h'+_SY113+'h % 2) * 8192);\ncode1[h'+_SY113+'h % 2) * 8192 + 512);\nscales[h] = tiny_ldg1<LH>(ph + o.scale + (h % 2) * 1024 + (lane & 3) * 4);\n}\n}')),),((_SX174+_SX0+'j = h - 1; j <= h; ++j) {\n'+_SX266+_SX490+_SB481+_SY494+'\n}\n}'),(_SX174+_SX0+'j = h - 1; j <= h; ++j) {\n'+_SX266+('code0[j'+_SY113+'j % 2) * 8192);\ncode1[j'+_SY113+'j % 2) * 8192 + 512);\nscales[j] = tiny_ldg1<LH>(ph + o.scale + (j % 2) * 1024 + (lane & 3) * 4);\n}\n}')),),((_SB332+_SB180+'}'),(_SB332+_SB180+'}\ntemplate <int P8M = 1>\n'+_SB9+'256, 2) tiny_phase8_joined_p4_l2'+_SX7+'Args args) {\n'+_SY198+_SB108+', true, P8M>(args, &routes);\ntiny_phase8_body<1, true, true, false, P8M>(args, &routes);\n}'),),(((_SY328+_SB2+'tiny_phase8_joined_p4, ')+_SY1+'\n'+_SY286),((_SY328+_SB2+'tiny_phase8_joined_p4, ')+_SY1+' '+_SY137+_SB2+'tiny_phase8_joined_p4_l2<1>, '+_SY1+' '+_SY286),),(_SX173,"a.mode_hi = (int)(mode >> 32) | (int)g_l2pf_bytes;",),(_SX466,('if ((a.mode_hi & 16384) && a.xn && a.M==8) { const int v1m = (a.mode_hi >> 25) & 7; auto kp4 = (v1m == 1 && a.local_start_dev) ? tiny_phase8_joined_p4_l2<1> : tiny_phase8_joined_p4; '+_SX9+'0, kp4, a)); }'),),]:
  assert m.count(a)==1,f"OS8 missing anchor in moe_tiny_s20.cu: {a[:80]}";m=m.replace(a,b,1)
 out["moe_tiny_s20.cu"]=m;return out
_os8_prep_parent=prepare
def prepare(weights):
 state=_os8_prep_parent(weights)
 if not S37_ALL_OFF and _EXT is not None:
  v1m=1 if int(os.environ.get("OS8_V1S_P4",str(OS8_V1S_P4)))else 0;_EXT.t20e_set_l2pf(0,v1m<<25)
 return state
OS3_S9_STATIC=0 if S37_ALL_OFF else int(os.environ.get("OS3_S9_STATIC","1"))
_NG153_PACK_TERMS=((-24,34),(-20,32),(-16,514),(-12,8192),(-8,2034207),(-4,2105344),(0,3351496643),(4,1881174016),(8,874525696),(12,807415808),(24,134217728))
def _ng153_pack_codes_inplace(bank):
 for e in range(bank.shape[0]):
  dst=bank[e,:,:SM_ITEM_CODE_BYTES].view(torch.int32);src=dst.clone();dst.zero_()
  for shift,mask in _NG153_PACK_TERMS:
   signed_mask=mask if mask<0x80000000 else mask-0x100000000;term=src<<shift if shift>=0 else src>>-shift;dst.bitwise_xor_(term.bitwise_and_(signed_mask))
 return bank
_OLD_DQ8_LOP3=_SX87+_SX331+');'
_OLD_DQ8_OR=_SX87+_SY339+');'
_NEW_DQ8_XOR8=_SB328
def _os3_v16_patch_xor8(src:str,n_lop3:int,n_or:int)->str:
 assert src.count(_OLD_DQ8_LOP3)==n_lop3,(src.count(_OLD_DQ8_LOP3),n_lop3);assert src.count(_OLD_DQ8_OR)==n_or,(src.count(_OLD_DQ8_OR),n_or);return src.replace(_OLD_DQ8_LOP3,_NEW_DQ8_XOR8).replace(_OLD_DQ8_OR,_NEW_DQ8_XOR8)
def _os3_v16_patch_qs_and_xor8(src:str,is_q9:bool)->str:
 if is_q9:
  old_pf="constexpr int PART_FLOATS = CHUNK * 16;";new_pf="constexpr int PART_FLOATS = 256;";assert src.count(old_pf)==1;src=src.replace(old_pf,new_pf,1);old_pre=_SX180+'if (lane == 0) {';new_pre=_SX180+'if (smp_issue) {';assert src.count(old_pre)==1;src=src.replace(old_pre,new_pre,1);old_eb=_SB57+'if (lane == 0 && pre_n == 0) {';new_eb=_SB57+'if (smp_issue && pre_n == 0) {';assert src.count(old_eb)==1;src=src.replace(old_eb,new_eb,1);return _os3_v16_patch_xor8(src,1,2)
 else:
  start=src.index("namespace s9lq {");head,tail=src[:start],src[start:];old_eb=_SB57+'if (lane == 0) {';new_eb=_SB57+'if (smp_issue) {';assert tail.count(old_eb)==1;src=head+tail.replace(old_eb,new_eb,1);return _os3_v16_patch_xor8(src,3,6)
_os3_v16_s9_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_os3_v16_s9_parent(src)
 if S37_ALL_OFF:
  return full
 return _os3_v16_patch_qs_and_xor8(full,is_q9=False)
_os3_v16_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_os3_v16_comp_parent(srcs))
 if S37_ALL_OFF:
  return out
 out["moe_s9_q.cu"]=_os3_v16_patch_qs_and_xor8(out["moe_s9_q.cu"],is_q9=True);out["moe_s9_s.cu"]=_os3_v16_patch_xor8(out["moe_s9_s.cu"],1,2);out["moe_tiny_s20.cu"]=_os3_v16_patch_xor8(out["moe_tiny_s20.cu"],1,2);return out
_os3_v16_prep_parent=prepare
def prepare(weights):
 state=_os3_v16_prep_parent(weights)
 if not S37_ALL_OFF and state.get("sm")is not None:
  sm=state["sm"]
  if sm.get("sf6")and sm.get("bank")is not None:
   _ng153_pack_codes_inplace(sm["bank"])
  if sm.get("sf6")and sm.get("bank_w")is not None:
   _ng153_pack_codes_inplace(sm["bank_w"])
  if sm.get("tiny_sf6")and sm.get("tiny_bank")is not None:
   _ng153_pack_codes_inplace(sm["tiny_bank"])
 return state
S43_ALL_OFF=bool(int(os.environ.get("S43_ALL_OFF","0"))or S37_ALL_OFF)
OS1_FP16_RES_MODE=0 if S43_ALL_OFF else int(os.environ.get("OS1_FP16_RES_MODE","3"))
OS1_V16_B2_MODE=0 if S43_ALL_OFF else int(os.environ.get("OS1_V16_B2_MODE","2"))
OS1_WDO1_SPARSE=int(os.environ.get("OS1_WDO1_SPARSE","0"))
OS1_A13_ON=0 if S43_ALL_OFF else int(os.environ.get("OS1_A13_ON","1"))
_s43_attn_bnd=None
def _s43_ns_dtype(mod,T:int):
 if S43_ALL_OFF or mod is not _s43_attn_bnd:
  return torch.float32
 m=int(os.environ.get("OS1_FP16_RES_MODE",str(OS1_FP16_RES_MODE)))
 if(m>=3 and T>=1)or(m==2 and T>=8)or(m==1 and T>=9):
  return torch.float16
 return torch.float32
def _s43_replace(text:str,old:str,new:str,count:int,label:str)->str:
 actual=text.count(old)
 if actual!=count:
  raise RuntimeError(f"S43 patch mismatch for {label}: expected {count}, got {actual}")
 return text.replace(old,new)
def _s43_span(src:str,start_marker:str,end_marker:str,new_text:str,label:str)->str:
 if src.count(start_marker)!=1:
  raise RuntimeError(f"S43 span start mismatch for {label}: {src.count(start_marker)}")
 i0=src.index(start_marker);i1=src.find(end_marker,i0+len(start_marker))
 if i1<0:
  raise RuntimeError(f"S43 span end missing for {label}")
 return src[:i0]+new_text+src[i1+len(end_marker):]
def _s43_patch_d146(d:str)->str:
 d=_s43_replace(d,"#include <cuda_bf16.h>",_SB26+'#include <cuda_fp16.h>',1,"d146:fp16_hdr");old_cg4=_SY15+_SP131+_SP188+'p):"memory");return v;}';new_cg4=old_cg4+('\n'+_SB0+'float4 cg4h(const __half* p){uint2 u;\n'+_SY15+'cg.v2.u32 {%0,%1}, [%2];":"=r"(u.x),"=r"(u.y):"l"(p):"memory");\nconst float2 f0'+_SP15+'u.x)),f1'+_SP15+'u.y));\nreturn make_float4(f0.x,f0.y,f1.x,f1.y);'+_SP16+'st4h(__half* p,const float4& v){\n__half2 h0=__floats2half2_rn(v.x,v.y),h1=__floats2half2_rn(v.z,v.w);\n'+_SP51+'p)=make_uint2(*'+_SX20+'&h0),*'+_SX20+'&h1));'+(_SP16+'st4h_hot(__half* p,const float4& v){\n__half2 h0=__floats2half2_rn(v.x,v.y),h1=__floats2half2_rn(v.z,v.w);\nng81_hot_store(reinterpret_cast<__nv_bfloat16*>(p),make_uint2(*'+_SX20+'&h0),*'+_SX20+'&h1)));}' if(not S43_ALL_OFF and S51_A129_T02_ONLY)else '}'));d=_s43_replace(d,old_cg4,new_cg4,1,"d146:cg4h");d=_s43_replace(d,(_SX52+'>\n'+_SP5+'Threads,2) void row'+_SX182),(_SX52+',int IOH=0>\n'+_SP5+'Threads,2) void row'+_SB336),1,"d146:row_sig",);d=_s43_replace(d,(_SX52+'>\n'+_SP5+'Threads,2) void row_prewait'+_SX182),(_SX52+',int IOH=0>\n'+_SP5+'Threads,2) void row_prewait'+_SB336),1,"d146:row_pw_sig",);d=_s43_replace(d,_SP184,"BF4 pre_values[Packs];",1,"d146:row_bv");d=_s43_replace(d,_SP330,"BF4 pre_values[Packs],post_values[Packs];",1,"d146:row_pw_bv");d=_s43_replace(d,"const float4 s=cg4(residual+base+col);",('const float4 s=(IOH==2)?cg4h(static_cast<const __half*>(residual)+base+col):cg4('+_SB84+'residual)+base+col);'),2,"d146:load_s",);old_scale='for(int i=0;i<4;++i){\nfloat x='+_SB1+_SP207+'{x=rnd(x*'+_SB1+'w.b[i]));value.b[i]='+_SB5+'x);}\n'+_SB181+'}\nbranch_values[p]=value;';new_scale='for(int i=0;i<4;++i){\nfloat x='+_SB1+_SP207+'x*='+_SB1+'w.b[i]);\ngate[p][i]*=x;\n'+_SB181+'}';d=_s43_replace(d,old_scale,new_scale,2,"d146:ruling2_scale");old_upd=_SX74+_SP343+_SY9+'&out);\n'+_SP0+'i=0;i<4;++i){\nconst float x=rnd('+_SB1+'value.b[i])*post_rstd);\n'+_SP334+_SY183+_SX179+'}\n*'+_SX14+'updated+base+col)=out;';new_upd=_SX74+'float4 out;\nfloat* components='+_SY9+'&out);\n'+_SP0+'i=0;i<4;++i){\nconst float next=fmaf(gate[p][i],post_rstd,prior[p][i]);\n'+_SY183+_SX179+'}\nif constexpr(IOH==1)st4h(static_cast<__half*>(updated)+base+col,out);\nelse *'+_SX14+'static_cast<float*>(updated)+base+col)=out;';d=_s43_replace(d,old_upd,new_upd,2,"d146:store_upd")
 if not S43_ALL_OFF and S51_A129_T02_ONLY:
  d=_s43_replace(d,"prior[p][0]=a.x*s.x;prior[p][1]=a.y*s.y;\nprior[p][2]=a.z*s.z;prior[p][3]=a.w*s.w;\ngate[p][0]=b.x;gate[p][1]=b.y;gate[p][2]=b.z;gate[p][3]=b.w;\nif(p==0)","prior[p][0]=a.x*s.x;prior[p][1]=a.y*s.y;\nprior[p][2]=a.z*s.z;prior[p][3]=a.w*s.w;\nasm volatile(\"\":\"+f\"(prior[p][0]),\"+f\"(prior[p][1]),\"+f\"(prior[p][2]),\"+f\"(prior[p][3])::\"memory\");\ngate[p][0]=b.x;gate[p][1]=b.y;gate[p][2]=b.z;gate[p][3]=b.w;\nif(p==0)",1,"d146:pw_reg_bar");d=_s43_replace(d,"if constexpr(IOH==1)st4h(static_cast<__half*>(updated)+base+col,out);\nelse *reinterpret_cast<float4*>(static_cast<float*>(updated)+base+col)=out;\nif(p!=0)","if constexpr(IOH==1){if(hot)st4h_hot(static_cast<__half*>(updated)+base+col,out);else st4h(static_cast<__half*>(updated)+base+col,out);}\nelse *reinterpret_cast<float4*>(static_cast<float*>(updated)+base+col)=out;\nif(p!=0)",1,"d146:store_upd_hot")
 d=_s43_replace(d,(_SY26+_SP25+'BFloat16&&stream.'+_SY5+'32);'),(_SY26+_SP25+'BFloat16&&(stream.'+_SY5+'32||stream.'+_SY5+'16)&&(next.'+_SY5+'32||next.'+_SY5+'16)&&next.is_contiguous()&&branch.sizes()==next.sizes());'),2,"d146:check",);d=_s43_replace(d,(_SY12+_SY200+'<float>(),\n'+_SX17+',next.data_ptr<float>(),'),(_SY12+_SY200+'(),\n'+_SX17+',next.data_ptr(),'),2,"d146:ptrs",);d=_s43_replace(d,(_SX326+_SX337),('const int ioh=(stream.'+_SY5+'16)?2:((next.'+_SY5+'16)?1:0);\n#define D146_R(S,P) do{if(ioh==2)run(dense146::row<S,P,2>);else if(ioh==1)run(dense146::row<S,P,1>);else run(dense146::row<S,P,0>);}while(0)\nif(scale){if(pdl)D146_R(true,true);else D146_R(true,false);}\nelse {if(pdl)D146_R(false,true);else D146_R(false,false);}\n#undef D146_R'),1,"d146:row_disp",);d=_s43_replace(d,('if(scale){if(pdl)run(dense146::row_prewait<true,true>);else run(dense146::row_prewait<true,false>);}\nelse {if(pdl)'+_SX79+'true>);else '+_SX79+'false>);}'),('const int ioh=(stream.'+_SY5+'16)?2:((next.'+_SY5+'16)?1:0);\nif(pdl&&!scale){if(ioh==2)'+_SX79+'true,2>);else if(ioh==1)'+_SX79+'true,1>);else '+_SX79+'true,0>);}\n'+('else if(pdl&&scale){if(ioh==2)run(dense146::row_prewait<true,true,2>);else if(ioh==1)run(dense146::row_prewait<true,true,1>);else run(dense146::row_prewait<true,true,0>);}\n' if(not S43_ALL_OFF and S51_A129_T02_ONLY)else 'else if(pdl&&scale&&ioh==2)run(dense146::row_prewait<true,true,2>);\n')+'else boundary146(branch,stream,out,next,pre,post,alpha,beta,post_eps,pre_eps,scale,pdl);'),1,"d146:pw_disp",);return d
def _s43_patch_dl_glue(dl:str,label:str)->str:
 dl=_s43_replace(dl,"#include <cuda_bf16.h>",_SB26+'#include <cuda_fp16.h>',1,f"{label}:fp16_hdr");dl=_s43_replace(dl,(_SX327),"const __nv_bfloat16* branch; const void* stream; __nv_bfloat16* out; void* new_stream; float* router;",1,f"{label}:P_void",);dl=_s43_replace(dl,(_SX168),"template <int C, int NT, bool STREAM_EARLY, int PDM_XM = 0, int IOH = 0>",1,f"{label}:tpl",);old_ls='auto load_stream = [&]() {\nconst float4 s0 = *'+_SX4+'p.stream + base), s1 = *'+_SX4+'p.stream + base + 4);\n'+_SP181+'};';new_ls='auto load_stream = [&]() {\nif constexpr (IOH == 2) {\nconst uint4 sh = *'+_SX1+_SB118+'.stream) + base);\nconst __half2* h2 = '+_SB183+'2*>(&sh)'+_SY10+'{ const float2 f = __half22float2(h2[i]); s[2 * i] = f.x; s[2 * i + 1] = f.y; }\n} else {\nconst float4 s0 = *'+_SX4+_SB84+'p.stream) + base), s1 = *'+_SX4+_SB84+'p.stream) + base + 4);\n'+_SP181+'}\n};';dl=_s43_replace(dl,old_ls,new_ls,2,f"{label}:load_stream");old_pf=_SB212+'\n'+_SB46+_SY329;new_pf=_SB212+' {\nif constexpr (IOH == 2) '+_SB46+'" :: "l"('+_SB118+'.stream)'+_SP331+'2) : "memory");\nelse '+_SB46+'" :: "l"('+_SB84+'p.stream)'+_SP331+'4) : "memory");\n}';dl=_s43_replace(dl,old_pf,new_pf,1,f"{label}:pf_l2");old_ns='*'+_SX14+'p.new_stream + base) = make_float4(ns[0], ns[1], ns[2], ns[3]);\n*'+_SX14+'p.new_stream'+_SP345;new_ns='if constexpr (IOH == 1) {\nuint4 nh; __half2* hh = '+_SY41+'&nh)'+_SY10+'hh[i] = __floats2half2_rn(ns[2 * i], ns[2 * i + 1]);\n*'+_SP2+'static_cast<__half*>(p.new_stream) + base) = nh;\n} else {\n*'+_SX14+'static_cast<float*>(p.new_stream) + base) = make_float4(ns[0], ns[1], ns[2], ns[3]);\n*'+_SX14+'static_cast<float*>(p.new_stream)'+_SP345+'\n}';dl=_s43_replace(dl,old_ns,new_ns,3,f"{label}:store_ns");dl=_s43_replace(dl,(_SY326),('new_stream.is_contiguous() && (stream'+_SB38+'32 || stream'+_SB38+'16) && (new_stream'+_SB38+'32 || new_stream'+_SB38+'16) && (C == 1 || C == 2 || C == 4 || C == 8));'),1,f"{label}:check",);dl=_s43_replace(dl,('p.stream = stream.data_ptr<float>();\np.out = '+_SX17+_SX197+'<float>();'),('p.stream = stream.data_ptr();\np.out = '+_SX17+_SX197+'();'),1,f"{label}:ptrs",);old_disp=_SY151+_SX324+_SY100+_SB323;new_disp='const int ioh = (stream'+_SB38+'16) ? 2 : ((new_stream'+_SB38+'16) ? 1 : 0);\n#define BX_K(CC, NN, SE, XX) do { if (ioh == 2)'+_SP201+'2>); else if (ioh == 1)'+_SP201+'1>); else'+_SP201+"""0>); } while (0)
#define BX_GO(CC, NN, SE) do { if (xm == 1) BX_K(CC, NN, SE, 1); else if (xm == 2) BX_K(CC, NN, SE, 2); else if (xm == 3) BX_K(CC, NN, SE, 3); else if (xm == 4) BX_K(CC, NN, SE, 4); else BX_K(CC, NN, SE, 0); } while (0)
if (stream_early) {
if (C == 8) BX_GO(8, 128, true); else if (C == 4) BX_GO(4, 256, true);
else if (C == 2) BX_GO(2, 512, true); else BX_K(1, 1024, true, 0);
} else {
if (C == 8) BX_GO(8, 128, false); else if (C == 4) BX_GO(4, 256, false);
else if (C == 2) BX_GO(2, 512, false); else BX_K(1, 1024, false, 0);
}
#undef BX_GO
#undef BX_K""";dl=_s43_replace(dl,old_disp,new_disp,1,f"{label}:disp");return dl
def _s43_patch_t8tail(t8:str)->str:
 t8=_s43_replace(t8,"#include <cuda_bf16.h>",_SB26+'#include <cuda_fp16.h>',1,"t8:fp16_hdr");t8=_s43_replace(t8,"int*pc;const float*s;const __nv_bfloat16*pw;","int*pc;const void*s;const __nv_bfloat16*pw;",1,"t8:P_s");t8=_s43_replace(t8,(_SP214+_SX7+'P p)'),('template<bool SH=false> '+_SP214+_SX7+'P p)'),1,"t8:tpl",);t8=_s43_replace(t8,('{const float4 a4= *'+_SX4+'p.al+c);const float4 s4=__ldcg('+_SX4+'p.s+j*HID+c));'+_SB185),('{const float4 a4= *'+_SX4+'p.al+c);float4 s4;if constexpr(SH){const uint2 sh=__ldcg('+_SX5+'2*>('+_SB118+'.s)+j*HID+c));const float2 f0'+_SP15+'sh.x)),f1'+_SP15+'sh.y));s4=make_float4(f0.x,f0.y,f1.x,f1.y);}else{s4=__ldcg('+_SX4+_SB84+'p.s)+j*HID+c));}'+_SB185),1,"t8:load_s",);t8=_s43_replace(t8,(_SP217+_SB2+'t8t::tail,'+_SY1+'t8t::SMEM));attr=true;}'),('TORCH_CHECK((s.'+_SY5+'32||s.'+_SY5+'16)&&ns.'+_SY5+'32,"t8_tail: dtype");'+_SP217+_SB2+'t8t::tail<false>,'+_SY1+'t8t::SMEM));'+_SB2+'t8t::tail<true>,'+_SY1+'t8t::SMEM));attr=true;}'),1,"t8:attr",);t8=_s43_replace(t8,_SX213+'<float>(),',_SX213+'(),',1,"t8:ptr");t8=_s43_replace(t8,(_SX9+'fg,t8t::tail,p));}int64_t t8_max_clusters(){'+_SB2+'t8t::tail,'+_SY1+'t8t::SMEM));'+_SP18+_SY145+_SX185+',&cfg));return n;}'),('if(s.'+_SY5+'16)'+_SX9+'fg,t8t::tail<true>,p));else '+_SX9+'fg,t8t::tail<false>,p));}int64_t t8_max_clusters(){'+_SB2+'t8t::tail<false>,'+_SY1+'t8t::SMEM));'+_SP18+_SY145+_SX185+'<false>,&cfg));return n;}'),1,"t8:launch",);return t8
def _s43_patch_mg157(mg:str)->str:
 mg=_s43_replace(mg,_SP80,_SX61+_SP80,1,"mg157:fp16_hdr");mg=_s43_replace(mg,_SX82+'>',_SX82+',\nbool kOutHalf = false>',1,"mg157:tpl");mg=_s43_replace(mg,"const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;",(_SY327+'const auto new_stream_h = static_cast<__half*>(params.new_stream) + base;'),1,"mg157:ns_ptr",);hoisted_wait=(_SX0+'pack = 0; pack < kPacks; ++pack) {\n'+_SX332+'#pragma unroll\n'+_SX98+'const auto stream_value = stream_values'+_SY179+_SY355+_SB325+_SB182+_SB187+_SB178+_SP179+'}\n}\n'+_SB83+'\n'+_SX59+_SB189+_SY178+_SB198+_SX0+_SY112+_SP178+_SB337+_SB210+_SY98+_SB322+_SP155);mg=_s43_span(mg,(_SB83),(_SP155),hoisted_wait,"mg157:hoist_res",);mg=_s43_replace(mg,"F32Vec new_stream_values[kFParts];",('F32Vec new_stream_values[kFParts];\nuint4 new_stream_h4; __half2* new_stream_hh = '+_SY41+'&new_stream_h4);'),1,"mg157:ns_vec",);mg=_s43_replace(mg,(_SX110),('if constexpr (kOutHalf) new_stream_hh[pair] = __floats2half2_rn(updated.x, updated.y);\nelse '+_SX110),1,"mg157:ns_pack",);mg=_s43_replace(mg,"output_values.store(out, index);",('output_values.store(out, index);\nif constexpr (kOutHalf) *'+_SP2+'new_stream_h + index * kVec) = new_stream_h4;'),1,"mg157:ns_store_h",);mg=_s43_replace(mg,(_SP332),('if constexpr (!kOutHalf) '+_SP332),1,"mg157:ns_store_f",);mg=_s43_replace(mg,(_SX177+_SY26+_SP25+'BFloat16 && stream.'+_SY5+_SB86),(_SB326+' && new_stream.is_contiguous() && router.is_contiguous(),"MG157 contiguous inputs");\n'+_SY26+_SP25+'BFloat16 && stream.'+_SY5+'32 && (new_stream.'+_SY5+'32 || new_stream.'+_SY5+'16) && router.'+_SY5+_SB86),1,"mg157:check",);mg=_s43_replace(mg,(_SX9+'fg,\n'+_SB330),('if(new_stream.'+_SY5+'16) '+_SX9+'fg,sglang::'+_SB110+_SX184+',true>,p)); else '+_SX9+'fg,sglang::'+_SB110+_SX184+',false>,p));'),1,"mg157:launch",);return mg
def _s43_patch_b2gate(b2:str)->str:
 b2=_s43_replace(b2,_SP80,_SX61+_SP80,1,"b2:fp16_hdr");b2=_s43_replace(b2,(_SX82+'>\n'+_SB9+'kNumThreads)\nb2_gate_norm'),(_SX82+',\nbool kFp16Stream = false,\nbool kSliced1024 = false>\n'+_SB9+'kNumThreads)\nb2_gate_norm'),1,"b2:tpl",);b2=_s43_replace(b2,"const auto stream = static_cast<const fp32_t*>(params.stream) + base;",(_SP328+'const auto stream_h = '+_SB118+'arams.stream) + base;'),1,"b2:stream_h",);b2_body=(_SX328+_SX59+_SP180+'if constexpr (kPostWeight) { if (active_br) mg159_post_pf[pack].load(post_weight, index); }\n'+_SY330+'if constexpr (kFp16Stream) {\nconst uint4 sh = __ldcg('+_SX1+'stream_h + index * kVec));\nconst __half2* hh = '+_SB183+'2*>(&sh);\n'+_SX0+_SY112+'const float2 f2 = __half22float2(hh[pair]);\nmg159_stream_pf[pack][pair / kFPairs][pair % kFPairs] = {f2.x, f2.y};\n}\n} else {\n'+_SX0+_SX200+'mg159_stream_pf[pack][part].load(stream, index * kFParts + part);\n}\n'+_SP161+'if constexpr (kGate) {\nif (channel_wise) {\n'+_SY331+'if (active_br) '+_SX345+"""}
}
}
F32Vec early_ns[kFParts];
#pragma unroll
"""+_SX98+'const auto stream_value = mg159_stream_pf[pack]'+_SY179+'mg159_alpha_pf[pack][part][lane];\nif (active_br) beta_value = mg159_beta_pf[pack][part][lane];\n}\n}\n'+_SB325+_SB182+'if (active_br) '+_SB187+_SB178+_SP179+'if constexpr (kSliced1024) early_ns[part][lane] = residual;\n}\nif constexpr (kSliced1024) {\nif (!active_br) {\n'+_SX0+_SX200+'early_ns[part].store(new_stream, index * kFParts + part);\n}\n}\n}\n'+_SB83+'\n'+_SX59+_SP180+'if (active_br) {\n'+_SB189+_SY178+_SB198+_SX0+_SY112+_SP178+'if constexpr (kPostNormIsInputScale) { value.x *= weight.x; value.y *= weight.y; '+_SB210+_SY98+_SB322+'}\n'+_SB79);b2=_s43_span(b2,'static_assert(kPrefetchWeights, "MG159 independent-operand staging");',(_SB79),b2_body,"b2:body",);b2_epi=(_SP326+_SX59+_SP180+_SX334+'if constexpr (kPrefetchWeights) weight_v = pre_w_pf[pack];\nelse '+_SP358+_SX98+_SY324+'fp32x2_t updated = residual;\nif (active_br) {\n'+_SP338+_SY98+'normed.x *= weight.x;\nnormed.y *= weight.y;\n}\n'+_SB324+'updated = {fmaf(beta_value.x, normed.x, residual.x), fmaf(beta_value.y, normed.y, residual.y)};\n'+_SX110+'\n}'+_SP324+'if (active_br) {\n'+_SP161+_SB331+_SP327+"""}
}
}
}
}
void b2gate_boundary_run(""");b2=_s43_span(b2,"const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);","void b2gate_boundary_run(",b2_epi,"b2:epi",);b2=_s43_replace(b2,(_SB176+_SX177+_SY26+_SP25+'BFloat16 && stream.'+_SY5+_SB86),('const bool sliced = (C & 16) != 0; C &= 15;\nconst bool sf16 = stream.'+_SY5+'16;\n'+_SB176+_SB326+' && new_stream.is_contiguous(),"MG157 contiguous inputs");\n'+_SY26+_SP25+'BFloat16 && (stream.'+_SY5+'32 || sf16) && new_stream.'+_SY5+_SB86),1,"b2:checks",);b2_launch=('auto launch=[&]<bool PDL, bool SF16, bool SL>() {\n'+_SP325+_SX9+'fg,'+_SB114+'128,8'+_SY115+',SF16,SL>,p));\nreturn;\n}\n#endif\n'+_SX330+'cfg.gridDim=dim3(p.num_rows);'+_SB58+'\n'+_SX9+'fg,'+_SB114+'256,1'+_SY115+',SF16,SL>,p));\n};\nauto disp=[&]<bool PDL>() {\nif (sf16) { if (sliced) '+_SP65+'PDL,true,true>(); else '+_SP65+'PDL,true,false>(); }\nelse { if (sliced) '+_SP65+'PDL,false,true>(); else '+_SP65+'PDL,false,false>(); }\n};\nif(pdl)disp.template operator()<true>();else disp.template operator()<false>();\nC10_CUDA_KERNEL_LAUNCH_CHECK();');b2=_s43_span(b2,"auto launch=[&]<bool PDL>() {","C10_CUDA_KERNEL_LAUNCH_CHECK();",b2_launch,"b2:launch");return b2
def _s43_patch_attention(at:str)->str:
 at=_s43_replace(at,(_SY176+_SP353+_SB193+_SY28+'":::"memory");\n'+_SB3+'":::"memory");\n#endif'),('#if __CUDA_ARCH__>=900\n'+_SB3+_SB60+_SY176+'ex2(-gate.x*1.4426950408889634f));'+_SP336+_SB193+_SY28+'":::"memory");\n#endif'),1,"attn:s128_ex2_pdl",);at=_s43_replace(at,('float2 st=*'+_SP14+'sp);\nms[i]=st.x;ls[i]=st.y;\nraw[i]=*'+_SX1+'sp+4+4*c);'),('float2 st=__ldcg('+_SP14+'sp));\nms[i]=st.x;ls[i]=st.y;\nraw[i]=__ldcg('+_SX1+'sp+4+4*c));'),1,"attn:s128_ldcg",);return at
if not S43_ALL_OFF:
 _D146_CUDA=_s43_patch_d146(_D146_CUDA)
 if PDL_D32_CODE:
  _s43_bf,_s43_cpp,_s43_s9,_s43_dl=_H17C_FOLD_SOURCES;_s43_dl=_s43_patch_dl_glue(_s43_dl,"s43_fold_dl_glue");_H17C_FOLD_SOURCES=(_s43_bf,_s43_cpp,_s43_s9,_s43_dl)
_s43_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_s43_comp_parent(srcs))
 if S43_ALL_OFF:
  return out
 out["dl_glue.cu"]=_s43_patch_dl_glue(out["dl_glue.cu"],"s43_v51_dl_glue");out["dl_t8tail.cu"]=_s43_patch_t8tail(out["dl_t8tail.cu"]);out["mg157_boundary.cu"]=_s43_patch_mg157(out["mg157_boundary.cu"]);out["attention.cu"]=_s43_patch_attention(out["attention.cu"]);return out
_A109_CUDA=r'''
#include <c10/cuda/CUDAGuard.h>
namespace a13_rsb {
using U = unsigned;
struct Args { const unsigned char* img; const U* cur; __nv_bfloat16* out; U* cnt; int w, ck, bk, sp; U bias; int pdl; };
static CUtensorMap enc_map(torch::Tensor t, uint32_t bm) {
 static sgo::EncodeFn fn = nullptr;
 if (!fn) { cudaDriverEntryPointQueryResult q; C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&fn,12000,cudaEnableDefault,&q)); }
 CUtensorMap m{}; cuuint64_t d[2]={(cuuint64_t)t.size(1),(cuuint64_t)t.size(0)}, s[1]={d[0]*2}; cuuint32_t bx[2]={64,bm}, es[2]={1,1};
 TORCH_CHECK(fn(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,t.data_ptr(),d,s,bx,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS);
 return m;
}
#define DI __device__ __forceinline__
#define AV asm volatile
#define CB "cp.async.bulk."
#define E1(x) AV("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(x))
#define E2(x) AV("createpolicy.fractional.L2::evict_last.b64 %0,1.0;" : "=l"(x))
DI void rel_cta(U a) { AV("mbarrier.arrive.relaxed.cta.shared::cta.b64 _,[%0];" :: "r"(a) : "memory"); }
DI U rmap(U a, U rk) { U r; AV("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(r) : "r"(a),"r"(rk)); return r; }
DI void wait_cl(U b) { U d; do { AV("{.reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q,[%1],0; selp.u32 %0,1,0,q;}" : "=r"(d) : "r"(b) : "memory"); } while (!d); }
DI void cp_w(U d, const void* s, U b, uint64_t p) { AV(CB "shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],12288,[%2],%3;" :: "r"(d),"l"(s),"r"(b),"l"(p) : "memory"); }
DI void cp_x(U d, const CUtensorMap* m, int c, U b, uint64_t p) { AV(CB "tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,0}],[%3],%4;" :: "r"(d),"l"(m),"r"(c),"r"(b),"l"(p) : "memory"); }
DI uint4 lds4(U a) { uint4 r; AV("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "r"(a) : "memory"); return r; }
DI U prmt(U l, U h, int s) { U r; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r) : "r"(l),"r"(h),"r"(s)); return r; }
DI U bf2(float x, float y) { U r; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(y),"f"(x)); return r; }
DI void phi(U (&h)[8], U e) {
 U x = ((e >> 8) & 15u) >> 1, d = (e & 127u) << (16 * ((e >> 8) & 1u) + 8 * ((e >> 7) & 1u));
 AV("{.reg .pred p;\nsetp.eq.u32 p,%8,0;@p xor.b32 %0,%0,%9;\nsetp.eq.u32 p,%8,1;@p xor.b32 %1,%1,%9;\nsetp.eq.u32 p,%8,2;@p xor.b32 %2,%2,%9;\nsetp.eq.u32 p,%8,3;@p xor.b32 %3,%3,%9;\nsetp.eq.u32 p,%8,4;@p xor.b32 %4,%4,%9;\nsetp.eq.u32 p,%8,5;@p xor.b32 %5,%5,%9;\nsetp.eq.u32 p,%8,6;@p xor.b32 %6,%6,%9;\nsetp.eq.u32 p,%8,7;@p xor.b32 %7,%7,%9;\n}" : "+r"(h[0]),"+r"(h[1]),"+r"(h[2]),"+r"(h[3]),"+r"(h[4]),"+r"(h[5]),"+r"(h[6]),"+r"(h[7]) : "r"(x),"r"(d));
}
#define F8(b) "+f"(d[b]),"+f"(d[b+1]),"+f"(d[b+2]),"+f"(d[b+3]),"+f"(d[b+4]),"+f"(d[b+5]),"+f"(d[b+6]),"+f"(d[b+7])
#define F64 F8(0),F8(8),F8(16),F8(24),F8(32),F8(40),F8(48),F8(56)
#define F128 F64,F8(64),F8(72),F8(80),F8(88),F8(96),F8(104),F8(112),F8(120)
template<int BM> DI void mma_rsb(float (&d)[BM/2], const U* a, uint64_t desc, int add) {
 if constexpr (BM == 128) {
  AV("{.reg .pred p;setp.ne.b32 p,%69,0;wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%68,p,1,1,0;}"
   : F64 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(add));
 } else {
  AV("{.reg .pred p;setp.ne.b32 p,%133,0;wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},{%128,%129,%130,%131},%132,p,1,1,0;}"
   : F128 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(add));
 }
}
#undef DI
#undef F8
#undef F64
#undef F128
template<int BM, bool C2, bool TUNE=false> __global__ __launch_bounds__(384, 1)
void rsb_k(const __grid_constant__ Args p, const __grid_constant__ CUtensorMap rows, const __grid_constant__ CUtensorMap dest) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 constexpr int S = TUNE ? 4 : 5, X = BM * 128, W = 12288;
 extern __shared__ __align__(1024) unsigned char mem[];
 U xr = (sgo::sa(mem) + 1023u) & ~1023u, wr = xr + S*X, rdy = wr + S*W, we = rdy + S*8, xe = we + S*8, clr = xe + S*8;
 int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 int blk = C2 ? (int)(blockIdx.x >> 1) : (int)blockIdx.x;
 int sp  = C2 ? (int)(blockIdx.x & 1u) : (int)blockIdx.y;
 int beg = sp * p.ck / p.sp, steps = (sp + 1) * p.ck / p.sp - beg;
 const size_t w0 = ((size_t)sp * p.bk + blk) * W, ws = (size_t)p.sp * p.bk * W;
 const bool wx = (p.pdl & 1) != 0;
 uint4 own = (warp < 8) ? *reinterpret_cast<const uint4*>(p.cur + (((sp * p.bk + blk) * 8 + warp) * 32 + lane) * 4) : make_uint4(~0u,~0u,~0u,~0u);
 if (tid == 256) {
  for (int s = 0; s < S; ++s) { sgo::init(rdy + 8*s, 2); sgo::init(we + 8*s, 8); sgo::init(xe + 8*s, TUNE ? 2 : 8); }
  if constexpr (C2) { sgo::init(clr, 1); sgo::expect(clr, X); }
  else AV("st.shared.u32 [%0],0;" :: "r"(clr) : "memory");
  AV("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (p.pdl & 2) AV("griddepcontrol.launch_dependents;" ::: "memory");
  uint64_t wp, xp; E1(wp); E2(xp);
  if (steps > 0) {
   sgo::expect(rdy, W); cp_w(wr, p.img + w0, rdy, wp);
   if (!wx) { sgo::expect(rdy, X); cp_x(xr, &rows, beg * 64, rdy, xp); }
  }
 }
 if (tid == 320) AV("prefetch.tensormap [%0];" :: "l"(&rows) : "memory");
 if (tid == 352) AV("prefetch.tensormap [%0];" :: "l"(&dest) : "memory");
 __syncthreads();
 if (warp >= 8) {
  AV("setmaxnreg.dec.sync.aligned.u32 40;");
  if ((warp == 8 || warp == 9) && lane == 0) {
   if (wx && warp == 9) AV("griddepcontrol.wait;" ::: "memory");
   uint64_t pol; if (warp == 8) E1(pol); else E2(pol);
   for (int s = (warp == 8 || !wx) ? 1 : 0; s < steps; ++s) {
    int sl = s % S; if (s >= S) sgo::wait((warp == 8 ? we : xe) + sl*8, ((s / S) & 1) ^ 1);
    sgo::expect(rdy + 8*sl, warp == 8 ? W : X);
    if (warp == 8) cp_w(wr + sl*W, p.img + w0 + (size_t)s * ws, rdy + 8*sl, pol);
    else cp_x(xr + sl*X, &rows, (beg + s) * 64, rdy + 8*sl, pol);
   }
  } else if (!C2 && warp >= 10) {
   int f0 = sp * BM / p.sp, f1 = (sp + 1) * BM / p.sp;
   for (int e = tid - 320; e < (f1 - f0) * 16; e += 64)
    AV("st.global.v4.u32 [%0],{0,0,0,0};" :: "l"(p.out + (size_t)(f0 + (e >> 4)) * p.w + blk*128 + (e & 15)*8) : "memory");
   AV("fence.proxy.async.global;bar.sync 4,64;" ::: "memory");
   if (tid == 320) {
    AV("red.release.gpu.global.add.u32 [%0],1;" :: "l"(p.cnt + blk) : "memory");
    U obs = 0;
    for (int n = 0; n < (1 << 22); ++n) {
     AV("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(obs) : "l"(p.cnt + blk) : "memory");
     if (obs >= (U)p.sp) break;
     __nanosleep(128);
    }
    if (obs < (U)p.sp) AV("trap;");
    AV("fence.proxy.async.global;st.release.cta.shared.u32 [%0],1;" :: "r"(clr) : "memory");
    if (atomicAdd(p.cnt + p.bk + blk, 1) == p.sp - 1) { p.cnt[blk] = 0; p.cnt[p.bk + blk] = 0; }
   }
  }
  if constexpr (C2) {
   AV("barrier.cluster.arrive.aligned;barrier.cluster.wait.aligned;" ::: "memory");
   AV("barrier.cluster.arrive.relaxed.aligned;barrier.cluster.wait.aligned;" ::: "memory");
  }
  return;
 }
 AV("setmaxnreg.inc.sync.aligned.u32 232;");
 int wg = warp >> 2, ww = warp & 3;
 U bias = p.bias; AV("" : "+r"(bias));
 U fa = wr + warp * 1536 + lane * 16;
 uint4 pay[3];
 auto ld = [&](int st) {
  int sl = st % S; sgo::wait(rdy + sl*8, (st / S) & 1);
  #pragma unroll
  for (int i = 0; i < 3; ++i) pay[i] = lds4(fa + sl*W + i*512);
  __syncwarp(); if (lane == 0) rel_cta(we + sl*8);
 };
 auto dec = [&](int st, U (&a)[16]) {
  U hi[8], v[4] = {pay[2].x,pay[2].y,pay[2].z,pay[2].w}, lo[8] = {pay[0].x,pay[0].y,pay[0].z,pay[0].w,pay[1].x,pay[1].y,pay[1].z,pay[1].w};
  #pragma unroll
  for (int i = 0; i < 4; ++i) { hi[2*i] = (v[i] & 0x87878787u) + bias; hi[2*i+1] = (__funnelshift_r(v[i], v[i], 4) & 0x87878787u) + bias; }
  while (__any_sync(0xffffffffu, (own.x >> 17) == (U)st)) {
   if ((own.x >> 17) == (U)st) { phi(hi, own.x); own.x = own.y; own.y = own.z; own.z = own.w; own.w = ~0u; }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) { a[2*i] = prmt(lo[i], hi[i], 0x5140); a[2*i+1] = prmt(lo[i], hi[i], 0x7362); }
 };
 U a0[16] = {}, a1[16] = {};
 float acc[BM / 2];
 uint64_t desc = sgo::desc(xr);
 ld(0);
 auto keep = [&]() {
  #pragma unroll
  for (int j = 0; j < BM / 2; ++j) AV("" : "+f"(acc[j]) :: "memory");
 };
 auto keepa = [](U (&a)[16]) {
  #pragma unroll
  for (int j = 0; j < 16; ++j) AV("" : "+r"(a[j]) :: "memory");
 };
 const int trig_st = (steps > 2) ? (steps - 2) : 0;
 auto rnd = [&](int st, U (&a)[16], U (&pr)[16]) {
  if ((p.pdl & 4) && st == trig_st && tid == 0) AV("griddepcontrol.launch_dependents;" ::: "memory");
  dec(st, a); keep(); sgo::wgfence();
  #pragma unroll
  for (int q = 0; q < 4; ++q) mma_rsb<BM>(acc, a + 4*q, desc + (st % S) * (X / 16) + q*2, (st | q) != 0);
  sgo::commit(); keep();
  if (st + 1 < steps) ld(st + 1);
  sgo::wgwait<1>(); keepa(pr);
  if constexpr (TUNE) { if (st > 0 && ww == 0 && lane == 0) rel_cta(xe + 8 * ((st - 1) % S)); }
  else { if (st > 0) { __syncwarp(); if (lane == 0) rel_cta(xe + 8 * ((st - 1) % S)); } }
 };
 int st = 0;
 #pragma unroll 1
 for (; st + 1 < steps; st += 2) { rnd(st, a0, a1); rnd(st + 1, a1, a0); }
 if (st < steps) rnd(st, a0, a1);
 sgo::wgwait<0>(); keep(); keepa(a0); keepa(a1);
 if ((p.pdl & 8) && tid == 0) AV("griddepcontrol.launch_dependents;" ::: "memory");
 if constexpr (TUNE) { if (ww == 0 && lane == 0) rel_cta(xe + 8 * ((steps - 1) % S)); }
 else { __syncwarp(); if (lane == 0) rel_cta(xe + 8 * ((steps - 1) % S)); }
 AV("bar.sync 1,256;" ::: "memory");
 U slab = xr + wg * X;
 #pragma unroll
 for (int i = 0; i < BM / 16; ++i) {
  int r = 16*i + 8*(lane >> 4) + (lane & 7), c = 2*ww + ((lane >> 3) & 1);
  AV("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0],{%1,%2,%3,%4};" :: "r"(slab + r*128 + ((c ^ (lane & 7)) * 16)),
   "r"(bf2(acc[8*i],acc[8*i+1])),"r"(bf2(acc[8*i+2],acc[8*i+3])),"r"(bf2(acc[8*i+4],acc[8*i+5])),"r"(bf2(acc[8*i+6],acc[8*i+7])) : "memory");
 }
 if constexpr (C2) {
  AV("fence.proxy.async.shared::cta;barrier.cluster.arrive.aligned;barrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0) {
   U pr = (U)sp ^ 1u;
   AV(CB "shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
    :: "r"(rmap(xr + 2*X, pr)),"r"(xr + pr*X),"n"(X),"r"(rmap(clr, pr)) : "memory");
  }
  wait_cl(clr);
  U my = xr + (U)sp * X, rx = xr + 2*X;
  #pragma unroll
  for (int off = tid * 16; off < X; off += 4096) {
   uint4 u = lds4(my + off), v = lds4(rx + off);
   AV("add.rn.bf16x2 %0,%0,%4;\nadd.rn.bf16x2 %1,%1,%5;\nadd.rn.bf16x2 %2,%2,%6;\nadd.rn.bf16x2 %3,%3,%7;\nst.shared.v4.b32 [%8],{%0,%1,%2,%3};"
    : "+r"(u.x),"+r"(u.y),"+r"(u.z),"+r"(u.w) : "r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"r"(my + off) : "memory");
  }
  AV("fence.proxy.async.shared::cta;bar.sync 1,256;" ::: "memory");
  if (tid == 0) {
   AV(CB "tensor.2d.global.shared::cta.tile.bulk_group [%0,{%1,0}],[%2];\n" CB "commit_group;" CB "wait_group.read 0;"
    :: "l"(&dest),"r"(blk*128 + sp*64),"r"(my) : "memory");
  }
  AV("barrier.cluster.arrive.relaxed.aligned;barrier.cluster.wait.aligned;" ::: "memory");
 } else {
  AV("fence.proxy.async.shared::cta;bar.sync %0,128;" :: "r"(2 + wg) : "memory");
  if (ww == 0 && lane == 0) {
   U dn = 0; do { AV("ld.acquire.cta.shared.u32 %0,[%1];" : "=r"(dn) : "r"(clr) : "memory"); } while (!dn);
   AV("fence.proxy.async.global;\ncp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0,{%1,0}],[%2];\ncp.async.bulk.commit_group;cp.async.bulk.wait_group.read 0;"
    :: "l"(&dest),"r"(blk*128 + wg*64),"r"(slab) : "memory");
  }
 }
#endif
}
#undef AV
#undef CB
#undef E1
#undef E2
template<int BM, bool C2, bool TUNE=false> static void go(const Args& p, const CUtensorMap& a, const CUtensorMap& b) {
 constexpr int S = TUNE ? 4 : 5, sm = 1024 + S*(BM*128 + 12312) + 32;
 static bool ok = false; if (!ok) { C10_CUDA_CHECK(cudaFuncSetAttribute(rsb_k<BM,C2,TUNE>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm)); ok = true; }
 cudaLaunchConfig_t c{}; c.gridDim = C2 ? dim3(p.bk * 2) : dim3(p.bk, p.sp); c.blockDim = dim3(384); c.dynamicSmemBytes = sm; c.stream = at::cuda::getCurrentCUDAStream().stream();
 cudaLaunchAttribute at[2]{}; int na = 0;
 if constexpr (C2) { at[na].id = cudaLaunchAttributeClusterDimension; at[na].val.clusterDim = {2, 1, 1}; ++na; }
 if (p.pdl & 15) { at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
 c.attrs = at; c.numAttrs = na; C10_CUDA_CHECK(cudaLaunchKernelEx(&c,rsb_k<BM,C2,TUNE>,p,a,b));
}
}
void rsb_run(torch::Tensor img, torch::Tensor cur, torch::Tensor cnt, torch::Tensor x, torch::Tensor out, int64_t bias, int64_t sp, int64_t pdl) {
 using namespace a13_rsb; c10::cuda::CUDAGuard g(x.device()); int m = (int)x.size(0);
 TORCH_CHECK(m == 128 || m == 256);
 const bool c2 = ((pdl & 16) != 0) && (sp == 2), tune = (pdl & 64) != 0;
 Args p{(const unsigned char*)img.data_ptr(),(const U*)cur.data_ptr(),(__nv_bfloat16*)out.data_ptr(),(U*)cnt.data_ptr(),(int)out.size(1),(int)x.size(1)/64,(int)out.size(1)/128,(int)sp,(U)bias,(int)pdl};
 auto a = enc_map(x, (uint32_t)m), b = enc_map(out, (uint32_t)m);
 if (m == 128) {
  if (tune) { if (c2) go<128,true,true>(p,a,b); else go<128,false,true>(p,a,b); }
  else      { if (c2) go<128,true,false>(p,a,b); else go<128,false,false>(p,a,b); }
 } else {
  if (tune) { if (c2) go<256,true,true>(p,a,b); else go<256,false,true>(p,a,b); }
  else      { if (c2) go<256,true,false>(p,a,b); else go<256,false,false>(p,a,b); }
 }
}
'''[1:-1]
_SGO_CUDA=_SGO_CUDA+"\n"+_A109_CUDA+"\n"
A109_UNP128=0 if(S43_ALL_OFF or not S51_A109_V16_TUNE)else int(os.environ.get("A109_UNP128","1"))
A109_PF128_OFF=0 if(S43_ALL_OFF or not S51_A109_V16_TUNE)else int(os.environ.get("A109_PF128_OFF","1"))
A109_QKV128=1 if(S43_ALL_OFF or not S51_A109_V16_TUNE)else int(os.environ.get("A109_QKV128","2"))
A109_TUNE128=0 if(S43_ALL_OFF or not S51_A109_V16_TUNE)else int(os.environ.get("A109_TUNE128","0"))
A109_TUNE256=0 if(S43_ALL_OFF or not S51_A109_V16_TUNE)else int(os.environ.get("A109_TUNE256","1"))
A13_V32_ON=0 if(S43_ALL_OFF or not S51_A103_V32_RSB)else int(os.environ.get("A13_V32_ON","1"))
C8PF256_ON=0 if(S43_ALL_OFF or not S51_A103_V32_RSB)else int(os.environ.get("C8PF256_ON","1"))
MODE256_4_ON=0 if S43_ALL_OFF else int(os.environ.get("MODE256_4_ON","1" if(S51_A94_PLUS_ORESC or S51_A103_V32_RSB)else "0"))
if MODE256_4_ON:
 DL_MOE_MODE[256]=(16,4,1)
if not S43_ALL_OFF and S51_A118_ANOM and int(os.environ.get("A118_D32_TUNE","1")):
 DL_MOE_MODE[32]=(4112,2,1)
_A13_ORIG_LT={k:LT_CHOICES.get(k)for k in(("unpooler",128),("unpooler",256),("qkv_gate",256))}
_a15_ffn=None
def _a13_pack(w0,sp):
 w=w0.detach().cpu().contiguous();n,k=w.shape;bk,ck=n//128,k//64;bias=int(torch.bincount(((w.view(torch.int16).int()&65535)>>8&127).reshape(-1),minlength=128).unfold(0,8,1).sum(1).argmax());fr=w.view(bk*8,2,8,ck,4,2,4,2).permute(0,3,4,2,6,5,1,7).reshape(bk*8,ck,4,32,8).view(torch.int16).int()&65535;hi=fr>>8;off=((hi&127)-bias).clamp(0,7);xr=hi^((hi&128)|(off+bias));ix=xr.nonzero();pl=(fr&255).to(torch.uint8).permute(0,1,3,2,4).reshape(bk,8,ck,32,2,16).permute(0,2,1,4,3,5);cd=(off[...,:4]|(off[...,4:]<<4)|(hi[...,:4]&128)|((torch.roll(hi[...,4:],1,-1)&128)>>4)).to(torch.uint8).permute(0,1,3,2,4).reshape(bk,8,ck,32,1,16).permute(0,2,1,4,3,5);img=torch.cat((pl,cd),3).reshape(bk,ck,8,1536);ms=(ck+sp-1)//sp;wimg=torch.empty((ms,sp,bk,8,1536),dtype=torch.uint8)
 for ks in range(sp):
  b0=ks*ck//sp;ns=(ks+1)*ck//sp-b0;wimg[:ns,ks]=img[:,b0:b0+ns].permute(1,0,2,3)
 cur=torch.full((sp*bk*256,4),-1,dtype=torch.int32)
 if ix.numel():
  tl,c,q,ln,vl=ix.t();ch=xr[tl,c,q,ln,vl].long();ks=((c+1)*sp-1)//ck;gp=(ks*bk+tl//8)*8+(tl%8);en=((c-ks*ck//sp)<<17)|(ln<<12)|((4*q+vl//2)<<8)|((vl%2)<<7)|ch;sl=gp*32+ln;o2=torch.argsort(sl*(1<<25)+en,stable=True);sl,lc=sl[o2],en[o2];r2=torch.arange(len(sl))-torch.searchsorted(sl,sl)
  if int(r2.max())>=4:return None
  cur[sl,r2]=lc.int()
 dv=w0.device;return dict(img=wimg.to(dv),cur=cur.to(dv),cnt=torch.zeros(2*bk,dtype=torch.int32,device=dv),bias=bias*16843009)
_s43_prep_parent=prepare
def prepare(weights):
 if S51_A118_ANOM:
  _H1R["ra"]=False;_H1R.pop("y",None)
 a13_on=(not S43_ALL_OFF)and bool(int(os.environ.get("OS1_A13_ON",str(OS1_A13_ON))));v32_on=a13_on and bool(int(os.environ.get("S51_A103_V32_RSB",str(S51_A103_V32_RSB))))and bool(int(os.environ.get("A13_V32_ON",str(A13_V32_ON))))
 if a13_on:
  LT_CHOICES.pop(("unpooler",128),None);LT_CHOICES.pop(("qkv_gate",256),None)
  if v32_on and int(os.environ.get("A118_POP_UNP256",str(S51_A118_ANOM))):
   LT_CHOICES.pop(("unpooler",256),None)
  else:
   LT_CHOICES[("unpooler",256)]=(True,False,[66,20,35,1,0,0,4,0,2])
 else:
  for _lk,_lv in _A13_ORIG_LT.items():
   if _lv is not None:LT_CHOICES[_lk]=_lv
   else:LT_CHOICES.pop(_lk,None)
 st=_s43_prep_parent(weights)
 if not a13_on:
  return st
 bf=st.get("bf")
 if bf is None or not _DEV.get("sm90")or _DEV.get("sms",0)<128:
  return st
 _sgo_build();bf["a13_pk"]=pkd={}
 for ly,sp in(("qkv_gate",7),("unpooler",2)):
  w=bf.get(ly)
  if w is not None and tuple(w.shape)==LT_SHAPES[ly]and w.dtype==torch.bfloat16:
   pk=_a13_pack(w,sp)
   if pk is not None:pkd[(ly,sp)]=pk
 sm=st.get("sm")
 if sm and "l2pf" in sm:
  p0=sm["l2pf"].get("wmoe",(0,0));bf["a15_p0"]=p0;bf["a13_pf"]=pf={128:p0,256:p0}
  if("unpooler",2)in pkd:
   tw=pkd[("unpooler",2)]["img"];nb=int(tw.numel()*DL_MOE_L2PF)&~15;pf[128]=pf[256]=(tw.data_ptr()if nb else 0,nb)
 return st
_a15_bd0=_boundary
def _boundary(mod,stream,branch,want_router,early=False,use_own=True,prefetch_gate=True,pf_zero=None):
 t=int(branch.shape[0])
 if mod is _a15_ffn and t in(128,256)and not want_router and not early and pf_zero is None and branch.dtype==torch.bfloat16 and branch.shape[1]==8192 and mod.jit_selected()and mod._pre_norm.has_weight and mod._use_residual_gate and mod._post_norm.has_weight==bool(mod._post_norm_is_input_scale):
  mod._ensure_cached_weights(torch.bfloat16)
  if mod._cc_alpha.numel()==8192 and mod._cc_beta.numel()==8192:
   o=torch.empty_like(branch);ns=torch.empty((t,8192),dtype=torch.float32,device=branch.device);sc=bool(mod._post_norm_is_input_scale);_D146_MOD.native.run_prewait(branch.contiguous(),stream.contiguous(),o,ns,mod._cc_pre_weight,mod._cc_post_weight if sc else mod._cc_pre_weight,mod._cc_alpha,mod._cc_beta,float(mod._post_norm.eps),float(mod._pre_norm.eps),sc,bool(_DEV.get("pdl_all",False)),False);return o,ns,None
 return _a15_bd0(mod,stream,branch,want_router,early,use_own,prefetch_gate,pf_zero)
_s43_bfp_parent=bf_proj
def bf_proj(x,layer,st,n=None,side=False,out=None,ores_t1=False):
 if not S43_ALL_OFF and st is not None and "a13_pk" in st and out is None and not side:
  m=int(x.shape[0])
  if m in(128,256)and layer in("qkv_gate","unpooler"):
   ex=LT_SHAPES.get(layer)
   if ex and(n is None or n==ex[0])and x.shape[1]==ex[1]and x.is_contiguous():
    w_gt0=bool(st.get("_a13_w",False));tune_on=bool(st.get("_a109_t128" if m==128 else "_a109_t256",False));tune_bit=64 if tune_on else 0;sp,pdl=0,-1
    if layer=="qkv_gate" and m==128:
     qm=st.get("_a109_qkv128",1)
     if qm==1 and w_gt0:sp,pdl=7,8
     elif qm==2 and w_gt0:sp,pdl=7,2
     elif qm==3:sp,pdl=7,2
    elif layer=="qkv_gate" and m==256:
     sp,pdl=7,(2 if st.get("_a13_v32",True)else 8)
    elif layer=="unpooler" and m==128:
     sp,pdl=2,(21 if st.get("_a109_unp128",0)else 9)
    elif layer=="unpooler" and m==256:
     if st.get("_a13_v32",True):sp,pdl=2,21
    if pdl>=0:
     pk=st["a13_pk"].get((layer,sp))
     if pk is not None:
      y=torch.empty((m,ex[0]),dtype=torch.bfloat16,device=x.device);eff_pdl=(pdl if _DEV.get("pdl_all")else(pdl&16))|tune_bit;_SGO_MOD.rsb_run(pk["img"],pk["cur"],pk["cnt"],x,y,pk["bias"],sp,eff_pdl);return y
 return _s43_bfp_parent(x,layer,st,n,side,out,ores_t1)
_s43_kernel_parent=kernel_fn
def kernel_fn(data,state):
 global _s43_attn_bnd,_a15_ffn
 if S43_ALL_OFF:
  return _s43_kernel_parent(data,state)
 a103_rt=int(os.environ.get("S51_A103_V32_RSB",str(S51_A103_V32_RSB)))!=0;a109_rt=int(os.environ.get("S51_A109_V16_TUNE",str(S51_A109_V16_TUNE)))!=0;a94_rt=int(os.environ.get("S51_A94_PLUS_ORESC",str(S51_A94_PLUS_ORESC)))!=0;unp128=int(os.environ.get("A109_UNP128","1" if a109_rt else "0"));pf128_off=int(os.environ.get("A109_PF128_OFF","1" if a109_rt else "0"))!=0;qkv128=int(os.environ.get("A109_QKV128","2" if a109_rt else "1"));tune128=int(os.environ.get("A109_TUNE128","0"))!=0;tune256=int(os.environ.get("A109_TUNE256","1" if a109_rt else "0"))!=0;v32_on=a103_rt and(int(os.environ.get("A13_V32_ON","1"))!=0);pf256_on=a103_rt and(int(os.environ.get("C8PF256_ON","1"))!=0);forkc_rt=int(os.environ.get("FORKC_MODE256_2_ON","0"))!=0;m256_def="1" if(a94_rt or a103_rt)else "0";m256_on=int(os.environ.get("MODE256_4_ON",os.environ.get("DL_MOE_256_ON",m256_def)))!=0
 if forkc_rt:
  DL_MOE_MODE[256]=(16,2,1)
 elif m256_on:
  DL_MOE_MODE[256]=(16,4,1)
 else:
  DL_MOE_MODE.pop(256,None)
 a118_rt=int(os.environ.get("S51_A118_ANOM",str(S51_A118_ANOM)))!=0
 if int(os.environ.get("A118_D32_TUNE","1" if a118_rt else "0"))!=0:
  DL_MOE_MODE[32]=(4112,2,1)
 else:
  DL_MOE_MODE[32]=(16,2,2)
 bf,sm,cfg=state.get("bf"),state.get("sm"),data["config"];tm=int(cfg["tokens"]);has_unp=bf is not None and("unpooler",2)in bf.get("a13_pk",());unp128_c2=has_unp and unp128!=0;unp256_c2=has_unp and v32_on
 if bf is not None and "a13_pk" in bf:
  bf["_a13_w"]=int(cfg.get("window",0))>0;bf["_a109_unp128"]=unp128;bf["_a109_qkv128"]=qkv128;bf["_a109_t128"]=tune128;bf["_a109_t256"]=tune256;bf["_a13_v32"]=v32_on
  if sm is not None and "a13_pf" in bf and "l2pf" in sm:
   if tm==256:
    sm["l2pf"]["wmoe"]=sm["l2pf"]["gmoe"]=((0,0)if pf256_on else bf["a13_pf"][256])if unp256_c2 else bf["a15_p0"]
   elif tm==128:
    sm["l2pf"]["wmoe"]=sm["l2pf"]["gmoe"]=((0,0)if pf128_off else bf["a13_pf"][128])if has_unp else bf["a15_p0"]
   else:
    sm["l2pf"]["wmoe"]=sm["l2pf"]["gmoe"]=bf["a15_p0"]
 _s43_attn_bnd=state["attn_boundary"];_a15_ffn=state.get("ffn_boundary")if((tm==128 and unp128_c2)or(tm==256 and unp256_c2))else None
 try:
  return _s43_kernel_parent(data,state)
 finally:
  _s43_attn_bnd=None;_a15_ffn=None
  if a118_rt:
   _H1R["ra"]=False;_H1R.pop("y",None)
_PAR_BUILDERS=("_b2_gate_build","_h17c_s9_build","_os4_build","_pm_build","_spcx_build","_pk_build","_tpf_mod","_f2_build","_d146_build","_sgo_build")
_NG182_TAIL_ENABLED=not S43_ALL_OFF
_ng182_tail_active=False
_ng182_tail_src_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_ng182_tail_src_parent(srcs));s=out["bf16_proj.cu"]
 if not _NG182_TAIL_ENABLED:return out
 old=_SY61+',bool ng_once=false) {';assert s.count(old)==1;s=s.replace(old,(_SP5+'NT,1) void ng182_tail16_lb'+_SX7+'CUtensorMap xm,P p){kbody<16,0,false,true>(xm,p);}\n')+old,1);old=_SP105;assert s.count(old)==1;s=s.replace(old,"if constexpr(MT==16){if(ng_once&&p.S==1&&!p.cl&&!p.cap&&!(p.ur&2))fn=ng182_tail16_lb;}\n"+old,1);out["bf16_proj.cu"]=s;return out
_ng182_tail_kernel_parent=kernel_fn
def kernel_fn(data,state):
 global _ng182_tail_active;cfg=data["config"];_ng182_tail_active=bool(_NG182_TAIL_ENABLED and cfg["q_len"]==1 and 8<cfg["tokens"]<=16)
 try:return _ng182_tail_kernel_parent(data,state)
 finally:_ng182_tail_active=False
C2XE_MODE=0 if S43_ALL_OFF else int(os.environ.get("C2XE_MODE","1"))
_c2xe_on=False
_C2XE_EDITS=((_SP63+',bool ONCE=false> '+_SY0+_SP200,(_SP63+',bool ONCE=false,int XE=0> '+_SY0+_SP200)),(_SX329,'if((p.N>=4096||XE==2)&&threadIdx.x==512)asm volatile("prefetch.tensormap [%0];"::"l"(&xm):"memory");'),(_SP177+_SY218,(_SP177+'if constexpr(XE)'+_SB103+_SY218)),(_SX6+'\n'+_SP136+_SB103+'}',(_SX6+'\nif constexpr(!XE)'+_SP136+_SB103+'}')),('template<int MT> '+_SP5+'NT,1) void kernel_lb'+_SX7+'CUtensorMap xm,P p){kbody<MT>(xm,p);}',('template<int MT> '+_SP5+'NT,1) void kernel_lb'+_SP166+'template<int MT> '+_SP5+'NT,1) void kernel_lb_xe'+_SY92+'0,false,false,2>(xm,p);}')),(_SY61+',bool ng_once=false) {',(_SY61+',bool ng_once=false,int xe=0) {')),(_SX187,(_SX187+'\nif constexpr(MT==32){if(xe&&!p.cap&&p.cl&&!p.smj&&!p.ur&&!p.pre2&&!p.pf)fn=kernel_lb_xe<MT>;}')),("ng_once=(int)((S>>15)&1);S&=255;","ng_once=(int)((S>>15)&1),c2xe=(int)((S>>16)&1);S&=255;"),(_SY208+');',_SY208+',c2xe);'),)
def _c2xe_patch(text):
 for old,new in _C2XE_EDITS:
  assert text.count(old)==1,("c2xe anchor",old[:80],text.count(old));text=text.replace(old,new,1)
 return text
_c2xe_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_c2xe_comp_parent(srcs))
 if not S43_ALL_OFF:out["bf16_proj.cu"]=_c2xe_patch(out["bf16_proj.cu"])
 return out
def _bf_crs(x,layer,m,n,k,st):
 pk=st.get(layer+"_crs")
 if pk is None or n%64 or k%256 or x.stride(-1)!=1 or x.stride(0)%8 or m>32 or n!=st[layer].shape[0]:
  return None
 splits=DL_CRS_SPLITS.get(layer)or max(1,min(8,k//256,_DEV["sms"]//(n//64)));out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);pf=256 if(layer in DL_C12_PF and _DEV.get("pdl2"))else 0;t32=16<m<=32;fl=((512 if t32 and layer in("pooler","o")else 0)|(1024 if t32 and splits>1 and layer in("pooler","qkv_gate")else 0)|(2048 if pk.get("smj")else 0))
 if layer=="unpooler" and pk.get("smj"):
  fl|=(CU_UNP&3)<<12
  if _ng182_tail_active and 8<m<=16:
   fl|=1<<15
  if _ng147_tail_active and m==32:
   fl|=1<<15
 if _os1_d32_comp12_active and t32 and layer=="o":
  fl|=16384
 if _c2xe_on and layer=="qkv_gate" and m==32 and splits>1 and not pf and not pk.get("smj"):
  fl|=1<<16
 pfa=(_PF["g"],_PF["rs"])if layer=="pooler" else(None,None);_EXT.crs_run(pk["data"],pk["exceptions"],pk["raw"],x,out,st[layer+"_crs_ws"],st[layer+"_crs_cnt"],splits|pf|fl,*pfa)
 if pfa[1]is not None:
  _PF["ran"]=True
 return out
_c2xe_kernel_parent=kernel_fn
def kernel_fn(data,state):
 global _c2xe_on;cfg=data["config"];_c2xe_on=bool(C2XE_MODE and cfg["q_len"]==1 and cfg["tokens"]==32 and cfg["hidden"]==8192)
 try:
  return _c2xe_kernel_parent(data,state)
 finally:
  _c2xe_on=False
A14_DL_ATTN=0 if S43_ALL_OFF else int(os.environ.get("A14_DL_ATTN","4"))
_a14_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_a14_comp_parent(srcs))
 if not(A14_DL_ATTN&4):
  return out
 at=out["attention.cu"];ra=at.index("namespace asres_m218 {");rb=at.index(_SB194,ra);rc=at.index("namespace asold_m218 {",rb);rbody,rtail=at[ra:rb],at[rb:rc];assert rbody.count("p.HQ")==8 and rbody.count("p.HK")==14 and rbody.count("p.PS")==11 and rbody.count("p.STR")==7;rbody=rbody.replace("p.HQ","ng_hq").replace("p.HK","ng_hk").replace("p.PS","ng_ps").replace("p.STR","ng_str");rbody=_m5_must_replace(rbody,_SB203+'> '+_SY58,_SB203+', bool TP8 = false> '+_SY58,1,"a14:ar_tpl");rbody=_m5_must_replace(rbody,_SY182,'const int ng_hq = TP8 ? 16 : p.HQ, ng_hk = TP8 ? 2 : p.HK, ng_ps = TP8 ? 1 : p.PS, ng_str = TP8 ? 2304 : p.STR;\n'+_SY182,1,"a14:ar_vars");rbody=_m5_must_replace(rbody,"const float a=ex2(s[8*st]-offl),bb=ex2(s[8*st+1]-offl),c=ex2(s[8*st+2]-offh),d=ex2(s[8*st+3]-offh);\nconst float e=ex2(s[8*st+4]-offl),f=ex2(s[8*st+5]-offl),gg=ex2(s[8*st+6]-offh),h=ex2(s[8*st+7]-offh);",(_SP323+_SY325),1,"a14:ar_lea",);rbody=_m5_must_replace(rbody,(_SP0+_SB177+_SX181+_SP31+_SP182+':: "r"(rxbar'+_SP219),(_SP0+_SB177+'const auto* gate0'+_SX34+'gates[z];\nfloat sg0=sigmoidf_('+_SB1+'gate0[0])), sg1=sigmoidf_('+_SB1+'gate0[1]));\nasm volatile("" : "+f"(sg0), "+f"(sg1));\n'+_SX181+_SP31+_SP182+':: "r"(rxbar'+_SP219),1,"a14:ar_sig1",);rbody=_m5_must_replace(rbody,('const auto* gate'+_SX34+'gates[z];\n'+_SY109+']='+_SB5+'a*norm*sigmoidf_('+_SB1+'gate[0])));\n'+_SY109+'+1]='+_SB5+'bb*norm*sigmoidf_('+_SB1+'gate[1])));'),(_SY109+']='+_SB5+'a*norm*sg0);\n'+_SY109+'+1]='+_SB5+'bb*norm*sg1);'),1,"a14:ar_sig2",);rbody='namespace os4_exp { '+_SY6+'ex2_lea_sn(float x); }\n'+rbody;rtail=_m5_must_replace(rtail,(_SB179+_SY323+_SP9+_SY1+'sh));\n'+_SP9+_SP24+'1));'),(_SB179+'const bool tp8 = (HQ == 16 && HK == 2 && PS == 1 && p.STR == 2304);\nconst int kidx = cidx + (tp8 ? 3 : 0);\nauto kern = tp8 ? ((cidx == 2'+_SP107+'2, true> : ((cidx == 1'+_SP107+'1, true> : asres_m218::kernel<16, 0, true>)) : ((cidx == 2'+_SP107+'2, false> : ((cidx == 1'+_SP107+'1, false> : asres_m218::kernel<16, 0, false>))'+_SX131+'[6]={};\nif(!configured[kidx]){'+_SP9+_SY1+'sh));'+_SP9+_SP24+'1));configured[kidx]=true;}'),1,"a14:ar_lnch",);out["attention.cu"]=at[:ra]+rbody+rtail+at[rc:];return out
OS6_W2_C1G=0 if S43_ALL_OFF else int(os.environ.get("OS6_W2_C1G","1"))
OS6_W2_C1G_THR=int(os.environ.get("OS6_W2_C1G_THR","60"))
OS6_W2_ORC4=0 if S43_ALL_OFF else int(os.environ.get("OS6_W2_ORC4","1"))
OS6_W2_ABFULL=0 if S43_ALL_OFF else int(os.environ.get("OS6_W2_ABFULL","1"))
if not S43_ALL_OFF:
 CX_CPP_SRC=CX_CPP_SRC+"void cx_set_gate(int64_t ptr, int64_t thr);\n";BFM_CPP_SRC=BFM_CPP_SRC+"void dl_bfm_set_gate(int64_t ptr);\n";ORES_CPP_SRC=ORES_CPP_SRC+'void orc4_run(torch::Tensor wc, '+_SP23+'out);\n';EXT_FUNCTIONS+=["cx_set_gate","dl_bfm_set_gate","orc4_run"]
def _os6w2_rep(text,old,new,tag,count=1):
 assert text.count(old)==count,f"{tag}: expected {count}, got {text.count(old)}";return text.replace(old,new,count)
def _os6w2_seg(text,start,stop,edits,tag):
 a=text.index(start);b=text.index(stop,a);part=text[a:b]
 for i,(old,new)in enumerate(edits):
  part=_os6w2_rep(part,old,new,f"{tag}:{i}")
 return text[:a]+part+text[b:]
def _os6w2_c1g_bfm(src):
 p_old=_SY336+'void* y;unsigned long long* trace;int M,N,XK;};';p_init='P p{(const uint4*)w,(const unsigned*)h,(const uint16_t*)raw,(const __nv_bfloat16*)x,y,(unsigned long long*)trace,1,n,xk};';post='if constexpr(TRACE)'+_SP92+'\nstamp<TRACE>(p,5);__syncthreads();';head=_SY180+'>\n'+_SP5+'WARPS*32,1'+_SB216;inst="bfm_core_0::kernel<1,8192,1,32,32,2,3,0,2,0,0,0>";src=_os6w2_rep(src,"static int dl_bfm_pdl = 0;\n","static int dl_bfm_pdl = 0;\nstatic unsigned* dl_c1g_ptr = nullptr;\n","c1g_bfm:ptr");src=_os6w2_seg(src,"namespace bfm_core_0 {","namespace bfm_core_1 {",[(p_old,p_old[:-2]+"unsigned* gate;};"),(head,head.replace("bool TRACE>","bool TRACE,bool SIG=false>")),(post,post.replace("stamp<TRACE>(p,5);",'if constexpr(SIG){if(ti==0&&p.gate)asm volatile("red.relaxed.gpu.global.add.u32 [%0],1;"::"l"(p.gate));}\nstamp<TRACE>(p,5);',1)),("bfm_core_0::"+p_init+"\nauto fn="+inst+";\n","bfm_core_0::"+p_init+"p.gate=dl_c1g_ptr;\nif(p.gate)return dl_qp_launch("+inst[:-1]+",true>,p,0,n/32*1,1024,2192,st);\nauto fn="+inst+";\n"),('e=cudaFuncSetAttribute(fn,'+_SY1+'2192);if(e)return e;',('e=cudaFuncSetAttribute(fn,'+_SY1+'2192);if(e)return e;\ne=cudaFuncSetAttribute(')+inst[:-1]+(',true>,'+_SY1+'2192);if(e)return e;')),],"c1g_bfm");return src+'\nvoid dl_bfm_set_gate(int64_t ptr) { dl_c1g_ptr = '+_SB28+'ptr); }\n'
def _os6w2_c1g_cx(src):
 src=_os6w2_rep(src,"int trig_early;\n};","int trig_early;\nunsigned* c1g;\nunsigned c1g_thr;\n};","c1g_cx:params");src=_os6w2_rep(src,_SX178,(_SX178+'static unsigned* dl_cx_c1g_ptr = nullptr;\nstatic unsigned dl_cx_c1g_thr = 0;\n'),"c1g_cx:globals");src=_os6w2_rep(src,(_SP106+_SX6+' if (!p.trig_early) '+_SB3+'" ::: "memory");'),(_SP106+'unsigned c1g_ticket = 0;\nif constexpr (CX_MODE == 3) if (p.c1g) {\nif (p.c1g_thr & 0x10000u) '+_SY33+'all;" ::: "memory");\nif (tid == 0) {\nunsigned long long t0, t1;\n'+_SB27+'" : "=l"(t0));\nfor (;;) {\nunsigned v;\n'+_SX350+'" : "=r"(v) : "l"(p.c1g) : "memory");\nif (v >= (p.c1g_thr & 0xffffu)) break;\n'+_SB27+'" : "=l"(t1));\nif (t1 - t0 > 15000ull) break;\n__nanosleep(100);\n}'+_SP193+'add.u32 %0, [%1], 1;" : "=r"(c1g_ticket) : "l"(p.c1g + 32) : "memory");\n'+_SB6+_SB3+'" ::: "memory");\n}\n'+_SX6+' if (!p.trig_early && !(CX_MODE == 3 && p.c1g)) '+_SB3+'" ::: "memory");'),"c1g_cx:wait");end=_SP3+_SX280+'}\n#endif\n}';src=_os6w2_rep(src,end,end[:-len("#endif\n}")]+(('if (CX_MODE == 3 && p.c1g && tid == 0 && c1g_ticket == gridDim.x * gridDim.y * gridDim.z - 1) {\n'+_SX189+'0;" :: "l"(p.c1g) : "memory");\n'+_SX189+'0;" :: "l"(p.c1g + 32'+_SB65+'}')),"c1g_cx:epi");src=_os6w2_rep(src,_SB184,(_SB184+' q.c1g = dl_cx_c1g_ptr; q.c1g_thr = dl_cx_c1g_thr;'),"c1g_cx:q");src=_os6w2_rep(src,'void cx'+_SY111+'cx_pdl = (int)on; }',(_SX333+'void cx_set_gate(int64_t ptr, int64_t thr) { dl_cx_c1g_ptr = '+_SB28+'ptr); dl_cx_c1g_thr = (unsigned)thr; }'),"c1g_cx:set");return src
_OS6W2_ORC4_CUDA=("""
namespace orc4 {
constexpr int K = 1024, ROWS = 16, NT = 128, RAWCAP = 4;
constexpr int QPLANES = 6144, QHDR = 128, QB = QPLANES + QHDR + RAWCAP * 64, TILE = 4 * QB;
static_assert(QB % 16 == 0, "16B bulk alignment");
"""+_SY7+_SB327+_SB0+'uint4 ldx(const __nv_bfloat16* p) {\n  uint4 v;\n  '+_SY15+'nc.'+_SP34+'4];" '+_SY49+'l"(p));\n  return v;\n'+_SP16+'mma(float (&d)[4], const uint4& a, '+_SP41+'  '+_SY89+'"\n    '+_SX108+']) '+_SX167+_SP16+'dec8(uint4& a, uint32_t l0, uint32_t l1, uint32_t e, uint32_t base) {\n  uint32_t e1;\n  '+_SB211+'4;" : "=r"(e1) : "r"(e));\n  const uint32_t h0 = (e & 0x87878787u) + base, h1 = (e1 & 0x87878787u) + base;\n  '+_SX26+'5140;" : "=r"(a.x) : "r"(l0), "r"(h0));\n  '+_SX26+'7362;" : "=r"(a.y) : "r"(l0), "r"(h0));\n  '+_SX26+'5140;" : "=r"(a.z) : "r"(l1), "r"(h1));\n  '+_SX26+'7362;" : "=r"(a.w) : "r"(l1), "r"(h1));\n'+_SP16+'wait_bar(uint32_t b) {\n'+_SY54+'  uint32_t done;\n  do { '+_SX29+'p; '+_SY62+'p,[%1],0; selp.u32 %0,1,0,p;}" : "=r"(done) : "r"(b) : "memory"); } while (!done);\n#endif\n}\n'+_SB9+'NT) o'+_SB215+'p, const __nv_bfloat16* x, '+_SB25+'out, int M, int N) {\n  '+_SX32+'uint8_t sm[];\n  '+_SY34+'uint64_t bar[4];\n  '+_SB34+','+_SP118+';\n  const uint32_t b0 = su32(&bar[0]);\n'+_SY54+'  if (tid == 0) {\n    '+_SX346+'    '+_SY2+_SB112+_SX11+' 1;" :: "r"(b0 + 8 * q) : "memory");\n    '+_SP17+'" ::: "memory");\n    '+_SY2+_SB112+'{\n      '+_SY13+' [%0], %1;" :: "r"(b0 + 8 * q), "r"(QB) : "memory");\n      asm volatile("{.reg .b64 t1p;'+_SB49+_SB352+_SX105+'[%1],%2,[%3],t1p;}"\n        :: "r"(su32(sm + q * QB)), "l"(src + q * QB), "r"(QB), "r"(b0 + 8 * q) : "memory");\n    }\n  }\n'+_SX21+'  '+_SX6+'\n  '+_SB3+"""" ::: "memory");
  const __nv_bfloat16* xr = x + (size_t)g * K;
  const bool tok_ok = g < M;
  uint4 xv[2][4];
  #pragma unroll
  for (int half = 0; half < 2; ++half)
    """+_SY2+_SP197+'\n      xv[half][i] = tok_ok ? ldx(xr + 32 * (8 * warp + 4 * half + i) + 8 * t) :'+_SY81+'  wait_bar(b0 + 8 * warp);\n  const uint8_t* qb = sm + warp * QB;\n  const uint32_t hw = *'+_SX5+'32_t*>(qb + QPLANES + lane * 4);\n  '+_SX138+'  #pragma unroll\n  for (int half = 0; half < 2; ++half) {\n    '+_SY2+"""for (int pp = 0; pp < 2; ++pp) {
      const int p = 2 * half + pp;
      const uint32_t hdr = (hw >> (8 * p)) & 255u;
      uint4 a[4];
      if (hdr & 128u) {
        const uint4* r = """+_SX1+'qb + QPLANES + QHDR + (hdr & 127u) * 64);\n        a[0] = r[0]; a[1] = r[1]; a[2] = r[2]; a[3] = r[3];\n      } else {\n        const uint8_t* pl = qb + p * 1536 + lane * 16;\n        const uint4 za = *'+_SX1+'pl), zb = *'+_SX1+'pl + 512), zc = *'+_SX1+"""pl + 1024);
        const uint32_t base = (hdr & 127u) * 0x01010101u;
        dec8(a[0], za.x, za.y, za.z, base); dec8(a[1], za.w, zb.x, zb.y, base);
        dec8(a[2], zb.z, zb.w, zc.x, base); dec8(a[3], zc.y, zc.z, zc.w, base);
      }
      """+_SY2+"""  for (int f = 0; f < 4; ++f) {
        const int i = 2 * pp + (f >> 1), h = f & 1;
        mma(acc, a[f], h ? xv[half][i].z : xv[half][i].x, h ? xv[half][i].w : xv[half][i].y);
      }
    }
  }
"""+_SX21+'  float* red = '+_SY9+'sm);\n  #pragma unroll\n  for (int r = 0; r < 4; ++r) red[(warp * 32 + lane) * 4 + r] = acc[r];\n'+_SX21+'  const int tok = tid >> 2;\n  if (tok < M) {\n    const int c = tok & 7;\n    __align__(8) __nv_bfloat16 o4[4];\n    '+_SY2+_SB112+'{\n      const int r = 4 * (tid & 3) + q, idx = ((r & 7) * 4 + (c >> 1)) * 4 + (r >> 3) * 2 + (c & 1);\n      float s = 0.f;\n      '+_SY2+'  for (int w = 0; w < 4; ++w) s += red[w * 128 + idx];\n      o4[q] = __float2bfloat16(s);\n    }\n    '+_SP51+_SB355+_SX5+"""2*>(o4);
  }
#endif
}
}
void orc4_run(torch::Tensor wc, """+_SP23+'out) {\n  '+_SB347+'  TORCH_CHECK(x'+_SX109+'wc.is_contiguous() && x'+_SB39+'\n    && out'+_SB39+' && x.size(1) == orc4::K && M >= 1 && M <= 8 && out.size(0) == M\n    && N % orc4::ROWS == 0 && wc.numel() * wc.element_size() == (int64_t)(N / orc4::ROWS) * orc4::TILE, "orc4_run shape");\n  '+_SB88+'  cfg.gridDim = dim3((unsigned)(N / orc4::ROWS)); cfg.blockDim = dim3(orc4::NT);\n  cfg.dynamicSmemBytes = orc4::TILE; cfg.stream = '+_SY4+';\n  '+_SP10+'[1];\n  attr[0].id = '+_SP6+'\n  attr[0'+_SP8+' = 1;\n  '+_SB63+'dl_ores_pdl ? 1 : 0;\n  '+_SP12+'orc4::okernel,\n    '+_SX5+'8_t*>(wc.data_ptr()), '+_SY12+'x.data_ptr()),\n    '+_SX17+', M, N));\n  '+_SY20)
def _orc4_pack(w,rawcap=4):
 n,k=w.shape;dev=w.device;ks=torch.arange(64,device=dev).view(64,1,1,1);lane=torch.arange(32,device=dev).view(1,32,1,1);q=torch.arange(4,device=dev).view(1,1,4,1);e=torch.arange(2,device=dev).view(1,1,1,2);rows=(lane//4+8*(q&1)).expand(64,32,4,2);cols=(32*(ks//2)+8*(lane%4)+4*(ks%2)+2*(q>>1)+e).expand(64,32,4,2);t=(w.contiguous().view(n//16,16,k)[:,rows,cols].contiguous().view(torch.int16).to(torch.int64)&0xFFFF).reshape(n//16,64,32,8);T=t.shape[0];v=t.reshape(T,4,4,4,32,8).permute(0,1,4,2,3,5);hi=(v>>8)&127;base=(hi.amax(dim=(4,5))-7).clamp(min=0);rw=(hi<base[...,None,None]).any(dim=5).any(dim=4).reshape(T,4,128)
 if int(rw.sum(-1).max())>rawcap:
  return None
 code=(hi-base[...,None,None]).clamp(0,7);sign,lo=(v>>15)&1,v&255;sh=torch.tensor([0,8,16,24],device=dev,dtype=torch.int64);l0,l1=(lo[...,:4]<<sh).sum(-1),(lo[...,4:]<<sh).sum(-1);ep=((code[...,:4]|(torch.roll(sign[...,4:],1,dims=-1)<<3)|(code[...,4:]<<4)|(sign[...,:4]<<7))<<sh).sum(-1);planes=torch.stack((l0,l1,ep),-1).reshape(T,4,32,4,3,4).permute(0,1,3,4,2,5).reshape(T,4,1536);slot=(rw.long().cumsum(-1)-1).clamp(min=0);hdrw=(torch.where(rw,128|slot,base.reshape(T,4,128)).reshape(T,4,32,4)<<sh).sum(-1);rawarea=torch.zeros((T,4,rawcap,16),dtype=torch.int64,device=dev)
 if bool(rw.any()):
  tt,ww,pp=rw.nonzero(as_tuple=True);vals=v[tt,ww,pp//4,pp%4];rawarea[tt,ww,slot[tt,ww,pp]]=(vals[...,0::2]|(vals[...,1::2]<<16)).reshape(-1,16)
 tile=torch.cat((planes,hdrw,rawarea.reshape(T,4,rawcap*16)),2).reshape(T,-1)&0xFFFFFFFF;return torch.where(tile>=2**31,tile-2**32,tile).to(torch.int32).contiguous()
def _os6w2_patch_t20(src):
 src=_os6w2_rep(src,(_SX325+'}\n}\n} else {'),(_SX325+"""}
}
if constexpr (LH && JOINED) {
if (st + 1 == STRIPS_A || r + 1 == end) {
__syncthreads();
if (tid == 0) red_release_add(args.part_cnt + sl, r + 1 - max(begin, sl * STRIPS_A));
}
}
} else {"""),"t20:p8_imm_rel");src=_os6w2_rep(src,('if (PH == 0 && JOINED'+_SP185),(_SP126+'!LH'+_SP185),"t20:p8_end_rel");return src
def _os6w2_patch_abfull(at):
 begin=at.rindex("template <",0,at.index("abfull_pipe_kernel("));end=at.rindex("template <",begin,at.index("gather3_kernel(",begin));ab=at[begin:end]
 for field,val in(("hq",16),("hkv",2),("kv_row_bytes",128)):
  assert "p."+field in ab,field;ab=ab.replace("p."+field,f"(AB_MODE == 3 ? {val} : p.{field})")
 ab=_os6w2_rep(ab,"const bool rope = p.rope_theta != 0.f;","const bool rope = AB_MODE == 3 ? false : p.rope_theta != 0.f;","ab3:rope");ab=_os6w2_rep(ab,"gate_r[(i - warp) / 8]","(AB_MODE == 3 ? 0u : gate_r[(i - warp) / 8])","ab3:gate",count=2);at=at[:begin]+ab+at[end:];old=_SX323;at=_os6w2_rep(at,old,('const bool ab3_on = !std::getenv("OS6_W2_ABFULL") || '+_SP22+'6_W2_ABFULL")) != 0;\nconst bool ng181_fixed = ab3_on && cidx == 2 && units == 1 && p.B == 1 && p.hq == 16 && p.hkv == 2 && p.pairs == 1 && p.kv_row_bytes == 128 && p.rope_theta == 0.f && p.G > 1;\nauto kern = ng181_fixed ? abfull_pipe_kernel<1,STAGES,false,128,3> : abfull_'+_SB104+',2>;'),"ab3:kern");hb=at.index(_SB101+'(');he=at.index("\n}",hb)+2;host=_os6w2_rep(at[hb:he],"static bool configured[3]={};",'const int config_idx = ng181_fixed ? 1 : 0'+_SX131+'[2]={};',"ab3:cfg");host=host.replace("configured[cidx]","configured[config_idx]");host=_os6w2_rep(host,"cfg.blockDim=dim3(256+PRODUCERS)","cfg.blockDim=dim3(ng181_fixed ? 384 : 256+PRODUCERS)","ab3:dim");return at[:hb]+host+at[he:]
_os6w2_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_os6w2_comp_parent(srcs))
 if S43_ALL_OFF:
  return out
 out["bfm_small.cu"]=_os6w2_c1g_bfm(out["bfm_small.cu"]);out["attention_cx.cu"]=_os6w2_c1g_cx(out["attention_cx.cu"]);out["attention.cu"]=_os6w2_patch_abfull(out["attention.cu"]);out["dl_ores.cu"]=out["dl_ores.cu"]+_OS6W2_ORC4_CUDA;out["moe_tiny_s20.cu"]=_os6w2_patch_t20(out["moe_tiny_s20.cu"]);return out
_os6w2_prep_parent=prepare
def prepare(weights):
 state=_os6w2_prep_parent(weights)
 if S43_ALL_OFF or not _DEV.get("sm90"):
  return state
 state["c1g"]=torch.zeros(64,dtype=torch.int32,device="cuda");bf=state.get("bf")
 if bf is not None and bf.get("ores")is not None and tuple(bf["o"].shape)==(8192,1024):
  ORESC_INPLACE_ON=int(os.environ.get("ORESC_INPLACE_ON","1" if int(os.environ.get("S51_A94_PLUS_ORESC",str(S51_A94_PLUS_ORESC)))else "0"));raw=bf["ores"];tile=_orc4_pack(bf["o"].cpu()if ORESC_INPLACE_ON else bf["o"])
  if tile is not None:
   gen=torch.Generator(device=raw.device).manual_seed(4127);xs=[torch.randn((m,1024),generator=gen,device=raw.device).to(torch.bfloat16)for m in(1,8)];ref=[]
   for x in xs:
    y=torch.empty((x.shape[0],8192),device=raw.device,dtype=torch.bfloat16);_EXT.ores_run(raw,x,y);ref.append(y)
   if ORESC_INPLACE_ON:
    keep=raw.cpu();dst=raw.view(torch.int32)[:tile.numel()].view(tile.shape);dst.copy_(tile)
    for x,y0 in zip(xs,ref):
     y1=torch.empty_like(y0);_EXT.orc4_run(dst,x,y1)
     if not torch.equal(y0.view(torch.int16),y1.view(torch.int16)):
      raw.copy_(keep);dst=None;break
    if dst is not None:
     bf["orc4"],bf["ores"]=dst,None
   else:
    for x,y0 in zip(xs,ref):
     y1=torch.empty_like(y0);_EXT.orc4_run(tile,x,y1)
     if not torch.equal(y0.view(torch.int16),y1.view(torch.int16)):
      tile=None;break
    bf["orc4"]=tile
 return state
_os6w2_bf_parent=bf_proj
def bf_proj(x,layer,st,n=None,side=False,out=None,ores_t1=False):
 if(not S43_ALL_OFF and ores_t1 and layer=="o" and out is None and st.get("orc4")is not None and x.dim()==2 and x.shape[0]==1 and x.shape[1]==1024 and x.is_contiguous()and(n is None or n==st["o"].shape[0])and int(os.environ.get("OS6_W2_ORC4",str(OS6_W2_ORC4)))):
  y=torch.empty((1,st["o"].shape[0]),dtype=torch.bfloat16,device=x.device);_EXT.orc4_run(st["orc4"],x,y);return y
 return _os6w2_bf_parent(x,layer,st,n,side,out,ores_t1)
_os6w2_kfn_parent=kernel_fn
def kernel_fn(data,state):
 if S43_ALL_OFF or _EXT is None:
  return _os6w2_kfn_parent(data,state)
 cfg=data["config"];bf,gate=state.get("bf")or{},state.get("c1g");bg=bf.get("bg")or{};c1g_on=bool(int(os.environ.get("OS6_W2_C1G",str(OS6_W2_C1G)))and gate is not None and cfg["tokens"]==1 and cfg["q_len"]==1 and 0<cfg["window"]<=2048 and int(cfg["page_size"])==1 and cfg["batch"]in DL_ATCX and not QP_AT1 and _DEV.get("sm90")and _DEV.get("pdl_cap")and DL_PDL and "qkv_gate1" in DL_BFM and bg.get("bfm_qkv_gate")is not None)
 if c1g_on:
  thr=int(os.environ.get("OS6_W2_C1G_THR",str(OS6_W2_C1G_THR)));_EXT.dl_bfm_set_gate(gate.data_ptr());_EXT.cx_set_gate(gate.data_ptr(),thr)
 try:
  return _os6w2_kfn_parent(data,state)
 finally:
  if c1g_on:
   _EXT.dl_bfm_set_gate(0);_EXT.cx_set_gate(0,0)
_s51_cliff_prep_parent=prepare
def prepare(weights):
 state=_s51_cliff_prep_parent(weights)
 if S51_HELD_OUT_GUARDS:
  sm=state.get("sm")
  if sm is not None and(not sm.get("sf6")or not sm.get("tiny_sf6")):
   dev=weights["w13"].device;sm["raw_w"]={"w13":weights["w13"],"w13_sf":weights["w13_sf"],"w13_gs":weights["w13_gs"],"w2":weights["w2"],"w2_sf":weights["w2_sf"],"w2_gs":weights["w2_gs"],"lut":torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.],dtype=torch.float32,device=dev),}
 return state
_C11_ON=0 if(S43_ALL_OFF or not S51_A94_PLUS_ORESC)else int(os.environ.get("D1F_V12_ON","1"))
_C11_MERGE_CUDA=r"""
namespace c11m {
constexpr int SPLITS = 256, SPLIT_FLOATS = 1056;
__device__ __forceinline__ float ex2a(float x) { float y; asm("ex2.approx.f32 %0,%1;" : "=f"(y) : "f"(x)); return y; }
__global__ __launch_bounds__(256, 1) void merge(const float* part, const unsigned short* qkv, const float* vsp, __nv_bfloat16* out) {
  __shared__ float sp[256], sacc[256], sred[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h = blockIdx.x, d = tid & 63, q = tid >> 6;
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  float gate = 0.f;
  if (tid < 64) {
    unsigned short g; asm volatile("ld.global.cg.u16 %0,[%1];" : "=h"(g) : "l"(qkv + 1280 + h * 64 + tid) : "memory");
    gate = __uint_as_float(uint32_t(g) << 16);
  }
  float vsc; asm volatile("ld.global.cg.f32 %0,[%1];" : "=f"(vsc) : "l"(vsp) : "memory");
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float m = __ldcg(part + tid * SPLIT_FLOATS + h), l = __ldcg(part + tid * SPLIT_FLOATS + 16 + h);
  float ov[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) ov[i] = __ldcg(part + (q + 4 * i) * SPLIT_FLOATS + 32 + h * 64 + d);
  float mx = m;
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) sred[warp] = mx;
  __syncthreads();
  mx = sred[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sred[w]);
  const float p = ex2a(m - mx);
  sp[tid] = p;
  float dl = l * p;
#pragma unroll
  for (int o = 16; o; o >>= 1) dl += __shfl_xor_sync(0xffffffffu, dl, o);
  if (lane == 0) sred[8 + warp] = dl;
  __syncthreads();
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 64; ++i) acc = fmaf(sp[q + 4 * i], ov[i], acc);
  sacc[q * 64 + d] = acc;
  __syncthreads();
  float o = 0.f;
  if (tid < 64) {
    float den = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) den += sred[8 + w];
    o = (sacc[d] + sacc[64 + d] + sacc[128 + d] + sacc[192 + d]) * (vsc / den);
    float ss = o * o;
#pragma unroll
    for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if (lane == 0) sred[16 + warp] = ss;
  }
  __syncthreads();
  if (tid < 64) {
    const float norm = rsqrtf((sred[16] + sred[17]) * (1.f / 64.f) + 1.e-5f);
    out[h * 64 + d] = __float2bfloat16(o * norm / (1.f + __expf(-gate)));
  }
}
}
void c11_merge_run(torch::Tensor part, torch::Tensor qkv, torch::Tensor vs, torch::Tensor out) {
  TORCH_CHECK(part.numel() >= c11m::SPLITS * c11m::SPLIT_FLOATS && out.numel() == 1024 && qkv.size(-1) == 2304, "c11_merge shapes");
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(16); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1]; attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = attr; cfg.numAttrs = dl_at_pdl;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, c11m::merge, part.data_ptr<float>(), (const unsigned short*)qkv.data_ptr(),
                                    vs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr()));
}
"""
_C11_MAXNREG=112
def _c11_once(src,old,new):
 assert src.count(old)==1,(old[:120],src.count(old));return src.replace(old,new,1)
_c11_sources_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_c11_sources_parent(srcs))
 if not _C11_ON:
  return out
 at=out["attention.cu"];b=at.rindex("template <",0,at.index("abfull_pipe_kernel(const __grid_constant__ Params p)"));e=at.rindex("template <",b,at.index("gather3_kernel(",b));old_pdl="#if defined(ATTN_LAYER_PDL)\nDL_LAYER_PDL_WAIT();\n#endif\nconstexpr int QITER";new_pdl=("#if defined(ATTN_LAYER_PDL)\nDL_LAYER_PDL_WAIT();\n#endif\n" "if constexpr (AB_MODE >= 2) { if (threadIdx.x == 0) DL_PDL_TRIGGER_ONLY(); }\n" "constexpr int QITER");ab=_c11_once(at[b:e],old_pdl,new_pdl);out["attention.cu"]=at[:b]+ab+at[e:]+_C11_MERGE_CUDA;bf=out["bfm_small.cu"];i=bf.index("namespace bfm_core_2 {");j=bf.index("static int os1_bfm_prewait",i);seg=bf[i:j];k=seg.index("template<int M,int K,int C,int ROW,int WARPS,int D,int CODEC,int HEADER,int XMODE,int RED,bool ROUTER,bool TRACE");k_end=seg.index("{",seg.index("void kernel(P p)",k))+1
 if "if constexpr(!PREWAIT){DL_BFM_ENTRY();}" in seg[k_end:k_end+50]:
  k_end=seg.index("}",k_end)+1
 actual_head=seg[k:k_end];end=seg.rindex("}\n}\n");body=seg[k:end+2];new_head=("template<int M,int K,int C,int ROW,int WARPS,int D,int CODEC,int HEADER,int XMODE,int RED,bool ROUTER,bool TRACE,bool PREWAIT=false>\n" "__global__ __maxnreg__(%d) void kernel_mr(P p){ if constexpr(PREWAIT){asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");}if constexpr(!PREWAIT){DL_BFM_ENTRY();}"%_C11_MAXNREG);mr=body.replace(actual_head,new_head,1);pw="if constexpr(PREWAIT){asm volatile(\"membar.cta;\" ::: \"memory\");DL_BFM_ENTRY();}";assert mr.count(pw)==1;mr=mr.replace(pw,"if constexpr(PREWAIT){asm volatile(\"membar.cta;\" ::: \"memory\");asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");}");seg=seg[:end+2]+mr+seg[end+2:];bf=bf[:i]+seg+bf[j:];old_call="auto fn=os1_bfm_prewait?bfm_core_2::kernel<1,1024,1,64,16,1,3,0,2,0,0,0,true>:";new_call="auto fn=os1_bfm_prewait?bfm_core_2::kernel_mr<1,1024,1,64,16,4,3,0,2,0,0,0,true>:";bf=_c11_once(bf,old_call,new_call);out["bfm_small.cu"]=bf;return out
if _C11_ON:
 AT_CPP_SRC+="void c11_merge_run(torch::Tensor part,torch::Tensor qkv,torch::Tensor vs,torch::Tensor out);\n";EXT_FUNCTIONS+=["c11_merge_run"]
_c11_attention_parent=at_attention
def at_attention(qkv,data,cfg,st):
 c11_rt=_C11_ON and int(os.environ.get("S51_A94_PLUS_ORESC",str(S51_A94_PLUS_ORESC)))and int(os.environ.get("D1F_V12_ON","1"))
 if not(c11_rt and cfg["batch"]==1 and cfg["q_len"]==1 and not cfg["window"]and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["head_dim"]==64 and not float(cfg["rope_theta"]or 0.)and qkv.shape[-1]==2304 and _DEV.get("sm90")):
  return _c11_attention_parent(qkv,data,cfg,st)
 qkv=qkv.contiguous();pt=data["page_table"]
 if not pt.is_contiguous():
  pt=pt.contiguous()
 need=int(_EXT.attn_workspace_floats(1,256,1));ws=st["ws"]if st["ws"].numel()>=need else torch.empty(need,dtype=torch.float32,device=qkv.device);ctr=st["ctr"]if st["ctr"].numel()>=2 else torch.zeros(2,dtype=torch.int32,device=qkv.device);out=torch.empty((1,1,1024),dtype=torch.bfloat16,device=qkv.device);_EXT.attn_run(qkv,data["seq_lens"],data["cache_loc"],pt,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,ctr,st["ones32"],st["tl"],1,1,16,2,cfg["page_size"],0,0.,float(cfg["qk_scale_factor"]),float(cfg["sm_scale"]),1,256,-1);_EXT.c11_merge_run(ws,qkv,data["v_scale"],out);return out.view(1,1024)
def _ng183_partial_bounds(src):
 ns=src.index("namespace s9lq {");shared=src.index("__shared__ volatile int f1_last[2];",ns);begin=src.index("__device__ __forceinline__ void tile_end(",shared);assert "unsigned* tcnt" in src[begin:src.index("{",begin)];return begin,src.index("if (id.phase == 0) {",begin)
_v17_orig_s9_source=_h17c_s9_source
def _h17c_s9_source(src):
 full=_v17_orig_s9_source(src)
 if S43_ALL_OFF or not S51_A99_V17_BF16X2:
  return full
 begin,end=_ng183_partial_bounds(full);part=full[begin:end];old="float* pp = args.part + (size_t)pslot * PART_FLOATS;";new="unsigned* pp = reinterpret_cast<unsigned*>(args.part) + (size_t)pslot * PART_FLOATS;";assert part.count(old)==1;part=part.replace(old,new,1)
 for row,a,b in(("tok",0,2),("tok + 1",1,3)):
  idx=row if row=="tok" else "("+row+")";old=f"if ({row} < n) {{ red_add_f32(pp + {idx} * 16 + g, acc[nt][{a}]); red_add_f32(pp + {idx} * 16 + g + 8, acc[nt][{b}]); }}";new=f"""if ({row} < n) {{
const __nv_bfloat162 packed = __floats2bfloat162_rn(acc[nt][{a}], acc[nt][{b}]);
const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"
    :: "l"(pp + {idx} * 8 + g), "r"(bits) : "memory");
}}""";assert part.count(old)==1,old;part=part.replace(old,new,1);old=f"if ({row} < n) {{ acc[nt][{a}] = atomicExch(pp + {idx} * 16 + g, 0.f); acc[nt][{b}] = atomicExch(pp + {idx} * 16 + g + 8, 0.f); }}";new=f"""if ({row} < n) {{
const unsigned bits = atomicExch(pp + {idx} * 8 + g, 0u);
const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
acc[nt][{a}] = pair.x; acc[nt][{b}] = pair.y;
}}""";assert part.count(old)==1,old;part=part.replace(old,new,1)
 assert part.count("consumer_bar();")==2;assert part.count("atom_add_acq_rel(")==1;assert "if (!old) return;" in part;return full[:begin]+part+full[end:]
_s51_w10_prep_c1_parent=_s43b_prep_c1
def _s43b_prep_c1(srcs):
 out=_s51_w10_prep_c1_parent(srcs)
 if not S43_ALL_OFF and S51_W10_ROPE_PTX:
  ptx='__device__ __forceinline__ void rope_sincos_ptx(float a,float*sn,float*cs){const double k=rint((double)a*0.15915494309189535);const float r=(float)fma(-k,6.283185307179586,(double)a);asm("sin.approx.f32 %0, %1;":"=f"(*sn):"f"((float)r));asm("cos.approx.f32 %0, %1;":"=f"(*cs):"f"((float)r));}\n';anc="#include <cstdlib>\n"
  for k in("attention_s1.cu","attention_s2.cu"):
   if k in out and anc in out[k]:
    out[k]=re.sub(r"\bsincosf\(","rope_sincos_ptx(",out[k].replace(anc,anc+ptx,1))
 return out
P4_V1S_CARRY=0 if(S43_ALL_OFF or not S51_A111_V1S_CARRY)else int(os.environ.get("P4_V1S_CARRY","1"))
def _a111_v1s_carry(src):
 if not P4_V1S_CARRY:
  return src
 a=src.index("template <int PH, bool JOINED, bool EARLY");b=src.index("__global__ void __launch_bounds__(256, 2) tiny_phase8_joined(",a);d=src[a:b]
 for x,y in(("int P8M = 0>","int P8M = 0, bool C = (P8M == 1)>"),("int last_e = -1;","int last_e = -1, ce = 0, cn = 0, cr = 0; const uint8_t* cw = args.bank;"),("const int e = t_slot_e[sl];\nconst uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;","const int e = t_slot_e[sl]; if constexpr(C){ce=e;cn=t_cnt[e];cr=t_off[e];}\nconst uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES; if constexpr(C)cw=p;"),("const int e = t_slot_e[sl], n = t_cnt[e], route0 = t_off[e];","if constexpr(C){if(r!=begin&&st==0){ce=t_slot_e[sl];cn=t_cnt[ce];cr=t_off[ce];}}\nconst int e=C?ce:t_slot_e[sl], n=C?cn:t_cnt[e], route0=C?cr:t_off[e];"),("const uint8_t* next_weights = args.bank;\nif (r + 1 < end) {\nconst int next = r + 1;\nconst int next_sl = next / (PH ? STRIPS_B : STRIPS_A);\nconst int next_st = next % (PH ? STRIPS_B : STRIPS_A);\nconst int next_e = t_slot_e[next_sl];\nnext_weights += ((size_t)next_e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + next_st * 2) * ITEM_BYTES;\n}","const uint8_t* next_weights = C ? (cw + 2 * ITEM_BYTES) : args.bank;\nif constexpr(C){if(r+1<end&&st+1==(PH?STRIPS_B:STRIPS_A)){const int ne=t_slot_e[sl+1];next_weights=args.bank+((size_t)ne*EXPERT_ITEMS+(PH?ITEMS_A:0))*ITEM_BYTES;}cw=next_weights;}else if(r+1<end){\nconst int next = r + 1, next_sl = next / (PH ? STRIPS_B : STRIPS_A), next_st = next % (PH ? STRIPS_B : STRIPS_A), next_e = t_slot_e[next_sl];\nnext_weights += ((size_t)next_e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + next_st * 2) * ITEM_BYTES;\n}"),):
  assert d.count(x)==1,x[:60];d=d.replace(x,y,1)
 return src[:a]+d+src[b:]
_a111_cp=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 o=dict(_a111_cp(srcs))
 if not(S37_ALL_OFF or not OS8_V1S_P4):
  o["moe_tiny_s20.cu"]=_a111_v1s_carry(o["moe_tiny_s20.cu"])
 return o
S9LQ_PRE_K=int(os.environ.get("S9LQ_PRE_K","2"))
_s51_s9_prek_parent=_h17c_s9_source
def _h17c_s9_source(src):
 full=_s51_s9_prek_parent(src)
 if S43_ALL_OFF or not S51_A96_S9LQ_PREK or "namespace s9lq {" not in full:
  return full
 ns_pos=full.index("namespace s9lq {");head,part=full[:ns_pos],full[ns_pos:];p1_old="if ((args.mode & (1 << 30)) && (args.mode_hi & 4096)) DL_PDL_ENTRY();";p1_new="const int pre_k = ((args.mode & (1 << 30)) && (args.mode_hi & 4096)) ? ((args.mode_hi >> 24) & 7) : 0;\nif ((args.mode & (1 << 30)) && (args.mode_hi & 4096) && !(pre_k && warp == NWARP)) DL_PDL_ENTRY();";assert part.count(p1_old)==1;part=part.replace(p1_old,p1_new,1);p2_old="int w_slot = -1, rdy_slot = -1, rows_slot = -1;\nSlot wsl{};\nuint32_t rdy_mask = 0;";p2_new="""int w_slot = -1, rdy_slot = -1, rows_slot = -1;
Slot wsl{};
int pre_n = 0;
#if MOE_TMA
if (pre_k) {
  const int rp = __shfl_sync(0xffffffffu, nxt, 0);
  if (rp < S.nranges) {
    const int cp = range_first_code(S, rp);
    const ItemId dp = decode_code(S, cp);
    wsl = decode_slot(S, dp.slot); w_slot = dp.slot;
    const uint8_t* wsp = args.bank + ((size_t)wsl.e * EXPERT_ITEMS + (dp.phase ? ITEMS_A : 0) + (size_t)dp.rt * KCH + dp.kc) * ITEM_BYTES;
    pre_n = min(min(pre_k, stages), range_size(S, cp));
    if (lane == 0) {
      for (int i = 0; i < pre_n; ++i) {
        stage_code[i] = cp + i;
        mbar_arrive_expect_tx(full0 + 8 * i, PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));
        if (!skip_w)
          for (int sub = 0; sub < PAIR; ++sub)
            tma_load_1d_hint(smem_u32(smem + i * STAGE) + sub * (STAGE / PAIR), wsp + (size_t)(i * PAIR + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * i, pol);
      }
    }
    __syncwarp();
  }
  DL_PDL_ENTRY();
}
#else
if (pre_k) DL_PDL_ENTRY();
#endif
uint32_t rdy_mask = 0;""";assert part.count(p2_old)==1;part=part.replace(p2_old,p2_new,1);p3_old="""#if MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8
if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
const uint32_t early_sbase = smem_u32(smem + s * STAGE);
if (smp_issue) {
stage_code[s] = code0 + i0;
mbar_arrive_expect_tx(full0 + 8 * s,
PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));
if (!skip_w)
for (int sub = 0; sub < PAIR; ++sub)
tma_load_1d_hint(early_sbase + sub * (STAGE / PAIR),
wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
}
__syncwarp();
#endif""";p3_new="""#if MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8
if (rnd > 0 && pre_n == 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
const uint32_t early_sbase = smem_u32(smem + s * STAGE);
if (smp_issue && pre_n == 0) {
stage_code[s] = code0 + i0;
mbar_arrive_expect_tx(full0 + 8 * s,
PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));
if (!skip_w)
for (int sub = 0; sub < PAIR; ++sub)
tma_load_1d_hint(early_sbase + sub * (STAGE / PAIR),
wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
}
__syncwarp();
#endif""";assert part.count(p3_old)==1;part=part.replace(p3_old,p3_new,1);p4_old="const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0);";p4_new="const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0) || i < pre_n;";assert part.count(p4_old)==1;part=part.replace(p4_old,p4_new,1);p5_old="""if (smp_issue && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0)) {
mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);""";p5_new="""if (smp_issue && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0) && i >= pre_n) {
mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);""";assert part.count(p5_old)==1;part=part.replace(p5_old,p5_new,1);p6_old="""wsrc += (size_t)PAIR * ITEM_BYTES;
rsrc += PAIR * rstep;
if (++s == stages) { s = 0; ++rnd; }
}
}
if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);""";p6_new="""wsrc += (size_t)PAIR * ITEM_BYTES;
rsrc += PAIR * rstep;
if (++s == stages) { s = 0; ++rnd; }
}
pre_n = 0;
}
if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);""";assert part.count(p6_old)==1;part=part.replace(p6_old,p6_new,1);p1_ci="""const uint32_t lb1 = st + o.lb1, lb4 = st + o.lb4, lb2 = st + o.lb2;
uint32_t bq[4];
{
const uint4 cw = sdq_lds<0>(st + o.code);
const uint4 sw = sdq_lds<0>(st + o.scale);""";p1_ci_new="""const uint32_t lb1 = st + o.lb1, lb4 = st + o.lb4, lb2 = st + o.lb2;
uint32_t bq[4];
uint4 cw, sw;
{
cw = sdq_lds<0>(st + o.code);
sw = sdq_lds<0>(st + o.scale);""";assert part.count(p1_ci)==1;part=part.replace(p1_ci,p1_ci_new,1);p2_mid="""dequant8(word_of(cw, 3), word_of(sw, 3), a);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
}
}
{
const uint4 cw = sdq_lds<512>(st + o.code);
const uint4 sw = sdq_lds<16>(st + o.scale);""";p2_mid_new="""dequant8(word_of(cw, 3), word_of(sw, 3), a);
cw = sdq_lds<512>(st + o.code);
sw = sdq_lds<16>(st + o.scale);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
}
}
{""";assert part.count(p2_mid)==1;part=part.replace(p2_mid,p2_mid_new,1);return head+part
_s51_orig_cjq_stream=_CjqFold.s9me_stream
def _s51_cjq_s9me_stream(self,*args):
 if not S43_ALL_OFF and int(os.environ.get("S51_A96_S9LQ_PREK",str(S51_A96_S9LQ_PREK))):
  a=list(args);pre_val=int(os.environ.get("S9LQ_PRE_K",str(S9LQ_PRE_K)));a[21]=int(a[21])|((pre_val&7)<<56);return _s51_orig_cjq_stream(self,*a)
 return _s51_orig_cjq_stream(self,*args)
_CjqFold.s9me_stream=_s51_cjq_s9me_stream
_A123_ON=0 if(S43_ALL_OFF or not S51_A123_D16_BND)else int(os.environ.get("A123_D16_ON","1"))
_A123_B1_MODE=int(os.environ.get("A123_B1_MODE","1"))
_A123_B2_MODE=int(os.environ.get("A123_B2_MODE","1"))
_a123_bnd_parent=_boundary
def _boundary(mod,stream:torch.Tensor,branch:torch.Tensor,want_router:bool,early:bool=False,use_own:bool=True,prefetch_gate:bool=True,pf_zero=None):
 global DL_BNDX
 if not S43_ALL_OFF and not S37_ALL_OFF and _A123_ON and int(branch.shape[0])==16 and use_own:
  is_b1=bool(early or pf_zero is not None);mode=_A123_B1_MODE if is_b1 else(_A123_B2_MODE if not want_router else 0)
  if mode in(1,2):
   saved=DL_BNDX;DL_BNDX=3 if mode==1 else 4
   try:
    return _s33_boundary_parent(mod,stream,branch,want_router,True,use_own,prefetch_gate,pf_zero)
   finally:
    DL_BNDX=saved
 return _a123_bnd_parent(mod,stream,branch,want_router,early,use_own,prefetch_gate,pf_zero)
A125_KPAIR=0 if(S43_ALL_OFF or not S51_A125_HARVEST)else int(os.environ.get("A125_KPAIR","1"))
A125_KPAIR_V32=0 if(S43_ALL_OFF or not S51_A125_HARVEST)else int(os.environ.get("A125_KPAIR_V32","0"))
A125_WDO_PMIX=0 if(S43_ALL_OFF or not S51_A125_HARVEST)else int(os.environ.get("A125_WDO_PMIX","1"))
A118_WDON_R92=0 if(S43_ALL_OFF or not S51_A118_ANOM)else int(os.environ.get("A118_WDON_R92","0"))
def _a125_patch_vkb_kpair(source):
 a=source.index("namespace verifykb_m218 {");k=source.index("template<bool PAGE1,bool TP8,int FA=0,bool EVF=false,bool V32=false,int VKB_OPT=1>",a);b=source.index("\ntemplate<bool REUSE_META",k);part=source[k:b];assert part.count("void kernel(")==1;part=part.replace("void kernel(","void kpair16_kernel(",1)
 for old,new,n in(("(c>>2)*8192+key0*64+((c&3)^((key0>>1)&3))*16","key0*128+((c^(key0&7))*16)",2),("kd+it*1024","kd+it*2048",3),("(c>>2)*8192+key*64+((c&3)^((key>>1)&3))*16","key*128+((c^(key&7))*16)",1),("hp*8192+key*64+(cc^((key>>1)&3))*16","key*128+((c^(key&7))*16)",1),("sm+slot_*32768+hp*8192","sm+slot_*32768+hp*64",2),("ds[st]=desc8(kb)+uint64_t(2*st)","ds[st]=desc(kb)+uint64_t(2*st)",2),):
  assert part.count(old)==n,(old,part.count(old),n);part=part.replace(old,new)
 source=source[:b]+"\n"+part+source[b:]
 for v32_lit in("false","true"):
  old_attr=f"C10_CUDA_CHECK(cudaFuncSetAttribute(verifykb_m218::kernel<true,true,1,true,{v32_lit},1>,cudaFuncAttributeMaxDynamicSharedMemorySize,verifykb_m218::SMEM_BYTES));";assert source.count(old_attr)==1,old_attr;source=source.replace(old_attr,old_attr+"\n    "+old_attr.replace("::kernel<","::kpair16_kernel<"),1)
 old_launch="if(page==1 && hkv==2 && hq==16) {";assert source.count(old_launch)==1;sel=("  if(p.units==16 && entry==reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,true,false,1>)) entry=reinterpret_cast<void*>(verifykb_m218::kpair16_kernel<true,true,1,true,false,1>);\n"+("  else if(p.units==32 && entry==reinterpret_cast<void*>(verifykb_m218::kernel<true,true,1,true,true,1>)) entry=reinterpret_cast<void*>(verifykb_m218::kpair16_kernel<true,true,1,true,true,1>);\n  " if A125_KPAIR_V32 else "  "));return source.replace(old_launch,sel+old_launch,1)
_a125_comp_parent=_comp_c1_srcs
def _comp_c1_srcs(srcs):
 out=dict(_a125_comp_parent(srcs))
 if A125_KPAIR and not S33_ALL_OFF and not S37_ALL_OFF:
  out["attention.cu"]=_a125_patch_vkb_kpair(out["attention.cu"])
 return out
_A125_WDO_PAIRS=(("const bool skip_w = (args.mode & 2) != 0;","constexpr bool skip_w = false;"),("const int grab_k = ((args.mode >> 20) & 15) ? ((args.mode >> 20) & 15) : 2;","constexpr int grab_k = 1;"),("const bool bitem = !(args.mode_hi & 4);","constexpr bool bitem = true;"),("const int claim0 = ((args.mode >> 2) & 1) ? args.grid : 0;","const int claim0 = args.grid;"),("const int slot = S.mix ? r % n : r / S.ra, off = S.mix ? r / n : r - slot * S.ra;","const int slot = r % n, off = r / n;"),("const int slot = S.mix ? q % nm : q / S.rb, off = S.mix ? q / nm : q - slot * S.rb;","const int slot = q % nm, off = q / nm;"),("const int ts = S.mix ? o0 % S.ntail : o0 / S.rbt, off = S.mix ? o0 / S.ntail : o0 - ts * S.rbt;","const int ts = o0 % S.ntail, off = o0 / S.ntail;"),)
_a125_os4_sources_parent=_os4_sources
def _os4_sources():
 srcs,bind=_a125_os4_sources_parent()
 if A125_WDO_PMIX and not S33_ALL_OFF and not S37_ALL_OFF:
  srcs=dict(srcs)
  for k in("wdo1.cu","wdon.cu"):
   s=srcs[k]
   for old,new in _A125_WDO_PAIRS:
    assert s.count(old)==1,(k,old,s.count(old));s=s.replace(old,new,1)
   srcs[k]=s
 if A118_WDON_R92 and not S33_ALL_OFF and not S37_ALL_OFF and "wdon.cu" in srcs:
  srcs=dict(srcs);_wb="__global__ void __launch_bounds__(THREADS, MOE_TINY ? 2 : MF_CTA_MIN) moe_stream_kernel";assert srcs["wdon.cu"].count(_wb)==1;srcs["wdon.cu"]=srcs["wdon.cu"].replace(_wb,"__global__ void __maxnreg__(92) moe_stream_kernel",1)
 return srcs,bind
