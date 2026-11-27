# okc: problem=muse_prefill_layer
"""Muse Spark decoder layer (prefill) on one H200: SGLang's pipeline (cuBLAS dense GEMMs, FA3,
SGLang's fused norm/routing kernels), with the routed experts replaced by a Hopper W4A16 grouped
GEMM: NVFP4 weights are repacked once in prepare() into a per-thread layout, dequantized in
registers and fed to wgmma as the A operand; each expert's tokens (sorted, pre-swizzled) are the
B operand. GEMM1 fuses SiLU(gate) * up; a combine kernel applies the post-expert norm and the
routing weights."""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn

from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# FA3 runs on a contiguous copy of the attended KV rows on full layers and on sliding layers from this many tokens.
CONTIG_KV_MIN_TOKENS_SLIDING = 2048
# Up to this many tokens the router's hi/lo GEMMs ride along the pooler GEMM (one GEMM, fp32 output).
FUSED_ROUTER_MAX_TOKENS = 2000
# Up to this many tokens qkv_prologue and gather_kv are fused into a single kernel; above this,
# a separate gather_kv pass after qkv_prologue keeps kc/vc hot in L2 right before attention.
FUSED_QPG_MAX_TOKENS = 4096
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


# ==== DENSE LT BEGIN ====
import ctypes as C
import torch

class Algo(C.Structure):
    _fields_=[('data',C.c_uint64*8)]
class Result(C.Structure):
    _fields_=[('algo',Algo),('workspace',C.c_size_t),('state',C.c_int),('waves',C.c_float),('reserved',C.c_int*4)]

def _check(status):
    if status: raise RuntimeError(f'cuBLASLt status {status}')

class Lt:
    def __init__(self,device='cuda',workspace_bytes=32*2**20):
        self.lib=C.CDLL('libcublasLt.so.13')
        vp=C.c_void_p; i=C.c_int; sz=C.c_size_t
        sig={
            'cublasLtCreate':[C.POINTER(vp)],
            'cublasLtMatmulDescCreate':[C.POINTER(vp),i,i],
            'cublasLtMatmulDescSetAttribute':[vp,i,vp,sz],
            'cublasLtMatrixLayoutCreate':[C.POINTER(vp),i,C.c_uint64,C.c_uint64,C.c_int64],
            'cublasLtMatmulPreferenceCreate':[C.POINTER(vp)],
            'cublasLtMatmulPreferenceSetAttribute':[vp,i,vp,sz],
            'cublasLtMatmulAlgoGetHeuristic':[vp,vp,vp,vp,vp,vp,vp,i,C.POINTER(Result),C.POINTER(i)],
            'cublasLtMatmul':[vp,vp,vp,vp,vp,vp,vp,vp,vp,vp,vp,vp,C.POINTER(Algo),vp,sz,vp],
            'cublasLtMatmulAlgoCheck':[vp,vp,vp,vp,vp,vp,C.POINTER(Algo),C.POINTER(Result)],
            'cublasLtMatrixLayoutDestroy':[vp],
            'cublasLtMatmulDescDestroy':[vp],
            'cublasLtMatmulPreferenceDestroy':[vp],
        }
        for name,args in sig.items():
            fn=getattr(self.lib,name); fn.argtypes=args; fn.restype=i
        self.handle=vp(); _check(self.lib.cublasLtCreate(C.byref(self.handle)))
        self.work=torch.empty(workspace_bytes,dtype=torch.uint8,device=device)
        self.alpha=C.c_float(1.); self.beta=C.c_float(0.)
        self.pref=vp(); _check(self.lib.cublasLtMatmulPreferenceCreate(C.byref(self.pref)))
        ws=C.c_size_t(workspace_bytes)
        _check(self.lib.cublasLtMatmulPreferenceSetAttribute(self.pref,1,C.byref(ws),C.sizeof(ws)))
        reduction=C.c_uint32(2)  # split-K reductions must accumulate in FP32
        _check(self.lib.cublasLtMatmulPreferenceSetAttribute(self.pref,3,C.byref(reduction),C.sizeof(reduction)))

    def plan(self,m,n,k,layout='nk',fp32=False):
        return Plan(self,m,n,k,layout,fp32)

class Plan:
    def __init__(self,lt,m,n,k,layout,fp32):
        self.lt=lt; self.m=m; self.n=n; self.k=k
        self.fp32=fp32; self.layout=layout; self.algo=None
        vp=C.c_void_p
        self.desc=vp(); _check(lt.lib.cublasLtMatmulDescCreate(C.byref(self.desc),68,0))
        trans=C.c_int(1 if layout=='nk' else 0)
        _check(lt.lib.cublasLtMatmulDescSetAttribute(self.desc,3,C.byref(trans),C.sizeof(trans)))
        def desc(dtype,rows,cols,ld):
            x=vp(); _check(lt.lib.cublasLtMatrixLayoutCreate(C.byref(x),dtype,rows,cols,ld)); return x
        self.a=desc(14,k,n,k) if layout=='nk' else desc(14,n,k,n)
        self.b=desc(14,k,m,k)
        self.c=desc(0 if fp32 else 14,n,m,n)

    def candidates(self,count=32):
        r=(Result*count)(); num=C.c_int()
        l=self.lt
        _check(l.lib.cublasLtMatmulAlgoGetHeuristic(l.handle,self.desc,self.a,self.b,self.c,self.c,l.pref,count,r,C.byref(num)))
        return [(Algo.from_buffer_copy(r[j].algo),r[j].workspace,r[j].waves) for j in range(num.value) if r[j].state==0]

    def compatible(self,algo):
        r=Result(); l=self.lt
        status=l.lib.cublasLtMatmulAlgoCheck(l.handle,self.desc,self.a,self.b,self.c,self.c,C.byref(algo),C.byref(r))
        return status==0 and r.state==0 and r.workspace<=l.work.numel()

    def run(self,x,w,out=None,algo=None):
        if out is None:
            out=torch.empty((self.m,self.n),dtype=torch.float32 if self.fp32 else torch.bfloat16,device=x.device)
        l=self.lt
        a=algo or self.algo
        _check(l.lib.cublasLtMatmul(l.handle,self.desc,C.byref(l.alpha),w.data_ptr(),self.a,
            x.data_ptr(),self.b,C.byref(l.beta),out.data_ptr(),self.c,out.data_ptr(),self.c,
            C.byref(a) if a is not None else None,l.work.data_ptr(),l.work.numel(),torch.cuda.current_stream().cuda_stream))
        return out

    def __del__(self):
        try:
            for d in (self.a,self.b,self.c): self.lt.lib.cublasLtMatrixLayoutDestroy(d)
            self.lt.lib.cublasLtMatmulDescDestroy(self.desc)
        except Exception: pass

_LARGE_DENSE_ALGO = (124554051650, 4294967331, 0, 844424930131969, 558779540176897, 60129542158, 292058693646, 0)
_QKV_LARGE_ALGO = (103079215170, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646, 0)


def _dense_gemm(x, state, name):
    """One plan for the whole large-token range; cuBLASLt validates every concrete shape."""
    w = state["dense"][name]
    min_t = 2048 if name == "o" else (16000 if name == "qkv_gate" else (10000 if name == "pooler" else 8192))
    if x.shape[0] < min_t:
        return _gemm(x, w)
    lt = state["dense_lt"]
    key = (x.shape[0], w.shape[0], w.shape[1])
    if key not in state["dense_plans"]:
        plan = lt.plan(*key, layout="kn")
        target = _QKV_LARGE_ALGO if name == "qkv_gate" else _LARGE_DENSE_ALGO
        algo = Algo((C.c_uint64 * 8)(*target))
        plan.algo = algo if plan.compatible(algo) else plan.candidates(1)[0][0]
        state["dense_plans"][key] = plan
    return state["dense_plans"][key].run(x, state["dense_t"][name])
# ==== DENSE LT END ====


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate




# ==== MOE BEGIN ====


def _wgmma_rs(n):
    nacc = n // 2
    outs = ", ".join(f"%{i}" for i in range(nacc))
    a0 = ", ".join(f"%{nacc + i}" for i in range(4))
    a1 = ", ".join(f"%{nacc + 4 + i}" for i in range(4))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return f"""
DEVI void wgmma_rs_n{n}(float* d, const uint32_t* a0, const uint32_t* a1, uint32_t desc_lo, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 10}, 0;\\n"
    "wgmma.fence.sync.aligned;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{a0}}}, %{nacc + 8}, p, 1, 1, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{a1}}}, %{nacc + 9}, 1, 1, 1, 0;\\n"
    "wgmma.commit_group.sync.aligned;\\n}}\\n"
    : {cons}
    : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]),
      "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "l"(pack_desc_b(desc_lo)), "l"(pack_desc_b(desc_lo + 2)), "r"(scale_d) : "memory");
}}
"""


BN_LIST = (32, 64, 96, 128, 160, 192, 224, 256)  # wgmma N variants (a tile's token count rounded up to one of these); with
# more than 5, ptxas serializes the wgmmas (C7512). N = 16 would not help: such tiles are dequant-bound.
INFO_SIZE = 99 + 66  # see INFO_* in the CUDA source

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
DEVI uint32_t elect_one() {
  uint32_t pred = 0;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.b32 %0, 1, 0, p;\n}\n" : "=r"(pred));
  return pred;
}
DEVI int atomic_inc_1(int* p) {
  int old;
  asm volatile("atom.global.gpu.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}
#ifndef DBG_MODE
#define DBG_MODE 0
#endif
typedef __nv_bfloat16 bf16;
typedef __nv_bfloat162 bf162;

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p) & 0x00ffffffu; }
#ifdef DBG_TS
__device__ unsigned long long g_ts[132 * 16];
DEVI unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TS(i) g_ts[blockIdx.x * 16 + (i)] = gtimer()
#else
#define TS(i)
#endif
#ifdef DBG_TR
// per-tile trace: [cta][64 tiles][tile, ncols, t_start, t_mainloop_end, t_epilogue_end, 0, 0, 0]
__device__ unsigned long long g_tr[132 * 64 * 8];
DEVI unsigned long long gtimer2() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TR(it, k, v) if (t == 0 && cw == 0 && (it) < 64) g_tr[(blockIdx.x * 64 + (it)) * 8 + (k)] = (v)
#else
#define TR(it, k, v)
#endif
DEVI void mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI bool mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(uint32_t bar, uint32_t ph) { while (!mbar_try(bar, ph)) {} }
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void bulk_reduce_add(float* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
               :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEVI void keep_u32(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEVI void stg128(void* p, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
DEVI void sts32(uint32_t a, float v) {
  asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
}
DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEVI void keep_f32(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
// Four 8x8 b16 matrices, transposed on the way: lane 8i + r gives the address of row r of matrix i.
DEVI void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI uint32_t pack_bf16(float lo, float hi) {
  bf162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI float fast_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEVI float silu_mul_half(float hg, float u) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hg));
  const float p = hg * u;
  return fmaf(p, t, p);
}

// K-major B tile, 128-byte rows, 128B swizzle, 8-row groups 1024 B apart.
DEVI uint64_t pack_desc_b(uint32_t lo) {
  uint2 u = make_uint2(lo, 0x40000040u);
  return *reinterpret_cast<uint64_t*>(&u);
}
DEVI uint32_t make_desc_lo(uint32_t addr) {
  uint32_t lo = ((addr & 0x3FFFFu) >> 4) | 0x10000u;
  return __shfl_sync(0xffffffffu, lo, 0);
}

WGMMA_DEFS

template <int BN> DEVI void wgmma_rs(float* d, const uint32_t* a0, const uint32_t* a1, uint32_t desc_lo, int scale_d);
WGMMA_SPECS

// 8 FP4 codes (repacked bit layout, see pack_fp4 in Python) -> 4 bf16x2 A fragments, times the
// rows' block scales. sw = bf16x2 (scale of row g, scale of row g + 8), each times 2^119.
DEVI void dequant8(uint32_t q, uint32_t sw, uint32_t* a) {
  uint32_t o0 = q & 0x81C081C0u;
  uint32_t o1 = (q << 3) & 0x81C081C0u;
  uint32_t o2 = (q << 6) & 0x81C081C0u;
  uint32_t o3 = (((q >> 8) & 0x006C006Cu) * 1057u) & 0x81C081C0u;
  bf162 s = *reinterpret_cast<bf162*>(&sw);
  bf162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  bf162 r0 = __hmul2(*reinterpret_cast<bf162*>(&o0), slo);
  bf162 r1 = __hmul2(*reinterpret_cast<bf162*>(&o1), shi);
  bf162 r2 = __hmul2(*reinterpret_cast<bf162*>(&o2), slo);
  bf162 r3 = __hmul2(*reinterpret_cast<bf162*>(&o3), shi);
  a[0] = *reinterpret_cast<uint32_t*>(&r0);
  a[1] = *reinterpret_cast<uint32_t*>(&r1);
  a[2] = *reinterpret_cast<uint32_t*>(&r2);
  a[3] = *reinterpret_cast<uint32_t*>(&r3);
}

constexpr int KSTEPS = 64;      // K = 4096 in steps of 64
// One m64 block's A data per k-step: 2048 B of FP4 codes, then 512 B of block scales as bf16 pairs.
constexpr int A_BLK = 2048 + 512;
constexpr int NSLOT = 4;        // Two pairs of A fragments, one committed pair may remain in flight.
constexpr int NGROUP = 8;      // tile order: n-tiles per group (see decode_tile)
// tokens per tile: 256 / WG_M (the accumulators are 128 registers per thread either way)
template <int WG_M> constexpr int bn_max() { return 256 / WG_M; }

// info (written by moe_align): [0..31] routes per local expert, [32..64] segment offsets (8-row padded),
// [65], [66] tile counters of the two GEMMs, [67..98] experts by decreasing route count.
constexpr int INFO_CNT = 0, INFO_OFF = 32, INFO_CTR = 65, INFO_ORDER = 67, INFO_SCRATCH = 99, INFO_TINY_CTR = 163;

struct TileSched {
  int prefix[33];   // tiles before the i-th expert in size order
  int cnt[32], off[32], tn[32], ntile[32], order[32];
  int mt;           // m-tiles per expert
};

// Smallest wgmma N variant (BN_LIST) >= n.
DEVI int round_n(int n) { return n <= 32 ? 32 : n <= 64 ? 64 : n <= 96 ? 96 : n <= 128 ? 128 : n <= 160 ? 160 : n <= 192 ? 192 : n <= 224 ? 224 : 256; }

// Called by all 32 lanes of one warp. An expert's c tokens are split into ceil(c / bn) n-tiles of
// (nearly) equal size tn, rounded up to an N variant.
template <int MT>
DEVI void sched_init(TileSched& ts, const int* info, int lane, int tiny_max) {
  const int e = info[INFO_ORDER + lane];
  const int raw_c = info[INFO_CNT + e];
  const int c = raw_c > tiny_max ? raw_c : 0;
  const int o = info[INFO_OFF + e];
  const int nt = (c + 255) >> 8;
  const int tn = (nt == 2) ? (c <= 320 ? 160 : c <= 384 ? 192 : c <= 448 ? 224 : 256)
               : (nt == 3 && c <= 576) ? 192 : 256;
  int incl = nt * MT;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  ts.order[lane] = e;
  ts.cnt[lane] = c;
  ts.off[lane] = o;
  ts.ntile[lane] = nt;
  ts.tn[lane] = tn;
  ts.prefix[lane] = incl - nt * MT;
  if (lane == 31) ts.prefix[32] = incl;
}

// tile -> expert, m-tile, first row, valid rows, wgmma N (multiple of 16)
template <int MT>
DEVI void decode_tile(const TileSched& ts, int tile, int& e, int& m_tile, int& row0, int& nvalid, int& ncols) {
  int i = 0;
  while (ts.prefix[i + 1] <= tile) ++i;
  const uint32_t local = (uint32_t)(tile - ts.prefix[i]);
  const int nt = ts.ntile[i];
  const int full = nt >> 3;
  const int g = (int)(local / (uint32_t)(NGROUP * MT));
  const int gs = g < full ? NGROUP : (nt & 7);
  const uint32_t within = local - (uint32_t)g * (uint32_t)(NGROUP * MT);
  const uint32_t mul = (gs == 8) ? 512u : (gs == 7) ? 586u : (gs == 6) ? 683u : (gs == 5) ? 820u : (gs == 4) ? 1024u : (gs == 3) ? 1366u : (gs == 2) ? 2048u : 4096u;
  m_tile = (int)((within * mul) >> 12);
  const int n_tile = (g << 3) + (int)within - m_tile * gs;
  row0 = ts.off[i] + n_tile * ts.tn[i];
  nvalid = min(ts.tn[i], ts.cnt[i] - n_tile * ts.tn[i]);
  ncols = round_n(nvalid);
  e = ts.order[i];
}

// k-steps per pipeline stage for a tile of width N (WG_M == 1): narrow tiles pack several k-steps into one
// stage so more bytes are in flight. Stage layout: A of the first k-step in the stage's A slot; the B tiles of
// all its k-steps from the start of the B slot (1024-B aligned), then the A of the other k-steps.
template <int N> constexpr int ksteps_per_stage() { return N <= 32 ? 4 : N <= 64 ? 2 : 1; }
DEVI int ksteps_per_stage_rt(int n) { return n <= 32 ? 4 : n <= 64 ? 2 : 1; }

template <int N, int WG_M, int STAGES, bool G1>
DEVI void consume_tile(float (&acc)[WG_M][128 / WG_M], uint32_t (&ring)[NSLOT][4], uint32_t& stage, uint32_t& phase,
                       uint32_t sA_addr, uint32_t sB_addr, uint32_t bar0, int cw, int t, int warp, int lane, int g) {
  constexpr int NBLK = 2 * WG_M;
  constexpr int A_STAGE = NBLK * A_BLK;
  constexpr int B_STAGE = bn_max<WG_M>() * 128;
  constexpr int KPS = WG_M == 1 ? ksteps_per_stage<N>() : 1;
  static_assert(KPS * N * 128 + (KPS - 1) * A_STAGE <= B_STAGE, "k-steps of a stage must fit in its B slot");
  uint32_t prev_stage = 0;
  #pragma unroll 1
  for (int ks0 = 0; ks0 < KSTEPS; ks0 += KPS) {
    mbar_wait(bar0 + 8 * stage, phase);
    if constexpr (!G1 && KPS > 1) {
      uint4 rc[WG_M], rs[WG_M];
      {
        const uint32_t sa0 = sA_addr + stage * A_STAGE;
        rc[0] = lds128(sa0 + cw * 2048 + t * 16);
        rs[0] = lds128(sa0 + NBLK * 2048 + cw * 512 + (warp * 8 + g) * 16);
      }
      #pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const int ks = ks0 + kk;
        const uint32_t desc_lo = make_desc_lo(sB_addr + stage * B_STAGE + kk * N * 128);
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int jj = j + u;
            const uint32_t sw = (jj == 0) ? rs[0].x : (jj == 1) ? rs[0].y : (jj == 2) ? rs[0].z : rs[0].w;
            const uint32_t q = (jj == 0) ? rc[0].x : (jj == 1) ? rc[0].y : (jj == 2) ? rc[0].z : rc[0].w;
            dequant8(q, sw, ring[jj]);
          }
          if (j == 2 && kk + 1 < KPS) {
            const uint32_t sa_next = sB_addr + stage * B_STAGE + KPS * N * 128 + kk * A_STAGE;
            rc[0] = lds128(sa_next + cw * 2048 + t * 16);
            rs[0] = lds128(sa_next + NBLK * 2048 + cw * 512 + (warp * 8 + g) * 16);
          }
          wgmma_rs<N>(acc[0], ring[j], ring[j + 1], desc_lo + 2 * j, (ks > 0 || j > 0) ? 1 : 0);
          wg_wait<1>();
          #pragma unroll
          for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int r = 0; r < 4; ++r) keep_u32(ring[(j + 2 + u) % NSLOT][r]);
          if (kk == 0 && j == 0 && ks0 > 0 && lane == 0) mbar_arrive(bar0 + 8 * (STAGES + prev_stage));
        }
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < KPS; ++kk) {
        const int ks = ks0 + kk;
        const uint32_t sa = kk == 0 ? sA_addr + stage * A_STAGE
                                    : sB_addr + stage * B_STAGE + KPS * N * 128 + (kk - 1) * A_STAGE;
        uint4 rc[WG_M];
        uint4 rs[WG_M];
        #pragma unroll
        for (int b = 0; b < WG_M; ++b) {
          const int blk = cw * WG_M + b;
          rc[b] = lds128(sa + blk * 2048 + t * 16);
          rs[b] = lds128(sa + NBLK * 2048 + blk * 512 + (warp * 8 + g) * 16);
        }
        const uint32_t desc_lo = make_desc_lo(sB_addr + stage * B_STAGE + kk * N * 128);
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int jj = j + u;
            const uint32_t sw = (jj == 0) ? rs[0].x : (jj == 1) ? rs[0].y : (jj == 2) ? rs[0].z : rs[0].w;
            const uint32_t q = (jj == 0) ? rc[0].x : (jj == 1) ? rc[0].y : (jj == 2) ? rc[0].z : rc[0].w;
            dequant8(q, sw, ring[jj]);
          }
          wgmma_rs<N>(acc[0], ring[j], ring[j + 1], desc_lo + 2 * j, (ks > 0 || j > 0) ? 1 : 0);
          wg_wait<1>();
          #pragma unroll
          for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int r = 0; r < 4; ++r) keep_u32(ring[(j + 2 + u) % NSLOT][r]);
          if (kk == 0 && j == 0 && ks0 > 0 && lane == 0) mbar_arrive(bar0 + 8 * (STAGES + prev_stage));
        }
      }
    }
    prev_stage = stage;
    if (++stage == STAGES) { stage = 0; phase ^= 1; }
  }
  wg_wait<0>();
  #pragma unroll
  for (int s = 0; s < NSLOT; ++s)
    #pragma unroll
    for (int r = 0; r < 4; ++r) keep_u32(ring[s][r]);
  #pragma unroll
  for (int b = 0; b < WG_M; ++b)
    #pragma unroll
    for (int i = 0; i < (N / 2) / WG_M; ++i) keep_f32(acc[b][i]);
  if (lane == 0) mbar_arrive(bar0 + 8 * (STAGES + prev_stage));
}

// One CTA tile: BM = 128 * WG_M weight rows (two consumer warpgroups, WG_M m64 blocks each) x up to BN_MAX tokens.
// A stage (64 k) = 2*WG_M blocks x [2048 B codes] then 2*WG_M x [256 B scales].
// G1: W13 rows interleaved gate/up per 8 rows; out = silu(gate) * up into the swizzled inter buffer.
// G2: W2; out = y [R_alloc, 4096] row-major.
// G2 also accumulates each output row's sum of squares of bf16(y * post_gain) into row_ss (zeroed by scatter_norm).
template <int WG_M, bool G1, int STAGES, bool L2_HINT = false>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ gs, const bf16* __restrict__ Bsrc,
    bf16* __restrict__ out, int* __restrict__ info, int R_alloc, const float* __restrict__ post_gain,
    float* __restrict__ row_ss) {
  constexpr int BM = 128 * WG_M;
  constexpr int MT = (G1 ? 8192 : 4096) / BM;
  constexpr int NBLK = 2 * WG_M;
  constexpr int A_STAGE = NBLK * A_BLK;
  constexpr int BN_MAX = bn_max<WG_M>();
  constexpr int B_STAGE = BN_MAX * 128;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ TileSched ts;
  __shared__ int2 s_tq[2];
  __shared__ __align__(8) uint64_t bars[2 * STAGES + 6];
  __shared__ int ep_meta[4][3];
  __shared__ __align__(16) float ep_ss[G1 ? 4 : 2 * BN_MAX];
  const uint32_t sB_addr = smem_u32(smem_raw);
  const uint32_t sA_addr = sB_addr + STAGES * B_STAGE;
  const uint32_t sStg_addr = sA_addr + STAGES * A_STAGE;
  uint8_t* sStg = smem_raw + (sStg_addr - sB_addr);
  const uint32_t bar0 = smem_u32(bars);
  auto full_bar = [&](int s) { return bar0 + 8 * s; };
  auto empty_bar = [&](int s) { return bar0 + 8 * (STAGES + s); };
  auto tq_full = [&](int s) { return bar0 + 8 * (2 * STAGES + s); };
  auto tq_empty = [&](int s) { return bar0 + 8 * (2 * STAGES + 2 + s); };
  auto ep_full = [&]() { return bar0 + 8 * (2 * STAGES + 4); };
  auto ep_empty = [&]() { return bar0 + 8 * (2 * STAGES + 5); };
  int* counter = info + INFO_CTR + (G1 ? 0 : 1);

  const int tid = threadIdx.x;
  if (tid == 0) TS(0);
#ifdef DBG_TR
  for (int i = tid; i < 64 * 8; i += blockDim.x) g_tr[blockIdx.x * 64 * 8 + i] = 0;
#endif
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full_bar(s), 1);
      mbar_init(empty_bar(s), 8);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(tq_full(s), 1);
      mbar_init(tq_empty(s), 8);
    }
    mbar_init(ep_full(), 8);
    mbar_init(ep_empty(), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int wgid = tid >> 7;

  if (wgid == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid < 32) {
      if constexpr (G1) pdl_wait();
      sched_init<MT>(ts, info, tid, (R_alloc <= 8192) ? 16 : 8);
      if (G1 && blockIdx.x == 0) info[INFO_SCRATCH + tid] = 0;
      __syncwarp();
      if (elect_one()) {
      const int total = ts.prefix[32];
      uint32_t stage = 0, phase = 0;
      uint64_t pol_first = 0, pol_last = 0, pol_norm = 0;
      if constexpr (L2_HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
        asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
      }
      for (int it = 0;; ++it) {
        const int tile = atomic_inc_1(counter);
        const int slot = it & 1;
        mbar_wait(tq_empty(slot), ((it >> 1) & 1) ^ 1);
        if (tile >= total) {
          ep_meta[it & 3][2] = -1;
          s_tq[slot] = make_int2(0, 0);
          mbar_arrive(tq_full(slot));
          if (!G1 && it == 0) pdl_wait();
          pdl_trigger();
          break;
        }
        int e, m_tile, row0, nvalid, ncols;
        decode_tile<MT>(ts, tile, e, m_tile, row0, nvalid, ncols);
        const uint64_t pol_a = L2_HINT ? ((ncols < 224) ? pol_first : pol_norm) : 0;
        ep_meta[it & 3][0] = m_tile;
        ep_meta[it & 3][1] = row0;
        ep_meta[it & 3][2] = nvalid;
        s_tq[slot] = make_int2(ncols, e);
        mbar_arrive(tq_full(slot));
        if (!G1 && it == 0) pdl_wait();
        const uint8_t* a_src = W + (size_t)(e * MT + m_tile) * KSTEPS * A_STAGE;
        const uint8_t* b_src = reinterpret_cast<const uint8_t*>(Bsrc) + (size_t)row0 * 128;
#if DBG_MODE == 3
        const uint32_t b_bytes = ncols * 64;
#else
        const uint32_t b_bytes = ncols * 128;
#endif
        const size_t b_step = (size_t)R_alloc * 128;
        if (ncols >= 96) {
          const uint32_t tx_bytes = A_STAGE + b_bytes;
          for (int ks = 0; ks < KSTEPS; ++ks) {
            const uint32_t fbar = full_bar(stage);
            mbar_wait(empty_bar(stage), phase ^ 1);
            mbar_expect_tx(fbar, tx_bytes);
            if constexpr (L2_HINT) {
              bulk_g2s_pol(sA_addr + stage * A_STAGE, a_src, A_STAGE, fbar, pol_a);
              bulk_g2s_pol(sB_addr + stage * B_STAGE, b_src, b_bytes, fbar, pol_last);
            } else {
              bulk_g2s(sA_addr + stage * A_STAGE, a_src, A_STAGE, fbar);
              bulk_g2s(sB_addr + stage * B_STAGE, b_src, b_bytes, fbar);
            }
            a_src += A_STAGE;
            b_src += b_step;
            if (++stage == STAGES) { stage = 0; phase ^= 1; }
          }
        } else {
          const int kps = ncols <= 32 ? 4 : 2;
          const uint32_t tx_bytes = kps * (A_STAGE + b_bytes);
          for (int ks0 = 0; ks0 < KSTEPS; ks0 += kps) {
            const uint32_t fbar = full_bar(stage);
            mbar_wait(empty_bar(stage), phase ^ 1);
            mbar_expect_tx(fbar, tx_bytes);
            #pragma unroll 1
            for (int kk = 0; kk < kps; ++kk) {
              const uint32_t a_dst = kk == 0 ? sA_addr + stage * A_STAGE
                                             : sB_addr + stage * B_STAGE + kps * b_bytes + (kk - 1) * A_STAGE;
              if constexpr (L2_HINT) {
                bulk_g2s_pol(a_dst, a_src, A_STAGE, fbar, pol_a);
                bulk_g2s_pol(sB_addr + stage * B_STAGE + kk * b_bytes, b_src, b_bytes, fbar, pol_last);
              } else {
                bulk_g2s(a_dst, a_src, A_STAGE, fbar);
                bulk_g2s(sB_addr + stage * B_STAGE + kk * b_bytes, b_src, b_bytes, fbar);
              }
              a_src += A_STAGE;
              b_src += b_step;
            }
            if (++stage == STAGES) { stage = 0; phase ^= 1; }
          }
        }
        if (it == 0) TS(2);
      }
      }
    } else if constexpr (G1) {
      if (tid >= 32 && tid < 64 && elect_one()) {
        for (int it = 0;; ++it) {
          mbar_wait(ep_full(), it & 1);
          const int m_tile = ep_meta[it & 3][0], row0 = ep_meta[it & 3][1], nvalid = ep_meta[it & 3][2];
          if (nvalid < 0) {
            bulk_wait0();
            break;
          }
          fence_proxy_async();
          bulk_s2g(reinterpret_cast<uint8_t*>(out) + ((size_t)m_tile * R_alloc + row0) * 128, sStg_addr, nvalid * 128);
          bulk_commit();
          bulk_wait_read0();
          mbar_arrive(ep_empty());
        }
      }
    } else {
      if (tid >= 32) {
        // Three producer warps reuse the output staging buffer while consumers compute the next tile.
        constexpr int ROWB = BM * 2, NCH = ROWB / 16, RPP = 96 / NCH;
        static_assert(NCH == 16, "G2 helpers use half-warps for 128-feature rows");
        const int ht = tid - 32, ch = ht % NCH, rin = ht / NCH;
        const uint32_t ep_ss_base = smem_u32(ep_ss);
        for (int it = 0;; ++it) {
          mbar_wait(ep_full(), it & 1);
          const int m_tile = ep_meta[it & 3][0], row0 = ep_meta[it & 3][1], nvalid = ep_meta[it & 3][2];
          if (nvalid < 0) break;
          const int npad = (nvalid + 7) & ~7;
          const uint32_t ep_ss_cur = ep_ss_base + (it & 1) * BN_MAX * sizeof(float);
          float gn[8];
          const float4* gp = reinterpret_cast<const float4*>(post_gain + m_tile * BM + ch * 8);
          const float4 ga = __ldg(gp), gb = __ldg(gp + 1);
          gn[0] = ga.x; gn[1] = ga.y; gn[2] = ga.z; gn[3] = ga.w;
          gn[4] = gb.x; gn[5] = gb.y; gn[6] = gb.z; gn[7] = gb.w;
          bf16* out_row = out + (size_t)(row0 + rin) * 4096 + m_tile * BM + ch * 8;
          uint32_t stg_row = sStg_addr + rin * ROWB + (ch << 4);
          keep_u32(stg_row);
          for (int rb = 0; rb < npad; rb += RPP) {
            const int r = rb + rin;
            float ss = 0.f;
            if (r < nvalid) {
              const uint4 v = lds128(stg_row ^ ((r & 7) << 4));
              const uint32_t w[4] = {v.x, v.y, v.z, v.w};
              uint32_t scaled[4];
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const float f0 = __uint_as_float(w[i] << 16) * gn[2 * i];
                const float f1 = __uint_as_float(w[i] & 0xFFFF0000u) * gn[2 * i + 1];
                ss = fmaf(f0, f0, fmaf(f1, f1, ss));
                scaled[i] = pack_bf16(f0, f1);
              }
              stg128(out_row, scaled[0], scaled[1], scaled[2], scaled[3]);
            }
            out_row += RPP * 4096;
            stg_row += RPP * ROWB;
            #pragma unroll
            for (int o = NCH / 2; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (ch == 0 && r < npad) sts32(ep_ss_cur + r * 4, ss);
          }
          fence_proxy_async();
          named_bar_sync(2, 96);
          if (ht < 32 && elect_one()) {
            mbar_arrive(ep_empty());
            if (it > 0) bulk_wait_read0();
            bulk_reduce_add(row_ss + row0, ep_ss_cur, npad * sizeof(float));
            bulk_commit();
          }
        }
        if (ht < 32 && elect_one()) bulk_wait0();
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int cw = wgid - 1;
    const int t = tid & 127, warp = t >> 5, lane = t & 31, g = lane >> 2, c = lane & 3;
    float acc[WG_M][BN_MAX / 2];
    #pragma unroll
    for (int b = 0; b < WG_M; ++b)
      #pragma unroll
      for (int i = 0; i < BN_MAX / 2; ++i) acc[b][i] = 0.f;
    uint32_t ring[NSLOT][4];
    #pragma unroll
    for (int s = 0; s < NSLOT; ++s)
      #pragma unroll
      for (int i = 0; i < 4; ++i) ring[s][i] = 0u;
    uint32_t stage = 0, phase = 0;
    const bool issuer = (t == 0);

    for (int it = 0;; ++it) {
      const int slot = it & 1;
      mbar_wait(tq_full(slot), (it >> 1) & 1);
      const int2 tq = s_tq[slot];
      __syncwarp();
      if (lane == 0) mbar_arrive(tq_empty(slot));
      const int ncols = tq.x;
      if (ncols == 0) {
        if (lane == 0) {
          if (it > 0) mbar_wait(ep_empty(), (it & 1) ^ 1);
          mbar_arrive(ep_full());
        }
        break;
      }
      const int e = tq.y;
      const float gs_e = __ldg(gs + e);  // used by the epilogue; loaded early to hide its latency
      
      // At most 5 N variants: with 6 or more ptxas serializes the wgmmas (C7512, register pressure).
#define CONSUME(NV) consume_tile<NV, WG_M, STAGES, G1>(acc, ring, stage, phase, sA_addr, sB_addr, bar0, cw, t, warp, lane, g)
      static_assert(WG_M == 1, "N variants above 128 need WG_M == 1");
      if (ncols == 256) {
        CONSUME(256);
      } else if (ncols >= 160) {
        if (ncols == 224) CONSUME(224);
        else if (ncols == 192) CONSUME(192);
        else CONSUME(160);
      } else if (ncols >= 96) {
        if (ncols == 128) CONSUME(128);
        else CONSUME(96);
      } else {
        if (ncols == 64) CONSUME(64);
        else CONSUME(32);
      }
#undef CONSUME

      if (it == 0 && t == 0 && cw == 0) TS(4);
      TR(it, 3, gtimer2());
      const float alpha = gs_e * 128.f;
      if constexpr (G1) {
        // staging: WG_M == 1: one [BN][64] k-block shared by both warpgroups; WG_M == 2: one per warpgroup.
        uint8_t* stg = sStg + (WG_M == 2 ? cw * BN_MAX * 128 : 0);
        const uint32_t stg_addr = sStg_addr + (WG_M == 2 ? cw * BN_MAX * 128 : 0);
        const float half_alpha = gs_e * 64.f;
        if constexpr (WG_M == 1) {
          // stmatrix.trans: matrix i of step q = tokens 8 (4q + i) .. +7 x this warp's 8 features (chunk ch).
          const int ch = 4 * cw + warp;
          const int r = lane & 7, mi = lane >> 3;
          const uint32_t stg_base = stg_addr + (8 * mi + r) * 128 + ((ch ^ r) << 4);
          #pragma unroll
          for (int q = 0; q < BN_MAX / 32; ++q) {
            if (q > 0 && q * 32 >= ncols) break;
            float hg0[4], hg1[4], t0[4], t1[4], p0[4], p1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int j = 4 * q + i;
              hg0[i] = acc[0][4 * j] * half_alpha;
              hg1[i] = acc[0][4 * j + 1] * half_alpha;
              asm("tanh.approx.f32 %0, %1;" : "=f"(t0[i]) : "f"(hg0[i]));
              asm("tanh.approx.f32 %0, %1;" : "=f"(t1[i]) : "f"(hg1[i]));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int j = 4 * q + i;
              p0[i] = (acc[0][4 * j + 2] * alpha) * hg0[i];
              p1[i] = (acc[0][4 * j + 3] * alpha) * hg1[i];
            }
            if (q == 0 && it > 0) {
              mbar_wait(ep_empty(), (it & 1) ^ 1);
            }
            uint32_t h[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              h[i] = pack_bf16(fmaf(p0[i], t0[i], p0[i]), fmaf(p1[i], t1[i], p1[i]));
            }
            stmatrix_x4_trans(stg_base + q * 4096, h[0], h[1], h[2], h[3]);
          }
          if (lane == 0) {
            mbar_arrive(ep_full());
          }
        }
      } else {
        constexpr int ROWB = BM * 2;          // staging row bytes
        if constexpr (WG_M == 1) {
          // stmatrix.trans: step q covers tokens 16q .. 16q + 15; matrix i = tokens 16q + 8 (i >> 1) .. +7 x
          // features chunk0 + (i & 1) (8 features: rows g, then rows g + 8 of this warp).
          const int chunk0 = 8 * cw + 2 * warp;
          const int r = lane & 7, mi = lane >> 3;
          const uint32_t stg_base = sStg_addr + (8 * (mi >> 1) + r) * ROWB + (((chunk0 + (mi & 1)) ^ r) << 4);
          #pragma unroll
          for (int q = 0; q < BN_MAX / 16; ++q) {
            if (q > 0 && (q & 1) == 0 && q * 16 >= ncols) break;
            const int j = 2 * q;
            const uint32_t r0 = pack_bf16(acc[0][4 * j] * alpha, acc[0][4 * j + 1] * alpha);
            const uint32_t r1 = pack_bf16(acc[0][4 * j + 2] * alpha, acc[0][4 * j + 3] * alpha);
            const uint32_t r2 = pack_bf16(acc[0][4 * j + 4] * alpha, acc[0][4 * j + 5] * alpha);
            const uint32_t r3 = pack_bf16(acc[0][4 * j + 6] * alpha, acc[0][4 * j + 7] * alpha);
            if (q == 0 && it > 0) {
              mbar_wait(ep_empty(), (it & 1) ^ 1);
            }
            stmatrix_x4_trans(stg_base + q * 4096, r0, r1, r2, r3);
          }
        }
        if (lane == 0) {
          mbar_arrive(ep_full());
        }
      }
      TR(it, 4, gtimer2());
    }
    if (G1 && WG_M == 2 && issuer) bulk_wait0();
    if (t == 0 && cw == 0) TS(5);
  }
}

// ---------------- routing: per-expert counts, padded segments, each route's sorted row ----------------
// info: see INFO_*; info[INFO_SCRATCH..+31] = counts accumulated by moe_count, +32..63 = position cursors.
// Both must be zero before moe_count (moe_align zeroes them with a memset).
constexpr int ROUTES_PER_CTA = 2048;

DEVI int local_key(const int* topk_ids, int i, int n_routes, int ls) {
  int key = 32;
  if (i < n_routes) {
    const int le = (topk_ids[i] - ls) & 255;
    if (le < 32) key = le;
  }
  return key;
}

__global__ void __launch_bounds__(512) moe_count_kernel(const int* __restrict__ topk_ids, const int* __restrict__ local_start,
                                                        int n_routes, int* __restrict__ info) {
  __shared__ int s_cnt[32];
  const int tid = threadIdx.x, lane = tid & 31;
  const int ls = local_start[0];
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  const int base = blockIdx.x * ROUTES_PER_CTA;
  for (int i = base + tid; i < base + ROUTES_PER_CTA; i += blockDim.x) {
    const int key = local_key(topk_ids, i, n_routes, ls);
    const unsigned m = __match_any_sync(0xffffffffu, key);
    if (key < 32 && lane == __ffs(m) - 1) atomicAdd(&s_cnt[key], __popc(m));
  }
  __syncthreads();
  if (tid < 32 && s_cnt[tid]) atomicAdd(&info[INFO_SCRATCH + tid], s_cnt[tid]);
}

__global__ void __launch_bounds__(512) moe_pos_kernel(const int* __restrict__ topk_ids, const int* __restrict__ local_start,
                                                      int n_routes, int* __restrict__ info, int* __restrict__ route_pos) {
  __shared__ int s_off[32];
  const int tid = threadIdx.x, lane = tid & 31;
  const int ls = local_start[0];
  if (tid < 32) {
    const int c = info[INFO_SCRATCH + tid];
    const int padded = (c + 7) & ~7;
    int incl = padded;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    s_off[tid] = incl - padded;
    if (blockIdx.x == 0) {
      info[INFO_CNT + tid] = c;
      info[INFO_OFF + tid] = incl - padded;
      if (tid == 31) info[INFO_OFF + 32] = incl;
      if (tid < 2) { info[INFO_CTR + tid] = 0; info[INFO_TINY_CTR + tid] = 0; }
      // rank by decreasing count (ties by expert index)
      int rank = 0;
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c, j);
        rank += (cj > c) || (cj == c && j < tid);
      }
      info[INFO_ORDER + rank] = tid;
    }
  }
  __syncthreads();
  const int base = blockIdx.x * ROUTES_PER_CTA;
  for (int i = base + tid; i < base + ROUTES_PER_CTA; i += blockDim.x) {
    const int key = local_key(topk_ids, i, n_routes, ls);
    const unsigned m = __match_any_sync(0xffffffffu, key);
    const int leader = __ffs(m) - 1;
    int basepos = 0;
    if (key < 32 && lane == leader) basepos = atomicAdd(&info[INFO_SCRATCH + 32 + key], __popc(m));
    basepos = __shfl_sync(0xffffffffu, basepos, leader);
    if (i < n_routes) route_pos[i] = key < 32 ? s_off[key] + basepos + __popc(m & ((1u << lane) - 1)) : -1;
  }
}

// SPDX-License-Identifier: Apache-2.0
// Top-k selection adapted from SGLang's muse_spark_v12/routing.cuh (Apache-2.0).
// Added hi/lo-logit fusion and CTA-grouped reservations for the local experts.
DEVI float route_rcp(float b) {
  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b)); return r;
}
DEVI float route_sigmoid(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"((0.f - x) * 1.4426950408889634f));
  return route_rcp(e + 1.f);
}

template <bool HAS_LO>
__global__ void __launch_bounds__(128) routing_fused_kernel(
    const float* __restrict__ hi, int hi_stride, const float* __restrict__ lo, int lo_stride,
    const float* __restrict__ bias, const int* __restrict__ local_start,
    float* __restrict__ topk_w, int* __restrict__ topk_ids, int* __restrict__ info,
    int* __restrict__ route_pos, int T) {
  constexpr unsigned MASK = 0xffffffffu;
  constexpr float NEG_INF = -__builtin_huge_valf();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int token = blockIdx.x * 4 + warp;
  __shared__ int s_ids[32];
  const int ls = __ldg(local_start);
  float4 b_vec[2];
  if (token < T) {
    b_vec[0] = __ldg(reinterpret_cast<const float4*>(bias + lane * 4));
    b_vec[1] = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));
  }
  pdl_wait();
  if (token < T) {
    float score[8], key[8];
    int expert[8];
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int base = v * 128 + lane * 4;
      float4 h = __ldg(reinterpret_cast<const float4*>(hi + (size_t)token * hi_stride + base));
      if constexpr (HAS_LO) {
        const float4 l = __ldg(reinterpret_cast<const float4*>(lo + (size_t)token * lo_stride + base));
        h.x += l.x; h.y += l.y; h.z += l.z; h.w += l.w;
      }
      const float4 b = b_vec[v];
      const float a[4] = {h.x, h.y, h.z, h.w};
      const float z[4] = {b.x, b.y, b.z, b.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int s = 4 * v + j;
        expert[s] = base + j;
        score[s] = route_sigmoid(a[j] * 0.1767766952966369f);
        key[s] = score[s] + z[j];
      }
    }
    // Stable odd-even sort: expert ids are monotone in each lane's original slice.
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      #pragma unroll
      for (int i = r % 2; i + 1 < 8; i += 2) {
        const bool swap = key[i + 1] > key[i];
        const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
        const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
        const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
        key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1;
        score[i] = s0; score[i + 1] = s1;
      }
    }
    float sum = 0.f, out_score = 0.f;
    int out_id = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float mx = key[0];
      #pragma unroll
      for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(MASK, mx, d));
      const bool is_head = key[0] == mx;
      unsigned owners = __ballot_sync(MASK, is_head && expert[0] >= 128);
      const unsigned low = __ballot_sync(MASK, is_head && expert[0] < 128);
      owners = low ? low : owners;
      const int owner = __ffs(owners) - 1;
      const bool pop = lane == owner;
      const int winner = __shfl_sync(MASK, expert[0], owner);
      const float selected = __shfl_sync(MASK, score[0], owner);
      #pragma unroll
      for (int s = 0; s + 1 < 8; ++s) {
        if (s + k <= 6) {
          key[s] = pop ? key[s + 1] : key[s];
          expert[s] = pop ? expert[s + 1] : expert[s];
          score[s] = pop ? score[s + 1] : score[s];
        }
      }
      sum += selected;
      if (lane == k) { out_id = winner; out_score = selected; }
    }
    const float inv = route_rcp(sum + 1e-15f);
    if (lane < 8) {
      topk_ids[token * 8 + lane] = out_id;
      topk_w[token * 8 + lane] = out_score * inv;
      s_ids[warp * 8 + lane] = out_id;
    }
  } else if (lane < 8) {
    s_ids[warp * 8 + lane] = -1;
  }
  __syncthreads();
  // One warp reserves contiguous groups for all four tokens, one atomic per local expert.
  // The high byte encodes the expert; scatter_norm adds its padded segment offset later.
  if (tid < 32) {
    const int id = s_ids[tid];
    const int raw = (id - ls) & 255;
    const int key = id >= 0 && raw < 32 ? raw : 32;
    const unsigned group = __match_any_sync(MASK, key);
    const int leader = __ffs(group) - 1;
    int base = 0;
    if (key < 32 && tid == leader) base = atomicAdd(info + INFO_SCRATCH + key, __popc(group));
    base = __shfl_sync(MASK, base, leader);
    const int route = blockIdx.x * 32 + tid;
    if (route < T * 8)
      route_pos[route] = key < 32 ? (key << 24) | (base + __popc(group & ((1u << tid) - 1))) : -1;
  }
  pdl_trigger();
}

// ---------------- pre-expert RMSNorm, scattered to each local route's sorted row ----------------
// P layout: [64 k-blocks][R_alloc rows][64] bf16, 16-byte chunks XOR-swizzled by (row & 7).
// x: bf16 rows, or (F32IN) fp32 rows of the pooler+router GEMM, rounded to bf16 first; x_stride in elements.
template <bool F32IN, bool ROUTED>
__global__ void __launch_bounds__(256) scatter_norm_kernel(const void* __restrict__ xv, int x_stride,
    const float* __restrict__ gain, int* __restrict__ route_pos, bf16* __restrict__ P, int R_alloc, float eps,
    float* __restrict__ row_ss, int* __restrict__ info) {
  const int tkn = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  __shared__ float red[8];
  __shared__ int s_pos[8], s_nvalid;

  float f[16];
  float ss = 0.f;
  if constexpr (F32IN && ROUTED) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4* xp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xv) + (size_t)tkn * x_stride +
                                                         (tid + 256 * h) * 8);
      const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
      const float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      #pragma unroll
      for (int i = 0; i < 8; ++i) { f[8 * h + i] = __bfloat162float(__float2bfloat16(r[i])); ss += f[8 * h + i] * f[8 * h + i]; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[tid >> 5] = ss;
  }

  if constexpr (!ROUTED || F32IN) pdl_wait();
  const int rp_lane = lane < 8 ? route_pos[tkn * 8 + lane] : -1;
  const unsigned valid_mask = __ballot_sync(0xffffffffu, rp_lane >= 0);
  if constexpr (ROUTED) {
    if (tid < 32) {
      const int count = info[INFO_SCRATCH + tid];
      const int padded = (count + 7) & ~7;
      int incl = padded;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += v;
      }
      const int off = incl - padded;
      const int e = rp_lane >= 0 ? rp_lane >> 24 : 0;
      const int base = __shfl_sync(0xffffffffu, off, e);
      if (tid < 8) {
        if (rp_lane >= 0) {
          const int pos = base + (rp_lane & 0x00ffffff);
          const int idx = __popc(valid_mask & ((1u << tid) - 1));
          s_pos[idx] = pos;
          route_pos[tkn * 8 + tid] = pos;
          row_ss[pos] = 0.f;
        }
        if (tid == 0) s_nvalid = __popc(valid_mask);
      }
      if (blockIdx.x == 0) {
        info[INFO_CNT + tid] = count;
        info[INFO_OFF + tid] = off;
        if (tid == 31) info[INFO_OFF + 32] = incl;
        if (tid < 2) { info[INFO_CTR + tid] = 0; info[INFO_TINY_CTR + tid] = 0; }
        int rank = 0;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
          const int cj = __shfl_sync(0xffffffffu, count, j);
          rank += (cj > count) || (cj == count && j < tid);
        }
        info[INFO_ORDER + rank] = tid;
      }
    }
  } else {
    if (tid < 8) {
      if (rp_lane >= 0) {
        const int idx = __popc(valid_mask & ((1u << tid) - 1));
        s_pos[idx] = rp_lane;
        row_ss[rp_lane] = 0.f;
      }
      if (tid == 0) s_nvalid = __popc(valid_mask);
    }
  }
  if (!valid_mask) { if constexpr (ROUTED && !F32IN) pdl_wait(); pdl_trigger(); return; }
  if constexpr (ROUTED && !F32IN) pdl_wait();

  if constexpr (!(F32IN && ROUTED)) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (F32IN) {
        const float4* xp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xv) + (size_t)tkn * x_stride +
                                                           (tid + 256 * h) * 8);
        const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
        const float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) { f[8 * h + i] = __bfloat162float(__float2bfloat16(r[i])); ss += f[8 * h + i] * f[8 * h + i]; }
      } else {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(xv) + (size_t)tkn * x_stride +
                                                             (tid + 256 * h) * 8));
        const bf16* b = reinterpret_cast<const bf16*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { f[8 * h + i] = __bfloat162float(b[i]); ss += f[8 * h + i] * f[8 * h + i]; }
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[tid >> 5] = ss;
  }
  __syncthreads();
  float tot = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rstd = fast_rsqrt(tot * (1.f / 4096.f) + eps);
  uint4 o[2];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int q = tid + 256 * h;
    const float4* gp = reinterpret_cast<const float4*>(gain + q * 8);
    const float4 g0 = __ldg(gp), g1 = __ldg(gp + 1);
    const float ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint32_t* ou = reinterpret_cast<uint32_t*>(&o[h]);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      ou[i] = pack_bf16(f[8 * h + 2 * i] * rstd * ga[2 * i], f[8 * h + 2 * i + 1] * rstd * ga[2 * i + 1]);
  }
  const int nvalid = s_nvalid;
  const int cc = tid & 7;
  bf16* P0 = P + (size_t)(tid >> 3) * R_alloc * 64;
  bf16* P1 = P0 + (size_t)32 * R_alloc * 64;
  const int pos0 = s_pos[0];
  const size_t off0 = (size_t)pos0 * 64 + ((cc ^ (pos0 & 7)) << 3);
  stg128(P0 + off0, o[0].x, o[0].y, o[0].z, o[0].w);
  stg128(P1 + off0, o[1].x, o[1].y, o[1].z, o[1].w);
  for (int k = 1; k < nvalid; ++k) {
    const int pos = s_pos[k];
    const size_t off = (size_t)pos * 64 + ((cc ^ (pos & 7)) << 3);
    stg128(P0 + off, o[0].x, o[0].y, o[0].z, o[0].w);
    stg128(P1 + off, o[1].x, o[1].y, o[1].z, o[1].w);
  }
  pdl_trigger();
}

// ---------------- post-expert norm, weighted sum over each token's local routes ----------------
// GEMM2 stores bf16(y * gain); row_ss holds the sum of squares before that final rounding.
__global__ void __launch_bounds__(256) combine_kernel(const bf16* __restrict__ y, const int* __restrict__ route_pos,
    const float* __restrict__ topk_w, const float* __restrict__ gain, const float* __restrict__ row_ss,
    bf16* __restrict__ out, float eps) {
  const int tkn = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const float tw = lane < 8 ? __ldg(topk_w + tkn * 8 + lane) : 0.f;
  const int pos = lane < 8 ? __ldg(route_pos + tkn * 8 + lane) : -1;
  const unsigned m = __ballot_sync(0xffffffffu, pos >= 0);
  const int nvalid = __popc(m);
  const int src_lane = __fns(m, 0, lane + 1);
  const int my_pos = __shfl_sync(0xffffffffu, pos, src_lane >= 0 ? src_lane : 0);
  const float my_tw = __shfl_sync(0xffffffffu, tw, src_lane >= 0 ? src_lane : 0);
  pdl_wait();
  if (nvalid == 0) {
    stg128(out + (size_t)tkn * 4096 + tid * 8, 0u, 0u, 0u, 0u);
    stg128(out + (size_t)tkn * 4096 + (tid + 256) * 8, 0u, 0u, 0u, 0u);
    pdl_trigger();
    return;
  }
  const float my_sc = lane < nvalid ? my_tw * fast_rsqrt(__ldg(row_ss + my_pos) * (1.f / 4096.f) + eps) : 0.f;
  const bf16* y_base = y + tid * 8;
  const int rpos0 = __shfl_sync(0xffffffffu, my_pos, 0);
  const float sc0 = __shfl_sync(0xffffffffu, my_sc, 0);
  const bf16* y_row0 = y_base + (size_t)rpos0 * 4096;
  const uint4 v0_0 = __ldg(reinterpret_cast<const uint4*>(y_row0));
  const uint4 v0_1 = __ldg(reinterpret_cast<const uint4*>(y_row0 + 2048));
  float acc[16];
  const uint32_t vu0[8] = {v0_0.x, v0_0.y, v0_0.z, v0_0.w, v0_1.x, v0_1.y, v0_1.z, v0_1.w};
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[2 * i]     = sc0 * __uint_as_float(vu0[i] << 16);
    acc[2 * i + 1] = sc0 * __uint_as_float(vu0[i] & 0xFFFF0000u);
  }
  for (int k = 1; k < nvalid; ++k) {
    const int rpos = __shfl_sync(0xffffffffu, my_pos, k);
    const float sc = __shfl_sync(0xffffffffu, my_sc, k);
    const bf16* y_row = y_base + (size_t)rpos * 4096;
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(y_row));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(y_row + 2048));
    const uint32_t vu[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[2 * i]     = fmaf(sc, __uint_as_float(vu[i] << 16), acc[2 * i]);
      acc[2 * i + 1] = fmaf(sc, __uint_as_float(vu[i] & 0xFFFF0000u), acc[2 * i + 1]);
    }
  }
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t ou[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) ou[i] = pack_bf16(acc[8 * h + 2 * i], acc[8 * h + 2 * i + 1]);
    stg128(out + (size_t)tkn * 4096 + (tid + 256 * h) * 8, ou[0], ou[1], ou[2], ou[3]);
  }
  pdl_trigger();
}

// ---------------- attention prologue: q/k RMSNorm (+ interleaved RoPE), FP8 q, FP8 k/v into the cache ----------------
// One warp per (token, head row): rows 0-15 q, 16-17 k, 18-19 v; lane c holds elements 2c, 2c+1 (a RoPE pair).
// Rounding follows SGLang's path: normalized values rounded to bf16 before RoPE, the result rounded to bf16,
// k / k_scale and v / v_scale rounded to bf16 when scaled, then saturating round-to-nearest FP8.
DEVI uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }


template <bool SORT>
DEVI void fa3_prep_device(
    const int* __restrict__ cache_seqlens, int* __restrict__ n_out, int* __restrict__ meta,
    int num_batch, int L, int window, int num_sm, int num_splits_static, int lane) {
  const int b_rounded = (num_batch + 3) & ~3;
  int* num_splits_dynamic_ptr = meta;
  int* num_m_blocks_ptr = meta + b_rounded;
  int* varlen_batch_idx_ptr = SORT ? (meta + b_rounded * 2) : nullptr;
  int* num_nheads_in_l2_ptr = meta + b_rounded * (SORT ? 3 : 2);
  int* tile_count_semaphore = meta + b_rounded * (SORT ? 4 : 3);
  if (lane == 0) *tile_count_semaphore = 0;

  const int num_m_blocks = (lane < num_batch && lane < 31) ? (L * 8 + 191) / 192 : 0;
  int seqlen_k = 0;
  if (lane < num_batch && lane < 31) {
    const int seq = __ldg(cache_seqlens + lane);
    const int start = window ? max(0, seq - L - window + 1) : 0;
    seqlen_k = seq - start;
    if (n_out) n_out[lane] = seqlen_k;
  }
  int num_n_blocks = (lane < num_batch && lane < 31) ? (seqlen_k + 159) / 160 : 0;

  int num_splits_dynamic = 1;
  if (num_splits_static > 1) {
    int total_blocks = num_m_blocks * num_n_blocks;
    #pragma unroll
    for (int i = 16; i >= 1; i >>= 1) total_blocks += __shfl_down_sync(0xffffffffu, total_blocks, i);
    total_blocks = __shfl_sync(0xffffffffu, total_blocks, 0);
    const int blocks_per_sm = (int)ceilf(float(total_blocks) * 2.2f / float(num_sm));
    num_splits_dynamic = max(min((num_n_blocks + blocks_per_sm - 1) / blocks_per_sm, num_splits_static), 1);
    num_n_blocks = (num_n_blocks + num_splits_dynamic - 1) / num_splits_dynamic;
  }

  const int nheads_l2 = (max(num_n_blocks, 1) * 2 <= 2048) ? 2 : 1;
  if constexpr (SORT) {
    const int key = (lane < num_batch && lane < 31) ? (num_n_blocks * 160 - num_m_blocks * 192) : (-2147483647 - 1);
    int rank = 0;
    for (int j = 0; j < num_batch; ++j) {
      const int kj = __shfl_sync(0xffffffffu, key, j);
      rank += (kj > key) || (kj == key && j < lane);
    }
    if (lane < num_batch && lane < 31) {
      num_nheads_in_l2_ptr[rank] = nheads_l2;
      num_splits_dynamic_ptr[rank] = num_splits_dynamic;
      num_m_blocks_ptr[rank] = num_m_blocks;
      varlen_batch_idx_ptr[rank] = lane;
    }
  } else {
    if (lane < num_batch && lane < 31) {
      num_nheads_in_l2_ptr[lane] = nheads_l2;
      num_splits_dynamic_ptr[lane] = num_splits_dynamic;
      num_m_blocks_ptr[lane] = num_m_blocks;
    }
  }
}

DEVI uint4 ldg_stream128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <bool CONTIG, bool PAGE1, bool B1>
__global__ void __launch_bounds__(256, 8) qkv_prologue_gather_kernel(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int* __restrict__ page_table,
    const int* __restrict__ cache_seqlens, int* __restrict__ n_out, int* __restrict__ fa3_meta,
    int T, int B, int L, int window, int max_len, int max_pages, int page_size,
    int rope, int scaled, float eps, int num_splits_fa3, int qkv_blocks, int gather_blocks_per_b) {
  if (blockIdx.x == 0 && threadIdx.x < 32 && fa3_meta != nullptr) {
    if (window == 0) {
      fa3_prep_device<true>(cache_seqlens, n_out, fa3_meta, B, L, window, 132, num_splits_fa3, threadIdx.x);
    } else {
      fa3_prep_device<false>(cache_seqlens, nullptr, fa3_meta, B, L, 0, 132, num_splits_fa3, threadIdx.x);
    }
  }
  if (blockIdx.x < qkv_blocks) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= T * 5) return;
    const int tkn = w / 5, w_sub = w - tkn * 5;
    const int sub = lane >> 3, l = lane & 7;
    const int row = 4 * w_sub + sub;
    float4 c4, s4;
    if (row < 18 && rope) {
      const float* cs = cos_sin + (size_t)__ldg(positions + tkn) * 64;
      c4 = __ldg(reinterpret_cast<const float4*>(cs) + l);
      s4 = __ldg(reinterpret_cast<const float4*>(cs + 32) + l);
    }
    const int64_t loc = w_sub == 4 ? __ldg(cache_loc + tkn) : 0;
    pdl_wait();
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + row * 64 + 8 * l));
    const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
    float x0[4], x1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      x0[i] = f.x;
      x1[i] = f.y;
    }
    if (row < 18) {
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
      #pragma unroll
      for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rstd = fast_rsqrt(ss * (1.f / 64.f) + eps);
      #pragma unroll
      for (int i = 0; i < 4; ++i) { x0[i] *= rstd; x1[i] *= rstd; }
      if (rope) {
        const float ca[4] = {c4.x, c4.y, c4.z, c4.w};
        const float sa[4] = {s4.x, s4.y, s4.z, s4.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = bf16r(x0[i]), a1 = bf16r(x1[i]);
          x0[i] = a0 * ca[i] - a1 * sa[i];
          x1[i] = a1 * ca[i] + a0 * sa[i];
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        x0[i] = bf16r(x0[i]);
        x1[i] = bf16r(x1[i]);
      }
    }
    if (w_sub < 4) {
      uint2 out8;
      out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
      out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
      *reinterpret_cast<uint2*>(q8 + ((size_t)tkn * 16 + row) * 64 + 8 * l) = out8;
      pdl_trigger();
      return;
    }
    const bool is_k = sub < 2;
    if (scaled) {
      const float sc = is_k ? __ldg(k_scale) : __ldg(v_scale);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        x0[i] = bf16r(x0[i] / sc);
        x1[i] = bf16r(x1[i] / sc);
      }
    }
    uint2 out8;
    out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
    out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
    const int h = sub & 1;
    uint8_t* dst = (is_k ? k_cache : v_cache) + (size_t)loc * 128 + h * 64 + 8 * l;
    *reinterpret_cast<uint2*>(dst) = out8;
    if constexpr (CONTIG) {
      const int b = B1 ? 0 : (tkn / L);
      const int q_idx = B1 ? tkn : (tkn - b * L);
      const int seqlen = __ldg(cache_seqlens + b);
      const int start = window ? max(0, seqlen - L - window + 1) : 0;
      const int r = (seqlen - L - start) + q_idx;
      const size_t contig_row = (size_t)b * max_len + r;
      uint8_t* cdst = (is_k ? kc : vc) + contig_row * 128 + h * 64 + 8 * l;
      *reinterpret_cast<uint2*>(cdst) = out8;
    }
    pdl_trigger();
    return;
  }

  if constexpr (CONTIG) {
    const int g_bid = blockIdx.x - qkv_blocks;
    const int b = B1 ? 0 : (g_bid / gather_blocks_per_b);
    const int bid_in_b = B1 ? g_bid : (g_bid - b * gather_blocks_per_b);
    const int seqlen = __ldg(cache_seqlens + b);
    const int start = window ? max(0, seqlen - L - window + 1) : 0;
    const int n = seqlen - start;
    const int n_cached = max(0, n - L);
    if (fa3_meta == nullptr && bid_in_b == 0 && threadIdx.x == 0) n_out[b] = n;
    const int limit = min(max_len, ((n + 159) / 160) * 160);
    const int pad_rows = max(0, limit - n);
    const int total_rows = n_cached + pad_rows;
    const int* pt_b = page_table + (size_t)b * max_pages;
    uint8_t* kc_b = kc + (size_t)b * max_len * 128;
    uint8_t* vc_b = vc + (size_t)b * max_len * 128;
    for (int idx = bid_in_b * blockDim.x + threadIdx.x; idx < total_rows * 8;
         idx += gather_blocks_per_b * blockDim.x) {
      const int i = idx >> 3, ch = idx & 7;
      if (i >= n_cached) {
        const int r = n + (i - n_cached);
        const size_t dst_off = (size_t)r * 128 + ch * 16;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(kc_b + dst_off) = z;
        *reinterpret_cast<uint4*>(vc_b + dst_off) = z;
      } else {
        const int pos = start + i;
        const size_t row = PAGE1 ? (size_t)__ldg(pt_b + pos)
                                 : (size_t)__ldg(pt_b + pos / page_size) * page_size + pos % page_size;
        const size_t src_off = row * 128 + ch * 16;
        const size_t dst_off = (size_t)i * 128 + ch * 16;
        const uint4 kv = ldg_stream128(k_cache + src_off);
        const uint4 vv = ldg_stream128(v_cache + src_off);
        *reinterpret_cast<uint4*>(kc_b + dst_off) = kv;
        *reinterpret_cast<uint4*>(vc_b + dst_off) = vv;
      }
    }
    pdl_trigger();
  }
}

template <bool ROPE, bool SCALED>
__global__ void __launch_bounds__(256) qkv_prol_5w_kernel(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8, int T, float eps) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= T * 5) return;
  const int tkn = (int)(((uint64_t)w * 0xCCCCCCCDull) >> 34);
  const int w_sub = w - tkn * 5;
  const int sub = lane >> 3, l = lane & 7;
  const int row = 4 * w_sub + sub;
  float4 c4, s4;
  if constexpr (ROPE) {
    if (row < 18) {
      const float* cs = cos_sin + (size_t)__ldg(positions + tkn) * 64;
      c4 = __ldg(reinterpret_cast<const float4*>(cs) + l);
      s4 = __ldg(reinterpret_cast<const float4*>(cs + 32) + l);
    }
  }
  const int64_t loc = w_sub == 4 ? __ldg(cache_loc + tkn) : 0;
  float sc = 1.f;
  if constexpr (SCALED) {
    if (w_sub == 4) sc = (sub < 2) ? __ldg(k_scale) : __ldg(v_scale);
  }
  pdl_wait();
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + row * 64 + 8 * l));
  const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
  float x0[4], x1[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    x0[i] = f.x;
    x1[i] = f.y;
  }
  if (row < 18) {
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rstd = fast_rsqrt(ss * (1.f / 64.f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { x0[i] *= rstd; x1[i] *= rstd; }
    if constexpr (ROPE) {
      const float ca[4] = {c4.x, c4.y, c4.z, c4.w};
      const float sa[4] = {s4.x, s4.y, s4.z, s4.w};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a0 = bf16r(x0[i]), a1 = bf16r(x1[i]);
        x0[i] = a0 * ca[i] - a1 * sa[i];
        x1[i] = a1 * ca[i] + a0 * sa[i];
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      x0[i] = bf16r(x0[i]);
      x1[i] = bf16r(x1[i]);
    }
  }
  if (w_sub < 4) {
    uint2 out8;
    out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
    out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
    *reinterpret_cast<uint2*>(q8 + ((size_t)tkn * 16 + row) * 64 + 8 * l) = out8;
    pdl_trigger();
    return;
  }
  if constexpr (SCALED) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      x0[i] = bf16r(x0[i] / sc);
      x1[i] = bf16r(x1[i] / sc);
    }
  }
  uint2 out8;
  out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
  out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
  const int h = sub & 1;
  uint8_t* dst = ((sub < 2) ? k_cache : v_cache) + (size_t)loc * 128 + h * 64 + 8 * l;
  *reinterpret_cast<uint2*>(dst) = out8;
  pdl_trigger();
}

template <bool ROPE, bool SCALED>
__global__ void __launch_bounds__(256) qkv_prol_3w_kernel(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8, int T, float eps) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= T * 3) return;
  const int tkn = (int)(((uint64_t)w * 0xAAAAAAABull) >> 33);
  const int w_sub = w - tkn * 3;
  const int sub = lane >> 3, l = lane & 7;
  float4 c4, s4;
  if constexpr (ROPE) {
    if (w_sub < 2 || sub < 2) {
      const float* cs = cos_sin + (size_t)__ldg(positions + tkn) * 64;
      c4 = __ldg(reinterpret_cast<const float4*>(cs) + l);
      s4 = __ldg(reinterpret_cast<const float4*>(cs + 32) + l);
    }
  }
  if (w_sub < 2) {
    const int row0 = 8 * w_sub + sub;
    const int row1 = row0 + 4;
    pdl_wait();
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + row0 * 64 + 8 * l));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + row1 * 64 + 8 * l));
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const uint4 raw = pass == 0 ? raw0 : raw1;
      const int row = pass == 0 ? row0 : row1;
      const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
      float x0[4], x1[4], ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        x0[i] = f.x;
        x1[i] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
      }
      #pragma unroll
      for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rstd = fast_rsqrt(ss * (1.f / 64.f) + eps);
      #pragma unroll
      for (int i = 0; i < 4; ++i) { x0[i] *= rstd; x1[i] *= rstd; }
      if constexpr (ROPE) {
        const float ca[4] = {c4.x, c4.y, c4.z, c4.w};
        const float sa[4] = {s4.x, s4.y, s4.z, s4.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = bf16r(x0[i]), a1 = bf16r(x1[i]);
          x0[i] = a0 * ca[i] - a1 * sa[i];
          x1[i] = a1 * ca[i] + a0 * sa[i];
        }
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        x0[i] = bf16r(x0[i]);
        x1[i] = bf16r(x1[i]);
      }
      uint2 out8;
      out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
      out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
      *reinterpret_cast<uint2*>(q8 + ((size_t)tkn * 16 + row) * 64 + 8 * l) = out8;
    }
    pdl_trigger();
    return;
  }
  const int row = 16 + sub;
  const int64_t loc = __ldg(cache_loc + tkn);
  float sc = 1.f;
  if constexpr (SCALED) sc = (sub < 2) ? __ldg(k_scale) : __ldg(v_scale);
  pdl_wait();
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + row * 64 + 8 * l));
  const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
  float x0[4], x1[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    x0[i] = f.x;
    x1[i] = f.y;
  }
  if (sub < 2) {
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rstd = fast_rsqrt(ss * (1.f / 64.f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { x0[i] *= rstd; x1[i] *= rstd; }
    if constexpr (ROPE) {
      const float ca[4] = {c4.x, c4.y, c4.z, c4.w};
      const float sa[4] = {s4.x, s4.y, s4.z, s4.w};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a0 = bf16r(x0[i]), a1 = bf16r(x1[i]);
        x0[i] = a0 * ca[i] - a1 * sa[i];
        x1[i] = a1 * ca[i] + a0 * sa[i];
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      x0[i] = bf16r(x0[i]);
      x1[i] = bf16r(x1[i]);
    }
  }
  if constexpr (SCALED) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      x0[i] = bf16r(x0[i] / sc);
      x1[i] = bf16r(x1[i] / sc);
    }
  }
  uint2 out8;
  out8.x = f32x2_to_e4m3x2(x0[0], x1[0]) | (f32x2_to_e4m3x2(x0[1], x1[1]) << 16);
  out8.y = f32x2_to_e4m3x2(x0[2], x1[2]) | (f32x2_to_e4m3x2(x0[3], x1[3]) << 16);
  const int h = sub & 1;
  uint8_t* dst = ((sub < 2) ? k_cache : v_cache) + (size_t)loc * 128 + h * 64 + 8 * l;
  *reinterpret_cast<uint2*>(dst) = out8;
  pdl_trigger();
}

// ---------------- contiguous copy of the attended KV rows (FA3 is faster on a contiguous cache) ----------------
// Sequence b attends positions [start_b, cache_seqlens[b]) with start_b = max(0, seqlen - L - window + 1) on
// sliding layers, else 0; those rows (K and V, 2 heads x 64 bytes each) are copied to kc/vc [B, max_len, 128] and
// n_out[b] = seqlen - start_b. Only the final partial 160-key FA3 tile is zeroed.
// A fixed grid strides over runtime lengths, independently of padded page-table capacity.
template <bool PAGE1>
__global__ void __launch_bounds__(256) gather_kv_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, const int* __restrict__ page_table,
    const int* __restrict__ cache_seqlens, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int* __restrict__ n_out,
    int max_pages, int page_size, int L, int window, int max_len, int* __restrict__ fa3_meta, int num_splits_fa3) {
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 32 && fa3_meta != nullptr) {
    fa3_prep_device<true>(cache_seqlens, n_out, fa3_meta, gridDim.y, L, window, 132, num_splits_fa3, threadIdx.x);
  }
  const int b = blockIdx.y;
  const int seqlen = __ldg(cache_seqlens + b);
  const int start = window ? max(0, seqlen - L - window + 1) : 0;
  const int n = seqlen - start;
  if (fa3_meta == nullptr && blockIdx.x == 0 && threadIdx.x == 0) n_out[b] = n;
  // FP8 head_dim=64 FA3 uses a 160-key tile; rows outside its final partial tile are never read.
  const int limit = min(max_len, ((n + 159) / 160) * 160);
  const int* pt_b = page_table + (size_t)b * max_pages;
  uint8_t* kc_b = kc + (size_t)b * max_len * 128;
  uint8_t* vc_b = vc + (size_t)b * max_len * 128;
  pdl_wait();
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < limit * 8;
       idx += gridDim.x * blockDim.x) {
    const int r = idx >> 3, ch = idx & 7;
    const size_t dst_off = (size_t)r * 128 + ch * 16;
    if (r >= n) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(kc_b + dst_off) = z;
      *reinterpret_cast<uint4*>(vc_b + dst_off) = z;
    } else {
      const int pos = start + r;
      const size_t row = PAGE1 ? (size_t)__ldg(pt_b + pos)
                               : (size_t)__ldg(pt_b + pos / page_size) * page_size + pos % page_size;
      const size_t src_off = row * 128 + ch * 16;
      const uint4 kv = ldg_stream128(k_cache + src_off);
      const uint4 vv = ldg_stream128(v_cache + src_off);
      *reinterpret_cast<uint4*>(kc_b + dst_off) = kv;
      *reinterpret_cast<uint4*>(vc_b + dst_off) = vv;
    }
  }
  pdl_trigger();
}


// Tiny experts: four consumer warps reduce disjoint K slices of one 32-row weight tile.
// Two 16-K64 stages retain 2048 K values in flight without padding tokens beyond eight.
constexpr int TINY_KBS = 16, TINY_NST = 2, TINY_WSTEP = 1152;
constexpr int TINY_WST = TINY_KBS * TINY_WSTEP;
constexpr int TINY_STAGE = TINY_WST + TINY_KBS * 1024;
constexpr int TINY_SMEM = TINY_NST * TINY_STAGE + 2 * 3 * 8 * 32 * 4;
DEVI void tiny_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void tiny_ldmatrix(uint32_t addr, uint32_t& b0, uint32_t& b1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
    : "=r"(b0), "=r"(b1) : "r"(addr));
}
DEVI void tiny_load_b(uint32_t dst, const CUtensorMap* map, int row, int k, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(map), "r"(0), "r"(row), "r"(k), "r"(bar) : "memory");
}

template <int NT>
DEVI void tiny_produce(const uint8_t* w, const CUtensorMap* b_map, int row0,
                      uint32_t sm, uint32_t bar, uint64_t pol_w) {
  constexpr int KBS = TINY_KBS / NT;
  constexpr int WST = KBS * TINY_WSTEP;
  constexpr int BST = KBS * NT * 1024;
  #pragma unroll 1
  for (int ks0 = 0; ks0 < KSTEPS; ks0 += KBS) {
    const int is = ks0 / KBS, st = is % TINY_NST, ph = (is / TINY_NST) & 1;
    mbar_wait(bar + (TINY_NST + st) * 8, ph ^ 1);
    mbar_expect_tx(bar + st * 8, WST + BST);
    // Fixed spacing prevents overlap with the other live stage when NT changes.
    const uint32_t dst = sm + st * TINY_STAGE;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(w), "r"(WST), "r"(bar + st * 8), "l"(pol_w) : "memory");
    tiny_load_b(dst + WST, b_map, row0, ks0, bar + st * 8);
    w += WST;
  }
}

template <int NT, bool G1>
DEVI void tiny_consume(uint32_t sm, uint32_t bar, uint32_t red_base, int wk, int lane,
                      int mtile, int row0, int nvalid, float gs_e, int R_alloc,
                      bf16* out, const float* post_gain, float* row_ss, int& red_slot) {
  constexpr int KBS = TINY_KBS / NT;
  constexpr int WST = KBS * TINY_WSTEP;
  const int g = lane >> 2, c = lane & 3;
  float pg[2][2];
  if constexpr (!G1) {
    if (wk == 0) {
      #pragma unroll
      for (int b = 0; b < 2; ++b) {
        pg[b][0] = __ldg(post_gain + mtile * 32 + b * 16 + g);
        pg[b][1] = __ldg(post_gain + mtile * 32 + b * 16 + g + 8);
      }
    }
  }
  float acc[NT][2][4] = {};
  float acc1[NT][2][4] = {};
  #pragma unroll 1
  for (int ks0 = 0; ks0 < KSTEPS; ks0 += KBS) {
    const int is = ks0 / KBS, st = is % TINY_NST, ph = (is / TINY_NST) & 1;
    mbar_wait(bar + st * 8, ph);
    const uint32_t sb = sm + st * TINY_STAGE;
    #pragma unroll
    for (int kk = 0; kk < KBS / 4; ++kk) {
      const int k = wk * (KBS / 4) + kk;
      const uint32_t sa = sb + k * TINY_WSTEP;
      uint32_t a[2][4][4];
      #pragma unroll
      for (int b = 0; b < 2; ++b) {
        const uint4 rc = lds128(sa + b * 512 + lane * 16);
        const uint2 rs = lds64(sa + 1024 + b * 64 + g * 8);
        const uint32_t s0 = __byte_perm(rs.x, 0u, 0x4140u) * 16u + 0x76007600u;
        const uint32_t s1 = __byte_perm(rs.x, 0u, 0x4342u) * 16u + 0x76007600u;
        const uint32_t s2 = __byte_perm(rs.y, 0u, 0x4140u) * 16u + 0x76007600u;
        const uint32_t s3 = __byte_perm(rs.y, 0u, 0x4342u) * 16u + 0x76007600u;
        dequant8(rc.x, s0, a[b][0]);
        dequant8(rc.y, s1, a[b][1]);
        dequant8(rc.z, s2, a[b][2]);
        dequant8(rc.w, s3, a[b][3]);
      }
      uint32_t b0[NT][4], b1[NT][4];
      #pragma unroll
      for (int p = 0; p < NT; ++p) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int row = lane & 7, ch = (2 * j + ((lane >> 3) & 1)) ^ row;
          tiny_ldmatrix(sb + WST + k * (NT * 1024) + p * 1024 + row * 128 + ch * 16,
                        b0[p][j], b1[p][j]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int p = 0; p < NT; ++p) {
          #pragma unroll
          for (int b = 0; b < 2; ++b)
            tiny_mma((j & 1) ? acc1[p][b] : acc[p][b], a[b][j], b0[p][j], b1[p][j]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(bar + (TINY_NST + st) * 8);
  }
  #pragma unroll
  for (int p = 0; p < NT; ++p) {
    #pragma unroll
    for (int b = 0; b < 2; ++b)
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[p][b][i] += acc1[p][b][i];
    if (wk > 0) {
      const uint32_t my_red = red_base + ((wk - 1) * 8 + red_slot * 24) * 128;
      #pragma unroll
      for (int b = 0; b < 2; ++b)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sts32(my_red + (b * 4 + i) * 128, acc[p][b][i]);
    }
    named_bar_sync(1, 128);
    if (wk == 0) {
      const uint32_t my_red = red_base + red_slot * 24 * 128;
      #pragma unroll
      for (int w = 0; w < 3; ++w)
        #pragma unroll
        for (int b = 0; b < 2; ++b)
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            float v;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(my_red + (w * 8 + b * 4 + i) * 128));
            acc[p][b][i] += v;
          }
      const float alpha = gs_e * 128.f;
      if constexpr (G1) {
        const float half_alpha = gs_e * 64.f;
        #pragma unroll
        for (int b = 0; b < 2; ++b)
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = p * 8 + 2 * c + h, col = mtile * 16 + b * 8 + g;
            if (row < nvalid) {
              const float hg = acc[p][b][h] * half_alpha, up = acc[p][b][2 + h] * alpha;
              const int ch = ((col & 63) >> 3) ^ ((row0 + row) & 7);
              out[((size_t)(col / 64) * R_alloc + row0 + row) * 64 + ch * 8 + (col & 7)] =
                __float2bfloat16(silu_mul_half(hg, up));
            }
          }
      } else {
        float ss0 = 0.f, ss1 = 0.f;
        #pragma unroll
        for (int b = 0; b < 2; ++b)
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = p * 8 + 2 * c + (i & 1), col = mtile * 32 + b * 16 + g + ((i >> 1) * 8);
            const float yv = __bfloat162float(__float2bfloat16(acc[p][b][i] * alpha));
            const float v = yv * pg[b][i >> 1];
            if (i & 1) ss1 = fmaf(v, v, ss1); else ss0 = fmaf(v, v, ss0);
            if (row < nvalid) out[(size_t)(row0 + row) * 4096 + col] = __float2bfloat16(v);
          }
        #pragma unroll
        for (int d = 4; d < 32; d <<= 1) {
          ss0 += __shfl_xor_sync(0xffffffffu, ss0, d);
          ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
        }
        if (g == 0) {
          if (p * 8 + 2 * c < nvalid) atomicAdd(row_ss + row0 + p * 8 + 2 * c, ss0);
          if (p * 8 + 2 * c + 1 < nvalid) atomicAdd(row_ss + row0 + p * 8 + 2 * c + 1, ss1);
        }
      }
    }
    // Alternate per output panel, including across changing N8/N16 tasks.
    red_slot ^= 1;
  }
}

template <bool G1>
__global__ void __launch_bounds__(160, 3) moe_tiny_kernel(
    const __grid_constant__ CUtensorMap b_map,
    const __grid_constant__ CUtensorMap b_map16,
    const uint8_t* __restrict__ W, const float* __restrict__ gs, const bf16* __restrict__ B,
    bf16* __restrict__ out, int* __restrict__ info, int R_alloc,
    const float* __restrict__ post_gain, float* __restrict__ row_ss) {
  constexpr int MT = (G1 ? 8192 : 4096) / 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * TINY_NST + 4];
  __shared__ int order[32], count, s_tq[2];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t sm = smem_u32(smem), bar = smem_u32(bars);
  if (tid == 0) {
    #pragma unroll
    for (int st = 0; st < TINY_NST; ++st) {
      mbar_init(bar + st * 8, 1);
      mbar_init(bar + (TINY_NST + st) * 8, 4);
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      mbar_init(bar + (2 * TINY_NST + s) * 8, 1);
      mbar_init(bar + (2 * TINY_NST + 2 + s) * 8, 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 32) {
    if constexpr (G1) pdl_wait();
    const int e = info[INFO_ORDER + tid], c = info[INFO_CNT + e];
    const int tiny_max = (R_alloc <= 8192) ? 16 : 8;
    const bool live = c > 0 && c <= tiny_max;
    int incl = live ? 1 : 0;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    if (live) order[incl - 1] = e | (c > 8 ? 32 : 0);
    if (tid == 31) count = incl;
  }
  __syncthreads();
  const int total = count * MT;
  if (total == 0) {
    if (tid == 0) {
      if constexpr (!G1) pdl_wait();
      pdl_trigger();
    }
    return;
  }
  if (warp == 0) {
    if (elect_one()) {
      int* counter = info + INFO_TINY_CTR + (G1 ? 0 : 1);
      uint64_t pol_w;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      for (int it = 0;; ++it) {
        const int tile = atomic_inc_1(counter);
        const int slot = it & 1;
        mbar_wait(bar + (2 * TINY_NST + 2 + slot) * 8, ((it >> 1) & 1) ^ 1);
        s_tq[slot] = tile;
        mbar_arrive(bar + (2 * TINY_NST + slot) * 8);
        if (tile >= total) {
          if (!G1 && it == 0) pdl_wait();
          pdl_trigger();
          break;
        }
        constexpr int MT_SHIFT = G1 ? 8 : 7;
        const uint32_t ut = (uint32_t)tile;
        const int key = order[ut >> MT_SHIFT], e = key & 31;
        const int mtile = (int)(ut & (MT - 1)), row0 = info[INFO_OFF + e];
        if (!G1 && it == 0) pdl_wait();
        const uint8_t* w = W + (size_t)(e * MT + mtile) * KSTEPS * TINY_WSTEP;
        if (key & 32) tiny_produce<2>(w, &b_map16, row0, sm, bar, pol_w);
        else tiny_produce<1>(w, &b_map, row0, sm, bar, pol_w);
      }
    }
  } else {
    constexpr int MT_SHIFT = G1 ? 8 : 7;
    const int wk = warp - 1;
    const uint32_t red_base = sm + TINY_NST * TINY_STAGE + lane * 4;
    int red_slot = 0;
    for (int it = 0;; ++it) {
      const int slot = it & 1;
      mbar_wait(bar + (2 * TINY_NST + slot) * 8, (it >> 1) & 1);
      const int tile = s_tq[slot];
      if (lane == 0) mbar_arrive(bar + (2 * TINY_NST + 2 + slot) * 8);
      if (tile >= total) break;
      const uint32_t ut = (uint32_t)tile;
      const int key = order[ut >> MT_SHIFT], e = key & 31;
      const int mtile = wk == 0 ? (int)(ut & (MT - 1)) : 0;
      const int row0 = wk == 0 ? __ldg(info + INFO_OFF + e) : 0, nvalid = wk == 0 ? __ldg(info + INFO_CNT + e) : 0;
      const float gs_e = wk == 0 ? __ldg(gs + e) : 0.f;
      if (key & 32)
        tiny_consume<2, G1>(sm, bar, red_base, wk, lane, mtile, row0, nvalid, gs_e,
                           R_alloc, out, post_gain, row_ss, red_slot);
      else
        tiny_consume<1, G1>(sm, bar, red_base, wk, lane, mtile, row0, nvalid, gs_e,
                           R_alloc, out, post_gain, row_ss, red_slot);
    }
  }
}


// 1-CTA-per-row boundary 1 (attn_boundary_nostream):
template <bool HAS_ROUTER>
__global__ void __launch_bounds__(512, 2) attn_b1_1cta_kernel(
    const bf16* __restrict__ branch,
    const float* __restrict__ stream,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const bf16* __restrict__ pre_w,
    bf16* __restrict__ out,
    float* __restrict__ post_rstd_out,
    float* __restrict__ router_out,
    float post_eps, float pre_eps) {
  __shared__ float s_red[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x;
  const size_t base = (size_t)row * 8192;

  float s_scaled[2][8];
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 512;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha) + 2 * idx);
    const float4 a1 = __ldg(reinterpret_cast<const float4*>(alpha) + 2 * idx + 1);
    const float4 sv0 = __ldg(reinterpret_cast<const float4*>(stream + base) + 2 * idx);
    const float4 sv1 = __ldg(reinterpret_cast<const float4*>(stream + base) + 2 * idx + 1);
    s_scaled[p][0] = a0.x * sv0.x; s_scaled[p][1] = a0.y * sv0.y;
    s_scaled[p][2] = a0.z * sv0.z; s_scaled[p][3] = a0.w * sv0.w;
    s_scaled[p][4] = a1.x * sv1.x; s_scaled[p][5] = a1.y * sv1.y;
    s_scaled[p][6] = a1.z * sv1.z; s_scaled[p][7] = a1.w * sv1.w;
  }

  pdl_wait();

  uint4 bv[2];
  float post_ss = 0.f;
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 512;
    bv[p] = __ldg(reinterpret_cast<const uint4*>(branch + base) + idx);
    const bf162* b2 = reinterpret_cast<const bf162*>(&bv[p]);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(b2[q]);
      post_ss = fmaf(f.x, f.x, fmaf(f.y, f.y, post_ss));
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) post_ss += __shfl_xor_sync(0xffffffffu, post_ss, d);
  if (lane == 0) s_red[warp] = post_ss;
  __syncthreads();
  float tot_post = 0.f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) tot_post += s_red[i];
  const float post_rstd = fast_rsqrt(tot_post * (1.f / 8192.f) + post_eps);
  if (tid == 0) post_rstd_out[row] = post_rstd;

  float pre_ss = 0.f;
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 512;
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(beta) + 2 * idx);
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(beta) + 2 * idx + 1);
    const float gb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const bf162* b2 = reinterpret_cast<const bf162*>(&bv[p]);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(b2[q]);
      const float nb0 = bf16r(f.x * post_rstd);
      const float nb1 = bf16r(f.y * post_rstd);
      const float ns0 = fmaf(gb[2 * q], nb0, s_scaled[p][2 * q]);
      const float ns1 = fmaf(gb[2 * q + 1], nb1, s_scaled[p][2 * q + 1]);
      s_scaled[p][2 * q] = ns0;
      s_scaled[p][2 * q + 1] = ns1;
      pre_ss = fmaf(ns0, ns0, fmaf(ns1, ns1, pre_ss));
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) pre_ss += __shfl_xor_sync(0xffffffffu, pre_ss, d);
  if (lane == 0) s_red[16 + warp] = pre_ss;
  __syncthreads();
  float tot_pre = 0.f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) tot_pre += s_red[16 + i];
  const float pre_rstd = fast_rsqrt(tot_pre * (1.f / 8192.f) + pre_eps);

  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 512;
    const uint4 prew_v = __ldg(reinterpret_cast<const uint4*>(pre_w) + idx);
    const bf162* w2 = reinterpret_cast<const bf162*>(&prew_v);
    uint32_t out_u[4];
    float r_f[8];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 wf = __bfloat1622float2(w2[q]);
      const float o0 = s_scaled[p][2 * q] * pre_rstd * wf.x;
      const float o1 = s_scaled[p][2 * q + 1] * pre_rstd * wf.y;
      out_u[q] = pack_bf16(o0, o1);
      if constexpr (HAS_ROUTER) {
        r_f[2 * q] = o0; r_f[2 * q + 1] = o1;
      }
    }
    stg128(out + base + idx * 8, out_u[0], out_u[1], out_u[2], out_u[3]);
    if constexpr (HAS_ROUTER) {
      reinterpret_cast<float4*>(router_out + base)[2 * idx]     = make_float4(r_f[0], r_f[1], r_f[2], r_f[3]);
      reinterpret_cast<float4*>(router_out + base)[2 * idx + 1] = make_float4(r_f[4], r_f[5], r_f[6], r_f[7]);
    }
  }
  pdl_trigger();
}

template <bool COMPACT>
__global__ void __launch_bounds__(512, 2) ffn_b2_1cta_kernel(
    const bf16* __restrict__ ffn_branch,
    const bf16* __restrict__ attn_branch,
    const float* __restrict__ stream0,
    const float* __restrict__ post_rstd1,
    const float* __restrict__ alpha12,
    const float* __restrict__ beta12,
    const float* __restrict__ beta2,
    const bf16* __restrict__ post_w2,
    const bf16* __restrict__ pre_w2,
    bf16* __restrict__ out,
    float* __restrict__ stream2_out,
    float post_eps, float pre_eps) {
  __shared__ float s_red[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x;
  const size_t base = (size_t)row * 8192;

  const float rstd1 = __ldg(post_rstd1 + row);
  float s1_scaled[2][8];
  uint4 postw_v[2];
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 512;
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(attn_branch + base) + idx);
    const float4 sv0 = __ldg(reinterpret_cast<const float4*>(stream0 + base) + 2 * idx);
    const float4 sv1 = __ldg(reinterpret_cast<const float4*>(stream0 + base) + 2 * idx + 1);
    const float4 a12_0 = __ldg(reinterpret_cast<const float4*>(alpha12) + 2 * idx);
    const float4 a12_1 = __ldg(reinterpret_cast<const float4*>(alpha12) + 2 * idx + 1);
    const float4 b12_0 = __ldg(reinterpret_cast<const float4*>(beta12) + 2 * idx);
    const float4 b12_1 = __ldg(reinterpret_cast<const float4*>(beta12) + 2 * idx + 1);
    postw_v[p] = __ldg(reinterpret_cast<const uint4*>(post_w2) + idx);

    const float s0_arr[8] = {sv0.x, sv0.y, sv0.z, sv0.w, sv1.x, sv1.y, sv1.z, sv1.w};
    const float a12_arr[8] = {a12_0.x, a12_0.y, a12_0.z, a12_0.w, a12_1.x, a12_1.y, a12_1.z, a12_1.w};
    const bf162* a2 = reinterpret_cast<const bf162*>(&av);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 af = __bfloat1622float2(a2[q]);
      const float na0 = bf16r(af.x * rstd1);
      const float na1 = bf16r(af.y * rstd1);
      const float b12_lo = (q == 0) ? b12_0.x : (q == 1) ? b12_0.z : (q == 2) ? b12_1.x : b12_1.z;
      const float b12_hi = (q == 0) ? b12_0.y : (q == 1) ? b12_0.w : (q == 2) ? b12_1.y : b12_1.w;
      s1_scaled[p][2 * q]     = fmaf(b12_lo, na0, a12_arr[2 * q] * s0_arr[2 * q]);
      s1_scaled[p][2 * q + 1] = fmaf(b12_hi, na1, a12_arr[2 * q + 1] * s0_arr[2 * q + 1]);
    }
  }

  pdl_wait();

  if constexpr (COMPACT) {
    uint4 fv_scaled[2];
    float post_ss = 0.f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const uint4 fv = __ldg(reinterpret_cast<const uint4*>(ffn_branch + base) + idx);
      const bf162* f2 = reinterpret_cast<const bf162*>(&fv);
      const bf162* pw2 = reinterpret_cast<const bf162*>(&postw_v[p]);
      bf162* fs2 = reinterpret_cast<bf162*>(&fv_scaled[p]);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bf162 prod = __hmul2(f2[q], pw2[q]);
        fs2[q] = prod;
        const float2 vf = __bfloat1622float2(prod);
        post_ss = fmaf(vf.x, vf.x, fmaf(vf.y, vf.y, post_ss));
      }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) post_ss += __shfl_xor_sync(0xffffffffu, post_ss, d);
    if (lane == 0) s_red[warp] = post_ss;
    __syncthreads();
    float tot_post = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_post += s_red[i];
    const float post_rstd = fast_rsqrt(tot_post * (1.f / 8192.f) + post_eps);

    float pre_ss = 0.f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const float4 b2_0 = __ldg(reinterpret_cast<const float4*>(beta2) + 2 * idx);
      const float4 b2_1 = __ldg(reinterpret_cast<const float4*>(beta2) + 2 * idx + 1);
      const float gb[8] = {b2_0.x, b2_0.y, b2_0.z, b2_0.w, b2_1.x, b2_1.y, b2_1.z, b2_1.w};
      const bf162* fs2 = reinterpret_cast<const bf162*>(&fv_scaled[p]);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 vf = __bfloat1622float2(fs2[q]);
        const float nf0 = bf16r(vf.x * post_rstd);
        const float nf1 = bf16r(vf.y * post_rstd);
        const float s2_0 = fmaf(gb[2 * q], nf0, s1_scaled[p][2 * q]);
        const float s2_1 = fmaf(gb[2 * q + 1], nf1, s1_scaled[p][2 * q + 1]);
        s1_scaled[p][2 * q] = s2_0;
        s1_scaled[p][2 * q + 1] = s2_1;
        pre_ss = fmaf(s2_0, s2_0, fmaf(s2_1, s2_1, pre_ss));
      }
      reinterpret_cast<float4*>(stream2_out + base)[2 * idx]     = make_float4(s1_scaled[p][0], s1_scaled[p][1], s1_scaled[p][2], s1_scaled[p][3]);
      reinterpret_cast<float4*>(stream2_out + base)[2 * idx + 1] = make_float4(s1_scaled[p][4], s1_scaled[p][5], s1_scaled[p][6], s1_scaled[p][7]);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) pre_ss += __shfl_xor_sync(0xffffffffu, pre_ss, d);
    if (lane == 0) s_red[16 + warp] = pre_ss;
    __syncthreads();
    float tot_pre = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_pre += s_red[16 + i];
    const float pre_rstd = fast_rsqrt(tot_pre * (1.f / 8192.f) + pre_eps);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const uint4 prew_v = __ldg(reinterpret_cast<const uint4*>(pre_w2) + idx);
      const bf162* w2 = reinterpret_cast<const bf162*>(&prew_v);
      uint32_t out_u[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 wf = __bfloat1622float2(w2[q]);
        out_u[q] = pack_bf16(s1_scaled[p][2 * q] * pre_rstd * wf.x, s1_scaled[p][2 * q + 1] * pre_rstd * wf.y);
      }
      stg128(out + base + idx * 8, out_u[0], out_u[1], out_u[2], out_u[3]);
    }
  } else {
    float f_val[2][8];
    float post_ss = 0.f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const uint4 fv = __ldg(reinterpret_cast<const uint4*>(ffn_branch + base) + idx);
      const bf162* f2 = reinterpret_cast<const bf162*>(&fv);
      const bf162* pw2 = reinterpret_cast<const bf162*>(&postw_v[p]);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 ff = __bfloat1622float2(f2[q]);
        const float2 pf = __bfloat1622float2(pw2[q]);
        const float v0 = bf16r(ff.x * pf.x);
        const float v1 = bf16r(ff.y * pf.y);
        f_val[p][2 * q] = v0;
        f_val[p][2 * q + 1] = v1;
        post_ss = fmaf(v0, v0, fmaf(v1, v1, post_ss));
      }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) post_ss += __shfl_xor_sync(0xffffffffu, post_ss, d);
    if (lane == 0) s_red[warp] = post_ss;
    __syncthreads();
    float tot_post = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_post += s_red[i];
    const float post_rstd = fast_rsqrt(tot_post * (1.f / 8192.f) + post_eps);

    float pre_ss = 0.f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const float4 b2_0 = __ldg(reinterpret_cast<const float4*>(beta2) + 2 * idx);
      const float4 b2_1 = __ldg(reinterpret_cast<const float4*>(beta2) + 2 * idx + 1);
      const float gb[8] = {b2_0.x, b2_0.y, b2_0.z, b2_0.w, b2_1.x, b2_1.y, b2_1.z, b2_1.w};
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float nf = bf16r(f_val[p][i] * post_rstd);
        const float s2 = fmaf(gb[i], nf, s1_scaled[p][i]);
        f_val[p][i] = s2;
        pre_ss = fmaf(s2, s2, pre_ss);
      }
      reinterpret_cast<float4*>(stream2_out + base)[2 * idx]     = make_float4(f_val[p][0], f_val[p][1], f_val[p][2], f_val[p][3]);
      reinterpret_cast<float4*>(stream2_out + base)[2 * idx + 1] = make_float4(f_val[p][4], f_val[p][5], f_val[p][6], f_val[p][7]);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) pre_ss += __shfl_xor_sync(0xffffffffu, pre_ss, d);
    if (lane == 0) s_red[16 + warp] = pre_ss;
    __syncthreads();
    float tot_pre = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_pre += s_red[16 + i];
    const float pre_rstd = fast_rsqrt(tot_pre * (1.f / 8192.f) + pre_eps);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 512;
      const uint4 prew_v = __ldg(reinterpret_cast<const uint4*>(pre_w2) + idx);
      const bf162* w2 = reinterpret_cast<const bf162*>(&prew_v);
      uint32_t out_u[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 wf = __bfloat1622float2(w2[q]);
        const float o0 = f_val[p][2 * q] * pre_rstd * wf.x;
        const float o1 = f_val[p][2 * q + 1] * pre_rstd * wf.y;
        out_u[q] = pack_bf16(o0, o1);
      }
      stg128(out + base + idx * 8, out_u[0], out_u[1], out_u[2], out_u[3]);
    }
  }
  pdl_trigger();
}
// ---------------- host side ----------------
template <typename Kernel, typename... Args>
void launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  cudaLaunchKernelEx(&config, kernel, args...);
}

template <bool G1>
void launch_tiny(const torch::Tensor& W, const torch::Tensor& gs, const torch::Tensor& B, torch::Tensor& out,
                 torch::Tensor& info, int R_alloc, int grid, const torch::Tensor& post_gain,
                 torch::Tensor& row_ss) {
  alignas(64) CUtensorMap b_map, b_map16;
  const cuuint64_t dims[3] = {64, (cuuint64_t)R_alloc, KSTEPS};
  const cuuint64_t strides[2] = {128, (cuuint64_t)R_alloc * 128};
  const cuuint32_t box[3] = {64, 8, TINY_KBS};
  const cuuint32_t elem_strides[3] = {1, 1, 1};
  const CUresult result = cuTensorMapEncodeTiled(&b_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
    B.data_ptr(), dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS, "tiny B tensor map failed: ", (int)result);
  const cuuint32_t box16[3] = {64, 16, TINY_KBS / 2};
  const CUresult result16 = cuTensorMapEncodeTiled(&b_map16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
    B.data_ptr(), dims, strides, box16, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result16 == CUDA_SUCCESS, "tiny N16 B tensor map failed: ", (int)result16);
  auto kern = moe_tiny_kernel<G1>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, TINY_SMEM); attr = true; }
  launch_pdl(kern, dim3(grid * 3), dim3(160), TINY_SMEM, at::cuda::getCurrentCUDAStream(),
    b_map, b_map16, W.data_ptr<uint8_t>(), gs.data_ptr<float>(),
    reinterpret_cast<const bf16*>(B.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), info.data_ptr<int>(),
    R_alloc, post_gain.data_ptr<float>(), row_ss.data_ptr<float>());
}
void moe_tiny(torch::Tensor W, torch::Tensor gs, torch::Tensor B, torch::Tensor out, torch::Tensor info,
              int64_t R_alloc, bool g1, int64_t grid, torch::Tensor post_gain, torch::Tensor row_ss) {
  if (g1) launch_tiny<true>(W, gs, B, out, info, R_alloc, grid, post_gain, row_ss);
  else launch_tiny<false>(W, gs, B, out, info, R_alloc, grid, post_gain, row_ss);
}

template <int WG_M, bool G1>
constexpr int gemm_stg() { return G1 ? bn_max<WG_M>() * 128 * WG_M : bn_max<WG_M>() * 256 * WG_M; }
template <int WG_M, bool G1>
constexpr int gemm_stages() {
  constexpr int per = bn_max<WG_M>() * 128 + 2 * WG_M * A_BLK;
  constexpr int s = (227 * 1024 - 2048 - gemm_stg<WG_M, G1>()) / per;
  return s > 8 ? 8 : s;
}
template <int WG_M, bool G1>
constexpr int gemm_smem() {
  return gemm_stages<WG_M, G1>() * (bn_max<WG_M>() * 128 + 2 * WG_M * A_BLK) + gemm_stg<WG_M, G1>() + 1024;
}

template <int WG_M, bool G1>
void launch_gemm(const torch::Tensor& W, const torch::Tensor& gs, const torch::Tensor& B, torch::Tensor& out,
                 torch::Tensor& info, int R_alloc, int grid, const torch::Tensor& post_gain, torch::Tensor& row_ss) {
  constexpr int ST = gemm_stages<WG_M, G1>();
  constexpr int SMEM = gemm_smem<WG_M, G1>();
  auto kern = (R_alloc <= 8192) ? moe_gemm_kernel<WG_M, G1, ST, true> : moe_gemm_kernel<WG_M, G1, ST, false>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_gemm_kernel<WG_M, G1, ST, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(moe_gemm_kernel<WG_M, G1, ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr = true;
  }
  launch_pdl(kern, dim3(grid), dim3(384), SMEM, at::cuda::getCurrentCUDAStream(),
      W.data_ptr<uint8_t>(), gs.data_ptr<float>(), reinterpret_cast<const bf16*>(B.data_ptr()),
      reinterpret_cast<bf16*>(out.data_ptr()), info.data_ptr<int>(), R_alloc, post_gain.data_ptr<float>(),
      row_ss.data_ptr<float>());
}

void moe_gemm(torch::Tensor W, torch::Tensor gs, torch::Tensor B, torch::Tensor out, torch::Tensor info,
              int64_t R_alloc, int64_t wg_m, bool g1, int64_t grid, torch::Tensor post_gain, torch::Tensor row_ss) {
  TORCH_CHECK(wg_m == 1, "only WG_M = 1 (128 x 256 tiles) is built");
  if (g1) launch_gemm<1, true>(W, gs, B, out, info, R_alloc, grid, post_gain, row_ss);
  else launch_gemm<1, false>(W, gs, B, out, info, R_alloc, grid, post_gain, row_ss);
}


static int host_fa3_num_splits(int b, int L, int seqlen_k, int window) {
  const int kBlockM = 192, kBlockN = 160;
  int seqlen_q_packgqa = L * 8;
  bool is_local = (window > 0);
  int seqlen_k_loaded = !is_local ? seqlen_k : std::max(0, std::min(seqlen_k, window + kBlockM));
  int num_n_blocks = (seqlen_k_loaded + kBlockN - 1) / kBlockN;
  int num_m_blocks = (seqlen_q_packgqa + kBlockM - 1) / kBlockM;
  int total_mblocks = b * 2 * num_m_blocks;
  int num_SMs = 132;
  if (total_mblocks >= (int)(0.8f * float(num_SMs))) return 1;
  if (num_n_blocks <= 4) return 1;
  int max_splits = std::min({128, num_SMs, num_n_blocks});
  float max_eff = 0.f;
  for (int s = 1; s <= max_splits; ++s) {
    float nw = float(total_mblocks * s) / float(num_SMs);
    float eff = nw / std::ceil(nw);
    if (eff > max_eff) max_eff = eff;
  }
  for (int s = 1; s <= max_splits; ++s) {
    float nw = float(total_mblocks * s) / float(num_SMs);
    float eff = nw / std::ceil(nw);
    if (eff >= 0.85f * max_eff) return s;
  }
  return 1;
}

int64_t qkv_prologue_gather(
    torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor q8, c10::optional<torch::Tensor> kc_, c10::optional<torch::Tensor> vc_,
    torch::Tensor page_table, torch::Tensor cache_seqlens, c10::optional<torch::Tensor> n_out_,
    c10::optional<torch::Tensor> fa3_meta_, int64_t B, int64_t L, int64_t window, int64_t page_size,
    bool rope, bool scaled, double eps) {
  const int T = qkv.size(0);
  const int qkv_blocks = (T * 5 * 32 + 255) / 256;
  const bool contig = kc_.has_value();
  const int max_pages = page_table.size(1);
  const int max_len = contig ? kc_.value().size(1) : (max_pages * (int)page_size);
  int num_splits = 1;
  int* meta_ptr = fa3_meta_.has_value() ? fa3_meta_.value().data_ptr<int>() : nullptr;
  int* n_out_ptr = n_out_.has_value() ? n_out_.value().data_ptr<int>() : nullptr;
  uint8_t* kc_ptr = contig ? reinterpret_cast<uint8_t*>(kc_.value().data_ptr()) : nullptr;
  uint8_t* vc_ptr = contig ? reinterpret_cast<uint8_t*>(vc_.value().data_ptr()) : nullptr;

  if (meta_ptr != nullptr) {
    num_splits = host_fa3_num_splits((int)B, (int)L, max_len, (int)window);
  }
  int gather_blocks_per_b = 0;
  if (contig) {
    int max_cached_est = window > 0 ? (int)window + 160 : std::max(160, max_len - (int)L + 160);
    int needed = (max_cached_est * 8 + 255) / 256;
    gather_blocks_per_b = std::min(1056 / (int)B, std::max(1, needed));
  }
  const int total_blocks = qkv_blocks + (int)B * gather_blocks_per_b;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto kernel_fn) {
    launch_pdl(kernel_fn, dim3(total_blocks), dim3(256), 0, stream,
        reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
        cache_loc.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(q8.data_ptr()), kc_ptr, vc_ptr, page_table.data_ptr<int>(),
        cache_seqlens.data_ptr<int>(), n_out_ptr, meta_ptr,
        T, (int)B, (int)L, (int)window, max_len, max_pages, (int)page_size,
        rope ? 1 : 0, scaled ? 1 : 0, (float)eps, num_splits, qkv_blocks, gather_blocks_per_b);
  };

  if (!contig) {
    launch(qkv_prologue_gather_kernel<false, true, true>);
  } else if (page_size == 1) {
    if (B == 1) launch(qkv_prologue_gather_kernel<true, true, true>);
    else        launch(qkv_prologue_gather_kernel<true, true, false>);
  } else {
    if (B == 1) launch(qkv_prologue_gather_kernel<true, false, true>);
    else        launch(qkv_prologue_gather_kernel<true, false, false>);
  }
  return num_splits;
}

int64_t qkv_prologue(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
                     torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                     torch::Tensor q8, bool rope, bool scaled, double eps,
                     c10::optional<torch::Tensor> cache_seqlens_, c10::optional<torch::Tensor> fa3_meta_,
                     int64_t B_fa3, int64_t L_fa3, int64_t seqlen_k_fa3, int64_t window_fa3) {
  const int T = qkv.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (T <= 4096) {
    const int grid = (T * 5 + 7) / 8;
    auto go = [&](auto k) {
      launch_pdl(k, dim3(grid), dim3(256), 0, stream,
          reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
          cache_loc.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
          reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
          reinterpret_cast<uint8_t*>(q8.data_ptr()), T, (float)eps);
    };
    if (rope) { if (scaled) go(qkv_prol_5w_kernel<true, true>); else go(qkv_prol_5w_kernel<true, false>); }
    else { if (scaled) go(qkv_prol_5w_kernel<false, true>); else go(qkv_prol_5w_kernel<false, false>); }
  } else {
    const int grid = (T * 3 + 7) / 8;
    auto go = [&](auto k) {
      launch_pdl(k, dim3(grid), dim3(256), 0, stream,
          reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
          cache_loc.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
          reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
          reinterpret_cast<uint8_t*>(q8.data_ptr()), T, (float)eps);
    };
    if (rope) { if (scaled) go(qkv_prol_3w_kernel<true, true>); else go(qkv_prol_3w_kernel<true, false>); }
    else { if (scaled) go(qkv_prol_3w_kernel<false, true>); else go(qkv_prol_3w_kernel<false, false>); }
  }
  return 1;
}


int64_t gather_kv(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window,
                  c10::optional<torch::Tensor> fa3_meta_) {
  const int B = kc.size(0), max_len = kc.size(1);
  int num_splits = 1;
  int* meta_ptr = nullptr;
  if (fa3_meta_.has_value()) {
    meta_ptr = fa3_meta_.value().data_ptr<int>();
    num_splits = host_fa3_num_splits(B, (int)L, max_len, (int)window);
  }
  dim3 grid(max_len > (int)L ? std::max(1, 1056 / B) : 528, B);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (page_size == 1)
    launch_pdl(gather_kv_kernel<true>, grid, dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()), reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
        page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()),
        reinterpret_cast<uint8_t*>(vc.data_ptr()), n_out.data_ptr<int>(), (int)page_table.size(1), 1,
        (int)L, (int)window, max_len, meta_ptr, num_splits);
  else
    launch_pdl(gather_kv_kernel<false>, grid, dim3(256), 0, stream,
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()), reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
        page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), reinterpret_cast<uint8_t*>(kc.data_ptr()),
        reinterpret_cast<uint8_t*>(vc.data_ptr()), n_out.data_ptr<int>(), (int)page_table.size(1), (int)page_size,
        (int)L, (int)window, max_len, meta_ptr, num_splits);
  return num_splits;
}

torch::Tensor get_tr() {
  auto out = torch::zeros({132 * 64 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
#ifdef DBG_TR
  cudaMemcpyFromSymbol(out.data_ptr(), g_tr, sizeof(unsigned long long) * 132 * 64 * 8);
#endif
  return out;
}

torch::Tensor get_ts() {
  auto out = torch::zeros({132 * 16}, torch::dtype(torch::kInt64).device(torch::kCUDA));
#ifdef DBG_TS
  cudaMemcpyFromSymbol(out.data_ptr(), g_ts, sizeof(unsigned long long) * 132 * 16);
#endif
  return out;
}

void moe_align(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor info, torch::Tensor route_pos) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n_routes = topk_ids.numel();
  const int grid = (n_routes + ROUTES_PER_CTA - 1) / ROUTES_PER_CTA;
  cudaMemsetAsync(info.data_ptr<int>() + INFO_SCRATCH, 0, 64 * sizeof(int), stream);
  moe_count_kernel<<<grid, 512, 0, stream>>>(topk_ids.data_ptr<int>(), local_start.data_ptr<int>(), n_routes,
                                            info.data_ptr<int>());
  moe_pos_kernel<<<grid, 512, 0, stream>>>(topk_ids.data_ptr<int>(), local_start.data_ptr<int>(), n_routes,
                                          info.data_ptr<int>(), route_pos.data_ptr<int>());
}

void scatter_norm(torch::Tensor x, torch::Tensor gain, torch::Tensor route_pos, torch::Tensor P, int64_t R_alloc,
                  double eps, torch::Tensor row_ss) {
  const int T = x.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kFloat)
    launch_pdl(scatter_norm_kernel<true, false>, dim3(T), dim3(256), 0, stream, x.data_ptr(), (int)x.stride(0), gain.data_ptr<float>(),
        route_pos.data_ptr<int>(), reinterpret_cast<bf16*>(P.data_ptr()), (int)R_alloc, (float)eps, row_ss.data_ptr<float>(), (int*)nullptr);
  else
    launch_pdl(scatter_norm_kernel<false, false>, dim3(T), dim3(256), 0, stream, x.data_ptr(), (int)x.stride(0), gain.data_ptr<float>(),
        route_pos.data_ptr<int>(), reinterpret_cast<bf16*>(P.data_ptr()), (int)R_alloc, (float)eps, row_ss.data_ptr<float>(), (int*)nullptr);
}

void combine(torch::Tensor y, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor gain, torch::Tensor row_ss,
             torch::Tensor out, double eps) {
  const int T = out.size(0);
  launch_pdl(combine_kernel, dim3(T), dim3(256), 0, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const bf16*>(y.data_ptr()), route_pos.data_ptr<int>(), topk_w.data_ptr<float>(),
      gain.data_ptr<float>(), row_ss.data_ptr<float>(), reinterpret_cast<bf16*>(out.data_ptr()), (float)eps);
}

void routing_fused(torch::Tensor hi, torch::Tensor lo, bool has_lo, torch::Tensor bias, torch::Tensor local_start,
                   torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor info, torch::Tensor route_pos) {
  const int T = hi.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (has_lo)
    launch_pdl(routing_fused_kernel<true>, dim3((T + 3) / 4), dim3(128), 0, stream, hi.data_ptr<float>(), (int)hi.stride(0),
      lo.data_ptr<float>(), (int)lo.stride(0), bias.data_ptr<float>(), local_start.data_ptr<int>(),
      topk_w.data_ptr<float>(), topk_ids.data_ptr<int>(), info.data_ptr<int>(), route_pos.data_ptr<int>(), T);
  else
    launch_pdl(routing_fused_kernel<false>, dim3((T + 3) / 4), dim3(128), 0, stream, hi.data_ptr<float>(), (int)hi.stride(0),
      (const float*)nullptr, 0, bias.data_ptr<float>(), local_start.data_ptr<int>(), topk_w.data_ptr<float>(),
      topk_ids.data_ptr<int>(), info.data_ptr<int>(), route_pos.data_ptr<int>(), T);
}


void attn_b1(torch::Tensor branch, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
             torch::Tensor pre_w, torch::Tensor out, torch::Tensor post_rstd_out,
             c10::optional<torch::Tensor> router_out_, double post_eps, double pre_eps) {
  const int T = branch.size(0);
  auto s = at::cuda::getCurrentCUDAStream();
  if (router_out_.has_value()) {
    launch_pdl(attn_b1_1cta_kernel<true>, dim3(T), dim3(512), 0, s,
        reinterpret_cast<const bf16*>(branch.data_ptr()), stream.data_ptr<float>(),
        alpha.data_ptr<float>(), beta.data_ptr<float>(), reinterpret_cast<const bf16*>(pre_w.data_ptr()),
        reinterpret_cast<bf16*>(out.data_ptr()), post_rstd_out.data_ptr<float>(),
        router_out_.value().data_ptr<float>(), (float)post_eps, (float)pre_eps);
  } else {
    launch_pdl(attn_b1_1cta_kernel<false>, dim3(T), dim3(512), 0, s,
        reinterpret_cast<const bf16*>(branch.data_ptr()), stream.data_ptr<float>(),
        alpha.data_ptr<float>(), beta.data_ptr<float>(), reinterpret_cast<const bf16*>(pre_w.data_ptr()),
        reinterpret_cast<bf16*>(out.data_ptr()), post_rstd_out.data_ptr<float>(),
        (float*)nullptr, (float)post_eps, (float)pre_eps);
  }
}

void ffn_b2(torch::Tensor ffn_branch, torch::Tensor attn_branch, torch::Tensor stream0, torch::Tensor post_rstd1,
            torch::Tensor alpha12, torch::Tensor beta12, torch::Tensor beta2,
            torch::Tensor post_w2, torch::Tensor pre_w2, torch::Tensor out, torch::Tensor stream2_out,
            double post_eps, double pre_eps) {
  const int T = ffn_branch.size(0);
  auto s = at::cuda::getCurrentCUDAStream();
  if (T >= 2048) {
    launch_pdl(ffn_b2_1cta_kernel<true>, dim3(T), dim3(512), 0, s,
        reinterpret_cast<const bf16*>(ffn_branch.data_ptr()), reinterpret_cast<const bf16*>(attn_branch.data_ptr()),
        stream0.data_ptr<float>(), post_rstd1.data_ptr<float>(),
        alpha12.data_ptr<float>(), beta12.data_ptr<float>(), beta2.data_ptr<float>(),
        reinterpret_cast<const bf16*>(post_w2.data_ptr()), reinterpret_cast<const bf16*>(pre_w2.data_ptr()),
        reinterpret_cast<bf16*>(out.data_ptr()), stream2_out.data_ptr<float>(),
        (float)post_eps, (float)pre_eps);
  } else {
    launch_pdl(ffn_b2_1cta_kernel<false>, dim3(T), dim3(512), 0, s,
        reinterpret_cast<const bf16*>(ffn_branch.data_ptr()), reinterpret_cast<const bf16*>(attn_branch.data_ptr()),
        stream0.data_ptr<float>(), post_rstd1.data_ptr<float>(),
        alpha12.data_ptr<float>(), beta12.data_ptr<float>(), beta2.data_ptr<float>(),
        reinterpret_cast<const bf16*>(post_w2.data_ptr()), reinterpret_cast<const bf16*>(pre_w2.data_ptr()),
        reinterpret_cast<bf16*>(out.data_ptr()), stream2_out.data_ptr<float>(),
        (float)post_eps, (float)pre_eps);
  }
}

void scatter_norm_routed(torch::Tensor x, torch::Tensor gain, torch::Tensor route_pos, torch::Tensor P,
                         int64_t R_alloc, double eps, torch::Tensor row_ss, torch::Tensor info) {
  const int T = x.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kFloat)
    launch_pdl(scatter_norm_kernel<true, true>, dim3(T), dim3(256), 0, stream, x.data_ptr(), (int)x.stride(0), gain.data_ptr<float>(),
      route_pos.data_ptr<int>(), reinterpret_cast<bf16*>(P.data_ptr()), (int)R_alloc, (float)eps,
      row_ss.data_ptr<float>(), info.data_ptr<int>());
  else
    launch_pdl(scatter_norm_kernel<false, true>, dim3(T), dim3(256), 0, stream, x.data_ptr(), (int)x.stride(0), gain.data_ptr<float>(),
      route_pos.data_ptr<int>(), reinterpret_cast<bf16*>(P.data_ptr()), (int)R_alloc, (float)eps,
      row_ss.data_ptr<float>(), info.data_ptr<int>());
}

"""

CPP_SRC = r"""

void attn_b1(torch::Tensor branch, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
             torch::Tensor pre_w, torch::Tensor out, torch::Tensor post_rstd_out,
             c10::optional<torch::Tensor> router_out_, double post_eps, double pre_eps);
void ffn_b2(torch::Tensor ffn_branch, torch::Tensor attn_branch, torch::Tensor stream0, torch::Tensor post_rstd1,
            torch::Tensor alpha12, torch::Tensor beta12, torch::Tensor beta2,
            torch::Tensor post_w2, torch::Tensor pre_w2, torch::Tensor out, torch::Tensor stream2_out,
            double post_eps, double pre_eps);
void moe_tiny(torch::Tensor W, torch::Tensor gs, torch::Tensor B, torch::Tensor out, torch::Tensor info,
              int64_t R_alloc, bool g1, int64_t grid, torch::Tensor post_gain, torch::Tensor row_ss);

void moe_gemm(torch::Tensor W, torch::Tensor gs, torch::Tensor B, torch::Tensor out, torch::Tensor info,
              int64_t R_alloc, int64_t wg_m, bool g1, int64_t grid, torch::Tensor post_gain, torch::Tensor row_ss);
void moe_align(torch::Tensor topk_ids, torch::Tensor local_start, torch::Tensor info, torch::Tensor route_pos);
torch::Tensor get_ts();
torch::Tensor get_tr();
int64_t qkv_prologue_gather(
    torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor q8, c10::optional<torch::Tensor> kc_, c10::optional<torch::Tensor> vc_,
    torch::Tensor page_table, torch::Tensor cache_seqlens, c10::optional<torch::Tensor> n_out_,
    c10::optional<torch::Tensor> fa3_meta_, int64_t B, int64_t L, int64_t window, int64_t page_size,
    bool rope, bool scaled, double eps);
int64_t qkv_prologue(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
                     torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                     torch::Tensor q8, bool rope, bool scaled, double eps,
                     c10::optional<torch::Tensor> cache_seqlens_, c10::optional<torch::Tensor> fa3_meta_,
                     int64_t B_fa3, int64_t L_fa3, int64_t seqlen_k_fa3, int64_t window_fa3);
void scatter_norm(torch::Tensor x, torch::Tensor gain, torch::Tensor route_pos, torch::Tensor P, int64_t R_alloc,
                  double eps, torch::Tensor row_ss);
void combine(torch::Tensor y, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor gain, torch::Tensor row_ss,
             torch::Tensor out, double eps);
int64_t gather_kv(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window,
                  c10::optional<torch::Tensor> fa3_meta_);

void routing_fused(torch::Tensor hi, torch::Tensor lo, bool has_lo, torch::Tensor bias, torch::Tensor local_start,
                   torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor info, torch::Tensor route_pos);
void scatter_norm_routed(torch::Tensor x, torch::Tensor gain, torch::Tensor route_pos, torch::Tensor P,
                         int64_t R_alloc, double eps, torch::Tensor row_ss, torch::Tensor info);

"""


def cuda_source():
    specs = "".join(f"template <> DEVI void wgmma_rs<{n}>(float* d, const uint32_t* a0, const uint32_t* a1, uint32_t desc, int s) "
                    f"{{ wgmma_rs_n{n}(d, a0, a1, desc, s); }}\n" for n in BN_LIST)
    return (CUDA_SRC.replace("WGMMA_DEFS", "".join(_wgmma_rs(n) for n in BN_LIST))
            .replace("WGMMA_SPECS", specs))


def build(verbose=False, dbg=0):
    src = cuda_source()
    if dbg == 9:
        src = "#define DBG_TS 1\n" + src
    elif dbg == 8:
        src = "#define DBG_TR 1\n" + src
    elif dbg:
        src = f"#define DBG_MODE {dbg}\n" + src
    src = src.replace("#define DEVI", "namespace muse_b82_s3 {\n#define DEVI", 1) + "\n}\n"
    cpp = "namespace muse_b82_s3 {\n" + CPP_SRC + "\n}\nusing namespace muse_b82_s3;\n"
    return load_inline(
        "muse_prefill_b82_s3", cpp_sources=cpp, cuda_sources=src,
        functions=["moe_gemm", "moe_tiny", "moe_align", "scatter_norm", "combine", "get_ts", "get_tr", "qkv_prologue", "qkv_prologue_gather", "gather_kv", "routing_fused", "scatter_norm_routed", "attn_b1", "ffn_b2"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
                           "-Xptxas=-v" if verbose else "-lineinfo"],
        extra_ldflags=["-lcuda"],
        verbose=verbose)


# ---------------- weight repacking (prepare) ----------------
# Bit positions of each value's 3-bit magnitude and sign in a thread's 32-bit word, per output
# register o (0: row g, k 2c..; 1: row g+8, k 2c..; 2: row g, k 2c+8..; 3: row g+8, k 2c+8..) and
# half h (0: lower bf16, 1: upper).
MAG_BITS = ((6, 7, 8), (3, 4, 5), (0, 1, 2), (14, 10, 11))
SIGN_BITS = (15, 12, 9, 13)


def _scale_codes(sf):
    """E4M3 block scales (already non-negative, non-zero) -> UE5M3 codes: s = 2^E (1 + m/8),
    code = ((E + 10) << 3) | m, so bf16 bits (code << 4) + (236 << 7) = s * 2^119."""
    s = sf.float()
    mant, expo = torch.frexp(s)  # s = mant * 2^expo, mant in [0.5, 1)
    E = expo - 1
    m = torch.round((mant * 2 - 1) * 8).to(torch.int32)
    assert bool(((mant * 2 - 1) * 8 == m.float()).all()), "scale not representable"
    assert int(E.min()) >= -9 and int(E.max()) <= 8
    return (((E + 10) << 3) | m).to(torch.uint8)


def pack_expert(w, sf, perm=None, wg_m=1):
    """One expert: w uint8 [M, K/2] (E2M1 pairs, low nibble first), sf e4m3 [M, K/16] ->
    bytes [M/BM m-tiles, 64 k-steps, 2*wg_m*2560] in the kernel's per-thread layout (BM = 128*wg_m)."""
    M, KH = w.shape
    K = KH * 2
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(M, K).to(torch.int32)
    s = sf.float()
    neg = (s < 0) | ((s == 0) & torch.signbit(s))
    zero = s == 0
    blk = lambda m: m.repeat_interleave(16, dim=-1)  # noqa: E731
    codes = torch.where(blk(neg & ~zero), codes ^ 8, codes)
    codes = torch.where(blk(zero), torch.zeros_like(codes), codes)
    s = torch.where(zero, torch.full_like(s, 2.0 ** -9), s.abs())
    scodes = _scale_codes(s)
    if perm is not None:
        codes = codes[perm]
        scodes = scodes[perm]
    nb = M // 64
    # codes [b, w, rsel, g, ks, j, khalf, c, h] -> [b, ks, w, g, c, j, khalf, rsel, h]
    c9 = codes.view(nb, 4, 2, 8, K // 64, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8)
    mag = (c9 & 7).to(torch.int64)
    sgn = ((c9 >> 3) & 1).to(torch.int64)
    word = torch.zeros(c9.shape[:6], dtype=torch.int64, device=w.device)
    for khalf in range(2):
        for rsel in range(2):
            o = rsel + 2 * khalf
            for h in range(2):
                for bit in range(3):
                    word |= ((mag[..., khalf, rsel, h] >> bit) & 1) << (MAG_BITS[o][bit] + 16 * h)
                word |= sgn[..., khalf, rsel, h] << (SIGN_BITS[o] + 16 * h)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)  # [b, ks, w, g, c, j]
    packed = word.reshape(nb, K // 64, 128 * 4).view(torch.uint8).reshape(nb, K // 64, 2048)
    # scales as the bf16 bits of s * 2^119 ((code << 4) + 0x7600, exact): [b, w, rsel, g, ks, j] ->
    # [b, ks, w, g, j, rsel], so word j of a thread's 16 bytes is (row g, row g + 8) for k16 step j.
    sbits = ((scodes.to(torch.int32) << 4) + 0x7600).to(torch.int16)
    s7 = sbits.view(nb, 4, 2, 8, K // 64, 4).permute(0, 4, 1, 3, 5, 2).reshape(nb, K // 64, 256)
    s7 = s7.contiguous().view(torch.uint8).reshape(nb, K // 64, 512)
    # per m-tile (nblk = 2*wg_m blocks): [codes of each block, then scales of each block]
    nblk = 2 * wg_m
    p2 = packed.view(nb // nblk, nblk, K // 64, 2048).permute(0, 2, 1, 3).reshape(nb // nblk, K // 64, nblk * 2048)
    s2 = s7.view(nb // nblk, nblk, K // 64, 512).permute(0, 2, 1, 3).reshape(nb // nblk, K // 64, nblk * 512)
    return torch.cat((p2, s2), dim=-1).contiguous()


def gemm1_perm(device):
    """Row order of W13 in the kernel: m64 block b, warp w, rows g / g+8 = gate / up of feature
    32b + 8w + g."""
    p = torch.arange(8192, device=device)
    b, rr = p // 64, p % 64
    w, rsel, g = rr // 16, (rr // 8) % 2, rr % 8
    return 32 * b + 8 * w + g + 4096 * rsel


def pack_all(w, sf, perm=None, wg_m=1):
    return torch.stack([pack_expert(w[e], sf[e], perm, wg_m) for e in range(w.shape[0])]).contiguous()
def pack_tiny(packed):
    e, mt, nk, _ = packed.shape
    codes = packed[..., :4096].reshape(e, mt, nk, 4, 1024).permute(0, 1, 3, 2, 4)
    sf_bits = packed[..., 4096:].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    scales = ((sf_bits - 0x7600) >> 4).to(torch.uint8).reshape(e, mt, nk, 4, 128).permute(0, 1, 3, 2, 4)
    return torch.cat((codes, scales), dim=-1).reshape(e, mt * 4, nk, 1152).contiguous()

# ==== MOE END ====


_MOE = build()

# ---------------- fa8: FP8 prefill attention (f16 scores, e4m3 byte-domain softmax, [V^T | 1] PV) ----------------
FA8_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace fa8ns_s3 {
typedef uint32_t u32;
typedef uint16_t u16;
typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

#ifndef FA8_B8
#define FA8_B8 56      // P bias: P = 2^(y + B8/8), y = log2 of the softmax weight relative to the reference max
#endif
#ifndef FA8_T8
#define FA8_T8 13      // rescale threshold (byte units = 1/8 log2); T8 + B8 <= 69 keeps the byte <= 126 (448)
#endif
#ifndef FA8_SCHED3
#define FA8_SCHED3 1   // with FA8_SCHED 2: single-buffered halves, QK_B(t) | sA | PV_A | sB | PV_B | QK_A(t+1)
#endif
#ifndef FA8_SCHED
#define FA8_SCHED 0    // 2: half-tile QK/PV pipeline; 1: QK two tiles ahead (needs regs); 0: QK(t)+PV(t-1)
#endif

DEVI u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p) & 0x00ffffffu; }
DEVI u32 elect_one() {
  u32 pred = 0;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.b32 %0, 1, 0, p;\n}\n" : "=r"(pred));
  return pred;
}
DEVI void mbar_init(u32 bar, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEVI void mbar_expect_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_wait(u32 bar, u32 ph) {
  u32 ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  } while (!ok);
}
DEVI void tma_load_2d(u32 dst, const CUtensorMap* map, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEVI void tma_load_3d(u32 dst, const CUtensorMap* map, int c0, int c1, int c2, u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI void st_shared_u32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_u(u32* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> DEVI void fence_f(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
DEVI void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI u32 hmax2(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI u32 hfma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI u32 hfma2_relu(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEVI float h2f_lo(u32 x) { float f; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(f) : "r"(x)); return f; }
DEVI float h2f_hi(u32 x) { float f; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(f) : "r"(x)); return f; }
DEVI u16 f2h_rm(float x) { u16 h; asm("cvt.rm.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
DEVI u16 f2h_rn(float x) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
DEVI float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEVI u32 gt_f16x2_any(u32 a, u32 b) {
  u32 r;
  asm("{\n.reg .pred x, y;\nsetp.gt.f16x2 x|y, %1, %2;\nor.pred x, x, y;\nselp.u32 %0, 1, 0, x;\n}\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI float rsqf(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI u32 pack_bf16(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI float bf_lo(u32 w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
DEVI float sigmoidf_fast(float x) { return rcpf(1.f + ex2f(-1.4426950408889634f * x)); }


DEVI void wgmma_qk(u32* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 dlo, u32 dhi, int scale_d) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, %38, 0;\nmov.b64 db, {%36, %37};\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, p, 1, 1;\n}\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(dlo), "r"(dhi), "r"(scale_d));
}


DEVI void wgmma_qk64(u32* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 dlo, u32 dhi, int scale_d) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, %22, 0;\nmov.b64 db, {%20, %21};\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, p, 1, 1;\n}\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(dlo), "r"(dhi), "r"(scale_d));
}


DEVI void wgmma_pv(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 dlo, u32 dhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(dlo), "r"(dhi));
}

DEVI void wgmma_qk_x2(u32* d, const u32* qa, u32 dlo, u32 dhi) {
  asm volatile("{\n.reg .pred p0, p1;\n.reg .b64 db;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\nmov.b64 db, {%40, %41};\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, p0, 1, 1;\n"
               "add.s64 db, db, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%36, %37, %38, %39}, db, p1, 1, 1;\n}\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "r"(dlo), "r"(dhi));
}

DEVI void wgmma_pv_x4(float* d, const u32* P, u32 dlo, u32 dhi) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, 1, 0;\nmov.b64 db, {%52, %53};\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, db, p, 1, 1;\n"
               "add.s64 db, db, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%40, %41, %42, %43}, db, p, 1, 1;\n"
               "add.s64 db, db, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%44, %45, %46, %47}, db, p, 1, 1;\n"
               "add.s64 db, db, 2;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%48, %49, %50, %51}, db, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "r"(P[0]), "r"(P[1]), "r"(P[2]), "r"(P[3]), "r"(P[4]), "r"(P[5]), "r"(P[6]), "r"(P[7]), "r"(P[8]), "r"(P[9]), "r"(P[10]), "r"(P[11]), "r"(P[12]), "r"(P[13]), "r"(P[14]), "r"(P[15]), "r"(dlo), "r"(dhi));
}


constexpr int BN = 128;              // keys per tile
constexpr int K_STAGE = BN * 64;     // [128 keys][64 B] e4m3, 64B swizzle
constexpr int V_STAGE = 72 * BN;     // [72 rows][128 B] e4m3, 128B swizzle (rows 64..71: ones row, zeros)
constexpr int Q_WG = 64 * 64;        // [64 rows][64 B] per consumer warpgroup, 64B swizzle

template <int NC> struct Cfg {
  static constexpr int QPB = 8 * NC;
  static constexpr int ST = NC == 2 ? 8 : 6;
  static constexpr int K_OFF = NC * Q_WG;
  static constexpr int V_OFF = K_OFF + ST * K_STAGE;
  static constexpr int BAR_OFF = V_OFF + ST * V_STAGE;
  static constexpr int SMEM = BAR_OFF + 8 * (2 * ST + 2) + 1024;
  static constexpr int CREG = NC == 2 ? 240 : 160;
};

struct Params {
  const int* n_keys;
  const bf16* gate;
  bf16* out;
  float* part_o;
  float* part_ml;
  const float* k_scale;
  const float* v_scale;
  int gate_stride, B, L, LP, window, num_mb, num_splits, total_units, T;
  float sm_scale;
};

struct Unit { int b, kh, split, t0, t1, qrel0, qi0; };

template <int QPB, bool SHFL = false>
DEVI Unit get_unit(const Params& p, int u) {
  Unit w;
  const int S = p.num_splits, BH = 2 * p.B;
  const int us = u / S;
  w.split = u - us * S;
  const int mbr = us / BH, bh = us - mbr * BH;
  const int mb = p.num_mb - 1 - mbr;  // longest (latest queries) first
  w.b = bh >> 1;
  w.kh = bh & 1;
  const int raw_n = __ldg(p.n_keys + w.b);
  const int n = SHFL ? __shfl_sync(0xffffffffu, raw_n, 0) : raw_n;
  w.qi0 = mb * QPB;
  const int qlast = min(w.qi0 + QPB, p.L) - 1;
  w.qrel0 = n - p.L + w.qi0;
  const int qrl = n - p.L + qlast;
  const int klo = p.window ? max(0, w.qrel0 - p.window + 1) : 0;
  const int tlo = klo / BN, thi = qrl / BN + 1;
  if (S == 1) {
    w.t0 = tlo;
    w.t1 = thi;
  } else {
    const int per = (thi - tlo + S - 1) / S;
    w.t0 = min(thi, tlo + w.split * per);
    w.t1 = min(thi, w.t0 + per);
  }
  return w;
}

DEVI u32 mask_half(u32 x, int e) { return e ? ((x & 0x0000FFFFu) | 0xFC000000u) : ((x & 0xFFFF0000u) | 0x0000FC00u); }

// Reference max update for one row: z = the row's max score in byte units (8 log2). Returns the new constant c
// (f16 splat) with c = 56 + B8 - zref exact in f16, zref >= ceil(z); the f16 threshold (raw score units).
DEVI void new_ref(float z, float inv_csc8, float& zref, u32& c2, u16& thr) {
  const float c = 56.f + (float)FA8_B8 - ceilf(z);
  const u16 ch = f2h_rm(fmaxf(c, -65000.f));
  zref = 56.f + (float)FA8_B8 - h2f(ch);
  c2 = (u32)ch * 0x00010001u;
  thr = f2h_rm((zref + (float)FA8_T8) * inv_csc8);
}

template <int NC, bool RELU>
__global__ void __launch_bounds__(128 * (NC + 1), 1) fa8_fwd_kernel(
    const __grid_constant__ CUtensorMap q_map, const __grid_constant__ CUtensorMap k_map,
    const __grid_constant__ CUtensorMap v_map, const Params p) {
  using C = Cfg<NC>;
  constexpr int ST = C::ST, QPB = C::QPB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const u32 sbase = __shfl_sync(0xffffffffu, (smem_u32(smem_raw) + 1023u) & ~1023u, 0);
  const u32 sQ = sbase, sK = sbase + C::K_OFF, sV = sbase + C::V_OFF, bar = sbase + C::BAR_OFF;
  const u32 qfull = bar + 16 * ST, qempty = bar + 16 * ST + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // ones row of [V^T | 1] (row 64 = 1.0 = e4m3 0x38, rows 65..71 = 0) in every stage, written once
  for (int i = tid; i < ST * 256; i += blockDim.x) {
    const int s = i >> 8, wi = i & 255;
    st_shared_u32(sV + s * V_STAGE + 8192 + wi * 4, wi < 32 ? 0x38383838u : 0u);
  }
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) {
      mbar_init(bar + 8 * s, 1);
      mbar_init(bar + 8 * (ST + s), 4 * NC);
    }
    mbar_init(qfull, 1);
    mbar_init(qempty, 4 * NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fence_proxy_async();
  __syncthreads();

  if (warp < 4) {
    // ---------------- producer: one thread issues all TMA loads ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (warp == 0 && elect_one()) {
      pdl_wait();
      int s = 0;
      u32 ph = 0, uc = 0;
      for (int u = blockIdx.x; u < p.total_units; u += gridDim.x) {
        const Unit w = get_unit<QPB>(p, u);
        if (w.t1 <= w.t0) continue;
        mbar_wait(qempty, (uc & 1) ^ 1);
        mbar_expect_tx(qfull, NC * Q_WG);
        tma_load_3d(sQ, &q_map, 0, 8 * w.kh, w.b * p.L + w.qi0, qfull);
        ++uc;
        for (int t = w.t0; t < w.t1; ++t) {
          mbar_wait(bar + 8 * (ST + s), ph ^ 1);
          mbar_expect_tx(bar + 8 * s, K_STAGE + 64 * BN);
          tma_load_3d(sK + s * K_STAGE, &k_map, 0, w.kh, w.b * p.LP + t * BN, bar + 8 * s);
          tma_load_2d(sV + s * V_STAGE, &v_map, t * BN, (2 * w.b + w.kh) * 64, bar + 8 * s);
          if (++s == ST) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }

  // ---------------- consumers ----------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::CREG) : "memory");
  const int cw = (warp >> 2) - 1, w4 = warp & 3, g = lane >> 2, tq = lane & 3;
  const float kscale = __uint_as_float(__shfl_sync(0xffffffffu, __float_as_uint(__ldg(p.k_scale)), 0));
  const float vscale = __uint_as_float(__shfl_sync(0xffffffffu, __float_as_uint(__ldg(p.v_scale)), 0));
  const u16 csc8_h = f2h_rn(8.f * p.sm_scale * kscale * 1.4426950408889634f);
  const u32 csc8h = (u32)csc8_h * 0x00010001u;
  const float csc8f = h2f(csc8_h), inv_csc8 = rcpf(csc8f);
  const u32 MAGIC2 = 0x66006600u;  // f16 1536 = 1.5 * 2^10: integer bytes land in the low mantissa bits
  const int qrow = 64 * cw + 16 * w4 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const u32 qaddr0 = sQ + qrow * 64 + ((((lane >> 4)) ^ ((qrow >> 1) & 3)) << 4);
  const u32 qaddr1 = sQ + qrow * 64 + (((2 + (lane >> 4)) ^ ((qrow >> 1) & 3)) << 4);
  const u32 khi = 32u | (2u << 30);  // SBO 512 B, 64B swizzle
  const u32 vhi = 64u | (1u << 30);  // SBO 1024 B, 128B swizzle
  const u32 klo0 = ((sK & 0x3FFFFu) >> 4) | (1u << 16);
  const u32 vlo0 = ((sV & 0x3FFFFu) >> 4) | (1u << 16);
  const int qqA = 8 * cw + 2 * w4;  // query of row g (row g + 8: qqA + 1); head g
  const int TH = p.T * 16;

  int s = 0;
  u32 ph = 0, uc = 0;
  pdl_wait();
  for (int u = blockIdx.x; u < p.total_units; u += gridDim.x) {
    const Unit w = get_unit<QPB, true>(p, u);
    const bool vA = w.qi0 + qqA < p.L, vB = w.qi0 + qqA + 1 < p.L;
    const int tokA = w.b * p.L + w.qi0 + qqA, headg = 8 * w.kh + g;
    if (w.t1 <= w.t0) {  // empty split: m = -inf, l = 0
      if (p.num_splits > 1 && tq == 0) {
        if (vA) *reinterpret_cast<float2*>(p.part_ml + 2 * ((size_t)w.split * TH + tokA * 16 + headg)) = make_float2(-INFINITY, 0.f);
        if (vB) *reinterpret_cast<float2*>(p.part_ml + 2 * ((size_t)w.split * TH + (tokA + 1) * 16 + headg)) = make_float2(-INFINITY, 0.f);
      }
      continue;
    }
    mbar_wait(qfull, uc & 1);
    u32 qa[8];
    ldsm_x4(qaddr0, qa[0], qa[1], qa[2], qa[3]);
    ldsm_x4(qaddr1, qa[4], qa[5], qa[6], qa[7]);
    __syncwarp();
    if (lane == 0) mbar_arrive(qempty);
    ++uc;

    const int kmaxA = w.qrel0 + qqA;           // last visible key of row g (relative key index)
    const int qrl = w.qrel0 + QPB - 1;          // CTA-wide bound for the mask test (rows past L are not stored)
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) o[i] = 0.f;
    float zrefA = -INFINITY, zrefB = -INFINITY;
    u32 cA = 0xFBEFFBEFu, cB = 0xFBEFFBEFu;     // -65000: every byte 0 until a row has a reference max
    u32 thr2 = 0xFC00FC00u;                     // -inf thresholds
#if FA8_SCHED == 2
    // Half-tile pipeline: each 128-key tile is two 64-key halves A/B with their own QK (m64n64) and PV groups, issued
    // in the order PV_A(t), QK_A(t+1), PV_B(t), QK_B(t+1). Every softmax half runs with two groups (one PV, one QK)
    // in flight on the tensor core, waits are compile-time wait<2> (wait<1> at the edges), and P_A / P_B are each
    // rewritten only after the PV that read them has retired (no register hazard for ptxas to resolve by sinking).
    // S halves are double-buffered by tile parity: ptxas tends to place P inside the S registers it was computed
    // from, so QK(t+1) must never write the S buffer whose P may still be read by an in-flight PV(t).
    u32 SA0[16], SB0[16], SA1[16], SB1[16], PA[8], PB[8];
    int si = s;          // stage of the next QK pair to issue
    u32 phi = ph;
    int sc = s;          // stage of tile t
    auto issue_qk_half = [&](u32* Sd, const int hb, const bool wait_full) {
      if (wait_full) mbar_wait(bar + 8 * si, phi);
      fence_u<8>(qa);
      fence_u<16>(Sd);
      wg_fence();
      const u32 klo = klo0 + si * (K_STAGE >> 4) + hb * 256;  // keys 64 hb.. : 64 rows x 64 B further
      wgmma_qk64(Sd, qa[0], qa[1], qa[2], qa[3], klo, khi, 0);
      wgmma_qk64(Sd, qa[4], qa[5], qa[6], qa[7], klo + 2, khi, 1);
      wg_commit();
      if (hb) { if (++si == ST) { si = 0; phi ^= 1; } }
    };
    // softmax of one half: mask, row max, lazy reference update (rescale needs every PV retired: wait<0> first),
    // bytes -> P (8 registers = the A fragments of two k32 PV steps)
    auto soft_half = [&](u32* sh, u32* P, const int t, const int hb) {
      const int k0 = t * BN + 64 * hb;
      if (k0 + 63 > w.qrel0 || (p.window && k0 <= qrl - p.window)) {
        const int limA = kmaxA - k0 - 2 * tq;
        const int lowA = p.window ? limA - p.window + 1 : -1000000;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int k = 8 * j + e;
            if (!(k <= limA && k >= lowA)) sh[2 * j] = mask_half(sh[2 * j], e);
            if (!(k <= limA + 1 && k >= lowA + 1)) sh[2 * j + 1] = mask_half(sh[2 * j + 1], e);
          }
        }
      }
      u32 mA[4], mB[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { mA[j] = hmax2(sh[4 * j], sh[4 * j + 2]); mB[j] = hmax2(sh[4 * j + 1], sh[4 * j + 3]); }
      mA[0] = hmax2(hmax2(mA[0], mA[1]), hmax2(mA[2], mA[3]));
      mB[0] = hmax2(hmax2(mB[0], mB[1]), hmax2(mB[2], mB[3]));
      const u32 m2 = hmax2(prmt(mA[0], mB[0], 0x5410u), prmt(mA[0], mB[0], 0x7632u));
      if (__any_sync(0xffffffffu, gt_f16x2_any(m2, thr2))) {
        float zA = h2f_lo(m2), zB = h2f_hi(m2);
        zA = fmaxf(zA, __shfl_xor_sync(0xffffffffu, zA, 1));
        zA = fmaxf(zA, __shfl_xor_sync(0xffffffffu, zA, 2));
        zB = fmaxf(zB, __shfl_xor_sync(0xffffffffu, zB, 1));
        zB = fmaxf(zB, __shfl_xor_sync(0xffffffffu, zB, 2));
        zA *= csc8f;
        zB *= csc8f;
        u16 thA = (u16)(thr2 & 0xFFFFu), thB = (u16)(thr2 >> 16);
        float corrA = 1.f, corrB = 1.f;
        if (zA > zrefA + (float)FA8_T8) {
          const float old = zrefA;
          new_ref(zA, inv_csc8, zrefA, cA, thA);
          corrA = old == -INFINITY ? 0.f : ex2f((old - zrefA) * 0.125f);
        }
        if (zB > zrefB + (float)FA8_T8) {
          const float old = zrefB;
          new_ref(zB, inv_csc8, zrefB, cB, thB);
          corrB = old == -INFINITY ? 0.f : ex2f((old - zrefB) * 0.125f);
        }
        thr2 = (u32)thA | ((u32)thB << 16);
        wg_wait<0>();
        fence_f<36>(o);
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt] *= corrA;
          o[4 * nt + 1] *= corrA;
          o[4 * nt + 2] *= corrB;
          o[4 * nt + 3] *= corrB;
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (RELU) {
          sh[2 * j] = hadd2(hfma2_relu(sh[2 * j], csc8h, cA), MAGIC2);
          sh[2 * j + 1] = hadd2(hfma2_relu(sh[2 * j + 1], csc8h, cB), MAGIC2);
        } else {
          sh[2 * j] = hmax2(hfma2(sh[2 * j], csc8h, hadd2(cA, MAGIC2)), MAGIC2);
          sh[2 * j + 1] = hmax2(hfma2(sh[2 * j + 1], csc8h, hadd2(cB, MAGIC2)), MAGIC2);
        }
      }
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        P[4 * kc + 0] = prmt(sh[8 * kc + 0], sh[8 * kc + 2], 0x6420u);
        P[4 * kc + 1] = prmt(sh[8 * kc + 1], sh[8 * kc + 3], 0x6420u);
        P[4 * kc + 2] = prmt(sh[8 * kc + 4], sh[8 * kc + 6], 0x6420u);
        P[4 * kc + 3] = prmt(sh[8 * kc + 5], sh[8 * kc + 7], 0x6420u);
      }
    };
    auto issue_pv_half = [&](u32* P, const int hb) {
      fence_u<8>(P);
      fence_f<36>(o);
      wg_fence();
      const u32 vlo = vlo0 + sc * (V_STAGE >> 4) + 4 * hb;
      wgmma_pv(o, P[0], P[1], P[2], P[3], vlo, vhi);
      wgmma_pv(o, P[4], P[5], P[6], P[7], vlo + 2, vhi);
      wg_commit();
    };
#if FA8_SCHED3
    // Order per tile: QK_B(t) | softmax A | PV_A(t) | softmax B | PV_B(t) | QK_A(t+1). Each QK overwrites an S half
    // only after the PV that read the P computed from it has retired, so P may live inside the S registers.
    auto stepH = [&](const int t, auto first_c, auto last_c, auto par_c) {
      constexpr bool FIRST = decltype(first_c)::value, LAST = decltype(last_c)::value;
      wg_wait<0>();                        // QK_A(t) and PV_B(t-1) retired
      fence_u<16>(SA0);
      fence_u<16>(SB0);
      fence_u<8>(PA);
      fence_u<8>(PB);
      fence_f<36>(o);
      if constexpr (!FIRST) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * (ST + (sc == 0 ? ST - 1 : sc - 1)));
      }
      issue_qk_half(SB0, 1, false);        // runs during softmax A
      soft_half(SA0, PA, t, 0);
      issue_pv_half(PA, 0);                // runs during softmax B
      wg_wait<1>();                        // QK_B(t) retired
      fence_u<16>(SB0);
      fence_u<8>(PB);
      soft_half(SB0, PB, t, 1);
      issue_pv_half(PB, 1);
      if (++sc == ST) sc = 0;
      if constexpr (!LAST) {
        wg_wait<1>();                      // PV_A(t) retired: S_A (and P_A) free
        fence_u<16>(SA0);
        fence_u<8>(PA);
        issue_qk_half(SA0, 0, true);
      }
    };
    using T_ = std::true_type;
    using F_ = std::false_type;
    issue_qk_half(SA0, 0, true);
    if (w.t1 - w.t0 == 1) {
      stepH(w.t0, T_{}, T_{}, F_{});
    } else {
      stepH(w.t0, T_{}, F_{}, F_{});
      for (int t = w.t0 + 1; t < w.t1 - 1; ++t) stepH(t, F_{}, F_{}, F_{});
      stepH(w.t1 - 1, F_{}, T_{}, F_{});
    }
#else
    // FIRST: no PV(t-1) / stage to release; LAST: no QK(t+1) to issue; PAR: S buffer of tile t
    auto stepH = [&](const int t, auto first_c, auto last_c, auto par_c) {
      constexpr bool FIRST = decltype(first_c)::value, LAST = decltype(last_c)::value;
      constexpr bool PAR = decltype(par_c)::value;
      u32* SAc = PAR ? SA1 : SA0;
      u32* SBc = PAR ? SB1 : SB0;
      u32* SAn = PAR ? SA0 : SA1;
      u32* SBn = PAR ? SB0 : SB1;
      if constexpr (FIRST) wg_wait<1>(); else wg_wait<2>();  // QK_A(t) and PV_A(t-1) retired
      fence_u<16>(SAc);
      fence_u<8>(PA);
      fence_f<36>(o);
      soft_half(SAc, PA, t, 0);
      issue_pv_half(PA, 0);
      if constexpr (!LAST) issue_qk_half(SAn, 0, true);
      if constexpr (LAST) wg_wait<1>(); else wg_wait<2>();   // QK_B(t) and PV_B(t-1) retired
      fence_u<16>(SBc);
      fence_u<8>(PB);
      fence_f<36>(o);
      if constexpr (!FIRST) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * (ST + (sc == 0 ? ST - 1 : sc - 1)));
      }
      soft_half(SBc, PB, t, 1);
      issue_pv_half(PB, 1);
      if (++sc == ST) sc = 0;
      if constexpr (!LAST) issue_qk_half(SBn, 1, false);
    };
    using T_ = std::true_type;
    using F_ = std::false_type;
    issue_qk_half(SA0, 0, true);
    issue_qk_half(SB0, 1, false);
    if (w.t1 - w.t0 == 1) {
      stepH(w.t0, T_{}, T_{}, F_{});
    } else {
      stepH(w.t0, T_{}, F_{}, F_{});
      int t = w.t0 + 1;
      for (; t + 1 < w.t1 - 1; t += 2) {
        stepH(t, F_{}, F_{}, T_{});
        stepH(t + 1, F_{}, F_{}, F_{});
      }
      if (t < w.t1 - 1) {
        stepH(t, F_{}, F_{}, T_{});
        stepH(t + 1, F_{}, T_{}, F_{});
      } else {
        stepH(t, F_{}, T_{}, T_{});
      }
    }
#endif
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<8>(PA);
    fence_u<8>(PB);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar + 8 * (ST + (sc == 0 ? ST - 1 : sc - 1)));
    s = si;
    ph = phi;
#elif FA8_SCHED == 1
    // Schedule E: QK runs two tiles ahead into a double-buffered S; at the top of step t one wait completes QK(t) and
    // PV(t-1) (only QK(t+1) stays in flight), so P(t) reuses P(t-1)'s registers without a hazard and the softmax of
    // tile t overlaps QK(t+1) on the tensor core; the O rescale needs no deferral (no PV in flight).
    u32 S0[32], S1[32], P[16];
    int si = s;          // stage of the next QK to issue
    u32 phi = ph;
    int sc = s;          // stage of tile t (PV / release)
    auto issue_qk = [&](u32* Sd) {
      mbar_wait(bar + 8 * si, phi);
      fence_u<8>(qa);
      wg_fence();
      const u32 klo = klo0 + si * (K_STAGE >> 4);
      wgmma_qk(Sd, qa[0], qa[1], qa[2], qa[3], klo, khi, 0);
      wgmma_qk(Sd, qa[4], qa[5], qa[6], qa[7], klo + 2, khi, 1);
      wg_commit();
      if (++si == ST) { si = 0; phi ^= 1; }
    };
    auto stepE = [&](const int t, u32* sh, const bool first) {
      if (t + 1 < w.t1) wg_wait<1>(); else wg_wait<0>();
      fence_u<32>(sh);
      fence_f<36>(o);
      fence_u<16>(P);
      if (!first) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * (ST + (sc == 0 ? ST - 1 : sc - 1)));  // PV(t-1) is complete
      }
      const int t128 = t * BN;
      if (t128 + BN - 1 > w.qrel0 || (p.window && t128 <= qrl - p.window)) {
        const int limA = kmaxA - t128 - 2 * tq;
        const int lowA = p.window ? limA - p.window + 1 : -1000000;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int k = 8 * j + e;
            if (!(k <= limA && k >= lowA)) sh[2 * j] = mask_half(sh[2 * j], e);
            if (!(k <= limA + 1 && k >= lowA + 1)) sh[2 * j + 1] = mask_half(sh[2 * j + 1], e);
          }
        }
      }
      u32 mA[8], mB[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) { mA[j] = hmax2(sh[4 * j], sh[4 * j + 2]); mB[j] = hmax2(sh[4 * j + 1], sh[4 * j + 3]); }
#pragma unroll
      for (int j = 0; j < 4; ++j) { mA[j] = hmax2(mA[j], mA[j + 4]); mB[j] = hmax2(mB[j], mB[j + 4]); }
#pragma unroll
      for (int j = 0; j < 2; ++j) { mA[j] = hmax2(mA[j], mA[j + 2]); mB[j] = hmax2(mB[j], mB[j + 2]); }
      mA[0] = hmax2(mA[0], mA[1]);
      mB[0] = hmax2(mB[0], mB[1]);
      const u32 m2 = hmax2(prmt(mA[0], mB[0], 0x5410u), prmt(mA[0], mB[0], 0x7632u));
      if (__any_sync(0xffffffffu, gt_f16x2_any(m2, thr2))) {
        float zA = h2f_lo(m2), zB = h2f_hi(m2);
        zA = fmaxf(zA, __shfl_xor_sync(0xffffffffu, zA, 1));
        zA = fmaxf(zA, __shfl_xor_sync(0xffffffffu, zA, 2));
        zB = fmaxf(zB, __shfl_xor_sync(0xffffffffu, zB, 1));
        zB = fmaxf(zB, __shfl_xor_sync(0xffffffffu, zB, 2));
        zA *= csc8f;
        zB *= csc8f;
        u16 thA = (u16)(thr2 & 0xFFFFu), thB = (u16)(thr2 >> 16);
        float corrA = 1.f, corrB = 1.f;
        if (zA > zrefA + (float)FA8_T8) {
          const float old = zrefA;
          new_ref(zA, inv_csc8, zrefA, cA, thA);
          corrA = old == -INFINITY ? 0.f : ex2f((old - zrefA) * 0.125f);
        }
        if (zB > zrefB + (float)FA8_T8) {
          const float old = zrefB;
          new_ref(zB, inv_csc8, zrefB, cB, thB);
          corrB = old == -INFINITY ? 0.f : ex2f((old - zrefB) * 0.125f);
        }
        thr2 = (u32)thA | ((u32)thB << 16);
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt] *= corrA;
          o[4 * nt + 1] *= corrA;
          o[4 * nt + 2] *= corrB;
          o[4 * nt + 3] *= corrB;
        }
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if constexpr (RELU) {
          sh[2 * j] = hadd2(hfma2_relu(sh[2 * j], csc8h, cA), MAGIC2);
          sh[2 * j + 1] = hadd2(hfma2_relu(sh[2 * j + 1], csc8h, cB), MAGIC2);
        } else {
          sh[2 * j] = hmax2(hfma2(sh[2 * j], csc8h, hadd2(cA, MAGIC2)), MAGIC2);
          sh[2 * j + 1] = hmax2(hfma2(sh[2 * j + 1], csc8h, hadd2(cB, MAGIC2)), MAGIC2);
        }
      }
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        P[4 * kc + 0] = prmt(sh[8 * kc + 0], sh[8 * kc + 2], 0x6420u);
        P[4 * kc + 1] = prmt(sh[8 * kc + 1], sh[8 * kc + 3], 0x6420u);
        P[4 * kc + 2] = prmt(sh[8 * kc + 4], sh[8 * kc + 6], 0x6420u);
        P[4 * kc + 3] = prmt(sh[8 * kc + 5], sh[8 * kc + 7], 0x6420u);
      }
      fence_u<16>(P);
      fence_f<36>(o);
      wg_fence();
      const u32 vlo = vlo0 + sc * (V_STAGE >> 4);
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) wgmma_pv(o, P[4 * kc], P[4 * kc + 1], P[4 * kc + 2], P[4 * kc + 3], vlo + 2 * kc, vhi);
      wg_commit();
      if (++sc == ST) sc = 0;
      if (t + 2 < w.t1) issue_qk(sh);
    };
    issue_qk(S0);
    if (w.t0 + 1 < w.t1) issue_qk(S1);
    stepE(w.t0, S0, true);
    {
      int t = w.t0 + 1;
      for (; t + 1 < w.t1; t += 2) {
        stepE(t, S1, false);
        stepE(t + 1, S0, false);
      }
      if (t < w.t1) stepE(t, S1, false);
    }
    wg_wait<0>();
    fence_f<36>(o);
    fence_u<16>(P);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar + 8 * (ST + (sc == 0 ? ST - 1 : sc - 1)));
    s = si;
    ph = phi;
#else
    u32 P0[16], P1[16];
    int sprev = 0;

    auto step = [&](const int t, u32* Pin, u32* Pout, const bool first) {
      u32 sh[32];
      const u32 fb = bar + 8 * s;
      mbar_wait(fb, ph);
      fence_f<36>(o);
      fence_u<8>(qa);
      if (!first) fence_u<16>(Pin);
      wg_fence();
      const u32 klo = __shfl_sync(0xffffffffu, klo0 + s * (K_STAGE >> 4), 0);
      wgmma_qk_x2(sh, qa, klo, khi);
      wg_commit();
      if (!first) {
        const u32 vlo = __shfl_sync(0xffffffffu, vlo0 + sprev * (V_STAGE >> 4), 0);
        wgmma_pv_x4(o, Pin, vlo, vhi);
        wg_commit();
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_u<32>(sh);
      // masks: causal diagonal and the sliding window's start
      const int t128 = t * BN;
      if (t128 + BN - 1 > w.qrel0 || (p.window && t128 <= qrl - p.window)) {
        const int limA = kmaxA - t128 - 2 * tq;
        const int lowA = p.window ? limA - p.window + 1 : -1000000;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int k = 8 * j + e;
            if (!(k <= limA && k >= lowA)) sh[2 * j] = mask_half(sh[2 * j], e);
            if (!(k <= limA + 1 && k >= lowA + 1)) sh[2 * j + 1] = mask_half(sh[2 * j + 1], e);
          }
        }
      }
      // row max (f16), thresholds
      u32 mA[8], mB[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) { mA[j] = hmax2(sh[4 * j], sh[4 * j + 2]); mB[j] = hmax2(sh[4 * j + 1], sh[4 * j + 3]); }
#pragma unroll
      for (int j = 0; j < 4; ++j) { mA[j] = hmax2(mA[j], mA[j + 4]); mB[j] = hmax2(mB[j], mB[j + 4]); }
#pragma unroll
      for (int j = 0; j < 2; ++j) { mA[j] = hmax2(mA[j], mA[j + 2]); mB[j] = hmax2(mB[j], mB[j + 2]); }
      mA[0] = hmax2(mA[0], mA[1]);
      mB[0] = hmax2(mB[0], mB[1]);
      const u32 m2 = hmax2(prmt(mA[0], mB[0], 0x5410u), prmt(mA[0], mB[0], 0x7632u));  // (max row g, max row g+8)
      bool resc = false;
      float corrA = 1.f, corrB = 1.f;
      if (first) {
        u32 m2q = hmax2(m2, __shfl_xor_sync(0xffffffffu, m2, 1));
        m2q = hmax2(m2q, __shfl_xor_sync(0xffffffffu, m2q, 2));
        const float zA = h2f_lo(m2q) * csc8f, zB = h2f_hi(m2q) * csc8f;
        u16 thA = 0xfc00u, thB = 0xfc00u;
        if (zA > -INFINITY) new_ref(zA, inv_csc8, zrefA, cA, thA);
        if (zB > -INFINITY) new_ref(zB, inv_csc8, zrefB, cB, thB);
        thr2 = (u32)thA | ((u32)thB << 16);
      } else if (__any_sync(0xffffffffu, gt_f16x2_any(m2, thr2))) {
        u32 m2q = hmax2(m2, __shfl_xor_sync(0xffffffffu, m2, 1));
        m2q = hmax2(m2q, __shfl_xor_sync(0xffffffffu, m2q, 2));
        const float zA = h2f_lo(m2q) * csc8f, zB = h2f_hi(m2q) * csc8f;
        u16 thA = (u16)(thr2 & 0xFFFFu), thB = (u16)(thr2 >> 16);
        if (zA > zrefA + (float)FA8_T8) {
          const float old = zrefA;
          new_ref(zA, inv_csc8, zrefA, cA, thA);
          corrA = old == -INFINITY ? 0.f : ex2f((old - zrefA) * 0.125f);
        }
        if (zB > zrefB + (float)FA8_T8) {
          const float old = zrefB;
          new_ref(zB, inv_csc8, zrefB, cB, thB);
          corrB = old == -INFINITY ? 0.f : ex2f((old - zrefB) * 0.125f);
        }
        thr2 = (u32)thA | ((u32)thB << 16);
        resc = true;
      }
      // P bytes
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if constexpr (RELU) {
          sh[2 * j] = hadd2(hfma2_relu(sh[2 * j], csc8h, cA), MAGIC2);
          sh[2 * j + 1] = hadd2(hfma2_relu(sh[2 * j + 1], csc8h, cB), MAGIC2);
        } else {
          sh[2 * j] = hmax2(hfma2(sh[2 * j], csc8h, hadd2(cA, MAGIC2)), MAGIC2);
          sh[2 * j + 1] = hmax2(hfma2(sh[2 * j + 1], csc8h, hadd2(cB, MAGIC2)), MAGIC2);
        }
      }
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        Pout[4 * kc + 0] = prmt(sh[8 * kc + 0], sh[8 * kc + 2], 0x6420u);
        Pout[4 * kc + 1] = prmt(sh[8 * kc + 1], sh[8 * kc + 3], 0x6420u);
        Pout[4 * kc + 2] = prmt(sh[8 * kc + 4], sh[8 * kc + 6], 0x6420u);
        Pout[4 * kc + 3] = prmt(sh[8 * kc + 5], sh[8 * kc + 7], 0x6420u);
      }
      fence_u<16>(Pout);  // P(t) is computed while PV(t-1) runs, not sunk past the wait
      if (!first) {
        wg_wait<0>();
        fence_f<36>(o);
        fence_u<16>(Pin);
#ifndef FA8_NO_PKEEP
        // never executed (T > 0): keeps P(t-1) live past the wait in ptxas' view, so P(t) gets its own registers
        // and the byte transform is scheduled before the wait instead of after it
        if (p.T < 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(sQ + 16 * i), "r"(Pin[4 * i]),
                         "r"(Pin[4 * i + 1]), "r"(Pin[4 * i + 2]), "r"(Pin[4 * i + 3]) : "memory");
        }
#endif
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + 8 * (ST + sprev));
      }
      if (!first && resc) {
#pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
          o[4 * nt] *= corrA;
          o[4 * nt + 1] *= corrA;
          o[4 * nt + 2] *= corrB;
          o[4 * nt + 3] *= corrB;
        }
      }
      sprev = s;
      if (++s == ST) { s = 0; ph ^= 1; }
    };

    u32 gvA[8], gvB[8];
    auto last_pv = [&](u32* Pl) {
      fence_f<36>(o);
      fence_u<16>(Pl);
      wg_fence();
      const u32 vlo = __shfl_sync(0xffffffffu, vlo0 + sprev * (V_STAGE >> 4), 0);
      wgmma_pv_x4(o, Pl, vlo, vhi);
      wg_commit();
      if (p.num_splits == 1) {
        const bf16* grA = p.gate + (size_t)tokA * p.gate_stride + headg * 64 + 2 * tq;
        if (vA) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) gvA[nt] = __ldg(reinterpret_cast<const unsigned int*>(grA + 8 * nt));
        }
        if (vB) {
          const bf16* grB = grA + p.gate_stride;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) gvB[nt] = __ldg(reinterpret_cast<const unsigned int*>(grB + 8 * nt));
        }
      }
      wg_wait<0>();
      fence_f<36>(o);
      fence_u<16>(Pl);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + 8 * (ST + sprev));
    };
    step(w.t0, P1, P0, true);
    int t = w.t0 + 1;
    for (; t + 1 < w.t1; t += 2) {
      step(t, P0, P1, false);
      step(t + 1, P1, P0, false);
    }
    if (t < w.t1) {
      step(t, P0, P1, false);
      last_pv(P1);
    } else {
      last_pv(P0);
    }
#endif

    // ---------------- epilogue ----------------
    if (p.num_splits > 1) {
      const size_t rA = (size_t)w.split * TH + (size_t)tokA * 16 + headg, rB = rA + 16;
      if (vA) {
        float* dst = p.part_o + rA * 64 + 2 * tq;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) *reinterpret_cast<float2*>(dst + 8 * nt) = make_float2(o[4 * nt], o[4 * nt + 1]);
        if (tq == 0) *reinterpret_cast<float2*>(p.part_ml + 2 * rA) = make_float2(zrefA, o[32]);
      }
      if (vB) {
        float* dst = p.part_o + rB * 64 + 2 * tq;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) *reinterpret_cast<float2*>(dst + 8 * nt) = make_float2(o[4 * nt + 2], o[4 * nt + 3]);
        if (tq == 0) *reinterpret_cast<float2*>(p.part_ml + 2 * rB) = make_float2(zrefB, o[34]);
      }
    } else {
      const float lA = __shfl_sync(0xffffffffu, o[32], lane & ~3), lB = __shfl_sync(0xffffffffu, o[34], lane & ~3);
      float ssA = 0.f, ssB = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ssA = fmaf(o[4 * nt], o[4 * nt], fmaf(o[4 * nt + 1], o[4 * nt + 1], ssA));
        ssB = fmaf(o[4 * nt + 2], o[4 * nt + 2], fmaf(o[4 * nt + 3], o[4 * nt + 3], ssB));
      }
      ssA += __shfl_xor_sync(0xffffffffu, ssA, 1);
      ssA += __shfl_xor_sync(0xffffffffu, ssA, 2);
      ssB += __shfl_xor_sync(0xffffffffu, ssB, 1);
      ssB += __shfl_xor_sync(0xffffffffu, ssB, 2);
      const float aA = vscale * rcpf(lA), aB = vscale * rcpf(lB);
      const float fA = aA * rsqf(ssA * aA * aA * (1.f / 64.f) + 1e-5f);
      const float fB = aB * rsqf(ssB * aB * aB * (1.f / 64.f) + 1e-5f);
      if (vA) {
        bf16* orow = p.out + ((size_t)tokA * 16 + headg) * 64 + 2 * tq;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const u32 gv = gvA[nt];
          const float y0 = o[4 * nt] * fA * sigmoidf_fast(bf_lo(gv));
          const float y1 = o[4 * nt + 1] * fA * sigmoidf_fast(bf_hi(gv));
          *reinterpret_cast<u32*>(orow + 8 * nt) = pack_bf16(y0, y1);
        }
      }
      if (vB) {
        bf16* orow = p.out + ((size_t)(tokA + 1) * 16 + headg) * 64 + 2 * tq;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const u32 gv = gvB[nt];
          const float y0 = o[4 * nt + 2] * fB * sigmoidf_fast(bf_lo(gv));
          const float y1 = o[4 * nt + 3] * fB * sigmoidf_fast(bf_hi(gv));
          *reinterpret_cast<u32*>(orow + 8 * nt) = pack_bf16(y0, y1);
        }
      }
    }
  }
  pdl_trigger();
}

// ---------------- split-KV combine + RMSNorm * sigmoid(gate): one half-warp per (token, head) row ----------------
__global__ void __launch_bounds__(256) fa8_combine_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const bf16* __restrict__ gate, int gate_stride,
    bf16* __restrict__ out, const float* __restrict__ v_scale, int rows, int S) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4, l16 = threadIdx.x & 15;
  if (row >= rows) return;
  const int tok = row >> 4, head = row & 15;
  const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate + (size_t)tok * gate_stride + head * 64 + 4 * l16));
  const float vs = __ldg(v_scale);
  const float sig0 = sigmoidf_fast(bf_lo(gv.x)), sig1 = sigmoidf_fast(bf_hi(gv.x));
  const float sig2 = sigmoidf_fast(bf_lo(gv.y)), sig3 = sigmoidf_fast(bf_hi(gv.y));
  pdl_wait();
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
  if (S == 2) {
    const float2 ml0 = __ldg(reinterpret_cast<const float2*>(part_ml) + row);
    const float2 ml1 = __ldg(reinterpret_cast<const float2*>(part_ml) + rows + row);
    const float M = fmaxf(ml0.x, ml1.x);
    if (ml0.x != -INFINITY && ml1.x != -INFINITY) {
      const float4 v0 = __ldg(reinterpret_cast<const float4*>(part_o + (size_t)row * 64) + l16);
      const float4 v1 = __ldg(reinterpret_cast<const float4*>(part_o + (size_t)(rows + row) * 64) + l16);
      const float w0 = ex2f((ml0.x - M) * 0.125f);
      const float w1 = ex2f((ml1.x - M) * 0.125f);
      acc.x = fmaf(w1, v1.x, w0 * v0.x);
      acc.y = fmaf(w1, v1.y, w0 * v0.y);
      acc.z = fmaf(w1, v1.z, w0 * v0.z);
      acc.w = fmaf(w1, v1.w, w0 * v0.w);
      l = fmaf(w1, ml1.y, w0 * ml0.y);
    } else if (ml0.x != -INFINITY) {
      acc = __ldg(reinterpret_cast<const float4*>(part_o + (size_t)row * 64) + l16);
      l = ml0.y;
    } else if (ml1.x != -INFINITY) {
      acc = __ldg(reinterpret_cast<const float4*>(part_o + (size_t)(rows + row) * 64) + l16);
      l = ml1.y;
    }
  } else {
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, __ldg(part_ml + 2 * ((size_t)s * rows + row)));
    if (M != -INFINITY) {
      for (int s = 0; s < S; ++s) {
        const float2 ml = __ldg(reinterpret_cast<const float2*>(part_ml) + (size_t)s * rows + row);
        if (ml.x == -INFINITY) continue;
        const float wgt = ex2f((ml.x - M) * 0.125f);
        const float4 v = __ldg(reinterpret_cast<const float4*>(part_o + ((size_t)s * rows + row) * 64) + l16);
        acc.x = fmaf(wgt, v.x, acc.x);
        acc.y = fmaf(wgt, v.y, acc.y);
        acc.z = fmaf(wgt, v.z, acc.z);
        acc.w = fmaf(wgt, v.w, acc.w);
        l = fmaf(wgt, ml.y, l);
      }
    }
  }
  float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float a = l > 0.f ? vs * rcpf(l) : 0.f;
  const float f = a * rsqf(ss * a * a * (1.f / 64.f) + 1e-5f);
  uint2 ov;
  ov.x = pack_bf16(acc.x * f * sig0, acc.y * f * sig1);
  ov.y = pack_bf16(acc.z * f * sig2, acc.w * f * sig3);
  *reinterpret_cast<uint2*>(out + (size_t)row * 64 + 4 * l16) = ov;
  pdl_trigger();
}


// ---------------- fused Q normalization, cache append and KV preparation ----------------
DEVI float prep_bf16(float x) { return __bfloat162float(__float2bfloat16(x)); }
DEVI u32 prep_fp8_pair(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

DEVI void prep_query(
    const bf16* qkv, const int64_t* positions, const float* cos_sin, uint8_t* q8,
    int tkn, int head, int l, bool rope, float eps) {
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)tkn * 2304 + head * 64 + 8 * l));
  float4 cv, sv_cs;
  if (rope) {
    const float* cs = cos_sin + (size_t)__ldg(positions + tkn) * 64;
    cv = __ldg(reinterpret_cast<const float4*>(cs) + l);
    sv_cs = __ldg(reinterpret_cast<const float4*>(cs + 32) + l);
  }
  const u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
  float x0[4], x1[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x0[i] = bf_lo(words[i]); x1[i] = bf_hi(words[i]);
    ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
  }
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = rsqf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) { x0[i] *= rstd; x1[i] *= rstd; }
  if (rope) {
    const float ca[4] = {cv.x, cv.y, cv.z, cv.w}, sa[4] = {sv_cs.x, sv_cs.y, sv_cs.z, sv_cs.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
      const float a0 = prep_bf16(x0[i]), a1 = prep_bf16(x1[i]);
      x0[i] = a0 * ca[i] - a1 * sa[i];
      x1[i] = a1 * ca[i] + a0 * sa[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) { x0[i] = prep_bf16(x0[i]); x1[i] = prep_bf16(x1[i]); }
  const uint2 out = make_uint2(
      prep_fp8_pair(x0[0], x1[0]) | (prep_fp8_pair(x0[1], x1[1]) << 16),
      prep_fp8_pair(x0[2], x1[2]) | (prep_fp8_pair(x0[3], x1[3]) << 16));
  *reinterpret_cast<uint2*>(q8 + ((size_t)tkn * 16 + head) * 64 + 8 * l) = out;
}

DEVI void prep_fresh_kv(
    const bf16* qkv, const int64_t* positions, const float* cos_sin, int tkn, int ch,
    bool rope, bool scaled, float ks, float vs, float eps, u32 mask, uint4& ko, uint4& vo) {
  const int h = ch >> 2, c = ch & 3;
  const bf16* kp = qkv + (size_t)tkn * 2304 + (16 + h) * 64 + c * 16;
  const bf16* vp = kp + 128;
  const uint4 ka = __ldg(reinterpret_cast<const uint4*>(kp));
  const uint4 kb = __ldg(reinterpret_cast<const uint4*>(kp) + 1);
  const uint4 va = __ldg(reinterpret_cast<const uint4*>(vp));
  const uint4 vb = __ldg(reinterpret_cast<const uint4*>(vp) + 1);
  float4 ca, cb, sa, sb;
  if (rope) {
    const float* cs = cos_sin + (size_t)__ldg(positions + tkn) * 64 + c * 8;
    ca = __ldg(reinterpret_cast<const float4*>(cs));
    cb = __ldg(reinterpret_cast<const float4*>(cs) + 1);
    sa = __ldg(reinterpret_cast<const float4*>(cs + 32));
    sb = __ldg(reinterpret_cast<const float4*>(cs + 32) + 1);
  }
  const u32 kw[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
  float k0[8], k1[8], ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { k0[i] = bf_lo(kw[i]); k1[i] = bf_hi(kw[i]); }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ss0 = fmaf(k0[i], k0[i], fmaf(k1[i], k1[i], ss0));
    ss1 = fmaf(k0[i+4], k0[i+4], fmaf(k1[i+4], k1[i+4], ss1));
  }
#pragma unroll
  for (int o = 2; o > 0; o >>= 1) {
    ss0 += __shfl_xor_sync(mask, ss0, o);
    ss1 += __shfl_xor_sync(mask, ss1, o);
  }
  const float rstd = rsqf((ss0 + ss1) * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) { k0[i] *= rstd; k1[i] *= rstd; }
  if (rope) {
    const float cv[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
    const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a0 = prep_bf16(k0[i]), a1 = prep_bf16(k1[i]);
      k0[i] = a0 * cv[i] - a1 * sv[i];
      k1[i] = a1 * cv[i] + a0 * sv[i];
    }
  }
  const u32 vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
  u32 kw8[8], vw8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = prep_bf16(k0[i]), b = prep_bf16(k1[i]);
    float v0 = bf_lo(vw[i]), v1 = bf_hi(vw[i]);
    if (scaled) {
      a = prep_bf16(a / ks); b = prep_bf16(b / ks);
      v0 = prep_bf16(v0 / vs); v1 = prep_bf16(v1 / vs);
    }
    kw8[i] = prep_fp8_pair(a, b); vw8[i] = prep_fp8_pair(v0, v1);
  }
  ko = make_uint4(kw8[0] | (kw8[1] << 16), kw8[2] | (kw8[3] << 16),
                  kw8[4] | (kw8[5] << 16), kw8[6] | (kw8[7] << 16));
  vo = make_uint4(vw8[0] | (vw8[1] << 16), vw8[2] | (vw8[3] << 16),
                  vw8[4] | (vw8[5] << 16), vw8[6] | (vw8[7] << 16));
}

template <bool PAGE1, int GT>
__global__ void __launch_bounds__(GT == 16 ? 128 : 256) qkv_gather_kvt_kernel(
    const bf16* __restrict__ qkv, const int64_t* __restrict__ positions, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
    const int* __restrict__ page_table, const int* __restrict__ cache_seqlens, uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vt, int* __restrict__ n_out, int T, int L, int window, int LP, int max_pages,
    int page_size, int qblocks, int gather_blocks, bool rope, bool scaled, float eps) {
  constexpr int NT = GT == 16 ? 128 : 256;
  __shared__ __align__(16) u32 sv[GT * 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  pdl_trigger();
  if (blockIdx.x < qblocks) {
    const int w = (blockIdx.x * NT + tid) >> 5;
    if (w >= T * 4) return;
    prep_query(qkv, positions, cos_sin, q8, w >> 2, 4 * (w & 3) + (lane >> 3),
               lane & 7, rope, eps);
    return;
  }
  const int g = blockIdx.x - qblocks, b = g / gather_blocks, bid = g - b * gather_blocks;
  const int seqlen = __ldg(cache_seqlens + b);
  const int start = window ? max(0, seqlen - L - window + 1) : 0;
  const int n = seqlen - start, n_cached = n - L;
  const int nblk = ((n + BN - 1) / BN) * (BN / GT);
  if (bid == 0 && tid == 0) n_out[b] = n;
  const int* pt_b = page_table + (size_t)b * max_pages;
  uint8_t* kc_b = kc + (size_t)b * LP * 128;
  const float ks = scaled ? __ldg(k_scale) : 1.f, vs = scaled ? __ldg(v_scale) : 1.f;
  for (int kb = bid; kb < nblk; kb += gather_blocks) {
#pragma unroll
    for (int pass = 0; pass < GT / (NT / 8); ++pass) {
      const int r = (tid >> 3) + (NT / 8) * pass, ch = tid & 7, key = kb * GT + r;
      const bool fresh = key >= n_cached && key < n;
      const u32 mask = __ballot_sync(0xffffffffu, fresh);
      uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
      if (fresh) {
        const int tkn = b * L + key - n_cached;
        const size_t loc = __ldg(cache_loc + tkn);
        prep_fresh_kv(qkv, positions, cos_sin, tkn, ch, rope, scaled, ks, vs, eps, mask, kv, vv);
        *reinterpret_cast<uint4*>(k_cache + loc * 128 + ch * 16) = kv;
        *reinterpret_cast<uint4*>(v_cache + loc * 128 + ch * 16) = vv;
      } else if (key < n_cached) {
        const int pos = start + key;
        const size_t row = PAGE1 ? (size_t)__ldg(pt_b + pos)
                                 : (size_t)__ldg(pt_b + pos / page_size) * page_size + pos % page_size;
        kv = __ldg(reinterpret_cast<const uint4*>(k_cache + row * 128) + ch);
        vv = __ldg(reinterpret_cast<const uint4*>(v_cache + row * 128) + ch);
      }
      *reinterpret_cast<uint4*>(kc_b + (size_t)key * 128 + ch * 16) = kv;
      *reinterpret_cast<uint4*>(&sv[r * 32 + ch * 4]) = vv;
    }
    __syncthreads();
    if constexpr (GT == 16) {
      const int kh = tid >> 6, dim = tid & 63, byte = dim & 3;
      u32 wv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int key = (i & 1) | ((i & 12) >> 1) | ((i & 2) << 2);
        wv[i] = sv[key * 32 + kh * 16 + (dim >> 2)];
      }
      u32 ow[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const u32 x = __byte_perm(wv[4*m], wv[4*m+1], 0x0040u + byte * 0x0011u);
        const u32 y = __byte_perm(wv[4*m+2], wv[4*m+3], 0x0040u + byte * 0x0011u);
        ow[m] = __byte_perm(x, y, 0x5410u);
      }
      uint8_t* dst = vt + ((size_t)(2*b + kh) * 64 + dim) * LP + kb * GT;
      *reinterpret_cast<uint4*>(dst) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    } else {
      const int kh = lane >> 4, d0 = 4 * (lane & 15);
      u32 wv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int key = 16 * warp + ((i & 1) | ((i & 12) >> 1) | ((i & 2) << 2));
        wv[i] = sv[key * 32 + kh * 16 + (d0 >> 2)];
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        u32 ow[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const u32 x = __byte_perm(wv[4*m], wv[4*m+1], 0x0040u + k * 0x0011u);
          const u32 y = __byte_perm(wv[4*m+2], wv[4*m+3], 0x0040u + k * 0x0011u);
          ow[m] = __byte_perm(x, y, 0x5410u);
        }
        uint8_t* dst = vt + ((size_t)(2*b + kh) * 64 + d0 + k) * LP + kb * GT + 16 * warp;
        *reinterpret_cast<uint4*>(dst) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
    }
    __syncthreads();
  }
}

// ---------------- KV gather: kc [B][LP][2][64] row-major, vt [B][2][64][LP] transposed ----------------
// Keys [0, n) of batch b are the attended positions start .. start + n (start = window suffix on sliding layers);
// positions [n, round_up(n, 128)) are zero. In vt, key r of a 16-key group sits at position
// (r & ~15) | ((r & 4) << 1) | ((r & 2) << 1) | ((r & 8) >> 2) | (r & 1)  (FA3's register order).
template <bool PAGE1>
__global__ void __launch_bounds__(256) gather_kvt_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, const int* __restrict__ page_table,
    const int* __restrict__ cache_seqlens, uint8_t* __restrict__ kc, uint8_t* __restrict__ vt, int* __restrict__ n_out,
    int max_pages, int page_size, int L, int window, int LP) {
  __shared__ __align__(16) uint32_t sv[128 * 32];  // [128 keys][128 B]
  const int b = blockIdx.y;
  const int seqlen = __ldg(cache_seqlens + b);
  const int start = window ? max(0, seqlen - L - window + 1) : 0;
  const int n = seqlen - start;
  if (blockIdx.x == 0 && threadIdx.x == 0) n_out[b] = n;
  const int nblk = (n + BN - 1) / BN;
  const int* pt_b = page_table + (size_t)b * max_pages;
  uint8_t* kc_b = kc + (size_t)b * LP * 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n_cached = max(0, n - L);
  bool waited = false;
  for (int kb = blockIdx.x; kb < nblk; kb += gridDim.x) {
    if (!waited && (kb + 1) * BN > n_cached) {
      pdl_wait();
      waited = true;
    }
    size_t rowoff[4];
    bool live[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int key = kb * BN + (tid >> 3) + 32 * pass;
      live[pass] = key < n;
      const int pos = start + (live[pass] ? key : 0);
      rowoff[pass] = (PAGE1 ? (size_t)__ldg(pt_b + pos) : (size_t)__ldg(pt_b + pos / page_size) * page_size + pos % page_size) * 128 + (tid & 7) * 16;
    }
    uint4 kv[4], vv[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      kv[pass] = live[pass] ? __ldg(reinterpret_cast<const uint4*>(k_cache + rowoff[pass])) : make_uint4(0u, 0u, 0u, 0u);
      vv[pass] = live[pass] ? __ldg(reinterpret_cast<const uint4*>(v_cache + rowoff[pass])) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int r = (tid >> 3) + 32 * pass, ch = tid & 7;
      *reinterpret_cast<uint4*>(kc_b + (size_t)(kb * BN + r) * 128 + ch * 16) = kv[pass];
      *reinterpret_cast<uint4*>(&sv[r * 32 + ((ch ^ (r >> 4)) << 2)]) = vv[pass];
    }
    __syncthreads();
    // g_key = tid & 7 (16-key group, contiguous in vt), g_dim = tid >> 3 (head, dims 4 * (g_dim & 15) .. + 3)
    {
      const int g_key = tid & 7, g_dim = tid >> 3;
      const int kh = g_dim >> 4, d0 = 4 * (g_dim & 15);
      const int col_swz = g_dim ^ (g_key << 2);
      uint32_t wv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int key = 16 * g_key + ((i & 1) | ((i & 12) >> 1) | ((i & 2) << 2));  // key at position i
        wv[i] = sv[key * 32 + col_swz];
      }
      // 4x4 byte transposes: out[k][m] = byte k of wv[4m .. 4m + 3]
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t ow[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t x = __byte_perm(wv[4 * m], wv[4 * m + 1], 0x0040u + k * 0x0011u);
          const uint32_t y = __byte_perm(wv[4 * m + 2], wv[4 * m + 3], 0x0040u + k * 0x0011u);
          ow[m] = __byte_perm(x, y, 0x5410u);
        }
        uint8_t* dst = vt + ((size_t)(2 * b + kh) * 64 + d0 + k) * LP + kb * BN + 16 * g_key;
        *reinterpret_cast<uint4*>(dst) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      }
    }
    __syncthreads();
  }
  if (!waited) pdl_wait();
  pdl_trigger();
}

// ---------------- host ----------------
template <typename Kernel, typename... Args>
static void launch_pdl_k(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  cudaLaunchKernelEx(&config, kernel, args...);
}
static void make_map(CUtensorMap* map, void* ptr, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                     const cuuint32_t* box, CUtensorMapSwizzle swz) {
  const cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, ptr, dims, strides, box, es,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

template <int NC, bool RELU>
static void launch_fwd(const Params& p, const torch::Tensor& q8, const torch::Tensor& kc, const torch::Tensor& vt,
                       int grid) {
  using C = Cfg<NC>;
  alignas(64) CUtensorMap qm, km, vm;
  {
    const cuuint64_t dims[3] = {64, 16, (cuuint64_t)p.T};
    const cuuint64_t str[2] = {64, 1024};
    const cuuint32_t box[3] = {64, 8, (cuuint32_t)C::QPB};
    make_map(&qm, q8.data_ptr(), 3, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  {
    const cuuint64_t dims[3] = {64, 2, (cuuint64_t)p.B * p.LP};
    const cuuint64_t str[2] = {64, 128};
    const cuuint32_t box[3] = {64, 1, BN};
    make_map(&km, kc.data_ptr(), 3, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  {
    const cuuint64_t dims[2] = {(cuuint64_t)p.LP, (cuuint64_t)p.B * 128};
    const cuuint64_t str[1] = {(cuuint64_t)p.LP};
    const cuuint32_t box[2] = {BN, 64};
    make_map(&vm, vt.data_ptr(), 2, dims, str, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  auto kern = fa8_fwd_kernel<NC, RELU>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    attr = true;
  }
  launch_pdl_k(kern, dim3(grid), dim3(128 * (NC + 1)), C::SMEM, at::cuda::getCurrentCUDAStream(), qm, km, vm, p);
}

void fa8_fwd(torch::Tensor q8, torch::Tensor kc, torch::Tensor vt, torch::Tensor n_keys, torch::Tensor gate,
             torch::Tensor out, c10::optional<torch::Tensor> part_o, c10::optional<torch::Tensor> part_ml,
             torch::Tensor k_scale, torch::Tensor v_scale, int64_t B, int64_t L, int64_t LP, int64_t window,
             double sm_scale, int64_t num_splits, int64_t nc, bool relu, int64_t grid_max) {
  Params p;
  p.n_keys = n_keys.data_ptr<int>();
  p.gate = reinterpret_cast<const bf16*>(gate.data_ptr());
  p.gate_stride = (int)gate.stride(0);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.part_o = part_o.has_value() ? part_o.value().data_ptr<float>() : nullptr;
  p.part_ml = part_ml.has_value() ? part_ml.value().data_ptr<float>() : nullptr;
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.B = (int)B;
  p.L = (int)L;
  p.LP = (int)LP;
  p.window = (int)window;
  p.T = (int)(B * L);
  p.sm_scale = (float)sm_scale;
  p.num_splits = (int)num_splits;
  const int QPB = 8 * (int)nc;
  p.num_mb = (int)((L + QPB - 1) / QPB);
  p.total_units = p.num_mb * 2 * (int)B * p.num_splits;
  const int grid = (int)std::min<int64_t>(grid_max, p.total_units);
  if (nc == 2) { if (relu) launch_fwd<2, true>(p, q8, kc, vt, grid); else launch_fwd<2, false>(p, q8, kc, vt, grid); }
  else { if (relu) launch_fwd<3, true>(p, q8, kc, vt, grid); else launch_fwd<3, false>(p, q8, kc, vt, grid); }
}

void fa8_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor gate, torch::Tensor out,
                 torch::Tensor v_scale, int64_t rows, int64_t S) {
  const int blocks = (int)((rows * 16 + 255) / 256);
  launch_pdl_k(fa8_combine_kernel, dim3(blocks), dim3(256), 0, at::cuda::getCurrentCUDAStream(),
      (const float*)part_o.data_ptr<float>(), (const float*)part_ml.data_ptr<float>(),
      reinterpret_cast<const bf16*>(gate.data_ptr()), (int)gate.stride(0), reinterpret_cast<bf16*>(out.data_ptr()),
      (const float*)v_scale.data_ptr<float>(), (int)rows, (int)S);
}

void gather_kvt(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
                torch::Tensor kc, torch::Tensor vt, torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window,
                int64_t LP, int64_t blocks_per_b) {
  const int B = (int)cache_seqlens.size(0);
  dim3 grid((unsigned)blocks_per_b, (unsigned)B);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int max_pages = (int)page_table.size(1);
  auto args = [&](auto kern, int ps) {
    launch_pdl_k(kern, grid, dim3(256), 0, stream, (const uint8_t*)k_cache.data_ptr(), (const uint8_t*)v_cache.data_ptr(),
                 (const int*)page_table.data_ptr<int>(), (const int*)cache_seqlens.data_ptr<int>(),
                 reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vt.data_ptr()),
                 n_out.data_ptr<int>(), max_pages, ps, (int)L, (int)window, (int)LP);
  };
  if (page_size == 1) args(gather_kvt_kernel<true>, 1);
  else args(gather_kvt_kernel<false>, (int)page_size);
}

void qkv_gather_kvt(
    torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor q8, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor kc, torch::Tensor vt,
    torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window, int64_t LP, int64_t blocks_per_b,
    bool rope, bool scaled, double eps) {
  const int T = (int)qkv.size(0), B = (int)cache_seqlens.size(0);
  const bool small_grid = B * blocks_per_b < 128;
  const int threads = small_grid ? 128 : 256;
  const int qblocks = (T * 128 + threads - 1) / threads;
  const int gather_blocks = (int)blocks_per_b * (small_grid ? 8 : 1);
  auto launch = [&](auto kernel) {
    launch_pdl_k(kernel, dim3(qblocks + B * gather_blocks), dim3(threads), 0, at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const bf16*>(qkv.data_ptr()), positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
        cache_loc.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(q8.data_ptr()), page_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(),
        reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vt.data_ptr()), n_out.data_ptr<int>(),
        T, (int)L, (int)window, (int)LP, (int)page_table.size(1), (int)page_size, qblocks,
        gather_blocks, rope, scaled, (float)eps);
  };
  if (small_grid) {
    if (page_size == 1) launch(qkv_gather_kvt_kernel<true, 16>);
    else launch(qkv_gather_kvt_kernel<false, 16>);
  } else {
    if (page_size == 1) launch(qkv_gather_kvt_kernel<true, 128>);
    else launch(qkv_gather_kvt_kernel<false, 128>);
  }
}
}  // namespace fa8ns_s3
"""
FA8_CPP_SRC = r"""
namespace fa8ns_s3 {
void fa8_fwd(torch::Tensor q8, torch::Tensor kc, torch::Tensor vt, torch::Tensor n_keys, torch::Tensor gate,
             torch::Tensor out, c10::optional<torch::Tensor> part_o, c10::optional<torch::Tensor> part_ml,
             torch::Tensor k_scale, torch::Tensor v_scale, int64_t B, int64_t L, int64_t LP, int64_t window,
             double sm_scale, int64_t num_splits, int64_t nc, bool relu, int64_t grid_max);
void fa8_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor gate, torch::Tensor out,
                 torch::Tensor v_scale, int64_t rows, int64_t S);
void gather_kvt(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor cache_seqlens,
                torch::Tensor kc, torch::Tensor vt, torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window,
                int64_t LP, int64_t blocks_per_b);
void qkv_gather_kvt(
    torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor q8, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor kc, torch::Tensor vt,
    torch::Tensor n_out, int64_t page_size, int64_t L, int64_t window, int64_t LP, int64_t blocks_per_b,
    bool rope, bool scaled, double eps);
}
using namespace fa8ns_s3;
"""


def _build_fa8():
    return load_inline(
        "muse_fa8_s3", cpp_sources=FA8_CPP_SRC, cuda_sources=FA8_CUDA_SRC,
        functions=["fa8_fwd", "fa8_combine", "gather_kvt", "qkv_gather_kvt"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "-std=c++20",
                           "-lineinfo"],
        extra_ldflags=["-lcuda"])


_FA8 = _build_fa8()
FA8_NC = 3  # consumer warpgroups (24 queries x 8 heads per CTA)
FA8_ALL = True  # sliding layers below 1024 tokens too


def _fa8_splits(units, n_sm, n_tiles):
    """Split-KV factor: fill whole waves of the persistent grid (units are nearly equal for long contexts)."""
    best, best_score = 1, -1.0
    for s in range(1, 9):
        if s > 1 and n_tiles < 8 * s:
            break
        u = units * s
        waves = -(-u // n_sm)
        score = u / (waves * n_sm) - 0.02 * (s - 1)
        if score > best_score + 1e-9:
            best, best_score = s, score
    return best


def _fa8_attention(data, state, qkv, q8, gate, window, batch, length, tokens, fused_prep=False):
    """Gather the attended KV rows (K row-major, V transposed) and run fa8; returns o [T, 1024] bf16."""
    cfg = data["config"]
    hkv, d = cfg["num_kv_heads"], cfg["head_dim"]
    page = cfg["page_size"]
    dev = qkv.device
    max_len = (window - 1 + length) if window else data["page_table"].shape[1] * page
    lp = (max_len + 127) // 128 * 128
    kc = torch.empty((batch, lp, hkv, d), dtype=FP8, device=dev)
    vt = torch.empty((batch, hkv, d, lp), dtype=FP8, device=dev)
    n_keys = torch.empty(batch, dtype=torch.int32, device=dev)
    blocks_per_b = max(1, min(lp // 128, 1056 // batch))
    if fused_prep:
        _FA8.qkv_gather_kvt(
            qkv, data["positions"], state["cos_sin"], data["cache_loc"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], q8, data["page_table"], data["cache_seqlens"], kc, vt, n_keys,
            page, length, window, lp, blocks_per_b, bool(cfg["rope_theta"]), cfg["kv_scale"] != 1.0, RMS_EPS)
    else:
        _FA8.gather_kvt(data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], kc, vt, n_keys,
                        page, length, window, lp, blocks_per_b)
    sm_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    o_3d = torch.empty((tokens, 16, d), dtype=torch.bfloat16, device=dev)
    qpb = 8 * FA8_NC
    units = -(-length // qpb) * 2 * batch
    ctx_tiles = (min(max_len, window - 1 + length) if window else max_len) // 128
    splits = _fa8_splits(units, state["n_sm"], ctx_tiles) if units < state["n_sm"] else 1
    po = pm = None
    if splits > 1:
        po = torch.empty((splits, tokens * 16, 64), dtype=torch.float32, device=dev)
        pm = torch.empty((splits, tokens * 16, 2), dtype=torch.float32, device=dev)
    _FA8.fa8_fwd(q8, kc, vt, n_keys, gate, o_3d, po, pm, data["k_scale"], data["v_scale"], batch, length, lp, window,
                 sm_scale, splits, FA8_NC, True, state["n_sm"])
    if splits > 1:
        _FA8.fa8_combine(po, pm, gate, o_3d, data["v_scale"], tokens * 16, splits)
    return o_3d.view(tokens, 16 * d)

# Expert GEMM tile: 128 weight rows x up to 256 tokens (MOE_WGM = 1); weights are packed for MOE_WGM.
MOE_WGM = 1


def _routing(hi, lo, local_start, state):
    t = hi.shape[0]
    weights = torch.empty((t, TOP_K), dtype=torch.float32, device=hi.device)
    ids = torch.empty((t, TOP_K), dtype=torch.int32, device=hi.device)
    info = state["route_info"]
    pos = torch.empty_like(ids)
    _MOE.routing_fused(hi, hi if lo is None else lo, lo is not None, state["router_bias"], local_start,
                       weights, ids, info, pos)
    return weights, ids, info, pos


def _moe(x, topk_weights, topk_ids, local_start, state, routing_meta=None):
    """Pre-expert norm, the local experts and the post-expert-norm weighted sum: [T, 4096] bf16."""
    tokens = x.shape[0]
    dev = x.device
    r_alloc = tokens * TOP_K + LOCAL_EXPERTS * 8 + 256
    if routing_meta is None:
        info = torch.empty(INFO_SIZE, dtype=torch.int32, device=dev)
        route_pos = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    else:
        info, route_pos = routing_meta
    p_sorted = torch.empty((64, r_alloc, 64), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((64, r_alloc, 64), dtype=torch.bfloat16, device=dev)
    y = torch.empty((r_alloc, D_EXPERT), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    row_ss = torch.empty(r_alloc, dtype=torch.float32, device=dev)
    if routing_meta is None:
        _MOE.moe_align(topk_ids, local_start, info, route_pos)
        _MOE.scatter_norm(x, state["pre_gain"], route_pos, p_sorted, r_alloc, RMS_EPS, row_ss)
    else:
        _MOE.scatter_norm_routed(x, state["pre_gain"], route_pos, p_sorted, r_alloc, RMS_EPS, row_ss, info)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    _MOE.moe_gemm(state["w13p"], state["w13_gs"], p_sorted, inter, info, r_alloc, MOE_WGM, True, state["n_sm"],
                  state["post_gain"], row_ss)
    _MOE.moe_gemm(state["w2p"], state["w2_gs"], inter, y, info, r_alloc, MOE_WGM, False, state["n_sm"],
                  state["post_gain"], row_ss)
    tiny_g1_sm = state["n_sm"] // 2
    with torch.cuda.stream(side_stream):
        _MOE.moe_tiny(state["w13_tiny"], state["w13_gs"], p_sorted, inter, info, r_alloc, True, tiny_g1_sm,
                       state["post_gain"], row_ss)
        _MOE.moe_tiny(state["w2_tiny"], state["w2_gs"], inter, y, info, r_alloc, False, state["n_sm"],
                       state["post_gain"], row_ss)
    main_stream.wait_stream(side_stream)
    _MOE.combine(y, route_pos, topk_weights, state["post_gain"], row_ss, out, POST_NORM_EPS)
    return out


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    attn_b = FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn)
    ffn_b  = FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn)
    attn_b._ensure_cached_weights(torch.bfloat16)
    ffn_b._ensure_cached_weights(torch.bfloat16)
    state = {
        "alpha1": attn_b._cc_alpha,
        "beta1": attn_b._cc_beta,
        "pre_w1": attn_b._cc_pre_weight,
        "alpha12": (ffn_b._cc_alpha * attn_b._cc_alpha).contiguous(),
        "beta12": (ffn_b._cc_alpha * attn_b._cc_beta).contiguous(),
        "beta2": ffn_b._cc_beta,
        "post_w2": ffn_b._cc_post_weight,
        "pre_w2": ffn_b._cc_pre_weight,
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "dense_t": {name: weights[name].t().contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "dense_lt": Lt(device),
        "dense_plans": {},
        "router_hilo_t": torch.cat((hi, lo), dim=0).t().contiguous(),
        # [8192, 4096 + 256 + 256]: pooler, router hi, router lo (pooler.T, hi.T, lo.T side by side)
        "pool_router_t": torch.cat((weights["pooler"], hi, lo), dim=0).t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "w13p": pack_all(weights["w13"], weights["w13_sf"], gemm1_perm(device), MOE_WGM),
        "w2p": pack_all(weights["w2"], weights["w2_sf"], None, MOE_WGM),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "pre_gain": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "post_gain": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "route_info": torch.zeros(INFO_SIZE, dtype=torch.int32, device=device),
        "fa3_meta": torch.zeros(136, dtype=torch.int32, device=device),
        "n_sm": torch.cuda.get_device_properties(device).multi_processor_count,
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn),
    }
    state["w13_tiny"] = pack_tiny(state["w13p"])
    state["w2_tiny"] = pack_tiny(state["w2p"])
    del freqs
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _dense_gemm(data["attn_input"], state, "qkv_gate")
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    # q/k RMSNorm (+ RoPE on sliding layers) with SGLang's bf16 roundings, FP8 q, and FP8 k/v written to
    # their cache rows (every row is live here, slot 0 included).
    window = cfg["window"]
    page = cfg["page_size"]
    fa3_meta = state["fa3_meta"]
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=qkv.device)
    max_len = (window - 1 + length) if window else data["page_table"].shape[1] * page
    lp = (max_len + 127) // 128 * 128
    blocks_per_b = max(1, min(lp // 128, 1056 // batch))
    fused_prep = (batch * blocks_per_b < 128 and tokens <= 1024)
    if not fused_prep:
        _MOE.qkv_prologue(
            qkv, data["positions"], state["cos_sin"], data["cache_loc"], k_cache, v_cache,
            data["k_scale"], data["v_scale"], q8, bool(cfg["rope_theta"]), scaled, RMS_EPS,
            None, None, batch, length, 0, 0)
    o = _fa8_attention(data, state, qkv, q8, gate, window, batch, length, tokens, fused_prep=fused_prep)
    attn_output = _dense_gemm(o, state, "o")  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input = torch.empty_like(attn_output)
    post_rstd1 = torch.empty(tokens, dtype=torch.float32, device=attn_output.device)
    router_input = None if split_router else torch.empty_like(data["stream"])
    _MOE.attn_b1(attn_output, data["stream"], state["alpha1"], state["beta1"], state["pre_w1"],
                 ffn_input, post_rstd1, router_input, POST_NORM_EPS, RMS_EPS)
    if split_router and tokens <= FUSED_ROUTER_MAX_TOKENS:
        # One GEMM for the pooler and the router's hi/lo halves (fp32 out; scatter_norm rounds the pooler part
        # to bf16 as the bf16 pooler GEMM would).
        both = torch.mm(ffn_input, state["pool_router_t"], out_dtype=torch.float32)
        expert_input = both[:, :D_EXPERT]
        topk_weights, topk_ids, route_info, route_pos = _routing(
            both[:, D_EXPERT:D_EXPERT + N_EXPERTS], both[:, D_EXPERT + N_EXPERTS:], data["local_start"], state)
    else:
        # The router and routing run on a side stream, overlapping the pooler on the main one.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _dense_gemm(ffn_input, state, "pooler")
        with torch.cuda.stream(side_stream):
            if split_router:
                both_logits = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
                logits, logits_lo = both_logits[:, :N_EXPERTS], both_logits[:, N_EXPERTS:]
            else:
                logits = F.linear(router_input, state["router"])
                logits_lo = None
            topk_weights, topk_ids, route_info, route_pos = _routing(logits, logits_lo, data["local_start"], state)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids, route_info, route_pos):
                tensor.record_stream(main_stream)
    # This GPU's experts start at local_start (as SGLang's expert_map on that EP rank); all-reduce: identity.
    expert_output = _moe(expert_input, topk_weights.float().contiguous(), topk_ids.to(torch.int32).contiguous(),
                         data["local_start"], state, (route_info, route_pos))
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _dense_gemm(expert_output, state, "unpooler")

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input = torch.empty_like(ffn_output)
    stream = torch.empty_like(data["stream"])
    _MOE.ffn_b2(ffn_output, attn_output, data["stream"], post_rstd1,
                state["alpha12"], state["beta12"], state["beta2"],
                state["post_w2"], state["pre_w2"], next_attn_input, stream, POST_NORM_EPS, RMS_EPS)
    return next_attn_input, stream, topk_ids

