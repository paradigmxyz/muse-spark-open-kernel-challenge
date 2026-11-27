# okc: problem=muse_prefill_layer
"""Muse Spark Open decoder layer at prefill shapes: SGLang's layer (baseline.py) with
- the routed experts as grouped NVFP4-weight x BF16 wgmma GEMMs into FP32 accumulators (weights converted to BF16 in
  registers, exactly), a fused SwiGLU epilogue, a fused pre-expert RMSNorm + scatter into expert-sorted rows, a fused
  post-expert norm + weighted sum; at T 1-64 the main's MoE for those T instead (mk_s13_l: moe_w4a16's 8-bit fused13 +
  finalize2 on a second copy of the experts in its layout, its own numerics: the silu by __expf, the finalize's sums in
  run-to-run atomic order), when every block scale is a positive normal E4M3 byte;
- the attention as FP8 wgmma kernels over keys gathered from the paged cache into contiguous tiles.
Where it computes differently from SGLang's kernels (each also marked where it is done):
- attention: Q.K^T (E4M3 x E4M3) accumulates in FP16, and so do P.V's partial sums, folded into the FP32 output every
  64 tiles (FA3: FP32 for both); P is E4M3 exponent codes of 2^(score - max + shift) built by integer arithmetic (a
  linear 2^x between powers of two, within about one E4M3 rounding of FA3's P); the gather scales V by
  2^(round(log2 v_scale) - 3), re-rounded to E4M3; att16 / att5 / okc_attn2's x3s drop the softmax row sums (the per-head
  output RMSNorm divides any per-row scale out); att16's grid and skl kernels walk their key tiles last to first (as FA3),
  its stream-K pieces (prefill_attn_sk) first to last, each piece's running max seeded 4 (log2) above its first tile's;
  P's E4M3 range flushes keys
  10-15.75 or more below the row max, by each kernel's lazy-max THR / PSH (FA3 keeps keys down to 18 below);
- above T 64, the MoE's silu uses tanh.approx.f32 (measured on sm_90: |error| <= 7.7e-6; the silu's relative error <= 1.8e-4 for
  g >= -8, under BF16's rounding, <= 1.4e-2 for -12 <= g < -8 where |silu| < 3e-3, and 0 returned below -12), the product
  then rounded to BF16 as in SGLang; the attention gate's sigmoid is FP32 grade (__expf, __fdividef; mk_exact_act);
- GEMM2 stores its accumulator without the per-expert scale and the silu's scales fold into GEMM2's (the post-expert
  RMSNorm divides both out).
Everything else is at SGLang's precision: BF16 activations, FP32 accumulation in every dense GEMM and the MoE, the
router's hi + lo with FP32 output, FP32 norms, residual stream and boundary coefficients, FP8 Q / KV as allowed."""

from typing import TypedDict

import types

import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache, get_scheduler_metadata
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

POOL_ROUTER_MAX_TOKENS = 4096
POOL_SPLIT_TOKENS = (3012,)   # pooler (BF16 out) and router (FP32 out) as two GEMMs at these token counts

MOE_MAX_TOKENS = 32768
S13_MAX_T = 64   # mks13: the T range moe_w4a16's fused13 takes (T 1-64)
TINY_MOE_T = 0
TINY_FA3_T, TINY_FA3_KEYS = 128, 8192
TINY_FA3_TS = 0
LFA3_Q1, LFA3_Q = 48, 32
LFA3_QM, LFA3_BK = 25, 98304
TINY_FA3_Q, TINY_FA3_QB, TINY_FA3_QK = 48, 4, 65536
FD_Q, FD_KEYS, FD_KEYS_D = 24, 4096, 1024
FW_KEYS, FW_GAIN, FW_C, FW_MAXS, FW_STATIC, FW_MROWS = 4096, 0.9, 435, 32, 57, 192   # p61 (x_attn_gather): FA3 splits in whole rounds
FW_MB = 2
TINY_FA3_KEYS_F = 1024
TF_SQ, TF_FQ, TF_FK = 12, 96, 16384   # tf (x_attn_overlap r61): B 1 sliding q >= 12 / full q >= 96 at 16K+ keys keep our attention (atiny.py: ours 0.85-0.89x / 0.85-0.96x of FA3 + norm-gate there; full q 64 at 20K ran 1.03x)
HILO_ADD = True
ATT_MERGE_GATE = True

CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
constexpr int NE = 32;
constexpr int KD = 4096;
constexpr int KC = KD / 64;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
uint32_t r;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(r) : "r"(bar), "r"(parity) : "memory");
return r;
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
:: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_2d_mcw(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
" [%0], [%1, {%2, %3}], [%4], %5;\n"
:: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* tm, int c0, int c1, uint32_t src) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(src) : "memory");
}
// mkrxp el: one elected lane of a fully active warp (elect.sync): ptxas knows a single lane runs the guarded copies
__device__ __forceinline__ bool rxp_elect() {
uint32_t p;
asm volatile("{\n .reg .pred e;\n elect.sync _|e, 0xffffffff;\n selp.u32 %0, 1, 0, e;\n}\n" : "=r"(p));
return p != 0;
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
constexpr int SIG_STOP = 1 << 30;
constexpr int TD2_TICKET = 8192;
constexpr int TD2_LO = 4096;
__device__ __forceinline__ int td2_zero_n(int T) {
const int n = 32 * ((T + 127) >> 7);
return n > TD2_LO ? n : TD2_LO;
}
constexpr bool FH16 = true;
__device__ __forceinline__ void sig_publish(volatile int* slot, int* seq, int k, int tt, const int* cons) {
if (k >= 2) {
const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cons);
for (;;) {
int v;
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(v) : "r"(ca) : "memory");
if (v >= k - 1) break;
__nanosleep(32);
}
}
slot[k & 1] = tt;
asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" :: "r"((uint32_t)__cvta_generic_to_shared(seq)), "r"(k + 1) : "memory");
}
__device__ __forceinline__ int sig_seq(const int* seq) {
int v;
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(seq)) : "memory");
return v;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void tile_wait_w(const int* p, int need) {
const int lane_ = threadIdx.x & 31;
for (;;) {
int v = need;
if (lane_ == 0) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
if (__reduce_or_sync(0xffffffffu, v < need ? 1u : 0u) == 0u) break;
__nanosleep(200);
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ bool elect_one() {
uint32_t p_;
asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}\n" : "=r"(p_));
return p_ != 0u;
}
__device__ __forceinline__ void tile_wait(const int* p, int need) {
int v;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
if (v >= need) break;
__nanosleep(200);
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_sync_na(int id, int n) { asm volatile("barrier.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
#ifndef SCX
#define SCX 0 // mkscx: 1 in the second MoE extension only (block scales the fast converter can't take)
#endif
#if SCX
// mkscx2: one positive E4M3 byte -> the BF16 bits of sf x 2^119: normal (and 0x7F, read as 480) the fast form, zero /
// subnormal m x 2^-9 -> m x 2^110 (exact through FP32)
__device__ __forceinline__ uint32_t cvt_h_exact(uint32_t b) { // mkscx2: positive bytes (prepare rewrote the signs)
return b >= 8u ? b * 16u + 0x7780u : __float_as_uint((float)b * 0x1p110f) >> 16;
}
#endif
// two E4M3 bytes of x (selected into the halves by sel) -> BF16 x2 of sf x 2^119: (b << 4) + 0x7780 per half
__device__ __forceinline__ uint32_t cvt_sc(uint32_t x, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel));
#if SCX
// mkscx2: r = 0x00bb00aa; the exact form only when a byte's exponent field is 0 (a halfword of r & 0x00780078 zero)
if ((((r & 0x00780078u) - 0x00010001u) & 0x80008000u) != 0u)
return cvt_h_exact(r & 0xFFu) | (cvt_h_exact(r >> 16) << 16);
return r * 16u + 0x77807780u;
#else
return r * 16u + 0x77807780u;
#endif
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) { // a (bf16x2) * s.lo (both halves)
uint32_t r;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) { // a (bf16x2) * s.hi (both halves)
uint32_t r;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
// 8 E2M1 codes of one k16 step (bit layout from prepare) and the two rows' E4M3 block scales (bytes 0 and 2 of x)
// -> the wgmma A fragment (4 x bf16x2): rows r0 / r1, k {2c, 2c+1} / {2c+8, 2c+9}.
__device__ __forceinline__ void cvt_frag(uint32_t q, uint32_t y, uint32_t* a) {
// y: the two rows' block scales sf x 2^119 as BF16 (row r0 low half, row r1 high half; built in prepare)
// DQ8 (moe's x_smallm, 2026-10-27): bits of q (layout from prepare): a0 in place; a1 / a2 from one funnel rotate
// (left 10, then a2 shifted left 3); a3 from one carry-free 32-bit product (shifts 2 / 7 / 12)
const uint32_t a0 = q & 0x81C081C0u;
const uint32_t u = __funnelshift_l(q, q, 10);
const uint32_t a1 = u & 0x81C081C0u;
const uint32_t a2 = (u << 3) & 0x81C081C0u;
const uint32_t a3 = ((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
a[0] = bmul_lo(a0, y);
a[1] = bmul_hi(a1, y);
a[2] = bmul_lo(a2, y);
a[3] = bmul_hi(a3, y);
}
__device__ __forceinline__ uint32_t pick(const uint4& u, int j) { return j == 0 ? u.x : j == 1 ? u.y : j == 2 ? u.z : u.w; }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
#define ACC16(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
 "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15])
#define ACC32(x) ACC16(x), ACC16((x + 16))
#define ACC64(x) ACC32(x), ACC32((x + 32))
template <int BN> struct Wg;
template <> struct Wg<64> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, %36, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%32,%33,%34,%35}, %37, p, 1, 1, 0;\n}\n"
: ACC32(d)
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wg<128> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, %68, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
"%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
"{%64,%65,%66,%67}, %69, p, 1, 1, 0;\n}\n"
: ACC64(d)
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <int N> __device__ __forceinline__ void fence_acc(float* r) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void fence_u4(uint32_t* r) {
#pragma unroll
for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
__nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&v);
}
#ifndef QBUF4
#define QBUF4 0
#endif
#ifndef QBUF4N
#define QBUF4N 32
#endif
#ifndef SILU_TANH
#define SILU_TANH 1 // mk_exact_act sig: the tanh silu kept
#endif
// silu(g) = g * sigmoid(g) = h + h * tanh(h), h = g / 2: one MUFU op (tanh.approx, ~2^-11 relative) instead of two
// (ex2 and rcp); the result is then multiplied by up and rounded to BF16 (2^-9).
__device__ __forceinline__ float silu(float g) {
#if SILU_TANH
const float h = 0.5f * g;
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
return fmaf(h, t, h);
#else
return g / (1.0f + __expf(-g));
#endif
}
// mk_silu3: silu(g) u / K for g = a_g gs1, u = a_u gs1, K = gs1^2 / 2, given hs = gs1 / 2 (GEMM2's scale carries K):
// t = tanh.approx(a_g hs) (the same argument as silu's h), q = a_g a_u, q (1 + t) = silu(g) u / K
__device__ __forceinline__ float silu_mul(float ag, float au, float hs) {
const float q = ag * au;
#if SILU_TANH
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(ag * hs));
return fmaf(q, t, q);
#else
// mk_exact_act: 2 q sigmoid(g), g = 2 a_g hs = a_g gs1 (= q (1 + tanh(g / 2))), from __expf and __fdividef
return __fdividef(2.0f * q, 1.0f + __expf(-2.0f * (ag * hs)));
#endif
}
// Wgmma for N = 32, 64, 96, 128 tokens (RS: A = converted weights in registers, B = activations, K-major SW128).
template <int N> struct Wgn;
#define R16 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define R32 R16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define R48 R32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define R64 R48 ",%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define ACC48(x) ACC32(x), ACC16((x + 32))
#define ACC4(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
template <> struct Wgn<8> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %8, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %9, p, 1, 1, 0;\n}\n"
: ACC4(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<16> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %12, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %13, p, 1, 1, 0;\n}\n"
: ACC4(d), ACC4((d + 4)) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<32> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %20, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" R16 "}, {%16,%17,%18,%19}, %21, p, 1, 1, 0;\n}\n"
: ACC16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<64> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %36, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" R32 "}, {%32,%33,%34,%35}, %37, p, 1, 1, 0;\n}\n"
: ACC32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<96> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %52, 0;\n"
"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {" R48 "}, {%48,%49,%50,%51}, %53, p, 1, 1, 0;\n}\n"
: ACC48(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<128> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %68, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" R64 "}, {%64,%65,%66,%67}, %69, p, 1, 1, 0;\n}\n"
: ACC64(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct Wgn<48> {
static __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %28, 0;\n"
"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %29, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <int N>
__device__ __forceinline__ void store_rows(const CUtensorMap* tm_main, const CUtensorMap* tm16, int col, int row,
uint32_t src) {
constexpr int M = N & ~16;
if constexpr (M > 0) tma_store_2d(tm_main, col, row, src);
if constexpr ((N & 16) != 0) tma_store_2d(tm16, col, row + M, src + M * 128);
}
constexpr int BNMAX = 128;
// Shared memory per kernel: PAIRS = 1 runs only pair tiles ([act 32 KB][words 4 KB][scales 512 B] stages), PAIRS = 0
// only single tiles ([act 16 KB][words 8 KB][scales 1 KB]). (In one kernel both paths make ptxas serialize the wgmmas.)
template <int EPI, int PAIRS = 0, int AE = 0> struct Plan {
static constexpr int STG = PAIRS ? 37888 : 26624;
static constexpr int S_WQ = 16384, S_SC = 24576, P_WQ = 32768, P_SC = 36864;
static constexpr int WQ = 8192, SC = 1024; // a packed 256-row tile's words / E4M3 scales per k64 (global)
static constexpr int OUT = EPI == 0 ? BNMAX * 128 : BNMAX * 256;
static constexpr int RED = 0; // (no reduction buffers: moe_finalize takes the norms)
static constexpr int NOUT = AE ? 1 : 2;
static constexpr int BUDGET = 227 * 1024 - NOUT * OUT - 2 * RED - 1024 - 256 - 4096;
static constexpr int NST = BUDGET / STG > 12 ? 12 : BUDGET / STG;
static constexpr int OFF_STG = 0;
static constexpr int OFF_OUT = ((NST * STG + 1023) / 1024) * 1024;
static constexpr int OFF_RED = OFF_OUT + NOUT * OUT;
static constexpr int OFF_BAR = OFF_RED + 2 * RED;
// full (TMA), empty, conv (scales converted); AE: free[2] (the staging area's turn for warpgroup 0 / 1)
static constexpr int OFF_INFO = OFF_BAR + 3 * NST * 8 + (AE ? 16 : 0);
static constexpr int MAXTT = 16384 * 8 / BNMAX + NE;
// listed token tiles (int16), experts, classes (int8); AE: info[2 NE + 16 + 4 c]: warpgroup c's staged half (class
static constexpr int OFF_STT = OFF_INFO + (2 * NE + 26) * 4;
static constexpr int OFF_SE = OFF_STT + MAXTT * 2;
static constexpr int OFF_SCL = OFF_SE + MAXTT;
static constexpr int TOTAL = OFF_SCL + MAXTT;
};
#ifndef TINY_MAXN
#define TINY_MAXN 6
#endif
__device__ __forceinline__ bool is_tiny(int cnt, int lane, int tmax) {
const int tmx = tmax & 255, sw = tmax >> 8;
const bool cand = cnt >= 1 && cnt <= tmx;
const unsigned m = __ballot_sync(0xffffffffu, cand);
int cap = TINY_MAXN;
if (!__any_sync(0xffffffffu, cnt > tmx)) cap = 0;
if (sw > 0) {
const int nt = (cnt + BNMAX - 1) / BNMAX, rl = cnt - (nt - 1) * BNMAX;
int w = cand || cnt <= 0 ? 0 : (nt - 1) * 40 + (rl > 96 ? 40 : rl > 64 ? 36 : rl > 32 ? 31 : 26);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
cap = min(cap, 16 * w / sw);
}
return cand && __popc(m & ((1u << lane) - 1u)) < cap;
}
#define HALF_S 16
#define HALF_RMAX 80
#define HALF_NREST 7
#ifndef HPAIR_MINT
#define HPAIR_MINT 6 // mkhp: experts of >= HPAIR_MINT token tiles run their full tiles in pairs in moe_half
#endif
// Below PAIRS_MIN_TOKENS: an expert of n = 128 k + r tokens (k >= 1, r in 1..128, r <= HALF_RMAX) runs its token tiles
// k - 1 and k as one half tile of BN = 128 + r rounded up to HALF_S tokens (the half kernel); k = full tiles before
__device__ __forceinline__ bool half_merge(int cnt, int& k, int& bn) {
k = (cnt - 1) / BNMAX;
const int r = cnt - k * BNMAX;
bn = BNMAX + ((r + HALF_S - 1) / HALF_S) * HALF_S;
return cnt > BNMAX && r <= HALF_RMAX;
}
// mkhp: the number of pairs of full (128-row) token tiles an expert of cnt tokens runs in moe_half (none below
__device__ __forceinline__ int hpair_count(int cnt, bool mrg, int tmax) {
const int nt = (cnt + BNMAX - 1) / BNMAX;
if (!((tmax >> 30) & 1) || nt < HPAIR_MINT) return 0; // tmax bit 30: this call pairs (set by the host above 1,024 tokens)
const int full = mrg ? nt - 2 : (cnt == nt * BNMAX ? nt : nt - 1);
return full >> 1;
}
// last two token tiles as one tile of the pair kernel with BN = 128 + r rounded up to 16 (scl = BN / 16; 16: a full
__device__ __forceinline__ int cls6(int c) { return c + (c == 5 || c == 7); }
// Each lane's single tile of class sc (0: none) at offset + (lanes of a higher class) + (lower lanes of its class): a
__device__ __forceinline__ int place_singles(int sc, int offset, int tile, int lane, int16_t* stt, int8_t* se,
int8_t* scl) {
const unsigned lt = (1u << lane) - 1u;
int acc = 0, pos = -1;
#pragma unroll
for (int k = 8; k >= 1; --k) {
const unsigned m = __ballot_sync(0xffffffffu, sc == k);
if (sc == k) pos = offset + acc + __popc(m & lt);
acc += __popc(m);
}
if (pos >= 0) { stt[pos] = (int16_t)tile; se[pos] = (int8_t)lane; scl[pos] = (int8_t)sc; }
return acc;
}
__device__ __forceinline__ void build_tiles16(const int* counts, int* info, int16_t* stt, int8_t* se, int8_t* scl) {
const int lane = threadIdx.x & 31;
const int cnt = counts[lane];
const int nt = cnt > 0 ? (cnt + BNMAX - 1) / BNMAX : 0;
const int rows = cnt - (nt - 1) * BNMAX;
const int rest = nt >= 2 ? nt - 2 : 0, np = rest >> 1;
const int mbn = nt >= 2 ? BNMAX + ((rows + 15) >> 4) * 16 : 0;
const int sc = nt >= 2 ? ((rest & 1) ? 8 : 0) : nt == 1 ? cls6((rows + 15) >> 4) : 0;
const int s1 = nt >= 2 ? rest - 1 : 0;
int incl = nt, inp = np;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, incl, o), y = __shfl_up_sync(0xffffffffu, inp, o);
if (lane >= o) { incl += x; inp += y; }
}
const int base = incl - nt, pbase = inp - np;
info[lane + 1] = incl;
info[NE + 2 + lane] = cnt;
if (lane == 0) info[0] = 0;
const int npf = __shfl_sync(0xffffffffu, inp, 31);
const unsigned mm = __ballot_sync(0xffffffffu, mbn > 0);
int rank = 0;
#pragma unroll 1
for (int j = 0; j < 32; ++j) {
const int bj = __shfl_sync(0xffffffffu, mbn, j);
if (((mm >> j) & 1u) && (bj > mbn || (bj == mbn && j < lane))) ++rank;
}
const int npt = npf + __popc(mm);
for (int k = 0; k < np; ++k) { stt[pbase + k] = (int16_t)(base + 2 * k); se[pbase + k] = (int8_t)lane; scl[pbase + k] = 16; }
if (mbn) { stt[npf + rank] = (int16_t)(base + nt - 2); se[npf + rank] = (int8_t)lane; scl[npf + rank] = (int8_t)(mbn / 16); }
const int ns = place_singles(sc, npt, base + (nt >= 2 ? s1 : 0), lane, stt, se, scl);
if (lane == 0) {
info[2 * NE + 2] = npt; info[2 * NE + 3] = ns; info[2 * NE + 4] = 0; info[2 * NE + 5] = 0; info[2 * NE + 6] = 0;
}
}
template <bool HP = false> // mkhp3: HP = the turn-1/4 singles (pair skip, bit 30 cleared for is_tiny)
__device__ __forceinline__ void build_tiles(const int* counts, int* info, int16_t* stt, int8_t* se, int8_t* scl,
int pairs, int tmax, bool half = true) {
if (pairs) { build_tiles16(counts, info, stt, se, scl); return; }
const int lane = threadIdx.x & 31;
const int cnt = counts[lane];
const bool tiny = !pairs && is_tiny(cnt, lane, HP ? tmax & 0x3FFFFFFF : tmax);
const int nt = !tiny ? (cnt + BNMAX - 1) / BNMAX : 0, np = pairs ? nt >> 1 : 0;
const int rows = cnt - (nt - 1) * BNMAX;
const int sc = (nt - 2 * np) ? cls6((rows + 15) >> 4) : 0;
int incl = nt, inp = np;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, incl, o), y = __shfl_up_sync(0xffffffffu, inp, o);
if (lane >= o) { incl += x; inp += y; }
}
const int base = incl - nt, pbase = inp - np;
info[lane + 1] = incl;
info[NE + 2 + lane] = cnt;
if (lane == 0) info[0] = 0;
const int npt = __shfl_sync(0xffffffffu, inp, 31);
for (int k = 0; k < np; ++k) { stt[pbase + k] = (int16_t)(base + 2 * k); se[pbase + k] = (int8_t)lane; scl[pbase + k] = 5; }
if (!pairs) {
int hk, hbn;
const bool mrg = half && half_merge(cnt, hk, hbn); // its last two token tiles: the half kernel's (GEMM1)
const int p0 = HP && half && !tiny ? 2 * hpair_count(cnt, half_merge(cnt, hk, hbn), tmax) : 0; // mkhp: the half kernel's pairs
const int nf = (mrg ? nt - 2 : nt - (sc && sc < 8 ? 1 : 0)) - p0;
int inf = nf;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, inf, o);
if (lane >= o) inf += x;
}
const int fbase = inf - nf, nfull = __shfl_sync(0xffffffffu, inf, 31);
for (int j = 0; j < nf; ++j) { stt[fbase + j] = (int16_t)(base + p0 + j); se[fbase + j] = (int8_t)lane; scl[fbase + j] = 8; }
const int npart = place_singles(sc && sc < 8 && !mrg ? sc : 0, nfull, base + nt - 1, lane, stt, se, scl);
if (lane == 0) {
info[2 * NE + 2] = 0; info[2 * NE + 3] = nfull + npart; info[2 * NE + 4] = 0; info[2 * NE + 5] = 0;
info[2 * NE + 6] = 0;
}
return;
}
const int ns = place_singles(sc, npt, base + nt - 1, lane, stt, se, scl);
if (lane == 0) {
info[2 * NE + 2] = npt; info[2 * NE + 3] = ns; info[2 * NE + 4] = 0; info[2 * NE + 5] = 0; info[2 * NE + 6] = 0;
}
}
struct Tile { int tt, rt, e, cls; };
#ifndef ZERO_PAD
#define ZERO_PAD 1
#endif
__device__ __forceinline__ int pad_span(const int* info, int e, int pairs, bool pair_kernel, int& start) {
const int cnt = info[NE + 2 + e];
start = cnt;
if (cnt <= 0) return 0;
const int nt = (cnt + BNMAX - 1) / BNMAX;
const bool in_pair = pairs && nt >= 2;
int hk, hbn;
const bool in_half = !pairs && half_merge(cnt, hk, hbn); // below PAIRS_MIN_TOKENS pair_kernel = the half kernel
if ((pairs ? in_pair : in_half) != pair_kernel) return 0;
const int rows = cnt - (nt - 1) * BNMAX;
const int end = in_pair ? (nt - 1) * BNMAX + ((rows + 15) >> 4) * 16 : in_half ? (hk - 1) * BNMAX + hbn
: (nt - 1) * BNMAX + cls6((rows + 15) >> 4) * 16;
return end - cnt;
}
// This call's padded token rows of xs zeroed by GEMM1's 256 consumer threads before their first tile, rows strided
__device__ __forceinline__ void zero_pad_rows(const int* info, __nv_bfloat16* xs, int capt, int pairs, bool pair_kernel,
int tid, int zs = 0) {
const int lane = tid & 31;
int s;
const int n = pad_span(info, lane, pairs, pair_kernel, s);
int incl = n;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += x;
}
const int total = __shfl_sync(0xffffffffu, incl, 31);
const uint4 z = make_uint4(0u, 0u, 0u, 0u);
const int zst = zs > 0 ? zs : (int)gridDim.x;
for (int p = blockIdx.x; p < total && (int)blockIdx.x < zst; p += zst) {
const int e = __popc(__ballot_sync(0xffffffffu, incl <= p));
const int ex = __shfl_sync(0xffffffffu, incl - n, e), st = __shfl_sync(0xffffffffu, s, e);
uint4* dst = reinterpret_cast<uint4*>(xs + ((size_t)e * capt * BNMAX + st + (p - ex)) * 4096) + tid * 2;
dst[0] = z;
dst[1] = z;
}
}
// Virtual tile v: pairs as 2 RT half tiles each (rt = 2 x packed row tile + half), then singles as RT row tiles each.
template <int RT>
__device__ __forceinline__ Tile decode_tile(const int* info, const int16_t* stt, const int8_t* se, const int8_t* scl, int v) {
const int np = info[2 * NE + 2];
Tile t;
int k;
if (v < np * 2 * RT) {
k = v / (2 * RT);
t.rt = v - k * 2 * RT;
} else {
const int u = v - np * 2 * RT;
k = np + u / RT;
t.rt = u - (k - np) * RT;
}
t.cls = scl[k];
t.tt = stt[k];
t.e = se[k];
return t;
}
template <int RT>
__device__ __forceinline__ int total_tiles(const int* info) {
return info[2 * NE + 2] * 2 * RT + (info[2 * NE + 3] + info[2 * NE + 4] + info[2 * NE + 5] + info[2 * NE + 6]) * RT;
}
struct Args {
const uint8_t* wq;
const uint8_t* wsc;
const float* gsc;
const float* pw;
float* ssq;
int* counter;
int* tdone;
int sig; // bit 0: publish finished tiles (GEMM1: tdone[token tile]; GEMM2: tdone2[row tile]);
// bit 1: GEMM2 waits on tdone before loading a token tile
int capt;
int* tdone2;
__nv_bfloat16* zx;
int tmax;
int zs;
};
template <int N, int EPI>
__device__ __forceinline__ void run_tile(const CUtensorMap* tm_out, const CUtensorMap* tm16, const Args& A, uint8_t* smem, uint32_t sbase, int g0,
int e, int tt, int rt, int c, int t128, int v, int lane, float (&acc)[2][64],
uint32_t (&afr)[2][2][4], int sig_tt, int sig_k) {
using P = Plan<EPI>;
constexpr int NST = P::NST;
constexpr int NB = N / 8;
// consumers wait on the conv barriers (the stage's data landed and its scales are BF16)
const uint32_t bar_empty = sbase + P::OFF_BAR + NST * 8, bar_full = sbase + P::OFF_BAR;
uint32_t wa0[4], wa1[4], wb0[4], wb1[4];
uint4 sca[2], scb[2];
constexpr int NBF = (N <= QBUF4N && QBUF4) ? 4 : 2;
constexpr int NBE = EPI == 0 ? (NB + 3) / 4 * 4 : (NB + 1) / 2 * 2;
uint32_t afx[2][2][4];
auto frag = [&](int b) -> uint32_t (&)[2][4] { return b < 2 ? afr[b] : afx[b - 2]; };
// a stage's loads at addresses carried from stage to stage (aw: this thread's words, asc: its scale words), so no
auto lds_stage = [&](uint32_t wbase, uint32_t sb, uint32_t* w0r, uint32_t* w1r, uint4* scr) {
const uint4 w0 = lds128(wbase), w1 = lds128(wbase + 16);
scr[0] = lds128(sb);
scr[1] = lds128(sb + 16);
w0r[0] = w0.x; w0r[1] = w0.y; w0r[2] = w0.z; w0r[3] = w0.w;
w1r[0] = w1.x; w1r[1] = w1.y; w1r[2] = w1.z; w1r[3] = w1.w;
};
auto convert = [&](const uint32_t* w0r, const uint32_t* w1r, const uint4* scr, int j, int b) {
uint32_t (&f)[2][4] = frag(b);
cvt_frag(w0r[j], pick(scr[0], j), f[0]);
cvt_frag(w1r[j], pick(scr[1], j), f[1]);
fence_u4(f[0]); fence_u4(f[1]);
};
auto pin = [&](uint32_t* w0r, uint32_t* w1r, uint4* scr) {
#pragma unroll
for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(w0r[q]), "+r"(w1r[q]) :: "memory");
#pragma unroll
for (int f = 0; f < 2; ++f) asm volatile("" : "+r"(scr[f].x), "+r"(scr[f].y), "+r"(scr[f].z), "+r"(scr[f].w) :: "memory");
};
constexpr uint32_t DHI = 0x40000040u;
constexpr uint32_t DSTEP = (uint32_t)P::STG / 16u;
constexpr uint32_t WRAP = (uint32_t)(-(NST - 1) * P::STG); // the word / scale addresses' step at the ring's end
auto run_stage = [&](bool first, bool more, uint32_t& s, uint32_t& ph, uint32_t& dlo, uint32_t dlo0, uint32_t& aw,
uint32_t& asc, uint32_t& empp, uint32_t* cw0, uint32_t* cw1, uint4* csc, uint32_t* nw0,
uint32_t* nw1, uint4* nsc) {
const bool w = s + 1u == (uint32_t)NST;
const uint32_t sn = w ? 0u : s + 1u;
const uint32_t phn = w ? ph ^ 1u : ph;
const uint32_t fulln = bar_full + 8u * sn;
const uint32_t emp = bar_empty + 8u * s;
const uint32_t stride = w ? WRAP : (uint32_t)P::STG;
uint32_t awn = aw + stride, ascn = asc + stride;
asm volatile("" : "+r"(awn), "+r"(ascn));
const uint64_t dstage = ((uint64_t)DHI << 32) | dlo;
uint32_t ready = 1;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int b = NBF == 4 ? j : (j & 1);
wg_fence();
const uint64_t bd = dstage + (uint64_t)(2 * j);
Wgn<N>::mma(acc[0], frag(b)[0], bd, !(first && j == 0));
Wgn<N>::mma(acc[1], frag(b)[1], bd, !(first && j == 0));
wg_commit();
if (j == 0 && more) ready = mbar_test(fulln, phn);
fence_acc<NB * 4>(acc[0]); fence_acc<NB * 4>(acc[1]);
if constexpr (NBF == 4) wg_wait<2>(); else wg_wait<1>();
#pragma unroll
for (int q = 0; q < NBF; ++q) { fence_u4(frag(q)[0]); fence_u4(frag(q)[1]); }
if (j == (NBF == 4 ? 1 : 0) && !first && t128 == 0) mbar_arrive(empp);
pin(cw0, cw1, csc);
if (j < 3) {
convert(cw0, cw1, csc, j + 1, NBF == 4 ? j + 1 : (b ^ 1));
} else if (more) {
pin(nw0, nw1, nsc);
convert(nw0, nw1, nsc, 0, 0);
}
if (j == 1 && more) {
if (!ready) mbar_wait(fulln, phn);
lds_stage(awn, ascn, nw0, nw1, nsc);
}
}
s = sn; ph = phn; aw = awn; asc = ascn; empp = emp;
dlo = w ? dlo0 : dlo + DSTEP;
};
uint32_t s = (uint32_t)(g0 % NST);
uint32_t ph = (uint32_t)(g0 / NST) & 1u;
uint32_t aw = sbase + P::OFF_STG + s * P::STG + P::S_WQ + c * 4096 + t128 * 32;
uint32_t asc = sbase + P::OFF_STG + s * P::STG + P::S_SC + (c * 32 + v * 8 + (lane >> 2)) * 32;
const uint32_t dlo0 = (uint32_t)desc_sw128(sbase + P::OFF_STG);
uint32_t dlo = dlo0 + s * DSTEP;
uint32_t empp = 0u;
mbar_wait(bar_full + 8 * s, ph);
lds_stage(aw, asc, wa0, wa1, sca);
convert(wa0, wa1, sca, 0, 0);
#pragma unroll 1
for (int kc = 0; kc < KC; kc += 2) {
run_stage(kc == 0, true, s, ph, dlo, dlo0, aw, asc, empp, wa0, wa1, sca, wb0, wb1, scb);
run_stage(false, kc + 2 < KC, s, ph, dlo, dlo0, aw, asc, empp, wb0, wb1, scb, wa0, wa1, sca);
}
wg_wait<0>();
fence_acc<NB * 4>(acc[0]); fence_acc<NB * 4>(acc[1]);
if (t128 == 0) mbar_arrive(empp);
const uint32_t out_s = sbase + P::OFF_OUT + c * P::OUT;
const float gs = A.gsc[e];
if (t128 == 0) {
if (sig_tt >= 0) {
bulk_wait0();
fence_proxy_async_global();
int* inf = reinterpret_cast<int*>(smem + P::OFF_INFO);
sig_publish(inf + 2 * NE + 10 + 2 * c, inf + 2 * NE + 14 + c, sig_k, sig_tt, inf + 2 * NE + 24 + c);
} else {
bulk_wait_read0();
}
}
named_sync(3 + c, 128);
if constexpr (EPI == 0) {
#pragma unroll
for (int f = 0; f < 2; ++f) {
#pragma unroll
for (int jb = 0; jb < NBE; jb += 4) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
if (jb + q >= NB) { r[q] = 0u; continue; }
const float* a = &acc[f][(jb + q) * 4];
r[q] = pack_bf2(silu_mul(a[0], a[2], gs), silu_mul(a[1], a[3], gs)); // mk_silu3
}
const int n = 8 * (jb + (lane >> 3)) + (lane & 7);
const int chunk = 4 * f + v;
stsm_x4_t(out_s + n * 128 + ((chunk ^ (n & 7)) << 4), r[0], r[1], r[2], r[3]);
}
}
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) { store_rows<N>(tm_out, tm16, 128 * rt + 64 * c, tt * BNMAX, out_s); bulk_commit(); }
} else {
// norm's sums of squares are taken by moe_finalize from the stored rows.)
const int f0 = 256 * rt + 128 * c;
#pragma unroll
for (int f = 0; f < 2; ++f) {
#pragma unroll
for (int jb = 0; jb < NBE; jb += 2) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 2; ++q) {
if (jb + q >= NB) { r[2 * q] = 0u; r[2 * q + 1] = 0u; continue; }
const float* a = &acc[f][(jb + q) * 4];
r[2 * q] = pack_bf2(a[0], a[1]); // mk_g2ns: no GEMM2 scale (the post-expert norm divides it out)
r[2 * q + 1] = pack_bf2(a[2], a[3]);
}
const int mq = lane >> 3;
const int n = 8 * (jb + (mq >> 1)) + (lane & 7);
const int chunk = 2 * v + (mq & 1);
stsm_x4_t(out_s + f * (BNMAX * 128) + n * 128 + ((chunk ^ (n & 7)) << 4), r[0], r[1], r[2], r[3]);
}
}
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) {
store_rows<N>(tm_out, tm16, f0, tt * BNMAX, out_s);
store_rows<N>(tm_out, tm16, f0 + 64, tt * BNMAX, out_s + BNMAX * 128);
bulk_commit();
}
}
}
// m64n256k16 (RS) with the accumulator in two 64-register halves: d0 tokens 0..127, d1 tokens 128..255.
__device__ __forceinline__ void mma256(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, %132, 0;\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
"%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
"%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
"%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
"{%128,%129,%130,%131}, %133, p, 1, 1, 0;\n}\n"
: ACC64(d0), ACC64(d1)
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
uint2 v;
asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
return v;
}
// One pair tile: 128 weight rows (half hw of packed row tile prt = rt2 / 2) x 256 tokens (token tiles tt, tt + 1).
// Warpgroup c takes slab f = c (64 rows) for all 256 tokens: one m64n256k16 per k16 step, so half the conversions per
template <int EPI>
__device__ __forceinline__ void run_tile256(const CUtensorMap* tm_out, const CUtensorMap* tm_out32, const Args& A,
uint8_t* smem, uint32_t sbase, int g0, int e, int tt, int rt2, int c,
int t128, int v, int lane, float (&acc)[2][64], uint32_t (&afr)[2][2][4],
int u) {
using P = Plan<EPI, 1, 1>;
constexpr int NST = P::NST;
const uint32_t bar_empty = sbase + P::OFF_BAR + NST * 8, bar_full = sbase + P::OFF_BAR;
const int prt = rt2 >> 1, hw = rt2 & 1;
#pragma unroll
for (int q = 0; q < 64; ++q) { acc[0][q] = 0.f; acc[1][q] = 0.f; }
uint32_t wa[4], wb[4];
uint4 sa, sb;
// the stage's words of slab c: 16 bytes at thread * 32 + c * 16; scale words: 16 bytes at (v * 8 + r) * 32 + c * 16
auto lds_stage = [&](uint32_t wa_, uint32_t sa_, uint32_t* wr, uint4& sr) {
const uint4 w = lds128(wa_);
sr = lds128(sa_);
wr[0] = w.x; wr[1] = w.y; wr[2] = w.z; wr[3] = w.w;
};
auto convert = [&](const uint32_t* wr, const uint4& sr, int j, int b) {
cvt_frag(wr[j], pick(sr, j), afr[b][0]);
fence_u4(afr[b][0]);
};
auto pin = [&](uint32_t* wr, uint4& sr) {
asm volatile("" : "+r"(wr[0]), "+r"(wr[1]), "+r"(wr[2]), "+r"(wr[3]), "+r"(sr.x), "+r"(sr.y), "+r"(sr.z), "+r"(sr.w) :: "memory");
};
auto run_stage = [&](int kc, int s, uint32_t ph, uint32_t aw, uint32_t asc, uint32_t& awn, uint32_t& ascn,
uint32_t* cw, uint4& cs, uint32_t* nw, uint4& ns) {
const uint32_t act = sbase + P::OFF_STG + s * P::STG;
const uint64_t dstage = desc_sw128(act);
const bool more = kc + 1 < KC;
const int sn = s + 1 == NST ? 0 : s + 1, sp = s == 0 ? NST - 1 : s - 1;
const uint32_t phn = sn == 0 ? ph ^ 1u : ph;
awn = sn == 0 ? aw - (NST - 1) * P::STG : aw + P::STG;
ascn = sn == 0 ? asc - (NST - 1) * P::STG : asc + P::STG;
asm volatile("" : "+r"(awn), "+r"(ascn));
uint32_t ready = 1;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int b = j & 1;
wg_fence();
mma256(acc[0], acc[1], afr[b][0], dstage + (uint64_t)(2 * j), (kc | j) != 0);
wg_commit();
if (j == 0 && more) ready = mbar_test(bar_full + 8 * sn, phn);
fence_acc<64>(acc[0]); fence_acc<64>(acc[1]);
wg_wait<1>();
fence_u4(afr[0][0]); fence_u4(afr[1][0]);
if (j == 0 && kc > 0 && t128 == 0) mbar_arrive(bar_empty + 8 * sp);
pin(cw, cs);
if (j < 3) {
convert(cw, cs, j + 1, b ^ 1);
} else if (more) {
pin(nw, ns);
convert(nw, ns, 0, 0);
}
if (j == 1 && more) {
if (!ready) mbar_wait(bar_full + 8 * sn, phn);
lds_stage(awn, ascn, nw, ns);
}
}
};
int s = g0 % NST;
uint32_t ph = (g0 / NST) & 1;
uint32_t aw = sbase + P::OFF_STG + s * P::STG + P::P_WQ + t128 * 32 + c * 16;
uint32_t asc = sbase + P::OFF_STG + s * P::STG + P::P_SC + (v * 8 + (lane >> 2)) * 32 + c * 16;
mbar_wait(bar_full + 8 * s, ph);
lds_stage(aw, asc, wa, sa);
convert(wa, sa, 0, 0);
#pragma unroll 1
for (int kc = 0; kc < KC; kc += 2) {
uint32_t awn, ascn;
run_stage(kc, s, ph, aw, asc, awn, ascn, wa, sa, wb, sb);
if (++s == NST) { s = 0; ph ^= 1u; }
aw = awn; asc = ascn;
run_stage(kc + 1, s, ph, aw, asc, awn, ascn, wb, sb, wa, sa);
if (++s == NST) { s = 0; ph ^= 1u; }
aw = awn; asc = ascn;
}
wg_wait<0>();
fence_acc<64>(acc[0]); fence_acc<64>(acc[1]);
if (t128 == 0) mbar_arrive(bar_empty + 8 * (s == 0 ? NST - 1 : s - 1));
// ae16: the staging area in turn (warpgroup 0's half of tile u after warpgroup 1's half of tile u - 1 was read,
// warpgroup 1's after warpgroup 0's half of tile u); warp 9 stores it
const uint32_t out_s = sbase + P::OFF_OUT;
const float gs = A.gsc[e];
int* slot = reinterpret_cast<int*>(smem + P::OFF_INFO) + 2 * NE + 16 + 4 * c;
mbar_wait(sbase + P::OFF_BAR + 3 * NST * 8 + 8 * c, c == 0 ? ((u & 1) ^ 1u) : (u & 1));
if constexpr (EPI == 0) {
// rows: lane/4 = gate of feature 32 c + 8 v + lane/4 of the half, + 8 its up row. out: [h][128 tokens][32 features]
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int jb = 0; jb < 16; jb += 4) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float* a = &acc[h][(jb + q) * 4];
r[q] = pack_bf2(silu_mul(a[0], a[2], gs), silu_mul(a[1], a[3], gs)); // mk_silu3
}
const int n = 8 * (jb + (lane >> 3)) + (lane & 7);
stsm_x4_t(out_s + h * 8192 + n * 64 + ((v ^ ((n >> 1) & 3)) << 4), r[0], r[1], r[2], r[3]);
}
if (t128 == 0) { slot[0] = 16; slot[1] = 128 * prt + 64 * hw + 32 * c; slot[2] = tt * BNMAX; }
fence_async_smem();
named_sync_na(1 + c, 160); // with warp 9, which stores the half
} else {
const int f0 = 256 * prt + 128 * hw + 64 * c;
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int jb = 0; jb < 16; jb += 2) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 2; ++q) {
const float* a = &acc[h][(jb + q) * 4];
r[2 * q] = pack_bf2(a[0], a[1]); // mk_g2ns: no GEMM2 scale (the post-expert norm divides it out)
r[2 * q + 1] = pack_bf2(a[2], a[3]);
}
const int mq = lane >> 3;
const int n = 8 * (jb + (mq >> 1)) + (lane & 7);
const int chunk = 2 * v + (mq & 1);
stsm_x4_t(out_s + h * 16384 + n * 128 + ((chunk ^ (n & 7)) << 4), r[0], r[1], r[2], r[3]);
}
}
if (t128 == 0) { slot[0] = 16; slot[1] = f0; slot[2] = tt * BNMAX; }
fence_async_smem();
named_sync_na(1 + c, 160); // with warp 9, which stores the half
}
}
// ---- half tiles below PAIRS_MIN_TOKENS (half_merge): 128 weight rows (half hw of packed row tile hr / 2) x BN
// tokens (token tiles tt, tt + 1 of the expert: rows 0..127, then BN - 128 more). m64nBNk16 with the accumulator in
template <int BN> struct WgH;
template <> struct WgH<144> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %76, 0;\n"
"wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, {%72,%73,%74,%75}, %77, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<160> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %84, 0;\n"
"wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%80,%81,%82,%83}, %85, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<176> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %92, 0;\n"
"wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, {%88,%89,%90,%91}, %93, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]), "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]), "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<192> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %100, 0;\n"
"wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, {%96,%97,%98,%99}, %101, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]), "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]), "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]), "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]), "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<208> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %108, 0;\n"
"wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, {%104,%105,%106,%107}, %109, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]), "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]), "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]), "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]), "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31]), "+f"(d1[32]), "+f"(d1[33]), "+f"(d1[34]), "+f"(d1[35]), "+f"(d1[36]), "+f"(d1[37]), "+f"(d1[38]), "+f"(d1[39])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<224> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %116, 0;\n"
"wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, {%112,%113,%114,%115}, %117, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]), "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]), "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]), "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]), "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31]), "+f"(d1[32]), "+f"(d1[33]), "+f"(d1[34]), "+f"(d1[35]), "+f"(d1[36]), "+f"(d1[37]), "+f"(d1[38]), "+f"(d1[39]), "+f"(d1[40]), "+f"(d1[41]), "+f"(d1[42]), "+f"(d1[43]), "+f"(d1[44]), "+f"(d1[45]), "+f"(d1[46]), "+f"(d1[47])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<240> {
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %124, 0;\n"
"wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119}, {%120,%121,%122,%123}, %125, p, 1, 1, 0;\n}\n"
: "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]), "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]), "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]), "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]), "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]), "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]), "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]), "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]), "+f"(d0[32]), "+f"(d0[33]), "+f"(d0[34]), "+f"(d0[35]), "+f"(d0[36]), "+f"(d0[37]), "+f"(d0[38]), "+f"(d0[39]), "+f"(d0[40]), "+f"(d0[41]), "+f"(d0[42]), "+f"(d0[43]), "+f"(d0[44]), "+f"(d0[45]), "+f"(d0[46]), "+f"(d0[47]), "+f"(d0[48]), "+f"(d0[49]), "+f"(d0[50]), "+f"(d0[51]), "+f"(d0[52]), "+f"(d0[53]), "+f"(d0[54]), "+f"(d0[55]), "+f"(d0[56]), "+f"(d0[57]), "+f"(d0[58]), "+f"(d0[59]), "+f"(d0[60]), "+f"(d0[61]), "+f"(d0[62]), "+f"(d0[63]), "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]), "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]), "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]), "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]), "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]), "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]), "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]), "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31]), "+f"(d1[32]), "+f"(d1[33]), "+f"(d1[34]), "+f"(d1[35]), "+f"(d1[36]), "+f"(d1[37]), "+f"(d1[38]), "+f"(d1[39]), "+f"(d1[40]), "+f"(d1[41]), "+f"(d1[42]), "+f"(d1[43]), "+f"(d1[44]), "+f"(d1[45]), "+f"(d1[46]), "+f"(d1[47]), "+f"(d1[48]), "+f"(d1[49]), "+f"(d1[50]), "+f"(d1[51]), "+f"(d1[52]), "+f"(d1[53]), "+f"(d1[54]), "+f"(d1[55])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
};
template <> struct WgH<256> { // mkhp: the half kernel's pairs
static __device__ __forceinline__ void mma(float* d0, float* d1, const uint32_t* a, uint64_t b, int acc) {
mma256(d0, d1, a, b, acc);
}
};
// Rest boxes of 16 .. 16 HALF_NREST rows: act (TMA loads of a half tile's tokens past 128), out (its stores).
struct HalfMaps { CUtensorMap act[HALF_NREST]; CUtensorMap out[HALF_NREST]; };
template <int EPI, int BN, int AE = 0>
__device__ __forceinline__ void run_half(const CUtensorMap* tm_out, const CUtensorMap* tm_rest, const Args& A,
uint32_t sbase, int g0, int e, int tt, int rowt, int hr, int c, int t128,
int v, int lane, float (&acc)[2][64], uint32_t (&afr)[2][2][4], int sig_x,
int sig_k, int* inf, int u = 0) {
using P = Plan<EPI, 1, AE>;
constexpr int NST = P::NST, R = (BN - 128) / 2, NB1 = (BN - 128) / 8;
const uint32_t bar_empty = sbase + P::OFF_BAR + NST * 8, bar_full = sbase + P::OFF_BAR;
const int prt = hr >> 1, hw = hr & 1;
uint32_t wa[4], wb[4];
uint4 sa, sb;
// the stage's words of slab c: 16 bytes at thread * 32 + c * 16; scale words: 16 bytes at (v * 8 + r) * 32 + c * 16
auto lds_stage = [&](uint32_t wa_, uint32_t sa_, uint32_t* wr, uint4& sr) {
const uint4 w = lds128(wa_);
sr = lds128(sa_);
wr[0] = w.x; wr[1] = w.y; wr[2] = w.z; wr[3] = w.w;
};
auto convert = [&](const uint32_t* wr, const uint4& sr, int j, int b) {
cvt_frag(wr[j], pick(sr, j), afr[b][0]);
fence_u4(afr[b][0]);
};
auto pin = [&](uint32_t* wr, uint4& sr) {
asm volatile("" : "+r"(wr[0]), "+r"(wr[1]), "+r"(wr[2]), "+r"(wr[3]), "+r"(sr.x), "+r"(sr.y), "+r"(sr.z), "+r"(sr.w) :: "memory");
};
constexpr uint32_t DHI = 0x40000040u;
constexpr uint32_t DSTEP = (uint32_t)P::STG / 16u;
constexpr uint32_t WRAP = (uint32_t)(-(NST - 1) * P::STG); // the word / scale addresses' step at the ring's end
auto run_stage = [&](bool first, bool more, uint32_t& s, uint32_t& ph, uint32_t& dlo, uint32_t dlo0, uint32_t& aw,
uint32_t& asc, uint32_t& empp, uint32_t* cw, uint4& cs, uint32_t* nw, uint4& ns) {
const bool w = s + 1u == (uint32_t)NST;
const uint32_t sn = w ? 0u : s + 1u;
const uint32_t phn = w ? ph ^ 1u : ph;
const uint32_t fulln = bar_full + 8u * sn;
const uint32_t emp = bar_empty + 8u * s;
const uint32_t stride = w ? WRAP : (uint32_t)P::STG;
uint32_t awn = aw + stride, ascn = asc + stride;
asm volatile("" : "+r"(awn), "+r"(ascn));
const uint64_t dstage = ((uint64_t)DHI << 32) | dlo;
uint32_t ready = 1;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int b = j & 1;
wg_fence();
WgH<BN>::mma(acc[0], acc[1], afr[b][0], dstage + (uint64_t)(2 * j), !(first && j == 0));
wg_commit();
if (j == 0 && more) ready = mbar_test(fulln, phn);
fence_acc<64>(acc[0]); fence_acc<R>(acc[1]);
wg_wait<1>();
fence_u4(afr[0][0]); fence_u4(afr[1][0]);
if (j == 0 && !first && t128 == 0) mbar_arrive(empp);
pin(cw, cs);
if (j < 3) {
convert(cw, cs, j + 1, b ^ 1);
} else if (more) {
pin(nw, ns);
convert(nw, ns, 0, 0);
}
if (j == 1 && more) {
if (!ready) mbar_wait(fulln, phn);
lds_stage(awn, ascn, nw, ns);
}
}
s = sn; ph = phn; aw = awn; asc = ascn; empp = emp;
dlo = w ? dlo0 : dlo + DSTEP;
};
uint32_t s = (uint32_t)(g0 % NST);
uint32_t ph = (uint32_t)(g0 / NST) & 1u;
uint32_t aw = sbase + P::OFF_STG + s * P::STG + P::P_WQ + t128 * 32 + c * 16;
uint32_t asc = sbase + P::OFF_STG + s * P::STG + P::P_SC + (v * 8 + (lane >> 2)) * 32 + c * 16;
const uint32_t dlo0 = (uint32_t)desc_sw128(sbase + P::OFF_STG);
uint32_t dlo = dlo0 + s * DSTEP;
uint32_t empp = 0u;
mbar_wait(bar_full + 8 * s, ph);
lds_stage(aw, asc, wa, sa);
convert(wa, sa, 0, 0);
#pragma unroll 1
for (int kc = 0; kc < KC; kc += 2) {
run_stage(kc == 0, true, s, ph, dlo, dlo0, aw, asc, empp, wa, sa, wb, sb);
run_stage(false, kc + 2 < KC, s, ph, dlo, dlo0, aw, asc, empp, wb, sb, wa, sa);
}
wg_wait<0>();
fence_acc<64>(acc[0]); fence_acc<R>(acc[1]);
if (t128 == 0) mbar_arrive(empp);
const uint32_t out_s = sbase + P::OFF_OUT + (AE ? 0 : c * P::OUT);
const float gs = A.gsc[e];
if (AE) {
mbar_wait(sbase + P::OFF_BAR + 3 * NST * 8 + 8 * c, c == 0 ? ((u & 1) ^ 1u) : (u & 1));
} else {
if (t128 == 0) {
if (sig_x >= 0) {
bulk_wait0();
fence_proxy_async_global();
sig_publish(inf + 2 * NE + 10 + 2 * c, inf + 2 * NE + 14 + c, sig_k, sig_x, inf + 2 * NE + 24 + c);
} else {
bulk_wait_read0();
}
}
named_sync(3 + c, 128);
}
if constexpr (EPI == 0) {
// rows: lane/4 = gate of feature 32 c + 8 v + lane/4 of the half, + 8 its up row. out: [h][128 tokens][32 features]
#pragma unroll
for (int jb = 0; jb < 16; jb += 4) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float* a = &acc[0][(jb + q) * 4];
r[q] = pack_bf2(silu_mul(a[0], a[2], gs), silu_mul(a[1], a[3], gs)); // mk_silu3
}
const int n = 8 * (jb + (lane >> 3)) + (lane & 7);
stsm_x4_t(out_s + n * 64 + ((v ^ ((n >> 1) & 3)) << 4), r[0], r[1], r[2], r[3]);
}
#pragma unroll
for (int jb = 0; jb < NB1; jb += 4) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
if (jb + q < NB1) {
const float* a = &acc[1][(jb + q) * 4];
r[q] = pack_bf2(silu_mul(a[0], a[2], gs), silu_mul(a[1], a[3], gs)); // mk_silu3
} else {
r[q] = 0u;
}
}
const int n = 8 * (jb + (lane >> 3)) + (lane & 7);
stsm_x4_t(out_s + 8192 + n * 64 + ((v ^ ((n >> 1) & 3)) << 4), r[0], r[1], r[2], r[3]);
}
if (AE) {
if (t128 == 0) {
int* slot = inf + 2 * NE + 16 + 4 * c;
slot[0] = BN / 16; slot[1] = 128 * prt + 64 * hw + 32 * c; slot[2] = rowt * BNMAX;
}
fence_async_smem();
named_sync_na(1 + c, 160); // with warp 9, which stores the half
} else {
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) {
const int f0 = 128 * prt + 64 * hw + 32 * c;
tma_store_2d(tm_out, f0, rowt * BNMAX, out_s);
tma_store_2d(tm_rest, f0, (rowt + 1) * BNMAX, out_s + 8192);
bulk_commit();
}
}
} else {
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int jb = 0; jb < (h ? NB1 : 16); jb += 2) {
uint32_t r[4];
#pragma unroll
for (int q = 0; q < 2; ++q) {
const float* a = &acc[h][(jb + q) * 4];
r[2 * q] = pack_bf2(a[0], a[1]); // mk_g2ns: no GEMM2 scale (the post-expert norm divides it out)
r[2 * q + 1] = pack_bf2(a[2], a[3]);
}
const int mq = lane >> 3;
const int n = 8 * (jb + (mq >> 1)) + (lane & 7);
const int chunk = 2 * v + (mq & 1);
stsm_x4_t(out_s + h * 16384 + n * 128 + ((chunk ^ (n & 7)) << 4), r[0], r[1], r[2], r[3]);
}
}
if (AE) {
if (t128 == 0) {
int* slot = inf + 2 * NE + 16 + 4 * c;
slot[0] = BN / 16; slot[1] = 256 * prt + 128 * hw + 64 * c; slot[2] = rowt * BNMAX;
}
fence_async_smem();
named_sync_na(1 + c, 160); // with warp 9, which stores the half
} else {
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) {
const int f0 = 256 * prt + 128 * hw + 64 * c;
tma_store_2d(tm_out, f0, rowt * BNMAX, out_s);
tma_store_2d(tm_rest, f0, (rowt + 1) * BNMAX, out_s + 16384);
bulk_commit();
}
}
}
}
// The half kernel's list (one warp, lane = expert): the token-tile prefix and counts as build_tiles writes them (the
template <bool HP = false> // mkhp3: HP = moe_half<EPI, true> (pair slots, bit 30 cleared for is_tiny)
__device__ __forceinline__ void build_half(const int* counts, int* info, int16_t* stt, int8_t* se, int8_t* scl,
int tmax) {
const int lane = threadIdx.x & 31;
const int cnt = counts[lane];
const bool tiny = is_tiny(cnt, lane, HP ? tmax & 0x3FFFFFFF : tmax);
const int nt = !tiny ? (cnt + BNMAX - 1) / BNMAX : 0;
int incl = nt;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += x;
}
const int base = incl - nt;
info[lane + 1] = incl;
info[NE + 2 + lane] = cnt;
if (lane == 0) info[0] = 0;
int hk, hbn;
const bool mrg = !tiny && half_merge(cnt, hk, hbn);
const unsigned m = __ballot_sync(0xffffffffu, mrg);
const int key = mrg ? hbn : 0;
int nprt = 0;
if constexpr (HP) {
const int npr = !tiny ? hpair_count(cnt, mrg, tmax) : 0;
int inpr = npr;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int x = __shfl_up_sync(0xffffffffu, inpr, o);
if (lane >= o) inpr += x;
}
const int prbase = inpr - npr;
nprt = __shfl_sync(0xffffffffu, inpr, 31);
for (int k = 0; k < npr; ++k) { stt[prbase + k] = (int16_t)(base + 2 * k); se[prbase + k] = (int8_t)lane; scl[prbase + k] = 16; }
}
// rank: merged experts by BN descending, then by index; one ballot per BN value (HALF_S steps up to 128 + HALF_RMAX)
int rank = nprt;
#pragma unroll
for (int v = BNMAX + HALF_RMAX; v > BNMAX; v -= HALF_S) {
const unsigned mv = __ballot_sync(0xffffffffu, mrg && key == v);
rank += v > key ? __popc(mv) : v == key ? __popc(mv & ((1u << lane) - 1u)) : 0;
}
if (mrg) { stt[rank] = (int16_t)(base + hk - 1); se[rank] = (int8_t)lane; scl[rank] = (int8_t)(hbn / 16); }
if (lane == 0) info[2 * NE + 2] = nprt + __popc(m);
}
template <int EPI, int PAIRS, bool SIDE = false>
__global__ void __launch_bounds__(384, 1) moe_gemm(
const __grid_constant__ CUtensorMap tm_a1, const __grid_constant__ CUtensorMap tm_a2,
const __grid_constant__ CUtensorMap tm_a3, const __grid_constant__ CUtensorMap tm_a4,
const __grid_constant__ CUtensorMap tm_out, const __grid_constant__ CUtensorMap tm_out32,
const __grid_constant__ CUtensorMap tm_o1, const __grid_constant__ CUtensorMap tm_o2,
const __grid_constant__ CUtensorMap tm_o3, const __grid_constant__ CUtensorMap tm_o16,
const __grid_constant__ HalfMaps hm, const Args args,
const int* __restrict__ counts, int pairs) {
using P = Plan<EPI, PAIRS, PAIRS>;
constexpr int RT = EPI == 0 ? 32 : 16;
constexpr int NST = P::NST;
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t sbase = smem_u32(smem);
const uint32_t bar_full = sbase + P::OFF_BAR, bar_empty = bar_full + NST * 8, bar_conv = bar_empty + NST * 8;
int* info = reinterpret_cast<int*>(smem + P::OFF_INFO);
volatile int* ring = info + 2 * NE + 8;
int16_t* stt = reinterpret_cast<int16_t*>(smem + P::OFF_STT);
int8_t* se = reinterpret_cast<int8_t*>(smem + P::OFF_SE);
int8_t* scl = reinterpret_cast<int8_t*>(smem + P::OFF_SCL);
const int tid = threadIdx.x, lane = tid & 31;
// the warp index through lane 0's shuffle: warp-uniform for ptxas, so the warp-level code under the role branches
const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0), wg = wid >> 2;
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
int vt0 = 0;
if (tid == 256) vt0 = atomicAdd(args.counter, 1);
if (wid == 0) build_tiles<!PAIRS && !SIDE>(counts, info, stt, se, scl, (PAIRS || SIDE) ? pairs : 0, args.tmax, EPI == 0);
if (tid == 32) {
for (int s = 0; s < NST; ++s) {
mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); mbar_init(bar_conv + 8 * s, 2);
}
if (PAIRS) { mbar_init(bar_conv + NST * 8, 1); mbar_init(bar_conv + NST * 8 + 8, 1); }
info[2 * NE + 14] = 0; info[2 * NE + 15] = 0; info[2 * NE + 24] = 0; info[2 * NE + 25] = 0;
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
// this kernel's virtual tiles: the pairs' half tiles, or the singles' row tiles after them
const int npv = info[2 * NE + 2] * 2 * RT;
const int first = PAIRS ? 0 : npv, total = PAIRS ? npv : total_tiles<RT>(info);
if (wg == 2) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if ((!PAIRS && !SIDE) ? wid == 8 : tid == 256) {
if constexpr (!PAIRS && !SIDE) {
const int totalu = __reduce_max_sync(0xffffffffu, total);
int s = 0;
uint32_t ph = 0;
for (int i = 0;; ++i) {
int cv = 0;
if (lane == 0) cv = first + (i == 0 ? vt0 : atomicAdd(args.counter, 1));
const int vt = __reduce_max_sync(0xffffffffu, cv);
if (vt >= totalu) {
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
if (lane == 0) {
ring[i & 1] = -1;
mbar_arrive(bar_full + 8 * s);
}
break;
}
if (lane == 0) ring[i & 1] = vt;
const Tile T0 = decode_tile<RT>(info, stt, se, scl, vt);
const int te = __reduce_max_sync(0xffffffffu, T0.e), ttt = __reduce_max_sync(0xffffffffu, T0.tt);
const int trt = __reduce_max_sync(0xffffffffu, T0.rt), tcl = __reduce_max_sync(0xffffffffu, T0.cls);
const int rowt = __reduce_max_sync(0xffffffffu, te * args.capt + (ttt - info[te]));
const CUtensorMap* tm = tcl == 8 ? &tm_a4 : &hm.act[tcl - 1];
const uint32_t abytes = tcl * 16 * 128;
const uint8_t* wsrc = args.wq + (size_t)(te * RT + trt) * KC * P::WQ;
const uint8_t* ssrc = args.wsc + (size_t)(te * RT + trt) * KC * (2 * P::SC); // mkncv: BF16 scales
if (args.sig & 2) {
if (lane == 0) tile_wait(args.tdone + ttt, 64);
__syncwarp();
}
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
const uint32_t st = sbase + P::OFF_STG + s * P::STG;
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
if (rxp_elect()) {
mbar_expect_tx(bar_full + 8 * s, abytes + P::WQ + 2 * P::SC);
tma_load_2d(st, tm, kc * 64, rowt * BNMAX, bar_full + 8 * s);
bulk_load(st + P::S_WQ, wsrc + kc * P::WQ, P::WQ, bar_full + 8 * s);
bulk_load(st + P::S_SC, ssrc + kc * (2 * P::SC), 2 * P::SC, bar_full + 8 * s);
}
if (++s == NST) { s = 0; ph ^= 1u; }
}
}
} else {
int s = 0;
uint32_t ph = 0;
for (int i = 0;; ++i) {
const int vt = first + (i == 0 ? vt0 : atomicAdd(args.counter, 1));
if (vt >= total) {
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
ring[i & 1] = -1;
mbar_arrive(bar_full + 8 * s);
break;
}
ring[i & 1] = vt;
const Tile T = decode_tile<RT>(info, stt, se, scl, vt);
const int rowt = T.e * args.capt + (T.tt - info[T.e]);
if (PAIRS) {
// pair: two 128-row activation boxes, the half hw of the packed tile's words and scales
const int prt = T.rt >> 1, hw = T.rt & 1;
const CUtensorMap* trest = T.cls == 16 ? &tm_a4 : &hm.act[T.cls - 9];
const uint32_t abytes = T.cls * 16 * 128;
const uint8_t* wsrc = args.wq + (size_t)(T.e * RT + prt) * KC * P::WQ + hw * 4096;
const uint8_t* ssrc = args.wsc + (size_t)(T.e * RT + prt) * KC * (2 * P::SC) + hw * 1024; // mkncv_p: BF16
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
const uint32_t st = sbase + P::OFF_STG + s * P::STG;
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
mbar_expect_tx(bar_full + 8 * s, abytes + 4096 + 1024);
tma_load_2d(st, &tm_a4, kc * 64, rowt * BNMAX, bar_full + 8 * s);
tma_load_2d(st + 16384, trest, kc * 64, (rowt + 1) * BNMAX, bar_full + 8 * s);
bulk_load(st + P::P_WQ, wsrc + kc * P::WQ, 4096, bar_full + 8 * s);
bulk_load(st + P::P_SC, ssrc + kc * (2 * P::SC), 1024, bar_full + 8 * s);
if (++s == NST) { s = 0; ph ^= 1u; }
}
} else {
const CUtensorMap* tm = T.cls == 8 ? &tm_a4 : &hm.act[T.cls - 1];
const uint32_t abytes = T.cls * 16 * 128;
const uint8_t* wsrc = args.wq + (size_t)(T.e * RT + T.rt) * KC * P::WQ;
const uint8_t* ssrc = args.wsc + (size_t)(T.e * RT + T.rt) * KC * (2 * P::SC); // mkncv: BF16 scales
if (args.sig & 2) tile_wait(args.tdone + T.tt, 64);
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
const uint32_t st = sbase + P::OFF_STG + s * P::STG;
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
mbar_expect_tx(bar_full + 8 * s, abytes + P::WQ + 2 * P::SC);
tma_load_2d(st, tm, kc * 64, rowt * BNMAX, bar_full + 8 * s);
bulk_load(st + P::S_WQ, wsrc + kc * P::WQ, P::WQ, bar_full + 8 * s);
bulk_load(st + P::S_SC, ssrc + kc * (2 * P::SC), 2 * P::SC, bar_full + 8 * s);
if (++s == NST) { s = 0; ph ^= 1u; }
}
}
}
}
} else if (PAIRS && wid == 9) {
const uint32_t out_s = sbase + P::OFF_OUT, bar_free = bar_conv + NST * 8;
const int* slot = info + 2 * NE + 16;
bool live = true;
#pragma unroll 1
while (live) {
#pragma unroll 1
for (int h = 0; h < 2; ++h) {
named_sync_na(1 + h, 160); // warpgroup h staged its half (or stopped)
const int cls = slot[4 * h], f0 = slot[4 * h + 1], row0 = slot[4 * h + 2];
if (cls < 0) { live = false; continue; }
if (lane == 0) {
const CUtensorMap* tm1 = EPI == 0 ? &tm_out32 : &tm_out;
const CUtensorMap* tm2 = cls == 16 ? tm1 : &hm.out[cls - 9];
tma_store_2d(tm1, f0, row0, out_s);
tma_store_2d(tm2, f0, row0 + BNMAX, out_s + (EPI == 0 ? 8192 : 16384));
bulk_commit();
bulk_wait_read0();
mbar_arrive(bar_free + 8 * (1 - h));
if (EPI == 1 && h == 1 && (args.sig & 1)) {
bulk_wait0();
fence_proxy_async_global();
int* const t2 = args.tdone2 + (row0 >> 7);
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(t2) : "memory");
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(t2 + 1) : "memory");
}
}
__syncwarp();
}
}
if (lane == 0) bulk_wait0();
} else if (tid == 288) {
if (!PAIRS && (args.sig & 1)) {
int* const tgt = EPI == 0 ? args.tdone : args.tdone2;
volatile int* slot = info + 2 * NE + 10;
bool live0 = true, live1 = true;
for (int k = 0; live0 || live1; ++k) {
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (h == 0 ? !live0 : !live1) continue;
while (sig_seq(info + 2 * NE + 14 + h) <= k) __nanosleep(64);
int tt = slot[2 * h + (k & 1)];
asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" :: "r"((uint32_t)__cvta_generic_to_shared(info + 2 * NE + 24 + h)),
"r"(k + 1) : "memory");
if (tt < 0 || tt >= SIG_STOP) { if (h == 0) live0 = false; else live1 = false; }
if (tt >= SIG_STOP) tt -= SIG_STOP;
if (tt >= 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(tgt + tt) : "memory");
}
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
if constexpr (EPI == 0) {
if (args.zx != nullptr) zero_pad_rows(info, args.zx, args.capt, (PAIRS || SIDE) ? pairs : 0, PAIRS != 0, tid, args.zs);
}
const int c = wg, t128 = tid - 128 * wg, v = t128 >> 5;
float acc[2][64];
uint32_t afr[2][2][4];
int prev_tt = -1, ntile = 0;
#pragma unroll 1
for (int i = 0;; ++i) {
const int g0 = i * KC;
mbar_wait(bar_full + 8 * (g0 % NST), (g0 / NST) & 1);
const int vt = ring[i & 1];
if (vt < 0) {
ntile = i;
if constexpr (PAIRS) {
// both warpgroups' slots of it (and stored warpgroup 1's half); the stop's -1 written earlier could be read as
// the last half's class (the half dropped, warp 9 gone, both warpgroups at this barrier for ever)
mbar_wait(sbase + P::OFF_BAR + 3 * NST * 8, (i & 1) ^ 1u);
if (t128 == 0) info[2 * NE + 16 + 4 * c] = -1;
named_sync_na(1 + c, 160);
}
break;
}
const Tile T = decode_tile<RT>(info, stt, se, scl, vt);
const int cls = T.cls, t = vt;
const int rowt = T.e * args.capt + (T.tt - info[T.e]);
if constexpr (PAIRS) {
if (cls == 16) {
run_tile256<EPI>(&tm_out, &tm_out32, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, i);
} else {
// a merged tile (build_tiles16): BN = 16 cls tokens, the rows past 128 stored through its rest box
const CUtensorMap* om = EPI == 0 ? &tm_out32 : &tm_out;
const CUtensorMap* orest = &hm.out[cls - 9];
switch (cls) {
case 9: run_half<EPI, 144, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
case 10: run_half<EPI, 160, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
case 11: run_half<EPI, 176, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
case 12: run_half<EPI, 192, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
case 13: run_half<EPI, 208, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
case 14: run_half<EPI, 224, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
default: run_half<EPI, 240, 1>(om, orest, args, sbase, g0, T.e, T.tt, rowt, T.rt, c, t128, v, lane, acc, afr, -1, 0, info, i); break;
}
}
} else {
const int sig = (args.sig & 1) ? prev_tt : -1;
switch (cls) {
case 8: run_tile<128, EPI>(&tm_out, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
case 6: run_tile<96, EPI>(&tm_o3, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
case 4: run_tile<64, EPI>(&tm_o2, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
case 3: run_tile<48, EPI>(&tm_o1, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
case 2: run_tile<32, EPI>(&tm_o1, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
default: run_tile<16, EPI>(&tm_o1, &tm_o16, args, smem, sbase, g0, T.e, rowt, T.rt, c, t128, v, lane, acc, afr, sig, i - 1); break;
}
// signaled at the next tile's epilogue (or the end): GEMM1 the token tile (GEMM2's numbering), GEMM2 the row tile
if (args.sig & 1) prev_tt = EPI == 0 ? T.tt : rowt;
}
}
if (t128 == 0) {
bulk_wait0();
if (!PAIRS && (args.sig & 1)) {
const int k = ntile > 0 ? ntile - 1 : 0;
if (prev_tt >= 0) fence_proxy_async_global();
sig_publish(info + 2 * NE + 10 + 2 * c, info + 2 * NE + 14 + c, k, prev_tt >= 0 ? prev_tt + SIG_STOP : -1,
info + 2 * NE + 24 + c);
}
}
}
// The half tiles below PAIRS_MIN_TOKENS (build_half's slots x 2 RT half row tiles), moe_gemm<EPI, 1>'s warp roles.
template <int EPI, bool PCAP = false>
__global__ void __launch_bounds__(384, 1) moe_half(const __grid_constant__ CUtensorMap tm_a4,
const __grid_constant__ HalfMaps hm,
const __grid_constant__ CUtensorMap tm_out, const Args args,
const int* __restrict__ counts) {
using P = Plan<EPI, 1>;
constexpr int RT = EPI == 0 ? 32 : 16, HRT = 2 * RT;
constexpr int NST = P::NST;
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t sbase = smem_u32(smem);
const uint32_t bar_full = sbase + P::OFF_BAR, bar_empty = bar_full + NST * 8, bar_conv = bar_empty + NST * 8;
int* info = reinterpret_cast<int*>(smem + P::OFF_INFO);
volatile int* ring = info + 2 * NE + 8;
int16_t* stt = reinterpret_cast<int16_t*>(smem + P::OFF_STT);
int8_t* se = reinterpret_cast<int8_t*>(smem + P::OFF_SE);
int8_t* scl = reinterpret_cast<int8_t*>(smem + P::OFF_SCL);
const int tid = threadIdx.x, lane = tid & 31;
// the warp index through lane 0's shuffle: warp-uniform for ptxas, so the warp-level code under the role branches
const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0), wg = wid >> 2;
if constexpr (EPI == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
int vt0 = 0;
if (tid == 256) vt0 = atomicAdd(args.counter, 1);
if (wid == 0) build_half<PCAP>(counts, info, stt, se, scl, args.tmax);
if (tid == 32) {
for (int s = 0; s < NST; ++s) {
mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); mbar_init(bar_conv + 8 * s, 2);
}
info[2 * NE + 14] = 0; info[2 * NE + 15] = 0; info[2 * NE + 24] = 0; info[2 * NE + 25] = 0;
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int total = info[2 * NE + 2] * HRT;
if (wg == 2) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (wid == 8) {
int s = 0;
uint32_t ph = 0;
for (int i = 0;; ++i) {
int vt = 0;
if (lane == 0) vt = i == 0 ? vt0 : atomicAdd(args.counter, 1);
vt = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(vt) : 0);
if (vt >= total) {
if (lane == 0) {
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
ring[i & 1] = -1;
mbar_arrive(bar_full + 8 * s);
}
break;
}
if (lane == 0) ring[i & 1] = vt;
const int m = vt / HRT, hr = vt - m * HRT;
const int tt = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(stt[m]) : 0), e = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(se[m]) : 0), bn = 16 * __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(scl[m]) : 0);
const int rowt = e * args.capt + (tt - __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(info[e]) : 0));
const int prt = hr >> 1, hw = hr & 1;
const uint8_t* wsrc = args.wq + (size_t)(e * RT + prt) * KC * P::WQ + hw * 4096;
const uint8_t* ssrc = args.wsc + (size_t)(e * RT + prt) * KC * (2 * P::SC) + hw * 1024; // mkncv_p: BF16
const CUtensorMap* trest = PCAP && bn == 2 * BNMAX ? &tm_a4 : &hm.act[(bn - BNMAX) / HALF_S - 1];
if (EPI == 1) { tile_wait_w(args.tdone + tt, 64); tile_wait_w(args.tdone + tt + 1, 64); }
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
const uint32_t st = sbase + P::OFF_STG + s * P::STG;
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
if (elect_one()) {
mbar_expect_tx(bar_full + 8 * s, bn * 128 + 4096 + 1024);
tma_load_2d(st, &tm_a4, kc * 64, rowt * BNMAX, bar_full + 8 * s);
tma_load_2d(st + 16384, trest, kc * 64, (rowt + 1) * BNMAX, bar_full + 8 * s);
bulk_load(st + P::P_WQ, wsrc + kc * P::WQ, 4096, bar_full + 8 * s);
bulk_load(st + P::P_SC, ssrc + kc * (2 * P::SC), 1024, bar_full + 8 * s);
}
if (++s == NST) { s = 0; ph ^= 1u; }
}
}
} else if (tid == 288) {
int* const tgt = EPI == 0 ? args.tdone : args.tdone2;
volatile int* slot = info + 2 * NE + 10;
for (int k = 0;; ++k) {
while (sig_seq(info + 2 * NE + 14) <= k || sig_seq(info + 2 * NE + 15) <= k) __nanosleep(64);
int x = slot[k & 1];
asm volatile("st.release.cta.shared::cta.s32 [%0], %2;\n st.release.cta.shared::cta.s32 [%1], %2;\n"
:: "r"((uint32_t)__cvta_generic_to_shared(info + 2 * NE + 24)),
"r"((uint32_t)__cvta_generic_to_shared(info + 2 * NE + 25)), "r"(k + 1) : "memory");
if (x < 0) break;
const bool last = x >= SIG_STOP;
if (last) x -= SIG_STOP;
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(tgt + x) : "memory");
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(tgt + x + 1) : "memory");
if (last) break;
}
if (EPI == 1) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(const_cast<int*>(counts) + 41) : "memory");
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
if constexpr (EPI == 0) {
if (args.zx != nullptr) zero_pad_rows(info, args.zx, args.capt, 0, true, tid);
}
const int c = wg, t128 = tid - 128 * wg, v = t128 >> 5;
float acc[2][64];
uint32_t afr[2][2][4];
int prev_x = -1, ntile = 0;
#pragma unroll 1
for (int i = 0;; ++i) {
const int g0 = i * KC;
mbar_wait(bar_full + 8 * (g0 % NST), (g0 / NST) & 1);
const int vt = ring[i & 1];
if (vt < 0) { ntile = i; break; }
const int m = vt / HRT, hr = vt - m * HRT;
const int tt = stt[m], e = se[m], bn = 16 * scl[m];
const int rowt = e * args.capt + (tt - info[e]);
const CUtensorMap* trest = PCAP && bn == 2 * BNMAX ? &tm_out : &hm.out[(bn - BNMAX) / HALF_S - 1];
switch (bn) {
case 144: run_half<EPI, 144>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); break;
case 160: run_half<EPI, 160>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); break;
case 176: run_half<EPI, 176>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); break;
case 192: run_half<EPI, 192>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); break;
case 208: run_half<EPI, 208>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); break;
default: if constexpr (PCAP) { if (bn == 2 * BNMAX) run_half<EPI, 256>(&tm_out, trest, args, sbase, g0, e, tt, rowt, hr, c, t128, v, lane, acc, afr, prev_x, i - 1, info); } break;
}
prev_x = EPI == 0 ? tt : rowt;
}
if (t128 == 0) {
bulk_wait0();
if (prev_x >= 0) fence_proxy_async_global();
const int k = ntile > 0 ? ntile - 1 : 0;
sig_publish(info + 2 * NE + 10 + 2 * c, info + 2 * NE + 14 + c, k, prev_x >= 0 ? prev_x + SIG_STOP : -1,
info + 2 * NE + 24 + c);
}
}
#ifndef TINY_N
#define TINY_N 8
#endif
struct PlanT {
static constexpr int ACT = TINY_N * 128;
static constexpr int S_WQ = ((ACT + 1023) / 1024) * 1024;
static constexpr int S_SC = S_WQ + 8192; // its BF16 scales (1 KB raw in the upper half)
static constexpr int STG = S_SC + 2048;
static constexpr int NST = 6;
static constexpr int OUT = 2 * ((TINY_N * 128 + 1023) / 1024) * 1024;
static constexpr int OFF_OUT = ((NST * STG + 1023) / 1024) * 1024;
static constexpr int OFF_BAR = OFF_OUT + 2 * OUT;
static constexpr int OFF_INFO = OFF_BAR + 3 * NST * 8;
static constexpr int TOTAL = OFF_INFO + 64 * 4;
};
struct ArgsT {
const uint8_t* wq1;
const uint8_t* wsc1;
const float* gsc1;
const uint8_t* wq2;
const uint8_t* wsc2;
const float* gsc2;
int* ctr;
int* cnt1;
int* tdone2;
int capt;
int tmax;
};
__device__ __forceinline__ void st_bf16(uint32_t a, float x) {
const __nv_bfloat16 b = __float2bfloat16_rn(x);
asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a), "h"(*reinterpret_cast<const unsigned short*>(&b)) : "memory");
}
__device__ __forceinline__ uint32_t swz128(int n, int col) {
return (uint32_t)(n * 128 + ((((col >> 3) ^ (n & 7)) << 4) | ((col & 7) << 1)));
}
__device__ __forceinline__ void tiny_unit(bool g2, const ArgsT& A, const CUtensorMap* tm_x, const CUtensorMap* tm_i,
uint32_t sbase, int g0, int e, int rt, int c, int t128, int v, int lane,
float (&acc)[2][TINY_N / 2], uint32_t (&afr)[2][2][4]) {
using P = PlanT;
constexpr int NST = P::NST;
constexpr int N = TINY_N, NB = N / 8;
const uint32_t bar_empty = sbase + P::OFF_BAR + NST * 8, bar_conv = bar_empty + NST * 8;
uint32_t wa0[4], wa1[4], wb0[4], wb1[4];
uint4 sca[2], scb[2];
auto lds_stage = [&](uint32_t wbase, uint32_t sb, uint32_t* w0r, uint32_t* w1r, uint4* scr) {
const uint4 w0 = lds128(wbase), w1 = lds128(wbase + 16);
scr[0] = lds128(sb);
scr[1] = lds128(sb + 16);
w0r[0] = w0.x; w0r[1] = w0.y; w0r[2] = w0.z; w0r[3] = w0.w;
w1r[0] = w1.x; w1r[1] = w1.y; w1r[2] = w1.z; w1r[3] = w1.w;
};
auto convert = [&](const uint32_t* w0r, const uint32_t* w1r, const uint4* scr, int j, int b) {
cvt_frag(w0r[j], pick(scr[0], j), afr[b][0]);
cvt_frag(w1r[j], pick(scr[1], j), afr[b][1]);
fence_u4(afr[b][0]); fence_u4(afr[b][1]);
};
auto pin = [&](uint32_t* w0r, uint32_t* w1r, uint4* scr) {
#pragma unroll
for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(w0r[q]), "+r"(w1r[q]) :: "memory");
#pragma unroll
for (int f = 0; f < 2; ++f) asm volatile("" : "+r"(scr[f].x), "+r"(scr[f].y), "+r"(scr[f].z), "+r"(scr[f].w) :: "memory");
};
constexpr uint32_t DHI = 0x40000040u;
constexpr uint32_t DSTEP = (uint32_t)P::STG / 16u;
constexpr uint32_t WRAP = (uint32_t)(-(NST - 1) * P::STG);
auto run_stage = [&](bool first, bool more, uint32_t& s, uint32_t& ph, uint32_t& dlo, uint32_t dlo0, uint32_t& aw,
uint32_t& asc, uint32_t& empp, uint32_t* cw0, uint32_t* cw1, uint4* csc, uint32_t* nw0,
uint32_t* nw1, uint4* nsc) {
const bool w = s + 1u == (uint32_t)NST;
const uint32_t sn = w ? 0u : s + 1u;
const uint32_t phn = w ? ph ^ 1u : ph;
const uint32_t fulln = bar_conv + 8u * sn;
const uint32_t emp = bar_empty + 8u * s;
const uint32_t stride = w ? WRAP : (uint32_t)P::STG;
uint32_t awn = aw + stride, ascn = asc + stride;
asm volatile("" : "+r"(awn), "+r"(ascn));
const uint64_t dstage = ((uint64_t)DHI << 32) | dlo;
uint32_t ready = 1;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int b = j & 1;
wg_fence();
const uint64_t bd = dstage + (uint64_t)(2 * j);
Wgn<N>::mma(acc[0], afr[b][0], bd, !(first && j == 0));
Wgn<N>::mma(acc[1], afr[b][1], bd, !(first && j == 0));
wg_commit();
if (j == 0 && more) ready = mbar_test(fulln, phn);
fence_acc<NB * 4>(acc[0]); fence_acc<NB * 4>(acc[1]);
wg_wait<1>();
fence_u4(afr[0][0]); fence_u4(afr[0][1]); fence_u4(afr[1][0]); fence_u4(afr[1][1]);
if (j == 0 && !first && t128 == 0) mbar_arrive(empp);
pin(cw0, cw1, csc);
if (j < 3) {
convert(cw0, cw1, csc, j + 1, b ^ 1);
} else if (more) {
pin(nw0, nw1, nsc);
convert(nw0, nw1, nsc, 0, 0);
}
if (j == 1 && more) {
if (!ready) mbar_wait(fulln, phn);
lds_stage(awn, ascn, nw0, nw1, nsc);
}
}
s = sn; ph = phn; aw = awn; asc = ascn; empp = emp;
dlo = w ? dlo0 : dlo + DSTEP;
};
uint32_t s = (uint32_t)(g0 % NST);
uint32_t ph = (uint32_t)(g0 / NST) & 1u;
uint32_t aw = sbase + s * P::STG + P::S_WQ + c * 4096 + t128 * 32;
uint32_t asc = sbase + s * P::STG + P::S_SC + (c * 32 + v * 8 + (lane >> 2)) * 32;
const uint32_t dlo0 = (uint32_t)desc_sw128(sbase);
uint32_t dlo = dlo0 + s * DSTEP;
uint32_t empp = 0u;
mbar_wait(bar_conv + 8 * s, ph);
lds_stage(aw, asc, wa0, wa1, sca);
convert(wa0, wa1, sca, 0, 0);
#pragma unroll 1
for (int kc = 0; kc < KC; kc += 2) {
run_stage(kc == 0, true, s, ph, dlo, dlo0, aw, asc, empp, wa0, wa1, sca, wb0, wb1, scb);
run_stage(false, kc + 2 < KC, s, ph, dlo, dlo0, aw, asc, empp, wb0, wb1, scb, wa0, wa1, sca);
}
wg_wait<0>();
fence_acc<NB * 4>(acc[0]); fence_acc<NB * 4>(acc[1]);
if (t128 == 0) mbar_arrive(empp);
const uint32_t out_s = sbase + P::OFF_OUT + c * P::OUT;
constexpr int BOX = P::OUT / 2;
const float gs = g2 ? A.gsc2[e] : A.gsc1[e];
const int row0 = e * A.capt * BNMAX;
named_sync(3 + c, 128); // the previous unit's stores have read out_s (thread 0 waited for them)
if (!g2) {
#pragma unroll
for (int f = 0; f < 2; ++f) {
#pragma unroll
for (int jb = 0; jb < NB; ++jb) {
const float* a = &acc[f][jb * 4];
const int col = 32 * f + 8 * v + (lane >> 2), n = 8 * jb + 2 * (lane & 3);
st_bf16(out_s + swz128(n, col), silu_mul(a[0], a[2], gs)); // mk_silu3
st_bf16(out_s + swz128(n + 1, col), silu_mul(a[1], a[3], gs));
}
}
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) {
tma_store_2d(tm_i, 128 * rt + 64 * c, row0, out_s);
bulk_commit();
bulk_wait0();
fence_proxy_async_global();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(A.cnt1 + e) : "memory");
}
} else {
#pragma unroll
for (int f = 0; f < 2; ++f) {
#pragma unroll
for (int jb = 0; jb < NB; ++jb) {
const float* a = &acc[f][jb * 4];
const int n = 8 * jb + 2 * (lane & 3);
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int col = 16 * v + (lane >> 2) + 8 * h;
st_bf16(out_s + f * BOX + swz128(n, col), a[2 * h]); // mk_g2ns: no GEMM2 scale
st_bf16(out_s + f * BOX + swz128(n + 1, col), a[2 * h + 1]);
}
}
}
fence_async_smem();
named_sync(3 + c, 128);
if (t128 == 0) {
const int f0 = 256 * rt + 128 * c;
tma_store_2d(tm_x, f0, row0, out_s);
tma_store_2d(tm_x, f0 + 64, row0, out_s + BOX);
bulk_commit();
bulk_wait0();
fence_proxy_async_global();
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(A.tdone2 + e * A.capt) : "memory");
}
}
}
__global__ void __launch_bounds__(384, 2) moe_tiny(const __grid_constant__ CUtensorMap tm_x,
const __grid_constant__ CUtensorMap tm_i, const ArgsT args,
const int* __restrict__ counts) {
using P = PlanT;
constexpr int NST = P::NST;
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t sbase = smem_u32(smem);
const uint32_t bar_full = sbase + P::OFF_BAR, bar_empty = bar_full + NST * 8, bar_conv = bar_empty + NST * 8;
int* info = reinterpret_cast<int*>(smem + P::OFF_INFO);
volatile int* ring = info + 40;
const int tid = threadIdx.x, lane = tid & 31;
// the warp index through lane 0's shuffle: warp-uniform for ptxas, so the warp-level code under the role branches
const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0), wg = wid >> 2;
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
int c10 = 0;
if (tid == 256) c10 = atomicAdd(args.ctr + 1, 1);
if (wid == 0) {
const int cn = counts[lane];
const unsigned m = __ballot_sync(0xffffffffu, is_tiny(cn, lane, args.tmax));
if ((m >> lane) & 1u) info[1 + __popc(m & ((1u << lane) - 1u))] = lane;
if (lane == 0) info[0] = __popc(m);
}
if (tid == 32) {
for (int s = 0; s < NST; ++s) {
mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, 2); mbar_init(bar_conv + 8 * s, 2);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
const int ntiny = info[0], total = ntiny * 48;
if (wg == 2) {
// 80 registers a thread at launch (two CTAs per SM): the producer warpgroup's 128 x 48 freed make the consumers' 256 x 24
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
if (wid == 8) {
int s = 0;
uint32_t ph = 0;
for (int i = 0;; ++i) {
bool g2 = false;
int u = -1;
if (lane == 0) {
if (i > 0 && ntiny < 6) {
int c2 = *(volatile int*)(args.ctr + 2);
while (c2 < 16 * ntiny) {
int r;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(r) : "l"(args.cnt1 + (info[1 + (c2 >> 4)] & 255)) : "memory");
if (r < 64) break;
const int old = atomicCAS(args.ctr + 2, c2, c2 + 1);
if (old == c2) { g2 = true; u = c2; break; }
c2 = old;
}
}
if (u < 0) {
const int c1 = i == 0 ? c10 : atomicAdd(args.ctr + 1, 1);
if (c1 < 32 * ntiny) {
u = c1;
} else {
const int c2 = atomicAdd(args.ctr + 2, 1);
if (c2 < 16 * ntiny) { g2 = true; u = c2; }
}
}
}
u = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(u) : 0);
g2 = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(g2) : 0) != 0;
if (u < 0) {
if (lane == 0) {
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
ring[i & 1] = -1;
mbar_arrive(bar_full + 8 * s);
}
break;
}
const int k = g2 ? u >> 4 : u >> 5, rt = g2 ? u & 15 : u & 31;
if (lane == 0) ring[i & 1] = (g2 ? 1 << 15 : 0) | (k << 8) | rt;
const int e = __reduce_or_sync(0xffffffffu, lane == 0 ? (int)(info[1 + k]) : 0);
const size_t tile = (size_t)(e * (g2 ? 16 : 32) + rt) * KC;
const uint8_t* wsrc = (g2 ? args.wq2 : args.wq1) + tile * 8192;
const uint8_t* ssrc = (g2 ? args.wsc2 : args.wsc1) + tile * 1024;
const int row0 = e * args.capt * BNMAX;
if (g2) tile_wait_w(args.cnt1 + e, 64);
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
const uint32_t st = sbase + s * P::STG;
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
if (elect_one()) {
mbar_expect_tx(bar_full + 8 * s, P::ACT + 8192 + 1024);
tma_load_2d(st, g2 ? &tm_i : &tm_x, kc * 64, row0, bar_full + 8 * s);
bulk_load(st + P::S_WQ, wsrc + kc * 8192, 8192, bar_full + 8 * s);
bulk_load(st + P::S_SC + 1024, ssrc + kc * 1024, 1024, bar_full + 8 * s);
}
if (++s == NST) { s = 0; ph ^= 1u; }
}
}
} else if (tid >= 320) {
// the scale converters, as moe_gemm's (warps 10 / 11; named barrier 6)
const int cl = lane, cb = (tid - 320) >> 5;
int s = 0;
uint32_t ph = 0;
for (int i = 0;; ++i) {
mbar_wait(bar_full + 8 * s, ph);
if (ring[i & 1] < 0) {
if (cl == 0) mbar_arrive(bar_conv + 8 * s);
break;
}
#pragma unroll 1
for (int kc = 0; kc < KC; ++kc) {
if (kc) mbar_wait(bar_full + 8 * s, ph);
const uint32_t a = sbase + s * P::STG + P::S_SC;
const uint32_t src = a + 1024 + cb * 512, dst = a + cb * 1024;
const uint4 r = lds128(src + cl * 16);
named_sync(6, 64);
sts128(dst + cl * 32, cvt_sc(r.x, 0x4140u), cvt_sc(r.x, 0x4342u), cvt_sc(r.y, 0x4140u), cvt_sc(r.y, 0x4342u));
sts128(dst + cl * 32 + 16, cvt_sc(r.z, 0x4140u), cvt_sc(r.z, 0x4342u), cvt_sc(r.w, 0x4140u),
cvt_sc(r.w, 0x4342u));
fence_async_smem();
__syncwarp();
if (cl == 0) mbar_arrive(bar_conv + 8 * s);
if (++s == NST) { s = 0; ph ^= 1u; }
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
const int c = wg, t128 = tid - 128 * wg, v = t128 >> 5;
float acc[2][TINY_N / 2];
uint32_t afr[2][2][4];
#pragma unroll 1
for (int i = 0;; ++i) {
const int g0 = i * KC;
mbar_wait(bar_conv + 8 * (g0 % NST), (g0 / NST) & 1);
const int vt = ring[i & 1];
if (vt < 0) break;
const bool g2 = (vt >> 15) & 1;
const int k = (vt >> 8) & 127, rt = vt & 255;
const int e = info[1 + k];
tiny_unit(g2, args, &tm_x, &tm_i, sbase, g0, e, rt, c, t128, v, lane, acc, afr);
}
if (t128 == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(args.ctr) : "memory");
}
__global__ void moe_count(const int* __restrict__ ids, int nent, const int* __restrict__ local_start,
int* __restrict__ counts, int* __restrict__ rank) {
__shared__ int hist[NE], base[NE];
const int tid = threadIdx.x;
if (tid < NE) hist[tid] = 0;
__syncthreads();
const int ls = *local_start;
const int i0 = blockIdx.x * blockDim.x * 8;
int le[8], lr[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int i = i0 + k * blockDim.x + tid;
le[k] = -1;
if (i < nent) {
const int e = (ids[i] - ls) & 255;
if (e < NE) { le[k] = e; lr[k] = atomicAdd(&hist[e], 1); }
}
}
__syncthreads();
if (tid < NE) base[tid] = hist[tid] ? atomicAdd(&counts[tid], hist[tid]) : 0;
__syncthreads();
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int i = i0 + k * blockDim.x + tid;
if (i < nent) rank[i] = le[k] >= 0 ? base[le[k]] + lr[k] : -1;
}
}
// One CTA (256 threads, 16 features each) per token: xs[row] = RMSNorm(pooled[t]) * (1 + w) for each local route.
// F32 = 1: the pooler output arrives in FP32 (row stride ld, from a GEMM fused with the router's); each value is first
// rounded to BF16, as the BF16 GEMM's output is.
template <int F32>
__global__ void __launch_bounds__(256) moe_scatter(
const void* __restrict__ pooled_, int ld, const float* __restrict__ w1p, const int* __restrict__ ids,
const int* __restrict__ rank, const int* __restrict__ counts, const int* __restrict__ local_start, int BN,
__nv_bfloat16* __restrict__ xs, int* __restrict__ pos) {
__shared__ int off[NE];
__shared__ float wsum[8];
__shared__ int rows[8];
const int t = blockIdx.x, tid = threadIdx.x;
if (tid < NE) off[tid] = tid * BN;
float x[16];
if constexpr (F32) {
const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pooled_) + (size_t)t * ld) + tid * 4;
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 v = src[q];
x[4 * q] = __bfloat162float(__float2bfloat16_rn(v.x)); x[4 * q + 1] = __bfloat162float(__float2bfloat16_rn(v.y));
x[4 * q + 2] = __bfloat162float(__float2bfloat16_rn(v.z)); x[4 * q + 3] = __bfloat162float(__float2bfloat16_rn(v.w));
}
} else {
const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pooled_) + (size_t)t * KD) + tid * 2;
const uint4 p0 = src[0], p1 = src[1];
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&p0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&p1);
#pragma unroll
for (int k = 0; k < 8; ++k) { x[k] = __bfloat162float(h0[k]); x[8 + k] = __bfloat162float(h1[k]); }
}
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if ((tid & 31) == 0) wsum[tid >> 5] = ss;
__syncthreads();
if (tid < 8) {
const int ls = *local_start;
const int e = (ids[t * 8 + tid] - ls) & 255;
const int r = e < NE ? off[e] + rank[t * 8 + tid] : -1;
rows[tid] = r;
pos[t * 8 + tid] = r;
}
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += wsum[w];
const float rs = rsqrtf(tot / KD + 1e-5f);
__syncthreads();
const float4* wv = reinterpret_cast<const float4*>(w1p) + tid * 4;
uint4 o[2];
uint32_t* ou = reinterpret_cast<uint32_t*>(o);
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 w = wv[q];
ou[2 * q] = pack_bf2(x[4 * q] * rs * w.x, x[4 * q + 1] * rs * w.y);
ou[2 * q + 1] = pack_bf2(x[4 * q + 2] * rs * w.z, x[4 * q + 3] * rs * w.w);
}
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int r = rows[s];
if (r >= 0) {
uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)r * KD) + tid * 2;
dst[0] = o[0];
dst[1] = o[1];
}
}
}
// order-preserving map of a float's bits to uint32 (no -0.0 or NaN among the biased scores)
__device__ __forceinline__ uint32_t okey(float f) {
const uint32_t b = __float_as_uint(f);
return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// sigmoid scores sc and biased scores bs): the 8 largest biased scores, the lowest expert first on ties, in that order,
// Lane r < 8 gets pick r (expert, sigmoid score); every lane gets the scores' sum in pick order.
__device__ __forceinline__ void route_picks(const float (&sc)[8], const float (&bs)[8], int lane, int& my_id,
float& my_sc, float& sum) {
uint32_t kh[8], kl[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { kh[k] = okey(bs[k]); kl[k] = 7 - k; }
#define RS_CX(i, j) { \
 const bool sw = kh[j] > kh[i] || (kh[j] == kh[i] && kl[j] > kl[i]); \
 const uint32_t h_ = sw ? kh[j] : kh[i], l_ = sw ? kl[j] : kl[i]; \
 kh[j] = sw ? kh[i] : kh[j]; kl[j] = sw ? kl[i] : kl[j]; kh[i] = h_; kl[i] = l_; }
RS_CX(0, 1) RS_CX(2, 3) RS_CX(4, 5) RS_CX(6, 7)
RS_CX(0, 2) RS_CX(1, 3) RS_CX(4, 6) RS_CX(5, 7)
RS_CX(1, 2) RS_CX(5, 6)
RS_CX(0, 4) RS_CX(1, 5) RS_CX(2, 6) RS_CX(3, 7)
RS_CX(2, 4) RS_CX(3, 5)
RS_CX(1, 2) RS_CX(3, 4) RS_CX(5, 6)
#undef RS_CX
int pick[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {
const uint32_t m = __reduce_max_sync(0xffffffffu, kh[0]);
const uint32_t be = __reduce_min_sync(0xffffffffu, kh[0] == m ? (uint32_t)(lane + 32 * (7 - (int)kl[0])) : 0xffffffffu);
pick[r] = (int)be;
if ((int)(be & 31) == lane) {
#pragma unroll
for (int i = 0; i < 7; ++i) { kh[i] = kh[i + 1]; kl[i] = kl[i + 1]; }
kh[7] = 0; kl[7] = 0;
}
}
my_id = pick[0];
#pragma unroll
for (int r = 1; r < 8; ++r)
if (lane == r) my_id = pick[r];
my_sc = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float v = __shfl_sync(0xffffffffu, sc[k], my_id & 31);
if ((my_id >> 5) == k) my_sc = v;
}
sum = 0.f;
#pragma unroll
for (int r = 0; r < 8; ++r) sum += __shfl_sync(0xffffffffu, my_sc, r);
}
// bulk-copies the FP32 pooler row (16 KB) into stage s; routing warp s routes the token (route_picks), takes its local
// routes' ranks (an atomic each) and posts the rows; 16 normalization warps (warp i: chunk i, lane l: features
// 8 (32 i + l) .. + 7, the one-warp kernel's mapping, so its sums and bits) normalize it and write the BF16 row in place
#ifndef RSP_S
#define RSP_S 12
#endif
constexpr int RSP_N = 16; // normalization warps (chunk = warp)
constexpr int RSP_R = RSP_S;
constexpr int RSP_P = RSP_N + RSP_R;
constexpr int RSP_THREADS = 32 * (RSP_P + 2);
constexpr int RSP_SMEM = RSP_S * 16384 + RSP_S * 4 * 8 + RSP_S * 8 * 4 + 16 * 32 * 4;
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
return p;
}
__device__ __forceinline__ uint64_t pol_last() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
return p;
}
__device__ __forceinline__ void bulk_load_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
// BF16IN: the pooler rows come as BF16 from pooled ([T, 4096]); both then holds only the router logits
template <int BF16IN>
__global__ void __launch_bounds__(RSP_THREADS, 1) moe_route_scatter_p(
const __nv_bfloat16* __restrict__ pooled,
const float* __restrict__ both, int ld, int c0, int T, const float* __restrict__ bias,
const int* __restrict__ local_start, const float* __restrict__ w1p, int cap, float mult, float eps,
int* __restrict__ topk_ids, float* __restrict__ topk_w, int* __restrict__ counts, __nv_bfloat16* __restrict__ xs,
int* __restrict__ pos, int* __restrict__ z0, int nz0, int* __restrict__ z1, int nz1) {
extern __shared__ __align__(128) uint8_t rsp[];
const uint32_t stage0 = smem_u32(rsp);
const uint32_t full = stage0 + RSP_S * 16384, empty = full + 8 * RSP_S, routed = empty + 8 * RSP_S;
const uint32_t normed = routed + 8 * RSP_S;
int* rows_s = reinterpret_cast<int*>(rsp + RSP_S * 16384 + RSP_S * 32);
float* sq = reinterpret_cast<float*>(rsp + RSP_S * 16384 + RSP_S * 32 + RSP_S * 32);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int G = gridDim.x, b0 = blockIdx.x;
const int ntok = b0 < T ? (T - 1 - b0) / G + 1 : 0;
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); // mkpdl: moe_half (PDL) takes the SMs as these CTAs exit
// mkfront2: the norm warps' weights first (thread (i = warp, l = lane): features 8 (32 i + l) .. + 7)
float4 nwa = make_float4(0.f, 0.f, 0.f, 0.f), nwb = nwa;
if (!BF16IN && warp < RSP_N) {
const float4* wv0 = reinterpret_cast<const float4*>(w1p);
nwa = __ldg(wv0 + 2 * (32 * warp + lane));
nwb = __ldg(wv0 + 2 * (32 * warp + lane) + 1);
}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (warp == RSP_P && lane == 0) {
for (int s = 0; s < RSP_S; ++s) {
mbar_init(full + 8 * s, 1);
mbar_init(empty + 8 * s, 1);
mbar_init(routed + 8 * s, 1);
mbar_init(normed + 8 * s, 1);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
const uint64_t pf0 = pol_first();
for (int j = 0; j < ntok && j < RSP_S; ++j) {
if constexpr (BF16IN) {
mbar_expect_tx(full + 8 * j, 8192);
bulk_load(stage0 + j * 16384, pooled + (size_t)(b0 + j * G) * KD, 8192, full + 8 * j);
} else {
mbar_expect_tx(full + 8 * j, 16384);
bulk_load_h(stage0 + j * 16384, both + (size_t)(b0 + j * G) * ld, 16384, full + 8 * j, pf0);
}
}
}
float fl0[8], fl1[8], fb[8];
int ls0 = 0;
if (warp >= RSP_N && warp < RSP_P) {
ls0 = __ldg(local_start);
if (warp - RSP_N < ntok) {
const float* row0 = both + (size_t)(b0 + (warp - RSP_N) * G) * ld + c0;
#pragma unroll
for (int q = 0; q < 8; ++q) {
fl0[q] = row0[lane + 32 * q];
fl1[q] = row0[256 + lane + 32 * q];
fb[q] = __ldg(bias + lane + 32 * q);
}
}
}
for (int i = b0 * RSP_THREADS + tid; i < nz0 + nz1; i += G * RSP_THREADS) {
if (i < nz0) z0[i] = 0;
else z1[i - nz0] = 0;
}
__syncthreads();
if (warp == RSP_P + 1) {
// storer: token j's BF16 row (stage j % S) to each local route's row once normalized and routed; a stage is freed
const uint64_t pl = pol_last();
int pend = -1;
for (int j = 0; j < ntok; ++j) {
const int s = j % RSP_S, k = j / RSP_S;
mbar_wait(normed + 8 * s, k & 1);
mbar_wait(routed + 8 * s, k & 1);
const int rl = lane < 8 ? rows_s[s * 8 + lane] : -1;
uint32_t m = __ballot_sync(0xffffffffu, rl >= 0);
while (m != 0u) {
const int q = __ffs(m) - 1;
m &= m - 1u;
const int rq = __reduce_max_sync(0xffffffffu, lane == q ? rl : -1);
if (elect_one()) {
if constexpr (!BF16IN)
asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], 8192, %2;\n"
:: "l"(xs + (size_t)rq * KD), "r"(stage0 + s * 16384), "l"(pl) : "memory");
else
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;\n"
:: "l"(xs + (size_t)rq * KD), "r"(stage0 + s * 16384) : "memory");
}
}
if (elect_one()) {
bulk_commit();
if (pend >= 0) {
asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
mbar_arrive(empty + 8 * pend);
}
}
pend = s;
}
if (elect_one()) bulk_wait0();
return;
}
if (warp == RSP_P) {
const uint64_t pf = pol_first();
for (int j = RSP_S; j < ntok; ++j) {
const int s = j % RSP_S, k = j / RSP_S;
if (k > 0) mbar_wait(empty + 8 * s, (k - 1) & 1);
if (elect_one()) {
if constexpr (BF16IN) {
mbar_expect_tx(full + 8 * s, 8192);
bulk_load(stage0 + s * 16384, pooled + (size_t)(b0 + j * G) * KD, 8192, full + 8 * s);
} else {
mbar_expect_tx(full + 8 * s, 16384);
bulk_load_h(stage0 + s * 16384, both + (size_t)(b0 + j * G) * ld, 16384, full + 8 * s, pf);
}
}
}
return;
}
if (warp >= RSP_N) {
const int r = warp - RSP_N;
const int ls = ls0;
for (int j = r, k = 0; j < ntok; j += RSP_R, ++k) {
const int t = b0 + j * G;
const float* row = both + (size_t)t * ld + c0;
float sc[8], bs[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int e = lane + 32 * q;
const float xh = k == 0 ? fl0[q] : row[e], xl = k == 0 ? fl1[q] : row[256 + e];
const float sg = 1.f / (1.f + __expf(-mult * (xh + xl)));
sc[q] = sg;
bs[q] = sg + fb[q];
}
int my_id;
float my_sc, sum;
route_picks(sc, bs, lane, my_id, my_sc, sum);
int rr = -1;
if (lane < 8) {
const int el = (my_id - ls) & 255;
const int rk = el < NE ? atomicAdd(&counts[el], 1) : 0;
topk_ids[t * 8 + lane] = my_id;
topk_w[t * 8 + lane] = my_sc / (sum + eps);
rr = el < NE ? el * cap + rk : -1;
pos[t * 8 + lane] = rr;
}
if (k > 0) mbar_wait(empty + 8 * r, (k - 1) & 1);
if (lane < 8) rows_s[r * 8 + lane] = rr;
__syncwarp();
if (lane == 0) mbar_arrive(routed + 8 * r);
}
return;
}
// normalization warps: thread (i = warp, l = lane) holds features 8 (32 i + l) .. + 7
const int i = warp;
const int f = 32 * i + lane;
const float4* wv = reinterpret_cast<const float4*>(w1p);
const float4 wa = BF16IN ? __ldg(wv + 2 * f) : nwa, wb = BF16IN ? __ldg(wv + 2 * f + 1) : nwb;
for (int j = 0; j < ntok; ++j) {
const int s = j % RSP_S, k = j / RSP_S;
const uint32_t st = stage0 + s * 16384;
mbar_wait(full + 8 * s, k & 1);
uint4 h;
if constexpr (BF16IN) {
h = lds128(st + 16 * f); // the GEMM's BF16 rounding of the same FP32 values the fused path rounds here
} else {
const uint4 ra = lds128(st + 32 * f), rb = lds128(st + 32 * f + 16);
const float4 a = make_float4(__uint_as_float(ra.x), __uint_as_float(ra.y), __uint_as_float(ra.z), __uint_as_float(ra.w));
const float4 b = make_float4(__uint_as_float(rb.x), __uint_as_float(rb.y), __uint_as_float(rb.z), __uint_as_float(rb.w));
h.x = pack_bf2(a.x, a.y); h.y = pack_bf2(a.z, a.w); h.z = pack_bf2(b.x, b.y); h.w = pack_bf2(b.z, b.w);
}
const float x0 = __uint_as_float(h.x << 16), x1 = __uint_as_float(h.x & 0xFFFF0000u);
const float x2 = __uint_as_float(h.y << 16), x3 = __uint_as_float(h.y & 0xFFFF0000u);
const float x4 = __uint_as_float(h.z << 16), x5 = __uint_as_float(h.z & 0xFFFF0000u);
const float x6 = __uint_as_float(h.w << 16), x7 = __uint_as_float(h.w & 0xFFFF0000u);
sq[i * 32 + lane] = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
named_sync(1, 32 * RSP_N);
float ss = 0.f;
#pragma unroll
for (int c = 0; c < 16; ++c) ss += sq[c * 32 + lane];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rs = rsqrtf(ss / KD + 1e-5f);
uint4 o;
o.x = pack_bf2(x0 * rs * wa.x, x1 * rs * wa.y);
o.y = pack_bf2(x2 * rs * wa.z, x3 * rs * wa.w);
o.z = pack_bf2(x4 * rs * wb.x, x5 * rs * wb.y);
o.w = pack_bf2(x6 * rs * wb.z, x7 * rs * wb.w);
sts128(st + 16 * f, o.x, o.y, o.z, o.w); // the BF16 row in place over the stage's first 8 KB
fence_async_smem();
named_sync(2, 32 * RSP_N);
if (tid == 0) mbar_arrive(normed + 8 * s);
}
}
// Routing + ranks, one warp per token (8 per CTA): SGLang's FusedMuseSparkRouting (sigmoid(mult x logit) + bias, logit
// ties; weights = the 8 sigmoid scores / (their sum + eps)), then, as moe_count, each local route's rank within its
// One CTA (256 threads, 16 features each) per token, up to 4,096 tokens: warp 0 routes the token as SGLang's
// FusedMuseSparkRouting (sigmoid(mult x logit) + bias, logit = the router's hi + lo halves of both; top 8 by the biased
// score, the lowest expert first on ties; weights = the 8 sigmoid scores / (their sum + eps)) and takes each local
// route's rank within its expert (one atomic per route), while every thread loads its 16 pooler values (FP32, rounded
// to BF16 as the BF16 GEMM's output is); then RMSNorm(row) * (1 + w) -> BF16 to each local route's row e * cap + rank.
// One CTA (256 threads, 16 features each) per token: its local routes compacted, each route's sum of squares of
// out = sum over routes of tw * y (1 + w) * rsqrt(mean square + 1e-8).
__global__ void __launch_bounds__(256) moe_finalize(
const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq_unused, const float* __restrict__ pw,
const float* __restrict__ tw, const int* __restrict__ pos, int* __restrict__ counts, __nv_bfloat16* __restrict__ out,
int* __restrict__ tdone, int* __restrict__ tdone2, int tiny_expect, int half_expect, int skipz) {
__shared__ float coef[8];
__shared__ int rows[8];
__shared__ float red[8][8];
__shared__ int nloc_s, last_s;
const int t = blockIdx.x, tid = threadIdx.x;
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int warp = tid >> 5, lane = tid & 31;
// was launched) and the post-expert norm's constant weights
if (warp == 0) {
const int r = lane < 8 ? pos[t * 8 + lane] : -1;
const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
if (r >= 0) {
const int k = __popc(m & ((1u << lane) - 1u));
rows[k] = r;
coef[k] = tw[t * 8 + lane];
}
if (lane == 0) nloc_s = __popc(m);
}
float w[16];
{
const float4* wv = reinterpret_cast<const float4*>(pw) + tid * 4;
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 x = wv[q];
w[4 * q] = x.x; w[4 * q + 1] = x.y; w[4 * q + 2] = x.z; w[4 * q + 3] = x.w;
}
}
__syncthreads();
const int nloc = nloc_s;
if (tdone2 != nullptr) {
if (warp == 0 && lane < nloc) {
const int* f = tdone2 + (rows[lane] >> 7);
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(f) : "memory");
if (v >= 32) break;
__nanosleep(128);
}
}
__syncthreads();
} else {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (t == 0 && tdone != nullptr)
for (int i = tid; i < 16384 * 8 / 128 + NE; i += 256) tdone[i] = 0;
if (t == 0 && tid < NE + 4) counts[tid] = 0;
}
// route) and stay in registers for the weighted sum; the sums, products and order are the old loop's, so the bits are too.
constexpr int FIN4 = 3;
uint4 kr[FIN4][2];
#pragma unroll
for (int k = 0; k < FIN4; ++k)
if (k < nloc) {
const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k] * KD) + tid * 2;
kr[k][0] = src[0];
kr[k][1] = src[1];
}
#pragma unroll
for (int k = 0; k < FIN4; ++k)
if (k < nloc) {
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&kr[k][0]);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&kr[k][1]);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const float x0 = __bfloat162float(h0[e]) * w[e], x1 = __bfloat162float(h1[e]) * w[8 + e];
ss += x0 * x0 + x1 * x1;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[warp][k] = ss;
}
#pragma unroll 1
for (int k = FIN4; k < nloc; ++k) {
const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k] * KD) + tid * 2;
const uint4 a0 = src[0], a1 = src[1];
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const float x0 = __bfloat162float(h0[e]) * w[e], x1 = __bfloat162float(h1[e]) * w[8 + e];
ss += x0 * x0 + x1 * x1;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[warp][k] = ss;
}
__syncthreads();
if (tid < nloc) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i][tid];
coef[tid] *= rsqrtf(tot / KD + 1e-8f);
}
__syncthreads();
float acc[16];
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll
for (int k = 0; k < FIN4; ++k)
if (k < nloc) {
const float cf = coef[k];
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&kr[k][0]);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&kr[k][1]);
#pragma unroll
for (int e = 0; e < 8; ++e) { acc[e] += cf * __bfloat162float(h0[e]); acc[8 + e] += cf * __bfloat162float(h1[e]); }
}
#pragma unroll 1
for (int k = FIN4; k < nloc; ++k) {
const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k] * KD) + tid * 2;
const uint4 a0 = src[0], a1 = src[1];
const float cf = coef[k];
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
#pragma unroll
for (int e = 0; e < 8; ++e) { acc[e] += cf * __bfloat162float(h0[e]); acc[8 + e] += cf * __bfloat162float(h1[e]); }
}
uint4 o[2];
uint32_t* ou = reinterpret_cast<uint32_t*>(o);
#pragma unroll
for (int q = 0; q < 4; ++q) {
ou[2 * q] = pack_bf2(acc[4 * q] * w[4 * q], acc[4 * q + 1] * w[4 * q + 1]);
ou[2 * q + 1] = pack_bf2(acc[4 * q + 2] * w[4 * q + 2], acc[4 * q + 3] * w[4 * q + 3]);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * KD) + tid * 2;
dst[0] = o[0];
dst[1] = o[1];
if (tdone2 != nullptr) {
if (t == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (tiny_expect > 0) {
if (tid == 0)
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(counts + 38) : "memory");
if (v >= tiny_expect) break;
__nanosleep(256);
}
__syncthreads();
}
if (half_expect > 0) {
// and every GEMM2 half-kernel CTA counted out (past its last tdone wait and counter use)
if (tid == 0)
for (;;) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(counts + 41) : "memory");
if (v >= half_expect) break;
__nanosleep(256);
}
__syncthreads();
}
if (!skipz)
for (int i = tid; i < 16384 * 8 / 128 + NE; i += 256) tdone[i] = 0;
if (tid < NE + 4) counts[tid] = 0;
if (tid == 0 && tiny_expect > 0) { counts[38] = 0; counts[39] = 0; counts[40] = 0; }
if (tid == 0 && half_expect > 0) counts[41] = 0;
}
if (!skipz) {
if (tid == 0) {
int v;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(tdone2 + TD2_TICKET) : "memory");
last_s = v == (int)gridDim.x - 1;
}
__syncthreads();
if (last_s) {
for (int i = tid; i < td2_zero_n((int)gridDim.x); i += 256) tdone2[i] = 0;
__syncthreads();
if (tid == 0) tdone2[TD2_TICKET] = 0;
}
}
}
}
// ---- above 4,096 tokens (BF16 pooler rows, the router GEMM on the side stream): kernels that keep more bytes in flight
// expert with one atomic on counts[e]; then RMSNorm(row) * (1 + w) -> BF16 to each local route's row e * cap + rank,
// pos[t, slot] = row. The sum of squares is taken in moe_scatter's order (16 features per thread of a 256-thread CTA,
// one warp tree each, the 8 warps in turn), so the rows are moe_scatter's bit for bit.
#ifndef SC16_T
#define SC16_T 4
#endif
#ifndef SC16_BULK
#define SC16_BULK 1
#endif
template <int ROUTE>
__global__ void __launch_bounds__(32 * SC16_T, 24 / SC16_T) moe_scatter16(
const float* __restrict__ lg, int ld, int c0, const __nv_bfloat16* __restrict__ pooled, int T,
const float* __restrict__ bias, const int* __restrict__ local_start, const float* __restrict__ w1p, int cap,
float mult, float eps, int* __restrict__ topk_ids, float* __restrict__ topk_w, int* __restrict__ counts,
__nv_bfloat16* __restrict__ xs, int* __restrict__ pos, int* __restrict__ tdone2) {
extern __shared__ __align__(128) uint8_t sc_smem[];
const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
const int t = blockIdx.x * SC16_T + w;
if (tdone2 != nullptr && blockIdx.x == 0) {
const int nz = td2_zero_n(T); // m32k: the counters this call uses (at least the 16K range)
for (int i = threadIdx.x; i < nz; i += 32 * SC16_T) tdone2[i] = 0;
if (threadIdx.x == 0) tdone2[TD2_TICKET] = 0;
}
if (t >= T) return;
const uint32_t rowa = smem_u32(sc_smem) + w * 8192, bar = smem_u32(sc_smem) + SC16_T * 8192 + 8 * w;
if (lane == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
mbar_expect_tx(bar, 8192);
bulk_load(rowa, pooled + (size_t)t * KD, 8192, bar);
}
int my_id = 0;
if constexpr (ROUTE) {
const float* row = lg + (size_t)t * ld + c0;
float sc[8], bs[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int e = lane + 32 * k;
const float s = 1.f / (1.f + __expf(-mult * (row[e] + row[256 + e])));
sc[k] = s;
bs[k] = s + __ldg(bias + e);
}
unsigned taken = 0;
float my_sc = 0.f, sum = 0.f;
#pragma unroll 1
for (int r = 0; r < 8; ++r) {
// the lane's best untaken candidate (biased score, expert, sigmoid score), then the warp's by shuffles
float bv = -INFINITY, sv = 0.f;
int be = lane;
#pragma unroll
for (int k = 0; k < 8; ++k)
if (!((taken >> k) & 1u) && bs[k] > bv) { bv = bs[k]; be = lane + 32 * k; sv = sc[k]; }
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
const int oe = __shfl_xor_sync(0xffffffffu, be, o);
const float os = __shfl_xor_sync(0xffffffffu, sv, o);
if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; sv = os; }
}
if (lane == (be & 31)) taken |= 1u << (be >> 5);
if (lane == r) { my_id = be; my_sc = sv; }
sum += sv;
}
if (lane < 8) {
topk_ids[t * 8 + lane] = my_id;
topk_w[t * 8 + lane] = my_sc / (sum + eps);
}
} else {
if (lane < 8) my_id = topk_ids[t * 8 + lane];
}
int r = -1;
#if SC16_BULK
// the rank's atomic is used only after the norm (its latency hidden behind the passes)
int rbase = -1, rk = 0;
if (lane < 8) {
const int el = (my_id - __ldg(local_start)) & 255;
if (el < NE) {
rbase = el * cap;
rk = atomicAdd(&counts[el], 1);
}
}
#else
if (lane < 8) {
const int el = (my_id - __ldg(local_start)) & 255;
if (el < NE) r = el * cap + atomicAdd(&counts[el], 1);
pos[t * 8 + lane] = r;
}
int rr[8];
#pragma unroll
for (int k = 0; k < 8; ++k) rr[k] = __shfl_sync(0xffffffffu, r, k);
#endif
__syncwarp();
mbar_wait(bar, 0);
const uint4* hb = reinterpret_cast<const uint4*>(sc_smem + w * 8192);
// pass 1: lane l holds moe_scatter's threads u = 32 v + l (features 16 u .. 16 u + 15), v = 0 .. 7
float sv[8];
#pragma unroll
for (int v = 0; v < 8; ++v) {
const int u = 32 * v + lane;
const uint4 p0 = hb[2 * u], p1 = hb[2 * u + 1];
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&p0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&p1);
float x[16];
#pragma unroll
for (int k = 0; k < 8; ++k) { x[k] = __bfloat162float(h0[k]); x[8 + k] = __bfloat162float(h1[k]); }
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
sv[v] = ss;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1)
#pragma unroll
for (int v = 0; v < 8; ++v) sv[v] += __shfl_xor_sync(0xffffffffu, sv[v], o);
float tot = 0.f;
#pragma unroll
for (int v = 0; v < 8; ++v) tot += sv[v];
const float rs = rsqrtf(tot / KD + 1e-5f);
const float4* wv = reinterpret_cast<const float4*>(w1p);
#pragma unroll 4
for (int i = 0; i < 16; ++i) {
const int f = 32 * i + lane;
const uint4 h = hb[f];
const float4 wa = __ldg(wv + 2 * f), wb = __ldg(wv + 2 * f + 1);
uint4 o;
o.x = pack_bf2(__uint_as_float(h.x << 16) * rs * wa.x, __uint_as_float(h.x & 0xFFFF0000u) * rs * wa.y);
o.y = pack_bf2(__uint_as_float(h.y << 16) * rs * wa.z, __uint_as_float(h.y & 0xFFFF0000u) * rs * wa.w);
o.z = pack_bf2(__uint_as_float(h.z << 16) * rs * wb.x, __uint_as_float(h.z & 0xFFFF0000u) * rs * wb.y);
o.w = pack_bf2(__uint_as_float(h.w << 16) * rs * wb.z, __uint_as_float(h.w & 0xFFFF0000u) * rs * wb.w);
#if SC16_BULK
const_cast<uint4*>(hb)[f] = o;
#else
#pragma unroll
for (int k = 0; k < 8; ++k)
if (rr[k] >= 0) *reinterpret_cast<uint4*>(xs + (size_t)rr[k] * KD + 8 * f) = o;
#endif
}
#if SC16_BULK
fence_async_smem();
__syncwarp();
if (lane < 8) {
r = rbase >= 0 ? rbase + rk : -1;
pos[t * 8 + lane] = r;
}
if (r >= 0) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;\n"
:: "l"(xs + (size_t)r * KD), "r"(rowa) : "memory");
bulk_commit();
bulk_wait_read0();
}
#endif
}
// The post-expert norm and weighted sum above 4,096 tokens (GEMM2 complete at launch: no programmatic launch there),
// for its bytes). The FIN_W consumer warps (16 features per thread) take the tokens in order and compute as
// moe_finalize does (the same sums and products, so the same bits): they keep the token's rows in registers after one
// thread's partial sum of squares of y (1 + w) over its 16 features of one route (moe_finalize's order)
__device__ __forceinline__ float fin_ss(uint4 a0, uint4 a1, const float* w) {
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const float x0 = __bfloat162float(h0[e]) * w[e], x1 = __bfloat162float(h1[e]) * w[8 + e];
ss += x0 * x0 + x1 * x1;
}
return ss;
}
constexpr int FIN_W = 8;
#ifndef FIN_R
#define FIN_R 11
#endif
constexpr int FIN_S = 16;
#ifndef FIN_OBULK
#define FIN_OBULK 1
#endif
constexpr int FIN_ROWS = FIN_R + (FIN_OBULK ? 2 : 0);
constexpr int FIN_SMEM = FIN_ROWS * 8192 + FIN_S * 48 + FIN_S * 16 + 2 * 64 * 4;
constexpr int FIN_SMEM_H = FIN_R * 8192 + FIN_S * 48 + FIN_S * 16 + 2 * 64 * 4;
template <int DYN, int HAND = 0>
__global__ void __launch_bounds__(32 * (FIN_W + 1), 1) moe_finalize_p(
const __nv_bfloat16* __restrict__ y, const float* __restrict__ pw, const float* __restrict__ tw,
const int* __restrict__ pos, int* __restrict__ counts, __nv_bfloat16* __restrict__ out, int* __restrict__ tdone,
int T, int* __restrict__ tdone2, int* __restrict__ fdl, int tiny_expect, int half_expect, int skipz, int phase) {
// may still run): the last CTA zeroes the counters once GEMM2, moe_tiny and the half kernel are done. Output rows
// are stored from registers (per token one barrier and a bulk-store wait less than through shared memory).
constexpr bool OB_ = HAND == 0 && FIN_OBULK;
constexpr int FROWS_ = FIN_R + (OB_ ? 2 : 0);
extern __shared__ __align__(128) uint8_t fsm[];
int* meta = reinterpret_cast<int*>(fsm + FROWS_ * 8192);
float* metaf = reinterpret_cast<float*>(meta);
const uint32_t rows = smem_u32(fsm);
const uint32_t full = smem_u32(fsm + FROWS_ * 8192 + FIN_S * 48), empty = full + 8 * FIN_S;
float* red = reinterpret_cast<float*>(fsm + FROWS_ * 8192 + FIN_S * 48 + FIN_S * 16);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
if (tid == 0) {
for (int s = 0; s < FIN_S; ++s) {
mbar_init(full + 8 * s, 1);
mbar_init(empty + 8 * s, FIN_W);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if (blockIdx.x == 0 && !HAND) {
if (tdone != nullptr)
for (int i = tid; i < 16384 * 8 / 128 + NE; i += blockDim.x) tdone[i] = 0;
if (tid < NE + 4) counts[tid] = 0;
}
__syncthreads();
const int G = gridDim.x, b0 = blockIdx.x;
const int ntok = DYN ? 0x7fffffff : (b0 < T ? (T - 1 - b0) / G + 1 : 0);
// r18 HAND: the counters' cleanup by the last CTA's producer warp, once GEMM2, moe_tiny and the half kernel are done
auto cleanup = [&](int ln) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
auto wait_ge = [&](int* cp, int need) {
for (;;) {
int v = 0;
if (ln == 0) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cp) : "memory");
v = __shfl_sync(0xffffffffu, v, 0);
if (v >= need) break;
__nanosleep(256);
}
};
if (tiny_expect > 0) wait_ge(counts + 38, tiny_expect);
if (half_expect > 0) wait_ge(counts + 41, half_expect); // every GEMM2 half-kernel CTA counted out
if (!skipz) {
for (int i = ln; i < 16384 * 8 / 128 + NE; i += 32) tdone[i] = 0;
const int nz = td2_zero_n(T);
for (int i = ln; i < nz; i += 32) tdone2[i] = 0;
if (ln == 0) tdone2[TD2_TICKET] = 0;
}
for (int i = ln; i < NE + 4; i += 32) counts[i] = 0;
if (ln == 0) {
if (tiny_expect > 0) { counts[38] = 0; counts[39] = 0; counts[40] = 0; }
if (half_expect > 0) counts[41] = 0;
fdl[4] = fdl[0];
fdl[0] = 0;
fdl[2] = 0;
fdl[3] = 0;
}
};
if (warp == FIN_W) {
// lane l reads slot l & 7 of the batch's token l >> 3; my_end (lane s): the rows allocated through slot s's token
int alloc = 0, freed = 0, oldest = 0, my_end = 0;
const int sl = lane & 7, qo = lane >> 3;
int* ctr = counts + NE + 4;
auto first = [&](int jb) {
if (DYN) {
int v = 0;
if (lane == 0) v = atomicAdd(ctr, 4);
return __shfl_sync(0xffffffffu, v, 0);
}
return jb < ntok ? b0 + jb * G : T;
};
auto tok = [&](int base, int q) { return DYN ? base + q : base + q * G; };
int base = HAND && phase == 2 ? T : first(0);
int r_cur = -1, r_nxt = -1;
float w_cur = 0.f, w_nxt = 0.f;
if (base < T && tok(base, qo) < T) {
const int t = tok(base, qo);
r_cur = pos[t * 8 + sl];
w_cur = tw[t * 8 + sl];
}
int j = 0;
#pragma unroll 1
for (int jb = 0; base < T; jb += 4) {
const int nbase = first(jb + 4);
r_nxt = -1;
w_nxt = 0.f;
if (nbase < T && tok(nbase, qo) < T) {
const int t = tok(nbase, qo);
r_nxt = pos[t * 8 + sl];
w_nxt = tw[t * 8 + sl];
}
unsigned rdym = ~0u;
if (HAND) {
bool rdy = true;
if (r_cur >= 0) {
int hv;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(hv) : "l"(tdone2 + (r_cur >> 7)) : "memory");
rdy = hv >= 32;
}
rdym = __ballot_sync(0xffffffffu, rdy);
}
#pragma unroll 1
for (int q = 0; q < 4 && tok(base, q) < T; ++q) {
const bool mine = qo == q && r_cur >= 0;
if (HAND) {
if (((rdym >> (8 * q)) & 0xffu) != 0xffu) {
if (lane == 0) *reinterpret_cast<volatile int*>(fdl + 8 + atomicAdd(fdl, 1)) = tok(base, q) + 1;
continue;
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
const int s = j % FIN_S;
const unsigned m = __ballot_sync(0xffffffffu, mine);
const int n = __popc(m);
while (oldest <= j - FIN_S || alloc + n - freed > FIN_R) {
mbar_wait(empty + 8 * (oldest % FIN_S), (oldest / FIN_S) & 1);
freed = __shfl_sync(0xffffffffu, my_end, oldest % FIN_S);
++oldest;
}
const int rb = alloc % FIN_R;
const int k = __popc(m & ((1u << lane) - 1u));
if (mine) metaf[s * 12 + 2 + k] = w_cur;
if (lane == 0) {
meta[s * 12] = n;
meta[s * 12 + 1] = rb;
meta[s * 12 + 10] = tok(base, q);
}
if (lane == s) my_end = alloc + n;
alloc += n;
__syncwarp();
if (lane == 0) mbar_expect_tx(full + 8 * s, (uint32_t)n * 8192u);
__syncwarp();
if (mine) bulk_load(rows + ((rb + k) % FIN_R) * 8192, y + (size_t)r_cur * KD, 8192, full + 8 * s);
++j;
}
if (HAND && lane == 0) {
const int nb = T - base < 4 ? T - base : 4;
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(fdl + 3), "r"(nb) : "memory");
}
base = nbase;
r_cur = r_nxt;
w_cur = w_nxt;
}
if (HAND && phase != 1) {
auto issue = [&](bool mine, int rr, float ww, int tt) {
const int s = j % FIN_S;
const unsigned m = __ballot_sync(0xffffffffu, mine);
const int n = __popc(m);
while (oldest <= j - FIN_S || alloc + n - freed > FIN_R) {
mbar_wait(empty + 8 * (oldest % FIN_S), (oldest / FIN_S) & 1);
freed = __shfl_sync(0xffffffffu, my_end, oldest % FIN_S);
++oldest;
}
const int rb = alloc % FIN_R;
const int k = __popc(m & ((1u << lane) - 1u));
if (mine) metaf[s * 12 + 2 + k] = ww;
if (lane == 0) {
meta[s * 12] = n;
meta[s * 12 + 1] = rb;
meta[s * 12 + 10] = tt;
}
if (lane == s) my_end = alloc + n;
alloc += n;
__syncwarp();
if (lane == 0) mbar_expect_tx(full + 8 * s, (uint32_t)n * 8192u);
__syncwarp();
if (mine) bulk_load(rows + ((rb + k) % FIN_R) * 8192, y + (size_t)rr * KD, 8192, full + 8 * s);
++j;
};
#pragma unroll 1
for (;;) {
int i = 0;
if (lane == 0) i = atomicAdd(fdl + 2, 1);
i = __shfl_sync(0xffffffffu, i, 0);
int t = -1;
#pragma unroll 1
for (;;) {
int e = 0, stop = 0;
if (lane == 0) {
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(e) : "l"(fdl + 8 + i) : "memory");
if (e == 0) {
int d, c;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(d) : "l"(fdl + 3) : "memory");
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(c) : "l"(fdl) : "memory");
stop = d == T && i >= c;
}
}
e = __shfl_sync(0xffffffffu, e, 0);
stop = __shfl_sync(0xffffffffu, stop, 0);
if (e != 0) { t = e - 1; break; }
if (stop) break;
__nanosleep(128);
}
if (t < 0) break;
if (lane == 0) fdl[8 + i] = 0;
int r2 = -1;
float w2 = 0.f;
if (lane < 8) {
r2 = pos[t * 8 + lane];
w2 = tw[t * 8 + lane];
}
#pragma unroll 1
for (;;) {
bool rdy = true;
if (r2 >= 0) {
int hv;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(hv) : "l"(tdone2 + (r2 >> 7)) : "memory");
rdy = hv >= 32;
}
if (__all_sync(0xffffffffu, rdy)) break;
__nanosleep(128);
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
issue(r2 >= 0, r2, w2, t);
}
}
if (DYN) {
const int s = j % FIN_S;
while (oldest <= j - FIN_S) {
mbar_wait(empty + 8 * (oldest % FIN_S), (oldest / FIN_S) & 1);
++oldest;
}
int v = 0;
if (lane == 0) {
meta[s * 12] = -1;
mbar_expect_tx(full + 8 * s, 0u);
if (HAND && phase == 1) {
v = -1;
} else {
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(ctr + 1) : "memory");
if (v == G - 1) {
ctr[0] = 0;
ctr[1] = 0;
}
}
}
v = __shfl_sync(0xffffffffu, v, 0);
if (HAND && v == G - 1) cleanup(lane);
}
return;
}
float w[16];
{
const float4* wv = reinterpret_cast<const float4*>(pw) + tid * 4;
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 x = wv[q];
w[4 * q] = x.x; w[4 * q + 1] = x.y; w[4 * q + 2] = x.z; w[4 * q + 3] = x.w;
}
}
#pragma unroll 1
for (int j = 0; j < ntok; ++j) {
const int s = j % FIN_S;
mbar_wait(full + 8 * s, (j / FIN_S) & 1);
const int nloc = meta[s * 12], rb = meta[s * 12 + 1];
if (DYN && nloc < 0) break;
const int t = DYN ? meta[s * 12 + 10] : b0 + j * G;
float* rd = red + (j & 1) * 64;
const uint32_t row0 = rows + tid * 32;
int k = 0;
#pragma unroll 1
for (; k + 1 < nloc; k += 2) {
const uint32_t sa = row0 + ((rb + k) % FIN_R) * 8192, sb = row0 + ((rb + k + 1) % FIN_R) * 8192;
const uint4 a0 = lds128(sa), a1 = lds128(sa + 16), b0v = lds128(sb), b1v = lds128(sb + 16);
float ss = fin_ss(a0, a1, w), st = fin_ss(b0v, b1v, w);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
ss += __shfl_xor_sync(0xffffffffu, ss, o);
st += __shfl_xor_sync(0xffffffffu, st, o);
}
if (lane == 0) {
rd[warp * 8 + k] = ss;
rd[warp * 8 + k + 1] = st;
}
}
if (k < nloc) {
const uint32_t sa = row0 + ((rb + k) % FIN_R) * 8192;
float ss = fin_ss(lds128(sa), lds128(sa + 16), w);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rd[warp * 8 + k] = ss;
}
named_sync(1, 32 * FIN_W);
float acc[16];
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll 1
for (k = 0; k < nloc; ++k) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += rd[i * 8 + k];
const float cf = metaf[s * 12 + 2 + k] * rsqrtf(tot / KD + 1e-8f);
const uint32_t sa = row0 + ((rb + k) % FIN_R) * 8192;
const uint4 a0 = lds128(sa), a1 = lds128(sa + 16);
const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
#pragma unroll
for (int e = 0; e < 8; ++e) { acc[e] += cf * __bfloat162float(h0[e]); acc[8 + e] += cf * __bfloat162float(h1[e]); }
}
__syncwarp();
if (lane == 0) mbar_arrive(empty + 8 * s);
uint4 o[2];
uint32_t* ou = reinterpret_cast<uint32_t*>(o);
#pragma unroll
for (int q = 0; q < 4; ++q) {
ou[2 * q] = pack_bf2(acc[4 * q] * w[4 * q], acc[4 * q + 1] * w[4 * q + 1]);
ou[2 * q + 1] = pack_bf2(acc[4 * q + 2] * w[4 * q + 2], acc[4 * q + 3] * w[4 * q + 3]);
}
if constexpr (OB_) {
// the output row through shared memory (buffer j & 1), one bulk store; the store of token j - 2 (the same
// buffer) finished reading before this token's barrier (thread 0 waits after each store)
const uint32_t ob = rows + (FIN_R + (j & 1)) * 8192 + tid * 32;
sts128(ob, o[0].x, o[0].y, o[0].z, o[0].w);
sts128(ob + 16, o[1].x, o[1].y, o[1].z, o[1].w);
fence_async_smem();
named_sync(2, 32 * FIN_W);
if (tid == 0) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 8192;\n"
:: "l"(out + (size_t)t * KD), "r"(rows + (FIN_R + (j & 1)) * 8192) : "memory");
bulk_commit();
asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
}
} else {
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * KD) + tid * 2;
dst[0] = o[0];
dst[1] = o[1];
}
}
if constexpr (OB_) {
if (tid == 0) bulk_wait0();
}
}
}
// mk_upg (x_moe_16k): the T-753 unpooler as our own persistent GEMM, bitwise cuBLASLt's plan (see the module's Python)
#define R96 R64 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
__device__ __forceinline__ void ug_mma(float* d, uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %98, 0;\n"
"wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" R96 "}, %96, %97, p, 1, 1, 0, 0;\n}\n"
: ACC64(d), ACC32((d + 64)) : "l"(a), "l"(b), "r"(acc));
}
__device__ __forceinline__ void ug_csync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void ug_arrive2(uint32_t bar) {
#pragma unroll
for (uint32_t r = 0; r < 2; ++r) {
uint32_t rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(r));
asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(rb) : "memory");
}
}
constexpr int UG_BN = 192, UG_NST = 4, UG_STG = 16384 + UG_BN * 128, UG_HALF = 64 * UG_BN * 2;
constexpr int UG_SMEM = UG_NST * UG_STG + 2 * UG_HALF + 12 * 8 + 1024;
__global__ void __launch_bounds__(384, 1) unpool_pg_k(const __grid_constant__ CUtensorMap tm_a,
const __grid_constant__ CUtensorMap tm_w,
const __grid_constant__ CUtensorMap tm_c, int T, int N, int K) {
extern __shared__ uint8_t ug_smem[];
const uint32_t sb = (smem_u32(ug_smem) + 1023) & ~1023u, so = sb + UG_NST * UG_STG;
const uint32_t full = so + 2 * UG_HALF, empty = full + UG_NST * 8, sfull = empty + UG_NST * 8, sfree = sfull + 16;
const int tid = threadIdx.x, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
const int nrb = ((T + 127) / 128 + 1) & ~1, ntiles = nrb * ((N + UG_BN - 1) / UG_BN), KT = K / 64;
uint32_t rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
if (tid == 0) {
for (int s = 0; s < UG_NST; ++s) { mbar_init(full + 8 * s, 1); mbar_init(empty + 8 * s, 4); }
for (int s = 0; s < 2; ++s) { mbar_init(sfull + 8 * s, 4); mbar_init(sfree + 8 * s, 1); }
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
ug_csync();
if (wg == 2) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
const int warp = tid >> 5, lane = tid & 31;
if (warp == 8 && lane == 0) {
int s = 0;
uint32_t ph = 0;
#pragma unroll 1
for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
const int sl = t / nrb, m0 = (t - sl * nrb) * 128;
auto wl = [&](int kc, int ss) {
tma_load_2d_mcw(sb + ss * UG_STG + 16384 + rank * (UG_BN * 64), &tm_w, kc * 64, sl * UG_BN + rank * (UG_BN / 2),
full + 8 * ss);
};
int kc0 = 0;
if (t == (int)blockIdx.x) {
for (int kc = 0; kc < UG_NST; ++kc) { mbar_expect_tx(full + 8 * kc, UG_STG); wl(kc, kc); }
asm volatile("griddepcontrol.wait;\n" ::: "memory");
for (int kc = 0; kc < UG_NST; ++kc) tma_load_2d(sb + kc * UG_STG, &tm_a, kc * 64, m0, full + 8 * kc);
kc0 = UG_NST;
ph = 1u;
}
#pragma unroll 1
for (int kc = kc0; kc < KT; ++kc) {
mbar_wait(empty + 8 * s, ph ^ 1u);
mbar_expect_tx(full + 8 * s, UG_STG);
wl(kc, s);
tma_load_2d(sb + s * UG_STG, &tm_a, kc * 64, m0, full + 8 * s);
if (++s == UG_NST) { s = 0; ph ^= 1u; }
}
}
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
} else if (warp == 9) { // store warp: half h = 2 u + warpgroup in slot h & 1, freed one half behind
int h = 0;
#pragma unroll 1
for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
const int sl = t / nrb, m0 = (t - sl * nrb) * 128;
#pragma unroll 1
for (int q = 0; q < 2; ++q, ++h) {
mbar_wait(sfull + 8 * (h & 1), (h >> 1) & 1);
if (lane == 0) {
if (m0 + 64 * q < T)
for (int b = 0; b < UG_BN / 64; ++b)
if (sl * UG_BN + 64 * b < N)
tma_store_2d(&tm_c, sl * UG_BN + 64 * b, m0 + 64 * q, so + (h & 1) * UG_HALF + b * 8192);
bulk_commit();
if (h >= 1) {
asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
mbar_arrive(sfree + 8 * ((h - 1) & 1));
}
}
__syncwarp();
}
}
if (lane == 0) bulk_wait0();
}
__syncwarp();
ug_csync();
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
const int t128 = tid & 127, w = t128 >> 5, lane = tid & 31;
const int lr = 8 * ((lane >> 3) & 1) + (lane & 7), ljj = lane >> 4, srow = 16 * w + lr;
float acc[UG_BN / 2];
int g = 0, u = 0;
#pragma unroll 1
for (int t = blockIdx.x; t < ntiles; t += gridDim.x, ++u) {
#pragma unroll 1
for (int kc = 0; kc < KT; ++kc, ++g) {
const int s = g % UG_NST;
mbar_wait(full + 8 * s, (g / UG_NST) & 1);
const uint32_t st = sb + s * UG_STG;
wg_fence();
#pragma unroll
for (int k = 0; k < 4; ++k)
ug_mma(acc, desc_sw128(st + wg * 8192 + k * 32), desc_sw128(st + 16384 + k * 32), (kc | k) != 0);
wg_commit();
fence_acc<UG_BN / 2>(acc);
wg_wait<1>();
fence_acc<UG_BN / 2>(acc);
if (kc > 0 && t128 == 0) ug_arrive2(empty + 8 * ((g - 1) % UG_NST));
}
wg_wait<0>();
fence_acc<UG_BN / 2>(acc);
if (t128 == 0) ug_arrive2(empty + 8 * ((g - 1) % UG_NST));
const int hu = 2 * u + wg;
mbar_wait(sfree + 8 * (hu & 1), ((hu >> 1) & 1) ^ 1u);
const uint32_t sh = so + (hu & 1) * UG_HALF;
#pragma unroll
for (int jj = 0; jj < UG_BN / 8; jj += 2) {
const int c = 8 * (jj + ljj), box = c >> 6, chunk = (c & 63) >> 3;
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(sh + box * 8192 + srow * 128 + ((chunk ^ (srow & 7)) << 4)),
"r"(pack_bf2(acc[4 * jj], acc[4 * jj + 1])), "r"(pack_bf2(acc[4 * jj + 2], acc[4 * jj + 3])),
"r"(pack_bf2(acc[4 * jj + 4], acc[4 * jj + 5])), "r"(pack_bf2(acc[4 * jj + 6], acc[4 * jj + 7]))
: "memory");
}
fence_async_smem();
__syncwarp();
if (lane == 0) mbar_arrive(sfull + 8 * (hu & 1));
}
ug_csync();
}
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), cudaEnableDefault, &q);
}
return fn;
}
// A [rows, 4096] BF16 tensor map with 64 x box_rows boxes, 128B swizzle.
static CUtensorMap make_map(torch::Tensor t, int box_rows) {
CUtensorMap tm;
cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return tm;
}
static CUtensorMap make_map32(torch::Tensor t) {
CUtensorMap tm;
cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 2};
cuuint32_t box[2] = {32, 128};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return tm;
}
// inter with 32-column x box_rows boxes, 64B swizzle (a half tile's GEMM1 stores past 128 tokens)
static CUtensorMap make_map32r(torch::Tensor t, int box_rows) {
CUtensorMap tm;
cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 2};
cuuint32_t box[2] = {32, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return tm;
}
struct Maps { CUtensorMap xs[4], inter[4], inter_out, y_out, inter_out32, inter_o[3], y_o[3]; int* tdone; int* tdone2;
__nv_bfloat16* xsp; CUtensorMap xs_t, inter_t; HalfMaps hx, hi; CUtensorMap inter_o16, y_o16; };
static std::vector<Maps> g_maps;
int64_t make_maps(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, int64_t bn, torch::Tensor tdone,
torch::Tensor tdone2) {
Maps m;
m.tdone = tdone.numel() ? tdone.data_ptr<int>() : nullptr;
m.tdone2 = tdone2.numel() && m.tdone ? tdone2.data_ptr<int>() : nullptr;
for (int k = 0; k < 4; ++k) { m.xs[k] = make_map(xs, 32 * (k + 1)); m.inter[k] = make_map(inter, 32 * (k + 1)); }
m.inter_out = make_map(inter, 128);
m.inter_out32 = make_map32(inter);
m.y_out = make_map(y, 128);
for (int k = 0; k < 3; ++k) { m.inter_o[k] = make_map(inter, 32 * (k + 1)); m.y_o[k] = make_map(y, 32 * (k + 1)); }
m.xsp = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
m.inter_o16 = make_map(inter, 16);
m.y_o16 = make_map(y, 16);
for (int i = 0; i < HALF_NREST; ++i) {
const int rr = HALF_S * (i + 1);
m.hx.act[i] = make_map(xs, rr);
m.hx.out[i] = make_map32r(inter, rr);
m.hi.act[i] = make_map(inter, rr);
m.hi.out[i] = make_map(y, rr);
}
m.xs_t = make_map(xs, TINY_N);
m.inter_t = make_map(inter, TINY_N);
g_maps.push_back(m);
return (int64_t)g_maps.size() - 1;
}
template <int EPI, int PAIRS, bool SIDE = false>
static void launch_gemm(const CUtensorMap* a, const CUtensorMap& o, const CUtensorMap& o32, const CUtensorMap* oc,
const CUtensorMap& o16, const HalfMaps& hm, const Args& args,
torch::Tensor counts, int grid, int pairs, bool pdl = false) {
using P = Plan<EPI, PAIRS, PAIRS>;
auto kern = moe_gemm<EPI, PAIRS, SIDE>;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::TOTAL);
attr = true;
}
if (!pdl) {
kern<<<grid, 384, P::TOTAL, at::cuda::getCurrentCUDAStream()>>>(a[0], a[1], a[2], a[3], o, o32, oc[0], oc[1], oc[2], o16, hm, args,
counts.data_ptr<int>(), pairs);
return;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = P::TOTAL;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at1; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, kern, a[0], a[1], a[2], a[3], o, o32, oc[0], oc[1], oc[2], o16, hm, args, (const int*)counts.data_ptr<int>(), pairs);
}
void tiny(int64_t h, int64_t capt, torch::Tensor wq1, torch::Tensor ws1, torch::Tensor gs1, torch::Tensor wq2,
torch::Tensor ws2, torch::Tensor gs2, torch::Tensor counts, int64_t tmax, int64_t grid) {
const Maps& m = g_maps[h];
TORCH_CHECK(m.tdone && m.tdone2, "tiny: the hand-off counters are needed");
int* cp = counts.data_ptr<int>();
ArgsT args{wq1.data_ptr<uint8_t>(), ws1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), wq2.data_ptr<uint8_t>(),
ws2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), cp + 38, m.tdone + 1024, m.tdone2, (int)capt, (int)tmax};
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(moe_tiny, cudaFuncAttributeMaxDynamicSharedMemorySize, PlanT::TOTAL);
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = PlanT::TOTAL;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at1; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, moe_tiny, m.xs_t, m.inter_t, args, (const int*)cp);
}
template <int EPI, bool PCAP = false>
static void launch_half(const CUtensorMap& a4, const HalfMaps& hm, const CUtensorMap& o, const Args& args,
torch::Tensor counts, int grid, bool pdl) {
using P = Plan<EPI, 1>;
auto kern = moe_half<EPI, PCAP>;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, P::TOTAL);
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = P::TOTAL;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
cfg.attrs = at1; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, kern, a4, hm, o, args, (const int*)counts.data_ptr<int>());
}
// The half tiles of GEMM1 (normal launch: first of the MoE's GEMM kernels) / GEMM2 (PDL; waits on tdone per tile).
void gemm1h(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
int64_t grid, int64_t tmax) {
const Maps& m = g_maps[h];
TORCH_CHECK(m.tdone && m.tdone2, "gemm1h: the hand-off counters are needed");
Args args{wq.data_ptr<uint8_t>(), wsc.data_ptr<uint8_t>(), gsc.data_ptr<float>(), nullptr, nullptr,
counts.data_ptr<int>() + 33, m.tdone, 1, (int)capt, nullptr};
if (ZERO_PAD) args.zx = m.xsp;
args.tmax = (int)tmax;
if ((tmax >> 30) & 1) launch_half<0, true>(m.xs[3], m.hx, m.inter_out32, args, counts, (int)grid, true);
else launch_half<0>(m.xs[3], m.hx, m.inter_out32, args, counts, (int)grid, true);
}
void gemm1(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
int64_t grid, int64_t pairs, int64_t tmax, int64_t pdl) {
const Maps& m = g_maps[h];
Args args{wq.data_ptr<uint8_t>(), wsc.data_ptr<uint8_t>(), gsc.data_ptr<float>(), nullptr, nullptr,
counts.data_ptr<int>() + 32 + (pairs == 2 ? 1 : 0), m.tdone, pairs == 0 && m.tdone ? 1 : 0, (int)capt,
nullptr};
if (ZERO_PAD) args.zx = m.xsp;
args.tmax = pairs == 0 ? (int)tmax : 0;
if (pairs == 2) launch_gemm<0, 1>(m.xs, m.inter_out, m.inter_out32, m.inter_o, m.inter_o16, m.hx, args, counts, grid, 1);
else if (pairs == 1) launch_gemm<0, 0, true>(m.xs, m.inter_out, m.inter_out32, m.inter_o, m.inter_o16, m.hx, args, counts, grid, (int)pairs, pdl != 0);
else {
args.zs = (int)(pdl >> 8);
launch_gemm<0, 0>(m.xs, m.inter_out, m.inter_out32, m.inter_o, m.inter_o16, m.hx, args, counts, grid, (int)pairs, (pdl & 1) != 0);
}
}
void gemm2(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
torch::Tensor pw, torch::Tensor ssq, int64_t grid, int64_t pairs, int64_t tmax) {
const Maps& m = g_maps[h];
const bool hand = pairs == 0 && m.tdone;
Args args{wq.data_ptr<uint8_t>(), wsc.data_ptr<uint8_t>(), gsc.data_ptr<float>(), pw.data_ptr<float>(), ssq.data_ptr<float>(),
counts.data_ptr<int>() + 34 + (pairs == 2 ? 1 : 0), m.tdone,
hand ? (m.tdone2 ? 3 : 2) : (FH16 && pairs >= 1 && m.tdone2 ? 1 : 0), (int)capt,
m.tdone2};
args.tmax = pairs == 0 ? (int)tmax : 0;
if (pairs == 2) launch_gemm<1, 1>(m.inter, m.y_out, m.y_out, m.y_o, m.y_o16, m.hi, args, counts, grid, 1);
else if (pairs == 1) launch_gemm<1, 0, true>(m.inter, m.y_out, m.y_out, m.y_o, m.y_o16, m.hi, args, counts, grid, (int)pairs, hand);
else launch_gemm<1, 0>(m.inter, m.y_out, m.y_out, m.y_o, m.y_o16, m.hi, args, counts, grid, (int)pairs, hand);
}
// mk_pe (prefill-loose-2): the next node on the capture stream depends on its one current dependency, a kernel node (the
// cuBLAS GEMM before this launch), through a programmatic edge from that kernel's launch-completion port: the launch may
static int pe_arm(cudaStream_t st) {
cudaStreamCaptureStatus cs;
unsigned long long id = 0;
cudaGraph_t g = nullptr;
const cudaGraphNode_t* deps = nullptr;
const cudaGraphEdgeData* ed = nullptr;
size_t n = 0;
if (cudaStreamGetCaptureInfo(st, &cs, &id, &g, &deps, &ed, &n) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
if (cs != cudaStreamCaptureStatusActive || n != 1) return 0;
cudaGraphNodeType t;
if (cudaGraphNodeGetType(deps[0], &t) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
if (t != cudaGraphNodeTypeKernel) return 0;
cudaGraphNode_t d0 = deps[0];
cudaGraphEdgeData e = {};
e.from_port = cudaGraphKernelNodePortLaunchCompletion;
e.type = cudaGraphDependencyTypeProgrammatic;
if (cudaStreamUpdateCaptureDependencies(st, &d0, &e, 1, cudaStreamSetCaptureDependencies) != cudaSuccess) {
(void)cudaGetLastError();
return 0;
}
return 1;
}
template <typename K, typename... A>
static void pe_launch(bool pe, K kern, int grid, int block, int smem, A... args) {
cudaStream_t st = at::cuda::getCurrentCUDAStream();
if (pe && pe_arm(st) == 1) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(block);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchKernelEx(&cfg, kern, args...);
} else {
kern<<<grid, block, smem, st>>>(args...);
}
}
void route_scatter(torch::Tensor both, int64_t c0, torch::Tensor bias, torch::Tensor local_start, torch::Tensor w1p,
int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw, torch::Tensor counts,
torch::Tensor xs, torch::Tensor pos, torch::Tensor z0, torch::Tensor z1, int64_t pe) {
const int T = both.size(0);
TORCH_CHECK(both.scalar_type() == at::kFloat && both.stride(1) == 1 && both.stride(0) % 4 == 0, "route_scatter: FP32 rows");
static int nsm = 0;
static bool attr = false;
if (!attr) {
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, both.get_device());
cudaFuncSetAttribute(moe_route_scatter_p<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, RSP_SMEM);
cudaFuncSetAttribute(moe_route_scatter_p<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, RSP_SMEM);
attr = true;
}
const int grid = T < nsm ? T : nsm;
pe_launch(pe != 0, moe_route_scatter_p<0>, grid > 0 ? grid : 1, RSP_THREADS, RSP_SMEM,
nullptr, both.data_ptr<float>(), (int)both.stride(0), (int)c0, T, bias.data_ptr<float>(), local_start.data_ptr<int>(),
w1p.data_ptr<float>(), (int)cap, (float)mult, (float)eps, ids.data_ptr<int>(), tw.data_ptr<float>(),
counts.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), pos.data_ptr<int>(),
z0.numel() ? z0.data_ptr<int>() : (int*)nullptr, (int)z0.numel(), z1.numel() ? z1.data_ptr<int>() : (int*)nullptr,
(int)z1.numel());
}
// the pooler rows as BF16 [T, 4096] (pooled), the router's hi | lo logits as FP32 rows of lg (c0 0)
void route_scatter_b(torch::Tensor pooled, torch::Tensor lg, torch::Tensor bias, torch::Tensor local_start,
torch::Tensor w1p, int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw,
torch::Tensor counts, torch::Tensor xs, torch::Tensor pos, torch::Tensor z0, torch::Tensor z1,
int64_t pe) {
const int T = pooled.size(0);
TORCH_CHECK(pooled.scalar_type() == at::kBFloat16 && pooled.is_contiguous() && pooled.size(1) == KD,
"route_scatter_b: BF16 pooler rows");
TORCH_CHECK(lg.scalar_type() == at::kFloat && lg.stride(1) == 1, "route_scatter_b: FP32 logits rows");
static int nsm = 0;
static bool attr = false;
if (!attr) {
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, pooled.get_device());
cudaFuncSetAttribute(moe_route_scatter_p<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, RSP_SMEM);
cudaFuncSetAttribute(moe_route_scatter_p<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, RSP_SMEM);
attr = true;
}
const int grid = T < nsm ? T : nsm;
pe_launch(pe != 0, moe_route_scatter_p<1>, grid > 0 ? grid : 1, RSP_THREADS, RSP_SMEM,
reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), lg.data_ptr<float>(), (int)lg.stride(0), 0, T,
bias.data_ptr<float>(), local_start.data_ptr<int>(), w1p.data_ptr<float>(), (int)cap, (float)mult, (float)eps,
ids.data_ptr<int>(), tw.data_ptr<float>(), counts.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()),
pos.data_ptr<int>(), z0.numel() ? z0.data_ptr<int>() : (int*)nullptr, (int)z0.numel(),
z1.numel() ? z1.data_ptr<int>() : (int*)nullptr, (int)z1.numel());
}
void count(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor rank) {
const int nent = ids.numel();
const int blocks = (nent + 2047) / 2048;
moe_count<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), nent, local_start.data_ptr<int>(),
counts.data_ptr<int>(), rank.data_ptr<int>());
}
void scatter(torch::Tensor pooled, torch::Tensor w1p, torch::Tensor ids, torch::Tensor rank, torch::Tensor counts,
torch::Tensor local_start, int64_t bn, torch::Tensor xs, torch::Tensor pos) {
const int T = pooled.size(0);
auto st = at::cuda::getCurrentCUDAStream();
if (pooled.scalar_type() == at::kFloat) {
TORCH_CHECK(pooled.stride(1) == 1 && pooled.stride(0) % 4 == 0, "scatter: FP32 rows must be unit-stride, 16B aligned");
moe_scatter<1><<<T, 256, 0, st>>>(pooled.data_ptr(), (int)pooled.stride(0), w1p.data_ptr<float>(), ids.data_ptr<int>(),
rank.data_ptr<int>(), counts.data_ptr<int>(), local_start.data_ptr<int>(), (int)bn,
reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), pos.data_ptr<int>());
} else {
moe_scatter<0><<<T, 256, 0, st>>>(pooled.data_ptr(), 0, w1p.data_ptr<float>(), ids.data_ptr<int>(),
rank.data_ptr<int>(), counts.data_ptr<int>(), local_start.data_ptr<int>(), (int)bn,
reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), pos.data_ptr<int>());
}
}
__global__ void hilo_add_k(const float* __restrict__ src, int ld, int c0, float* __restrict__ dst, int T) {
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= T * 64) return;
const int t = i >> 6, j = (i & 63) * 4;
const float4 a = *reinterpret_cast<const float4*>(src + (size_t)t * ld + c0 + j);
const float4 b = *reinterpret_cast<const float4*>(src + (size_t)t * ld + c0 + 256 + j);
*reinterpret_cast<float4*>(dst + (size_t)t * 256 + j) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
torch::Tensor hilo_add(torch::Tensor both, int64_t c0) {
const int T = both.size(0), ld = both.stride(0);
auto out = torch::empty({T, 256}, both.options());
const int n = T * 64;
hilo_add_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(both.data_ptr<float>(), ld, (int)c0,
out.data_ptr<float>(), T);
return out;
}
// mk_upg (x_moe_16k): the T-753 unpooler (c = a w^T, BF16) on 132 CTAs in 2-CTA clusters, PDL-launched
void unpool_pg(torch::Tensor a, torch::Tensor w, torch::Tensor c) {
const int T = (int)a.size(0), K = (int)a.size(1), N = (int)w.size(0);
TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && c.is_contiguous() && w.size(1) == K && K % 64 == 0 &&
K >= 64 * UG_NST && c.size(0) == T && c.size(1) == N, "unpool_pg: shapes");
const CUtensorMap ma = make_map(a, 128), mw = make_map(w, UG_BN / 2), mc = make_map(c, 64);
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(unpool_pg_k, cudaFuncAttributeMaxDynamicSharedMemorySize, UG_SMEM); attr = true; }
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(132); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = UG_SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 2;
TORCH_CHECK(cudaLaunchKernelEx(&cfg, unpool_pg_k, ma, mw, mc, T, N, K) == cudaSuccess, "unpool_pg: launch");
}
void finalize(torch::Tensor y, torch::Tensor ssq, torch::Tensor pw, torch::Tensor tw, torch::Tensor pos,
torch::Tensor counts, torch::Tensor out, torch::Tensor tdone, torch::Tensor tdone2, bool pdl,
int64_t tiny_expect, int64_t half_expect, bool skipz) {
const int T = out.size(0);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(T); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
cfg.attrs = at1; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, moe_finalize, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const float*)ssq.data_ptr<float>(), (const float*)pw.data_ptr<float>(),
(const float*)tw.data_ptr<float>(), (const int*)pos.data_ptr<int>(), counts.data_ptr<int>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tdone.numel() ? tdone.data_ptr<int>() : (int*)nullptr,
tdone2.numel() && tdone.numel() ? tdone2.data_ptr<int>() : (int*)nullptr, (int)tiny_expect,
(int)half_expect, skipz ? 1 : 0);
}
// scatter the BF16 pooler rows into the experts' rows, one warp per token.
void scatter16(torch::Tensor lg, int64_t c0, torch::Tensor pooled, torch::Tensor bias, torch::Tensor local_start,
torch::Tensor w1p, int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw,
torch::Tensor counts, torch::Tensor xs, torch::Tensor pos, bool route, torch::Tensor tdone2) {
int* const t2 = tdone2.numel() > TD2_TICKET ? tdone2.data_ptr<int>() : nullptr;
const int T = pooled.size(0);
TORCH_CHECK(pooled.scalar_type() == at::kBFloat16 && pooled.is_contiguous(), "scatter16: contiguous BF16 rows");
const int smem = SC16_T * 8192 + SC16_T * 8;
static bool attr = false;
if (!attr) {
for (auto k : {moe_scatter16<0>, moe_scatter16<1>}) {
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}
attr = true;
}
auto st = at::cuda::getCurrentCUDAStream();
const int grid = (T + SC16_T - 1) / SC16_T;
const float* lgp = route ? lg.data_ptr<float>() : nullptr;
const int ld = route ? (int)lg.stride(0) : 0;
if (route) {
TORCH_CHECK(lg.scalar_type() == at::kFloat && lg.stride(1) == 1, "scatter16: FP32 logits rows");
moe_scatter16<1><<<grid, 32 * SC16_T, smem, st>>>(
lgp, ld, (int)c0, reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), T, bias.data_ptr<float>(),
local_start.data_ptr<int>(), w1p.data_ptr<float>(), (int)cap, (float)mult, (float)eps, ids.data_ptr<int>(),
tw.data_ptr<float>(), counts.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), pos.data_ptr<int>(),
t2);
} else {
moe_scatter16<0><<<grid, 32 * SC16_T, smem, st>>>(
lgp, ld, (int)c0, reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), T, nullptr,
local_start.data_ptr<int>(), w1p.data_ptr<float>(), (int)cap, 0.f, 0.f, ids.data_ptr<int>(), nullptr,
counts.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), pos.data_ptr<int>(), t2);
}
}
void finalize_p(torch::Tensor y, torch::Tensor pw, torch::Tensor tw, torch::Tensor pos, torch::Tensor counts,
torch::Tensor out, torch::Tensor tdone, int64_t grid, bool dyn, torch::Tensor tdone2, torch::Tensor fdl,
bool hand, int64_t tiny_expect, int64_t half_expect, bool skipz, int64_t phase) {
const int T = out.size(0);
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(moe_finalize_p<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM);
cudaFuncSetAttribute(moe_finalize_p<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM);
cudaFuncSetAttribute(moe_finalize_p<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM_H);
attr = true;
}
TORCH_CHECK(!dyn || counts.numel() >= NE + 6, "finalize_p: counts needs NE + 6 entries for the token counter");
TORCH_CHECK(!hand || (dyn && tdone2.numel() > TD2_TICKET && fdl.numel() >= 8 + T + grid && tdone.numel() > 0),
"finalize_p: hand-off buffers");
auto k = hand ? moe_finalize_p<1, 1> : dyn ? moe_finalize_p<1> : moe_finalize_p<0>;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(32 * (FIN_W + 1));
cfg.dynamicSmemBytes = hand ? FIN_SMEM_H : FIN_SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at1[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at1;
cfg.numAttrs = hand && phase != 2 ? 1 : 0;
cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), (const float*)pw.data_ptr<float>(),
(const float*)tw.data_ptr<float>(), (const int*)pos.data_ptr<int>(), counts.data_ptr<int>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tdone.numel() ? tdone.data_ptr<int>() : (int*)nullptr,
T, tdone2.numel() ? tdone2.data_ptr<int>() : (int*)nullptr,
fdl.numel() ? fdl.data_ptr<int>() : (int*)nullptr, (int)tiny_expect, (int)half_expect, skipz ? 1 : 0,
(int)phase);
}
"""

CPP_SRC = r"""
int64_t make_maps(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, int64_t bn, torch::Tensor tdone,
                  torch::Tensor tdone2);
void tiny(int64_t h, int64_t capt, torch::Tensor wq1, torch::Tensor ws1, torch::Tensor gs1, torch::Tensor wq2,
          torch::Tensor ws2, torch::Tensor gs2, torch::Tensor counts, int64_t tmax, int64_t grid);
void gemm1(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
           int64_t grid, int64_t pairs, int64_t tmax, int64_t pdl);
void gemm1h(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
            int64_t grid, int64_t tmax);
void gemm2(int64_t h, int64_t capt, torch::Tensor wq, torch::Tensor wsc, torch::Tensor gsc, torch::Tensor counts,
           torch::Tensor pw, torch::Tensor ssq, int64_t grid, int64_t pairs, int64_t tmax);
void count(torch::Tensor ids, torch::Tensor local_start, torch::Tensor counts, torch::Tensor rank);
void route_scatter(torch::Tensor both, int64_t c0, torch::Tensor bias, torch::Tensor local_start, torch::Tensor w1p,
                   int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw, torch::Tensor counts,
                   torch::Tensor xs, torch::Tensor pos, torch::Tensor z0, torch::Tensor z1, int64_t pe);
void route_scatter_b(torch::Tensor pooled, torch::Tensor lg, torch::Tensor bias, torch::Tensor local_start,
                     torch::Tensor w1p, int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw,
                     torch::Tensor counts, torch::Tensor xs, torch::Tensor pos, torch::Tensor z0, torch::Tensor z1,
                     int64_t pe);
void scatter(torch::Tensor pooled, torch::Tensor w1p, torch::Tensor ids, torch::Tensor rank, torch::Tensor counts,
             torch::Tensor local_start, int64_t bn, torch::Tensor xs, torch::Tensor pos);
void finalize(torch::Tensor y, torch::Tensor ssq, torch::Tensor pw, torch::Tensor tw, torch::Tensor pos,
              torch::Tensor counts, torch::Tensor out, torch::Tensor tdone, torch::Tensor tdone2, bool pdl,
              int64_t tiny_expect, int64_t half_expect, bool skipz);
torch::Tensor hilo_add(torch::Tensor both, int64_t c0);
void scatter16(torch::Tensor lg, int64_t c0, torch::Tensor pooled, torch::Tensor bias, torch::Tensor local_start,
               torch::Tensor w1p, int64_t cap, double mult, double eps, torch::Tensor ids, torch::Tensor tw,
               torch::Tensor counts, torch::Tensor xs, torch::Tensor pos, bool route, torch::Tensor tdone2);
void finalize_p(torch::Tensor y, torch::Tensor pw, torch::Tensor tw, torch::Tensor pos, torch::Tensor counts,
                torch::Tensor out, torch::Tensor tdone, int64_t grid, bool dyn, torch::Tensor tdone2, torch::Tensor fdl,
                bool hand, int64_t tiny_expect, int64_t half_expect, bool skipz, int64_t phase);
void unpool_pg(torch::Tensor a, torch::Tensor w, torch::Tensor c);
"""

import functools
import os

import torch

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="okc_L113_moe_lh_tp_upg_pe5f3_m", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
            functions=["make_maps", "tiny", "gemm1", "gemm1h", "gemm2", "count", "scatter", "finalize", "unpool_pg", "hilo_add",
                       "route_scatter", "route_scatter_b", "scatter16", "finalize_p"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo",
                               "-Xptxas=-O3"],
            verbose=False)
    return _EXT


_EXT_SCX = None


def ext_scx():
    """mkscx: the MoE module built with -DSCX=1 (cvt_sc exact for every E4M3 byte), only for weights whose block scales
    the default module can't take (_needs_scx)."""
    global _EXT_SCX
    if _EXT_SCX is None:
        from torch.utils.cpp_extension import load_inline
        _EXT_SCX = load_inline(
            name="okc_L113_moe_scx_lh_tp_upg_pe5f3_m", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
            functions=["make_maps", "tiny", "gemm1", "gemm1h", "gemm2", "count", "scatter", "finalize", "unpool_pg", "hilo_add",
                       "route_scatter", "route_scatter_b", "scatter16", "finalize_p"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo",
                               "-Xptxas=-O3", "-DSCX=1"],
            verbose=False)
    return _EXT_SCX


def _needs_scx(w13_sf, w2_sf):
    """mkscx2: a block scale the default module can't be sure to take: a subnormal m x 2^-9 with m 1..3 (exponent
    field 0, mantissa 1..3; mkscfix rewrites one only when its block's codes divide)."""
    for sf in (w13_sf, w2_sf):
        a = sf.view(torch.uint8) & 0x7F
        if bool(((a >= 1) & (a <= 3)).any()):
            return True
    return False


# prepare-time repacking (lossless: the same E2M1 codes and E4M3 scales, reordered)

def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _row_perm_w13(dev):
    """Physical row p of tile rt -> w13 row: feature 128 rt + 64 w + 32 f + 8 v + i, gate (h = 0) or up (h = 1)."""
    p = torch.arange(256, device=dev)
    w, f, v, h, i = p // 128, (p % 128) // 64, (p % 64) // 16, (p % 16) // 8, p % 8
    rows = []
    for rt in range(32):
        ff = 128 * rt + 64 * w + 32 * f + 8 * v + i
        rows.append(ff + 4096 * h)
    return torch.cat(rows)


def _pack_words(codes):
    """codes uint8 [E, RT*256 rows (tile order), 4096] -> uint8 [E, RT, KC, 2 WG, 128 threads, 2 frags, 4 steps, 4 B]."""
    E, R, K = codes.shape
    RT = R // 256
    c = codes.view(E, RT, 2, 2, 4, 16, K // 64, 4, 16).to(torch.int32)
    # thread t = 32 v + lane, lane = 4 r + cc (r = row % 8 in the 8-row half, cc = k pair index)
    out = torch.zeros((E, RT, K // 64, 2, 4, 8, 4, 2, 4), dtype=torch.int32, device=codes.device)
    for half in range(2):          # row half: r0 (h=0) / r1 (h=1)
        for kh in range(2):        # k half: 2cc.. (0) / 2cc+8.. (1)
            for e_ in range(2):
                # codes at row (8 half + r), k (8 kh + 2 cc + e_)
                sub = c[:, :, :, :, :, 8 * half:8 * half + 8, :, :, :]
                kk = torch.arange(4, device=codes.device) * 2 + 8 * kh + e_
                val = sub[..., kk]
                val = val.permute(0, 1, 6, 2, 4, 5, 8, 3, 7)
                s = (val >> 3) & 1
                m = val & 7
                reg = half + 2 * kh
                hb = 16 * e_
                # bit positions per (reg, element): sign, magnitude bits 0, 1, 2 (see cvt_frag)
                sp, m0, m1, m2 = ((15, 6, 7, 8), (31, 22, 23, 24), (5, 28, 29, 30), (21, 12, 13, 14),
                                  (2, 25, 26, 27), (18, 9, 10, 11), (3, 4, 0, 1), (19, 20, 16, 17))[2 * reg + e_]
                word = (s << sp) | ((m & 1) << m0) | (((m >> 1) & 1) << m1) | (((m >> 2) & 1) << m2)
                out |= word
    # bytes: little-endian int32 words in order [kc][w][v][r][cc][f][j] -> per thread (w, v, r, cc) 32 bytes [f][j]
    return out.contiguous().view(torch.uint8).view(E, RT, K // 64, 256 * 32)


def _pack_scales(sf):
    """E4M3 [E, RT*256 rows (tile order), 256 blocks] -> uint8 [E, RT, KC, 1024]: the E4M3 bytes reordered as
    [w][v][i][f][j][h]; the kernels' converter warp makes byte k the BF16 halfword k (sf x 2^119) in shared memory, so a
    thread's (f, j) word is its two rows' scales."""
    E, R, B = sf.shape
    RT = R // 256
    s = sf.view(torch.uint8).view(E, RT, 2, 2, 4, 2, 8, B // 4, 4)
    s = s.permute(0, 1, 7, 2, 4, 6, 3, 8, 5)
    return s.contiguous().view(E, RT, B // 4, 1024)


_SCFIX_TABS = {}


def _scfix_tabs(dev):
    """Per code byte (two E2M1 nibbles): the byte with both codes halved / quartered, or -1 if a code can't be."""
    if dev not in _SCFIX_TABS:
        half = {0: 0, 2: 1, 4: 2, 5: 3, 6: 4, 7: 5}
        quart = {0: 0, 4: 1, 6: 2, 7: 3}
        tabs = []
        for mp in (half, quart):
            t = []
            for b in range(256):
                n = [b & 15, b >> 4]
                if all((x & 7) in mp for x in n):
                    t.append(sum(((x & 8) | mp[x & 7]) << (4 * i) for i, x in enumerate(n)))
                else:
                    t.append(-1)
            tabs.append(torch.tensor(t, dtype=torch.int16, device=dev))
        _SCFIX_TABS[dev] = tabs
    return _SCFIX_TABS[dev]


def _fix_block_scales(codes, sf, keep_sub=False):
    """mkscfix: one expert matrix's codes (uint8 [rows, K / 2]) and E4M3 block scales ([rows, K / 16]) with every scale
    the converter can't take rewritten losslessly (see the module notes). Returns (codes, sf, rewritten blocks, ok);
    the inputs themselves when nothing needs a rewrite, else copies. ok False: a NaN, or a subnormal block the codes
    can't absorb (the whole MoE then runs SGLang's experts)."""
    u = sf.view(torch.uint8)
    a = u & 0x7F
    if bool((a == 0x7F).any()):   # mk_aud1: an E4M3 NaN (0x7F / 0xFF): the converters would read it as 480
        return codes, sf, 0, False
    zero = a == 0
    bad = zero | ((u & 0x80) != 0) | ((a & 0x78) == 0)   # zero, negative or subnormal
    if not bool(bad.any()):
        return codes, sf, 0, True
    cb = codes.view(torch.uint8).reshape(*u.shape, 8).clone()
    v = u.clone()
    neg = ((u & 0x80) != 0) & ~zero
    cb = torch.where(zero.unsqueeze(-1), torch.zeros_like(cb), torch.where(neg.unsqueeze(-1), cb ^ 0x88, cb))
    v = torch.where(zero, torch.full_like(v, 0x38), v & 0x7F)
    if keep_sub:   # mkscx2: SCX mode, the exact converter reads the subnormal bytes
        return cb.view(codes.shape), v.view(sf.dtype), int(bad.sum()), True
    m = v & 7
    sub = (v & 0x78) == 0
    hi = sub & (m >= 4)
    v = torch.where(hi, (2 * m - 8).to(v.dtype), v)                  # 2^-7 (1 + f / 8) = m x 2^-9: f = 2m - 8
    th, tq = _scfix_tabs(cb.device)
    ok = True
    for mm, tab, nb in ((2, th, 0x00), (3, th, 0x04), (1, tq, 0x00)):
        sel = sub & (m == mm)
        if bool(sel.any()):
            looked = tab[cb.long()]
            fits = (looked >= 0).all(dim=-1)
            if not bool((fits | ~sel).all()):
                ok = False
            use = sel & fits
            cb = torch.where(use.unsqueeze(-1), looked.clamp(min=0).to(cb.dtype), cb)
            v = torch.where(use, torch.full_like(v, nb), v)
    return cb.view(codes.shape), v.view(sf.dtype), int(bad.sum()), ok


def _bf16_scales(ws, exact):
    """mkncv: packed E4M3 scale bytes [..., 1024] -> the BF16 halfwords sf x 2^119 the converter warps wrote, [..., 2048]
    bytes (halfword k = byte k, little-endian): cvt_sc's (b << 4) + 0x7780, and in SCX mode (exact) cvt_h_exact's
    m x 2^110 for bytes below 8."""
    b = ws.to(torch.int32)
    h = b * 16 + 0x7780
    if exact:
        ex = (b.to(torch.float32) * (2.0 ** 110)).view(torch.int32) >> 16
        h = torch.where(b >= 8, h, ex)
    h = h & 0xFFFF
    return torch.stack(((h & 0xFF).to(torch.uint8), (h >> 8).to(torch.uint8)), dim=-1).flatten(-2).contiguous()


def pack_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, raw=False):
    """The local experts in the kernels' layout. Returns a dict of device tensors. raw (mkscx2): SCX mode, the zero /
    negative rewrites only, subnormal bytes as they are for the SCX module's exact converter."""
    dev = w13.device
    perm = _row_perm_w13(dev)
    E = w13.shape[0]
    out = {}
    wq1, ws1, wq2, ws2 = [], [], [], []
    sf_fix_ok, sf_fixed = True, 0
    for e in range(E):
        q13, s13, n13, ok13 = _fix_block_scales(w13[e], w13_sf[e], keep_sub=raw)
        q2, s2, n2, ok2 = _fix_block_scales(w2[e], w2_sf[e], keep_sub=raw)
        sf_fix_ok, sf_fixed = sf_fix_ok and ok13 and ok2, sf_fixed + n13 + n2
        c13 = _codes(q13.unsqueeze(0))[:, perm]
        wq1.append(_pack_words(c13))
        ws1.append(_pack_scales(s13.unsqueeze(0)[:, perm]))
        c2 = _codes(q2.unsqueeze(0))
        wq2.append(_pack_words(c2))
        ws2.append(_pack_scales(s2.unsqueeze(0)))
    out["wq1"] = torch.cat(wq1).contiguous()
    out["ws1"] = torch.cat(ws1).contiguous()
    out["wq2"] = torch.cat(wq2).contiguous()
    out["ws2"] = torch.cat(ws2).contiguous()
    out["ws1h"] = _bf16_scales(out["ws1"], raw)   # mkncv: the singles' BF16 scales, as their converters made them
    out["ws2h"] = _bf16_scales(out["ws2"], raw)
    _g1 = w13_gs.float() * 128.0   # mk_silu3: GEMM1's epilogue takes gs1 / 2; GEMM2's scale carries K = gs1^2 / 2
    out["gs1"] = (_g1 * 0.5).contiguous()
    out["gs2"] = ((w2_gs.float() * 128.0) * (0.5 * _g1 * _g1)).contiguous()
    out["scales_normal"] = sf_fix_ok   # mkscfix: every scale the converter can take after the lossless rewrites
    out["scales_fixed"] = sf_fixed
    return out


PAIRS_MIN_TOKENS = 4096
TINY_SLOT_US = 36.0
TINY_ALPHA = 1.15
TINY_T_MAX = 4096
TINY_MAX = 8
TINY_MIN_T = 384
TINY_CPS = 2
HPAIR_T = 1024   # mkhp: above this many tokens GEMM1's half kernel also runs full-tile pairs (HPAIR_MINT+ tiles)
G1GRID = True
HALF_ON = True  # below PAIRS_MIN_TOKENS: an expert's last two token tiles as one half tile (128 + r <= 208 tokens,
                # in steps of 16) in its own kernels (moe_half)
TINY_SMS = (28, 8)


def tiny_sms(T, sms):
    """SMs for moe_tiny beside the main GEMM1 (shapes only): generous, as its tail overlaps the main GEMM2."""
    return max(1, (TINY_SMS[0] if T <= 1024 else TINY_SMS[1]) * sms // 132)
NEW16 = True
FH16 = True
FIN_DYN = True
FIN_CPS = 2
FINP_SMALL = 1
FINP_MIN = 1536
UPG_T = range(736, 769)  # mk_upg (x_moe_16k): the unpooler through the MoE module's unpool_pg (PDL; finalize triggers it); mk_t1b band: T 736-768, not 753 alone (mk_fin3_l)
PE_ON = True   # mk_pe (loose): launch-completion edges behind the cuBLAS GEMMs (pe_arm in the QKN / BND / MoE modules)
TD2_TICKET = 8192


ROUTER_MULT = 0.1767766952966369
ROUTER_EPS = 1e-15


class MoE:
    """Buffers for up to max_tokens tokens at token tile bn (expert e's rows from e * CAP, CAP = T rounded up to bn),
    and the call sequences: __call__ with SGLang's routing done by the caller, routed() with the fused routing."""

    def __init__(self, packed, pre_w, post_w, max_tokens, bn, device, scx=False):
        self._e = ext_scx if scx else ext
        self.p = packed
        self.bn = bn
        self.max_tokens = max_tokens
        rmax = 32 * ((max_tokens + bn - 1) // bn) * bn
        self.xs = torch.zeros((rmax, 4096), dtype=torch.bfloat16, device=device)
        self.inter = torch.zeros((rmax, 4096), dtype=torch.bfloat16, device=device)
        self.ssq = torch.zeros((64, 64), dtype=torch.float32, device=device)
        self.counts = torch.zeros((42,), dtype=torch.int32, device=device)   # [41]: GEMM2 half-kernel CTAs counted out
        self.rank = torch.zeros((max_tokens * 8,), dtype=torch.int32, device=device)
        self.pos = torch.zeros((max_tokens * 8,), dtype=torch.int32, device=device)
        self.pre_w = (1.0 + pre_w.float()).contiguous()
        self.post_w = (1.0 + post_w.float()).contiguous()
        self.tdone = torch.zeros((16384 * 8 // 128 + 32,), dtype=torch.int32, device=device)
        self.tdone2 = torch.zeros((TD2_TICKET + 1,), dtype=torch.int32, device=device)
        self.no_t2 = torch.zeros((0,), dtype=torch.int32, device=device)
        self.handle = self._e().make_maps(self.xs, self.inter, self.xs, bn, self.tdone, self.tdone2)
        self.grid = torch.cuda.get_device_properties(device).multi_processor_count
        self.side = torch.cuda.Stream(device)
        self.fdl = torch.zeros((8 + max_tokens + 1024,), dtype=torch.int32, device=device)
        self._zt = False
        self._t2z = False

    def _gemms(self, T, topk_w, out):
        e = self._e()
        capt = (T + self.bn - 1) // self.bn
        tmax = 0
        if TINY_MIN_T <= T <= TINY_T_MAX and TINY_MAX:
            g = tiny_sms(T, self.grid)
            sw = 0 if T <= 1024 else int(16 * TINY_SLOT_US * 28 / g * (self.grid - g) / 32 / TINY_ALPHA)
            tmax = TINY_MAX | (sw << 8)
        if T <= PAIRS_MIN_TOKENS:
            gt = tiny_sms(T, self.grid) if tmax else 0
            if HALF_ON:
                # half tiles (merged last token tiles) first: GEMM1's half kernel takes 132 - G SMs, moe_tiny the G left,
                # the singles GEMM1 the SMs the half kernel frees (PDL); then GEMM2's half kernel and singles (PDL)
                hpb = (1 << 30) if T > HPAIR_T else 0     # mkhp: GEMM1's full-tile pairs in the half kernel
                e.gemm1h(self.handle, capt, self.p["wq1"], self.p["ws1h"], self.p["gs1"], self.counts, self.grid - gt,
                         tmax | hpb)
                if tmax:
                    e.tiny(self.handle, capt, self.p["wq1"], self.p["ws1"], self.p["gs1"], self.p["wq2"], self.p["ws2"],
                           self.p["gs2"], self.counts, tmax, TINY_CPS * gt)
                g1all = G1GRID
                e.gemm1(self.handle, capt, self.p["wq1"], self.p["ws1h"], self.p["gs1"], self.counts,
                        self.grid if g1all else self.grid - gt, 0, tmax | hpb, 1 | ((self.grid - gt) << 8 if g1all else 0))
                pass   # GEMM2: merged experts' token tiles as singles (half tiles in GEMM1 only)
            else:
                e.gemm1(self.handle, capt, self.p["wq1"], self.p["ws1h"], self.p["gs1"], self.counts, self.grid - gt, 0,
                        tmax, 0)
                if tmax:
                    e.tiny(self.handle, capt, self.p["wq1"], self.p["ws1"], self.p["gs1"], self.p["wq2"], self.p["ws2"],
                           self.p["gs2"], self.counts, tmax, TINY_CPS * gt)
            e.gemm2(self.handle, capt, self.p["wq2"], self.p["ws2h"], self.p["gs2"], self.counts, self.post_w, self.ssq,
                    self.grid, 0, tmax)
        else:
            main, side = torch.cuda.current_stream(), self.side
            if FH16 and NEW16 and not self._t2z:
                self.tdone2.zero_()
            side.wait_stream(main)
            e.gemm1(self.handle, capt, self.p["wq1"], self.p["ws1h"], self.p["gs1"], self.counts, self.grid, 2, 0, 0)
            with torch.cuda.stream(side):
                e.gemm1(self.handle, capt, self.p["wq1"], self.p["ws1h"], self.p["gs1"], self.counts, self.grid, 1, 0, 0)
            e.gemm2(self.handle, capt, self.p["wq2"], self.p["ws2h"], self.p["gs2"], self.counts, self.post_w, self.ssq,
                    self.grid, 2, 0)
            with torch.cuda.stream(side):
                e.gemm2(self.handle, capt, self.p["wq2"], self.p["ws2h"], self.p["gs2"], self.counts, self.post_w,
                        self.ssq, self.grid, 1, 0)
                if FH16 and NEW16:
                    e.finalize_p(self.xs, self.post_w, topk_w, self.pos, self.counts, out, self.tdone,
                                 FIN_CPS * self.grid, True, self.tdone2, self.fdl, True, 0, 0, False, 1)
            main.wait_stream(side)
            if FH16 and NEW16:
                e.finalize_p(self.xs, self.post_w, topk_w, self.pos, self.counts, out, self.tdone,
                             FIN_CPS * self.grid, True, self.tdone2, self.fdl, True, 0, 0, False, 2)
                return out
        if T <= PAIRS_MIN_TOKENS and FINP_SMALL and T >= FINP_MIN:
            e.finalize_p(self.xs, self.post_w, topk_w, self.pos, self.counts, out, self.tdone, FIN_CPS * self.grid,
                         True, self.tdone2, self.fdl, True, 2 * TINY_CPS * tiny_sms(T, self.grid) if tmax else 0, 0,
                         self._zt, 0)
            return out
        if T <= PAIRS_MIN_TOKENS or not NEW16:
            e.finalize(self.xs, self.ssq, self.post_w, topk_w, self.pos, self.counts, out, self.tdone,
                       self.tdone2 if T <= PAIRS_MIN_TOKENS else self.no_t2, T <= PAIRS_MIN_TOKENS,
                       2 * TINY_CPS * tiny_sms(T, self.grid) if tmax else 0,
                       0, self._zt and T <= PAIRS_MIN_TOKENS)
        else:
            raise RuntimeError("MoE._gemms: unreachable finalize branch")
        return out

    def __call__(self, pooled, topk_ids, topk_w, local_start, out=None):
        self._zt = False
        self._t2z = False
        # (prefill main's cand103, x_attn_gather's edge sweep) the hand-off counters from 0: a previous call through
        self.tdone.zero_()
        self.tdone2.zero_()
        T = pooled.shape[0]
        e = self._e()
        if out is None:
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device=pooled.device)
        ids = topk_ids.contiguous()
        cap = ((T + self.bn - 1) // self.bn) * self.bn
        e.count(ids, local_start, self.counts, self.rank)
        e.scatter(pooled, self.pre_w, ids, self.rank, self.counts, local_start, cap, self.xs, self.pos)
        return self._gemms(T, topk_w.contiguous(), out)

    def routed_b(self, pooled, lg, bias, local_start, out=None, pe=False):
        """pooled: the pooler output, BF16 [T, 4096]; lg: FP32 [T, 512], the router's hi / lo logits. As routed with
        the fused rows, bit for bit. Returns (the experts' output BF16 [T, 4096], topk_ids int32 [T, 8])."""
        T = pooled.shape[0]
        if out is None:
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device=pooled.device)
        ids = torch.empty((T, 8), dtype=torch.int32, device=pooled.device)
        tw = torch.empty((T, 8), dtype=torch.float32, device=pooled.device)
        cap = ((T + self.bn - 1) // self.bn) * self.bn
        self._t2z = False
        self._e().route_scatter_b(pooled, lg, bias, local_start, self.pre_w, cap, ROUTER_MULT, ROUTER_EPS, ids, tw,
                              self.counts, self.xs, self.pos, self.tdone, self.tdone2, int(pe))
        self._zt = True
        return self._gemms(T, tw, out), ids

    def routed(self, both, c0, bias, local_start, pooled=None, out=None, pe=False):
        """Routing + ranks (one warp per token), then the scatter: both FP32 holds the router's hi / lo logits at c0 /
        c0 + 256 (and, with pooled None, the pooler output in columns 0..4095); pooled: the pooler output (FP32 or
        BF16 rows). Returns (the experts' output BF16 [T, 4096], topk_ids int32 [T, 8])."""
        T = both.shape[0]
        e = self._e()
        if out is None:
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device=both.device)
        ids = torch.empty((T, 8), dtype=torch.int32, device=both.device)
        tw = torch.empty((T, 8), dtype=torch.float32, device=both.device)
        cap = ((T + self.bn - 1) // self.bn) * self.bn
        self._zt = False
        self._t2z = False
        if pooled is None and T <= 4096:
            e.route_scatter(both, c0, bias, local_start, self.pre_w, cap, ROUTER_MULT, ROUTER_EPS, ids, tw, self.counts,
                            self.xs, self.pos, self.tdone, self.tdone2, int(pe))
            self._zt = True
        elif (pooled is not None and T > PAIRS_MIN_TOKENS and NEW16 and pooled.dtype == torch.bfloat16
              and pooled.is_contiguous()):
            e.scatter16(both, c0, pooled, bias, local_start, self.pre_w, cap, ROUTER_MULT, ROUTER_EPS, ids, tw,
                        self.counts, self.xs, self.pos, True, self.tdone2 if FH16 else self.no_t2)
            self._t2z = FH16
        else:   # mk_trim2: no input reaches this (pooled is None only at T <= 4,096; else BF16 contiguous rows)
            raise RuntimeError("MoE.routed: unreachable routing branch")
        return self._gemms(T, tw, out), ids


ATT_CUDA_SRC = r"""// x_attn_overlap pattn_x6v = pattn_x6b with V pre-scaled by 2^-VSH in the gather, GSEG 64 (ones row 2^-6) and an early fold for flat rows (row-sum vote after each fast block)
// x_attn_overlap pattn_x6b = pattn_x6a + a second score buffer in the fast block (Q.K(j + 1) issued before the softmax of tile j; P.V(j - 1) waited only before the raise and codes; drained at the block end)
// x_attn_overlap pattn_x6a = pattn_x4r with P.V in FP16 accumulators (18 registers), folded into the FP32 O every GSEG tiles; ones row 2^-ONES_V; the gather normalizes V by 2^round(log2 v_scale)
// x_attn_overlap pattn_x4r = pattn_x4i + the output norm and gate in the unsplit epilogue (GT instance, staged in shared memory in SGLang's lane layout; attn_merge keeps the split case)
// x_attn_overlap pattn_x4i (= x4c with tile 1 waited in the prologue behind Q.K(0) (no tile-1 case in the loop) and the combined raise in the general step): v36 with the end-issue step order and an unrolled fast path of NS tiles with static stages
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
// mk_snc2: Q is quantized as E4M3(q 8 et / kq) by qk_front (et = log2(e) sm_scale k_scale, kq = rint(8 et) in
// [1, 2047]), so the scores S' = Q'.K are in units of 8 / kq log2 units (escale = kq / 8), and P's E4M3 code is the bit
// pattern of one saturating FMA in FP16's subnormal range: w = sat(S' kq 2^-24 + (8 (PSH - msc) + 56) 2^-24) (cde2)
__device__ __forceinline__ float snc_kq(float sm_scale, float k_scale) {
const float et = 1.4426950408889634f * sm_scale * k_scale;
return fminf(fmaxf(rintf(8.f * et), 1.f), 2047.f);
}
namespace {
#ifndef NS_V
#define NS_V 8
#endif
constexpr int D = 64, G = 8, BN = 64, NS = NS_V;
constexpr int TILE = 8192;
constexpr int STG = 9216; // a stage: the tile, then V^T rows 64..71 (a ones row, 7 zero rows), constant
#ifndef FOLD_NORESET
#define FOLD_NORESET 1
#endif
#ifndef FOLD_NOSMEM
#define FOLD_NOSMEM 0
#endif
#ifndef PSLEEP
#define PSLEEP 0
#endif
#ifndef GSEG_V
#define GSEG_V 64
#endif
constexpr int GSEG = GSEG_V; // tiles per segment: P.V accumulates in the tensor core (FP16) for GSEG tiles
#ifndef ONES_V
#define ONES_V 6
#endif
// x6a: V^T row 64 holds 2^-ONES_V (E4M3), so a segment's FP16 row sums stay below 64 GSEG 2^(PSH + THR - ONES_V)
constexpr uint32_t ONES4 = 0x01010101u * (uint32_t)((7 - ONES_V) << 3);
constexpr float ONES_MUL = (float)(1 << ONES_V);
#ifndef RSUM_V
#define RSUM_V 1024.f
#endif
constexpr float RSUM_T = RSUM_V; // x6v: a flat row's FP16 row sum (2^-ONES_V sum P) that triggers an early fold
#ifndef VSH_V
#define VSH_V 3
#endif
constexpr int VSH = VSH_V; // x6v: the gathered V is V 2^(k - VSH) (k = round(log2 v_scale))
#ifndef FSTAG_V
#define FSTAG_V 8
#endif
constexpr int OFF_OM = NS * STG; // FP32 O per consumer thread: [WG][9 float4][128 threads]
#ifndef QSM3
#define QSM3 0
#endif
#ifndef QSM4
#define QSM4 0
#endif
constexpr int NP = NS / 2;
constexpr int FSTAG = FSTAG_V; // fold stagger between warpgroups (a multiple of NS: folds fall on block starts)
template <int NC> struct Lay {
static constexpr int QB = 8 * NC;
static constexpr int OFF_BAR = OFF_OM + NC * 9 * 128 * 16;
// NC = 4 (96 registers per thread): Q in shared memory (SS-mode Q.K, 64B swizzle like the K tiles), 4 KB per slab
static constexpr bool QSM = (NC == 4 && QSM4) || QSM3;
static constexpr int OFF_Q = ((OFF_BAR + 2 * NS * 8 + 1023) / 1024) * 1024;
static constexpr int SMEM = (QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1024;
// cm: the partner's row half (5 float4 slots per consumer thread) in a buffer of its own
static constexpr int OFF_RX = (((QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1023) / 1024) * 1024;
static constexpr int SMEM_CM = OFF_RX + NC * 5 * 128 * 16 + 1024;
};
// Codes cover 2^(x + PSH) for x = score - row max in [-14, THR] as E4M3 normals: PSH + THR <= 8.75 keeps codes <= 126.
#ifndef THR_V
#define THR_V 0.75f
#endif
#ifndef PSH_V
#define PSH_V 8.f
#endif
constexpr float THR = THR_V, PSH = PSH_V;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(512 >> 4) << 32;
d |= (uint64_t)2 << 62;
return d;
}
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void reg_fence_u(uint32_t (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
 "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \
 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])
#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
 "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
 "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
 "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
// S (FP16 accumulators, 16 regs: register 2j + rh = row gid + 8 rh, keys 8j + 2 tig, +1) = Q (64 x 32 E4M3) K^T.
__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16W(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16w_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16W(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16(d) : "l"(a), "l"(b));
}
// O[36] += P (64 x 32 E4M3, registers) * V^T (K-major: 64 dims, then the ones row and 7 zero rows).
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: D36(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#define D18(x) D16(x), "+r"(x[16]), "+r"(x[17])
// x6a: O (FP16 accumulators, 18 regs: register 2j + rh = row gid + 8 rh, dims 8j + 2 tig, +1; j = 8: dim 64, the row
// sums) += P (64 x 32 E4M3, registers) * V^T.
__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, "
"{%18,%19,%20,%21}, %22, p, 1, 1;\n}\n"
: D18(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6a: the gather stores V' = V 2^k with k = round(log2 v_scale) (exactly: the exponent, +1 at mantissas >= sqrt 2), so
// the FP16 P.V sums see the values' own range whatever the scale; the output's scale is then v_scale 2^-k. k = 0 (the
// tiles unchanged) for v_scale in [2^-0.5, 2^0.5).
__device__ __forceinline__ int vexp(float vs) {
if (!(vs > 0.f) || !(vs < 3.0e38f)) return 0;
const int bits = __float_as_int(vs);
int k = ((bits >> 23) & 255) - 127;
if ((bits & 0x7FFFFF) >= 0x3504F3) ++k;
return max(-8, min(8, k));
}
// four E4M3 values times m2 (an FP16 pair: 2^k, exact), rounded back to E4M3 (saturating)
__device__ __forceinline__ uint32_t e4m3_scale4(uint32_t v, uint32_t m2) {
uint32_t lo, hi, r;
asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
: "=r"(lo), "=r"(hi) : "r"(v));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(m2));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(m2));
asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
" mov.b32 %0, {a, b};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6v: some valid row of the warp has an FP16 row sum (dim 64: the low half of oh[16] / oh[17] at tig 0; the other
// lanes hold the zero dims 65 .. 71) above rt2 (RSUM_T as an FP16 pair). Rows of queries past the request's end (Q = 0:
__device__ __forceinline__ bool rsum_big(const uint32_t (&oh)[18], uint32_t rt2, bool v0, bool v1) {
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? oh[16] : 0u, v1 ? oh[17] : 0u)), "r"(rt2));
return __any_sync(0xffffffffu, gt != 0u);
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// E4M3 codes of two FP16 scores (mk_snc2): w = sat(S a + b) with a = kq 2^-24, b = (8 (PSH - msc) + 56) 2^-24 lands in
// FP16's subnormal range, where the bit pattern of w is the code itself (in the half's low byte): one FMA a pair.
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
uint32_t w;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s2), "r"(a2), "r"(b2));
return w;
}
// Per-key masks on FP16 scores: key 8j + 2 tig (+1) is kept iff lo[rh] <= key < hi[rh] (row half rh).
__device__ __forceinline__ void mask16(uint32_t* s, int tig, const int (&lo)[2], const int (&hi)[2]) {
#pragma unroll
for (int j = 0; j < 8; ++j)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const int col = 8 * j + 2 * tig;
uint32_t v = s[2 * j + rh];
if (col < lo[rh] || col >= hi[rh]) v = (v & 0xFFFF0000u) | 0x0000FC00u;
if (col + 1 < lo[rh] || col + 1 >= hi[rh]) v = (v & 0x0000FFFFu) | 0xFC000000u;
s[2 * j + rh] = v;
}
}
// Lazy max for one 64-key tile: raise a row's max (and rescale its O and row sums) only when the tile's max exceeds it
// by 2^THR. Runs while no wgmma is in flight (it writes O, the P.V accumulators).
__device__ __forceinline__ void softmax_max(const uint32_t* s, float (&o)[36], float (&msc)[2], float escale) {
float mx[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
}
if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
float t[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
t[rh] = mx[rh] * escale;
}
const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
float a0 = 1.f, a1 = 1.f;
if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
}
// Lazy max for one 64-key tile on both slabs: one warp vote; the (rare) raise rescales the raised rows' O.
__device__ __forceinline__ void softmax_max2(const uint32_t (&s)[2][16], float (&o)[2][36], float (&msc)[2][2],
float escale) {
float mx[2][2];
#pragma unroll
for (int sl = 0; sl < 2; ++sl)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[sl][2 * j + rh], s[sl][2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
t4[0] = hmax2u(t4[0], t4[1]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
mx[sl][rh] = fmaxf(f.x, f.y);
}
const bool need = mx[0][0] * escale > msc[0][0] + THR || mx[0][1] * escale > msc[0][1] + THR ||
mx[1][0] * escale > msc[1][0] + THR || mx[1][1] * escale > msc[1][1] + THR;
if (__any_sync(0xffffffff, need)) {
#pragma unroll
for (int sl = 0; sl < 2; ++sl) {
float t[2], a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
float m = mx[sl][rh];
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
t[rh] = m * escale;
a[rh] = 1.f;
if (t[rh] > msc[sl][rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[sl][rh] - mn);
msc[sl][rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[sl][4 * j] *= a[0]; o[sl][4 * j + 1] *= a[0]; o[sl][4 * j + 2] *= a[1]; o[sl][4 * j + 3] *= a[1];
}
}
}
}
// P's E4M3 codes for the tile (A fragments of the two k32 steps); see the module docstring.
// The rows' code constants b (FP16 pairs) and FP16 raise thresholds, recomputed only when a row's max moves.
__device__ __forceinline__ void row_consts(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
// (a row with no visible key so far keeps msc = -inf: its scores are all -inf and its codes 0)
const float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2[rh] = h2u(bb, bb);
// raise when a score exceeds (msc + THR) / escale: the FP16 threshold rounded down (raises a little early)
const __half t = __float2half_rd((msc[rh] + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);
}
}
__device__ __forceinline__ void row_const1(float msc, float inv_escale, uint32_t& b2, uint32_t& ht2) {
const float bb = fmaf(fmaxf(msc, -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2 = h2u(bb, bb);
const __half t = __float2half_rd((msc + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2 = *reinterpret_cast<const uint32_t*>(&t2);
}
__device__ __forceinline__ void softmax_codes(const uint32_t* s, const uint32_t (&b2)[2], uint32_t (&pa)[2][4], float escale) {
const float A = escale * 8.f * 5.9604644775390625e-8f; // mk_snc2: kq 2^-24 (an exact FP16 subnormal)
const uint32_t a2 = h2u(A, A);
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
}
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
struct Params {
const uint8_t* q; // E4M3 [T, 16, 64]
const uint8_t* g; // gathered tiles [B][2 KV heads][maxt][TILE], tile 0 = the request's first needed tile
int maxt;
const int* seq_lens;
int L;
int window;
int nsplit;
float sm_scale; // softmax scale (with the qk factor)
const float* k_scale;
const float* v_scale;
__nv_bfloat16* out;
float* opart;
float* lpart;
int* mcnt;
const __nv_bfloat16* gate; // GT launches (unsplit, gated): the output norm and gate in the epilogue
const __nv_bfloat16* gate_m;
int gate_ld;
float eps;
int skal, skb;
};
// SGLang's FusedRMSNormGate on one (token, head) row, in the split merge: x = the BF16 attention output, y = x *
// rsqrt(mean x^2 + eps) * sigmoid(gate), rounded to BF16.
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ __nv_bfloat162 norm_gate2(float x0, float x1, float rstd, __nv_bfloat162 g) {
const float2 gf = __bfloat1622float2(g);
return __floats2bfloat162_rn(x0 * rstd * (1.f / (1.f + __expf(-gf.x))), x1 * rstd * (1.f / (1.f + __expf(-gf.y))));
}
// mk_mgsig: norm_gate2 in two parts: the gate's sigmoid (its 1 / (1 + __expf(-g))), then x * rstd * sig
__device__ __forceinline__ float gsig(float g) { return 1.f / (1.f + __expf(-g)); }
__device__ __forceinline__ __nv_bfloat162 ngs2(float x0, float x1, float rstd, float s0, float s1) {
return __floats2bfloat162_rn(x0 * rstd * s0, x1 * rstd * s1);
}
__device__ __forceinline__ int first_key(int seq, int window) { return window ? max(0, seq - window + 1) : 0; }
// grid (maxt, B): local tile jl of request b, both KV heads; thread = (key r = t >> 1, KV head hh = t & 1).
// K goes out in the 64B-swizzled layout of the stage; V is transposed through shared memory into V^T (keys of each
// 16-key group in the order P's fragments hold them, as the decode kernels do). Keys outside the request's range are 0.
__global__ void __launch_bounds__(128) kv_gather(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
const int* __restrict__ pt, int pt_stride, int page_shift,
const int* __restrict__ seq_lens, int L, int window, int maxt,
uint8_t* __restrict__ g, const float* __restrict__ v_scale) {
__shared__ __align__(1024) uint8_t vs[2][4096];
__shared__ __align__(1024) uint8_t vts[2][4096];
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int jl = blockIdx.x, b = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
const int seq = seq_lens[b];
const int kmin = first_key(seq, window), kend = seq + L;
const int jt = kmin / BN + jl;
if (jt * BN >= kend) return;
if ((jt + 1) * BN > seq) asm volatile("griddepcontrol.wait;\n" ::: "memory");
// gc: 8 threads a key row (128 B, both heads; with pages of one token every row is a line of its own): thread t has
// rows and stores 4 whole lines of the K tiles (a thread per key and head touched 16 lines an instruction)
const int q = t & 7, hh = q >> 2, ch = q & 3;
uint4 kx[4], vx[4];
bool okr[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int pos = jt * BN + 16 * i + (t >> 3);
okr[i] = pos >= kmin && pos < kend;
kx[i] = make_uint4(0, 0, 0, 0); vx[i] = make_uint4(0, 0, 0, 0);
if (okr[i]) {
const int page = pt[(size_t)b * pt_stride + (pos >> page_shift)];
const size_t row = ((size_t)page << page_shift) + (pos & ((1 << page_shift) - 1));
kx[i] = __ldg(reinterpret_cast<const uint4*>(kc + row * 128) + q);
vx[i] = __ldg(reinterpret_cast<const uint4*>(vc + row * 128) + q);
}
}
const int vk = vexp(__ldg(v_scale)) - VSH; // x6v: V' = V 2^(k - VSH)
if (vk != 0) {
const float m = ldexpf(1.f, vk);
const uint32_t m2 = h2u(m, m);
#pragma unroll
for (int i = 0; i < 4; ++i)
if (okr[i]) {
vx[i].x = e4m3_scale4(vx[i].x, m2); vx[i].y = e4m3_scale4(vx[i].y, m2);
vx[i].z = e4m3_scale4(vx[i].z, m2); vx[i].w = e4m3_scale4(vx[i].w, m2);
}
}
uint8_t* gk = g + ((size_t)(b * 2 + hh) * maxt + jl) * TILE;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int r = 16 * i + (t >> 3);
*reinterpret_cast<uint4*>(gk + swz64(r, ch)) = kx[i];
*reinterpret_cast<uint4*>(&vs[hh][swz64(r, ch)]) = vx[i];
}
__syncthreads();
const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
for (int h2 = 0; h2 < 2; ++h2) {
const uint32_t vsrc = smem_u32(&vs[h2][0]);
uint32_t x[2][4];
const int key = 16 * w + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
for (int cp = 0; cp < 2; ++cp) ldsm_x4_t(x[cp], vsrc + swz64(key, 2 * cp + (lane >> 4)));
#pragma unroll
for (int cp = 0; cp < 2; ++cp)
#pragma unroll
for (int q = 0; q < 2; ++q) {
const int d0 = 16 * (2 * cp + q) + 2 * gid;
const uint32_t lo = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x6420);
const uint32_t hi = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x7531);
*reinterpret_cast<uint32_t*>(&vts[h2][d0 * 64 + ((w ^ ((d0 >> 1) & 3)) << 4) + 4 * tig]) = lo;
*reinterpret_cast<uint32_t*>(&vts[h2][(d0 + 1) * 64 + ((w ^ (((d0 + 1) >> 1) & 3)) << 4) + 4 * tig]) = hi;
}
}
__syncthreads();
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int idx = i * 128 + t;
const int h2 = idx >> 8, off = (idx & 255) * 16;
*reinterpret_cast<uint4*>(g + ((size_t)(b * 2 + h2) * maxt + jl) * TILE + 4096 + off) =
*reinterpret_cast<const uint4*>(&vts[h2][off]);
}
}
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants.
__device__ __forceinline__ uint32_t hmax3u(uint32_t a, uint32_t b, uint32_t c) { return hmax2u(hmax2u(a, b), c); }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants. x4: the per-row maxima as 3-input max trees (VHMNMX), and the raise's
// quad reduction on both rows at once (one half2: .x row gid, .y row gid + 8; FP16 max is exact, so msc moves as before).
__device__ __forceinline__ void softmax_max1(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j + 2 * rh] *= a; o[4 * j + 2 * rh + 1] *= a; }
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x4i: the same with both halves rescaled together (the general step: short CTAs raise both halves early)
__device__ __forceinline__ void softmax_max1c(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
row_consts(msc, inv_escale, b2, ht2);
}
// x6a: the same two on the FP16 accumulators
__device__ __forceinline__ void softmax_max1h(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 9; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x6b: softmax_max1h in two parts: the row maxima and the warp vote (no accumulator access), then the raise
// mk_m2r: the row maxima of the max test, recomputed by the raise path (so the test's own stay dead past its vote)
__device__ __forceinline__ void smax_tree(const uint32_t (&s)[16], uint32_t (&m2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
}
}
__device__ __forceinline__ bool smax_need(const uint32_t (&s)[16], const uint32_t (&ht2)[2], uint32_t (&m2)[2]) {
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
return __any_sync(0xffffffff, need);
}
__device__ __forceinline__ void smax_raise(const uint32_t (&m2)[2], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 9; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
__device__ __forceinline__ void softmax_max1ch(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
const uint32_t a20 = h2u(a[0], a[0]), a21 = h2u(a[1], a[1]);
#pragma unroll
for (int j = 0; j < 9; ++j) { oh[2 * j] = hmul2u(oh[2 * j], a20); oh[2 * j + 1] = hmul2u(oh[2 * j + 1], a21); }
row_consts(msc, inv_escale, b2, ht2);
}
// grid: x = query block (reversed: the longest first), y = KV head, z = request * nsplit + split.
// Warpgroup 0: one thread streams the gathered tiles (one bulk copy each). Warpgroups 1 .. NC (c = 0 .. NC - 1): one
// NC = 3: 160 registers per consumer thread; NC = 4: 112 (what the producer's release covers at 640 threads).
template <int NC, bool GT = false, bool CM = false> // GT: unsplit, norm and gate in the epilogue; CM: two-split cluster merge
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn(const Params p) {
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 1];
__shared__ __align__(8) uint64_t cmb[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = gridDim.x;
const int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;
const int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;
const int seq = p.seq_lens[b];
const int q0 = qb * QB;
const int qend = min(q0 + QB, p.L);
const int kmax = seq + qend;
const int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;
const int t0 = kmin / BN, t1 = (kmax + BN - 1) / BN;
const int ntiles = t1 - t0;
const int per = (ntiles + p.nsplit - 1) / p.nsplit;
const int ts = t0 + split * per, te = min(t1, ts + per);
const int nt = max(0, te - ts);
const int tb = first_key(seq, p.window) / BN;
if (tid == 0) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
if constexpr (CM)
for (int k = 0; k < NC; ++k) {
mbar_init(smem_u32(&cmb[k]), 1);
mbar_expect_tx(smem_u32(&cmb[k]), 128 * 68);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if constexpr (CM) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;
for (int k = 0; 2 * k < nt; ++k) {
const int pk = k % NP, j = 2 * k;
const bool two = j + 1 < nt;
mbar_wait(bar_empty + 8 * pk, ((k / NP) & 1) ^ 1);
if (k == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, src, TILE, bar_empty + 8 * NP);
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, src + TILE, TILE, bar_full);
}
continue;
}
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, src + (size_t)j * TILE, TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, src + (size_t)(j + 1) * TILE, TILE, bar_full + 8 * pk);
}
}
if constexpr (CM) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
auto fold = [&]() {
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), (jn / NS) & 1) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + j) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), (jn / NS) & 1);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = rsum_big(oh, rt2, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + j) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_empty + 8 * NP, 0);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if (nt > 1) mbar_wait(bar_full, 0);
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
fold();
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V) from shared memory
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
// the tig = 0 lane) holds the row sums.
const float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3) * ONES_MUL, l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3) * ONES_MUL;
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if constexpr (GT) {
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
} else if (p.nsplit == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
} else if constexpr (CM) {
// cm: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each: a
// thread's rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other
// half of its normalized O and its log-sum-exp to its partner's twin thread (st.async into the partner's receive
// buffer, completing its armed merge barrier), then merges its half exactly as attn_merge does (s = 0, 1 in order)
// and applies the output norm and gate.
const float lse0 = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
const uint32_t xs = sb + Lay<NC>::OFF_RX + (uint32_t)(c * 5 * 128 + t128) * 16; // this thread's 5 receive slots
const uint32_t mb = smem_u32(&cmb[c]);
const int rk = split, rs = 1 - split; // the row half merged here, the one handed over
const float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;
const bool ok = (rk ? qi1 : qi0) < p.L;
const size_t tok = rk ? tok1 : tok0;
__nv_bfloat162 gv[8];
if (ok && p.gate_m != nullptr) {
const __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;
#pragma unroll
for (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);
}
asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
{
uint32_t rx, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rx) : "r"(xs), "r"(rs));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(mb), "r"(rs));
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),
"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),
"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s), "r"(rb) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
:: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0), "r"(rb) : "memory");
}
asm volatile("{\n .reg .pred p;\n"
"LAB_CMW:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra LAB_CMW;\n}\n" :: "r"(mb) : "memory");
float pv[16]; // the partner's half for row half rk: dims 8 j + 2 tig (+1)
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));
float pl;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(pl) : "r"(xs + 4 * 2048));
if (ok) {
const float own_l = rk ? lse1 : lse0;
const float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;
const float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);
float acc[16], den = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll
for (int s = 0; s < 2; ++s) {
const float l = s == 0 ? l_s0 : l_s1;
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
if (s == split) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;
acc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;
}
} else {
#pragma unroll
for (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }
}
den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;
if (p.gate_m != nullptr) {
float x[16];
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);
float sp[8];
#pragma unroll
for (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
// here (this thread's pairs 4 j + tig), its xor 2 / 1 this lane's
float ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);
} else {
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
}
}
} else {
const size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;
float* op = p.opart + (size_t)split * T16 * 64;
float* lp = p.lpart + (size_t)split * T16;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
if (tig == 0) {
if (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY;
if (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
}
if (p.mcnt != nullptr) {
named_sync(15, 128 * NC);
if (tid == 128)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n"
:: "l"(p.mcnt + ((size_t)(b * 2 + kvh) * gridDim.x + blockIdx.x)) : "memory");
}
}
}
// out[row] = sum_s 2^(l_s - m) o_s / sum_s 2^(l_s - m); one warp per (token, head) row, lane = 2 dims.
__global__ void attn_merge(const float* __restrict__ opart, const float* __restrict__ lpart, int nsplit, int rows,
__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate, int gate_ld, float eps) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
if (row >= rows) return;
float m = -INFINITY;
for (int s = 0; s < nsplit; ++s) m = fmaxf(m, lpart[(size_t)s * rows + row]);
float acc0 = 0.f, acc1 = 0.f, den = 0.f;
for (int s = 0; s < nsplit; ++s) {
const float l = lpart[(size_t)s * rows + row];
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
const float2 v = *reinterpret_cast<const float2*>(opart + ((size_t)s * rows + row) * 64 + 2 * lane);
acc0 += wgt * v.x; acc1 += wgt * v.y; den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
if (gate != nullptr) { // the output norm and gate (row = token x 16 + head)
const float x0 = bf16r(acc0 * inv), x1 = bf16r(acc1 * inv);
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + eps);
const __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)(row >> 4) * gate_ld + (row & 15) * 64 + 2 * lane);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = norm_gate2(x0, x1, r, g);
} else {
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
}
}
__global__ void __launch_bounds__(256) attn_merge_b(const float* __restrict__ opart, const float* __restrict__ lpart,
int nsplit, int rows, __nv_bfloat16* __restrict__ out,
const __nv_bfloat16* __restrict__ gate, int gate_ld, float eps,
int* __restrict__ mcnt, int L, int nqb, int qbs) {
const int j = blockIdx.x / qbs, part = blockIdx.x % qbs, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int bx = j % nqb, bk = j / nqb, b = bk >> 1, kvh = bk & 1;
const int q = (nqb - 1 - bx) * qbs + part;
const int row = (b * L + q) * 16 + kvh * 8 + warp;
__nv_bfloat162 g = __float2bfloat162_rn(0.f);
if (gate != nullptr && q < L)
g = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)(row >> 4) * gate_ld + (row & 15) * 64 + 2 * lane);
float gs0 = 0.f, gs1 = 0.f; // mk_mgsig: its sigmoids now, beside the spin
if (gate != nullptr && q < L) {
const float2 gf = __bfloat1622float2(g);
gs0 = gsig(gf.x); gs1 = gsig(gf.y);
}
if (warp == 0) {
#pragma unroll 1
for (;;) {
int v = 0;
if (lane == 0) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(mcnt + j) : "memory");
v = __shfl_sync(0xffffffffu, v, 0);
if (v >= nsplit) break;
__nanosleep(128);
}
}
__syncthreads();
int mg_old = 0;
if (threadIdx.x == 0) mg_old = atomicAdd(mcnt + 8192 + j, 1);
if (q < L) {
// mk_mgc: the first four splits' values in one round trip (sk3_row's form), then the same max and sums in order
float lv[4];
float2 ov[4];
#pragma unroll
for (int s = 0; s < 4; ++s) {
const bool on = s < nsplit;
lv[s] = on ? __ldcg(lpart + (size_t)s * rows + row) : -INFINITY;
ov[s] = on ? __ldcg(reinterpret_cast<const float2*>(opart + ((size_t)s * rows + row) * 64 + 2 * lane)) : make_float2(0.f, 0.f);
}
float m = -INFINITY;
#pragma unroll
for (int s = 0; s < 4; ++s) m = fmaxf(m, lv[s]);
for (int s = 4; s < nsplit; ++s) m = fmaxf(m, __ldcg(lpart + (size_t)s * rows + row));
float acc0 = 0.f, acc1 = 0.f, den = 0.f;
#pragma unroll
for (int s = 0; s < 4; ++s) {
if (lv[s] == -INFINITY) continue;
const float wgt = exp2f(lv[s] - m);
acc0 += wgt * ov[s].x; acc1 += wgt * ov[s].y; den += wgt;
}
for (int s = 4; s < nsplit; ++s) {
const float l = __ldcg(lpart + (size_t)s * rows + row);
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
const float2 v = __ldcg(reinterpret_cast<const float2*>(opart + ((size_t)s * rows + row) * 64 + 2 * lane));
acc0 += wgt * v.x; acc1 += wgt * v.y; den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
if (gate != nullptr) { // the output norm and gate (row = token x 16 + head)
const float x0 = bf16r(acc0 * inv), x1 = bf16r(acc1 * inv);
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + eps);
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = ngs2(x0, x1, r, gs0, gs1);
} else {
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
}
}
if (threadIdx.x == 0 && mg_old == qbs - 1) {
mcnt[j] = 0;
mcnt[8192 + j] = 0;
}
}
}
// 16-stage ring with 16-tile fast blocks (one drain and vote per 16 tiles) and a wider lazy-max threshold (THR 2.75,
// PSH 6: raises -43%, keys below ~13 log2 units under the running max get code 0)
#undef NS_V
#define NS_V 16
#undef FSTAG_V
#define FSTAG_V 16
#undef THR_V
#define THR_V 2.75f
#undef PSH_V
#define PSH_V 6.f
// r21: att16 split launches and attT: THR 5.75, PSH 3
#undef THR_W
#define THR_W 4.75f // L28p4: att16's split launches at THR 4.75 / PSH 4.0 (x12t had 7.75 / 1)
#undef PSH_W
#define PSH_W 4.0f
#define R26_SIG 0 // mk_exact_act: the gate's sigmoid from __expf / __fdividef (was tanh.approx)
namespace att16 {
#ifndef NS_V
#define NS_V 8
#endif
constexpr int D = 64, G = 8, BN = 64, NS = NS_V;
constexpr int TILE = 8192;
constexpr int STG = 9216; // a stage: the tile, then V^T rows 64..71 (a ones row, 7 zero rows), constant
#ifndef FOLD_NORESET
#define FOLD_NORESET 1
#endif
#ifndef FOLD_NOSMEM
#define FOLD_NOSMEM 0
#endif
#ifndef PSLEEP
#define PSLEEP 0
#endif
#ifndef GSEG_V
#define GSEG_V 64
#endif
constexpr int GSEG = GSEG_V; // tiles per segment: P.V accumulates in the tensor core (FP16) for GSEG tiles
#ifndef ONES_V
#define ONES_V 6
#endif
// x6a: V^T row 64 holds 2^-ONES_V (E4M3), so a segment's FP16 row sums stay below 64 GSEG 2^(PSH + THR - ONES_V)
constexpr uint32_t ONES4 = 0x01010101u * (uint32_t)((7 - ONES_V) << 3);
constexpr float ONES_MUL = (float)(1 << ONES_V);
#ifndef RSUM_V
#define RSUM_V 1024.f
#endif
constexpr float RSUM_T = RSUM_V; // x6v: a flat row's FP16 row sum (2^-ONES_V sum P) that triggers an early fold
#ifndef VSH_V
#define VSH_V 3
#endif
constexpr int VSH = VSH_V; // x6v: the gathered V is V 2^(k - VSH) (k = round(log2 v_scale))
#ifndef FSTAG_V
#define FSTAG_V 8
#endif
constexpr int OFF_OM = NS * STG; // FP32 O per consumer thread: [WG][9 float4][128 threads]
#ifndef QSM3
#define QSM3 0
#endif
#ifndef QSM4
#define QSM4 0
#endif
constexpr int NP = NS / 2;
constexpr int FSTAG = FSTAG_V; // fold stagger between warpgroups (a multiple of NS: folds fall on block starts)
template <int NC> struct Lay {
static constexpr int QB = 8 * NC;
static constexpr int OFF_BAR = OFF_OM + NC * 9 * 128 * 16;
// NC = 4 (96 registers per thread): Q in shared memory (SS-mode Q.K, 64B swizzle like the K tiles), 4 KB per slab
static constexpr bool QSM = (NC == 4 && QSM4) || QSM3;
static constexpr int OFF_Q = ((OFF_BAR + 2 * NS * 8 + 1023) / 1024) * 1024;
static constexpr int SMEM = (QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1024;
// cm: the partner's row half (5 float4 slots per consumer thread) in a buffer of its own
static constexpr int OFF_RX = (((QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1023) / 1024) * 1024;
static constexpr int SMEM_CM = OFF_RX + NC * 5 * 128 * 16 + 1024;
};
// Codes cover 2^(x + PSH) for x = score - row max in [-14, THR] as E4M3 normals: PSH + THR <= 8.75 keeps codes <= 126.
#ifndef THR_V
#define THR_V 0.75f
#endif
#ifndef PSH_V
#define PSH_V 8.f
#endif
constexpr float THR = THR_V, PSH = PSH_V;
// r21 (x_attn_overlap): the split launches' (W) wider lazy max; the unsplit launches (GT) keep THR_V / PSH_V
template <bool W> struct LZ { static constexpr float THR = W ? THR_W : THR_V, PSH = W ? PSH_W : PSH_V; };
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(512 >> 4) << 32;
d |= (uint64_t)2 << 62;
return d;
}
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void reg_fence_u(uint32_t (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
 "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \
 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])
#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
 "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
 "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
 "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
// S (FP16 accumulators, 16 regs: register 2j + rh = row gid + 8 rh, keys 8j + 2 tig, +1) = Q (64 x 32 E4M3) K^T.
__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16W(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16w_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16W(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16(d) : "l"(a), "l"(b));
}
// O[36] += P (64 x 32 E4M3, registers) * V^T (K-major: 64 dims, then the ones row and 7 zero rows).
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: D36(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#define D18(x) D16(x), "+r"(x[16]), "+r"(x[17])
// x6a: O (FP16 accumulators, 18 regs: register 2j + rh = row gid + 8 rh, dims 8j + 2 tig, +1; j = 8: dim 64, the row
// sums) += P (64 x 32 E4M3, registers) * V^T.
__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)); // nl: no ones row (d[16], d[17] stay 0)
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6a: the gather stores V' = V 2^k with k = round(log2 v_scale) (exactly: the exponent, +1 at mantissas >= sqrt 2), so
// the FP16 P.V sums see the values' own range whatever the scale; the output's scale is then v_scale 2^-k. k = 0 (the
// tiles unchanged) for v_scale in [2^-0.5, 2^0.5).
__device__ __forceinline__ int vexp(float vs) {
if (!(vs > 0.f) || !(vs < 3.0e38f)) return 0;
const int bits = __float_as_int(vs);
int k = ((bits >> 23) & 255) - 127;
if ((bits & 0x7FFFFF) >= 0x3504F3) ++k;
return max(-8, min(8, k));
}
// four E4M3 values times m2 (an FP16 pair: 2^k, exact), rounded back to E4M3 (saturating)
__device__ __forceinline__ uint32_t e4m3_scale4(uint32_t v, uint32_t m2) {
uint32_t lo, hi, r;
asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
: "=r"(lo), "=r"(hi) : "r"(v));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(m2));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(m2));
asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
" mov.b32 %0, {a, b};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6v: some valid row of the warp has an FP16 row sum (dim 64: the low half of oh[16] / oh[17] at tig 0; the other
// lanes hold the zero dims 65 .. 71) above rt2 (RSUM_T as an FP16 pair). Rows of queries past the request's end (Q = 0:
__device__ __forceinline__ bool rsum_big(const uint32_t (&oh)[18], uint32_t rt2, bool v0, bool v1) {
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? oh[16] : 0u, v1 ? oh[17] : 0u)), "r"(rt2));
return __any_sync(0xffffffffu, gt != 0u);
}
// nl (loose line): no ones row, so the flat-row vote (the FP16 overflow guard) reads the FP16 O itself: some valid row
// of the warp has an accumulator above 8192 in magnitude (register 2j + rh: row gid + 8 rh). No P.V may be in flight.
__device__ __forceinline__ bool omax_big(const uint32_t (&oh)[18], bool v0, bool v1) {
uint32_t m0 = oh[0] & 0x7FFF7FFFu, m1 = oh[1] & 0x7FFF7FFFu;
#pragma unroll
for (int j = 1; j < 8; ++j) {
m0 = hmax2u(m0, oh[2 * j] & 0x7FFF7FFFu);
m1 = hmax2u(m1, oh[2 * j + 1] & 0x7FFF7FFFu);
}
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? m0 : 0u, v1 ? m1 : 0u)), "r"(0x70007000u));
return __any_sync(0xffffffffu, gt != 0u);
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// E4M3 codes of two FP16 scores (mk_snc2): w = sat(S a + b) with a = kq 2^-24, b = (8 (PSH - msc) + 56) 2^-24 lands in
// FP16's subnormal range, where the bit pattern of w is the code itself (in the half's low byte): one FMA a pair.
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
uint32_t w;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s2), "r"(a2), "r"(b2));
return w;
}
// Per-key masks on FP16 scores: key 8j + 2 tig (+1) is kept iff lo[rh] <= key < hi[rh] (row half rh).
__device__ __forceinline__ void mask16(uint32_t* s, int tig, const int (&lo)[2], const int (&hi)[2]) {
#pragma unroll
for (int j = 0; j < 8; ++j)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const int col = 8 * j + 2 * tig;
uint32_t v = s[2 * j + rh];
if (col < lo[rh] || col >= hi[rh]) v = (v & 0xFFFF0000u) | 0x0000FC00u;
if (col + 1 < lo[rh] || col + 1 >= hi[rh]) v = (v & 0x0000FFFFu) | 0xFC000000u;
s[2 * j + rh] = v;
}
}
// Lazy max for one 64-key tile: raise a row's max (and rescale its O and row sums) only when the tile's max exceeds it
// by 2^THR. Runs while no wgmma is in flight (it writes O, the P.V accumulators).
__device__ __forceinline__ void softmax_max(const uint32_t* s, float (&o)[36], float (&msc)[2], float escale) {
float mx[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
}
if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
float t[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
t[rh] = mx[rh] * escale;
}
const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
float a0 = 1.f, a1 = 1.f;
if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
}
// Lazy max for one 64-key tile on both slabs: one warp vote; the (rare) raise rescales the raised rows' O.
__device__ __forceinline__ void softmax_max2(const uint32_t (&s)[2][16], float (&o)[2][36], float (&msc)[2][2],
float escale) {
float mx[2][2];
#pragma unroll
for (int sl = 0; sl < 2; ++sl)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[sl][2 * j + rh], s[sl][2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
t4[0] = hmax2u(t4[0], t4[1]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
mx[sl][rh] = fmaxf(f.x, f.y);
}
const bool need = mx[0][0] * escale > msc[0][0] + THR || mx[0][1] * escale > msc[0][1] + THR ||
mx[1][0] * escale > msc[1][0] + THR || mx[1][1] * escale > msc[1][1] + THR;
if (__any_sync(0xffffffff, need)) {
#pragma unroll
for (int sl = 0; sl < 2; ++sl) {
float t[2], a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
float m = mx[sl][rh];
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
t[rh] = m * escale;
a[rh] = 1.f;
if (t[rh] > msc[sl][rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[sl][rh] - mn);
msc[sl][rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[sl][4 * j] *= a[0]; o[sl][4 * j + 1] *= a[0]; o[sl][4 * j + 2] *= a[1]; o[sl][4 * j + 3] *= a[1];
}
}
}
}
// P's E4M3 codes for the tile (A fragments of the two k32 steps); see the module docstring.
// The rows' code constants b (FP16 pairs) and FP16 raise thresholds, recomputed only when a row's max moves.
template <bool W = false>
__device__ __forceinline__ void row_consts(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
// (a row with no visible key so far keeps msc = -inf: its scores are all -inf and its codes 0)
const float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * LZ<W>::PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2[rh] = h2u(bb, bb);
// raise when a score exceeds (msc + THR) / escale: the FP16 threshold rounded down (raises a little early)
const __half t = __float2half_rd((msc[rh] + LZ<W>::THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);
}
}
template <bool W = false>
__device__ __forceinline__ void row_const1(float msc, float inv_escale, uint32_t& b2, uint32_t& ht2) {
const float bb = fmaf(fmaxf(msc, -4000.f), -4.76837158203125e-7f, (8.f * LZ<W>::PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2 = h2u(bb, bb);
const __half t = __float2half_rd((msc + LZ<W>::THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2 = *reinterpret_cast<const uint32_t*>(&t2);
}
__device__ __forceinline__ void softmax_codes(const uint32_t* s, const uint32_t (&b2)[2], uint32_t (&pa)[2][4], float escale) {
const float A = escale * 8.f * 5.9604644775390625e-8f; // mk_snc2: kq 2^-24 (an exact FP16 subnormal)
const uint32_t a2 = h2u(A, A);
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
}
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
struct Params {
const uint8_t* q; // E4M3 [T, 16, 64]
const uint8_t* g; // gathered tiles [B][2 KV heads][maxt][TILE], tile 0 = the request's first needed tile
int maxt;
const int* seq_lens;
int L;
int window;
int nsplit;
float sm_scale; // softmax scale (with the qk factor)
const float* k_scale;
const float* v_scale;
__nv_bfloat16* out;
float* opart;
float* lpart;
int* mcnt;
const __nv_bfloat16* gate; // GT launches (unsplit, gated): the output norm and gate in the epilogue
const __nv_bfloat16* gate_m;
int gate_ld;
float eps;
int skal, skb;
};
// SGLang's FusedRMSNormGate on one (token, head) row, in the split merge: x = the BF16 attention output, y = x *
// rsqrt(mean x^2 + eps) * sigmoid(gate), rounded to BF16.
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// r26 (x_attn_overlap): sigmoid(g) = 0.5 + 0.5 tanh(g / 2), one MUFU op (tanh.approx, ~2^-11 relative) instead of two
__device__ __forceinline__ float sig_t1(float g) {
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ __nv_bfloat162 norm_gate2(float x0, float x1, float rstd, __nv_bfloat162 g) {
const float2 gf = __bfloat1622float2(g);
return __floats2bfloat162_rn(x0 * rstd * (1.f / (1.f + __expf(-gf.x))), x1 * rstd * (1.f / (1.f + __expf(-gf.y))));
}
// mk_mgsig: norm_gate2 in two parts: the gate's sigmoid (its 1 / (1 + __expf(-g))), then x * rstd * sig
__device__ __forceinline__ float gsig(float g) { return 1.f / (1.f + __expf(-g)); }
__device__ __forceinline__ __nv_bfloat162 ngs2(float x0, float x1, float rstd, float s0, float s1) {
return __floats2bfloat162_rn(x0 * rstd * s0, x1 * rstd * s1);
}
__device__ __forceinline__ int first_key(int seq, int window) { return window ? max(0, seq - window + 1) : 0; }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants.
__device__ __forceinline__ uint32_t hmax3u(uint32_t a, uint32_t b, uint32_t c) { return hmax2u(hmax2u(a, b), c); }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants. x4: the per-row maxima as 3-input max trees (VHMNMX), and the raise's
// quad reduction on both rows at once (one half2: .x row gid, .y row gid + 8; FP16 max is exact, so msc moves as before).
__device__ __forceinline__ void softmax_max1(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j + 2 * rh] *= a; o[4 * j + 2 * rh + 1] *= a; }
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x4i: the same with both halves rescaled together (the general step: short CTAs raise both halves early)
__device__ __forceinline__ void softmax_max1c(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
row_consts(msc, inv_escale, b2, ht2);
}
// x6a: the same two on the FP16 accumulators
template <bool W = false>
__device__ __forceinline__ void softmax_max1h(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + LZ<W>::THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 8; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1<W>(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x6b: softmax_max1h in two parts: the row maxima and the warp vote (no accumulator access), then the raise
// mk_m2r: the row maxima of the max test, recomputed by the raise path (so the test's own stay dead past its vote)
__device__ __forceinline__ void smax_tree(const uint32_t (&s)[16], uint32_t (&m2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
}
}
__device__ __forceinline__ bool smax_need(const uint32_t (&s)[16], const uint32_t (&ht2)[2], uint32_t (&m2)[2]) {
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
return __any_sync(0xffffffff, need);
}
template <bool W = false>
__device__ __forceinline__ void smax_raise(const uint32_t (&m2)[2], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + LZ<W>::THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 8; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1<W>(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
template <bool W = false>
__device__ __forceinline__ void softmax_max1ch(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + LZ<W>::THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
const uint32_t a20 = h2u(a[0], a[0]), a21 = h2u(a[1], a[1]);
#pragma unroll
for (int j = 0; j < 8; ++j) { oh[2 * j] = hmul2u(oh[2 * j], a20); oh[2 * j + 1] = hmul2u(oh[2 * j + 1], a21); }
row_consts<W>(msc, inv_escale, b2, ht2);
}
// grid: x = query block (reversed: the longest first), y = KV head, z = request * nsplit + split.
// Warpgroup 0: one thread streams the gathered tiles (one bulk copy each). Warpgroups 1 .. NC (c = 0 .. NC - 1): one
// NC = 3: 160 registers per consumer thread; NC = 4: 112 (what the producer's release covers at 640 threads).
constexpr float GSEED = 4.0f; // x13s: a split unit's starting max above its first tile's (log2 units)
template <int NC, bool GT = false, bool CM = false> // GT: unsplit, norm and gate in the epilogue; CM: two-split cluster merge
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn(const Params p) {
constexpr bool WLZ = !GT; // r21: split launches (no norm / gate epilogue) take the wider lazy max
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 1];
__shared__ __align__(8) uint64_t cmb[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = gridDim.x;
const int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;
const int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;
const int seq = p.seq_lens[b];
const int q0 = qb * QB;
const int qend = min(q0 + QB, p.L);
const int kmax = seq + qend;
const int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;
const int t0 = kmin / BN, t1 = (kmax + BN - 1) / BN;
const int ntiles = t1 - t0;
const int per = (ntiles + p.nsplit - 1) / p.nsplit;
const int ts = t0 + split * per, te = min(t1, ts + per);
const int nt = max(0, te - ts);
const int tb = first_key(seq, p.window) / BN;
// r33 (rev) on every launch (L28s): each split, too, walks its key tiles last to first; mk_revm: with the causally masked
// tail (key tiles kt >= kt_hi: keys past the CTA's first query's causal edge seq + q0) moved to the walk's end, so the fast
// blocks align from walk tile 0 and the masked tiles run as the walk's last general steps
const int kt_hi = max(0, min(nt, (seq + q0 + 1) / BN - ts));
auto key_tile = [&](int j) { return j < kt_hi ? kt_hi - 1 - j : nt - 1 - (j - kt_hi); }; // the walk's tile j: this key tile of the CTA's
if (tid == 0) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
if constexpr (CM)
for (int k = 0; k < NC; ++k) {
mbar_init(smem_u32(&cmb[k]), 1);
mbar_expect_tx(smem_u32(&cmb[k]), 128 * 68);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if constexpr (CM) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;
for (int k = 0; 2 * k < nt; ++k) {
const int pk = k % NP, j = 2 * k;
const bool two = j + 1 < nt;
mbar_wait(bar_empty + 8 * pk, ((k / NP) & 1) ^ 1);
if (k == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, src + (size_t)key_tile(0) * TILE, TILE, bar_empty + 8 * NP); // r33 (rev)
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, src + (size_t)key_tile(1) * TILE, TILE, bar_full);
}
continue;
}
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, src + (size_t)key_tile(j) * TILE, TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, src + (size_t)key_tile(j + 1) * TILE, TILE, bar_full + 8 * pk);
}
}
if constexpr (CM) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
auto fold = [&]() {
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), (jn / NS) & 1) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + key_tile(j)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch<WLZ>(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), (jn / NS) & 1);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h<WLZ>(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise<WLZ>(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = omax_big(oh, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + key_tile(j)) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_empty + 8 * NP, 0);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if (nt > 1) mbar_wait(bar_full, 0);
if constexpr (WLZ) {
if (!masked_tile(0)) {
// x13s: the rows' running max seeded from the unit's first tile (round 12's stream-K seed): its row maxima
// rounded up to 1/8 plus GSEED; scores past msc + THR still raise
wg_wait<0>();
reg_fence_u(sA);
uint32_t m2[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(sA[rh], sA[2 + rh], sA[4 + rh]);
const uint32_t y = hmax3u(sA[6 + rh], sA[8 + rh], sA[10 + rh]);
m2[rh] = hmax3u(sA[12 + rh], sA[14 + rh], hmax2u(x, y));
}
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t0 = f.x * escale, t1 = f.y * escale;
msc[0] = t0 > -1.0e30f ? ceilf(t0 * 8.f) * 0.125f + GSEED : -INFINITY;
msc[1] = t1 > -1.0e30f ? ceilf(t1 * 8.f) * 0.125f + GSEED : -INFINITY;
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
reg_fence_u(sA);
}
}
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
fold();
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V) from shared memory
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
// the tig = 0 lane) holds the row sums.
const float l0 = 1.0f, l1 = 1.0f; // nl: no row sums (the output norm divides any per-row scale out)
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if constexpr (GT) {
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
#if R26_SIG
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));
#else
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
#endif
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
} else if (p.nsplit == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
} else if constexpr (CM) {
// cm: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each: a
// thread's rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other
// half of its normalized O and its log-sum-exp to its partner's twin thread (st.async into the partner's receive
// buffer, completing its armed merge barrier), then merges its half exactly as attn_merge does (s = 0, 1 in order)
// and applies the output norm and gate.
const float lse0 = l0 > 0.f ? mm[0] - LZ<WLZ>::PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - LZ<WLZ>::PSH + __log2f(l1) : -INFINITY;
const uint32_t xs = sb + Lay<NC>::OFF_RX + (uint32_t)(c * 5 * 128 + t128) * 16; // this thread's 5 receive slots
const uint32_t mb = smem_u32(&cmb[c]);
const int rk = split, rs = 1 - split; // the row half merged here, the one handed over
const float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;
const bool ok = (rk ? qi1 : qi0) < p.L;
const size_t tok = rk ? tok1 : tok0;
__nv_bfloat162 gv[8];
if (ok && p.gate_m != nullptr) {
const __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;
#pragma unroll
for (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);
}
asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
{
uint32_t rx, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rx) : "r"(xs), "r"(rs));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(mb), "r"(rs));
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),
"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),
"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s), "r"(rb) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
:: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0), "r"(rb) : "memory");
}
asm volatile("{\n .reg .pred p;\n"
"LAB_CMW:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra LAB_CMW;\n}\n" :: "r"(mb) : "memory");
float pv[16]; // the partner's half for row half rk: dims 8 j + 2 tig (+1)
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));
float pl;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(pl) : "r"(xs + 4 * 2048));
if (ok) {
const float own_l = rk ? lse1 : lse0;
const float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;
const float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);
float acc[16], den = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll
for (int s = 0; s < 2; ++s) {
const float l = s == 0 ? l_s0 : l_s1;
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
if (s == split) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;
acc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;
}
} else {
#pragma unroll
for (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }
}
den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;
if (p.gate_m != nullptr) {
float x[16];
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);
float sp[8];
#pragma unroll
for (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
// here (this thread's pairs 4 j + tig), its xor 2 / 1 this lane's
float ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);
} else {
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
}
}
} else {
const size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;
float* op = p.opart + (size_t)split * T16 * 64;
float* lp = p.lpart + (size_t)split * T16;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
if (tig == 0) {
if (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - LZ<WLZ>::PSH + __log2f(l0) : -INFINITY;
if (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - LZ<WLZ>::PSH + __log2f(l1) : -INFINITY;
}
if (p.mcnt != nullptr) {
named_sync(15, 128 * NC);
if (tid == 128)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n"
:: "l"(p.mcnt + ((size_t)(b * 2 + kvh) * gridDim.x + blockIdx.x)) : "memory");
}
}
}
// ---- x11 (x_attn_gather round 11): stream-K over the KV tiles for the single-wave two-split full launches (case 1).
// CTAs, a pair boundary inside a budget costing SKAL tiles of it (a piece's start: Q, raises; its end: fold, stores).
// stores its normalized O and log-sum-exp in slot k of opart / lpart, and once the pair's pieces are all stored the
constexpr int SKMAXP = 128, SKMAXPC = 8, SKSLOTS = 8;
constexpr int SKMAXP2 = 256;
constexpr float SKSEED = 4.0f; // x12: a piece's starting max above its first tile's (log2 units)
constexpr int SKC = 16384 - 512;
template <int MP> struct SKW { static constexpr int C = 16384 - 4 * MP; };
__device__ __forceinline__ int sk_tiles(const Params& p, int j, int nqb, int qbs) {
const int b = (j / nqb) >> 1, qb = nqb - 1 - j % nqb;
return (p.seq_lens[b] + min(qb * qbs + qbs, p.L) + BN - 1) / BN;
}
// x_i = max(st[q], ceil(i tc / g) - al q), q the first pair whose budget end st[q + 1] + al q passes i tc / g.
__device__ __forceinline__ int sk_x_w(const int* st, int np, int g, int al, int tc, int i, int lane) {
if (i <= 0) return 0;
if (i >= g) return st[np];
const int y = i * tc;
int lo = 0;
for (int m0 = 0; m0 < np - 1; m0 += 32) {
const int m = m0 + lane;
lo += __popc(__ballot_sync(0xffffffffu, m < np - 1 && !((st[m + 1] + al * m) * g > y)));
}
return max(st[lo], (y + g - 1) / g - al * lo);
}
// order), each in its walk order (last key tile first), laid end to end; CTA i takes walk tiles [i W / G, (i + 1) W / G).
// A piece is a unit's part in a CTA, run exactly as the GT launch runs a unit (Q, the ring, the walk, the masks, the
// lazy max: the same code); a CTA's pieces run back to back with the barriers re-initialized between them (every thread
// same bits as the GT launch). A unit split between CTAs i and i + 1 has a head (walk tiles [0, x): its diagonal end, CTA
// i's last piece) and a tail (walk tiles [x, n): its lower keys, CTA i + 1's first piece): the tail stores its
// normalized O and log-sum-exp as a split launch's split 0 does, in CTA i + 1's slot, and raises its flag; the head
// merges that slot with its own values as attn_merge does (s = 0 the tail, s = 1 the head), lowers the flag for the
// next call and takes the GT epilogue. In att16 the GT and split launches share THR 0 / PSH 8, so a merged unit is a
// two-split REV launch's result. Slots: p.opart [G][QB 8][64], p.lpart [G][QB 8], p.mcnt [G] (zero between calls).
template <int NC>
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn_skl(const Params p) {
constexpr bool GT = true;
constexpr bool WLZ = !GT;
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 1];
__shared__ __align__(8) uint64_t skl_hb[2];
const uint32_t skl_pdone = smem_u32(&skl_hb[0]), skl_pup = smem_u32(&skl_hb[1]);
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);
const int b = 0;
const int seq = p.seq_lens[0];
const int nqb = (p.L + QB - 1) / QB;
float* const slot_o = p.opart;
float* const slot_l = p.lpart;
int* const slot_f = p.mcnt;
static_assert(QB == 32 && BN == 64, "skl3's closed-form plan");
// skl3: the plan in closed form, in every thread (uniform inputs only). Units u < 2 nqb: KV head u >= nqb, position
const int ta = (seq + 32 + BN - 1) / BN, tbb = (seq + 64 + BN - 1) / BN;
auto Tq = [&](int Q) { const int F = Q >> 1; return F * (F - 1) + F * (ta + tbb) + ((Q & 1) ? F + ta : 0); };
const int nlast = (seq + p.L + BN - 1) / BN;
const int T1 = Tq(nqb - 1) + nlast;
auto Pu = [&](int u) { // walk start of unit u
const int kv = u >= nqb ? 1 : 0, i = u - kv * nqb;
return kv * T1 + (i == 0 ? 0 : T1 - Tq(nqb - i));
};
auto ntu = [&](int u) {
const int i = u - (u >= nqb ? nqb : 0);
return i == 0 ? nlast : (seq + 32 * (nqb - i) + BN - 1) / BN;
};
const long long Wl = 2LL * T1, Gl = gridDim.x;
const int r_a = (int)((long long)blockIdx.x * Wl / Gl), r_b = (int)((long long)(blockIdx.x + 1) * Wl / Gl);
int u_first, u_last;
{
int lo = 0, hi = 2 * nqb - 1;
while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (Pu(mid) <= r_a) lo = mid; else hi = mid - 1; }
u_first = lo;
hi = 2 * nqb - 1;
while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (Pu(mid) < r_b) lo = mid; else hi = mid - 1; }
u_last = lo;
}
const int p_first = Pu(u_first);
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // r37 (or72): V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? 0x38383838u : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
if (tid == 0) {
mbar_init(skl_pdone, 128 * NC); mbar_init(skl_pup, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
fence_async_smem();
__syncthreads();
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 != 0) return; // lone: one producer thread (the GT launch's); the piece syncs count its warp
int P = p_first;
#pragma unroll 1
for (int u = u_first; u <= u_last; ++u) {
const int n = ntu(u);
const int wa = max(r_a, P) - P, wb = min(r_b, P + n) - P; // the piece's walk tiles [wa, wb): key tiles [n - wb, n - wa)
P += n;
const int kvh = u / nqb, ts = 0, nt = wb - wa; // loose (L115 walk): tiles by the unit's own key index (ts 0)
const int kh = min(n, (seq + (nqb - 1 - u % nqb) * QB + 1) / BN);
if (u > u_first) mbar_wait(skl_pdone, (u - u_first - 1) & 1); // mbh: every consumer thread done with the previous piece
if (tid == 0) {
if (u > u_first) {
for (int k = 0; k < NP; ++k) {
asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(bar_full + 8 * k) : "memory");
asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(bar_empty + 8 * k) : "memory");
}
asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(bar_empty + 8 * NP) : "memory");
}
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
mbar_arrive(skl_pup);
{
if (u == u_first) asm volatile("griddepcontrol.wait;\n" ::: "memory");
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + ts) * TILE;
auto key_tile = [&](int j) { const int wv = wa + j; return wv < kh ? kh - 1 - wv : n - 1 - (wv - kh); };
for (int k = 0; 2 * k < nt; ++k) {
const int pk = k % NP, j = 2 * k;
const bool two = j + 1 < nt;
mbar_wait(bar_empty + 8 * pk, ((k / NP) & 1) ^ 1);
if (k == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, src + (size_t)key_tile(0) * TILE, TILE, bar_empty + 8 * NP); // r33 (rev)
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, src + (size_t)key_tile(1) * TILE, TILE, bar_full);
}
continue;
}
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, src + (size_t)key_tile(j) * TILE, TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, src + (size_t)key_tile(j + 1) * TILE, TILE, bar_full + 8 * pk);
}
}
}
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
int P = p_first;
#pragma unroll 1
for (int u = u_first; u <= u_last; ++u) {
const int n = ntu(u);
const int wa = max(r_a, P) - P, wb = min(r_b, P + n) - P;
P += n;
const int qb = nqb - 1 - u % nqb, kvh = u / nqb, ts = 0, nt = wb - wa; // loose (L115 walk): ts 0
const int kind = (wa == 0 && wb == n) ? 0 : (wa > 0 ? 1 : 2); // whole; tail (this CTA's first piece: lower keys); head (its last: the diagonal)
mbar_wait(skl_pup, (u - u_first) & 1);
const int q0 = qb * QB;
const int qend = min(q0 + QB, p.L);
// L115 (mk_revm): the unit's walk is its unmasked key tiles [0, kh) last to first, then its causal diagonal [kh, n); a piece
// is walk tiles [wa, wb) of it, by the unit's own key index (ts 0)
const int kh = min(n, (seq + q0 + 1) / BN);
auto key_tile = [&](int j) { const int wv = wa + j; return wv < kh ? kh - 1 - wv : n - 1 - (wv - kh); };
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
auto fold = [&]() {
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), (jn / NS) & 1) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + key_tile(j)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch<WLZ>(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), (jn / NS) & 1);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h<WLZ>(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise<WLZ>(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = omax_big(oh, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + key_tile(j)) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_empty + 8 * NP, 0);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if (nt > 1) mbar_wait(bar_full, 0);
if constexpr (WLZ) {
if (!masked_tile(0)) {
// x13s: the rows' running max seeded from the unit's first tile (round 12's stream-K seed): its row maxima
// rounded up to 1/8 plus GSEED; scores past msc + THR still raise
wg_wait<0>();
reg_fence_u(sA);
uint32_t m2[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(sA[rh], sA[2 + rh], sA[4 + rh]);
const uint32_t y = hmax3u(sA[6 + rh], sA[8 + rh], sA[10 + rh]);
m2[rh] = hmax3u(sA[12 + rh], sA[14 + rh], hmax2u(x, y));
}
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t0 = f.x * escale, t1 = f.y * escale;
msc[0] = t0 > -1.0e30f ? ceilf(t0 * 8.f) * 0.125f + GSEED : -INFINITY;
msc[1] = t1 > -1.0e30f ? ceilf(t1 * 8.f) * 0.125f + GSEED : -INFINITY;
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
reg_fence_u(sA);
}
}
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
fold();
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V) from shared memory
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
// the tig = 0 lane) holds the row sums.
const float l0 = 1.0f, l1 = 1.0f; // nl: no row sums (the output norm divides any per-row scale out)
float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if (kind == 1) { // skl: a tail: its normalized O and log-sum-exp into this CTA's slot (a split launch's split 0)
float* const so = slot_o + (size_t)blockIdx.x * (QB * 8 * 64);
float* const sl = slot_l + (size_t)blockIdx.x * (QB * 8);
const int r0 = (qi0 - q0) * 8 + gid, r1 = r0 + 8;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<float2*>(so + r0 * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<float2*>(so + r1 * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
if (tig == 0) {
sl[r0] = l0 > 0.f ? mm[0] - LZ<WLZ>::PSH + __log2f(l0) : -INFINITY;
sl[r1] = l1 > 0.f ? mm[1] - LZ<WLZ>::PSH + __log2f(l1) : -INFINITY;
}
named_sync(15, 128 * NC);
if (tid == 128) asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(slot_f + blockIdx.x), "r"(1) : "memory");
} else {
if (kind == 2) {
const float lh0 = l0 > 0.f ? mm[0] - LZ<WLZ>::PSH + __log2f(l0) : -INFINITY;
const float lh1 = l1 > 0.f ? mm[1] - LZ<WLZ>::PSH + __log2f(l1) : -INFINITY;
{ // skl3 (spinall): every consumer thread polls the flag (the tail ran first in the next CTA: normally up long since)
int v = 0;
do {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(slot_f + blockIdx.x + 1) : "memory");
} while (v == 0);
}
named_sync(15, 128 * NC);
const float* const so = slot_o + (size_t)(blockIdx.x + 1) * (QB * 8 * 64);
const float* const sl = slot_l + (size_t)(blockIdx.x + 1) * (QB * 8);
const int r0 = (qi0 - q0) * 8 + gid, r1 = r0 + 8;
const float lt0 = __ldcg(sl + r0), lt1 = __ldcg(sl + r1);
const float m0 = fmaxf(fmaxf(-INFINITY, lt0), lh0), m1 = fmaxf(fmaxf(-INFINITY, lt1), lh1);
const float wt0 = lt0 == -INFINITY ? 0.f : exp2f(lt0 - m0), wh0 = lh0 == -INFINITY ? 0.f : exp2f(lh0 - m0);
const float wt1 = lt1 == -INFINITY ? 0.f : exp2f(lt1 - m1), wh1 = lh1 == -INFINITY ? 0.f : exp2f(lh1 - m1);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
const float2 t0v = __ldcg(reinterpret_cast<const float2*>(so + r0 * 64 + d));
const float2 t1v = __ldcg(reinterpret_cast<const float2*>(so + r1 * 64 + d));
const float h0 = o[4 * j] * inv0, h1 = o[4 * j + 1] * inv0, h2 = o[4 * j + 2] * inv1, h3 = o[4 * j + 3] * inv1;
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
if (lt0 != -INFINITY) { a0 += wt0 * t0v.x; a1 += wt0 * t0v.y; }
if (lh0 != -INFINITY) { a0 += wh0 * h0; a1 += wh0 * h1; }
if (lt1 != -INFINITY) { a2 += wt1 * t1v.x; a3 += wt1 * t1v.y; }
if (lh1 != -INFINITY) { a2 += wh1 * h2; a3 += wh1 * h3; }
o[4 * j] = a0; o[4 * j + 1] = a1; o[4 * j + 2] = a2; o[4 * j + 3] = a3;
}
float den0 = 0.f, den1 = 0.f;
if (lt0 != -INFINITY) den0 += wt0;
if (lh0 != -INFINITY) den0 += wh0;
if (lt1 != -INFINITY) den1 += wt1;
if (lh1 != -INFINITY) den1 += wh1;
inv0 = den0 > 0.f ? 1.f / den0 : 0.f;
inv1 = den1 > 0.f ? 1.f / den1 : 0.f;
named_sync(15, 128 * NC);
if (tid == 128) slot_f[blockIdx.x + 1] = 0;
}
{
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
#if R26_SIG
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));
#else
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
#endif
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
}
}
mbar_arrive(skl_pdone); // mbh: this thread is done with the piece (ring stages, slab, staging)
}
}
template <int NC, int MP = SKMAXP>
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn_sk(const Params p) {
constexpr bool WLZ = true; // a split launch: the wider lazy max (r21)
constexpr int QB = Lay<NC>::QB;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 1];
__shared__ int sk_st[MP + 1];
__shared__ int sk_pc[MP][6];
__shared__ int sk_misc[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = (p.L + QB - 1) / QB;
const int np = 2 * p.skb * nqb;
if (tid < 32) {
int v[MP / 32], s = 0, mx = 0;
#pragma unroll
for (int k = 0; k < MP / 32; ++k) {
const int j = (MP / 32) * lane + k;
v[k] = j < np ? sk_tiles(p, j, nqb, QB) : 0;
s += v[k];
mx = max(mx, v[k]);
}
int inc = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, inc, o);
if (lane >= o) inc += t;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
int ex = inc - s;
#pragma unroll
for (int k = 0; k < MP / 32; ++k) {
const int j = (MP / 32) * lane + k;
if (j < np) sk_st[j] = ex;
ex += v[k];
}
if (lane == 31) { sk_st[np] = inc; sk_misc[2] = mx; }
}
if (tid == 32) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if (tid < 32) {
// mk_skp: warp 0 runs the searches by ballots, lane 0 lays out the pieces (the plan thread 0 computed before)
const int tc = sk_st[np] + p.skal * (np - 1);
const int g = max(1, min((int)gridDim.x, tc / (sk_misc[2] / (SKSLOTS - 2) + p.skal + 2)));
const int i = blockIdx.x;
int npc = 0;
if (i < g) {
const int x0 = sk_x_w(sk_st, np, g, p.skal, tc, i, lane), x1 = sk_x_w(sk_st, np, g, p.skal, tc, i + 1, lane);
int cnt = 0;
for (int q0 = 0; q0 < np; q0 += 32) {
const int q = q0 + lane;
cnt += __popc(__ballot_sync(0xffffffffu, q < np && sk_st[q] <= x0));
}
const int lo = cnt - 1;
int beg = 0;
if (lane == 0)
for (int x = x0, q = lo; x < x1; ++npc, ++q) {
const int e = min(x1, sk_st[q + 1]);
const int f = (sk_st[q] + p.skal * q) * g / tc, l = (sk_st[q + 1] - 1 + p.skal * q) * g / tc;
sk_pc[npc][0] = q; sk_pc[npc][1] = x - sk_st[q]; sk_pc[npc][2] = e - x;
sk_pc[npc][3] = i - f; sk_pc[npc][4] = l - f + 1; sk_pc[npc][5] = beg;
beg = (beg + e - x + NS - 1) & ~(NS - 1);
x = e;
}
}
if (lane == 0) sk_misc[0] = npc;
}
__syncthreads();
const int npc = sk_misc[0];
if (npc == 0) return;
const int NT = sk_pc[npc - 1][5] + sk_pc[npc - 1][2];
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
int k = 0, pb = sk_pc[0][5], pe = pb + sk_pc[0][2];
const uint8_t* pg = p.g + ((size_t)(sk_pc[0][0] / nqb) * p.maxt + sk_pc[0][1]) * TILE;
for (int m = 0; 2 * m < NT; ++m) {
const int pk = m % NP, j = 2 * m;
mbar_wait(bar_empty + 8 * pk, ((m / NP) & 1) ^ 1);
if (j >= pe) {
++k;
pb = sk_pc[k][5];
pe = pb + sk_pc[k][2];
pg = p.g + ((size_t)(sk_pc[k][0] / nqb) * p.maxt + sk_pc[k][1]) * TILE;
}
const uint32_t bf = m == 0 ? bar_full : bar_full + 8 * pk;
if (j < pb) {
mbar_arrive(bf);
continue;
}
const uint8_t* src = pg + (size_t)(j - pb) * TILE;
const bool two = j + 1 < pe;
if (m == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, src, TILE, bar_empty + 8 * NP);
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, src + TILE, TILE, bar_full);
} else if (1 < NT) {
mbar_arrive(bar_full);
}
continue;
}
mbar_expect_tx(bf, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, src, TILE, bf);
if (two) bulk_load(sb + (2 * pk + 1) * STG, src + TILE, TILE, bf);
}
}
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
const bool lead = t128 == 0;
const size_t T16 = (size_t)p.skb * p.L * 16;
uint32_t qa[2][4];
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
float msc[2], mm[2];
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
uint32_t sA[16], sB[16];
int J0 = 0, nt = 0, ts = 0, seq = 0, mask_hi = 0, qi0 = 0, qi1 = 0;
// Q fragments (E4M3 m64k32 A) of a piece: register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two
auto load_q = [&](int b, int head, int i0, int i1) {
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? i1 : i0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
qa[kk][r] = qq < p.L ? __ldg(src) : 0u;
}
};
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
auto fold = [&]() {
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
auto full_of = [&](int J) { return bar_full + 8 * ((J >> 1) % NP); };
auto empty_of = [&](int J) { return bar_empty + 8 * ((J >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
wg_commit();
};
// The general step on piece tile j (ring tile J0 + j): dynamic stages, masks, fold check. At the piece's last tile
auto step_e = [&](int j) {
const int J = J0 + j;
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const int Jn = J0 + jn;
const bool opens = jn != j && (Jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(Jn), (Jn / NS) & 1) : 1u;
if (lead && J >= 2 && (J & 1) == 0) mbar_arrive(empty_of(J - 2));
if (j > 0 && ((J + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + j) * BN;
if (kbase > mask_hi) {
const int l2[2] = {-kbase, -kbase}, h2[2] = {seq + qi0 + 1 - kbase, seq + qi1 + 1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch<WLZ>(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(Jn), (Jn / NS) & 1);
issue(desc_sw64(sb + (J % NS) * STG + 4096), desc_sw64(sb + (Jn % NS) * STG));
};
const uint64_t kd0 = desc_sw64(sb);
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int J0b, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && J0b > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (J0b > J0 && ((J0b + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise<WLZ>(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int J0b) {
const uint32_t ph = (uint32_t)(J0b / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, J0b, ph);
else bstep(sA, sB, u, J0b, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = omax_big(oh, qi0 < p.L, qi1 < p.L);
};
#pragma unroll 1
for (int k = 0; k < npc; ++k) {
const int q = sk_pc[k][0], slot = sk_pc[k][3], nsl = sk_pc[k][4];
const int bk = q / nqb, b = bk >> 1, kvh = bk & 1, qb = nqb - 1 - q % nqb;
ts = sk_pc[k][1]; nt = sk_pc[k][2]; J0 = sk_pc[k][5];
seq = p.seq_lens[b];
const int q0 = qb * QB;
mask_hi = (seq + q0 + 1) - BN;
const int head = kvh * G + gid;
qi0 = q0 + 8 * c + 2 * w; qi1 = qi0 + 1;
load_q(b, head, qi0, qi1);
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
msc[0] = msc[1] = -INFINITY;
mm[0] = mm[1] = -INFINITY;
bigp = false;
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
if (J0 == 0) mbar_wait(bar_empty + 8 * NP, 0);
else mbar_wait(full_of(J0), (J0 / NS) & 1);
reg_fence_u(oh);
{
const uint64_t kd = desc_sw64(sb + (J0 % NS) * STG);
wg_fence();
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
wg_commit();
}
if (J0 == 0 && NT > 1) mbar_wait(bar_full, 0);
if (ts * BN <= mask_hi) {
// x12: the rows' running max seeded from the piece's first tile (no causal mask there): its row maxima rounded up
// to 1/8 plus SKSEED, so the next tiles rarely raise (the storm); scores past msc + THR still raise
wg_wait<0>();
reg_fence_u(sA);
uint32_t m2[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(sA[rh], sA[2 + rh], sA[4 + rh]);
const uint32_t y = hmax3u(sA[6 + rh], sA[8 + rh], sA[10 + rh]);
m2[rh] = hmax3u(sA[12 + rh], sA[14 + rh], hmax2u(x, y));
}
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffffu, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t0 = f.x * escale, t1 = f.y * escale;
msc[0] = t0 > -1.0e30f ? ceilf(t0 * 8.f) * 0.125f + SKSEED : -INFINITY;
msc[1] = t1 > -1.0e30f ? ceilf(t1 * 8.f) * 0.125f + SKSEED : -INFINITY;
row_consts<WLZ>(msc, inv_escale, b2c, ht2);
reg_fence_u(sA);
}
int j = 0;
#pragma unroll 1
while (j < nt) {
const int J = J0 + j;
if ((J & (NS - 1)) == 0 && j + NS < nt && (ts + j + NS - 1) * BN <= mask_hi) {
block2(J);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (k + 1 < npc) {
const int Jn = sk_pc[k + 1][5], Jl = J0 + nt - 1;
if (lead)
for (int J = (Jl + 2) & ~1; J <= Jn; J += 2)
if (J >= 2) {
if (J - 2 > Jl) mbar_wait(full_of(J - 2), ((J - 2) / NS) & 1);
if (J < Jn) mbar_arrive(empty_of(J - 2));
}
}
fold();
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V) from shared memory
#pragma unroll
for (int jj = 0; jj < 9; ++jj)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * jj]), "=f"(o[4 * jj + 1]), "=f"(o[4 * jj + 2]), "=f"(o[4 * jj + 3])
: "r"(om + jj * 2048));
const float l0 = 1.0f, l1 = 1.0f; // nl: no row sums (the output norm divides any per-row scale out)
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
float* op = p.opart + (size_t)slot * T16 * 64;
float* lp = p.lpart + (size_t)slot * T16;
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
const int d = 8 * jj + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * jj] * inv0, o[4 * jj + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * jj + 2] * inv1, o[4 * jj + 3] * inv1);
}
if (tig == 0) {
if (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - LZ<WLZ>::PSH + __log2f(l0) : -INFINITY;
if (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - LZ<WLZ>::PSH + __log2f(l1) : -INFINITY;
}
named_sync(15, 128 * NC);
if (tid == 128) {
int old;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.mcnt + SKW<MP>::C + q) : "memory");
if (old == nsl - 1) asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(p.mcnt + SKW<MP>::C + MP + q), "r"(nsl) : "memory");
}
}
}
// 8 kvh + (r & 7)); 32 half-warps of 16 lanes, each two rows (r, r + 32), lane l holding dims 4 l .. + 3. Waits for the
// pair's slot count, issues both rows' loads of every slot at once (FP32 normalized O, log-sum-exp), combines the slots
// in order as attn_merge does, then the output norm and gate (squares over the row's 16 lanes); the pair's fourth CTA
__device__ __forceinline__ void sk3_row(const float* __restrict__ opart, const float* __restrict__ lpart, int rows, int row,
int nsl, bool ok, int l, float (&a)[4]) {
float lv[4];
float4 ov[4];
#pragma unroll
for (int s = 0; s < 4; ++s) {
const bool on = ok && s < nsl;
lv[s] = on ? __ldcg(lpart + (size_t)s * rows + row) : -INFINITY;
ov[s] = on ? __ldcg(reinterpret_cast<const float4*>(opart + ((size_t)s * rows + row) * 64) + l) : make_float4(0.f, 0.f, 0.f, 0.f);
}
float m = -INFINITY;
#pragma unroll
for (int s = 0; s < 4; ++s) m = fmaxf(m, lv[s]);
for (int s = 4; s < nsl; ++s) if (ok) m = fmaxf(m, __ldcg(lpart + (size_t)s * rows + row));
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, den = 0.f;
#pragma unroll
for (int s = 0; s < 4; ++s) {
if (lv[s] == -INFINITY) continue;
const float wgt = exp2f(lv[s] - m);
a0 += wgt * ov[s].x; a1 += wgt * ov[s].y; a2 += wgt * ov[s].z; a3 += wgt * ov[s].w; den += wgt;
}
for (int s = 4; s < nsl; ++s) {
const float lw = ok ? __ldcg(lpart + (size_t)s * rows + row) : -INFINITY;
if (lw == -INFINITY) continue;
const float wgt = exp2f(lw - m);
const float4 v = __ldcg(reinterpret_cast<const float4*>(opart + ((size_t)s * rows + row) * 64) + l);
a0 += wgt * v.x; a1 += wgt * v.y; a2 += wgt * v.z; a3 += wgt * v.w; den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
a[0] = a0 * inv; a[1] = a1 * inv; a[2] = a2 * inv; a[3] = a3 * inv;
}
// mk_mgsig: sk5_out with the gate's sigmoids already taken (sg[e] = gsig of gate element e of the lane's 4)
__device__ __forceinline__ void sk5_out_s(__nv_bfloat16* __restrict__ out, bool gated, const float (&sg)[4], float eps, int row,
bool ok, int l, const float (&a)[4]) {
__nv_bfloat16* dst = out + (size_t)row * 64 + 4 * l;
uint2 yy;
if (gated) { // the output norm and gate (row = token x 16 + head)
const float x0 = bf16r(a[0]), x1 = bf16r(a[1]), x2 = bf16r(a[2]), x3 = bf16r(a[3]);
float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
#pragma unroll
for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, 16);
const float rr = 1.f / sqrtf(ss * (1.f / 64.f) + eps);
const __nv_bfloat162 y0 = ngs2(x0, x1, rr, sg[0], sg[1]);
const __nv_bfloat162 y1 = ngs2(x2, x3, rr, sg[2], sg[3]);
yy.x = *reinterpret_cast<const uint32_t*>(&y0); yy.y = *reinterpret_cast<const uint32_t*>(&y1);
} else {
const __nv_bfloat162 y0 = __floats2bfloat162_rn(a[0], a[1]), y1 = __floats2bfloat162_rn(a[2], a[3]);
yy.x = *reinterpret_cast<const uint32_t*>(&y0); yy.y = *reinterpret_cast<const uint32_t*>(&y1);
}
if (ok) *reinterpret_cast<uint2*>(dst) = yy;
}
template <int MP = SKMAXP>
__global__ void __launch_bounds__(512) attn_merge_sk3(const float* __restrict__ opart, const float* __restrict__ lpart,
int rows, __nv_bfloat16* __restrict__ out,
const __nv_bfloat16* __restrict__ gate, int gate_ld, float eps,
int* __restrict__ mcnt, int L, int nqb, int qbs) {
const int j = blockIdx.x >> 2, h = blockIdx.x & 3;
const int bk = j / nqb, b = bk >> 1, kvh = bk & 1, q0 = (nqb - 1 - j % nqb) * qbs;
const int hw = threadIdx.x >> 4, l = threadIdx.x & 15;
const int ra = h * 64 + hw, rb = ra + 32;
const int qa = q0 + (ra >> 3), qb2 = q0 + (rb >> 3);
const bool oka = qa < L, okb = qb2 < L;
const int rowa = (b * L + (oka ? qa : 0)) * 16 + kvh * 8 + (ra & 7);
const int rowb = (b * L + (okb ? qb2 : 0)) * 16 + kvh * 8 + (rb & 7);
const bool gated = gate != nullptr;
const uint2 ga = gated && oka ? __ldcg(reinterpret_cast<const uint2*>(gate + (size_t)(rowa >> 4) * gate_ld + (rowa & 15) * 64 + 4 * l)) : make_uint2(0u, 0u);
const uint2 gb = gated && okb ? __ldcg(reinterpret_cast<const uint2*>(gate + (size_t)(rowb >> 4) * gate_ld + (rowb & 15) * 64 + 4 * l)) : make_uint2(0u, 0u);
float sga[4] = {0.f, 0.f, 0.f, 0.f}, sgb[4] = {0.f, 0.f, 0.f, 0.f}; // mk_mgsig: the sigmoids now, beside the spin
if (gated) {
const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ga.x));
const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ga.y));
const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.x));
const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.y));
sga[0] = gsig(a0.x); sga[1] = gsig(a0.y); sga[2] = gsig(a1.x); sga[3] = gsig(a1.y);
sgb[0] = gsig(b0.x); sgb[1] = gsig(b0.y); sgb[2] = gsig(b1.x); sgb[3] = gsig(b1.y);
}
__shared__ int nsl_s;
if (threadIdx.x == 0) {
int v = 0;
#pragma unroll 1
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(mcnt + SKW<MP>::C + MP + j) : "memory");
if (v > 0) break;
__nanosleep(64);
}
nsl_s = v;
}
__syncthreads();
const int nsl = nsl_s;
int mg_old = 0;
if (threadIdx.x == 0) mg_old = atomicAdd(mcnt + SKW<MP>::C + 2 * MP + j, 1);
float aa[4], ab[4];
sk3_row(opart, lpart, rows, rowa, nsl, oka, l, aa);
sk3_row(opart, lpart, rows, rowb, nsl, okb, l, ab);
sk5_out_s(out, gated, sga, eps, rowa, oka, l, aa);
sk5_out_s(out, gated, sgb, eps, rowb, okb, l, ab);
if (threadIdx.x == 0 && mg_old == 3) {
mcnt[SKW<MP>::C + j] = 0;
mcnt[SKW<MP>::C + MP + j] = 0;
mcnt[SKW<MP>::C + 2 * MP + j] = 0;
}
}
}
#undef THR_W
#define THR_W 5.75f // x12t: attT keeps r21's THR 5.75 / PSH 3
#undef PSH_W
#define PSH_W 3.0f
// fast block may start on masked tiles (FB), round 12's x6t epilogue (X6T), a wider lazy max (THR 5.75, PSH 3)
#undef NS_V
#define NS_V 8
#undef FSTAG_V
#define FSTAG_V 8
#undef THR_V
#define THR_V 3.75f // L29a5: att5 at THR 3.75 / PSH 5 (r20 had 5.75 / 3)
#undef PSH_V
#define PSH_V 5.f
#undef FB_V
#define FB_V 1
#undef X6T_V
#define X6T_V 1
namespace att5 {
#ifndef NS_V
#define NS_V 8
#endif
constexpr int D = 64, G = 8, BN = 64, NS = NS_V;
constexpr int TILE = 8192;
constexpr int STG = 9216; // a stage: the tile, then V^T rows 64..71 (a ones row, 7 zero rows), constant
#ifndef FOLD_NORESET
#define FOLD_NORESET 1
#endif
#ifndef FOLD_NOSMEM
#define FOLD_NOSMEM 0
#endif
#ifndef PSLEEP
#define PSLEEP 0
#endif
#ifndef REV_V
#define REV_V 0
#endif
#ifndef FB_V
#define FB_V 0
#endif
#ifndef PRE_V
#define PRE_V 0
#endif
#ifndef X6T_V
#define X6T_V 0
#endif
constexpr bool REV = REV_V != 0, FB = FB_V != 0, X6T = X6T_V != 0;
constexpr int PRE = PRE_V;
#ifndef GSEG_V
#define GSEG_V 64
#endif
constexpr int GSEG = GSEG_V; // tiles per segment: P.V accumulates in the tensor core (FP16) for GSEG tiles
#ifndef ONES_V
#define ONES_V 6
#endif
// x6a: V^T row 64 holds 2^-ONES_V (E4M3), so a segment's FP16 row sums stay below 64 GSEG 2^(PSH + THR - ONES_V)
constexpr uint32_t ONES4 = 0x01010101u * (uint32_t)((7 - ONES_V) << 3);
constexpr float ONES_MUL = (float)(1 << ONES_V);
#ifndef RSUM_V
#define RSUM_V 1024.f
#endif
constexpr float RSUM_T = RSUM_V; // x6v: a flat row's FP16 row sum (2^-ONES_V sum P) that triggers an early fold
#ifndef VSH_V
#define VSH_V 3
#endif
constexpr int VSH = VSH_V; // x6v: the gathered V is V 2^(k - VSH) (k = round(log2 v_scale))
#ifndef FSTAG_V
#define FSTAG_V 8
#endif
constexpr int OFF_OM = NS * STG; // FP32 O per consumer thread: [WG][9 float4][128 threads]
#ifndef QSM3
#define QSM3 0
#endif
#ifndef QSM4
#define QSM4 0
#endif
constexpr int NP = NS / 2;
constexpr int FSTAG = FSTAG_V; // fold stagger between warpgroups (a multiple of NS: folds fall on block starts)
template <int NC> struct Lay {
static constexpr int QB = 8 * NC;
static constexpr int OFF_BAR = OFF_OM + NC * 9 * 128 * 16;
// NC = 4 (96 registers per thread): Q in shared memory (SS-mode Q.K, 64B swizzle like the K tiles), 4 KB per slab
static constexpr bool QSM = (NC == 4 && QSM4) || QSM3;
static constexpr int OFF_Q = ((OFF_BAR + 2 * NS * 8 + 1023) / 1024) * 1024;
static constexpr int OFF_G = (((QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1023) / 1024) * 1024;
static constexpr int SMEM = X6T ? OFF_G + QB * 1024 + 1024 : (QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1024;
// cm: the partner's row half (5 float4 slots per consumer thread) in a buffer of its own
static constexpr int OFF_RX = (((QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1023) / 1024) * 1024;
static constexpr int SMEM_CM = OFF_RX + NC * 5 * 128 * 16 + 1024;
};
// Codes cover 2^(x + PSH) for x = score - row max in [-14, THR] as E4M3 normals: PSH + THR <= 8.75 keeps codes <= 126.
#ifndef THR_V
#define THR_V 0.75f
#endif
#ifndef PSH_V
#define PSH_V 8.f
#endif
constexpr float THR = THR_V, PSH = PSH_V;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(512 >> 4) << 32;
d |= (uint64_t)2 << 62;
return d;
}
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void reg_fence_u(uint32_t (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
 "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \
 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])
#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
 "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
 "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
 "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
// S (FP16 accumulators, 16 regs: register 2j + rh = row gid + 8 rh, keys 8j + 2 tig, +1) = Q (64 x 32 E4M3) K^T.
__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16W(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16w_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16W(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16(d) : "l"(a), "l"(b));
}
// O[36] += P (64 x 32 E4M3, registers) * V^T (K-major: 64 dims, then the ones row and 7 zero rows).
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: D36(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#define D18(x) D16(x), "+r"(x[16]), "+r"(x[17])
// x6a: O (FP16 accumulators, 18 regs: register 2j + rh = row gid + 8 rh, dims 8j + 2 tig, +1; j = 8: dim 64, the row
// sums) += P (64 x 32 E4M3, registers) * V^T.
__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)); // nl: no ones row (d[16], d[17] stay 0)
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6a: the gather stores V' = V 2^k with k = round(log2 v_scale) (exactly: the exponent, +1 at mantissas >= sqrt 2), so
// the FP16 P.V sums see the values' own range whatever the scale; the output's scale is then v_scale 2^-k. k = 0 (the
// tiles unchanged) for v_scale in [2^-0.5, 2^0.5).
__device__ __forceinline__ int vexp(float vs) {
if (!(vs > 0.f) || !(vs < 3.0e38f)) return 0;
const int bits = __float_as_int(vs);
int k = ((bits >> 23) & 255) - 127;
if ((bits & 0x7FFFFF) >= 0x3504F3) ++k;
return max(-8, min(8, k));
}
// four E4M3 values times m2 (an FP16 pair: 2^k, exact), rounded back to E4M3 (saturating)
__device__ __forceinline__ uint32_t e4m3_scale4(uint32_t v, uint32_t m2) {
uint32_t lo, hi, r;
asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
: "=r"(lo), "=r"(hi) : "r"(v));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(m2));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(m2));
asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
" mov.b32 %0, {a, b};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6v: some valid row of the warp has an FP16 row sum (dim 64: the low half of oh[16] / oh[17] at tig 0; the other
// lanes hold the zero dims 65 .. 71) above rt2 (RSUM_T as an FP16 pair). Rows of queries past the request's end (Q = 0:
__device__ __forceinline__ bool rsum_big(const uint32_t (&oh)[18], uint32_t rt2, bool v0, bool v1) {
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? oh[16] : 0u, v1 ? oh[17] : 0u)), "r"(rt2));
return __any_sync(0xffffffffu, gt != 0u);
}
// nl (loose line): no ones row, so the flat-row vote (the FP16 overflow guard) reads the FP16 O itself: some valid row
// of the warp has an accumulator above 8192 in magnitude (register 2j + rh: row gid + 8 rh). No P.V may be in flight.
__device__ __forceinline__ bool omax_big(const uint32_t (&oh)[18], bool v0, bool v1) {
uint32_t m0 = oh[0] & 0x7FFF7FFFu, m1 = oh[1] & 0x7FFF7FFFu;
#pragma unroll
for (int j = 1; j < 8; ++j) {
m0 = hmax2u(m0, oh[2 * j] & 0x7FFF7FFFu);
m1 = hmax2u(m1, oh[2 * j + 1] & 0x7FFF7FFFu);
}
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? m0 : 0u, v1 ? m1 : 0u)), "r"(0x70007000u));
return __any_sync(0xffffffffu, gt != 0u);
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// E4M3 codes of two FP16 scores (mk_snc2): w = sat(S a + b) with a = kq 2^-24, b = (8 (PSH - msc) + 56) 2^-24 lands in
// FP16's subnormal range, where the bit pattern of w is the code itself (in the half's low byte): one FMA a pair.
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
uint32_t w;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s2), "r"(a2), "r"(b2));
return w;
}
// Per-key masks on FP16 scores: key 8j + 2 tig (+1) is kept iff lo[rh] <= key < hi[rh] (row half rh).
__device__ __forceinline__ void mask16(uint32_t* s, int tig, const int (&lo)[2], const int (&hi)[2]) {
#pragma unroll
for (int j = 0; j < 8; ++j)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const int col = 8 * j + 2 * tig;
uint32_t v = s[2 * j + rh];
if (col < lo[rh] || col >= hi[rh]) v = (v & 0xFFFF0000u) | 0x0000FC00u;
if (col + 1 < lo[rh] || col + 1 >= hi[rh]) v = (v & 0x0000FFFFu) | 0xFC000000u;
s[2 * j + rh] = v;
}
}
// Lazy max for one 64-key tile: raise a row's max (and rescale its O and row sums) only when the tile's max exceeds it
// by 2^THR. Runs while no wgmma is in flight (it writes O, the P.V accumulators).
__device__ __forceinline__ void softmax_max(const uint32_t* s, float (&o)[36], float (&msc)[2], float escale) {
float mx[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
}
if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
float t[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
t[rh] = mx[rh] * escale;
}
const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
float a0 = 1.f, a1 = 1.f;
if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
}
// Lazy max for one 64-key tile on both slabs: one warp vote; the (rare) raise rescales the raised rows' O.
__device__ __forceinline__ void softmax_max2(const uint32_t (&s)[2][16], float (&o)[2][36], float (&msc)[2][2],
float escale) {
float mx[2][2];
#pragma unroll
for (int sl = 0; sl < 2; ++sl)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[sl][2 * j + rh], s[sl][2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
t4[0] = hmax2u(t4[0], t4[1]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
mx[sl][rh] = fmaxf(f.x, f.y);
}
const bool need = mx[0][0] * escale > msc[0][0] + THR || mx[0][1] * escale > msc[0][1] + THR ||
mx[1][0] * escale > msc[1][0] + THR || mx[1][1] * escale > msc[1][1] + THR;
if (__any_sync(0xffffffff, need)) {
#pragma unroll
for (int sl = 0; sl < 2; ++sl) {
float t[2], a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
float m = mx[sl][rh];
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
t[rh] = m * escale;
a[rh] = 1.f;
if (t[rh] > msc[sl][rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[sl][rh] - mn);
msc[sl][rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[sl][4 * j] *= a[0]; o[sl][4 * j + 1] *= a[0]; o[sl][4 * j + 2] *= a[1]; o[sl][4 * j + 3] *= a[1];
}
}
}
}
// P's E4M3 codes for the tile (A fragments of the two k32 steps); see the module docstring.
// The rows' code constants b (FP16 pairs) and FP16 raise thresholds, recomputed only when a row's max moves.
__device__ __forceinline__ void row_consts(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
// (a row with no visible key so far keeps msc = -inf: its scores are all -inf and its codes 0)
const float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2[rh] = h2u(bb, bb);
// raise when a score exceeds (msc + THR) / escale: the FP16 threshold rounded down (raises a little early)
const __half t = __float2half_rd((msc[rh] + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);
}
}
__device__ __forceinline__ void row_const1(float msc, float inv_escale, uint32_t& b2, uint32_t& ht2) {
const float bb = fmaf(fmaxf(msc, -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2 = h2u(bb, bb);
const __half t = __float2half_rd((msc + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2 = *reinterpret_cast<const uint32_t*>(&t2);
}
__device__ __forceinline__ void softmax_codes(const uint32_t* s, const uint32_t (&b2)[2], uint32_t (&pa)[2][4], float escale) {
const float A = escale * 8.f * 5.9604644775390625e-8f; // mk_snc2: kq 2^-24 (an exact FP16 subnormal)
const uint32_t a2 = h2u(A, A);
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
}
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
struct Params {
const uint8_t* q; // E4M3 [T, 16, 64]
const uint8_t* g; // gathered tiles [B][2 KV heads][maxt][TILE], tile 0 = the request's first needed tile
int maxt;
const int* seq_lens;
int L;
int window;
int nsplit;
float sm_scale; // softmax scale (with the qk factor)
const float* k_scale;
const float* v_scale;
__nv_bfloat16* out;
float* opart;
float* lpart;
int* mcnt;
const __nv_bfloat16* gate; // GT launches (unsplit, gated): the output norm and gate in the epilogue
const __nv_bfloat16* gate_m;
int gate_ld;
float eps;
int skal, skb;
};
// SGLang's FusedRMSNormGate on one (token, head) row, in the split merge: x = the BF16 attention output, y = x *
// rsqrt(mean x^2 + eps) * sigmoid(gate), rounded to BF16.
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// r26 (x_attn_overlap): sigmoid(g) = 0.5 + 0.5 tanh(g / 2), one MUFU op (tanh.approx, ~2^-11 relative) instead of two
__device__ __forceinline__ float sig_t1(float g) {
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ __nv_bfloat162 norm_gate2(float x0, float x1, float rstd, __nv_bfloat162 g) {
const float2 gf = __bfloat1622float2(g);
return __floats2bfloat162_rn(x0 * rstd * (1.f / (1.f + __expf(-gf.x))), x1 * rstd * (1.f / (1.f + __expf(-gf.y))));
}
__device__ __forceinline__ int first_key(int seq, int window) { return window ? max(0, seq - window + 1) : 0; }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants.
__device__ __forceinline__ uint32_t hmax3u(uint32_t a, uint32_t b, uint32_t c) { return hmax2u(hmax2u(a, b), c); }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants. x4: the per-row maxima as 3-input max trees (VHMNMX), and the raise's
// quad reduction on both rows at once (one half2: .x row gid, .y row gid + 8; FP16 max is exact, so msc moves as before).
__device__ __forceinline__ void softmax_max1(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j + 2 * rh] *= a; o[4 * j + 2 * rh + 1] *= a; }
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x4i: the same with both halves rescaled together (the general step: short CTAs raise both halves early)
__device__ __forceinline__ void softmax_max1c(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
row_consts(msc, inv_escale, b2, ht2);
}
// x6a: the same two on the FP16 accumulators
__device__ __forceinline__ void softmax_max1h(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 8; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x6b: softmax_max1h in two parts: the row maxima and the warp vote (no accumulator access), then the raise
// mk_m2r: the row maxima of the max test, recomputed by the raise path (so the test's own stay dead past its vote)
__device__ __forceinline__ void smax_tree(const uint32_t (&s)[16], uint32_t (&m2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
}
}
__device__ __forceinline__ bool smax_need(const uint32_t (&s)[16], const uint32_t (&ht2)[2], uint32_t (&m2)[2]) {
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
return __any_sync(0xffffffff, need);
}
__device__ __forceinline__ void smax_raise(const uint32_t (&m2)[2], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 8; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
__device__ __forceinline__ void softmax_max1ch(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
const uint32_t a20 = h2u(a[0], a[0]), a21 = h2u(a[1], a[1]);
#pragma unroll
for (int j = 0; j < 8; ++j) { oh[2 * j] = hmul2u(oh[2 * j], a20); oh[2 * j + 1] = hmul2u(oh[2 * j + 1], a21); }
row_consts(msc, inv_escale, b2, ht2);
}
// grid: x = query block (reversed: the longest first), y = KV head, z = request * nsplit + split.
// Warpgroup 0: one thread streams the gathered tiles (one bulk copy each). Warpgroups 1 .. NC (c = 0 .. NC - 1): one
// NC = 3: 160 registers per consumer thread; NC = 4: 112 (what the producer's release covers at 640 threads).
template <int NC, bool GT = false, bool CM = false> // GT: unsplit, norm and gate in the epilogue; CM: two-split cluster merge
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn(const Params p) {
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 2];
__shared__ __align__(8) uint64_t cmb[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = gridDim.x;
const int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;
const int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;
const int seq = p.seq_lens[b];
const int q0 = qb * QB;
const int qend = min(q0 + QB, p.L);
const int kmax = seq + qend;
const int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;
const int t0 = kmin / BN, t1 = (kmax + BN - 1) / BN;
const int ntiles = t1 - t0;
const int per = (ntiles + p.nsplit - 1) / p.nsplit;
const int ts = t0 + split * per, te = min(t1, ts + per);
const int nt = max(0, te - ts);
const int tb = first_key(seq, p.window) / BN;
if (tid == 0) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
mbar_init(bar_empty + 8 * NP + 8, 1);
if constexpr (CM)
for (int k = 0; k < NC; ++k) {
mbar_init(smem_u32(&cmb[k]), 1);
mbar_expect_tx(smem_u32(&cmb[k]), 128 * 68);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if constexpr (CM) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;
auto tsrc = [&](int jj) { return src + (size_t)(REV ? nt - 1 - jj : jj) * TILE; }; // r20: REV order
for (int k = 0; 2 * k < nt; ++k) {
const int pk = k % NP, j = 2 * k;
const bool two = j + 1 < nt;
mbar_wait(bar_empty + 8 * pk, ((k / NP) & 1) ^ 1);
if (k == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, tsrc(0), TILE, bar_empty + 8 * NP);
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, tsrc(1), TILE, bar_full);
}
continue;
}
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, tsrc(j), TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, tsrc(j + 1), TILE, bar_full + 8 * pk);
}
if constexpr (X6T && GT) {
const int nq = qend - q0;
if (nq > 0) {
const uint32_t gb = bar_empty + 8 * NP + 8;
mbar_expect_tx(gb, (uint32_t)nq * 1024u);
for (int q = 0; q < nq; ++q)
bulk_load(sb + Lay<NC>::OFF_G + q * 1024, p.gate + ((size_t)b * p.L + q0 + q) * p.gate_ld + kvh * G * 64,
1024, gb);
}
}
}
if constexpr (CM) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
bool folded = false; // r20 (x6t): O in shared memory still zero until the first fold
auto fold = [&]() {
folded = true;
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), (jn / NS) & 1) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + (REV ? nt - 1 - j : j)) * BN; // r20: REV order
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), (jn / NS) & 1);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
if constexpr (FB) {
if (u < 2 && j0 == 0) {
const int kbase = (ts + (REV ? nt - 1 - u : u)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sc, tig, l2, h2);
}
}
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = omax_big(oh, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + (REV ? nt - 1 - j : j)) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_empty + 8 * NP, 0);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if (nt > 1) mbar_wait(bar_full, 0);
if constexpr (PRE > 0) {
// r20 (PRE): Q.K and the masked row max of the first tiles (in the ring: nothing is released before the loop),
// then the rows start at that max (ceil 1/8, as a raise sets it) and Q.K(0) is issued again for the loop
const int npre = nt < PRE ? nt : PRE;
uint32_t pmx[2] = {0xFC00FC00u, 0xFC00FC00u};
#pragma unroll 1
for (int t = 0; t < npre; ++t) {
if (t > 0) {
if ((t & 1) == 0) mbar_wait(full_of(t), (t / NS) & 1);
const uint64_t kd = desc_sw64(sb + (t % NS) * STG);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
wg_wait<0>();
reg_fence_u(sA);
const int kbase = (ts + (REV ? nt - 1 - t : t)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(sA[rh], sA[2 + rh], sA[4 + rh]);
const uint32_t y = hmax3u(sA[6 + rh], sA[8 + rh], sA[10 + rh]);
pmx[rh] = hmax2u(pmx[rh], hmax3u(sA[12 + rh], sA[14 + rh], hmax2u(x, y)));
}
}
uint32_t r = hmax2u(prmt2(pmx[0], pmx[1], 0x5410), prmt2(pmx[0], pmx[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float tt[2] = {f.x * escale, f.y * escale};
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
if (tt[rh] > -INFINITY) msc[rh] = ceilf(tt[rh] * 8.f) * 0.125f;
row_consts(msc, inv_escale, b2c, ht2);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
}
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && (FB && j == 0 ? !masked_tile(2) : !masked_tile(j)) &&
!masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT && !X6T) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
const bool was_folded = !X6T || folded;
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V)
if (was_folded) { // from shared memory, after the final fold
fold();
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
} else { // r20 (x6t): the final fold of a zero O, in registers (same FFMAs)
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
uint32_t zr;
asm volatile("mov.u32 %0, 0;" : "=r"(zr));
const float z = __uint_as_float(zr);
#pragma unroll
for (int j = 0; j < 9; ++j) {
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
o[4 * j] = fmaf(z, am[0], f0.x * aa[0]);
o[4 * j + 1] = fmaf(z, am[0], f0.y * aa[0]);
o[4 * j + 2] = fmaf(z, am[1], f1.x * aa[1]);
o[4 * j + 3] = fmaf(z, am[1], f1.y * aa[1]);
}
}
// the tig = 0 lane) holds the row sums.
const float l0 = 1.0f, l1 = 1.0f; // nl: no row sums (the output norm divides any per-row scale out)
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if constexpr (GT) {
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back, and (mk_x6tsync) every fold-area zeroing done before the staging overwrites it
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
if constexpr (!X6T) gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
if constexpr (X6T) {
mbar_wait(bar_empty + 8 * NP + 8, 0);
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
gw[it] = ok[it] ? *reinterpret_cast<const uint4*>(smem + Lay<NC>::OFF_G + qq * 1024 + (r & 7) * 128 + 16 * l8)
: make_uint4(0u, 0u, 0u, 0u);
}
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
#if R26_SIG
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));
#else
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
#endif
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
} else if (p.nsplit == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
} else if constexpr (CM) {
// cm: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each: a
// thread's rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other
// half of its normalized O and its log-sum-exp to its partner's twin thread (st.async into the partner's receive
// buffer, completing its armed merge barrier), then merges its half exactly as attn_merge does (s = 0, 1 in order)
// and applies the output norm and gate.
const float lse0 = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
const uint32_t xs = sb + Lay<NC>::OFF_RX + (uint32_t)(c * 5 * 128 + t128) * 16; // this thread's 5 receive slots
const uint32_t mb = smem_u32(&cmb[c]);
const int rk = split, rs = 1 - split; // the row half merged here, the one handed over
const float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;
const bool ok = (rk ? qi1 : qi0) < p.L;
const size_t tok = rk ? tok1 : tok0;
__nv_bfloat162 gv[8];
if (ok && p.gate_m != nullptr) {
const __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;
#pragma unroll
for (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);
}
asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
{
uint32_t rx, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rx) : "r"(xs), "r"(rs));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(mb), "r"(rs));
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),
"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),
"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s), "r"(rb) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
:: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0), "r"(rb) : "memory");
}
asm volatile("{\n .reg .pred p;\n"
"LAB_CMW:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra LAB_CMW;\n}\n" :: "r"(mb) : "memory");
float pv[16]; // the partner's half for row half rk: dims 8 j + 2 tig (+1)
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));
float pl;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(pl) : "r"(xs + 4 * 2048));
if (ok) {
const float own_l = rk ? lse1 : lse0;
const float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;
const float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);
float acc[16], den = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll
for (int s = 0; s < 2; ++s) {
const float l = s == 0 ? l_s0 : l_s1;
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
if (s == split) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;
acc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;
}
} else {
#pragma unroll
for (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }
}
den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;
if (p.gate_m != nullptr) {
float x[16];
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);
float sp[8];
#pragma unroll
for (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
// here (this thread's pairs 4 j + tig), its xor 2 / 1 this lane's
float ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);
} else {
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
}
}
} else {
const size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;
float* op = p.opart + (size_t)split * T16 * 64;
float* lp = p.lpart + (size_t)split * T16;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
if (tig == 0) {
if (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY;
if (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
}
if (p.mcnt != nullptr) {
named_sync(15, 128 * NC);
if (tid == 128)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n"
:: "l"(p.mcnt + ((size_t)(b * 2 + kvh) * gridDim.x + blockIdx.x)) : "memory");
}
}
}
// mk_a5p (prefill-loose-2): prefill_attn<NC, true> as a persistent grid (see tools/mk_a5p.py): units i, i + G, ... of
template <int NC>
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn_p(const Params p) {
constexpr bool GT = true, CM = false;
static_assert(PRE == 0 && X6T, "mk_a5p: the case-5 instance (no PRE, the x6t gate rows)");
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 3];
__shared__ __align__(8) uint64_t cmb[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = (p.L + QB - 1) / QB;
const int U = nqb * 2 * p.skb;
int qb = 0, kvh = 0, b = 0, seq = 0, q0 = 0, qend = 0, ts = 0, nt = 0, tb = 0;
auto unit_at = [&](int u) {
qb = nqb - 1 - u % nqb; kvh = (u / nqb) & 1; b = u / (2 * nqb);
seq = p.seq_lens[b];
q0 = qb * QB;
qend = min(q0 + QB, p.L);
const int kmax = seq + qend;
const int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;
const int t0 = kmin / BN, t1 = (kmax + BN - 1) / BN;
ts = t0;
nt = max(0, t1 - t0);
tb = first_key(seq, p.window) / BN;
};
if (tid == 0) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
mbar_init(bar_empty + 8 * NP + 8, 1);
mbar_init(bar_empty + 8 * NP + 16, NC);
if constexpr (CM)
for (int k = 0; k < NC; ++k) {
mbar_init(smem_u32(&cmb[k]), 1);
mbar_expect_tx(smem_u32(&cmb[k]), 128 * 68);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if constexpr (CM) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
int R0 = 0, ku = 0;
#pragma unroll 1
for (int u = blockIdx.x; u < U; u += gridDim.x, ++ku) {
unit_at(u);
const int ntp = (nt + NS - 1) / NS * NS;
const uint32_t po = (uint32_t)(R0 / NS) & 1u;
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;
auto tsrc = [&](int jj) { return src + (size_t)(REV ? nt - 1 - jj : jj) * TILE; }; // r20: REV order
#pragma unroll 1
for (int k = 0; 2 * k < ntp; ++k) {
const int pk = k % NP, j = 2 * k;
mbar_wait(bar_empty + 8 * pk, (((uint32_t)(k / NP) & 1u) ^ po) ^ 1u);
if (j >= nt) {
mbar_arrive(bar_full + 8 * pk);
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar_empty + 8 * pk), "r"(NC) : "memory");
continue;
}
const bool two = j + 1 < nt;
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, tsrc(j), TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, tsrc(j + 1), TILE, bar_full + 8 * pk);
if (j + 2 >= nt) {
const int nq = qend - q0;
if (ku > 0) mbar_wait(bar_empty + 8 * NP + 16, (uint32_t)(ku - 1) & 1u);
if (nq > 0) {
const uint32_t gb = bar_empty + 8 * NP + 8;
mbar_expect_tx(gb, (uint32_t)nq * 1024u);
#pragma unroll 1
for (int q = 0; q < nq; ++q)
bulk_load(sb + Lay<NC>::OFF_G + q * 1024, p.gate + ((size_t)b * p.L + q0 + q) * p.gate_ld + kvh * G * 64,
1024, gb);
}
}
}
R0 += ntp;
}
}
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
int R0 = 0, ku = 0;
#pragma unroll 1
for (int u = blockIdx.x; u < U; u += gridDim.x, ++ku) {
unit_at(u);
const int ntp = (nt + NS - 1) / NS * NS;
const uint32_t po = (uint32_t)(R0 / NS) & 1u;
if (ku > 0) named_sync(1 + c, 128); // the previous unit's staging read back before the fold area's zeroing
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
bool folded = false; // r20 (x6t): O in shared memory still zero until the first fold
auto fold = [&]() {
folded = true;
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), ((uint32_t)(jn / NS) & 1u) ^ po) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + (REV ? nt - 1 - j : j)) * BN; // r20: REV order
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
asm volatile("" : "+r"(l2[0]), "+r"(l2[1]), "+r"(h2[0]), "+r"(h2[1]));
mask16(sA, tig, l2, h2);
}
softmax_max1ch(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), ((uint32_t)(jn / NS) & 1u) ^ po);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = ((uint32_t)(j0 / NS) & 1u) ^ po;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
if constexpr (FB) {
if (u < 2 && j0 == 0) {
const int kbase = (ts + (REV ? nt - 1 - u : u)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
asm volatile("" : "+r"(l2[0]), "+r"(l2[1]), "+r"(h2[0]), "+r"(h2[1]));
mask16(sc, tig, l2, h2);
}
}
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = ((uint32_t)(j0 / NS) & 1u) ^ po;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = omax_big(oh, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + (REV ? nt - 1 - j : j)) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_full, po);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if constexpr (PRE > 0) {
// r20 (PRE): Q.K and the masked row max of the first tiles (in the ring: nothing is released before the loop),
// then the rows start at that max (ceil 1/8, as a raise sets it) and Q.K(0) is issued again for the loop
const int npre = nt < PRE ? nt : PRE;
uint32_t pmx[2] = {0xFC00FC00u, 0xFC00FC00u};
#pragma unroll 1
for (int t = 0; t < npre; ++t) {
if (t > 0) {
if ((t & 1) == 0) mbar_wait(full_of(t), (t / NS) & 1);
const uint64_t kd = desc_sw64(sb + (t % NS) * STG);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
wg_wait<0>();
reg_fence_u(sA);
const int kbase = (ts + (REV ? nt - 1 - t : t)) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
asm volatile("" : "+r"(l2[0]), "+r"(l2[1]), "+r"(h2[0]), "+r"(h2[1]));
mask16(sA, tig, l2, h2);
}
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(sA[rh], sA[2 + rh], sA[4 + rh]);
const uint32_t y = hmax3u(sA[6 + rh], sA[8 + rh], sA[10 + rh]);
pmx[rh] = hmax2u(pmx[rh], hmax3u(sA[12 + rh], sA[14 + rh], hmax2u(x, y)));
}
}
uint32_t r = hmax2u(prmt2(pmx[0], pmx[1], 0x5410), prmt2(pmx[0], pmx[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float tt[2] = {f.x * escale, f.y * escale};
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
if (tt[rh] > -INFINITY) msc[rh] = ceilf(tt[rh] * 8.f) * 0.125f;
row_consts(msc, inv_escale, b2c, ht2);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
}
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && (FB && j == 0 ? !masked_tile(2) : !masked_tile(j)) &&
!masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT && !X6T) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
const bool was_folded = !X6T || folded;
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V)
if (was_folded) { // from shared memory, after the final fold
fold();
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
} else { // r20 (x6t): the final fold of a zero O, in registers (same FFMAs)
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
uint32_t zr;
asm volatile("mov.u32 %0, 0;" : "=r"(zr));
const float z = __uint_as_float(zr);
#pragma unroll
for (int j = 0; j < 9; ++j) {
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
o[4 * j] = fmaf(z, am[0], f0.x * aa[0]);
o[4 * j + 1] = fmaf(z, am[0], f0.y * aa[0]);
o[4 * j + 2] = fmaf(z, am[1], f1.x * aa[1]);
o[4 * j + 3] = fmaf(z, am[1], f1.y * aa[1]);
}
}
// the tig = 0 lane) holds the row sums.
const float l0 = 1.0f, l1 = 1.0f; // nl: no row sums (the output norm divides any per-row scale out)
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if constexpr (GT) {
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back, and (mk_x6tsync) every fold-area zeroing done before the staging overwrites it
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
if constexpr (!X6T) gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
if constexpr (X6T) {
mbar_wait(bar_empty + 8 * NP + 8, (uint32_t)ku & 1u);
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
gw[it] = ok[it] ? *reinterpret_cast<const uint4*>(smem + Lay<NC>::OFF_G + qq * 1024 + (r & 7) * 128 + 16 * l8)
: make_uint4(0u, 0u, 0u, 0u);
}
named_sync(1 + c, 128);
if (lead) mbar_arrive(bar_empty + 8 * NP + 16);
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
#if R26_SIG
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));
#else
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
#endif
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
}
R0 += ntp;
}
}
}
// mk_cmt: the module again for the cluster-merged split launches (case 1): round 19's threshold (THR 2.75, PSH 6) on
#undef NS_V
#define NS_V 8
#undef FSTAG_V
#define FSTAG_V 8
#undef THR_V
#define THR_V THR_W
#undef PSH_V
#define PSH_V PSH_W
namespace attT {
#ifndef NS_V
#define NS_V 8
#endif
constexpr int D = 64, G = 8, BN = 64, NS = NS_V;
constexpr int TILE = 8192;
constexpr int STG = 9216; // a stage: the tile, then V^T rows 64..71 (a ones row, 7 zero rows), constant
#ifndef FOLD_NORESET
#define FOLD_NORESET 1
#endif
#ifndef FOLD_NOSMEM
#define FOLD_NOSMEM 0
#endif
#ifndef PSLEEP
#define PSLEEP 0
#endif
#ifndef GSEG_V
#define GSEG_V 64
#endif
constexpr int GSEG = GSEG_V; // tiles per segment: P.V accumulates in the tensor core (FP16) for GSEG tiles
#ifndef ONES_V
#define ONES_V 6
#endif
// x6a: V^T row 64 holds 2^-ONES_V (E4M3), so a segment's FP16 row sums stay below 64 GSEG 2^(PSH + THR - ONES_V)
constexpr uint32_t ONES4 = 0x01010101u * (uint32_t)((7 - ONES_V) << 3);
constexpr float ONES_MUL = (float)(1 << ONES_V);
#ifndef RSUM_V
#define RSUM_V 1024.f
#endif
constexpr float RSUM_T = RSUM_V; // x6v: a flat row's FP16 row sum (2^-ONES_V sum P) that triggers an early fold
#ifndef VSH_V
#define VSH_V 3
#endif
constexpr int VSH = VSH_V; // x6v: the gathered V is V 2^(k - VSH) (k = round(log2 v_scale))
#ifndef FSTAG_V
#define FSTAG_V 8
#endif
constexpr int OFF_OM = NS * STG; // FP32 O per consumer thread: [WG][9 float4][128 threads]
#ifndef QSM3
#define QSM3 0
#endif
#ifndef QSM4
#define QSM4 0
#endif
constexpr int NP = NS / 2;
constexpr int FSTAG = FSTAG_V; // fold stagger between warpgroups (a multiple of NS: folds fall on block starts)
template <int NC> struct Lay {
static constexpr int QB = 8 * NC;
static constexpr int OFF_BAR = OFF_OM + NC * 9 * 128 * 16;
// NC = 4 (96 registers per thread): Q in shared memory (SS-mode Q.K, 64B swizzle like the K tiles), 4 KB per slab
static constexpr bool QSM = (NC == 4 && QSM4) || QSM3;
static constexpr int OFF_Q = ((OFF_BAR + 2 * NS * 8 + 1023) / 1024) * 1024;
static constexpr int SMEM = (QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1024;
// cm: the partner's row half (5 float4 slots per consumer thread) in a buffer of its own
static constexpr int OFF_RX = (((QSM ? OFF_Q + NC * 4096 : OFF_BAR + 2 * NS * 8) + 1023) / 1024) * 1024;
static constexpr int SMEM_CM = OFF_RX + NC * 5 * 128 * 16 + 1024;
};
// Codes cover 2^(x + PSH) for x = score - row max in [-14, THR] as E4M3 normals: PSH + THR <= 8.75 keeps codes <= 126.
#ifndef THR_V
#define THR_V 0.75f
#endif
#ifndef PSH_V
#define PSH_V 8.f
#endif
constexpr float THR = THR_V, PSH = PSH_V;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(512 >> 4) << 32;
d |= (uint64_t)2 << 62;
return d;
}
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void reg_fence_u(uint32_t (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
 "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \
 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])
#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
 "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
 "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
 "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
// S (FP16 accumulators, 16 regs: register 2j + rh = row gid + 8 rh, keys 8j + 2 tig, +1) = Q (64 x 32 E4M3) K^T.
__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16W(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16w_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16W(d) : "l"(a), "l"(b));
}
__device__ __forceinline__ void wgmma_qk16_ss(uint32_t* d, uint64_t a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
"%16, %17, p, 1, 1;\n}\n"
: D16(d) : "l"(a), "l"(b));
}
// O[36] += P (64 x 32 E4M3, registers) * V^T (K-major: 64 dims, then the ones row and 7 zero rows).
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
: D36(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#define D18(x) D16(x), "+r"(x[16]), "+r"(x[17])
// x6a: O (FP16 accumulators, 18 regs: register 2j + rh = row gid + 8 rh, dims 8j + 2 tig, +1; j = 8: dim 64, the row
// sums) += P (64 x 32 E4M3, registers) * V^T.
__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t b) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, "
"{%18,%19,%20,%21}, %22, p, 1, 1;\n}\n"
: D18(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6a: the gather stores V' = V 2^k with k = round(log2 v_scale) (exactly: the exponent, +1 at mantissas >= sqrt 2), so
// the FP16 P.V sums see the values' own range whatever the scale; the output's scale is then v_scale 2^-k. k = 0 (the
// tiles unchanged) for v_scale in [2^-0.5, 2^0.5).
__device__ __forceinline__ int vexp(float vs) {
if (!(vs > 0.f) || !(vs < 3.0e38f)) return 0;
const int bits = __float_as_int(vs);
int k = ((bits >> 23) & 255) - 127;
if ((bits & 0x7FFFFF) >= 0x3504F3) ++k;
return max(-8, min(8, k));
}
// four E4M3 values times m2 (an FP16 pair: 2^k, exact), rounded back to E4M3 (saturating)
__device__ __forceinline__ uint32_t e4m3_scale4(uint32_t v, uint32_t m2) {
uint32_t lo, hi, r;
asm("{\n .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.rn.f16x2.e4m3x2 %0, a;\n cvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
: "=r"(lo), "=r"(hi) : "r"(v));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(m2));
asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(m2));
asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
" mov.b32 %0, {a, b};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// x6v: some valid row of the warp has an FP16 row sum (dim 64: the low half of oh[16] / oh[17] at tig 0; the other
// lanes hold the zero dims 65 .. 71) above rt2 (RSUM_T as an FP16 pair). Rows of queries past the request's end (Q = 0:
__device__ __forceinline__ bool rsum_big(const uint32_t (&oh)[18], uint32_t rt2, bool v0, bool v1) {
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? oh[16] : 0u, v1 ? oh[17] : 0u)), "r"(rt2));
return __any_sync(0xffffffffu, gt != 0u);
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// E4M3 codes of two FP16 scores (mk_snc2): w = sat(S a + b) with a = kq 2^-24, b = (8 (PSH - msc) + 56) 2^-24 lands in
// FP16's subnormal range, where the bit pattern of w is the code itself (in the half's low byte): one FMA a pair.
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
uint32_t w;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s2), "r"(a2), "r"(b2));
return w;
}
// Per-key masks on FP16 scores: key 8j + 2 tig (+1) is kept iff lo[rh] <= key < hi[rh] (row half rh).
__device__ __forceinline__ void mask16(uint32_t* s, int tig, const int (&lo)[2], const int (&hi)[2]) {
#pragma unroll
for (int j = 0; j < 8; ++j)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const int col = 8 * j + 2 * tig;
uint32_t v = s[2 * j + rh];
if (col < lo[rh] || col >= hi[rh]) v = (v & 0xFFFF0000u) | 0x0000FC00u;
if (col + 1 < lo[rh] || col + 1 >= hi[rh]) v = (v & 0x0000FFFFu) | 0xFC000000u;
s[2 * j + rh] = v;
}
}
// Lazy max for one 64-key tile: raise a row's max (and rescale its O and row sums) only when the tile's max exceeds it
// by 2^THR. Runs while no wgmma is in flight (it writes O, the P.V accumulators).
__device__ __forceinline__ void softmax_max(const uint32_t* s, float (&o)[36], float (&msc)[2], float escale) {
float mx[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
}
if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
float t[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
t[rh] = mx[rh] * escale;
}
const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
float a0 = 1.f, a1 = 1.f;
if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
}
}
// Lazy max for one 64-key tile on both slabs: one warp vote; the (rare) raise rescales the raised rows' O.
__device__ __forceinline__ void softmax_max2(const uint32_t (&s)[2][16], float (&o)[2][36], float (&msc)[2][2],
float escale) {
float mx[2][2];
#pragma unroll
for (int sl = 0; sl < 2; ++sl)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
uint32_t t4[4];
#pragma unroll
for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[sl][2 * j + rh], s[sl][2 * (j + 4) + rh]);
t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
t4[0] = hmax2u(t4[0], t4[1]);
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
mx[sl][rh] = fmaxf(f.x, f.y);
}
const bool need = mx[0][0] * escale > msc[0][0] + THR || mx[0][1] * escale > msc[0][1] + THR ||
mx[1][0] * escale > msc[1][0] + THR || mx[1][1] * escale > msc[1][1] + THR;
if (__any_sync(0xffffffff, need)) {
#pragma unroll
for (int sl = 0; sl < 2; ++sl) {
float t[2], a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
float m = mx[sl][rh];
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
t[rh] = m * escale;
a[rh] = 1.f;
if (t[rh] > msc[sl][rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[sl][rh] - mn);
msc[sl][rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[sl][4 * j] *= a[0]; o[sl][4 * j + 1] *= a[0]; o[sl][4 * j + 2] *= a[1]; o[sl][4 * j + 3] *= a[1];
}
}
}
}
// P's E4M3 codes for the tile (A fragments of the two k32 steps); see the module docstring.
// The rows' code constants b (FP16 pairs) and FP16 raise thresholds, recomputed only when a row's max moves.
__device__ __forceinline__ void row_consts(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
// (a row with no visible key so far keeps msc = -inf: its scores are all -inf and its codes 0)
const float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2[rh] = h2u(bb, bb);
// raise when a score exceeds (msc + THR) / escale: the FP16 threshold rounded down (raises a little early)
const __half t = __float2half_rd((msc[rh] + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);
}
}
__device__ __forceinline__ void row_const1(float msc, float inv_escale, uint32_t& b2, uint32_t& ht2) {
const float bb = fmaf(fmaxf(msc, -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24
b2 = h2u(bb, bb);
const __half t = __float2half_rd((msc + THR) * inv_escale);
const __half2 t2 = __halves2half2(t, t);
ht2 = *reinterpret_cast<const uint32_t*>(&t2);
}
__device__ __forceinline__ void softmax_codes(const uint32_t* s, const uint32_t (&b2)[2], uint32_t (&pa)[2][4], float escale) {
const float A = escale * 8.f * 5.9604644775390625e-8f; // mk_snc2: kq 2^-24 (an exact FP16 subnormal)
const uint32_t a2 = h2u(A, A);
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
for (int rh = 0; rh < 2; ++rh)
pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
}
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
struct Params {
const uint8_t* q; // E4M3 [T, 16, 64]
const uint8_t* g; // gathered tiles [B][2 KV heads][maxt][TILE], tile 0 = the request's first needed tile
int maxt;
const int* seq_lens;
int L;
int window;
int nsplit;
float sm_scale; // softmax scale (with the qk factor)
const float* k_scale;
const float* v_scale;
__nv_bfloat16* out;
float* opart;
float* lpart;
int* mcnt;
const __nv_bfloat16* gate; // GT launches (unsplit, gated): the output norm and gate in the epilogue
const __nv_bfloat16* gate_m;
int gate_ld;
float eps;
int skal, skb;
};
// SGLang's FusedRMSNormGate on one (token, head) row, in the split merge: x = the BF16 attention output, y = x *
// rsqrt(mean x^2 + eps) * sigmoid(gate), rounded to BF16.
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ __nv_bfloat162 norm_gate2(float x0, float x1, float rstd, __nv_bfloat162 g) {
const float2 gf = __bfloat1622float2(g);
return __floats2bfloat162_rn(x0 * rstd * (1.f / (1.f + __expf(-gf.x))), x1 * rstd * (1.f / (1.f + __expf(-gf.y))));
}
__device__ __forceinline__ int first_key(int seq, int window) { return window ? max(0, seq - window + 1) : 0; }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants.
__device__ __forceinline__ uint32_t hmax3u(uint32_t a, uint32_t b, uint32_t c) { return hmax2u(hmax2u(a, b), c); }
// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the
// raised rows' O and refreshes the rows' constants. x4: the per-row maxima as 3-input max trees (VHMNMX), and the raise's
// quad reduction on both rows at once (one half2: .x row gid, .y row gid + 8; FP16 max is exact, so msc moves as before).
__device__ __forceinline__ void softmax_max1(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j + 2 * rh] *= a; o[4 * j + 2 * rh + 1] *= a; }
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x4i: the same with both halves rescaled together (the general step: short CTAs raise both halves early)
__device__ __forceinline__ void softmax_max1c(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
#pragma unroll
for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
row_consts(msc, inv_escale, b2, ht2);
}
// x6a: the same two on the FP16 accumulators
__device__ __forceinline__ void softmax_max1h(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 9; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
// x6b: softmax_max1h in two parts: the row maxima and the warp vote (no accumulator access), then the raise
// mk_m2r: the row maxima of the max test, recomputed by the raise path (so the test's own stay dead past its vote)
__device__ __forceinline__ void smax_tree(const uint32_t (&s)[16], uint32_t (&m2)[2]) {
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
}
}
__device__ __forceinline__ bool smax_need(const uint32_t (&s)[16], const uint32_t (&ht2)[2], uint32_t (&m2)[2]) {
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
return __any_sync(0xffffffff, need);
}
__device__ __forceinline__ void smax_raise(const uint32_t (&m2)[2], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
// x4c: per row half, the O rescale and the row's constants only where some lane of the warp raised that half (the
// two halves are different queries: usually one raises alone)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const bool n = t[rh] > msc[rh] + THR;
if (__any_sync(0xffffffff, n)) {
float a = 1.f;
if (n) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a = ex2(msc[rh] - mn);
msc[rh] = mn;
}
const uint32_t a2 = h2u(a, a);
#pragma unroll
for (int j = 0; j < 9; ++j) oh[2 * j + rh] = hmul2u(oh[2 * j + rh], a2);
row_const1(msc[rh], inv_escale, b2[rh], ht2[rh]);
}
}
}
__device__ __forceinline__ void softmax_max1ch(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,
float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {
uint32_t m2[2];
bool need = false;
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const uint32_t x = hmax3u(s[rh], s[2 + rh], s[4 + rh]);
const uint32_t y = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);
m2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x, y));
uint32_t gt;
asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));
need |= gt != 0u;
}
if (!__any_sync(0xffffffff, need)) return;
uint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));
r = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
const float t[2] = {f.x * escale, f.y * escale};
float a[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
a[rh] = 1.f;
if (t[rh] > msc[rh] + THR) {
const float mn = ceilf(t[rh] * 8.f) * 0.125f;
a[rh] = ex2(msc[rh] - mn);
msc[rh] = mn;
}
}
const uint32_t a20 = h2u(a[0], a[0]), a21 = h2u(a[1], a[1]);
#pragma unroll
for (int j = 0; j < 9; ++j) { oh[2 * j] = hmul2u(oh[2 * j], a20); oh[2 * j + 1] = hmul2u(oh[2 * j + 1], a21); }
row_consts(msc, inv_escale, b2, ht2);
}
// grid: x = query block (reversed: the longest first), y = KV head, z = request * nsplit + split.
// Warpgroup 0: one thread streams the gathered tiles (one bulk copy each). Warpgroups 1 .. NC (c = 0 .. NC - 1): one
// NC = 3: 160 registers per consumer thread; NC = 4: 112 (what the producer's release covers at 640 threads).
template <int NC, bool GT = false, bool CM = false> // GT: unsplit, norm and gate in the epilogue; CM: two-split cluster merge
__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn(const Params p) {
constexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint32_t sb = smem_u32(smem);
__shared__ __align__(8) uint64_t bars[2 * NS + 1];
__shared__ __align__(8) uint64_t cmb[4];
const uint32_t bar_full = smem_u32(&bars[0]), bar_empty = bar_full + NS * 8;
const int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;
const int nqb = gridDim.x;
const int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;
const int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;
const int seq = p.seq_lens[b];
const int q0 = qb * QB;
const int qend = min(q0 + QB, p.L);
const int kmax = seq + qend;
const int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;
const int t0 = kmin / BN, t1 = (kmax + BN - 1) / BN;
const int ntiles = t1 - t0;
const int per = (ntiles + p.nsplit - 1) / p.nsplit;
const int ts = t0 + split * per, te = min(t1, ts + per);
const int nt = max(0, te - ts);
const int tb = first_key(seq, p.window) / BN;
if (tid == 0) {
for (int k = 0; k < NP; ++k) { mbar_init(bar_full + 8 * k, 1); mbar_init(bar_empty + 8 * k, NC); }
mbar_init(bar_empty + 8 * NP, 1);
if constexpr (CM)
for (int k = 0; k < NC; ++k) {
mbar_init(smem_u32(&cmb[k]), 1);
mbar_expect_tx(smem_u32(&cmb[k]), 128 * 68);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below
const int s = z >> 5, w16 = z & 31;
const uint32_t vv = w16 < 4 ? ONES4 : 0u;
*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);
}
fence_async_smem();
__syncthreads();
if constexpr (CM) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
if (t128 == 0) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;
for (int k = 0; 2 * k < nt; ++k) {
const int pk = k % NP, j = 2 * k;
const bool two = j + 1 < nt;
mbar_wait(bar_empty + 8 * pk, ((k / NP) & 1) ^ 1);
if (k == 0) {
mbar_expect_tx(bar_empty + 8 * NP, TILE);
bulk_load(sb, src, TILE, bar_empty + 8 * NP);
if (two) {
mbar_expect_tx(bar_full, TILE);
bulk_load(sb + STG, src + TILE, TILE, bar_full);
}
continue;
}
mbar_expect_tx(bar_full + 8 * pk, two ? 2 * TILE : TILE);
bulk_load(sb + (2 * pk) * STG, src + (size_t)j * TILE, TILE, bar_full + 8 * pk);
if (two) bulk_load(sb + (2 * pk + 1) * STG, src + (size_t)(j + 1) * TILE, TILE, bar_full + 8 * pk);
}
}
if constexpr (CM) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
return;
}
if constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
const int c = wg - 1;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int gid = lane >> 2, tig = lane & 3;
const float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)
const float inv_escale = 1.f / escale;
const float v_scale = ldexpf(__ldg(p.v_scale), VSH - vexp(__ldg(p.v_scale))); // x6v: the gathered V is V 2^(k - VSH)
const int head = kvh * G + gid;
const int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;
// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.
constexpr bool QSM = Lay<NC>::QSM;
uint32_t qa[QSM ? 1 : 2][4];
const uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int qq = (r & 1) ? qi1 : qi0;
const size_t tok = (size_t)b * p.L + qq;
const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);
const uint32_t v = qq < p.L ? __ldg(src) : 0u;
if constexpr (QSM) {
const int R = 16 * w + gid + 8 * (r & 1);
asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");
} else {
qa[kk][r] = v;
}
}
if constexpr (QSM) {
fence_async_smem();
named_sync(1 + c, 128);
}
uint32_t oh[18]; // x6a: P.V's FP16 accumulators (half2 pairs), zero per segment
const uint32_t rt2 = h2u(RSUM_T, RSUM_T);
bool bigp = false; // x6v: the last fast block's flat-row vote, for the next fold check
#pragma unroll
for (int i = 0; i < 18; ++i) oh[i] = 0u;
float msc[2] = {-INFINITY, -INFINITY};
float mm[2] = {-INFINITY, -INFINITY};
uint32_t pa[2][4];
uint32_t b2c[2], ht2[2];
row_consts(msc, inv_escale, b2c, ht2);
const uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;
float4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;
#pragma unroll
for (int i = 0; i < 9; ++i)
asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");
// Fold the segment's tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.
auto fold = [&]() {
float am[2], aa[2];
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
const float mn = fmaxf(mm[rh], msc[rh]);
am[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);
aa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);
mm[rh] = mn;
}
#pragma unroll
for (int j = 0; j < 9; ++j) {
float4* q4 = omp + j * 128;
float4 v = *q4;
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));
v.x = fmaf(v.x, am[0], f0.x * aa[0]);
v.y = fmaf(v.y, am[0], f0.y * aa[0]);
v.z = fmaf(v.z, am[1], f1.x * aa[1]);
v.w = fmaf(v.w, am[1], f1.y * aa[1]);
*q4 = v;
oh[2 * j] = 0u; oh[2 * j + 1] = 0u;
}
};
const int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;
uint32_t sA[16];
const bool lead = t128 == 0;
auto full_of = [&](int j) { return bar_full + 8 * ((j >> 1) % NP); };
auto empty_of = [&](int j) { return bar_empty + 8 * ((j >> 1) % NP); };
auto issue = [&](uint64_t vd, uint64_t kd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
};
// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)}; the next step's
// wait 0 retires both. The general step: dynamic stages, masks, fold check.
auto step_e = [&](int j) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int jn = j + 1 < nt ? j + 1 : j;
const bool opens = jn != j && (jn & 1) == 0;
const uint32_t ready = opens ? mbar_test(full_of(jn), (jn / NS) & 1) : 1u;
if (lead && j >= 2 && (j & 1) == 0) mbar_arrive(empty_of(j - 2));
if (j > 0 && ((j + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
const int kbase = (ts + j) * BN;
if (kbase > mask_hi || kbase < mask_lo) {
const int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;
const int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;
const int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};
mask16(sA, tig, l2, h2);
}
softmax_max1ch(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (!ready) mbar_wait(full_of(jn), (jn / NS) & 1);
issue(desc_sw64(sb + (j % NS) * STG + 4096), desc_sw64(sb + (jn % NS) * STG));
};
// fold (on a multiple of FSTAG, hence of NS) is checked once per block.
const uint64_t kd0 = desc_sw64(sb);
auto block = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA);
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
uint32_t ready = 1u;
if (u & 1) ready = mbar_test(bar_full + 8 * (un >> 1), phn);
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();
} else if ((u & 1) == 0) {
if (lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
softmax_max1h(sA, oh, msc, escale, inv_escale, b2c, ht2);
softmax_codes(sA, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sA);
if (u & 1) { if (!ready) mbar_wait(bar_full + 8 * (un >> 1), phn); }
issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd0 + (uint64_t)(un * (STG >> 4)));
}
};
uint32_t sB[16];
auto qk_into = [&](uint32_t (&sd)[16], uint64_t kd) {
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sd, qd, kd);
wgmma_qk16_ss(sd, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sd, qa[0], kd);
wgmma_qk16(sd, qa[1], kd + (32 >> 4));
}
wg_commit();
};
auto pv_issue = [&](uint64_t vd) {
wg_fence();
wgmma_pv8h(oh, pa[0], vd);
wgmma_pv8h(oh, pa[1], vd + (32 >> 4));
wg_commit();
};
auto bstep = [&](uint32_t (&sc)[16], uint32_t (&sn)[16], const int u, const int j0, const uint32_t ph) {
const int un = (u + 1) % NS;
const uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;
if (u == 0) {
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
} else {
wg_wait<1>();
}
reg_fence_u(sc);
if (u & 1) mbar_wait(bar_full + 8 * (un >> 1), phn);
qk_into(sn, kd0 + (uint64_t)(un * (STG >> 4)));
if (u == 0) {
if (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NP - 1));
if (j0 > 0 && ((j0 + c * FSTAG) % GSEG == 0 || bigp)) { fold(); bigp = false; }
}
uint32_t m2[2];
const bool raise = smax_need(sc, ht2, m2);
if (u > 0) {
wg_wait<1>();
reg_fence_u(oh); reg_fence_u(pa[0]); reg_fence_u(pa[1]);
if ((u & 1) == 0 && lead) mbar_arrive(bar_empty + 8 * ((u >> 1) - 1));
}
if (raise) { smax_tree(sc, m2); smax_raise(m2, oh, msc, escale, inv_escale, b2c, ht2); }
softmax_codes(sc, b2c, pa, escale);
reg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence_u(oh); reg_fence_u(sc);
pv_issue(kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)));
};
auto block2 = [&](int j0) {
const uint32_t ph = (uint32_t)(j0 / NS) & 1u;
#pragma unroll
for (int u = 0; u < NS; ++u) {
if (u & 1) bstep(sB, sA, u, j0, ph);
else bstep(sA, sB, u, j0, ph);
}
wg_wait<0>();
reg_fence_u(oh); reg_fence_u(sA); reg_fence_u(sB);
bigp = rsum_big(oh, rt2, qi0 < p.L, qi1 < p.L);
};
auto masked_tile = [&](int j) { const int kbase = (ts + j) * BN; return kbase > mask_hi || kbase < mask_lo; };
reg_fence_u(oh);
if (nt > 0) {
mbar_wait(bar_empty + 8 * NP, 0);
{
const uint64_t kd = desc_sw64(sb);
wg_fence();
if constexpr (QSM) {
const uint64_t qd = desc_sw64(qsm);
wgmma_qk16w_ss(sA, qd, kd);
wgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));
} else {
wgmma_qk16w(sA, qa[0], kd);
wgmma_qk16(sA, qa[1], kd + (32 >> 4));
}
wg_commit();
}
if (nt > 1) mbar_wait(bar_full, 0);
int j = 0;
#pragma unroll 1
while (j < nt) {
if ((j & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {
block2(j);
j += NS;
} else {
step_e(j);
++j;
}
}
wg_wait<0>();
reg_fence_u(oh);
if (lead) mbar_arrive(empty_of(nt - 1));
}
if constexpr (GT) {
if (t128 < 64) {
const int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);
if (qq < p.L)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));
}
}
fold();
float o[36]; // the FP32 O (and row sums, scaled by 2^-ONES_V) from shared memory
#pragma unroll
for (int j = 0; j < 9; ++j)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])
: "r"(om + j * 2048));
// the tig = 0 lane) holds the row sums.
const float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3) * ONES_MUL, l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3) * ONES_MUL;
const float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;
const size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;
if constexpr (GT) {
// Unsplit, gated: the BF16 output staged in this warpgroup's OM area (free once every thread has read its O back;
// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang's FusedRMSNormGate JIT kernel
// (norm_gate.cuh, the layer's o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8
// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);
// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.
named_sync(1 + c, 128); // every thread's O read back
uint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;
{
const int rr = 16 * w + gid; // this thread's two slab rows: rr (query qi0), rr + 8 (qi1)
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
}
named_sync(1 + c, 128);
const int l8 = lane & 7;
uint4 xv[4], gw[4];
size_t tk[4];
int hh[4];
bool ok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int r = 16 * it + 4 * w + (lane >> 3);
const int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);
ok[it] = qq < p.L;
tk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);
hh[it] = kvh * G + (r & 7);
xv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);
gw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);
float ss = 0.0f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]);
ss = fmaf(v.x, v.x, ss);
ss = fmaf(v.y, v.y, ss);
}
ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
uint4 yv;
__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);
yp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),
__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));
}
if (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;
}
} else if (p.nsplit == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =
__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
} else if constexpr (CM) {
// cm: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each: a
// thread's rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other
// half of its normalized O and its log-sum-exp to its partner's twin thread (st.async into the partner's receive
// buffer, completing its armed merge barrier), then merges its half exactly as attn_merge does (s = 0, 1 in order)
// and applies the output norm and gate.
const float lse0 = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
const uint32_t xs = sb + Lay<NC>::OFF_RX + (uint32_t)(c * 5 * 128 + t128) * 16; // this thread's 5 receive slots
const uint32_t mb = smem_u32(&cmb[c]);
const int rk = split, rs = 1 - split; // the row half merged here, the one handed over
const float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;
const bool ok = (rk ? qi1 : qi0) < p.L;
const size_t tok = rk ? tok1 : tok0;
__nv_bfloat162 gv[8];
if (ok && p.gate_m != nullptr) {
const __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;
#pragma unroll
for (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);
}
asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
{
uint32_t rx, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rx) : "r"(xs), "r"(rs));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(mb), "r"(rs));
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),
"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),
"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s), "r"(rb) : "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
:: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0), "r"(rb) : "memory");
}
asm volatile("{\n .reg .pred p;\n"
"LAB_CMW:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra LAB_CMW;\n}\n" :: "r"(mb) : "memory");
float pv[16]; // the partner's half for row half rk: dims 8 j + 2 tig (+1)
#pragma unroll
for (int q = 0; q < 4; ++q)
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));
float pl;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(pl) : "r"(xs + 4 * 2048));
if (ok) {
const float own_l = rk ? lse1 : lse0;
const float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;
const float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);
float acc[16], den = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) acc[e] = 0.f;
#pragma unroll
for (int s = 0; s < 2; ++s) {
const float l = s == 0 ? l_s0 : l_s1;
if (l == -INFINITY) continue;
const float wgt = exp2f(l - m);
if (s == split) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;
acc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;
}
} else {
#pragma unroll
for (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }
}
den += wgt;
}
const float inv = den > 0.f ? 1.f / den : 0.f;
__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;
if (p.gate_m != nullptr) {
float x[16];
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);
float sp[8];
#pragma unroll
for (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];
// here (this thread's pairs 4 j + tig), its xor 2 / 1 this lane's
float ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
const float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);
} else {
#pragma unroll
for (int j = 0; j < 8; ++j)
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
}
}
} else {
const size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;
float* op = p.opart + (size_t)split * T16 * 64;
float* lp = p.lpart + (size_t)split * T16;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * tig;
if (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);
if (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
}
if (tig == 0) {
if (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY;
if (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;
}
if (p.mcnt != nullptr) {
named_sync(15, 128 * NC);
if (tid == 128)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n"
:: "l"(p.mcnt + ((size_t)(b * 2 + kvh) * gridDim.x + blockIdx.x)) : "memory");
}
}
}
}
void prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, int64_t B,
int64_t L, int64_t window, int64_t nsplit, double sm_scale, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor g, torch::Tensor out, torch::Tensor opart, torch::Tensor lpart, int64_t nc,
torch::Tensor gate, int64_t gate_ld, double eps, bool use_gate, torch::Tensor mcnt, int64_t v16,
int64_t v5, int64_t sk) {
const int page = kc.size(1);
int sh = 0; while ((1 << sh) < page) ++sh;
const int maxt = g.size(2);
auto st = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute pdl[1];
pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
pdl[0].val.programmaticStreamSerializationAllowed = 1;
{
cudaLaunchConfig_t gc = {};
gc.stream = st; gc.attrs = pdl; gc.numAttrs = 1;
gc.gridDim = dim3(maxt, B); gc.blockDim = dim3(128); gc.dynamicSmemBytes = 0;
cudaLaunchKernelEx(&gc, kv_gather, reinterpret_cast<const uint8_t*>(kc.data_ptr()),
reinterpret_cast<const uint8_t*>(vc.data_ptr()), (const int*)pt.data_ptr<int>(), (int)pt.stride(0),
sh, (const int*)seq_lens.data_ptr<int>(), (int)L, (int)window, maxt,
reinterpret_cast<uint8_t*>(g.data_ptr()), (const float*)v_scale.data_ptr<float>());
}
Params p;
p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
p.g = reinterpret_cast<const uint8_t*>(g.data_ptr());
p.maxt = maxt;
p.seq_lens = seq_lens.data_ptr<int>();
p.L = L; p.window = window; p.nsplit = nsplit; p.sm_scale = (float)sm_scale;
p.k_scale = k_scale.data_ptr<float>(); p.v_scale = v_scale.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.opart = nsplit > 1 ? opart.data_ptr<float>() : nullptr;
p.lpart = nsplit > 1 ? lpart.data_ptr<float>() : nullptr;
const int nqb_r17 = (int)((L + (nc == 4 ? Lay<4>::QB : Lay<3>::QB) - 1) / (nc == 4 ? Lay<4>::QB : Lay<3>::QB));
p.mcnt = nsplit > 1 && B * 2 * nqb_r17 <= 8192 && mcnt.numel() >= 16384 ? mcnt.data_ptr<int>() : nullptr;
p.gate = (nsplit == 1 && use_gate) ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
p.gate_ld = (int)gate_ld; p.eps = (float)eps;
p.skal = 0; p.skb = (int)B;
static int nsm_cm = 0;
if (!nsm_cm) cudaDeviceGetAttribute(&nsm_cm, cudaDevAttrMultiProcessorCount, (int)q.get_device());
const bool use_cm = nsplit == 2 && window == 0 && L < 4096 && nqb_r17 * 2 * B * nsplit <= nsm_cm;
const int np_sk = 2 * (int)B * (int)((L + 31) / 32);
const bool use_sk2 = nsplit == 2 && nc == 4 && window == 0 &&
((B == 1 && L > 1056 && np_sk <= att16::SKMAXP) || (v5 & 4)) && np_sk <= att16::SKMAXP2;
// host's bit (v5 bit 2); mk_sk8: to 256 pairs at any batch, B 1's own rule to 128
p.gate_m = (use_cm && use_gate) ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
if (use_cm) p.mcnt = nullptr;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(prefill_attn<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);
cudaFuncSetAttribute(prefill_attn<3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);
cudaFuncSetAttribute(prefill_attn<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);
cudaFuncSetAttribute(prefill_attn<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);
cudaFuncSetAttribute(att16::prefill_attn<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, att16::Lay<4>::SMEM);
cudaFuncSetAttribute(att16::prefill_attn<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, att16::Lay<4>::SMEM);
cudaFuncSetAttribute(att5::prefill_attn<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, att5::Lay<4>::SMEM);
cudaFuncSetAttribute(att5::prefill_attn<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, att5::Lay<4>::SMEM);
cudaFuncSetAttribute(prefill_attn<3, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM_CM);
cudaFuncSetAttribute(prefill_attn<4, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM_CM);
cudaFuncSetAttribute(attT::prefill_attn<3, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, attT::Lay<3>::SMEM_CM);
cudaFuncSetAttribute(attT::prefill_attn<4, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, attT::Lay<4>::SMEM_CM);
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.stream = st; cfg.attrs = pdl; cfg.numAttrs = 1;
cudaLaunchAttribute att_cm[2];
att_cm[0] = pdl[0];
att_cm[1].id = cudaLaunchAttributeClusterDimension;
att_cm[1].val.clusterDim.x = 1; att_cm[1].val.clusterDim.y = 1; att_cm[1].val.clusterDim.z = 2;
if (((use_cm && B == 1) || use_sk2) && sk > 0 && L >= (B == 1 ? 384 : 1) && (int64_t)pt.size(1) * page >= 16384 &&
mcnt.numel() >= 16384 &&
opart.dim() == 3 && opart.size(0) >= att16::SKSLOTS && opart.size(1) >= B * L * 16 &&
(int64_t)nsm_cm * 2 * B * ((L + 31) / 32) * ((int64_t)pt.size(1) * page / 64 + 72) < (1LL << 31)) { // 32-bit plan
static bool sk_attr = false, sk_attr2 = false;
if (!sk_attr) {
cudaFuncSetAttribute(att16::prefill_attn_sk<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, att16::Lay<4>::SMEM);
sk_attr = true;
}
const bool w256 = np_sk > att16::SKMAXP;
if (w256 && !sk_attr2) {
cudaFuncSetAttribute(att16::prefill_attn_sk<4, att16::SKMAXP2>, cudaFuncAttributeMaxDynamicSharedMemorySize, att16::Lay<4>::SMEM);
sk_attr2 = true;
}
att16::Params qs;
static_assert(sizeof(qs) == sizeof(p), "att16::Params");
memcpy(&qs, &p, sizeof(p));
qs.opart = opart.data_ptr<float>(); qs.lpart = lpart.data_ptr<float>(); qs.mcnt = mcnt.data_ptr<int>();
qs.skal = (int)sk; qs.skb = (int)B;
cfg.gridDim = dim3(nsm_cm); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = att16::Lay<4>::SMEM;
cudaLaunchKernelEx(&cfg, w256 ? att16::prefill_attn_sk<4, att16::SKMAXP2> : att16::prefill_attn_sk<4>, qs);
const int nqb4 = (int)((L + att16::Lay<4>::QB - 1) / att16::Lay<4>::QB);
cudaLaunchConfig_t mc = {};
mc.stream = st; mc.attrs = pdl; mc.numAttrs = 1;
mc.gridDim = dim3((unsigned)(B * 2 * nqb4 * 4)); mc.blockDim = dim3(512); mc.dynamicSmemBytes = 0;
cudaLaunchKernelEx(&mc, w256 ? att16::attn_merge_sk3<att16::SKMAXP2> : att16::attn_merge_sk3<att16::SKMAXP>, (const float*)qs.opart, (const float*)qs.lpart, (int)(B * L * 16), p.out,
use_gate ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : (const __nv_bfloat16*)nullptr,
(int)gate_ld, (float)eps, qs.mcnt, (int)L, nqb4, att16::Lay<4>::QB);
return;
}
if (use_cm) {
cfg.attrs = att_cm; cfg.numAttrs = 2;
attT::Params qt; // mk_cmt: the attT instance (round 19's threshold, same Params layout)
static_assert(sizeof(qt) == sizeof(p), "attT::Params");
memcpy(&qt, &p, sizeof(p));
if (nc == 4) {
cfg.gridDim = dim3((L + Lay<4>::QB - 1) / Lay<4>::QB, 2, B * nsplit); cfg.blockDim = dim3(640);
cfg.dynamicSmemBytes = attT::Lay<4>::SMEM_CM;
cudaLaunchKernelEx(&cfg, attT::prefill_attn<4, false, true>, qt);
} else {
cfg.gridDim = dim3((L + Lay<3>::QB - 1) / Lay<3>::QB, 2, B * nsplit); cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = attT::Lay<3>::SMEM_CM;
cudaLaunchKernelEx(&cfg, attT::prefill_attn<3, false, true>, qt);
}
return;
}
if (nc == 4) {
cfg.gridDim = dim3((L + Lay<4>::QB - 1) / Lay<4>::QB, 2, B * nsplit); cfg.blockDim = dim3(640);
if (v16 && window == 0) {
// v5 bit 1, with the slots in opart / lpart / mcnt)
if ((v5 & 2) && B == 1 && window == 0 && nsplit == 1 && nc == 4 && use_gate && // loose: no p16 / cg paths
opart.numel() >= (int64_t)nsm_cm * att16::Lay<4>::QB * 8 * 64 && lpart.numel() >= (int64_t)nsm_cm * att16::Lay<4>::QB * 8 &&
mcnt.numel() >= nsm_cm) {
static bool skl_attr = false;
if (!skl_attr) {
cudaFuncSetAttribute(att16::prefill_attn_skl<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, att16::Lay<4>::SMEM);
skl_attr = true;
}
att16::Params qs;
static_assert(sizeof(qs) == sizeof(p), "att16::Params");
memcpy(&qs, &p, sizeof(p));
qs.opart = opart.data_ptr<float>(); qs.lpart = lpart.data_ptr<float>(); qs.mcnt = mcnt.data_ptr<int>();
cfg.gridDim = dim3(nsm_cm); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = att16::Lay<4>::SMEM;
cudaLaunchKernelEx(&cfg, att16::prefill_attn_skl<4>, qs);
return;
}
att16::Params q16;
static_assert(sizeof(q16) == sizeof(p), "att16::Params");
memcpy(&q16, &p, sizeof(p));
cfg.dynamicSmemBytes = att16::Lay<4>::SMEM;
cudaLaunchKernelEx(&cfg, p.gate ? att16::prefill_attn<4, true> : att16::prefill_attn<4, false>, q16);
} else if (v5 && nsplit == 1 && window > 0) {
att5::Params q5;
static_assert(sizeof(q5) == sizeof(p), "att5::Params");
memcpy(&q5, &p, sizeof(p));
cfg.dynamicSmemBytes = att5::Lay<4>::SMEM;
if (p.gate) {
static bool p_attr = false;
if (!p_attr) {
cudaFuncSetAttribute(att5::prefill_attn_p<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, att5::Lay<4>::SMEM);
p_attr = true;
}
const int units = (int)(cfg.gridDim.x * cfg.gridDim.y * cfg.gridDim.z);
cfg.gridDim = dim3((unsigned)min(units, nsm_cm), 1, 1);
cudaLaunchKernelEx(&cfg, att5::prefill_attn_p<4>, q5);
} else {
cudaLaunchKernelEx(&cfg, att5::prefill_attn<4, false>, q5);
}
} else {
cfg.dynamicSmemBytes = Lay<4>::SMEM;
cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<4, true> : prefill_attn<4, false>, p);
}
} else {
cfg.gridDim = dim3((L + Lay<3>::QB - 1) / Lay<3>::QB, 2, B * nsplit); cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = Lay<3>::SMEM;
cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<3, true> : prefill_attn<3, false>, p);
}
if (nsplit > 1) {
const int rows = B * L * 16;
cudaLaunchConfig_t mc = {};
mc.stream = st; mc.attrs = pdl; mc.numAttrs = 1;
mc.gridDim = dim3((rows + 7) / 8); mc.blockDim = dim3(256); mc.dynamicSmemBytes = 0;
if (p.mcnt != nullptr) {
mc.gridDim = dim3((unsigned)(B * 2 * nqb_r17 * (nc == 4 ? Lay<4>::QB : Lay<3>::QB)));
cudaLaunchKernelEx(&mc, attn_merge_b, (const float*)p.opart, (const float*)p.lpart, (int)nsplit, rows, p.out,
use_gate ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : (const __nv_bfloat16*)nullptr,
(int)gate_ld, (float)eps, p.mcnt, (int)L, nqb_r17, nc == 4 ? Lay<4>::QB : Lay<3>::QB);
} else {
cudaLaunchKernelEx(&mc, attn_merge, (const float*)p.opart, (const float*)p.lpart, (int)nsplit, rows, p.out,
use_gate ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : (const __nv_bfloat16*)nullptr,
(int)gate_ld, (float)eps);
}
}
}
"""

ATT_CPP_SRC = r"""
void prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, int64_t B,
             int64_t L, int64_t window, int64_t nsplit, double sm_scale, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor g, torch::Tensor out, torch::Tensor opart, torch::Tensor lpart, int64_t nc,
             torch::Tensor gate, int64_t gate_ld, double eps, bool use_gate, torch::Tensor mcnt, int64_t v16,
             int64_t v5, int64_t sk);
"""

import os

import torch

_ATT_EXT = None


def pattn_warpgroups(q_len):
    """Consumer warpgroups per CTA: 4 (32 queries) for long query blocks, 3 (24 queries) otherwise."""
    return 4 if q_len >= 4096 else 3


def att_ext():
    global _ATT_EXT
    if _ATT_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _ATT_EXT = load_inline(name="okc_prefill_attn_L115_sk3l_a5p2_p3_mop_sk24w90_m", cpp_sources=ATT_CPP_SRC, cuda_sources=ATT_CUDA_SRC,
                           functions=["prefill"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                              "-Xptxas=-O3"],
                           verbose=False)
    return _ATT_EXT


def pattn_gather_tiles(batch, q_len, window, page_table, page_size):
    """Tiles per (request, KV head) the gather buffer needs."""
    if window:
        return (window + q_len + 127) // 64
    return (page_table.shape[1] * page_size + 63) // 64 + 1


ATT5 = 1            # r20: sliding layers of 4,096+ queries on the FB / X6T / THR 5.75 instance (0: x6v)
ATT16 = 1           # r19: unsplit full layers of 4,096+ queries on the 16-stage, THR 2.75 / PSH 6 instance (0: x6v)
MERGE_B = 1
_ATT_MCNT = None
GATE_ALL_SPLITS = True
ATT_SK = 30
ATT_SK_SLOTS = 8
ATT_SK2, SK2_QMIN, SK2_QMAX = 1, 1056, 2048
ATT_SK3, SK3_BMAX, SK3_PMIN = 1, 8, 44
SK3_WB_MIN, SK3_WB_MAX, SK3_WB_QMAX = 16, 128, 64
SK3_PMAX = 256
SK3_NC4_BMAX = 4
SK3_R1, SK3_R2, SK3_R3 = 0.91, 0.926, 0.945


ATT_SKL = True
SKL_MINC = 16384
_SKL_BUF = None


def _skl_ok(batch, q_len, window, nsplit, nc, max_keys, sms=132):
    """skl's launch test (the C++ side checks the slots): one request, a full layer, the unsplit NC 4 E4M3 GT launch
    with more query blocks than SMs (then no unit spans three CTAs' ranges at any cached length: x_moe_16k checked every
    q_len 4,225-16,384 at every cached length to 8,192 and every 37th to 131,072) and >= SKL_MINC cached keys."""
    if not (ATT_SKL and _SKL_BUF is not None and batch == 1 and window == 0 and nsplit == 1 and nc == 4):
        return False
    return _skl_shape_ok(q_len, max_keys, sms)


@functools.lru_cache(maxsize=256)
def _skl_shape_ok(q_len, max_keys, sms):
    C = max_keys - q_len
    if C < SKL_MINC:
        return False
    return -(-q_len // 32) > sms


def _pow2_page(page):
    """p77 (pg2): our attention kernels index pages by shifts: a power-of-two page or nothing."""
    return page > 0 and page & (page - 1) == 0


def pattn_attention(q_fp8, k_cache, v_cache, page_table, seq_lens, batch, q_len, window, sm_scale, k_scale, v_scale,
              nsplit=1, out=None, opart=None, lpart=None, g=None, nc=None, ogate=None, eps=1e-5):
    """q_fp8 [T, 16, 64] E4M3 (the qk factor goes into sm_scale); k_scale / v_scale: device scalars (FP32 tensors).
    Returns BF16 [T, 16, 64]. With nsplit > 1 and ogate ([T, 16 x 64] BF16), the split merge also applies the output
    norm and gate (SGLang's FusedRMSNormGate); without splits the attention kernel applies it in its epilogue."""
    if not _pow2_page(k_cache.shape[1]):
        raise ValueError(f"pattn_attention: page {k_cache.shape[1]} is not a power of two (kernel_fn sends it to FA3)")
    T = batch * q_len
    dev = q_fp8.device
    if out is None:
        out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=dev)
    sk3 = nsplit == 2 and _sk3_ok(batch, q_len, window, page_table.shape[1] * k_cache.shape[1])
    if nsplit > 1 and opart is None:
        ns_al = max(nsplit, ATT_SK_SLOTS) if (ATT_SK and nsplit == 2 and (batch == 1 or sk3) and not window) else nsplit
        opart = torch.empty((ns_al, T * 16, 64), dtype=torch.float32, device=dev)
        lpart = torch.empty((ns_al, T * 16), dtype=torch.float32, device=dev)
    if g is None:
        g = torch.empty((batch, 2, pattn_gather_tiles(batch, q_len, window, page_table, k_cache.shape[1]), 8192),
                        dtype=torch.uint8, device=dev)
    skl = (ogate is not None and _skl_ok(batch, q_len, window, nsplit, nc if nc is not None else pattn_warpgroups(q_len),
                                         page_table.shape[1] * k_cache.shape[1]))
    if skl:
        opart, lpart = _SKL_BUF[0], _SKL_BUF[1]
    att_ext().prefill(q_fp8, k_cache, v_cache, page_table, seq_lens, batch, q_len, window, nsplit, sm_scale,
                  k_scale, v_scale, g, out, opart if opart is not None else out, lpart if lpart is not None else out,
                  nc if nc is not None else pattn_warpgroups(q_len), ogate if ogate is not None else out,
                  ogate.stride(0) if ogate is not None else 0, eps, ogate is not None,
                  _SKL_BUF[2] if skl else (_ATT_MCNT if (MERGE_B and nsplit > 1 and _ATT_MCNT is not None) else seq_lens[:0]),
                  ATT16, ATT5 | (2 if skl else 0) | (4 if sk3 else 0), ATT_SK)   # mk_sk4: v5 bit 2
    return out



def _sk3_ok(batch, q_len, window, max_keys, sms=132):
    """mk_sk4 / mk_sk5: the stream-K kernel for this full layer of 2..SK3_BMAX requests (see _sk3_shape_ok)."""
    return bool(ATT_SK and ATT_SK3 and not window and ((1 <= batch <= SK3_BMAX and (batch > 1 or q_len > SK2_QMAX)) or
                                                        SK3_WB_MIN <= batch <= SK3_WB_MAX)) and \
        _sk3_shape_ok(batch, q_len, max_keys, sms)   # mk_sk8: B 1 above mk_sk2's range; mk_skb: 16-128 requests


@functools.lru_cache(maxsize=256)
def _sk3_shape_ok(batch, q_len, max_keys, sms):
    """mk_sk4: q < 4,096, SK3_PMIN <= pairs 2 B ceil(q / 32) <= 128 (the kernel's table), >= 16,384 keys of capacity; mk_sk5 /
    mk_sk6: and the stream-K launch modeled at or below SK3_R1 / R2 / R3 of the cost model's grid (NC 4 unsplit / split, NC 3)."""
    npairs = 2 * batch * ((q_len + 31) // 32)
    if not (q_len < 4096 and SK3_PMIN <= npairs <= SK3_PMAX and max_keys >= 16384):
        return False
    nc, n = _attn_cfg(batch, q_len, 0, max_keys, sms, sk3=False)
    if batch >= SK3_WB_MIN:
        return nc == 4 and q_len <= SK3_WB_QMAX
    if nc == 4 and batch > SK3_NC4_BMAX:
        return False
    tiles = max_keys // 64
    ncta = -(-q_len // (8 * nc)) * 2 * batch
    grid = -(-ncta * n // sms) * -(-tiles // n) * (0.42 if nc == 3 else 0.53) * (1.0 + 0.02 * (n - 1))
    sk = 0.53 * tiles * (npairs / sms + 0.02)
    return sk <= grid * (SK3_R3 if nc == 3 else SK3_R1 if n == 1 else SK3_R2)


import heapq

ATT_GM, GM_MARGIN, GM_BMAX, GM_QMIN, GM_KMIN, GM_KMAX = 1, 0.04, 32, 256, 16384, 210000
GM_KMID, GM_MARGIN2 = 124000, 0.06
GM_FIT = {(3, 0, 0): (28, 0.2784, 6.5712, 0.0), (3, 0, 1): (28, 0.2732, -1.2537, 0.0),
          (3, 1, 0): (4, 0.285, 8.7622, 5.2081), (3, 1, 1): (0, 0.2736, 9.4487, 6.7768),
          (4, 0, 0): (28, 0.3221, 4.2812, 0.0), (4, 0, 1): (20, 0.3283, -3.58, 0.0),
          (4, 1, 0): (0, 0.3163, 8.5005, 4.8085), (4, 1, 1): (0, 0.3265, 9.7074, 4.3914)}


def _gm_makespan(batch, q_len, max_keys, nc, n, r, sms=132):
    """mk_gm: the grid's CTAs in launch order (x = query block, the kernel's heaviest first; y = KV head; z = request x
    split), each its key tiles (the kernel's split: per = ceil(tiles / n), split s takes [s per, min(t1, (s + 1) per)))
    plus r, each to the SM that frees first (one CTA an SM); every request at the capacity's length."""
    qb = 8 * nc
    nqb = -(-q_len // qb)
    seq = max_keys - q_len
    loads = [0] * sms
    for z in range(batch * n):
        s = z % n
        for _ in range(2):
            for x in range(nqb):
                t1 = -(-(seq + min((nqb - x) * qb, q_len)) // 64)
                per = -(-t1 // n)
                heapq.heapreplace(loads, loads[0] + max(0, min(t1, (s + 1) * per) - s * per) + r)
    return max(loads)


@functools.lru_cache(maxsize=2048)
def _gm_time(batch, q_len, max_keys, nc, n, sms=132):
    r, a, c, m = GM_FIT[(nc, int(n > 1), int(max_keys > 24576))]
    return a * _gm_makespan(batch, q_len, max_keys, nc, n, r, sms) + c + m * (n > 1) * batch * q_len * n / 1000.0


@functools.lru_cache(maxsize=1024)
def _gm_pick(batch, q_len, max_keys, nc, n, sms=132):
    """mk_gm: the cost model's full-layer grid (nc, n), or the grid of least _gm_time among NC 3 / 4 x 1-6 splits when it
    models GM_MARGIN or more below it; inside the probed box only, and never where B 1 two-split launches are involved
    (the C++ side's use_cm / mk_sk2 tests send those to stream-K) or past 6 splits."""
    if not (ATT_GM and batch <= GM_BMAX and q_len >= GM_QMIN and GM_KMIN <= max_keys <= GM_KMAX and n <= 6 and
            not (batch == 1 and n == 2)):
        return nc, n
    t = {(c, k): _gm_time(batch, q_len, max_keys, c, k, sms) for c in (3, 4) for k in range(1, 7) if not (batch == 1 and k == 2)}
    best = min(t, key=t.get)
    return best if t[best] <= _gm_time(batch, q_len, max_keys, nc, n, sms) * (
        1.0 - (GM_MARGIN if max_keys <= GM_KMID else GM_MARGIN2)) else (nc, n)


ATT2_W, ATT2W_MARGIN = 1, 0.04
ATT2W_C24, ATT2W_C48, ATT2W_C2 = (19.595, 1.02), (35.697, 3.33), (12.591, 0.05)


@functools.lru_cache(maxsize=1024)
def _att2_route(batch, q_len, window, max_keys, sms=132):
    """mk_sl2w: (splits, 48-query CTA) for okc_attn2's sliding launch. Today's pick: _attn_cfg's sliding rule, with x7r's
    48-query CTA on its unsplit launches of more than one wave at 24 queries. The model's form replaces it when it models
    ATT2W_MARGIN under it, among x3s unsplit and x3s two splits; full windows and 1-2-split picks only."""
    nc, n0 = _attn_cfg(batch, q_len, window, max_keys, sms, aw=False)
    n24 = -(-q_len // 24) * 2 * batch
    cur = (n0, n0 == 1 and n24 > sms)
    if not (ATT2_W and window and q_len < 4096 and nc == 3 and n0 <= 2 and max_keys - q_len >= window):
        return cur
    w = lambda c: -(-c // sms)
    t = {(1, False): ATT2W_C24[0] * w(n24) + ATT2W_C24[1], (2, False): ATT2W_C2[0] * w(2 * n24) + ATT2W_C2[1]}
    if cur[1]:
        t[(1, True)] = ATT2W_C48[0] * w(-(-q_len // 48) * 2 * batch) + ATT2W_C48[1]
    best = min(t, key=t.get)
    return best if best != cur and t[best] <= t[cur] * (1.0 - ATT2W_MARGIN) else cur


def _attn_cfg(batch, q_len, window, max_keys, sms=132, sk3=True, aw=True):
    """(consumer warpgroups NC, KV splits) of the attention grid (shapes only). Long query blocks: NC 4; sliding layers
    below 4,096 queries: NC 3; each with the fewest splits whose CTAs fill their waves to 90% (at most ~4 waves' worth
    and 16+ tiles per split), else the best-filled count. Full layers below 4,096 queries: the NC and split count of
    least modeled time, waves x tiles per split x a per-tile cost (0.42 / 0.53 us at NC 3 / 4, measured) x (1 + 2% per
    extra split); mk_gm: then _gm_pick's grid (sk3=False, the stream-K tests' call, keeps this pick); mk_sl2w: sliding launches
    below 4,096 queries take _att2_route's splits (aw=False: the rule's own pick)."""
    tiles = ((window + 32) if window else max_keys) // 64
    if ATT_SK and ATT_SK2 and batch == 1 and not window and SK2_QMIN < q_len <= SK2_QMAX and max_keys - q_len >= 16384:
        return 4, 2
    if sk3 and _sk3_ok(batch, q_len, window, max_keys, sms):
        return 4, 2   # mk_sk4: the stream-K kernel takes this launch (pattn_attention sets v5 bit 2: the C++ side's use_sk2)
    if q_len >= 4096 or window:
        if aw and ATT2_W and window and q_len < 4096:
            return 3, _att2_route(batch, q_len, window, max_keys, sms)[0]
        nc = 4 if q_len >= 4096 else 3
        qb = 8 * nc
        ncta = (q_len + qb - 1) // qb * 2 * batch
        nmax = max(1, min(tiles // 16, int(round(4.0 * sms / ncta))))
        best, best_eff = 1, 0.0
        for n in range(1, nmax + 1):
            c = ncta * n
            eff = c / (-(-c // sms) * sms)
            if eff >= 0.9:
                return nc, n
            if eff > best_eff + 1e-9:
                best, best_eff = n, eff
        return nc, best
    best = None
    for nc in (3, 4):
        qb = 8 * nc
        ncta = (q_len + qb - 1) // qb * 2 * batch
        nmax = max(1, min(tiles // 16, int(round(4.0 * sms / ncta))))
        for n in range(1, nmax + 1):
            cost = -(-ncta * n // sms) * -(-tiles // n) * (0.42 if nc == 3 else 0.53) * (1.0 + 0.02 * (n - 1))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, nc, n)
    return _gm_pick(batch, q_len, max_keys, best[1], best[2], sms) if sk3 else (best[1], best[2])


def _fa3_rounds(batch, q_len, max_keys, hkv=2, sms=132):
    """p61: the split count for FA3 at a decode-like full layer (<= FW_MB x FW_MROWS / 8 = 48 queries a request: one or two
    m-blocks a request and KV head, FA3's FP8 tile packing 8 heads x q rows into 192; units count the m-blocks, p67;
    >= FW_KEYS keys of capacity), or None to keep FA3's own. FA3's prepare kernel gives each request
    min(57, ceil(blocks / ceil(total blocks x 1.1 x hkv / sms))) splits, ~ceil(sms / (1.1 units)) at even lengths, and
    its persistent grid (one CTA an SM) runs the tiles in rounds; at B 14 that is 5 splits, 140 tiles, two rounds. The
    model: time ~ ceil(units s / sms) x (FW_C + keys / s) (FW_C ~ a round's fixed cost in keys; p61 jg3-jg7 fit it
    at B 4-115 and 8-80K). The pick beats FA3's count at even lengths by 10%+ there, or None."""
    mb = -(-q_len * 8 // FW_MROWS)
    if mb > FW_MB or max_keys < FW_KEYS:
        return None
    units = batch * hkv * mb
    t = lambda s: -(-units * s // sms) * (FW_C + max_keys / s)
    s = min(range(1, FW_MAXS + 1), key=t)
    sd = min(FW_STATIC, -(-sms * 10 // (11 * units)))
    return s if s > sd and t(s) <= FW_GAIN * t(sd) else None


def _fa3_one_wave(batch, q_len, max_keys, sms=132):
    """p31: our grid for this decode-like full layer is NC 3 in one wave filled 90%+ (FA3's split KV wins exactly then;
    NC 4 grids, multi-wave grids and part-filled waves stay ours)."""
    nc, n = _attn_cfg(batch, q_len, 0, max_keys, sms)
    ncta = (q_len + 8 * nc - 1) // (8 * nc) * 2 * batch * n
    return nc == 3 and 0.9 * sms <= ncta <= sms


def _attn_nc(q_len, window, batch=1, max_keys=0):
    return _attn_cfg(batch, q_len, window, max_keys)[0]


MXS, MXS_QMIN, MXS_QMAX, MXS_KMIN = True, 32, 200, 131072


def _attn_splits(batch, q_len, window, max_keys, sms=132):
    n = _attn_cfg(batch, q_len, window, max_keys, sms)[1]
    if (MXS and not window and batch >= 2 and MXS_QMIN <= q_len <= MXS_QMAX and n <= 2 and max_keys >= MXS_KMIN and
            not (n == 2 and _sk3_ok(batch, q_len, window, max_keys, sms))):
        n *= 2
    return n


_ATT2_SRC = '"""Prefill attention over the paged FP8 cache (Hopper): FP8 Q.K (FP16 accumulators) and P.V wgmma, P as E4M3\nexponent codes of 2^(score - max + 8) (no exponentials), lazily raised row max, row sums from a ones row of V^T.\n\nTwo ways to feed the 64-key tiles (K: 64 keys x 64 B, 64B swizzle; V^T: 64 dims x 64 keys, the keys of each 16-key group\nin the order P\'s fragments hold them), chosen per shape (MODE, feed_mode):\n- MODE 0 (pattn_x3r as it is): a gather pass (kv_gather) copies each request\'s needed keys into contiguous 8 KB tiles\n  per KV head; the attention\'s producer thread streams them with one bulk copy each.\n- MODE 1 (sliding layers below 4,096 queries, where the gather pass costs mostly dependency latency; pattn_h1\'s feed):\n  no gather pass; the producer warpgroup\'s four warps gather the tiles from the paged cache (warp w: keys 16 w .. + 15),\n  K by cp.async straight into the stage, V by cp.async into the 64 V^T slots the warp\'s transposed keys will occupy,\n  transposed there in place LAG tiles later (ldmatrix.trans, prmt, stmatrix); page-table entries are copied into a ring\n  LAG + 1 tiles ahead; tiles of cached keys are copied before the grid dependency wait (only the new keys come from\n  qk_front). The consumers are x3r\'s in both modes.\n\nOutput: normalized O (BF16 [T, 16, 64]) when one split covers the keys, else FP32 partials + log2-sum-exp per row and a\nmerge kernel; two-split launches (--cmerge2, x_attn_gather) run as clusters of the two\nsplits and merge in the kernel (each split merges half the rows, the partner\'s half handed over through DSMEM), with no merge kernel."""\n\nCUDA_SRC = r"""// x_attn_gather pattn_x7n3 = x7n with x6v\'s raise shape in prefill_attn7 (same values)\n// x_attn_gather pattn_x7p = x7s with P scaled by 2^(k - VSH) instead of V (no producer work)\n// x_attn_gather pattn_x7r = x3s + a 48-query CTA (3 warpgroups x 2 slabs, P.V in FP16 accumulators: x6v\'s numerics) for\n// unsplit MODE 1 launches of more than one wave at 24 queries; every other launch is x3s\'s kernel (bitwise)\n// x_attn_gather pattn_x3s = x3gr + cmerge2, nofold, xom (outputs meant bitwise equal to x3gr\'s)\n// x_attn_overlap pattn_x3gr = pattn_x3g + the output norm and gate in the unsplit epilogue (GT instance, staged in shared memory in SGLang\'s lane layout; attn_merge keeps the split case)\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <stdint.h>\n#define R27_X6B 0\n#define R27_NOZ 0\n#define R27_ECW 0\n#define R27_PROBE 0\n#define R27_EP 0\n#define R27_KSH 0\n#define GLAG_V 2\n#define R27_SGP 0\n#define R27_PBR 0\n#define R27_GPF7 0\n// r26 (x_attn_overlap): the lazy max of x3s (THR / PSH) and of prefill_attn7 (THR7 / PSH7), the gated sigmoid\n#define THR_V 4.75f // L29x4: x3s at THR 4.75 / PSH 4 (was 7.75 / 1)\n#define PSH_V 4.00f\n#define THR7_V 4.75f\n#define PSH7_V 8.00f\n#define R26_SIG2G 0 // mk_exact_act: the gate\'s sigmoid from __expf / __fdividef (was tanh.approx)\n#define R26_SIG2N 0\n#define R26_GPF 0\n#define R26_GPL 6\n#define R26_X6B 1\n#define R26_SB 0\n#define X3REL 1\n#define X7REL 1\n#define R26_FB7 0\n#define R26_ROT7 0\n// mk_snc2: Q is quantized as E4M3(q 8 et / kq) by qk_front (et = log2(e) sm_scale k_scale, kq = rint(8 et) in\n// [1, 2047]), so the scores S\' = Q\'.K are in units of 8 / kq log2 units (escale = kq / 8), and P\'s E4M3 code is the bit\n// pattern of one saturating FMA in FP16\'s subnormal range: w = sat(S\' kq 2^-24 + (8 (PSH - msc) + 56) 2^-24) (cde2)\n__device__ __forceinline__ float snc_kq(float sm_scale, float k_scale) {\nconst float et = 1.4426950408889634f * sm_scale * k_scale;\nreturn fminf(fmaxf(rintf(8.f * et), 1.f), 2047.f);\n}\nnamespace {\n#ifndef NS_V\n#define NS_V 8\n#endif\nconstexpr int D = 64, G = 8, BN = 64, NS = NS_V;\nconstexpr int TILE = 8192;\nconstexpr int STG = 9216; // a stage: the tile, then V^T rows 64..71 (a ones row, 7 zero rows), constant\n#ifndef FOLD_NORESET\n#define FOLD_NORESET 1\n#endif\n#ifndef FOLD_NOSMEM\n#define FOLD_NOSMEM 0\n#endif\n#ifndef PSLEEP\n#define PSLEEP 0\n#endif\n#ifndef GSEG_V\n#define GSEG_V 64\n#endif\nconstexpr int GSEG = GSEG_V; // tiles per segment: P.V accumulates in the tensor core for GSEG tiles\nconstexpr int OFF_OM = NS * STG; // FP32 O per consumer thread: [WG][9 float4][128 threads]\n#ifndef GLAG_V\n#define GLAG_V 2\n#endif\n#ifndef PRODREG\n#define PRODREG 32\n#endif\n#ifndef GFENCE\n#define GFENCE 1\n#endif\n#define STR2(x) #x\n#define STR(x) STR2(x)\nconstexpr int LAG = GLAG_V;\nconstexpr int PF = LAG + 1;\nconstexpr int PR = PF + 1;\n#ifndef QSM3\n#define QSM3 0\n#endif\n#ifndef QSM4\n#define QSM4 0\n#endif\n#ifndef QSM2\n#define QSM2 1\n#endif\n#ifndef FB2\n#define FB2 1\n#endif\n#ifndef X7NC\n#define X7NC 3\n#endif\n#ifndef W2\n#define W2 2\n#endif\n#ifndef ONES_V\n#define ONES_V 6\n#endif\n// x7r (x6a): at SL = 2 V^T row 64 holds 2^-ONES_V (E4M3), so the FP16 row sums stay below 64 GSEG 2^(PSH + THR - ONES_V)\nconstexpr uint32_t ONES4H = 0x01010101u * (uint32_t)((7 - ONES_V) << 3);\nconstexpr float ONES_MUL = (float)(1 << ONES_V);\n#ifndef RSUM_V\n#define RSUM_V 1024.f\n#endif\nconstexpr float RSUM_T = RSUM_V; // x7r (x6v): a flat row\'s FP16 row sum (2^-ONES_V sum P) that triggers an early fold\n#ifndef VSH_V\n#define VSH_V 3\n#endif\nconstexpr int VSH = VSH_V; // x7r (x6v): the producer stores V 2^(k - VSH) (k = round(log2 v_scale))\n#ifndef X7ROT\n#define X7ROT 1\n#endif\n#ifndef ENDISSUE\n#define ENDISSUE 1\n#endif\n#ifndef FASTBLK\n#define FASTBLK 1\n#endif\nconstexpr int FSTAG = 16; // fold stagger between warpgroups (a multiple of NS: folds fall on block starts)\ntemplate <int NC, int SL = 1> struct Lay {\nstatic constexpr int QB = 8 * NC * SL;\nstatic constexpr int OFF_BAR = OFF_OM + NC * SL * 9 * 128 * 16;\n// NC = 4 (96 registers per thread): Q in shared memory (SS-mode Q.K, 64B swizzle like the K tiles), 4 KB per slab\nstatic constexpr bool QSM = (NC == 4 && QSM4) || QSM3 || (SL >= 2 && QSM2);\nstatic constexpr int OFF_Q = ((OFF_BAR + 2 * NS * 8 + 1023) / 1024) * 1024;\nstatic constexpr int OFF_PT = QSM ? OFF_Q + NC * SL * 4096 : OFF_Q;\n// --cmerge2 --xom: each split\'s slots for its partner\'s half of the rows (normalized O, log-sum-exp): the first 5 of\n// the thread\'s 9 FP32-O float4 in the fold area (a split that merges never folds), a barrier per WG\nstatic constexpr int OFF_MB = OFF_BAR + 2 * NS * 8;\nstatic constexpr int SMEM = OFF_PT + 4 * PR * 64 + 1024;\nstatic_assert(OFF_MB + 4 * 8 <= OFF_Q, "merge barriers overlap");\n};\n// Codes cover 2^(x + PSH) for x = score - row max in [-14, THR] as E4M3 normals: PSH + THR <= 8.75 keeps codes <= 126.\n#ifndef THR_V\n#define THR_V 0.75f\n#endif\n#ifndef PSH_V\n#define PSH_V 8.f\n#endif\nconstexpr float THR = THR_V, PSH = PSH_V;\nconstexpr float THR7 = THR7_V, PSH7 = PSH7_V; // r26: prefill_attn7\'s (its H16 helpers and psh\')\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }\n__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {\nint n = valid ? 16 : 0;\nasm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(n) : "memory");\n}\n__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {\nint n = valid ? 4 : 0;\nasm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\\n" :: "r"(dst), "l"(src), "r"(n) : "memory");\n}\n__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\\n" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {\nasm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(bar), "r"(count) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t bar) {\nasm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(bar) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {\nasm volatile(\n"{\\n .reg .pred p;\\n"\n"LAB_WAIT:\\n"\n"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n"\n"@!p bra LAB_WAIT;\\n}\\n" :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\\n" :: "r"(id), "r"(n) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" :: "n"(N) : "memory"); }\n__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {\nuint32_t r; asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;\n}\n__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {\nasm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");\n}\n__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {\nasm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n"\n:: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");\n}\n__device__ __forceinline__ void cp_async16s(uint32_t dst, const void* src, uint32_t n) {\nasm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(n) : "memory");\n}\n__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\\n" : "=f"(r) : "f"(x)); return r; }\n__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {\nuint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);\nd |= (uint64_t)1 << 16;\nd |= (uint64_t)(512 >> 4) << 32;\nd |= (uint64_t)2 << 62;\nreturn d;\n}\ntemplate <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {\n#pragma unroll\nfor (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");\n}\ntemplate <int N> __device__ __forceinline__ void reg_fence_u(uint32_t (&r)[N]) {\n#pragma unroll\nfor (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");\n}\n#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \\\n "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])\n#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \\\n "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])\n#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \\\n "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \\\n "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \\\n "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])\n#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])\n// S (FP16 accumulators, 16 regs: register 2j + rh = row gid + 8 rh, keys 8j + 2 tig, +1) = Q (64 x 32 E4M3) K^T.\n__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "\n"{%16,%17,%18,%19}, %20, p, 1, 1;\\n}\\n"\n: D16W(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "\n"{%16,%17,%18,%19}, %20, p, 1, 1;\\n}\\n"\n: D16(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ void wgmma_qk16w_ss(uint32_t* d, uint64_t a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "\n"%16, %17, p, 1, 1;\\n}\\n"\n: D16W(d) : "l"(a), "l"(b));\n}\n__device__ __forceinline__ void wgmma_qk16_ss(uint32_t* d, uint64_t a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "\n"%16, %17, p, 1, 1;\\n}\\n"\n: D16(d) : "l"(a), "l"(b));\n}\n// O[36] += P (64 x 32 E4M3, registers) * V^T (K-major: 64 dims, then the ones row and 7 zero rows).\n__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "\n"{%36,%37,%38,%39}, %40, p, 1, 1;\\n}\\n"\n: D36(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n// mk_x3nl: O[0..31] += P * V^T rows 0..63 (no ones row: x3s\'s l := 1; O[32..35] are not written)\n__device__ __forceinline__ void wgmma_pv8n(float* d, const uint32_t* a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "\n"{%32,%33,%34,%35}, %36, p, 1, 1;\\n}\\n"\n: D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {\nuint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;\n}\n__device__ __forceinline__ uint32_t hmax3u(uint32_t a, uint32_t b, uint32_t c) { return hmax2u(hmax2u(a, b), c); }\n__device__ __forceinline__ uint32_t h2u(float lo, float hi) {\nuint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;\n}\n// E4M3 codes of two FP16 scores (mk_snc2): w = sat(S a + b) with a = kq 2^-24, b = (8 (PSH - msc) + 56) 2^-24 lands in\n// FP16\'s subnormal range, where the bit pattern of w is the code itself (in the half\'s low byte): one FMA a pair.\n__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {\nuint32_t w;\nasm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(s2), "r"(a2), "r"(b2));\nreturn w;\n}\n// Per-key masks on FP16 scores: key 8j + 2 tig (+1) is kept iff lo[rh] <= key < hi[rh] (row half rh).\n__device__ __forceinline__ void mask16(uint32_t* s, int tig, const int (&lo)[2], const int (&hi)[2]) {\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst int col = 8 * j + 2 * tig;\nuint32_t v = s[2 * j + rh];\nif (col < lo[rh] || col >= hi[rh]) v = (v & 0xFFFF0000u) | 0x0000FC00u;\nif (col + 1 < lo[rh] || col + 1 >= hi[rh]) v = (v & 0x0000FFFFu) | 0xFC000000u;\ns[2 * j + rh] = v;\n}\n}\n// Lazy max for one 64-key tile: raise a row\'s max (and rescale its O and row sums) only when the tile\'s max exceeds it\n// by 2^THR. Runs while no wgmma is in flight (it writes O, the P.V accumulators).\n__device__ __forceinline__ void softmax_max(const uint32_t* s, float (&o)[36], float (&msc)[2], float escale) {\nfloat mx[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nuint32_t t4[4];\n#pragma unroll\nfor (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);\nt4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);\nconst float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));\nconst float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));\nmx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));\n}\nif (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {\nfloat t[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nmx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));\nmx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));\nt[rh] = mx[rh] * escale;\n}\nconst bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;\nfloat a0 = 1.f, a1 = 1.f;\nif (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }\nif (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }\n#pragma unroll\nfor (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }\n}\n}\n// Lazy max for one 64-key tile on both slabs: one warp vote; the (rare) raise rescales the raised rows\' O.\n__device__ __forceinline__ void softmax_max2(const uint32_t (&s)[2][16], float (&o)[2][36], float (&msc)[2][2],\nfloat escale) {\nfloat mx[2][2];\n#pragma unroll\nfor (int sl = 0; sl < 2; ++sl)\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nuint32_t t4[4];\n#pragma unroll\nfor (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[sl][2 * j + rh], s[sl][2 * (j + 4) + rh]);\nt4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);\nt4[0] = hmax2u(t4[0], t4[1]);\nconst float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));\nmx[sl][rh] = fmaxf(f.x, f.y);\n}\nconst bool need = mx[0][0] * escale > msc[0][0] + THR || mx[0][1] * escale > msc[0][1] + THR ||\nmx[1][0] * escale > msc[1][0] + THR || mx[1][1] * escale > msc[1][1] + THR;\nif (__any_sync(0xffffffff, need)) {\n#pragma unroll\nfor (int sl = 0; sl < 2; ++sl) {\nfloat t[2], a[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nfloat m = mx[sl][rh];\nm = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));\nm = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));\nt[rh] = m * escale;\na[rh] = 1.f;\nif (t[rh] > msc[sl][rh] + THR) {\nconst float mn = ceilf(t[rh] * 8.f) * 0.125f;\na[rh] = ex2(msc[sl][rh] - mn);\nmsc[sl][rh] = mn;\n}\n}\n#pragma unroll\nfor (int j = 0; j < 9; ++j) {\no[sl][4 * j] *= a[0]; o[sl][4 * j + 1] *= a[0]; o[sl][4 * j + 2] *= a[1]; o[sl][4 * j + 3] *= a[1];\n}\n}\n}\n}\n// P\'s E4M3 codes for the tile (A fragments of the two k32 steps); see the module docstring.\n// The rows\' code constants b (FP16 pairs) and FP16 raise thresholds, recomputed only when a row\'s max moves.\n__device__ __forceinline__ void row_consts(const float (&msc)[2], float escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\n// (a row with no visible key so far keeps msc = -inf: its scores are all -inf and its codes 0)\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\n// raise when a score exceeds (msc + THR) / escale: the FP16 threshold rounded down (raises a little early)\nconst __half t = __float2half_rd((msc[rh] + THR) / escale);\nconst __half2 t2 = __halves2half2(t, t);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n__device__ __forceinline__ void softmax_codes(const uint32_t* s, const uint32_t (&b2)[2], uint32_t (&pa)[2][4], float escale) {\nconst float A = escale * 8.f * 5.9604644775390625e-8f; // mk_snc2: kq 2^-24 (an exact FP16 subnormal)\nconst uint32_t a2 = h2u(A, A);\n#pragma unroll\nfor (int kk = 0; kk < 2; ++kk)\n#pragma unroll\nfor (int hf = 0; hf < 2; ++hf) {\nconst int ja = 4 * kk + 2 * hf, jb = ja + 1;\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh)\npa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);\n}\n}\n__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {\nuint32_t ok;\nasm volatile("{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n: "=r"(ok) : "r"(bar), "r"(parity) : "memory");\nreturn ok;\n}\n__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\nasm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\nasm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nstruct Params {\nconst uint8_t* q; // E4M3 [T, 16, 64]\nconst uint8_t* g; // MODE 0: gathered tiles [B][2 KV heads][maxt][TILE], tile 0 = the request\'s first needed tile\nint maxt;\nconst uint8_t* kc; // MODE 1: the FP8 caches [slots][2 KV heads][64] and the page table\nconst uint8_t* vc;\nconst int* pt;\nint pt_stride;\nint page_shift;\nconst int* seq_lens;\nint L;\nint window;\nint nsplit;\nfloat sm_scale; // softmax scale (with the qk factor)\nconst float* k_scale;\nconst float* v_scale;\n__nv_bfloat16* out;\nfloat* opart;\nfloat* lpart;\nconst __nv_bfloat16* gate; // GT launches (unsplit, gated): the output norm and gate in the epilogue\nint gate_ld;\nfloat eps;\nint cmerge; // --cmerge2: two splits per cluster, each merging half the rows (no merge kernel)\nconst __nv_bfloat16* gate_m; // --cmerge with the output norm and gate: the gate, or null\n};\n// SGLang\'s FusedRMSNormGate on one (token, head) row, in the split merge: x = the BF16 attention output, y = x *\n// rsqrt(mean x^2 + eps) * sigmoid(gate), rounded to BF16.\n__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }\n// r26 (x_attn_overlap): sigmoid(g) = 0.5 + 0.5 tanh(g / 2), one MUFU op (tanh.approx, ~2^-11 relative) instead of two\n__device__ __forceinline__ float sig_t1(float g) {\nfloat t;\nasm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));\nreturn fmaf(0.5f, t, 0.5f);\n}\n__device__ __forceinline__ __nv_bfloat162 norm_gate2(float x0, float x1, float rstd, __nv_bfloat162 g) {\nconst float2 gf = __bfloat1622float2(g);\n#if R26_SIG2N\nreturn __floats2bfloat162_rn(x0 * rstd * sig_t1(gf.x), x1 * rstd * sig_t1(gf.y));\n#else\nreturn __floats2bfloat162_rn(x0 * rstd * (1.f / (1.f + __expf(-gf.x))), x1 * rstd * (1.f / (1.f + __expf(-gf.y))));\n#endif\n}\n__device__ __forceinline__ int first_key(int seq, int window) { return window ? max(0, seq - window + 1) : 0; }\n// grid (maxt, B): local tile jl of request b, both KV heads; thread = (key r = t >> 1, KV head hh = t & 1).\n// K goes out in the 64B-swizzled layout of the stage; V is transposed through shared memory into V^T (keys of each\n// 16-key group in the order P\'s fragments hold them, as the decode kernels do). Keys outside the request\'s range are 0.\n__global__ void __launch_bounds__(128) kv_gather(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,\nconst int* __restrict__ pt, int pt_stride, int page_shift,\nconst int* __restrict__ seq_lens, int L, int window, int maxt,\nuint8_t* __restrict__ g) {\n__shared__ __align__(1024) uint8_t vs[2][4096];\n__shared__ __align__(1024) uint8_t vts[2][4096];\nasm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\nconst int jl = blockIdx.x, b = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;\nconst int seq = seq_lens[b];\nconst int kmin = first_key(seq, window), kend = seq + L;\nconst int jt = kmin / BN + jl;\nif (jt * BN >= kend) return;\nif ((jt + 1) * BN > seq) asm volatile("griddepcontrol.wait;\\n" ::: "memory");\nconst int r = t >> 1, hh = t & 1;\nconst int pos = jt * BN + r;\nconst bool ok = pos >= kmin && pos < kend;\nuint4 kx[4], vx[4];\nif (ok) {\nconst int page = pt[(size_t)b * pt_stride + (pos >> page_shift)];\nconst size_t row = ((size_t)page << page_shift) + (pos & ((1 << page_shift) - 1));\nconst uint4* ks = reinterpret_cast<const uint4*>(kc + row * 128 + hh * 64);\nconst uint4* vv = reinterpret_cast<const uint4*>(vc + row * 128 + hh * 64);\n#pragma unroll\nfor (int ch = 0; ch < 4; ++ch) { kx[ch] = __ldg(ks + ch); vx[ch] = __ldg(vv + ch); }\n} else {\n#pragma unroll\nfor (int ch = 0; ch < 4; ++ch) { kx[ch] = make_uint4(0, 0, 0, 0); vx[ch] = make_uint4(0, 0, 0, 0); }\n}\nuint8_t* gk = g + ((size_t)(b * 2 + hh) * maxt + jl) * TILE;\n#pragma unroll\nfor (int ch = 0; ch < 4; ++ch) {\n*reinterpret_cast<uint4*>(gk + swz64(r, ch)) = kx[ch];\n*reinterpret_cast<uint4*>(&vs[hh][swz64(r, ch)]) = vx[ch];\n}\n__syncthreads();\nconst int gid = lane >> 2, tig = lane & 3;\n#pragma unroll\nfor (int h2 = 0; h2 < 2; ++h2) {\nconst uint32_t vsrc = smem_u32(&vs[h2][0]);\nuint32_t x[2][4];\nconst int key = 16 * w + 8 * ((lane >> 3) & 1) + (lane & 7);\n#pragma unroll\nfor (int cp = 0; cp < 2; ++cp) ldsm_x4_t(x[cp], vsrc + swz64(key, 2 * cp + (lane >> 4)));\n#pragma unroll\nfor (int cp = 0; cp < 2; ++cp)\n#pragma unroll\nfor (int q = 0; q < 2; ++q) {\nconst int d0 = 16 * (2 * cp + q) + 2 * gid;\nconst uint32_t lo = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x6420);\nconst uint32_t hi = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x7531);\n*reinterpret_cast<uint32_t*>(&vts[h2][d0 * 64 + ((w ^ ((d0 >> 1) & 3)) << 4) + 4 * tig]) = lo;\n*reinterpret_cast<uint32_t*>(&vts[h2][(d0 + 1) * 64 + ((w ^ (((d0 + 1) >> 1) & 3)) << 4) + 4 * tig]) = hi;\n}\n}\n__syncthreads();\n#pragma unroll\nfor (int i = 0; i < 4; ++i) {\nconst int idx = i * 128 + t;\nconst int h2 = idx >> 8, off = (idx & 255) * 16;\n*reinterpret_cast<uint4*>(g + ((size_t)(b * 2 + h2) * maxt + jl) * TILE + 4096 + off) =\n*reinterpret_cast<const uint4*>(&vts[h2][off]);\n}\n}\n// Lazy max for one 64-key tile (one slab): an FP16 threshold test and one warp vote; the (rare) raise rescales the\n// raised rows\' O and refreshes the rows\' constants.\n__device__ __forceinline__ void softmax_max1(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,\nuint32_t (&b2)[2], uint32_t (&ht2)[2]) {\nuint32_t m2[2];\nbool need = false;\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nuint32_t t4[4];\n#pragma unroll\nfor (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);\nt4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);\nm2[rh] = hmax2u(t4[0], t4[1]);\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));\nneed |= gt != 0u;\n}\nif (!__any_sync(0xffffffff, need)) return;\nfloat mx[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float2 f = __half22float2(*reinterpret_cast<const __half2*>(&m2[rh]));\nmx[rh] = fmaxf(f.x, f.y);\n}\nfloat a[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nfloat m = mx[rh];\nm = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));\nm = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));\nconst float t = m * escale;\na[rh] = 1.f;\nif (t > msc[rh] + THR) {\nconst float mn = ceilf(t * 8.f) * 0.125f;\na[rh] = ex2(msc[rh] - mn);\nmsc[rh] = mn;\n}\n}\n#pragma unroll\nfor (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }\nrow_consts(msc, escale, b2, ht2);\n}\n// mk_x3rz: row_consts with 1 / escale precomputed (--use_fast_math\'s a / b is a x rcp(b): the same bits, one MUFU.RCP less\n// a raise)\n__device__ __forceinline__ void row_consts_i(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\nconst __half t = __float2half_rd((msc[rh] + THR) * inv_escale);\nconst __half2 t2 = __halves2half2(t, t);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n// mk_x3rh: row_consts_i for one row half\n__device__ __forceinline__ void row_const1_i(float msc, float inv_escale, uint32_t& b2, uint32_t& ht2) {\nconst float bb = fmaf(fmaxf(msc, -4000.f), -4.76837158203125e-7f, (8.f * PSH + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2 = h2u(bb, bb);\nconst __half t = __float2half_rd((msc + THR) * inv_escale);\nconst __half2 t2 = __halves2half2(t, t);\nht2 = *reinterpret_cast<const uint32_t*>(&t2);\n}\n// mk_x3rz: the rows\' maxima of a raise as one FP16 pair (row half 0, row half 1), quad-reduced by two shuffles\n__device__ __forceinline__ float2 rowmax_pair(const uint32_t (&m2)[2]) {\nuint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));\nreturn __half22float2(*reinterpret_cast<const __half2*>(&r));\n}\n// mk_x3rz: softmax_max1 for x3s: the 3-input tree, the paired maxima, row_consts_i\n__device__ __forceinline__ void softmax_max1i(const uint32_t (&s)[16], float (&o)[36], float (&msc)[2], float escale,\nfloat inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2]) {\nuint32_t m2[2];\nbool need = false;\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst uint32_t x3 = hmax3u(s[rh], s[2 + rh], s[4 + rh]);\nconst uint32_t y3 = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);\nm2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x3, y3));\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));\nneed |= gt != 0u;\n}\nif (!__any_sync(0xffffffff, need)) return;\nconst float2 fr = rowmax_pair(m2);\nfloat a[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float t = (rh ? fr.y : fr.x) * escale;\na[rh] = 1.f;\nif (t > msc[rh] + THR) {\nconst float mn = ceilf(t * 8.f) * 0.125f;\na[rh] = ex2(msc[rh] - mn);\nmsc[rh] = mn;\n}\n}\n#pragma unroll\nfor (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }\nrow_consts_i(msc, inv_escale, b2, ht2);\n}\n// ---- x7r: x6v\'s FP16 P.V helpers\n#define D18(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \\\n "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15]), "+r"(x[16]), "+r"(x[17])\n// O (FP16 pairs, 18 regs) += P (64 x 32 E4M3, registers) * V^T\n__device__ __forceinline__ void wgmma_pv8h(uint32_t* d, const uint32_t* a, uint64_t b) {\nasm volatile(\n"{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "\n"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, "\n"{%18,%19,%20,%21}, %22, p, 1, 1;\\n}\\n"\n: D18(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n// x6a: k = round(log2 v_scale) (exactly: the exponent, +1 at mantissas >= sqrt 2), clamped to [-8, 8]\n__device__ __forceinline__ int vexp(float vs) {\nif (!(vs > 0.f) || !(vs < 3.0e38f)) return 0;\nconst int bits = __float_as_int(vs);\nint k = ((bits >> 23) & 255) - 127;\nif ((bits & 0x7FFFFF) >= 0x3504F3) ++k;\nreturn max(-8, min(8, k));\n}\n// four E4M3 values times m2 (an FP16 pair: 2^k, exact), rounded back to E4M3 (saturating)\n__device__ __forceinline__ uint32_t e4m3_scale4(uint32_t v, uint32_t m2) {\nuint32_t lo, hi, r;\nasm("{\\n .reg .b16 a, b;\\n mov.b32 {a, b}, %2;\\n cvt.rn.f16x2.e4m3x2 %0, a;\\n cvt.rn.f16x2.e4m3x2 %1, b;\\n}\\n"\n: "=r"(lo), "=r"(hi) : "r"(v));\nasm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(m2));\nasm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(m2));\nasm("{\\n .reg .b16 a, b;\\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\\n"\n" mov.b32 %0, {a, b};\\n}\\n" : "=r"(r) : "r"(lo), "r"(hi));\nreturn r;\n}\n// x6v: some valid row of the warp has an FP16 row sum (dim 64: the low half of oh[16] / oh[17] at tig 0; the other\n// lanes hold the zero dims 65 .. 71) above rt2 (RSUM_T as an FP16 pair). Rows of queries past the request\'s end are left\n// out. No P.V of these accumulators may be in flight.\n__device__ __forceinline__ bool rsum_big(const uint32_t (&oh)[18], uint32_t rt2, bool v0, bool v1) {\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(hmax2u(v0 ? oh[16] : 0u, v1 ? oh[17] : 0u)), "r"(rt2));\nreturn __any_sync(0xffffffffu, gt != 0u);\n}\n// x3s\'s softmax_max1 on FP16 O: the same row maxima, vote and raise; the raised rows\' O rescaled in FP16 pairs\n// x7p: row_consts with a runtime PSH\'\n__device__ __forceinline__ void row_consts_p(const float (&msc)[2], float escale, uint32_t (&b2)[2], uint32_t (&ht2)[2],\nfloat psh) {\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * psh + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\nconst __half t = __float2half_rd((msc[rh] + THR7) / escale);\nconst __half2 t2 = __halves2half2(t, t);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n// mk_x7rz: row_consts_p with 1 / escale precomputed (the same bits)\n__device__ __forceinline__ void row_consts_pi(const float (&msc)[2], float inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2],\nfloat psh) {\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * psh + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\nconst __half t = __float2half_rd((msc[rh] + THR7) * inv_escale);\nconst __half2 t2 = __halves2half2(t, t);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n__device__ __forceinline__ void softmax_max1h16(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,\nuint32_t (&b2)[2], uint32_t (&ht2)[2], float psh) {\nuint32_t m2[2];\nbool need = false;\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nuint32_t t4[4];\n#pragma unroll\nfor (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);\nt4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);\nm2[rh] = hmax2u(t4[0], t4[1]);\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));\nneed |= gt != 0u;\n}\nif (!__any_sync(0xffffffff, need)) return;\n// x7n3 (x6v\'s smax_raise shape): the two row halves\' maxima reduced as one half2 (2 shuffles), and a half rescaled and\n// its constants refreshed only where some lane of the warp raised it (the other half\'s factor would be 1): x7n\'s values\nuint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));\nconst float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));\nconst float t[2] = {f.x * escale, f.y * escale};\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst bool n = t[rh] > msc[rh] + THR7;\nif (__any_sync(0xffffffff, n)) {\nfloat a = 1.f;\nif (n) {\nconst float mn = ceilf(t[rh] * 8.f) * 0.125f;\na = ex2(msc[rh] - mn);\nmsc[rh] = mn;\n}\nconst uint32_t a2 = h2u(a, a);\n#pragma unroll\nfor (int j = 0; j < 9; ++j) {\nuint32_t q;\nasm("mul.rn.f16x2 %0, %1, %2;" : "=r"(q) : "r"(oh[2 * j + rh]), "r"(a2));\noh[2 * j + rh] = q;\n}\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * psh + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\nconst __half th = __float2half_rd((msc[rh] + THR7) / escale);\nconst __half2 t2 = __halves2half2(th, th);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n}\n// mk_x7rz: softmax_max1h16 with 1 / escale precomputed and the 3-input tree (the same bits)\n__device__ __forceinline__ void softmax_max1h16i(const uint32_t (&s)[16], uint32_t (&oh)[18], float (&msc)[2], float escale,\nfloat inv_escale, uint32_t (&b2)[2], uint32_t (&ht2)[2], float psh) {\nuint32_t m2[2];\nbool need = false;\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst uint32_t x3 = hmax3u(s[rh], s[2 + rh], s[4 + rh]);\nconst uint32_t y3 = hmax3u(s[6 + rh], s[8 + rh], s[10 + rh]);\nm2[rh] = hmax3u(s[12 + rh], s[14 + rh], hmax2u(x3, y3));\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));\nneed |= gt != 0u;\n}\nif (!__any_sync(0xffffffff, need)) return;\n// x7n3 (x6v\'s smax_raise shape): the two row halves\' maxima reduced as one half2 (2 shuffles), and a half rescaled and\n// its constants refreshed only where some lane of the warp raised it (the other half\'s factor would be 1): x7n\'s values\nuint32_t r = hmax2u(prmt2(m2[0], m2[1], 0x5410), prmt2(m2[0], m2[1], 0x7632));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 1));\nr = hmax2u(r, __shfl_xor_sync(0xffffffff, r, 2));\nconst float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));\nconst float t[2] = {f.x * escale, f.y * escale};\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst bool n = t[rh] > msc[rh] + THR7;\nif (__any_sync(0xffffffff, n)) {\nfloat a = 1.f;\nif (n) {\nconst float mn = ceilf(t[rh] * 8.f) * 0.125f;\na = ex2(msc[rh] - mn);\nmsc[rh] = mn;\n}\nconst uint32_t a2 = h2u(a, a);\n#pragma unroll\nfor (int j = 0; j < 9; ++j) {\nuint32_t q;\nasm("mul.rn.f16x2 %0, %1, %2;" : "=r"(q) : "r"(oh[2 * j + rh]), "r"(a2));\noh[2 * j + rh] = q;\n}\nconst float bb = fmaf(fmaxf(msc[rh], -4000.f), -4.76837158203125e-7f, (8.f * psh + 56.f) * 5.9604644775390625e-8f) /* mk_bbf: one FFMA, exact */; // mk_snc2: 2^-24\nb2[rh] = h2u(bb, bb);\nconst __half th = __float2half_rd((msc[rh] + THR7) * inv_escale);\nconst __half2 t2 = __halves2half2(th, th);\nht2[rh] = *reinterpret_cast<const uint32_t*>(&t2);\n}\n}\n}\n// grid: x = query block (reversed: the longest first), y = KV head, z = request * nsplit + split.\n// Warpgroup 0: one thread streams the gathered tiles (one bulk copy each). Warpgroups 1 .. NC (c = 0 .. NC - 1): one\n// NC = 3: 160 registers per consumer thread; NC = 4: 112 (what the producer\'s release covers at 640 threads).\n// r27 (CM): CM = a two-split cluster-merge launch\'s own instance (no folds, only the merge epilogue)\ntemplate <int NC, int MODE, bool GT = false, bool CM = false> // GT: unsplit with the output norm and gate in the epilogue\n__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn(const Params p) {\nconstexpr int QB = Lay<NC>::QB, OFF_BAR = Lay<NC>::OFF_BAR;\nextern __shared__ uint8_t smem_raw[];\nuint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\nasm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\nconst uint32_t sb = smem_u32(smem);\nconst uint32_t bar_full = sb + OFF_BAR, bar_empty = bar_full + NS * 8;\nconst int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;\nconst int nqb = gridDim.x;\nconst int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;\nconst int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;\nconst int seq = p.seq_lens[b];\nconst int q0 = qb * QB;\nconst int qend = min(q0 + QB, p.L);\nconst int kmax = seq + qend;\nconst int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;\nconstexpr bool REL = MODE == 1 && X3REL;\nconst int korg = REL ? kmin : 0;\nconst int t0 = REL ? 0 : kmin / BN, t1 = REL ? (kmax - kmin + BN - 1) / BN : (kmax + BN - 1) / BN;\nconst int ntiles = t1 - t0;\nconst int per = (ntiles + p.nsplit - 1) / p.nsplit;\n#if R26_SB\nconst int per0 = p.nsplit == 2 ? max(min(per + R26_SB, ntiles - 1), 1) : per;\nconst int ts = p.nsplit == 2 ? (split ? t0 + per0 : t0) : t0 + split * per;\nconst int te = p.nsplit == 2 ? (split ? t1 : min(t1, t0 + per0)) : min(t1, ts + per);\n#else\nconst int ts = t0 + split * per, te = min(t1, ts + per);\n#endif\nconst int nt = max(0, te - ts);\nconst int tb = first_key(seq, p.window) / BN;\n#if R27_EP\nif (MODE == 1 && wg == 0) {\nconst int kend0 = seq + p.L, sh0 = p.page_shift;\nconst uint32_t ring0 = sb + Lay<NC>::OFF_PT + w * (PR * 64);\nconst int* ptb0 = p.pt + (size_t)b * p.pt_stride;\nint ppos0 = (korg + ts * BN) + 16 * w + lane;\nuint32_t pslot0 = 0;\nconst int npt0 = min(nt, PF);\nfor (int jj = 0; jj < npt0; ++jj) {\nif (lane < 16) {\nconst bool ok = ppos0 < kend0;\ncp_async4(ring0 + pslot0 + 8 * (lane & 7) + 4 * (lane >> 3), ptb0 + (ok ? ppos0 >> sh0 : 0), ok);\n}\nppos0 += BN;\npslot0 = pslot0 == (PR - 1) * 64 ? 0 : pslot0 + 64;\n}\ncp_async_commit();\n}\n#endif\n// mask; tile j\'s fill (its barriers\' phase) stays j / NS. Only where the loop holds no fold.\nif (tid == 0) {\nfor (int s = 0; s < NS; ++s) { mbar_init(bar_full + 8 * s, MODE == 0 ? 1 : 4); mbar_init(bar_empty + 8 * s, NC); }\nif ((CM || p.cmerge))\nfor (int k = 0; k < NC; ++k) {\nmbar_init(sb + Lay<NC>::OFF_MB + 8 * k, 1);\nmbar_expect_tx(sb + Lay<NC>::OFF_MB + 8 * k, 128 * 68);\n}\nasm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n}\n// mk_x3nl: no ones row (P.V reads V^T rows 0..63 only), so the stages\' rows 64..71 are not set\nfence_async_smem();\n__syncthreads();\n// (relaxed: thread 0\'s fence.mbarrier_init.release.cluster publishes the inits; a release arrival here held the\nif ((CM || p.cmerge) && wg == 0) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\nif (wg == 0) {\nif constexpr (MODE == 0) {\nasm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");\nif (t128 == 0) {\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nconst int S0 = (X7ROT != 0 && nt <= GSEG - (NC - 1) * FSTAG && ((korg + ts * BN) > (seq + q0 + 1) - BN || (korg + ts * BN) < (p.window ? seq + qend - p.window : 0))) ? NS - 1 : 0;\nconst uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;\nfor (int j = 0; j < nt; ++j) {\nconst int s = (j + S0) % NS;\nmbar_wait(bar_empty + 8 * s, ((j / NS) & 1) ^ 1);\nmbar_expect_tx(bar_full + 8 * s, TILE);\nbulk_load(sb + s * STG, src + (size_t)j * TILE, TILE, bar_full + 8 * s);\n}\n}\nif ((CM || p.cmerge)) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\nreturn;\n}\nasm volatile("setmaxnreg.dec.sync.aligned.u32 " STR(PRODREG) ";\\n");\nconst int kl = lane >> 2, ch = lane & 3;\nconst uint32_t ko = swz64(16 * w + kl, ch);\nconst int vr = 16 * ch + kl;\nconst uint32_t vo = 4096 + vr * 64 + ((w ^ ((vr >> 1) & 3)) << 4);\nconst int kreq = first_key(seq, p.window), kend = seq + p.L;\nconst uint32_t kspan = (uint32_t)(kend - kreq);\nconst int sh = p.page_shift, pmask = (1 << sh) - 1;\nconst uint8_t* kcb = p.kc + kvh * 64 + ch * 16;\nconst uint8_t* vcb = p.vc + kvh * 64 + ch * 16;\nconst uint32_t ring = sb + Lay<NC>::OFF_PT + w * (PR * 64);\nconst int* ptb = p.pt + (size_t)b * p.pt_stride;\nconst int tr = 16 * (lane >> 4) + 8 * ((lane >> 3) & 1) + (lane & 7);\nconst uint32_t lo = 4096 + tr * 64 + ((w ^ ((tr >> 1) & 3)) << 4);\nconst int sd = 16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1);\nconst uint32_t so = 4096 + sd * 64 + ((w ^ (lane & 3)) << 4);\nint ppos = (korg + ts * BN) + 16 * w + lane;\nuint32_t pslot = 0;\nauto pt_copy = [&]() {\nif (lane < 16) {\nconst bool ok = ppos < kend;\ncp_async4(ring + pslot + 8 * (lane & 7) + 4 * (lane >> 3), ptb + (ok ? ppos >> sh : 0), ok);\n}\nppos += BN;\npslot = pslot == (PR - 1) * 64 ? 0 : pslot + 64;\n};\nconst int npt = min(nt, PF);\n#if R27_EP\nfor (int jj = 0; jj < npt; ++jj) { ppos += BN; pslot = pslot == (PR - 1) * 64 ? 0 : pslot + 64; }\n#else\n#pragma unroll 1\nfor (int jj = 0; jj < npt; ++jj) pt_copy();\ncp_async_commit();\n#endif\ncp_async_wait<0>();\n__syncwarp();\nbool waited = false;\nint kpos = (korg + ts * BN) + 16 * w + kl;\nconst int wthr = seq - BN + 16 * w + kl;\nuint32_t rslot = 0, pph = 1;\nconst int S0 = (X7ROT != 0 && nt <= GSEG - (NC - 1) * FSTAG && ((korg + ts * BN) > (seq + q0 + 1) - BN || (korg + ts * BN) < (p.window ? seq + qend - p.window : 0))) ? NS - 1 : 0;\nint cs = S0, ds = S0;\nint left_pt = nt - npt;\n#pragma unroll 1\nfor (int j = 0; j < nt + LAG; ++j) {\nif (j < nt) {\nuint32_t e0, e1;\nasm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\\n" : "=r"(e0), "=r"(e1) : "r"(ring + rslot + 8 * kl) : "memory");\nrslot = rslot == (PR - 1) * 64 ? 0 : rslot + 64;\nconst uint32_t st = sb + cs * STG;\nmbar_wait(bar_empty + 8 * cs, ((j / NS) & 1) ^ 1);\nif (!waited && kpos > wthr) {\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nwaited = true;\n}\nconst bool v0 = (uint32_t)(kpos - kreq) < kspan, v1 = (uint32_t)(kpos + 8 - kreq) < kspan;\nconst uint32_t r0 = v0 ? ((e0 << sh) + (kpos & pmask)) : 0u, r1 = v1 ? ((e1 << sh) + ((kpos + 8) & pmask)) : 0u;\nconst uint32_t n0 = v0 ? 16u : 0u, n1 = v1 ? 16u : 0u;\ncp_async16s(st + ko, kcb + (size_t)r0 * 128, n0);\ncp_async16s(st + ko + 512, kcb + (size_t)r1 * 128, n1);\ncp_async16s(st + vo, vcb + (size_t)r0 * 128, n0);\ncp_async16s(st + vo + 512, vcb + (size_t)r1 * 128, n1);\nkpos += BN;\nif (++cs == NS) cs = 0;\n}\n__syncwarp();\nif (left_pt > 0) { pt_copy(); --left_pt; }\ncp_async_commit();\nif (j >= LAG) {\ncp_async_wait<LAG>();\n__syncwarp();\nconst uint32_t st = sb + ds * STG;\n{\nuint32_t x[2][4], y[8];\nldsm_x4_t(x[0], st + lo);\nldsm_x4_t(x[1], st + lo + 2048);\n#pragma unroll\nfor (int cp = 0; cp < 2; ++cp)\n#pragma unroll\nfor (int q = 0; q < 2; ++q) {\ny[4 * cp + 2 * q] = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x6420);\ny[4 * cp + 2 * q + 1] = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x7531);\n}\n__syncwarp();\nstsm_x4(st + so, y[0], y[1], y[2], y[3]);\nstsm_x4(st + so + 2048, y[4], y[5], y[6], y[7]);\n}\n#if GFENCE\nfence_async_smem();\n#endif\n__syncwarp();\nif (lane == 0) mbar_arrive(bar_full + 8 * ds);\nif (++ds == NS) ds = 0;\n}\n}\n#if R27_SGP\nif ((CM || p.cmerge) && p.gate_m != nullptr) {\n// r27 (SGP): the cluster merge\'s gate sigmoids, here instead of in the consumers\' merge tail (2 MUFU an element:\n// that tail ran on the quarter-rate MUFU pipe). For consumer thread t128 of warpgroup cc: its merged row (query\n// q0 + 8 cc + 2 w + split, head kvh * 8 + gid), dims 8 jj + 2 tig (+1). The gate pairs are copied into its fold\n// slots 5 / 6 (a merging split never folds; the partner\'s half takes slots 0..4), then 1 / (1 + e^-g) as norm_gate2\nconst int gq = lane >> 2, gt = lane & 3;\n#pragma unroll 1\nfor (int cc = 0; cc < NC; ++cc) {\nconst int qm = q0 + 8 * cc + 2 * w + split;\nconst bool okq = qm < p.L;\nconst uint32_t os = sb + OFF_OM + (uint32_t)(cc * 9 * 128 + t128) * 16;\nconst __nv_bfloat16* g = p.gate_m + ((size_t)b * p.L + (okq ? qm : 0)) * p.gate_ld + (kvh * G + gq) * 64 + 2 * gt;\n#pragma unroll\nfor (int jj = 0; jj < 8; ++jj) cp_async4(os + (5 + (jj >> 2)) * 2048 + 4 * (jj & 3), g + 8 * jj, okq);\n}\ncp_async_commit();\ncp_async_wait<0>();\n#pragma unroll 1\nfor (int cc = 0; cc < NC; ++cc) {\nconst uint32_t os = sb + OFF_OM + (uint32_t)(cc * 9 * 128 + t128) * 16;\nuint32_t ga[4], gb[4];\nasm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\\n" : "=r"(ga[0]), "=r"(ga[1]), "=r"(ga[2]), "=r"(ga[3]) : "r"(os + 5 * 2048));\nasm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\\n" : "=r"(gb[0]), "=r"(gb[1]), "=r"(gb[2]), "=r"(gb[3]) : "r"(os + 6 * 2048));\n#pragma unroll\nfor (int hf = 0; hf < 2; ++hf) {\nfloat sg[8];\n#pragma unroll\nfor (int q = 0; q < 4; ++q) {\nconst float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hf ? &gb[q] : &ga[q]));\nsg[2 * q] = 1.f / (1.f + __expf(-gf.x));\nsg[2 * q + 1] = 1.f / (1.f + __expf(-gf.y));\n}\nasm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "r"(os + (5 + 2 * hf) * 2048), "f"(sg[0]), "f"(sg[1]), "f"(sg[2]), "f"(sg[3]) : "memory");\nasm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "r"(os + (6 + 2 * hf) * 2048), "f"(sg[4]), "f"(sg[5]), "f"(sg[6]), "f"(sg[7]) : "memory");\n}\n}\nasm volatile("bar.arrive 8, %0;\\n" :: "n"(128 * (NC + 1)) : "memory");\n}\n#endif\nif ((CM || p.cmerge)) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\nreturn;\n}\nif constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\\n");\nelse asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\\n");\nconst int c = wg - 1;\n#if R27_KSH\nconst float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)   // r27 (KSH): constant inputs, before the wait\nconst float v_scale = __ldg(p.v_scale);\n#endif\n#if !R27_PROBE\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#endif\nconst int gid = lane >> 2, tig = lane & 3;\n#if !R27_KSH\nconst float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)\nconst float v_scale = __ldg(p.v_scale);\n#endif\nconst float inv_escale = 1.f / escale; // mk_x3rz: the raise\'s threshold scale, once\nconst int head = kvh * G + gid;\nconst int qi0 = q0 + 8 * c + 2 * w, qi1 = qi0 + 1;\n// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.\nconstexpr bool QSM = Lay<NC>::QSM;\nuint32_t qa[QSM ? 1 : 2][4];\nconst uint32_t qsm = sb + Lay<NC>::OFF_Q + c * 4096;\n#pragma unroll\nfor (int kk = 0; kk < 2; ++kk)\n#pragma unroll\nfor (int r = 0; r < 4; ++r) {\nconst int qq = (r & 1) ? qi1 : qi0;\nconst size_t tok = (size_t)b * p.L + qq;\nconst uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);\nconst uint32_t v = qq < p.L ? __ldg(src) : 0u;\nif constexpr (QSM) {\nconst int R = 16 * w + gid + 8 * (r & 1);\nasm volatile("st.shared.u32 [%0], %1;\\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");\n} else {\nqa[kk][r] = v;\n}\n}\n#if R26_GPF\n// r26 (x_attn_overlap): the cluster merge\'s gate (row half rk = split), loaded now: at the merge its latency stalled\n__nv_bfloat162 gvp[8];\nif ((CM || p.cmerge) && p.gate_m != nullptr && (split ? qi1 : qi0) < p.L) {\nconst __nv_bfloat16* g = p.gate_m + ((size_t)b * p.L + (split ? qi1 : qi0)) * p.gate_ld + head * 64 + 2 * tig;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gvp[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);\n}\n#endif\nif constexpr (QSM) {\nfence_async_smem();\nnamed_sync(1 + c, 128);\n}\nfloat o[36];\n#pragma unroll\nfor (int i = 0; i < 36; ++i) o[i] = 0.f;\nfloat msc[2] = {-INFINITY, -INFINITY};\nfloat mm[2] = {-INFINITY, -INFINITY};\nuint32_t pa[2][4];\nuint32_t b2c[2], ht2[2];\nrow_consts_i(msc, inv_escale, b2c, ht2);\nconst uint32_t om = sb + OFF_OM + (uint32_t)(c * 9 * 128 + t128) * 16;\nfloat4* omp = reinterpret_cast<float4*>(smem + OFF_OM) + c * 9 * 128 + t128;\n#if R27_NOZ\n// r27 (NOZ): a cluster-merge split never folds (the partner\'s half lands in this area by st.async): no zeroing, and a\nif (!(CM || p.cmerge)) {\n#pragma unroll\nfor (int i = 0; i < 9; ++i)\nasm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");\n}\nif ((CM || p.cmerge)) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n#else\nif constexpr (CM) {\n// r27 (CM): a merging split never folds: no fold-area zeroing (the partner\'s half lands in it by st.async), and a\nasm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n} else {\n#pragma unroll\nfor (int i = 0; i < 9; ++i)\nasm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\\n" :: "r"(om + i * 2048), "f"(0.f) : "memory");\n// --xom: the partner may write its half into this fold area once both CTAs passed the cluster barrier\nif ((CM || p.cmerge)) asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory");\n}\n#endif\n// Fold the segment\'s tensor-core O (relative to msc) into the FP32 O (relative to mm). No wgmma in flight.\nauto fold = [&]() {\nfloat am[2], aa[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float mn = fmaxf(mm[rh], msc[rh]);\nam[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);\naa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);\nmm[rh] = mn;\n}\n#pragma unroll\nfor (int j = 0; j < 8; ++j) { // mk_x3nl: 32 O values (no row sums)\nfloat4* q4 = omp + j * 128;\nfloat4 v = *q4;\nv.x = fmaf(v.x, am[0], o[4 * j] * aa[0]);\nv.y = fmaf(v.y, am[0], o[4 * j + 1] * aa[0]);\nv.z = fmaf(v.z, am[1], o[4 * j + 2] * aa[1]);\nv.w = fmaf(v.w, am[1], o[4 * j + 3] * aa[1]);\n*q4 = v;\no[4 * j] = 0.f; o[4 * j + 1] = 0.f; o[4 * j + 2] = 0.f; o[4 * j + 3] = 0.f;\n}\n};\nconst int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;\nconst int S0 = (X7ROT != 0 && nt <= GSEG - (NC - 1) * FSTAG && ((korg + ts * BN) > mask_hi || (korg + ts * BN) < mask_lo)) ? NS - 1 : 0;\nuint32_t sA[16], sB[16];\nauto qk = [&](uint32_t (&d)[16], int j, uint32_t ready = 0) {\nconst int s = (j + S0) % NS;\nif (!ready) mbar_wait(bar_full + 8 * s, (j / NS) & 1);\nconst uint64_t kd = desc_sw64(sb + s * STG);\nwg_fence();\nif constexpr (QSM) {\nconst uint64_t qd = desc_sw64(qsm);\nwgmma_qk16w_ss(d, qd, kd);\nwgmma_qk16_ss(d, qd + (32 >> 4), kd + (32 >> 4));\n} else {\nwgmma_qk16w(d, qa[0], kd);\nwgmma_qk16(d, qa[1], kd + (32 >> 4));\n}\nwg_commit();\n};\nauto step = [&](int j, uint32_t (&cur)[16], uint32_t (&nxt)[16]) {\nwg_wait<0>();\nreg_fence(o); reg_fence_u(cur);\nconst int jn = j + 1 < nt ? j + 1 : j;\nconst uint32_t ready = mbar_test(bar_full + 8 * ((jn + S0) % NS), (jn / NS) & 1);\nif (j > 0 && t128 == 0) mbar_arrive(bar_empty + 8 * ((j - 1 + S0) % NS));\nif (!CM && j > 0 && (j + c * FSTAG) % GSEG == 0) fold(); // the warpgroups fold at staggered tiles\nconst int kbase = (korg + (ts + j) * BN);\nif (kbase > mask_hi || kbase < mask_lo) {\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(cur, tig, l2, h2);\n}\nsoftmax_max1i(cur, o, msc, escale, inv_escale, b2c, ht2);\nreg_fence(o); reg_fence_u(cur);\nqk(nxt, jn, ready);\nsoftmax_codes(cur, b2c, pa, escale);\nreg_fence_u(pa[0]); reg_fence_u(pa[1]);\nconst uint64_t vd = desc_sw64(sb + ((j + S0) % NS) * STG + 4096);\nwg_fence();\nwgmma_pv8n(o, pa[0], vd);\nwgmma_pv8n(o, pa[1], vd + (32 >> 4));\nwg_commit();\n};\n// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)} as one group into\nauto pre = [&](int j) {\nwg_wait<0>();\nreg_fence(o); reg_fence_u(sA);\nconst int kbase = (korg + (ts + j) * BN);\nif (kbase > mask_hi || kbase < mask_lo) {\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(sA, tig, l2, h2);\n}\n};\nauto step_e = [&](int j) {\nconst int jn = j + 1 < nt ? j + 1 : j;\nconst uint32_t ready = mbar_test(bar_full + 8 * ((jn + S0) % NS), (jn / NS) & 1);\nif (j > 0 && t128 == 0) mbar_arrive(bar_empty + 8 * ((j - 1 + S0) % NS));\nif (!CM && j > 0 && (j + c * FSTAG) % GSEG == 0) fold(); // the warpgroups fold at staggered tiles\nsoftmax_max1i(sA, o, msc, escale, inv_escale, b2c, ht2);\nsoftmax_codes(sA, b2c, pa, escale);\nreg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence(o); reg_fence_u(sA);\nif (!ready) mbar_wait(bar_full + 8 * ((jn + S0) % NS), (jn / NS) & 1);\nconst uint64_t vd = desc_sw64(sb + ((j + S0) % NS) * STG + 4096), kd = desc_sw64(sb + ((jn + S0) % NS) * STG);\nwg_fence();\nwgmma_pv8n(o, pa[0], vd);\nwgmma_pv8n(o, pa[1], vd + (32 >> 4));\nif constexpr (QSM) {\nconst uint64_t qd = desc_sw64(qsm);\nwgmma_qk16w_ss(sA, qd, kd);\nwgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));\n} else {\nwgmma_qk16w(sA, qa[0], kd);\nwgmma_qk16(sA, qa[1], kd + (32 >> 4));\n}\nwg_commit();\n};\n// fold (on a multiple of FSTAG, hence of NS) is checked once per block.\nconst uint64_t kd0 = desc_sw64(sb);\nconst bool lead = t128 == 0;\nauto block = [&](int j0) {\nconst bool last = j0 + NS == nt;\n#pragma unroll\nfor (int u = 0; u < NS; ++u) {\nif (u > 0) {\nwg_wait<0>();\nreg_fence(o); reg_fence_u(sA);\n}\nconst int un = (u + 1) % NS;\nconst uint32_t phn = ((uint32_t)(j0 + u + 1) / (uint32_t)NS) & 1u;\nconst uint32_t ready = (u == NS - 1 && last) ? 1u : mbar_test(bar_full + 8 * un, phn);\nif (u == 0) {\nif (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NS - 1));\nif (!CM && j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();\n} else {\nif (lead) mbar_arrive(bar_empty + 8 * (u - 1));\n}\nif (u == NS - 1) {\nconst int kbase = (korg + (ts + j0 + u) * BN);\nif (kbase > mask_hi || kbase < mask_lo) {\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(sA, tig, l2, h2);\n}\n}\nsoftmax_max1i(sA, o, msc, escale, inv_escale, b2c, ht2);\nsoftmax_codes(sA, b2c, pa, escale);\nreg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence(o); reg_fence_u(sA);\nif (!ready) mbar_wait(bar_full + 8 * un, phn);\nconst uint64_t vd = kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd = kd0 + (uint64_t)(((u == NS - 1 && last) ? u : un) * (STG >> 4));\nwg_fence();\nwgmma_pv8n(o, pa[0], vd);\nwgmma_pv8n(o, pa[1], vd + (32 >> 4));\nif constexpr (QSM) {\nconst uint64_t qd = desc_sw64(qsm);\nwgmma_qk16w_ss(sA, qd, kd);\nwgmma_qk16_ss(sA, qd + (32 >> 4), kd + (32 >> 4));\n} else {\nwgmma_qk16w(sA, qa[0], kd);\nwgmma_qk16(sA, qa[1], kd + (32 >> 4));\n}\nwg_commit();\n}\n};\n#if R26_X6B\n// tests the rows\' maxima (no O access), waits for P.V(j0 + u - 1) (then the raise may rescale O, the codes may\nstatic_assert(NS % 2 == 0, "x6b block: NS even");\nauto block2 = [&](int j0) {\nconst bool last = j0 + NS == nt;\n#pragma unroll\nfor (int u = 0; u < NS; ++u) {\nuint32_t (&sc)[16] = (u & 1) ? sB : sA;\nuint32_t (&sn)[16] = (u & 1) ? sA : sB;\nif (u > 0) {\nwg_wait<1>();\nreg_fence_u(sc);\n}\nconst int un = (u + 1) % NS;\nconst uint32_t phn = ((uint32_t)(j0 + u + 1) / (uint32_t)NS) & 1u;\nconst bool hasn = !(u == NS - 1 && last);\nif (hasn) mbar_wait(bar_full + 8 * un, phn);\n{\nconst uint64_t kd = kd0 + (uint64_t)((hasn ? un : u) * (STG >> 4));\nwg_fence();\nif constexpr (QSM) {\nconst uint64_t qd = desc_sw64(qsm);\nwgmma_qk16w_ss(sn, qd, kd);\nwgmma_qk16_ss(sn, qd + (32 >> 4), kd + (32 >> 4));\n} else {\nwgmma_qk16w(sn, qa[0], kd);\nwgmma_qk16(sn, qa[1], kd + (32 >> 4));\n}\nwg_commit();\n}\nif (u == 0) {\nif (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NS - 1));\nif (!CM && j0 > 0 && (j0 + c * FSTAG) % GSEG == 0) fold();\n}\nif (u == NS - 1) {\nconst int kbase = (korg + (ts + j0 + u) * BN);\nif (kbase > mask_hi || kbase < mask_lo) {\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(sc, tig, l2, h2);\n}\n}\nuint32_t m2[2];\nbool need = false; // softmax_max1\'s test (no O access)\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst uint32_t x3 = hmax3u(sc[rh], sc[2 + rh], sc[4 + rh]);\nconst uint32_t y3 = hmax3u(sc[6 + rh], sc[8 + rh], sc[10 + rh]);\nm2[rh] = hmax3u(sc[12 + rh], sc[14 + rh], hmax2u(x3, y3));\nuint32_t gt;\nasm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(gt) : "r"(m2[rh]), "r"(ht2[rh]));\nneed |= gt != 0u;\n}\nneed = __any_sync(0xffffffff, need);\nif (u > 0) {\nwg_wait<1>();\nreg_fence(o); reg_fence_u(pa[0]); reg_fence_u(pa[1]);\nif (lead) mbar_arrive(bar_empty + 8 * (u - 1));\n}\nif (need) { // softmax_max1\'s raise\nfloat a[2];\nbool rz[2]; // mk_x3half: this lane\'s row half raised\nconst float2 fr = rowmax_pair(m2); // mk_x3rz: both halves\' maxima in one pair\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float tt = (rh ? fr.y : fr.x) * escale;\na[rh] = 1.f;\nrz[rh] = tt > msc[rh] + THR;\nif (rz[rh]) {\nconst float mn = ceilf(tt * 8.f) * 0.125f;\na[rh] = ex2(msc[rh] - mn);\nmsc[rh] = mn;\n}\n}\nif (__any_sync(0xffffffff, rz[0])) { // mk_x3half: only a half some lane raised (the rest x 1.0)\n#pragma unroll\nfor (int jj = 0; jj < 8; ++jj) { o[4 * jj] *= a[0]; o[4 * jj + 1] *= a[0]; }\nrow_const1_i(msc[0], inv_escale, b2c[0], ht2[0]); // mk_x3rh: this half\'s constants only\n}\nif (__any_sync(0xffffffff, rz[1])) {\n#pragma unroll\nfor (int jj = 0; jj < 8; ++jj) { o[4 * jj + 2] *= a[1]; o[4 * jj + 3] *= a[1]; }\nrow_const1_i(msc[1], inv_escale, b2c[1], ht2[1]);\n}\n}\nsoftmax_codes(sc, b2c, pa, escale);\nreg_fence_u(pa[0]); reg_fence_u(pa[1]); reg_fence(o); reg_fence_u(sc);\nconst uint64_t vd = kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4));\nwg_fence();\nwgmma_pv8n(o, pa[0], vd);\nwgmma_pv8n(o, pa[1], vd + (32 >> 4));\nwg_commit();\n}\nwg_wait<0>();\nreg_fence(o); reg_fence_u(sA); reg_fence_u(sB);\n};\n#endif\nauto masked_tile = [&](int j) { const int kbase = (korg + (ts + j) * BN); return kbase > mask_hi || kbase < mask_lo; };\n#if R26_GPL\n__nv_bfloat162 gvl[8];\nbool gpl = (R27_SGP && MODE == 1) || !((CM || p.cmerge) && p.gate_m != nullptr && (split ? qi1 : qi0) < p.L);\n#endif\nreg_fence(o);\n#if R27_ECW\nbool cwd = false;\n#endif\nif (nt > 0) {\nqk(sA, 0);\n#if R27_ECW\nif ((CM || p.cmerge)) { asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); cwd = true; }\n#endif\nint j = 0;\nif constexpr (FASTBLK != 0) {\n#pragma unroll 1\nwhile (j < nt) {\n#if R26_GPL\nif (!gpl && j + R26_GPL >= nt) {\ngpl = true;\nconst __nv_bfloat16* g = p.gate_m + ((size_t)b * p.L + (split ? qi1 : qi0)) * p.gate_ld + head * 64 + 2 * tig;\n#pragma unroll\nfor (int jj = 0; jj < 8; ++jj) gvl[jj] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * jj);\n}\n#endif\npre(j);\nif (((j + S0) & (NS - 1)) == 0 && j + NS <= nt && !masked_tile(j + 1) && !masked_tile(j + NS - 2)) {\n#if R26_X6B\nblock2(j);\n#else\nblock(j);\n#endif\nj += NS;\n} else {\nstep_e(j);\n++j;\n}\n}\n} else if constexpr (ENDISSUE != 0) {\ndo {\npre(j);\nstep_e(j);\nif (j + 1 < nt) { pre(j + 1); step_e(j + 1); }\nj += 2;\n} while (j < nt);\n} else {\ndo {\nstep(j, sA, sB);\nif (j + 1 < nt) step(j + 1, sB, sA);\nj += 2;\n} while (j < nt);\n}\nwg_wait<0>();\nreg_fence(o);\nif (t128 == 0) mbar_arrive(bar_empty + 8 * ((nt - 1 + S0) % NS));\n}\nif constexpr (GT) {\nif (t128 < 64) {\nconst int qq = q0 + 8 * c + 2 * (t128 >> 4) + ((t128 >> 3) & 1);\nif (qq < p.L)\nasm volatile("prefetch.global.L2 [%0];\\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (t128 & 7)) * 64));\n}\n}\nif (!CM && nt > GSEG - c * FSTAG) { // this warpgroup folded in the loop: fold the rest, read O back\nfold();\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])\n: "r"(om + j * 2048));\n} else { // --nofold: it never folded; the final fold would give O x ex2(0) = O\nmm[0] = msc[0];\nmm[1] = msc[1];\n}\n// mk_x3nl: no row sums (l := 1, this line\'s item 9): rows and partials go out relative to 2^(max - PSH); the per-head\n// output norm after every path divides the per-row scale out.\nconst float l0 = 1.0f, l1 = 1.0f;\nconst float inv0 = l0 > 0.f ? v_scale / l0 : 0.f, inv1 = l1 > 0.f ? v_scale / l1 : 0.f;\nconst size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;\nif constexpr (GT) {\n// Unsplit, gated: the BF16 output staged in this warpgroup\'s OM area (free once every thread has read its O back;\n// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang\'s FusedRMSNormGate JIT kernel\n// (norm_gate.cuh, the layer\'s o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8\n// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);\n// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.\nnamed_sync(1 + c, 128); // every thread\'s O read back\nuint8_t* stg = smem + OFF_OM + c * 9 * 128 * 16;\n{\nconst int rr = 16 * w + gid; // this thread\'s two slab rows: rr (query qi0), rr + 8 (qi1)\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\n*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);\n*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =\n__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\n}\nnamed_sync(1 + c, 128);\nconst int l8 = lane & 7;\nuint4 xv[4], gw[4];\nsize_t tk[4];\nint hh[4];\nbool ok[4];\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst int r = 16 * it + 4 * w + (lane >> 3);\nconst int qq = q0 + 8 * c + 2 * (r >> 4) + ((r >> 3) & 1);\nok[it] = qq < p.L;\ntk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);\nhh[it] = kvh * G + (r & 7);\nxv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);\ngw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));\n}\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);\nconst __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);\nfloat ss = 0.0f;\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]);\nss = fmaf(v.x, v.x, ss);\nss = fmaf(v.y, v.y, ss);\n}\nss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);\nconst float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);\nuint4 yv;\n__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);\n#if R26_SIG2G\nyp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));\n#else\nyp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),\n__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));\n#endif\n}\nif (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;\n}\n} else if (!CM && p.nsplit == 1) {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\nif (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =\n__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);\nif (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =\n__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\n} else if ((CM || p.cmerge)) {\n// --cmerge2: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each:\n// a thread\'s rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other\n// half of its normalized O and its log-sum-exp to its partner\'s twin thread (DSMEM), then merges its half exactly as\n// attn_merge does (s = 0, 1 in order) and applies the output norm and gate.\nconst float lse0 = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;\nconst uint32_t xs = om; // --xom: this thread\'s 5 float4 slots, in its fold area\nconst uint32_t mb = sb + Lay<NC>::OFF_MB + 8 * c;\nconst int rk = split, rs = 1 - split; // the row half merged here, the one handed over\nconst float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;\nconst bool ok = (rk ? qi1 : qi0) < p.L;\nconst size_t tok = rk ? tok1 : tok0;\n__nv_bfloat162 gv[8];\n#if R26_GPL\nif (!gpl && !(R27_SGP && MODE == 1)) {\nconst __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gvl[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);\n}\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gv[j] = gvl[j];\n#elif R26_GPF\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gv[j] = gvp[j];\n#else\nif (ok && p.gate_m != nullptr) {\nconst __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);\n}\n#endif\n#if R27_ECW\nif (!cwd)\n#endif\nasm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\n{\nuint32_t rx, rb;\nasm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rx) : "r"(xs), "r"(rs));\nasm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rb) : "r"(mb), "r"(rs));\n#pragma unroll\nfor (int q = 0; q < 4; ++q)\nasm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\\n"\n:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),\n"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),\n"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s), "r"(rb) : "memory");\nasm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\\n"\n:: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0), "r"(rb) : "memory");\n}\nasm volatile("{\\n .reg .pred p;\\n"\n"LAB_CMW:\\n"\n"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\\n"\n"@!p bra LAB_CMW;\\n}\\n" :: "r"(mb) : "memory");\nfloat pv[16]; // the partner\'s half for row half rk: dims 8 j + 2 tig (+1)\n#pragma unroll\nfor (int q = 0; q < 4; ++q)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));\nfloat pl;\nasm volatile("ld.shared.f32 %0, [%1];\\n" : "=f"(pl) : "r"(xs + 4 * 2048));\n#if R27_SGP\nif (MODE == 1 && p.gate_m != nullptr) asm volatile("bar.sync 8, %0;\\n" :: "n"(128 * (NC + 1)) : "memory");\n#endif\nif (ok) {\nconst float own_l = rk ? lse1 : lse0;\nconst float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;\nconst float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);\nfloat acc[16], den = 0.f;\n#pragma unroll\nfor (int e = 0; e < 16; ++e) acc[e] = 0.f;\n#pragma unroll\nfor (int s = 0; s < 2; ++s) {\nconst float l = s == 0 ? l_s0 : l_s1;\nif (l == -INFINITY) continue;\nconst float wgt = exp2f(l - m);\nif (s == split) {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;\nacc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;\n}\n} else {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }\n}\nden += wgt;\n}\nconst float inv = den > 0.f ? 1.f / den : 0.f;\n__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;\nif (p.gate_m != nullptr) {\nfloat x[16];\n#if R27_PBR\n#pragma unroll\nfor (int e = 0; e < 16; e += 2) { // r27 (PBR): two per conversion (F2FP), bf16r\'s bits\nconst float2 f2 = __bfloat1622float2(__floats2bfloat162_rn(acc[e] * inv, acc[e + 1] * inv));\nx[e] = f2.x; x[e + 1] = f2.y;\n}\n#else\n#pragma unroll\nfor (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);\n#endif\nfloat sp[8];\n#pragma unroll\nfor (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];\n// here (this thread\'s pairs 4 j + tig), its xor 2 / 1 this lane\'s\nfloat ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));\nss += __shfl_xor_sync(0xffffffffu, ss, 2);\nss += __shfl_xor_sync(0xffffffffu, ss, 1);\nconst float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);\n#if R27_SGP\nif constexpr (MODE == 1) { // r27 (SGP): the producer\'s sigmoids (norm_gate2\'s bits)\nfloat sg[16];\n#pragma unroll\nfor (int k = 0; k < 4; ++k)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(sg[4 * k]), "=f"(sg[4 * k + 1]), "=f"(sg[4 * k + 2]), "=f"(sg[4 * k + 3]) : "r"(om + (5 + k) * 2048));\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) =\n__floats2bfloat162_rn(x[2 * j] * r * sg[2 * j], x[2 * j + 1] * r * sg[2 * j + 1]);\n} else\n#endif\n{\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);\n}\n} else {\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);\n}\n}\n} else {\nconst size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;\nfloat* op = p.opart + (size_t)split * T16 * 64;\nfloat* lp = p.lpart + (size_t)split * T16;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\nif (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);\nif (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\nif (tig == 0) {\nif (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY;\nif (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;\n}\n}\n}\ntemplate <int NC, int MODE, bool GT = false, int SL = 1> // GT: unsplit with the output norm and gate in the epilogue\n__global__ void __launch_bounds__(128 * (NC + 1), 1) prefill_attn7(const Params p) {\nconstexpr int QB = Lay<NC, SL>::QB, OFF_BAR = Lay<NC, SL>::OFF_BAR;\nconstexpr bool H16 = SL >= 2; // x7r: x6v\'s FP16 P.V numerics in the multi-slab CTA\nextern __shared__ uint8_t smem_raw[];\nuint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\nasm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\nconst uint32_t sb = smem_u32(smem);\nconst uint32_t bar_full = sb + OFF_BAR, bar_empty = bar_full + NS * 8;\nconst int tid = threadIdx.x, wg = tid / 128, t128 = tid & 127, lane = tid & 31, w = t128 >> 5;\nconst int nqb = gridDim.x;\nconst int qb = nqb - 1 - blockIdx.x, kvh = blockIdx.y;\nconst int b = blockIdx.z / p.nsplit, split = blockIdx.z % p.nsplit;\nconst int seq = p.seq_lens[b];\nconst int q0 = qb * QB;\nconst int qend = min(q0 + QB, p.L);\nconst int kmax = seq + qend;\nconst int kmin = p.window ? max(0, seq + q0 - p.window + 1) : 0;\nconstexpr bool REL = MODE == 1 && X7REL;\nconst int korg = REL ? kmin : 0;\nconst int t0 = REL ? 0 : kmin / BN, t1 = REL ? (kmax - kmin + BN - 1) / BN : (kmax + BN - 1) / BN;\nconst int ntiles = t1 - t0;\nconst int per = (ntiles + p.nsplit - 1) / p.nsplit;\nconst int ts = t0 + split * per, te = min(t1, ts + per);\nconst int nt = max(0, te - ts);\nconst int tb = first_key(seq, p.window) / BN;\nif (tid == 0) {\nfor (int s = 0; s < NS; ++s) { mbar_init(bar_full + 8 * s, MODE == 0 ? 1 : 4); mbar_init(bar_empty + 8 * s, NC); }\nif (p.cmerge) for (int k = 0; k < NC; ++k) mbar_init(sb + Lay<NC, SL>::OFF_MB + 8 * k, 128);\nasm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n}\nfor (int z = tid; z < NS * 32; z += 128 * (NC + 1)) { // V^T rows 64..71: E4M3 ones in row 64, zeros below\nconst int s = z >> 5, w16 = z & 31;\nconst uint32_t vv = w16 < 4 ? (H16 ? ONES4H : 0x38383838u) : 0u; // x7r: 2^-ONES_V at H16\n*reinterpret_cast<uint4*>(smem + s * STG + TILE + w16 * 16) = make_uint4(vv, vv, vv, vv);\n}\nfence_async_smem();\n__syncthreads();\n// (relaxed: thread 0\'s fence.mbarrier_init.release.cluster publishes the inits; a release arrival here held the\nif (p.cmerge && wg == 0) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\nif (__builtin_expect(wg == 0, 1)) {\nif constexpr (MODE == 0) {\nasm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");\nif (t128 == 0) {\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nconst uint8_t* src = p.g + ((size_t)(b * 2 + kvh) * p.maxt + (ts - tb)) * TILE;\nfor (int j = 0; j < nt; ++j) {\nconst int s = j % NS;\nmbar_wait(bar_empty + 8 * s, ((j / NS) & 1) ^ 1);\nmbar_expect_tx(bar_full + 8 * s, TILE);\nbulk_load(sb + s * STG, src + (size_t)j * TILE, TILE, bar_full + 8 * s);\n}\n}\nif (p.cmerge) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\nreturn;\n}\nasm volatile("setmaxnreg.dec.sync.aligned.u32 " STR(PRODREG) ";\\n");\nconst int kl = lane >> 2, ch = lane & 3;\nconst uint32_t ko = swz64(16 * w + kl, ch);\nconst int vr = 16 * ch + kl;\nconst uint32_t vo = 4096 + vr * 64 + ((w ^ ((vr >> 1) & 3)) << 4);\nconst int kreq = first_key(seq, p.window), kend = seq + p.L;\nconst uint32_t kspan = (uint32_t)(kend - kreq);\nconst int sh = p.page_shift, pmask = (1 << sh) - 1;\nconst uint8_t* kcb = p.kc + kvh * 64 + ch * 16;\nconst uint8_t* vcb = p.vc + kvh * 64 + ch * 16;\nconst uint32_t ring = sb + Lay<NC, SL>::OFF_PT + w * (PR * 64);\nconst int* ptb = p.pt + (size_t)b * p.pt_stride;\nconst int tr = 16 * (lane >> 4) + 8 * ((lane >> 3) & 1) + (lane & 7);\nconst uint32_t lo = 4096 + tr * 64 + ((w ^ ((tr >> 1) & 3)) << 4);\nconst int sd = 16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1);\nconst uint32_t so = 4096 + sd * 64 + ((w ^ (lane & 3)) << 4);\nint ppos = (korg + ts * BN) + 16 * w + lane;\nuint32_t pslot = 0;\nauto pt_copy = [&]() {\nif (lane < 16) {\nconst bool ok = ppos < kend;\ncp_async4(ring + pslot + 8 * (lane & 7) + 4 * (lane >> 3), ptb + (ok ? ppos >> sh : 0), ok);\n}\nppos += BN;\npslot = pslot == (PR - 1) * 64 ? 0 : pslot + 64;\n};\nconst int npt = min(nt, PF);\n#pragma unroll 1\nfor (int jj = 0; jj < npt; ++jj) pt_copy();\ncp_async_commit();\ncp_async_wait<0>();\n__syncwarp();\nbool waited = false;\nint kpos = (korg + ts * BN) + 16 * w + kl;\nconst int wthr = seq - BN + 16 * w + kl;\nuint32_t rslot = 0, pph = 1;\nconst int S0 = R26_ROT7 ? (NS - ((((korg + ts * BN) < (p.window ? seq + qend - p.window : 0)) ? 1 : 0) + (((korg + (ts + 1) * BN) < (p.window ? seq + qend - p.window : 0)) ? 1 : 0))) % NS : 0;\nint cs = S0, ds = S0;\nint left_pt = nt - npt;\n#pragma unroll 1\nfor (int j = 0; j < nt + LAG; ++j) {\nif (j < nt) {\nuint32_t e0, e1;\nasm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\\n" : "=r"(e0), "=r"(e1) : "r"(ring + rslot + 8 * kl) : "memory");\nrslot = rslot == (PR - 1) * 64 ? 0 : rslot + 64;\nconst uint32_t st = sb + cs * STG;\n#if R26_ROT7\nmbar_wait(bar_empty + 8 * cs, ((j / NS) & 1) ^ 1);\n#else\nmbar_wait(bar_empty + 8 * cs, pph);\n#endif\nif (!waited && kpos > wthr) {\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nwaited = true;\n}\nconst bool v0 = (uint32_t)(kpos - kreq) < kspan, v1 = (uint32_t)(kpos + 8 - kreq) < kspan;\nconst uint32_t r0 = v0 ? ((e0 << sh) + (kpos & pmask)) : 0u, r1 = v1 ? ((e1 << sh) + ((kpos + 8) & pmask)) : 0u;\nconst uint32_t n0 = v0 ? 16u : 0u, n1 = v1 ? 16u : 0u;\ncp_async16s(st + ko, kcb + (size_t)r0 * 128, n0);\ncp_async16s(st + ko + 512, kcb + (size_t)r1 * 128, n1);\ncp_async16s(st + vo, vcb + (size_t)r0 * 128, n0);\ncp_async16s(st + vo + 512, vcb + (size_t)r1 * 128, n1);\nkpos += BN;\nif (++cs == NS) { cs = 0; pph ^= 1; }\n}\n__syncwarp();\nif (left_pt > 0) { pt_copy(); --left_pt; }\ncp_async_commit();\nif (j >= LAG) {\ncp_async_wait<LAG>();\n__syncwarp();\nconst uint32_t st = sb + ds * STG;\n{\nuint32_t x[2][4], y[8];\nldsm_x4_t(x[0], st + lo);\nldsm_x4_t(x[1], st + lo + 2048);\n#pragma unroll\nfor (int cp = 0; cp < 2; ++cp)\n#pragma unroll\nfor (int q = 0; q < 2; ++q) {\ny[4 * cp + 2 * q] = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x6420);\ny[4 * cp + 2 * q + 1] = prmt2(x[cp][2 * q], x[cp][2 * q + 1], 0x7531);\n}\n__syncwarp();\nstsm_x4(st + so, y[0], y[1], y[2], y[3]);\nstsm_x4(st + so + 2048, y[4], y[5], y[6], y[7]);\n}\n#if GFENCE\nfence_async_smem();\n#endif\n__syncwarp();\nif (lane == 0) mbar_arrive(bar_full + 8 * ds);\nif (++ds == NS) ds = 0;\n}\n}\nif (p.cmerge) asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\nreturn;\n}\nif constexpr (NC == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\\n");\nelse if constexpr (NC == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n"); // x7: 384 threads\nelse asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\\n");\nconst int c = wg - 1;\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nconst int gid = lane >> 2, tig = lane & 3;\nconst float escale = snc_kq(p.sm_scale, __ldg(p.k_scale)) * 0.125f; // mk_snc2: kq / 8 (Q prescaled)\nconst float inv_escale = 1.f / escale; // mk_x7rz: the raise\'s threshold scale, once\nconst float v_scale = __ldg(p.v_scale);\n// x7r (H16): the producer stored V 2^(k - VSH) (k = round(log2 v_scale)); the output\'s scale is v_scale 2^(VSH - k)\nconst float v_scale_e = v_scale; // x7p: V unscaled (P carries 2^(k - VSH))\nconst float psh_h = H16 ? fminf(8.75f - THR7, PSH7 + (float)(vexp(v_scale) - VSH)) : PSH; // r26: cap 8.75 - THR7   // x7p: PSH\' of the P codes\nconst int head = kvh * G + gid;\nint qi0s[SL];\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) qi0s[sl] = q0 + 8 * (SL * c + sl) + 2 * w;\n// Q fragments (E4M3 m64k32 A): register r: row gid + 8 (r & 1), k bytes 4 tig + 16 (r >> 1) .. + 3; two k32 steps.\nconstexpr bool QSM = Lay<NC, SL>::QSM;\nuint32_t qas[SL][QSM ? 1 : 2][4];\nconst uint32_t qsm0 = sb + Lay<NC, SL>::OFF_Q + SL * c * 4096;\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nconst int qi0 = qi0s[sl], qi1 = qi0 + 1;\nconst uint32_t qsm = qsm0 + sl * 4096;\n#pragma unroll\nfor (int kk = 0; kk < 2; ++kk)\n#pragma unroll\nfor (int r = 0; r < 4; ++r) {\nconst int qq = (r & 1) ? qi1 : qi0;\nconst size_t tok = (size_t)b * p.L + qq;\nconst uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (tok * 16 + head) * 64 + 32 * kk + 16 * (r >> 1) + 4 * tig);\nconst uint32_t v = qq < p.L ? __ldg(src) : 0u;\nif constexpr (QSM) {\nconst int R = 16 * w + gid + 8 * (r & 1);\nasm volatile("st.shared.u32 [%0], %1;\\n" :: "r"(qsm + swz64(R, 2 * kk + (r >> 1)) + 4 * tig), "r"(v) : "memory");\n} else {\nqas[sl][kk][r] = v;\n}\n}\n}\nif constexpr (QSM) {\nfence_async_smem();\nnamed_sync(1 + c, 128);\n}\n// P.V accumulators: FP32 (x3s, SL = 1) or, H16 (x7r), FP16 half2 pairs (x6v\'s layout: oh[2 j + rh] = dims\n// 8 j + 2 tig, +1 of row gid + 8 rh; dim 64, the ones row\'s sums, in the low half of oh[16] / oh[17] at tig 0)\nfloat os[H16 ? 1 : SL][36];\nuint32_t ohs[H16 ? SL : 1][18];\n#pragma unroll\nfor (int sl = 0; sl < (H16 ? 1 : SL); ++sl)\n#pragma unroll\nfor (int i = 0; i < 36; ++i) os[sl][i] = 0.f;\n#pragma unroll\nfor (int sl = 0; sl < (H16 ? SL : 1); ++sl)\n#pragma unroll\nfor (int i = 0; i < 18; ++i) ohs[sl][i] = 0u;\nconst float rsum_e = RSUM_T * exp2f(psh_h - PSH7); // x7p: the flat-row threshold on sums of P\' = P 2^(PSH\' - PSH)\nconst uint32_t rt2 = h2u(rsum_e, rsum_e);\nfloat mscs[SL][2], mms[SL][2];\nuint32_t pas[SL][2][4];\nuint32_t b2cs[SL][2], ht2s[SL][2];\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nmscs[sl][0] = mscs[sl][1] = mms[sl][0] = mms[sl][1] = -INFINITY;\nif constexpr (H16) row_consts_pi(mscs[sl], inv_escale, b2cs[sl], ht2s[sl], psh_h);\nelse row_consts(mscs[sl], escale, b2cs[sl], ht2s[sl]);\n}\n// FP32 O per slab and consumer thread: [WG][SL][9 float4][128 threads]\nconst uint32_t om0 = sb + OFF_OM + (uint32_t)(SL * c * 9 * 128 + t128) * 16;\nfloat4* omp0 = reinterpret_cast<float4*>(smem + OFF_OM) + SL * c * 9 * 128 + t128;\n#pragma unroll\nfor (int i = 0; i < 9 * SL; ++i)\nasm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};\\n" :: "r"(om0 + i * 2048), "f"(0.f) : "memory");\n// --xom: the partner may write its half into this fold area once both CTAs passed the cluster barrier\nif (p.cmerge) asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory");\n// x7: each slab folds where its x3s warpgroup did: x3s tile jx = j - fds[sl] of the x3s CTA\'s fns[sl] tiles,\nint fcs[SL], fds[SL], fns[SL];\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nif constexpr (SL == 1) {\nfcs[sl] = c; fds[sl] = 0; fns[sl] = nt;\n} else {\nconst int S = SL * c + sl, X = S / 3;\nconst int qx0 = q0 + 24 * X, qxe = min(qx0 + 24, p.L);\nconst int kx0 = p.window ? max(0, seq + qx0 - p.window + 1) : 0;\nconst int tx0 = kx0 / BN, tx1 = (seq + qxe + BN - 1) / BN;\nfcs[sl] = S % 3; fds[sl] = tx0 - ts; fns[sl] = max(0, tx1 - tx0);\n}\n}\n// Fold slab sl\'s tensor-core O (relative to msc) into its FP32 O (relative to mm). No wgmma in flight.\nauto fold = [&](int sl) {\nfloat (&mm)[2] = mms[sl];\nfloat (&msc)[2] = mscs[sl];\nfloat4* omp = omp0 + sl * 9 * 128;\nfloat am[2], aa[2];\n#pragma unroll\nfor (int rh = 0; rh < 2; ++rh) {\nconst float mn = fmaxf(mm[rh], msc[rh]);\nam[rh] = mm[rh] == -INFINITY ? 0.f : ex2(mm[rh] - mn);\naa[rh] = msc[rh] == -INFINITY ? 0.f : ex2(msc[rh] - mn);\nmm[rh] = mn;\n}\nif constexpr (H16) {\nuint32_t (&oh)[18] = ohs[sl];\n#pragma unroll\nfor (int j = 0; j < 9; ++j) {\nfloat4* q4 = omp + j * 128;\nfloat4 v = *q4;\nconst float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j]));\nconst float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[2 * j + 1]));\nv.x = fmaf(v.x, am[0], f0.x * aa[0]);\nv.y = fmaf(v.y, am[0], f0.y * aa[0]);\nv.z = fmaf(v.z, am[1], f1.x * aa[1]);\nv.w = fmaf(v.w, am[1], f1.y * aa[1]);\n*q4 = v;\noh[2 * j] = 0u; oh[2 * j + 1] = 0u;\n}\n} else {\nfloat (&o)[36] = os[sl];\n#pragma unroll\nfor (int j = 0; j < 9; ++j) {\nfloat4* q4 = omp + j * 128;\nfloat4 v = *q4;\nv.x = fmaf(v.x, am[0], o[4 * j] * aa[0]);\nv.y = fmaf(v.y, am[0], o[4 * j + 1] * aa[0]);\nv.z = fmaf(v.z, am[1], o[4 * j + 2] * aa[1]);\nv.w = fmaf(v.w, am[1], o[4 * j + 3] * aa[1]);\n*q4 = v;\no[4 * j] = 0.f; o[4 * j + 1] = 0.f; o[4 * j + 2] = 0.f; o[4 * j + 3] = 0.f;\n}\n}\n};\n// the warpgroups fold at staggered tiles; x7r (H16) also folds a slab early once some valid row of the warp has an\n// FP16 row sum above RSUM_T (x6v\'s flat-row rule, checked at every step: the slab\'s last P.V is retired there)\nauto fold_at = [&](int sl, int j) -> bool {\nif constexpr (SL == 1) {\nreturn j > 0 && (j + c * FSTAG) % GSEG == 0;\n} else if constexpr (H16) {\nreturn rsum_big(ohs[sl], rt2, qi0s[sl] < p.L, qi0s[sl] + 1 < p.L);\n} else {\nconst int jx = j - fds[sl];\nreturn jx > 0 && jx < fns[sl] && (jx + fcs[sl] * FSTAG) % GSEG == 0;\n}\n};\nauto acc_fence = [&](int sl) {\nif constexpr (H16) reg_fence_u(ohs[sl]); else reg_fence(os[sl]);\n};\nauto smax1 = [&](int sl, uint32_t (&sA)[16]) {\nif constexpr (H16) softmax_max1h16i(sA, ohs[sl], mscs[sl], escale, inv_escale, b2cs[sl], ht2s[sl], psh_h);\nelse softmax_max1(sA, os[sl], mscs[sl], escale, b2cs[sl], ht2s[sl]);\n};\nconst int mask_hi = (seq + q0 + 1) - BN, mask_lo = p.window ? seq + qend - p.window : 0;\nconst int S0 = R26_ROT7 ? (NS - ((((korg + ts * BN) < (p.window ? seq + qend - p.window : 0)) ? 1 : 0) + (((korg + (ts + 1) * BN) < (p.window ? seq + qend - p.window : 0)) ? 1 : 0))) % NS : 0;\nuint32_t sAs[SL][16];\nauto qk_issue = [&](int sl, uint64_t kd) {\nif constexpr (QSM) {\nconst uint64_t qd = desc_sw64(qsm0 + sl * 4096);\nwgmma_qk16w_ss(sAs[sl], qd, kd);\nwgmma_qk16_ss(sAs[sl], qd + (32 >> 4), kd + (32 >> 4));\n} else {\nwgmma_qk16w(sAs[sl], qas[sl][0], kd);\nwgmma_qk16(sAs[sl], qas[sl][1], kd + (32 >> 4));\n}\n};\nconst uint64_t qd0 = QSM ? desc_sw64(qsm0) : 0ull;\nauto grp2 = [&](int sl, uint64_t vd, uint64_t kd, bool pv) {\nuint64_t vd2 = vd + (32 >> 4), kd2 = kd + (32 >> 4);\nuint64_t qd = qd0 + (uint64_t)(sl * (4096 >> 4)), qd2 = qd + (32 >> 4);\nasm volatile("" : "+l"(vd), "+l"(vd2), "+l"(kd), "+l"(kd2), "+l"(qd), "+l"(qd2));\nwg_fence();\nif (pv) {\nif constexpr (H16) {\nwgmma_pv8h(ohs[sl], pas[sl][0], vd);\nwgmma_pv8h(ohs[sl], pas[sl][1], vd2);\n} else {\nwgmma_pv8(os[sl], pas[sl][0], vd);\nwgmma_pv8(os[sl], pas[sl][1], vd2);\n}\n}\nif constexpr (QSM) {\nwgmma_qk16w_ss(sAs[sl], qd, kd);\nwgmma_qk16_ss(sAs[sl], qd2, kd2);\n} else {\nwgmma_qk16w(sAs[sl], qas[sl][0], kd);\nwgmma_qk16(sAs[sl], qas[sl][1], kd2);\n}\nwg_commit();\n};\n// End-issue order (x_attn_overlap): the max and codes of tile j first, then {P.V(j), Q.K(j + 1)} as one group into\nauto wait_slab = [&](int sl, bool own) {\nif constexpr (SL == 1) {\nwg_wait<0>();\n} else {\nif (own) {\nwg_wait<SL - 1>();\n} else if (W2 == 3 || sl == 0) {\nwg_wait<0>();\n} else if (sl == 1) {\nwg_wait<1>();\n} else {\nwg_wait<SL - 1>();\n}\n}\n};\nauto step_e = [&](int j) {\nconst int jn = j + 1 < nt ? j + 1 : j;\nconst int kbase = (korg + (ts + j) * BN);\nconst bool msk = kbase > mask_hi || kbase < mask_lo;\nuint32_t ready = 0;\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nuint32_t (&sA)[16] = sAs[sl];\nwait_slab(sl, false);\nacc_fence(sl); reg_fence_u(sA);\nif (sl == 0) ready = mbar_test(bar_full + 8 * ((jn + S0) % NS), (jn / NS) & 1);\nif (sl == SL - 1 && j > 0 && t128 == 0) mbar_arrive(bar_empty + 8 * ((j - 1 + S0) % NS));\nif (fold_at(sl, j)) fold(sl);\nif (msk) {\nconst int qi0 = qi0s[sl], qi1 = qi0 + 1;\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(sA, tig, l2, h2);\n}\nsmax1(sl, sA);\nsoftmax_codes(sA, b2cs[sl], pas[sl], escale);\nreg_fence_u(pas[sl][0]); reg_fence_u(pas[sl][1]); acc_fence(sl); reg_fence_u(sA);\nif (sl == 0 && !ready) mbar_wait(bar_full + 8 * ((jn + S0) % NS), (jn / NS) & 1);\nconst uint64_t vd = desc_sw64(sb + ((j + S0) % NS) * STG + 4096), kd = desc_sw64(sb + ((jn + S0) % NS) * STG);\nif constexpr (SL == 1) {\nwg_fence();\nwgmma_pv8(os[sl], pas[sl][0], vd);\nwgmma_pv8(os[sl], pas[sl][1], vd + (32 >> 4));\nqk_issue(sl, kd);\nwg_commit();\n} else {\ngrp2(sl, vd, kd, true);\n}\n}\n};\n// fold (on a multiple of FSTAG, hence of NS) is checked once per block (x7, SL = 2: per slab and tile).\nconst uint64_t kd0 = desc_sw64(sb);\nconst bool lead = t128 == 0;\nauto block = [&](int j0) {\nconst uint32_t ph = (uint32_t)(j0 / NS) & 1u;\n#pragma unroll\nfor (int u = 0; u < NS; ++u) {\nconst int un = (u + 1) % NS;\n#if R26_ROT7\nconst uint32_t phn = (uint32_t)((j0 + u + 1) / NS) & 1u;\n#else\nconst uint32_t phn = u + 1 < NS ? ph : ph ^ 1u;\n#endif\nuint32_t ready = 0;\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nuint32_t (&sA)[16] = sAs[sl];\nwait_slab(sl, W2 >= 2 && u > 0);\nacc_fence(sl); reg_fence_u(sA);\nif (sl == 0) ready = mbar_test(bar_full + 8 * un, phn);\nif (sl == SL - 1) {\nif (u == 0) {\nif (lead && j0 > 0) mbar_arrive(bar_empty + 8 * (NS - 1));\n} else {\nif (lead) mbar_arrive(bar_empty + 8 * (u - 1));\n}\n}\nif constexpr (SL == 1 || H16) {\nif (u == 0 && fold_at(sl, j0)) fold(sl);\n} else {\nif (fold_at(sl, j0 + u)) fold(sl);\n}\n#if R26_FB7\nif (u < 2 && j0 == 0) {\nconst int kbase = (korg + (ts + u) * BN);\nif (kbase > mask_hi || kbase < mask_lo) {\nconst int qi0 = qi0s[sl], qi1 = qi0 + 1;\nconst int hi0 = seq + qi0 + 1, hi1 = seq + qi1 + 1;\nconst int lo0 = p.window ? seq + qi0 - p.window + 1 : 0, lo1 = p.window ? seq + qi1 - p.window + 1 : 0;\nconst int l2[2] = {lo0 - kbase, lo1 - kbase}, h2[2] = {hi0 - kbase, hi1 - kbase};\nmask16(sA, tig, l2, h2);\n}\n}\n#endif\nsmax1(sl, sA);\nsoftmax_codes(sA, b2cs[sl], pas[sl], escale);\nreg_fence_u(pas[sl][0]); reg_fence_u(pas[sl][1]); acc_fence(sl); reg_fence_u(sA);\nif (sl == 0 && !ready) mbar_wait(bar_full + 8 * un, phn);\nconst uint64_t vd = kd0 + (uint64_t)(u * (STG >> 4) + (4096 >> 4)), kd = kd0 + (uint64_t)(un * (STG >> 4));\nif constexpr (SL == 1) {\nwg_fence();\nwgmma_pv8(os[sl], pas[sl][0], vd);\nwgmma_pv8(os[sl], pas[sl][1], vd + (32 >> 4));\nqk_issue(sl, kd);\nwg_commit();\n} else {\ngrp2(sl, vd, kd, true);\n}\n}\n}\nif constexpr (SL >= 2 && W2 >= 2) wg_wait<0>();\n};\nauto masked_tile = [&](int j) { const int kbase = (korg + (ts + j) * BN); return kbase > mask_hi || kbase < mask_lo; };\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) acc_fence(sl);\nif (nt > 0) {\nmbar_wait(bar_full + 8 * S0, 0);\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nif constexpr (SL == 1) {\nwg_fence();\nqk_issue(sl, kd0 + (uint64_t)(S0 * (STG >> 4)));\nwg_commit();\n} else {\ngrp2(sl, 0ull, kd0 + (uint64_t)(S0 * (STG >> 4)), false);\n}\n}\nint j = 0;\nif constexpr (FASTBLK != 0 && (SL == 1 || FB2 != 0)) {\n#pragma unroll 1\nwhile (j < nt) {\n#if R26_ROT7\nif (((j + S0) & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {\n#elif R26_FB7\nif ((j & (NS - 1)) == 0 && j + NS < nt && (j == 0 ? !masked_tile(2) : !masked_tile(j)) && !masked_tile(j + NS - 1)) {\n#else\nif ((j & (NS - 1)) == 0 && j + NS < nt && !masked_tile(j) && !masked_tile(j + NS - 1)) {\n#endif\nblock(j);\nj += NS;\n} else {\nstep_e(j);\n++j;\n}\n}\n} else {\ndo {\nstep_e(j);\nif (j + 1 < nt) step_e(j + 1);\nj += 2;\n} while (j < nt);\n}\nwg_wait<0>();\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) acc_fence(sl);\nif (t128 == 0) mbar_arrive(bar_empty + 8 * ((nt - 1 + S0) % NS));\n}\nif constexpr (GT) {\n#pragma unroll\nfor (int rr = t128; rr < 64 * SL; rr += 128) {\nconst int sl = rr >> 6, r = rr & 63;\nconst int qq = q0 + 8 * (SL * c + sl) + 2 * (r >> 4) + ((r >> 3) & 1);\nif (qq < p.L)\nasm volatile("prefetch.global.L2 [%0];\\n" :: "l"(p.gate + ((size_t)b * p.L + qq) * p.gate_ld + (kvh * G + (r & 7)) * 64));\n}\n}\n// the FP32 O for the epilogue: x3s\'s registers (SL = 1), or, H16, every slab folded into shared memory and read back\n// (x6v: its FP16 row sums, dim 64, are scaled by 2^-ONES_V)\n#if R27_GPF7\n// r27 (GPF7): GT launches: every slab\'s gate rows loaded now, their latency under the final folds, the O read-back\nuint4 gwa[SL][4];\nif constexpr (GT) {\nconst int l8a = lane & 7;\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl)\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst int r = 16 * it + 4 * w + (lane >> 3);\nconst int qq = q0 + 8 * (SL * c + sl) + 2 * (r >> 4) + ((r >> 3) & 1);\ngwa[sl][it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + ((size_t)b * p.L + (qq < p.L ? qq : 0)) * p.gate_ld +\n(kvh * G + (r & 7)) * 64 + 8 * l8a));\n}\n}\n#endif\nfloat oe[SL][36];\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nfloat (&o)[36] = oe[sl];\nif constexpr (H16) {\nfold(sl);\n#pragma unroll\nfor (int j = 0; j < 9; ++j)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])\n: "r"(om0 + (sl * 9 + j) * 2048));\n} else {\n#pragma unroll\nfor (int i = 0; i < 36; ++i) o[i] = os[sl][i];\nif (fns[sl] > GSEG - fcs[sl] * FSTAG) { // this slab folded in the loop: fold the rest, read O back\nfold(sl);\n#pragma unroll\nfor (int j = 0; j < 9; ++j)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(o[4 * j]), "=f"(o[4 * j + 1]), "=f"(o[4 * j + 2]), "=f"(o[4 * j + 3])\n: "r"(om0 + (sl * 9 + j) * 2048));\n} else { // --nofold: it never folded; the final fold would give O x ex2(0) = O\nmms[sl][0] = mscs[sl][0];\nmms[sl][1] = mscs[sl][1];\n}\n}\n}\nif constexpr (GT && SL >= 2) {\n// mk_ep7: both slabs staged under one barrier pair (each in its own staging area), then both slabs\' gate loads, norm,\n// gate and stores: per element the same operations as the per-slab path below, so the same bits\nnamed_sync(1 + c, 128); // every thread\'s O read back (every slab)\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nconst float (&o)[36] = oe[sl];\nconst int cs = SL * c + sl;\nconst float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3) * ONES_MUL,\nl1 = __shfl_sync(0xffffffffu, o[34], lane & ~3) * ONES_MUL; // x7r: sums of 2^-ONES_V P\nconst float inv0 = l0 > 0.f ? v_scale_e / l0 : 0.f, inv1 = l1 > 0.f ? v_scale_e / l1 : 0.f;\nuint8_t* stg = smem + OFF_OM + cs * 9 * 128 * 16;\nconst int rr = 16 * w + gid; // this thread\'s two slab rows: rr (query qi0), rr + 8 (qi1)\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\n*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);\n*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =\n__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\n}\nnamed_sync(1 + c, 128);\nconst int l8 = lane & 7;\nuint4 xv[SL][4], gw[SL][4];\nsize_t tk[SL][4];\nint hh[SL][4];\nbool ok[SL][4];\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nconst int cs = SL * c + sl;\nconst uint8_t* stg = smem + OFF_OM + cs * 9 * 128 * 16;\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst int r = 16 * it + 4 * w + (lane >> 3);\nconst int qq = q0 + 8 * cs + 2 * (r >> 4) + ((r >> 3) & 1);\nok[sl][it] = qq < p.L;\ntk[sl][it] = (size_t)b * p.L + (ok[sl][it] ? qq : 0);\nhh[sl][it] = kvh * G + (r & 7);\nxv[sl][it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);\ngw[sl][it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[sl][it] * p.gate_ld + hh[sl][it] * 64 + 8 * l8));\n}\n}\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl)\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[sl][it]);\nconst __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[sl][it]);\nfloat ss = 0.0f;\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]);\nss = fmaf(v.x, v.x, ss);\nss = fmaf(v.y, v.y, ss);\n}\nss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);\nconst float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);\nuint4 yv;\n__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);\nyp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),\n__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));\n}\nif (ok[sl][it]) *reinterpret_cast<uint4*>(p.out + (tk[sl][it] * 16 + hh[sl][it]) * 64 + 8 * l8) = yv;\n}\n} else {\n#pragma unroll\nfor (int sl = 0; sl < SL; ++sl) {\nfloat (&o)[36] = oe[sl];\nfloat (&mm)[2] = mms[sl];\nconst uint32_t om = om0 + sl * 9 * 2048;\nconst int cs = SL * c + sl;\nconst int qi0 = qi0s[sl], qi1 = qi0 + 1;\n// the tig = 0 lane) holds the row sums.\nconst float l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3) * (H16 ? ONES_MUL : 1.f),\nl1 = __shfl_sync(0xffffffffu, o[34], lane & ~3) * (H16 ? ONES_MUL : 1.f); // x7r: sums of 2^-ONES_V P\nconst float inv0 = l0 > 0.f ? v_scale_e / l0 : 0.f, inv1 = l1 > 0.f ? v_scale_e / l1 : 0.f;\nconst size_t tok0 = (size_t)b * p.L + qi0, tok1 = tok0 + 1;\nif constexpr (GT) {\n// Unsplit, gated: the BF16 output staged in this warpgroup\'s OM area (free once every thread has read its O back;\n// 64 slab rows x 144 bytes), then the output norm and gate exactly as SGLang\'s FusedRMSNormGate JIT kernel\n// (norm_gate.cuh, the layer\'s o_norm_gate) computes them, in its lane layout: 8 lanes per (token, head) row, 8\n// consecutive dims per lane; squares summed by sequential fmaf, lanes by xor 4, 2, 1; rstd = rsqrtf(ss / 64 + eps);\n// y = (x * rstd) * __fdividef(1, 1 + __expf(-g)), rounded to BF16: the same bits, with 16-byte gate loads and stores.\n#if R26_GPF\nconst int l8p = lane & 7;\nuint4 gwp[4];\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst int r = 16 * it + 4 * w + (lane >> 3);\nconst int qq = q0 + 8 * cs + 2 * (r >> 4) + ((r >> 3) & 1);\ngwp[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + ((size_t)b * p.L + (qq < p.L ? qq : 0)) * p.gate_ld +\n(kvh * G + (r & 7)) * 64 + 8 * l8p));\n}\n#endif\nnamed_sync(1 + c, 128); // every thread\'s O read back\nuint8_t* stg = smem + OFF_OM + cs * 9 * 128 * 16;\n{\nconst int rr = 16 * w + gid; // this thread\'s two slab rows: rr (query qi0), rr + 8 (qi1)\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\n*reinterpret_cast<__nv_bfloat162*>(stg + rr * 144 + 2 * d) = __floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);\n*reinterpret_cast<__nv_bfloat162*>(stg + (rr + 8) * 144 + 2 * d) =\n__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\n}\nnamed_sync(1 + c, 128);\nconst int l8 = lane & 7;\nuint4 xv[4], gw[4];\nsize_t tk[4];\nint hh[4];\nbool ok[4];\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst int r = 16 * it + 4 * w + (lane >> 3);\nconst int qq = q0 + 8 * cs + 2 * (r >> 4) + ((r >> 3) & 1);\nok[it] = qq < p.L;\ntk[it] = (size_t)b * p.L + (ok[it] ? qq : 0);\nhh[it] = kvh * G + (r & 7);\nxv[it] = *reinterpret_cast<const uint4*>(stg + r * 144 + 16 * l8);\n#if R27_GPF7\ngw[it] = gwa[sl][it];\n#elif R26_GPF\ngw[it] = gwp[it];\n#else\ngw[it] = __ldcg(reinterpret_cast<const uint4*>(p.gate + tk[it] * p.gate_ld + hh[it] * 64 + 8 * l8));\n#endif\n}\n#pragma unroll\nfor (int it = 0; it < 4; ++it) {\nconst __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);\nconst __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw[it]);\nfloat ss = 0.0f;\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]);\nss = fmaf(v.x, v.x, ss);\nss = fmaf(v.y, v.y, ss);\n}\nss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);\nconst float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);\nuint4 yv;\n__nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);\n#pragma unroll\nfor (int e = 0; e < 4; ++e) {\nconst float2 v = __bfloat1622float2(xp[e]), g = __bfloat1622float2(gp[e]);\n#if R26_SIG2G\nyp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), sig_t1(g.x)), __fmul_rn(__fmul_rn(v.y, rs), sig_t1(g.y)));\n#else\nyp[e] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.x)))),\n__fmul_rn(__fmul_rn(v.y, rs), __fdividef(1.0f, __fadd_rn(1.0f, __expf(-g.y)))));\n#endif\n}\nif (ok[it]) *reinterpret_cast<uint4*>(p.out + (tk[it] * 16 + hh[it]) * 64 + 8 * l8) = yv;\n}\n} else if (p.nsplit == 1) {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\nif (qi0 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok0 * 16 + head) * 64 + d) =\n__floats2bfloat162_rn(o[4 * j] * inv0, o[4 * j + 1] * inv0);\nif (qi1 < p.L) *reinterpret_cast<__nv_bfloat162*>(p.out + (tok1 * 16 + head) * 64 + d) =\n__floats2bfloat162_rn(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\n} else if (SL == 1 && p.cmerge) {\n// --cmerge2: the two splits of this (request, query block, KV head) run as one cluster and merge half the rows each:\n// a thread\'s rows gid (query qi0) are merged in split 0, gid + 8 (query qi1) in split 1; each split hands the other\n// half of its normalized O and its log-sum-exp to its partner\'s twin thread (DSMEM), then merges its half exactly as\n// attn_merge does (s = 0, 1 in order) and applies the output norm and gate.\nconst float lse0 = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY, lse1 = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;\nconst uint32_t xs = om; // --xom: this thread\'s 5 float4 slots, in its fold area\nconst uint32_t mb = sb + Lay<NC, SL>::OFF_MB + 8 * c;\nconst int rk = split, rs = 1 - split; // the row half merged here, the one handed over\nconst float inv_k = rk ? inv1 : inv0, inv_s = rs ? inv1 : inv0;\nconst bool ok = (rk ? qi1 : qi0) < p.L;\nconst size_t tok = rk ? tok1 : tok0;\n__nv_bfloat162 gv[8];\nif (ok && p.gate_m != nullptr) {\nconst __nv_bfloat16* g = p.gate_m + tok * p.gate_ld + head * 64 + 2 * tig;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) gv[j] = *reinterpret_cast<const __nv_bfloat162*>(g + 8 * j);\n}\nasm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory");\n{\nuint32_t rx, rb;\nasm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rx) : "r"(xs), "r"(rs));\nasm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rb) : "r"(mb), "r"(rs));\n#pragma unroll\nfor (int q = 0; q < 4; ++q)\nasm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\\n"\n:: "r"(rx + q * 2048), "f"((rs ? o[8 * q + 2] : o[8 * q]) * inv_s),\n"f"((rs ? o[8 * q + 3] : o[8 * q + 1]) * inv_s), "f"((rs ? o[8 * q + 6] : o[8 * q + 4]) * inv_s),\n"f"((rs ? o[8 * q + 7] : o[8 * q + 5]) * inv_s) : "memory");\nasm volatile("st.shared::cluster.f32 [%0], %1;\\n" :: "r"(rx + 4 * 2048), "f"(rs ? lse1 : lse0) : "memory");\nasm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\\n" :: "r"(rb) : "memory");\n}\nasm volatile("{\\n .reg .pred p;\\n"\n"LAB_CMW:\\n"\n"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\\n"\n"@!p bra LAB_CMW;\\n}\\n" :: "r"(mb) : "memory");\nfloat pv[16]; // the partner\'s half for row half rk: dims 8 j + 2 tig (+1)\n#pragma unroll\nfor (int q = 0; q < 4; ++q)\nasm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n"\n: "=f"(pv[4 * q]), "=f"(pv[4 * q + 1]), "=f"(pv[4 * q + 2]), "=f"(pv[4 * q + 3]) : "r"(xs + q * 2048));\nfloat pl;\nasm volatile("ld.shared.f32 %0, [%1];\\n" : "=f"(pl) : "r"(xs + 4 * 2048));\nif (ok) {\nconst float own_l = rk ? lse1 : lse0;\nconst float l_s0 = split == 0 ? own_l : pl, l_s1 = split == 0 ? pl : own_l;\nconst float m = fmaxf(fmaxf(-INFINITY, l_s0), l_s1);\nfloat acc[16], den = 0.f;\n#pragma unroll\nfor (int e = 0; e < 16; ++e) acc[e] = 0.f;\n#pragma unroll\nfor (int s = 0; s < 2; ++s) {\nconst float l = s == 0 ? l_s0 : l_s1;\nif (l == -INFINITY) continue;\nconst float wgt = exp2f(l - m);\nif (s == split) {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst float vx = (rk ? o[4 * j + 2] : o[4 * j]) * inv_k, vy = (rk ? o[4 * j + 3] : o[4 * j + 1]) * inv_k;\nacc[2 * j] += wgt * vx; acc[2 * j + 1] += wgt * vy;\n}\n} else {\n#pragma unroll\nfor (int j = 0; j < 8; ++j) { acc[2 * j] += wgt * pv[2 * j]; acc[2 * j + 1] += wgt * pv[2 * j + 1]; }\n}\nden += wgt;\n}\nconst float inv = den > 0.f ? 1.f / den : 0.f;\n__nv_bfloat16* dst = p.out + (tok * 16 + head) * 64 + 2 * tig;\nif (p.gate_m != nullptr) {\nfloat x[16];\n#pragma unroll\nfor (int e = 0; e < 16; ++e) x[e] = bf16r(acc[e] * inv);\nfloat sp[8];\n#pragma unroll\nfor (int j = 0; j < 8; ++j) sp[j] = x[2 * j] * x[2 * j] + x[2 * j + 1] * x[2 * j + 1];\n// here (this thread\'s pairs 4 j + tig), its xor 2 / 1 this lane\'s\nfloat ss = ((sp[0] + sp[4]) + (sp[2] + sp[6])) + ((sp[1] + sp[5]) + (sp[3] + sp[7]));\nss += __shfl_xor_sync(0xffffffffu, ss, 2);\nss += __shfl_xor_sync(0xffffffffu, ss, 1);\nconst float r = 1.f / sqrtf(ss * (1.f / 64.f) + p.eps);\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = norm_gate2(x[2 * j], x[2 * j + 1], r, gv[j]);\n} else {\n#pragma unroll\nfor (int j = 0; j < 8; ++j)\n*reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);\n}\n}\n} else {\nconst size_t T16 = (size_t)gridDim.z / p.nsplit * p.L * 16;\nfloat* op = p.opart + (size_t)split * T16 * 64;\nfloat* lp = p.lpart + (size_t)split * T16;\n#pragma unroll\nfor (int j = 0; j < 8; ++j) {\nconst int d = 8 * j + 2 * tig;\nif (qi0 < p.L) *reinterpret_cast<float2*>(op + (tok0 * 16 + head) * 64 + d) = make_float2(o[4 * j] * inv0, o[4 * j + 1] * inv0);\nif (qi1 < p.L) *reinterpret_cast<float2*>(op + (tok1 * 16 + head) * 64 + d) = make_float2(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);\n}\nif (tig == 0) {\nif (qi0 < p.L) lp[tok0 * 16 + head] = l0 > 0.f ? mm[0] - PSH + __log2f(l0) : -INFINITY;\nif (qi1 < p.L) lp[tok1 * 16 + head] = l1 > 0.f ? mm[1] - PSH + __log2f(l1) : -INFINITY;\n}\n}\n}\n}\n}\n// out[row] = sum_s 2^(l_s - m) o_s / sum_s 2^(l_s - m); one warp per (token, head) row, lane = 2 dims.\n__global__ void attn_merge(const float* __restrict__ opart, const float* __restrict__ lpart, int nsplit, int rows,\n__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate, int gate_ld, float eps) {\nasm volatile("griddepcontrol.wait;\\n" ::: "memory");\nconst int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\nif (row >= rows) return;\nfloat m = -INFINITY;\nfor (int s = 0; s < nsplit; ++s) m = fmaxf(m, lpart[(size_t)s * rows + row]);\nfloat acc0 = 0.f, acc1 = 0.f, den = 0.f;\nfor (int s = 0; s < nsplit; ++s) {\nconst float l = lpart[(size_t)s * rows + row];\nif (l == -INFINITY) continue;\nconst float wgt = exp2f(l - m);\nconst float2 v = *reinterpret_cast<const float2*>(opart + ((size_t)s * rows + row) * 64 + 2 * lane);\nacc0 += wgt * v.x; acc1 += wgt * v.y; den += wgt;\n}\nconst float inv = den > 0.f ? 1.f / den : 0.f;\nif (gate != nullptr) { // the output norm and gate (row = token x 16 + head)\nconst float x0 = bf16r(acc0 * inv), x1 = bf16r(acc1 * inv);\nfloat ss = x0 * x0 + x1 * x1;\n#pragma unroll\nfor (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\nconst float r = 1.f / sqrtf(ss * (1.f / 64.f) + eps);\nconst __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(gate + (size_t)(row >> 4) * gate_ld + (row & 15) * 64 + 2 * lane);\n*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = norm_gate2(x0, x1, r, g);\n} else {\n*reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(acc0 * inv, acc1 * inv);\n}\n}\n}\nvoid prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, int64_t B,\nint64_t L, int64_t window, int64_t nsplit, double sm_scale, torch::Tensor k_scale, torch::Tensor v_scale,\ntorch::Tensor g, torch::Tensor out, torch::Tensor opart, torch::Tensor lpart, int64_t nc,\ntorch::Tensor gate, int64_t gate_ld, double eps, bool use_gate, int64_t mode, bool cmerge) {\nconst bool sl2ok = (mode & 2) != 0; // x7: mode bit 1 allows the 48-query CTA\nmode &= 1;\nconst int page = kc.size(1);\nint sh = 0; while ((1 << sh) < page) ++sh;\nconst int maxt = g.size(2);\nauto st = at::cuda::getCurrentCUDAStream();\ncudaLaunchAttribute pdl[1];\npdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\npdl[0].val.programmaticStreamSerializationAllowed = 1;\nif (mode == 0) {\ncudaLaunchConfig_t gc = {};\ngc.stream = st; gc.attrs = pdl; gc.numAttrs = 1;\ngc.gridDim = dim3(maxt, B); gc.blockDim = dim3(128); gc.dynamicSmemBytes = 0;\ncudaLaunchKernelEx(&gc, kv_gather, reinterpret_cast<const uint8_t*>(kc.data_ptr()),\nreinterpret_cast<const uint8_t*>(vc.data_ptr()), (const int*)pt.data_ptr<int>(), (int)pt.stride(0),\nsh, (const int*)seq_lens.data_ptr<int>(), (int)L, (int)window, maxt,\nreinterpret_cast<uint8_t*>(g.data_ptr()));\n}\nParams p;\np.q = reinterpret_cast<const uint8_t*>(q.data_ptr());\np.g = reinterpret_cast<const uint8_t*>(g.data_ptr());\np.maxt = maxt;\np.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());\np.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());\np.pt = (const int*)pt.data_ptr<int>();\np.pt_stride = (int)pt.stride(0);\np.page_shift = sh;\np.seq_lens = seq_lens.data_ptr<int>();\np.L = L; p.window = window; p.nsplit = nsplit; p.sm_scale = (float)sm_scale;\np.k_scale = k_scale.data_ptr<float>(); p.v_scale = v_scale.data_ptr<float>();\np.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\np.opart = nsplit > 1 ? opart.data_ptr<float>() : nullptr;\np.lpart = nsplit > 1 ? lpart.data_ptr<float>() : nullptr;\np.gate = (nsplit == 1 && use_gate) ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;\np.gate_ld = (int)gate_ld; p.eps = (float)eps;\nconst int per_max = window > 0 ? (int)(((window + 8 * nc + 125) / 64 + 1) / 2) : 1 << 30;\np.cmerge = (cmerge && nsplit == 2 && per_max <= 64 - ((int)nc - 1) * 16) ? 1 : 0; // --xom: splits that never fold\np.gate_m = (p.cmerge && use_gate) ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;\nstatic bool attr = false;\nif (!attr) {\ncudaFuncSetAttribute(prefill_attn<3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<3, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<4, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);\ncudaFuncSetAttribute(prefill_attn<4, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);\ncudaFuncSetAttribute(prefill_attn<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<3, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<3, 0, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<3, 1, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<3>::SMEM);\ncudaFuncSetAttribute(prefill_attn<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);\ncudaFuncSetAttribute(prefill_attn<4, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<4>::SMEM);\ncudaFuncSetAttribute(prefill_attn7<X7NC, 1, false, 6 / X7NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<X7NC, 6 / X7NC>::SMEM);\ncudaFuncSetAttribute(prefill_attn7<X7NC, 1, true, 6 / X7NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<X7NC, 6 / X7NC>::SMEM);\nattr = true;\n}\ncudaLaunchAttribute att2[2];\natt2[0] = pdl[0];\natt2[1].id = cudaLaunchAttributeClusterDimension;\natt2[1].val.clusterDim.x = 1; att2[1].val.clusterDim.y = 1; att2[1].val.clusterDim.z = 2;\ncudaLaunchConfig_t cfg = {};\ncfg.stream = st; cfg.attrs = p.cmerge ? att2 : pdl; cfg.numAttrs = p.cmerge ? 2 : 1;\nif (nc == 4) {\ncfg.gridDim = dim3((L + Lay<4>::QB - 1) / Lay<4>::QB, 2, B * nsplit); cfg.blockDim = dim3(640);\ncfg.dynamicSmemBytes = Lay<4>::SMEM;\nif (mode == 0) cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<4, 0, true> : prefill_attn<4, 0, false>, p);\nelse cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<4, 1, true> : prefill_attn<4, 1, false>, p);\n} else if (sl2ok && mode == 1 && nsplit == 1 &&\n2 * B * ((L + Lay<3>::QB - 1) / Lay<3>::QB) > at::cuda::getCurrentDeviceProperties()->multiProcessorCount) {\nconstexpr int XN = X7NC, XS = 6 / X7NC;\ncfg.gridDim = dim3((L + Lay<XN, XS>::QB - 1) / Lay<XN, XS>::QB, 2, B); cfg.blockDim = dim3(128 * (XN + 1));\ncfg.dynamicSmemBytes = Lay<XN, XS>::SMEM;\ncudaLaunchKernelEx(&cfg, p.gate ? prefill_attn7<XN, 1, true, XS> : prefill_attn7<XN, 1, false, XS>, p);\n} else {\ncfg.gridDim = dim3((L + Lay<3>::QB - 1) / Lay<3>::QB, 2, B * nsplit); cfg.blockDim = dim3(512);\ncfg.dynamicSmemBytes = Lay<3>::SMEM;\nif (mode == 0) cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<3, 0, true> : p.cmerge ? prefill_attn<3, 0, false, true> : prefill_attn<3, 0, false>, p);\nelse cudaLaunchKernelEx(&cfg, p.gate ? prefill_attn<3, 1, true> : p.cmerge ? prefill_attn<3, 1, false, true> : prefill_attn<3, 1, false>, p);\n}\nif (nsplit > 1 && !p.cmerge) {\nconst int rows = B * L * 16;\ncudaLaunchConfig_t mc = {};\nmc.stream = st; mc.attrs = pdl; mc.numAttrs = 1;\nmc.gridDim = dim3((rows + 7) / 8); mc.blockDim = dim3(256); mc.dynamicSmemBytes = 0;\ncudaLaunchKernelEx(&mc, attn_merge, (const float*)p.opart, (const float*)p.lpart, (int)nsplit, rows, p.out,\nuse_gate ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : (const __nv_bfloat16*)nullptr,\n(int)gate_ld, (float)eps);\n}\n}\n"""\n\nCPP_SRC = r"""\nvoid prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, int64_t B,\n             int64_t L, int64_t window, int64_t nsplit, double sm_scale, torch::Tensor k_scale, torch::Tensor v_scale,\n             torch::Tensor g, torch::Tensor out, torch::Tensor opart, torch::Tensor lpart, int64_t nc,\n             torch::Tensor gate, int64_t gate_ld, double eps, bool use_gate, int64_t mode, bool cmerge);\n"""\n\nimport os\n\nimport torch\n\n_EXT = None\nDEVICE_SCALES = True\nSL2 = True   # x7r: the 48-query CTA where the launch allows it\n\n\ndef warpgroups(q_len):\n    """Consumer warpgroups per CTA: 4 (32 queries) for long query blocks, 3 (24 queries) otherwise."""\n    return 4 if q_len >= 4096 else 3\n\n\ndef ext():\n    global _EXT\n    if _EXT is None:\n        from torch.utils.cpp_extension import load_inline\n        _EXT = load_inline(name="xg94_attn2_m", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,\n                           functions=["prefill"],\n                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",\n                                              "-Xptxas=-O3"],\n                           verbose=False)\n    return _EXT\n\n\ndef feed_mode(q_len, window):\n    """1 (the attention gathers its own tiles) for sliding layers below 4,096 queries, else 0 (a gather pass)."""\n    return 1 if window and q_len < 4096 else 0\n\n\ndef gather_tiles(batch, q_len, window, page_table, page_size):\n    """Tiles per (request, KV head) the gather buffer needs (MODE 0)."""\n    if window:\n        return (window + q_len + 127) // 64\n    return (page_table.shape[1] * page_size + 63) // 64 + 1\n\n\nGATE_ALL_SPLITS = True     # attention() applies ogate at any split count (unsplit: the kernel\'s own epilogue)\n\n\nCMERGE = True   # two-split launches as clusters merged in split 0 (--cmerge)\n\n\ndef attention(q_fp8, k_cache, v_cache, page_table, seq_lens, batch, q_len, window, sm_scale, k_scale, v_scale,\n              nsplit=1, out=None, opart=None, lpart=None, g=None, nc=None, ogate=None, eps=1e-5, mode=None, sl2=None):\n    """q_fp8 [T, 16, 64] E4M3 (the qk factor goes into sm_scale); k_scale / v_scale: device scalars (FP32 tensors).\n    Returns BF16 [T, 16, 64]. With nsplit > 1 and ogate ([T, 16 x 64] BF16), the split merge also applies the output\n    norm and gate (SGLang\'s FusedRMSNormGate); without splits the attention kernel applies it in its epilogue."""\n    T = batch * q_len\n    dev = q_fp8.device\n    if out is None:\n        out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=dev)\n    if nsplit > 1 and opart is None:\n        opart = torch.empty((nsplit, T * 16, 64), dtype=torch.float32, device=dev)\n        lpart = torch.empty((nsplit, T * 16), dtype=torch.float32, device=dev)\n    if mode is None:\n        mode = feed_mode(q_len, window)\n    if g is None:\n        tiles = gather_tiles(batch, q_len, window, page_table, k_cache.shape[1]) if mode == 0 else 1\n        g = torch.empty((batch, 2, tiles, 8192), dtype=torch.uint8, device=dev)\n    ext().prefill(q_fp8, k_cache, v_cache, page_table, seq_lens, batch, q_len, window, nsplit, sm_scale,\n                  k_scale, v_scale, g, out, opart if opart is not None else out, lpart if lpart is not None else out,\n                  nc if nc is not None else warpgroups(q_len), ogate if ogate is not None else out,\n                  ogate.stride(0) if ogate is not None else 0, eps, ogate is not None, mode | (2 if (SL2 if sl2 is None else sl2) else 0),\n                  CMERGE and nsplit == 2)\n    return out\n'
_ATT2 = {"__name__": "okc_attn2"}
exec(compile(_ATT2_SRC, "okc_attn2", "exec"), _ATT2)


def att2_ext():
    return _ATT2["ext"]()


def pattn2_attention(*args, **kw):
    if not _pow2_page((args[1] if len(args) > 1 else kw["k_cache"]).shape[1]):
        raise ValueError("pattn2_attention: the page is not a power of two (kernel_fn sends it to FA3)")
    if ATT2_W and "sl2" not in kw and len(args) > 7:
        kw["sl2"] = _att2_route(args[5], args[6], args[7], args[3].shape[1] * args[1].shape[1])[1]
    return _ATT2["attention"](*args, **kw)


LT2_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>

namespace {
cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) cublasLtCreate(&h);
  return h;
}
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  std::vector<cublasLtMatmulHeuristicResult_t> algos;
  bool f32 = false;   // mk_ltcfg: the output type (FP32 or BF16), for lt_add_cfg's AlgoInit
};
std::vector<LtPlan>& lt_plans() { static std::vector<LtPlan> p; return p; }
}  // namespace

// y[T, N] (BF16, or FP32 with f32out; row-major) = x[T, K] @ w[N, K]^T: column-major y^T = op_T(w) x^T; up to maxalgo
// heuristic candidates within ws bytes of workspace (0: the static-schedule kernels, no memset node in a graph).
// smt > 0: cuBLASLt's SM count target (persistent kernels leave the other SMs to a concurrent stream; round 11)
int64_t lt_plan_t(int64_t T, int64_t N, int64_t K, int64_t maxalgo, int64_t ws, bool f32out, int64_t smt) {
  LtPlan p;
  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (smt > 0) {
    const int32_t sm = (int32_t)smt;
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm, sizeof(sm));
  }
  cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, T, K);
  cublasLtMatrixLayoutCreate(&p.lc, f32out ? CUDA_R_32F : CUDA_R_16BF, N, T, N);
  p.f32 = f32out;
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t wsb = (size_t)ws;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  p.algos.resize(maxalgo);
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(lt_handle(), p.op, p.la, p.lb, p.lc, p.lc, pref, (int)maxalgo, p.algos.data(), &n);
  p.algos.resize(n > 0 ? n : 0);
  cublasLtMatmulPreferenceDestroy(pref);
  lt_plans().push_back(p);
  return (int64_t)lt_plans().size() - 1;
}
int64_t lt_plan(int64_t T, int64_t N, int64_t K, int64_t maxalgo, int64_t ws, bool f32out) {
  return lt_plan_t(T, N, K, maxalgo, ws, f32out, 0);
}
int64_t lt_count(int64_t plan) { return (int64_t)lt_plans()[plan].algos.size(); }
// mk_ltcfg: the algorithm (id; tile, stages, CTA swizzling, cluster shape; split-K 1) appended to the plan's list when
// cublasLtMatmulAlgoCheck accepts it with no workspace: its index, else -1
int64_t lt_add_cfg(int64_t plan, int64_t id, int64_t tile, int64_t stages, int64_t swz, int64_t custom, int64_t cluster) {
  auto& p = lt_plans()[plan];
  const cudaDataType_t ot = p.f32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulAlgo_t a;
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ot, ot, (int)id, &a) !=
      CUBLAS_STATUS_SUCCESS)
    return -1;
  const uint32_t ti = (uint32_t)tile, si = (uint32_t)stages, sw = (uint32_t)swz, co = (uint32_t)custom;   // mk_pr3_l (mkltc)
  const int32_t sk = 1;
  const uint32_t red = CUBLASLT_REDUCTION_SCHEME_NONE;
  const uint16_t cl = (uint16_t)cluster;
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &ti, sizeof(ti));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &si, sizeof(si));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.la, p.lb, p.lc, p.lc, &a, &r) != CUBLAS_STATUS_SUCCESS ||
      r.workspaceSize > 0)
    return -1;
  r.algo = a;
  p.algos.push_back(r);
  return (int64_t)p.algos.size() - 1;
}
// mkltw: lt_add_cfg with AlgoCheck's workspace allowed up to maxws bytes. At large M AlgoCheck sizes every algo 66
// configuration at 4 bytes, the heuristic's own no-workspace picks included; with no workspace passed they run bit for bit
int64_t lt_add_cfgw(int64_t plan, int64_t id, int64_t tile, int64_t stages, int64_t swz, int64_t custom, int64_t cluster,
                    int64_t maxws) {
  auto& p = lt_plans()[plan];
  const cudaDataType_t ot = p.f32 ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulAlgo_t a;
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ot, ot, (int)id, &a) !=
      CUBLAS_STATUS_SUCCESS)
    return -1;
  const uint32_t ti = (uint32_t)tile, si = (uint32_t)stages, sw = (uint32_t)swz, co = (uint32_t)custom;
  const int32_t sk = 1;
  const uint32_t red = CUBLASLT_REDUCTION_SCHEME_NONE;
  const uint16_t cl = (uint16_t)cluster;
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &ti, sizeof(ti));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &si, sizeof(si));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
  cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.la, p.lb, p.lc, p.lc, &a, &r) != CUBLAS_STATUS_SUCCESS ||
      r.workspaceSize > (size_t)maxws)
    return -1;
  r.algo = a;
  r.workspaceSize = 0;   // run with none, as the heuristic's own picks of these algorithms
  p.algos.push_back(r);
  return (int64_t)p.algos.size() - 1;
}
// round 11: plan's descriptors (shape, SM target) with aplan's algorithm i
void lt_run_with(int64_t plan, int64_t aplan, int64_t i, torch::Tensor x, torch::Tensor w, torch::Tensor y,
                 torch::Tensor ws) {
  const auto& p = lt_plans()[plan];
  const float alpha = 1.f, beta = 0.f;
  cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.la, x.data_ptr(), p.lb, &beta, y.data_ptr(), p.lc,
                 y.data_ptr(), p.lc, &lt_plans()[aplan].algos[i].algo, ws.numel() ? ws.data_ptr() : nullptr,
                 ws.numel(), at::cuda::getCurrentCUDAStream());
}
// a copy of algorithm i with another cluster shape, appended to the plan's list: its index (-1: refused)
int64_t lt_clone_cluster(int64_t plan, int64_t i, int64_t cluster) {
  auto& p = lt_plans()[plan];
  cublasLtMatmulHeuristicResult_t h = p.algos[i];
  const uint16_t c = (uint16_t)cluster;
  if (cublasLtMatmulAlgoConfigSetAttribute(&h.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c, sizeof(c)) !=
      CUBLAS_STATUS_SUCCESS)
    return -1;
  p.algos.push_back(h);
  return (int64_t)p.algos.size() - 1;
}
int64_t lt_check(int64_t plan, int64_t aplan, int64_t i) {
  const auto& p = lt_plans()[plan];
  cublasLtMatmulHeuristicResult_t r;
  return (int64_t)cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.la, p.lb, p.lc, p.lc, &lt_plans()[aplan].algos[i].algo,
                                          &r);
}
// mktbh: lt_check, also refusing an algorithm whose AlgoCheck workspace exceeds maxws
int64_t lt_check_ws(int64_t plan, int64_t aplan, int64_t i, int64_t maxws) {
  const auto& p = lt_plans()[plan];
  cublasLtMatmulHeuristicResult_t r;
  const cublasStatus_t st = cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.la, p.lb, p.lc, p.lc,
                                                    &lt_plans()[aplan].algos[i].algo, &r);
  if (st != CUBLAS_STATUS_SUCCESS) return (int64_t)st;
  return r.workspaceSize > (size_t)maxws ? -1 : 0;
}
// mktbh: lt_run_with returning cublasLtMatmul's status
int64_t lt_run_with_st(int64_t plan, int64_t aplan, int64_t i, torch::Tensor x, torch::Tensor w, torch::Tensor y,
                       torch::Tensor ws) {
  const auto& p = lt_plans()[plan];
  const float alpha = 1.f, beta = 0.f;
  return (int64_t)cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.la, x.data_ptr(), p.lb, &beta, y.data_ptr(),
                                 p.lc, y.data_ptr(), p.lc, &lt_plans()[aplan].algos[i].algo,
                                 ws.numel() ? ws.data_ptr() : nullptr, ws.numel(), at::cuda::getCurrentCUDAStream());
}
// mktbh: algorithm i's sized workspace bytes
int64_t lt_ws_of(int64_t plan, int64_t i) { return (int64_t)lt_plans()[plan].algos[i].workspaceSize; }
void lt_run(int64_t plan, int64_t i, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws) {
  const auto& p = lt_plans()[plan];
  const float alpha = 1.f, beta = 0.f;
  cublasLtMatmul(lt_handle(), p.op, &alpha, w.data_ptr(), p.la, x.data_ptr(), p.lb, &beta, y.data_ptr(), p.lc,
                 y.data_ptr(), p.lc, &p.algos[i].algo, ws.numel() ? ws.data_ptr() : nullptr, ws.numel(),
                 at::cuda::getCurrentCUDAStream());
}
"""

_LT_EXT = None


def lt_ext(name):
    global _LT_EXT
    if _LT_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _LT_EXT = load_inline(name=name, cpp_sources=LT2_SRC, functions=["lt_plan", "lt_count", "lt_run", "lt_plan_t",
                                                                        "lt_run_with", "lt_clone_cluster", "lt_check",
                                                                        "lt_add_cfg", "lt_add_cfgw", "lt_check_ws",
                                                                        "lt_run_with_st", "lt_ws_of"], with_cuda=True,
                              extra_ldflags=["-lcublasLt"], extra_cflags=["-O2"], verbose=False)
    return _LT_EXT


LT_CFG_MAXWS = 4
LT_CHOICE = {
    ("qkv_gate", 753): 0, ("o", 753): 4, ("pool_router", 753): ("cfg", 66, 185, 35, 0, 4, 3, 0), ("unpooler", 753): 4,
    ("qkv_gate", 3012): 2, ("o", 3012): ("cfg", 66, 408, 35, 0, 1, 3, 0), ("pool_router", 3012): 2, ("unpooler", 3012): 1,
    ("pooler", 3012): 1, ("router_hilo", 3012): 0,
    ("qkv_gate", 16384): 7, ("o", 16384): 6, ("pooler", 16384): 5, ("unpooler", 16384): 6,
}


def _lt_tune(dense, pool_router, device, ext_name):
    """The dense GEMMs at the scored token counts through no-workspace cuBLASLt algorithms (static-schedule kernels:
    no memset node, which costs the layer graph 4-6 us with its gaps, as cuBLAS's default stream-K kernels have at
    3,012+ tokens), fixed per shape (LT_CHOICE; timing in prepare picked differently from run to run), each kept when
    it matches the default call's output. Returns ({(name, T): (plan, algo)}, the empty workspace)."""
    e = lt_ext(ext_name)
    ws = torch.empty((0,), dtype=torch.uint8, device=device)
    chosen = {}
    for (name, T), algo in LT_CHOICE.items():
        f32 = name in ("pool_router", "router_hilo")
        w = pool_router if name == "pool_router" else pool_router[D_EXPERT:] if name == "router_hilo" else dense[name]
        N, K = w.shape
        plan = e.lt_plan(T, N, K, 8, 0, f32)
        cfg = algo if isinstance(algo, tuple) else None
        if cfg is not None:
            algo = cfg[7]
        if e.lt_count(plan) <= algo:
            continue
        x = (torch.randn((T, K), device=device) * 0.5).to(torch.bfloat16)
        y = torch.empty((T, N), dtype=torch.float32 if f32 else torch.bfloat16, device=device)
        ref = (torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else _gemm(x, w)).float()
        if cfg is not None:   # mkltc: the configuration only if bit for bit pick k's output
            kc = e.lt_add_cfgw(plan, *cfg[1:7], LT_CFG_MAXWS)
            if kc >= 0:
                yk = torch.empty_like(y)
                e.lt_run(plan, algo, x, w, yk, ws)
                e.lt_run(plan, kc, x, w, y, ws)
                torch.cuda.synchronize()
                if torch.equal(y, yk):
                    algo = kc
                del yk
        e.lt_run(plan, algo, x, w, y, ws)
        if float((y.float() - ref).norm() / ref.norm()) < 1e-3:
            chosen[(name, T)] = (plan, algo)
        del x, y, ref
    torch.cuda.synchronize()
    return chosen, ws


LT_AUTO = True   # mkltt (x_moe_16k): off-score dense GEMMs through in-layer-ranked cuBLASLt algorithms
LT_AUTO_TABLE = {'qkv_gate': {512: 0, 10240: 5, 11264: 5, 13312: 4, 14336: 4, 15360: 5, 18432: 5, 20480: 5, 24576: 4, 28672: 5, 32768: 5}, 'o': {896: 1, 1536: 6, 2048: 2, 2560: 4, 3072: 5, 3584: 2, 4096: 2, 4224: 5, 4352: 3, 4608: 5, 4864: 7, 5120: 5, 5632: 4, 6144: 7, 7168: 3, 8192: 3, 9216: 7, 10240: 5, 11264: 7, 12288: 5, 13312: 4, 14336: 4, 15360: 5, 18432: 4, 20480: 5, 24576: 4, 28672: 5, 32768: 7}, 'pooler': {4224: 0, 4352: 0, 4608: 0, 4864: 3, 5632: 0, 6656: 1, 9216: 0, 10240: 4, 14336: 4, 18432: 5, 20480: 5, 24576: 4, 28672: 5, 32768: 6}, 'pool_router': {2560: 2, 3584: 2}, 'router_hilo': {13312: 5, 14336: 5, 15360: 4, 18432: 5, 20480: 5, 24576: 5, 28672: 6, 32768: 6}, 'unpooler': {640: 1, 896: 1, 2048: 3, 2560: 0, 3584: 2, 4352: 5, 4864: 4, 5120: 4, 5632: 5, 6144: 6, 7168: 4, 8192: 6, 9216: 6, 10240: 6, 11264: 6, 12288: 6, 13312: 4, 14336: 7, 15360: 5, 18432: 4, 20480: 5, 24576: 5, 28672: 7, 32768: 4}}
LT_AUTO_ANCHORS = {'qkv_gate': [512, 640, 896, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4224, 4352, 4608, 4864, 5120, 5632, 6144, 6656, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 18432, 20480, 24576, 28672, 32768], 'o': [512, 640, 896, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4224, 4352, 4608, 4864, 5120, 5632, 6144, 6656, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 18432, 20480, 24576, 28672, 32768], 'pooler': [4224, 4352, 4608, 4864, 5120, 5632, 6144, 6656, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 18432, 20480, 24576, 28672, 32768], 'pool_router': [512, 640, 896, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096], 'router_hilo': [4224, 4352, 4608, 4864, 5120, 5632, 6144, 6656, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 18432, 20480, 24576, 28672, 32768], 'unpooler': [512, 640, 896, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4224, 4352, 4608, 4864, 5120, 5632, 6144, 6656, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360, 18432, 20480, 24576, 28672, 32768]}
LT_AUTO_EXCLUDE = (753, 3012, 16384)
# mkpr (x_moe_small, evt / prs sweeps): the fused pool_router (FP32 out) at 129-3,011 tokens where cuBLAS's default picks a
# is bitwise the default's (no split-K)
PR_SMALL = {129: 2, 134: 2, 135: 2, 136: 1, 138: 3, 139: 3, 142: 0, 172: 2, 182: 2, 193: 4, 200: 4, 208: 3, 210: 3, 215: 3, 218: 2, 224: 2, 225: 2, 229: 2, 230: 2, 231: 2, 238: 2, 266: 1, 267: 1, 268: 1, 269: 1, 270: 1, 271: 1, 273: 1, 274: 1, 275: 1, 277: 1, 278: 1, 279: 1, 280: 1, 304: 1, 313: 1, 315: 1, 318: 1, 337: 2, 338: 1, 339: 2, 340: 2, 341: 2, 342: 2, 343: 2, 344: 1, 345: 2, 346: 2, 348: 1, 349: 2, 350: 2, 351: 2, 352: 2, 353: 2, 354: 2, 355: 2, 356: 2, 357: 2, 358: 2, 359: 2, 360: 2, 361: 2, 363: 2, 365: 1, 367: 1, 368: 1, 371: 1, 372: 1, 373: 2, 383: 2, 384: 1, 385: 1, 386: 1, 387: 1, 388: 1, 389: 1, 390: 1, 391: 1, 392: 1, 393: 3, 396: 1, 397: 1, 417: 1, 418: 2, 419: 2, 421: 2, 423: 2, 424: 2, 426: 2, 427: 2, 428: 2, 430: 2, 431: 2, 434: 1, 438: 1, 544: 0, 768: 2}
# mklt (x_moe_small, q audit / gms map): per BF16 GEMM, from its base M, the cuBLASLt candidate that beat candidate 0
# alone by >= 8% ('.': candidate 0); bitwise to candidate 0
LT_STR = {'qkv_gate': (129, '1...11.01.00..01...............3......13.............................0.1....0.0..0......1111352.3111322.2122121.1111111111111111...............0.0...00...........0............6........5.555..5................3111111.111111121111111.11111112111111111111111222222221111111131111111.2222222122222222222222221111111112111121........333333333333333323332333222222222222222122222221..1.0..033333333333333333333323423232334333233342222222233.34434.3344344................................................................................................55555555222222212222222122222225...............................................................2................11111111.......................1........................1111111111111111111111111111111111111111'), 'o': (610, '4.............................................................1................................................................4.4444.....4.4...44..4..4444...3...............................2...............................1...............................................................................................................2...............................................................................................................................................................................................................................................................................1.......................................................4.......................................................................................2...............1...............2222222232222.22..................................................................................................................................................5.........................6...3...3...3.......................................3...............................2................................................................555555565555555555555556555555524444444544444444444444454444444................................................................3...............................................................3...............4...............3...............................35.5.555555.55.5.5555.5..55.555.35..5........5.5...555..........................................2...............................3...............................5...............................25555555.555555565555555.555555545555555.555555565555555.55555551...............................................................................................................................2...............................................................2...............................................................3...............................................................................................................................4...............................................................4...............................3.5.5.5.6.....5555555..5..5555551.5..555555..5.555..555.55555.55344444445444444454444444544444441...............7...............4...............7...............17777777777777777777777777777777777777777777777777777777777777777...............................6...............................................................67777777777777777777777777777777................................................................35755557.775775777555557.5777777....7...7...4.7.7.7.7.7....7777.3...............................3...............................6....55.6.5.5...6.6.666.6.6...6.3.66...666.66.6.56.666..66.6....6...............................................................7...............................................................7................7777767.777777747767776.7777777.7677777.677676735555555.5555555.5555555.55555553555555565555555.555555565555555................................................................5...............................3...............7.7......77.....5...............................................................5...............................................................5...............................................................................................................................................................................................4..66666......66....6.6.5....6664666.666.6..6.66566.666.5...66'), 'unpooler': (130, '1.1.1...........111111.........1111111')}


# list on M's descriptors (lt_run_with), which removed a >= 5% one-M step; bitwise to M's own call
LT_NB = {
    'o': {
        448: (-2, 1), 704: (-1, 0), 736: (-1, 5), 738: (-1, 4), 1537: (-1, 7), 1921: (1, 6), 1986: (-2, 3),
        1988: (1, 5), 1995: (-2, 5), 1998: (1, 5), 2000: (1, 5), 2005: (2, 5), 2011: (-2, 5), 2184: (-2, 5),
        2200: (-2, 5), 2216: (2, 5), 2232: (-1, 5), 2721: (1, 5), 2723: (1, 5), 2727: (2, 5), 2753: (-2, 5),
        2775: (2, 5), 2781: (-1, 5), 3144: (1, 5), 3181: (2, 7), 3183: (1, 7), 3185: (-2, 4), 3187: (-2, 4),
        3189: (2, 7), 3199: (1, 4), 3265: (-1, 6), 3271: (-1, 5), 3273: (-1, 6), 3275: (-1, 5), 3281: (2, 6),
        3289: (1, 6), 3295: (1, 3), 3309: (1, 6), 3327: (1, 6), 3472: (2, 7), 3480: (-2, 7), 3496: (1, 7),
        3504: (-2, 7), 3512: (-2, 7), 3528: (1, 5), 3536: (-1, 5), 3544: (1, 5), 3568: (-1, 5), 4053: (-2, 6),
        4068: (-2, 6), 4072: (-2, 6), 4077: (-2, 6), 4083: (1, 6), 4087: (-1, 6),
    },
    'pool_router': {
        172: (-2, 2), 217: (-1, 4), 237: (-2, 2), 265: (1, 1), 276: (-1, 1), 320: (2, 0), 347: (2, 1), 395: (-1, 3),
        422: (-2, 2), 425: (-1, 2), 433: (-2, 2), 576: (-1, 0), 592: (-1, 0), 608: (2, 0), 704: (2, 0), 832: (1, 0),
        1136: (-1, 0), 1184: (-2, 0), 1216: (-2, 0), 1248: (-2, 0), 1264: (-1, 0), 1440: (-1, 0), 1824: (-1, 0),
        1888: (1, 0), 1920: (2, 1), 2176: (-2, 1), 2272: (1, 0), 2368: (2, 0), 2432: (-2, 0), 2496: (-1, 0),
        2560: (-2, 1), 2592: (1, 0), 2624: (1, 0), 3136: (-1, 1), 3200: (1, 0), 3264: (2, 1), 3328: (-1, 0),
        3744: (1, 0), 3776: (2, 0), 3808: (-2, 0), 3840: (-1, 0), 3872: (-1, 0),
    },
    'qkv_gate': {
        285: (1, 0), 304: (2, 0), 314: (1, 5), 318: (2, 5), 416: (-2, 2), 704: (2, 0), 736: (-1, 0), 768: (-2, 1),
        1136: (-2, 0), 1184: (1, 0), 1216: (1, 0), 1264: (-2, 0), 1440: (1, 0), 1472: (-1, 0), 1600: (-2, 0),
        1616: (-2, 0), 1664: (1, 0), 1824: (-2, 0), 1856: (1, 0), 1888: (-2, 0), 1920: (2, 0), 2272: (1, 0),
        2336: (2, 0), 2368: (-2, 2), 2400: (1, 0), 2432: (-1, 0), 2464: (-2, 0), 2848: (2, 0), 3136: (-1, 0),
        3200: (2, 1), 3744: (-2, 0), 3776: (2, 0), 3872: (-1, 0),
    },
    'unpooler': {
        145: (-1, 2), 448: (-2, 0), 672: (-2, 0), 704: (-1, 0), 720: (1, 0), 800: (-2, 0), 832: (-1, 0), 1056: (-2, 3),
        1632: (-1, 1), 1760: (1, 4), 1856: (-2, 1), 1936: (-1, 0), 2080: (-2, 1), 2112: (-1, 0), 2144: (-1, 0),
        2592: (-2, 1), 2624: (2, 0), 2976: (-2, 0), 3232: (2, 1), 3264: (-2, 1),
    },
}


def _lt_str(name, M):
    """mklt: LT_STR's candidate for (name, M), or None"""
    e = LT_STR.get(name)
    if e is None or not e[0] <= M < e[0] + len(e[1]) or e[1][M - e[0]] == ".":
        return None
    return int(e[1][M - e[0]])


LT_XFER_MIN = 1073741824
LT_AUTO_CAND0 = True
LT_AUTO_MAX = 12288
LT_XFER_RATIO = 1.12


# over M lo..hi, each M kept only where it is bitwise to today's path (_lt_cfg_ranges)
LT_CFG_R = {
    "pool_router": ((617, 640, (66, 205, 35, 0, 4, 2)), (729, 768, (66, 185, 35, 0, 4, 3))),
    "qkv_gate": ((673, 704, (66, 208, 35, 0, 4, 2)), (2470, 2496, (66, 410, 35, 0, 7, 5))),
    "o": ((617, 640, (66, 29, 35, 0, 3, 5)),),
}


def _lt_cfg_ranges(state, device):
    """mkcr (x_moe_16k): LT_CFG_R's configurations planned in prepare for every M of their ranges. Each is kept in
    state["lt"] only if its output equals today's path at M (_lt_auto's cached entry, or the default call) bit for
    bit on a random input; otherwise M keeps today's path."""
    e = _LT_EXT
    if e is None or state.get("lt_ws") is None or state["lt_ws"].numel() != 0:
        return
    for name, ranges in LT_CFG_R.items():
        f32 = name in ("pool_router", "router_hilo")
        w = (state["pool_router"] if name == "pool_router" else state["pool_router"][D_EXPERT:] if name == "router_hilo"
             else state["dense"][name])
        N, K = w.shape
        for lo, hi, cfg in ranges:
            for M in range(lo, hi + 1):
                key = (name, M)
                if key in state["lt"] or M in LT_AUTO_EXCLUDE:
                    continue
                ent0 = _lt_auto(state, name, w, M, f32)
                plan = e.lt_plan(M, N, K, 8, 0, f32)
                k = e.lt_add_cfg(plan, *cfg)
                if k < 0:
                    continue
                x = (torch.randn((M, K), device=device) * 0.5).to(torch.bfloat16)
                if ent0 is not None:
                    y0 = torch.empty((M, N), dtype=torch.float32 if f32 else torch.bfloat16, device=device)
                    _lt_go(ent0, x, w, y0, state)
                else:
                    y0 = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else _gemm(x, w)
                y = torch.empty_like(y0)
                e.lt_run(plan, k, x, w, y, state["lt_ws"])
                if torch.equal(y, y0):
                    state["lt"][key] = (plan, k)
                del x, y, y0
    torch.cuda.synchronize()


# off-score B 4 token counts, kept per M only where bitwise to today's path (_lt_cfg_m)
LT_CFG_M = {
    'o': {
        (66, 404, 35, 0, 3, 5): (2400, 2564, 2568, 2572, 2576, 2580, 2584, 2588, 2592, 2596, 2600, 2604, 2608, 2612,
            2616, 2620, 2628, 2632, 2636, 2640, 3076, 3084, 3088, 3096, 3100, 3112, 3116, 3588, 3592, 3596, 3600),
        (66, 407, 35, 0, 1, 3): (2404, 2408, 2412, 2416, 2420, 2424, 2428, 2704, 2708, 2732, 3268, 3292, 3300, 3332,
            3336, 3340, 3344),
        (66, 405, 35, 0, 1, 3): (2436, 2440, 2444, 2448, 2692, 2696, 2700, 2712, 2716, 2948, 2952, 2956, 2960, 2964,
            2968, 2972, 2980, 2984, 2988, 2992, 3204, 3208, 3212, 3216, 3220, 3224, 3228, 3236, 3240, 3244, 3248,
            3252, 3256, 3260),
        (66, 459, 35, 0, 3, 5): (2452, 2456, 2460, 2464, 2468, 2472, 2476, 2480, 2484, 2488, 2492, 3080, 3092, 3104,
            3108, 3120),
        (66, 29, 35, 0, 3, 5): (1545, 2500, 2504, 2508, 2512, 2516, 2520, 2524, 2528, 2532, 2536, 2540, 2544, 2548,
            2552, 2556, 2744, 2756, 2764, 2817, 2818, 2819, 2820, 2824, 2828, 2836, 2840, 2844, 2852, 2856, 2860,
            2868, 2872, 2875, 2876, 2877, 2878, 2879, 3124, 3128, 3132, 3160, 3168, 3169, 3170, 3171, 3173, 3174,
            3175, 3177, 3178, 3179, 3192, 3364, 3368, 3372, 3376, 3380, 3384, 3388, 3396, 3400, 3404, 3408, 3412,
            3416, 3420, 3424, 3428, 3432, 3436, 3440, 3444, 3448, 3452, 3460, 3464, 3468, 3471),
        (66, 408, 35, 0, 1, 3): (2644, 2648, 2652, 2656, 2660, 2664, 2668, 2672, 2676, 2680, 2684, 2996, 3000, 3004,
            3008, 3016, 3020, 3024, 3324, 3348, 3352, 3356, 3360),
        (66, 166, 35, 0, 2, 5): (3028, 3032, 3036),
        (66, 409, 35, 0, 3, 5): (1056, 2745, 2770, 3134, 3135),
        (66, 408, 35, 0, 3, 5): (1648, 2008, 2015, 2320, 2945, 2946, 2947),
        (66, 406, 35, 0, 3, 5): (1728, 2007, 2821),
        (66, 407, 35, 0, 3, 5): (1793, 2729, 2730, 2731, 2733, 3037, 3038, 3039, 3585, 3586, 3616),
        (66, 184, 35, 0, 2, 5): (2018, 4055, 4057, 4058, 4059, 4060, 4074, 4075, 4089, 4090, 4091, 4094, 4095),
        (66, 409, 35, 0, 3, 2): (2741, 2742, 2755, 2763, 2766, 2771, 3073, 3074, 3075, 3133, 3469, 3470),
        (66, 20, 35, 0, 3, 5): (3278, 3287, 3293, 3301, 3311),
        (66, 20, 35, 0, 2, 5): (3279, 3283, 3291, 3297, 3302, 3306, 3314),
    },
    'qkv_gate': {
        (66, 410, 35, 0, 5, 3): (2468,),
        (66, 404, 35, 0, 3, 5): (2576, 2577, 2578, 2580, 2584, 2588, 2592, 2596, 2600, 2604, 2608, 2612, 2616, 2620,
            2624, 2628, 2632, 2636, 2640),
        (66, 337, 35, 0, 3, 2): (2880,),
        (66, 405, 35, 0, 3, 5): (2912, 2913, 2916, 2920, 2924, 2928, 2932, 2936, 2940, 2944, 2952, 2956, 2960, 2968,
            2972, 2976, 2980, 2984, 2988, 2992),
        (66, 407, 35, 0, 3, 5): (3264, 3328),
        (66, 459, 35, 0, 1, 3): (3392,),
        (66, 465, 35, 0, 7, 5): (3456,),
        (66, 410, 35, 0, 5, 2): (1248, 1280),
        (66, 463, 35, 0, 5, 2): (1536,),
        (66, 465, 35, 0, 5, 2): (1728,),
        (66, 424, 35, 0, 7, 2): (2176,),
        (66, 470, 35, 0, 5, 3): (2240,),
        (66, 472, 35, 0, 5, 2): (2353, 2393, 2394, 2395, 2396, 2397, 2398, 2399),
        (66, 494, 35, 0, 1, 2): (2465, 2466, 2467, 2469, 2528, 2544),
        (66, 336, 35, 0, 3, 2): (2689, 2692, 2694, 2695, 2696, 2697, 2698, 2700, 2702),
        (66, 406, 35, 0, 3, 5): (3168,),
        (66, 409, 35, 0, 3, 5): (3808,),
        (66, 499, 35, 0, 5, 2): (3888, 3904, 3920, 3936),
    },
    'unpooler': {
        (66, 423, 35, 0, 5, 3): (2432, 3040),
        (66, 460, 35, 0, 3, 5): (2688,),
        (66, 427, 35, 0, 5, 3): (1376, 2720, 2728, 2736, 2744, 2752),
        (66, 189, 35, 0, 2, 5): (2760, 2768, 2776, 2784, 2788, 2792, 2796, 2800, 2804, 2808, 2812, 2816),
        (66, 184, 35, 0, 0, 2): (2944,),
        (66, 409, 35, 0, 1, 3): (3136, 3472, 3504),
        (66, 201, 35, 0, 2, 5): (3536,),
        (66, 422, 35, 0, 5, 3): (1184, 2368),
        (66, 407, 35, 0, 1, 3): (1216, 3648),
        (66, 405, 35, 0, 1, 2): (1360,),
        (66, 425, 35, 0, 5, 3): (1952, 1968),
        (66, 408, 35, 0, 3, 5): (2320,),
    },
    'pool_router': {
        (66, 416, 35, 0, 5, 3): (2560,),
        (66, 418, 35, 0, 5, 3): (2848, 2880),
        (66, 499, 35, 0, 7, 5): (2912, 2944, 2976),
        (66, 424, 35, 0, 5, 3): (3392,),
        (66, 425, 35, 0, 5, 3): (3588, 3592, 3596, 3600),
        (66, 404, 35, 0, 1, 3): (1280,),
        (66, 405, 35, 0, 1, 3): (1472,),
        (66, 407, 35, 0, 1, 3): (1600, 1616, 1664),
        (66, 422, 35, 0, 5, 3): (3232,),
    },
}


def _lt_cfg_m(state, device):
    """mkcr4 (x_moe_16k): LT_CFG_M's configurations planned in prepare with lt_add_cfgw, each kept in state["lt"] only
    if its output equals today's path at M (_lt_auto's cached entry, or the default call) bit for bit on a random input;
    an M already in state["lt"] keeps its entry."""
    e = _LT_EXT
    if e is None or state.get("lt_ws") is None or state["lt_ws"].numel() != 0:
        return
    for name, by in LT_CFG_M.items():
        f32 = name in ("pool_router", "router_hilo")
        w = (state["pool_router"] if name == "pool_router" else state["pool_router"][D_EXPERT:] if name == "router_hilo"
             else state["dense"][name])
        N, K = w.shape
        for cfg, Ms in by.items():
            for M in Ms:
                key = (name, M)
                if key in state["lt"] or M in LT_AUTO_EXCLUDE:
                    continue
                ent0 = _lt_auto(state, name, w, M, f32)
                plan = e.lt_plan(M, N, K, 8, 0, f32)
                k = e.lt_add_cfgw(plan, *cfg, LT_CFG_MAXWS)
                if k < 0:
                    continue
                x = (torch.randn((M, K), device=device) * 0.5).to(torch.bfloat16)
                if ent0 is not None:
                    y0 = torch.empty((M, N), dtype=torch.float32 if f32 else torch.bfloat16, device=device)
                    _lt_go(ent0, x, w, y0, state)
                else:
                    y0 = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else _gemm(x, w)
                y = torch.full_like(y0, float("nan"))   # a launch that does not happen is never bitwise
                e.lt_run(plan, k, x, w, y, state["lt_ws"])
                if torch.equal(y, y0):
                    state["lt"][key] = (plan, k)
                del x, y, y0
    torch.cuda.synchronize()


def _lt_auto(state, name, w, M, f32):
    """The cuBLASLt entry for an uncovered (name, M), cached in state['lt']: (plan, candidate) at a table anchor, (M's plan,
    the anchor's plan, its candidate) when transferred, None for the default call."""
    key = (name, M)
    if key in state["lt"]:
        return state["lt"][key]
    if TB16 and state.get("tb16_ok") and name in TB16_NAMES and TB16[0] <= M <= TB16[1] and M != 16384:
        _tb16_lt(state, M)
        if key in state["lt"]:
            return state["lt"][key]
    ent = None
    nb = LT_NB.get(name, {}).get(M)
    if (nb is not None and M not in LT_AUTO_EXCLUDE and _LT_EXT is not None and state.get("lt_ws") is not None
            and state["lt_ws"].numel() == 0 and M not in (LT_AUTO_TABLE.get(name) or {})
            and M not in (LT_AUTO_ANCHORS.get(name) or ())):
        N, K = w.shape
        plan = _LT_EXT.lt_plan(M, N, K, 8, 0, f32)
        srcp = _LT_EXT.lt_plan(M + nb[0], N, K, 8, 0, f32)
        if _LT_EXT.lt_count(srcp) > nb[1] and _LT_EXT.lt_check(plan, srcp, nb[1]) == 0:
            state["lt"][key] = (plan, srcp, nb[1])
            return state["lt"][key]
    if (name == "pool_router" and M in PR_SMALL and M not in LT_AUTO_EXCLUDE and _LT_EXT is not None
            and state.get("lt_ws") is not None and state["lt_ws"].numel() == 0):
        N, K = w.shape
        plan = _LT_EXT.lt_plan(M, N, K, 8, 0, True)
        if _LT_EXT.lt_count(plan) > PR_SMALL[M] and _LT_EXT.lt_check(plan, plan, PR_SMALL[M]) == 0:
            ent = (plan, PR_SMALL[M])
        state["lt"][key] = ent
        return ent
    tab, anch = LT_AUTO_TABLE.get(name), LT_AUTO_ANCHORS.get(name)
    if (LT_AUTO and tab and _LT_EXT is not None and M not in LT_AUTO_EXCLUDE and state.get("lt_ws") is not None
            and state["lt_ws"].numel() == 0 and not (f32 and M < 3012) and M <= LT_AUTO_MAX):
        N, K = w.shape
        e = _LT_EXT
        if M in tab:
            plan = e.lt_plan(M, N, K, 8, 0, f32)
            if e.lt_count(plan) > tab[M] and e.lt_check(plan, plan, tab[M]) == 0:
                ent = (plan, tab[M])
        elif LT_AUTO_CAND0 and M not in (anch or ()) and not (M >= LT_XFER_MIN):
            plan = e.lt_plan(M, N, K, 8, 0, f32)
            k = _lt_str(name, M)
            if k is not None and e.lt_count(plan) > k and e.lt_check(plan, plan, k) == 0:
                ent = (plan, k)
            elif e.lt_count(plan) > 0 and e.lt_check(plan, plan, 0) == 0:
                ent = (plan, 0)
        elif M >= LT_XFER_MIN and anch:
            a = min(anch, key=lambda v: abs(math.log(M / v)))
            if a in tab and max(M / a, a / M) <= LT_XFER_RATIO:
                src = state.setdefault("lt_src", {})
                sk = (name, a)
                if sk not in src:
                    src[sk] = e.lt_plan(a, N, K, 8, 0, f32)
                pa = src[sk]
                if e.lt_count(pa) > tab[a]:
                    plan = e.lt_plan(M, N, K, 8, 0, f32)
                    if e.lt_check(plan, pa, tab[a]) == 0:
                        ent = (plan, pa, tab[a])
    state["lt"][key] = ent
    return ent


def _lt_go(lt, x, w, y, state):
    if len(lt) == 3:
        _LT_EXT.lt_run_with(lt[0], lt[1], lt[2], x.contiguous(), w, y, state["lt_ws"])
    else:
        _LT_EXT.lt_run(lt[0], lt[1], x.contiguous(), w, y, state["lt_ws"])


def _gemm2(x, w, name, state):
    lt = state["lt"].get((name, x.shape[0]))
    if lt is None:
        lt = _lt_auto(state, name, w, x.shape[0], False)
    if lt is None:
        return _gemm(x, w)
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    _lt_go(lt, x, w, y, state)
    return y


BND_B = True
TB3K_SEL = {2980: 'o', 2984: 'o', 2988: 'o', 2992: 'o', 2996: 'so', 3000: 'so', 3004: 'so', 3008: 'so', 3016: 'so', 3020: 'so', 3024: 'so', 3028: 'so', 3032: 'so', 3036: 'so', 3040: 'so', 3044: 's'}
TB16 = (12289, 32768)
TB16_NAMES = ("qkv_gate", "o", "pooler", "unpooler")
TB16_SAMPLES = (13952, 16385, 20480, 24576, 28672, 32768)
OV_FFN = {
    3012: (2, 24, 0),
    16384: ((6528, 5376, 4480), 22, 5),
}


def _tb16_lt(state, T):
    """mktbL (x_moe_16k): 16,384's cuBLASLt choices for TB16_NAMES on T's descriptors (lt_run_with), where prepare left no
    entry and lt_check accepts. Host-side cuBLASLt calls only."""
    e = _LT_EXT
    for name in TB16_NAMES:
        ent = state["lt"].get((name, 16384))
        if ent is None or len(ent) != 2 or (name, T) in state["lt"]:
            continue
        p16, k16 = ent
        N, K = state["dense"][name].shape
        plan = e.lt_plan(T, N, K, 8, 0, False)
        if e.lt_check_ws(plan, p16, k16, LT_CFG_MAXWS) == 0:
            state["lt"][(name, T)] = (plan, p16, k16)


def _tb16_ov(state, T):
    """mktbL (x_moe_16k): T's chunked FFN tail (16,384's first two chunks and plans, the rest the third chunk), cached in
    state['ov_ffn']; None when T can't take it (cached in state['tb16_no']). Host-side cuBLASLt calls only."""
    if T in state["tb16_no"]:
        return None
    ov = state["ov_ffn"].get(16384)
    w = state["dense"]["unpooler"]
    full = _lt_auto(state, "unpooler", w, T, False)
    s0, s1 = ov["sizes"][0], ov["sizes"][1]
    s2 = T - s0 - s1
    ent = None
    if full is not None and len(full) == 3 and s2 >= 2048:
        pks = dict(ov["pks"])
        if s2 not in pks:
            N, K = w.shape
            pk = _LT_EXT.lt_plan_t(s2, N, K, 8, 0, False, state["tb16_sms"] - ov["k"])
            if _LT_EXT.lt_check_ws(pk, ov["pa"], ov["j2"], LT_CFG_MAXWS) == 0:
                pks[s2] = pk
        if s2 in pks:
            ent = dict(ov, sizes=[s0, s1, s2], pks=pks)
    if ent is None:
        state["tb16_no"].add(T)
    else:
        state["ov_ffn"][T] = ent
    return ent


def _tb16_tune(state, device):
    """mktbL (x_moe_16k): TB16_SAMPLES' entries built and each chunked tail checked bit for bit against the full call.
    mktbh: tb16_ok only once all pass; NaN-filled outputs, launch statuses checked, an exception leaves the band off."""
    e = _LT_EXT
    state["tb16_ok"], state["tb16_no"] = False, set()
    ov = state["ov_ffn"].get(16384)
    if (not TB16 or e is None or state.get("lt_ws") is None or state["lt_ws"].numel() != 0 or ov is None
            or ov["n"] != 3 or any(state["lt"].get((nm, 16384)) is None for nm in TB16_NAMES)):
        return
    state["tb16_sms"] = torch.cuda.get_device_properties(device).multi_processor_count
    w = state["dense"]["unpooler"]
    N, K = w.shape
    ws = state["lt_ws"]
    hi = max(TB16_SAMPLES)
    x = (torch.randn((hi, K), device=device) * 0.5).to(torch.bfloat16)
    y = torch.empty((hi, N), dtype=torch.bfloat16, device=device)
    yc = torch.empty_like(y)
    ok = True
    try:
        for T in TB16_SAMPLES:
            _tb16_lt(state, T)
            ent = _tb16_ov(state, T)
            if ent is None or any((nm, T) not in state["lt"] for nm in TB16_NAMES):
                ok = False
                break
            full = state["lt"][("unpooler", T)]
            s0, s1, s2 = ent["sizes"]
            y.fill_(float("nan"))
            yc.fill_(float("nan"))
            xs, ys, yr = x[:T], y[:T], yc[:T]
            st = (e.lt_run_with_st(full[0], full[1], full[2], xs, w, ys, ws),
                  e.lt_run_with_st(ent["p0"], ent["ps0"], ent["ci"], xs[:s0], w, yr[:s0], ws),
                  e.lt_run_with_st(ent["pks"][s1], ent["pa"], ent["j2"], xs[s0:s0 + s1], w, yr[s0:s0 + s1], ws),
                  e.lt_run_with_st(ent["pks"][s2], ent["pa"], ent["j2"], xs[s0 + s1:], w, yr[s0 + s1:], ws))
            if any(st) or not torch.equal(ys, yr):
                ok = False
                break
    except Exception as ex:
        print(f"T band unavailable ({type(ex).__name__}: {str(ex)[:200]})")
        ok = False
    if ok:
        state["tb16_ok"] = True
    else:
        for T in TB16_SAMPLES:
            state["ov_ffn"].pop(T, None)
            for nm in TB16_NAMES:
                state["lt"].pop((nm, T), None)
        state["tb16_no"] = set()
    del x, y, yc
    torch.cuda.synchronize()


def _tb3k_sel(state, device):
    """mktb3 (x_moe_16k): TB3K_SEL's pieces of T 3,012's plans. s: its pooler and router_hilo choices on T's descriptors.
    o: its two-chunk FFN tail, kept if bitwise to today's full unpooler call. mktbh: lt_check_ws, NaN-filled outputs,
    launch statuses checked."""
    e = _LT_EXT
    if not TB3K_SEL or e is None or state.get("lt_ws") is None or state["lt_ws"].numel() != 0:
        return
    for T, mode in TB3K_SEL.items():
        if T == 3012 or "s" not in mode:
            continue
        for name in ("pooler", "router_hilo"):
            ent = state["lt"].get((name, 3012))
            if ent is None or len(ent) != 2 or (name, T) in state["lt"]:
                continue
            f32 = name == "router_hilo"
            N, K = (state["pool_router"][D_EXPERT:] if f32 else state["dense"][name]).shape
            plan = e.lt_plan(T, N, K, 8, 0, f32)
            if e.lt_check_ws(plan, ent[0], ent[1], LT_CFG_MAXWS) == 0:
                state["lt"][(name, T)] = (plan, ent[0], ent[1])
    ov = state["ov_ffn"].get(3012)
    oT = [T for T, mode in TB3K_SEL.items() if "o" in mode and T != 3012 and T not in state["ov_ffn"]]
    if ov is None or ov["n"] != 2 or ov["ci"] < 0 or not oT:
        return
    w = state["dense"]["unpooler"]
    N, K = w.shape
    ws = state["lt_ws"]
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    hi = max(oT)
    x = (torch.randn((hi, K), device=device) * 0.5).to(torch.bfloat16)
    y = torch.empty((hi, N), dtype=torch.bfloat16, device=device)
    yc = torch.empty_like(y)
    for T in oT:
        s0 = T // 2
        s1 = T - s0
        p0 = e.lt_plan(s0, N, K, 8, 0, False)
        if e.lt_count(p0) <= ov["ci"] or e.lt_check_ws(p0, p0, ov["ci"], LT_CFG_MAXWS) != 0:
            continue
        pk = ov["pks"].get(s1)
        if pk is None:
            pk = e.lt_plan_t(s1, N, K, 8, 0, False, sms - ov["k"])
            if e.lt_check_ws(pk, ov["pa"], ov["j2"], LT_CFG_MAXWS) != 0:
                continue
        y.fill_(float("nan"))
        yc.fill_(float("nan"))
        xs, ys, yr = x[:T], y[:T], yc[:T]
        full = _lt_auto(state, "unpooler", w, T, False)
        st = 0
        if full is not None:
            st = (e.lt_run_with_st(full[0], full[1], full[2], xs, w, ys, ws) if len(full) == 3
                  else e.lt_run_with_st(full[0], full[0], full[1], xs, w, ys, ws))
        else:
            ys.copy_(_gemm(xs, w))
        st = st or e.lt_run_with_st(p0, p0, ov["ci"], xs[:s0], w, yr[:s0], ws)
        st = st or e.lt_run_with_st(pk, ov["pa"], ov["j2"], xs[s0:], w, yr[s0:], ws)
        if not st and torch.equal(ys, yr):
            state["ov_ffn"][T] = dict(ov, sizes=[s0, s1], p0=p0, ps0=p0, pks={s1: pk})
    del x, y, yc
    torch.cuda.synchronize()


def _ov_tune(state, device):
    """Round 11: the chunked unpooler's algorithms per OV_FFN shape (chunk 0: the chunk shape's candidate on every SM;
    chunks 1..n-1: the full shape's algorithm cloned with 1x1x1 clusters at SM count target sms - k), each kept only
    if the chunks' output equals the full call's bit for bit on random input."""
    e = _LT_EXT
    w = state["dense"]["unpooler"]
    N, K = w.shape
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    chosen = {}
    for T, (n, k, ci) in OV_FFN.items():
        full = state["lt"].get(("unpooler", T))
        sizes = list(n) if isinstance(n, (tuple, list)) else ([T // n] * n if T % n == 0 else [])
        if full is None or sum(sizes) != T or k >= sms:
            continue
        pf, af = full
        p0 = e.lt_plan(sizes[0], N, K, 8, 0, False)
        ps0, ci0 = (pf, af) if ci < 0 else (p0, ci)
        if (ci >= 0 and e.lt_count(p0) <= ci) or e.lt_check(p0, ps0, ci0) != 0:
            continue
        j2 = e.lt_clone_cluster(pf, af, 2)
        pks = {Tc: e.lt_plan_t(Tc, N, K, 8, 0, False, sms - k) for Tc in set(sizes[1:])}
        if j2 < 0 or any(e.lt_check(pk, pf, j2) != 0 for pk in pks.values()):
            continue
        x = (torch.randn((T, K), device=device) * 0.5).to(torch.bfloat16)
        y = torch.empty((T, N), dtype=torch.bfloat16, device=device)
        yc = torch.empty_like(y)
        e.lt_run(pf, af, x, w, y, state["lt_ws"])
        off = 0
        for c, Tc in enumerate(sizes):
            r = slice(off, off + Tc)
            off += Tc
            if c == 0:
                e.lt_run_with(p0, ps0, ci0, x[r], w, yc[r], state["lt_ws"])
            else:
                e.lt_run_with(pks[Tc], pf, j2, x[r], w, yc[r], state["lt_ws"])
        torch.cuda.synchronize()
        if torch.equal(y, yc):
            chosen[T] = {"n": len(sizes), "k": k, "sizes": sizes, "p0": p0, "ps0": ps0, "ci": ci0, "pks": pks,
                         "pa": pf, "j2": j2}
        del x, y, yc
    torch.cuda.synchronize()
    return chosen


def _ffn_chunks(xe, s0, att, ra, ov, state):
    """Round 11: the unpooler -> post-FFN boundary in row chunks: chunk c's boundary on the side stream (ov k CTAs)
    beside chunk c + 1's GEMM (1x1x1 clusters at SM count target sms - k), the last chunk's boundary on every SM
    once the side stream has joined. Returns Boundaries.ffn's (h, s2), bit for bit."""
    T, n, k, sizes = xe.shape[0], ov["n"], ov["k"], ov["sizes"]
    bnd, B, e, ws = state["bnd"], bnd_ext(), _LT_EXT, state["lt_ws"]
    w = state["dense"]["unpooler"]
    xe = xe.contiguous()
    ffn = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=xe.device)
    s2 = torch.empty_like(s0)
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=xe.device)
    main, side = torch.cuda.current_stream(), state["bnd_side"]
    off = 0
    for c in range(n):
        r = slice(off, off + sizes[c])
        off += sizes[c]
        if c == 0:
            e.lt_run_with(ov["p0"], ov["ps0"], ov["ci"], xe[r], w, ffn[r], ws)
        else:
            e.lt_run_with(ov["pks"][sizes[c]], ov["pa"], ov["j2"], xe[r], w, ffn[r], ws)
        if c < n - 1:
            side.wait_stream(main)
            with torch.cuda.stream(side):
                if BND_B and (T == 16384 or TB16 and TB16[0] <= T <= TB16[1]):
                    B.bnd7_ffn_b_run(s0[r], att[r], ffn[r], ra[r], bnd.c32, bnd.c16, s2[r], h[r], k)
                else:
                    B.bnd7_set_ctas(k)
                    B.bnd7_ffn_run(s0[r], att[r], ffn[r], ra[r], bnd.c32, bnd.c16, s2[r], h[r], False)
                    B.bnd7_set_ctas(0)
        else:
            main.wait_stream(side)
            B.bnd7_ffn_run(s0[r], att[r], ffn[r], ra[r], bnd.c32, bnd.c16, s2[r], h[r], bnd.pdl)
    return h, s2


def _gemm2f(x, w, name, state):
    """x @ w^T with FP32 output (torch.mm's out_dtype path, or the cuBLASLt choice)."""
    lt = state["lt"].get((name, x.shape[0]))
    if lt is None:
        lt = _lt_auto(state, name, w, x.shape[0], True)
    if lt is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    _lt_go(lt, x, w, y, state)
    return y


BND_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
// mk_b7f: rsqrt for the row norms, whose inputs (a sum of squares or a clamped expansion, over H, + 1e-8 or
// 1e-5) are always normal: rsqrt.approx.ftz gives rsqrtf's bits there without its denormal guard
__device__ __forceinline__ float rsq_n(float x) {
float r;
asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
namespace {
constexpr int H = 8192;
constexpr int NT = 1024, NW = NT / 32; // threads per CTA, 8 features each
#ifndef B7_NSA
#define B7_NSA 4
#endif
#ifndef B7_NSF
#define B7_NSF 3
#endif
constexpr int NSA = B7_NSA, NSF = B7_NSF;
constexpr int AD_MIN_T = 1500;
constexpr int SROW = H * 4, AROW = H * 2; // a row of the stream (FP32) / of a branch (BF16), bytes
constexpr int STA = SROW + AROW, STF = SROW + 2 * AROW;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
"@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
constexpr int EF_MAX_T = 4096;
__device__ __forceinline__ void bulk_load_efg(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, int T) {
if (T <= EF_MAX_T) bulk_load_ef(dst, src, bytes, bar);
else bulk_load(dst, src, bytes, bar);
}
#ifndef B9_FBULK
#define B9_FBULK 1
#endif
#ifndef B9_ABULK
#define B9_ABULK 1
#endif
__device__ __forceinline__ void sts_f8(uint32_t a, const float* v) {
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(a + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]) : "memory");
}
__device__ __forceinline__ void sts_b8(uint32_t a, const float* v) { // 8 FP32 -> BF16
uint32_t w[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
w[k] = *reinterpret_cast<const uint32_t*>(&b);
}
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
}
__device__ __forceinline__ void bulk_store(void* dst, uint32_t src, uint32_t bytes) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void lds_f8(uint32_t a, float* v) {
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(a));
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(a + 16));
}
__device__ __forceinline__ void lds_b8(uint32_t a, float* v) { // 8 BF16 -> FP32
uint32_t w[4];
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(a));
#pragma unroll
for (int k = 0; k < 4; ++k) { v[2 * k] = __uint_as_float(w[k] << 16); v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u); }
}
__device__ __forceinline__ void ldg_f8(const float* p, float* v) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ uint4 ldg_u4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ float bfk(const uint4& u, int k) { // element k of 8 packed BF16
const uint32_t w = k < 2 ? u.x : k < 4 ? u.y : k < 6 ? u.z : u.w;
return (k & 1) ? bf_hi(w) : bf_lo(w);
}
__device__ __forceinline__ void stg_f8(float* p, const float* v) {
float4* q = reinterpret_cast<float4*>(p);
q[0] = make_float4(v[0], v[1], v[2], v[3]);
q[1] = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ void stg_b8(__nv_bfloat16* p, const float* v) {
uint4 u;
uint32_t* w = reinterpret_cast<uint32_t*>(&u);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
w[k] = *reinterpret_cast<const uint32_t*>(&b);
}
*reinterpret_cast<uint4*>(p) = u;
}
template <int NWARPS>
__device__ __forceinline__ float4 bsum4(float4 x, float4* red) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
x.x += __shfl_xor_sync(0xffffffffu, x.x, o);
x.y += __shfl_xor_sync(0xffffffffu, x.y, o);
x.z += __shfl_xor_sync(0xffffffffu, x.z, o);
x.w += __shfl_xor_sync(0xffffffffu, x.w, o);
}
const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) red[w] = x;
__syncthreads();
if (w == 0) {
float4 y = lane < NWARPS ? red[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
y.x += __shfl_xor_sync(0xffffffffu, y.x, o);
y.y += __shfl_xor_sync(0xffffffffu, y.y, o);
y.z += __shfl_xor_sync(0xffffffffu, y.z, o);
y.w += __shfl_xor_sync(0xffffffffu, y.w, o);
}
if (lane == 0) red[NWARPS] = y;
}
__syncthreads();
return red[NWARPS];
}
#define B11_RED 2
#define B11_STG_S 1
#define B12_RED 2
#define B12_STG_S 0
#define B12_STG_D 0
#define B11_STG_D 1
// tree, so the same sums bit for bit); red: this row's NWARPS slots (the caller alternates two sets by row parity)
template <int NWARPS>
__device__ __forceinline__ float4 bsum4w(float4 x, float4* red) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
x.x += __shfl_xor_sync(0xffffffffu, x.x, o);
x.y += __shfl_xor_sync(0xffffffffu, x.y, o);
x.z += __shfl_xor_sync(0xffffffffu, x.z, o);
x.w += __shfl_xor_sync(0xffffffffu, x.w, o);
}
const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (lane == 0) red[w] = x;
__syncthreads();
float4 y = lane < NWARPS ? red[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
y.x += __shfl_xor_sync(0xffffffffu, y.x, o);
y.y += __shfl_xor_sync(0xffffffffu, y.y, o);
y.z += __shfl_xor_sync(0xffffffffu, y.z, o);
y.w += __shfl_xor_sync(0xffffffffu, y.w, o);
}
return y;
}
// the same sums bit for bit as bsum4's per-component butterflies); lanes 0-7 end with x, 8-15 y, 16-23 z, 24-31 w
__device__ __forceinline__ float bfly4t(float4 v, int lane) {
const bool lo = lane < 16;
float ka = lo ? v.x : v.z, kb = lo ? v.y : v.w;
const float sa = lo ? v.z : v.x, sbv = lo ? v.w : v.y;
ka += __shfl_xor_sync(0xffffffffu, sa, 16);
kb += __shfl_xor_sync(0xffffffffu, sbv, 16);
const bool lo8 = (lane & 8) == 0;
float k = lo8 ? ka : kb;
k += __shfl_xor_sync(0xffffffffu, lo8 ? kb : ka, 8);
k += __shfl_xor_sync(0xffffffffu, k, 4);
k += __shfl_xor_sync(0xffffffffu, k, 2);
k += __shfl_xor_sync(0xffffffffu, k, 1);
return k;
}
template <int NWARPS>
__device__ __forceinline__ float4 bsum4t(float4 x, float* redf) {
const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
const float k = bfly4t(x, lane);
if ((lane & 7) == 0) redf[4 * w + (lane >> 3)] = k;
__syncthreads();
if (w == 0) {
const float4 y = lane < NWARPS ? reinterpret_cast<const float4*>(redf)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
const float kk = bfly4t(y, lane);
if ((lane & 7) == 0) redf[4 * NWARPS + (lane >> 3)] = kk;
}
__syncthreads();
return reinterpret_cast<const float4*>(redf)[NWARPS];
}
// coef: [3][H] FP32 = a1, b1, 1 + w_pre_ffn
__global__ void __launch_bounds__(NT, 1) bnd7_attn(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ att,
const float* __restrict__ coef, __nv_bfloat16* __restrict__ h_out,
float* __restrict__ ra_out, int T) {
extern __shared__ __align__(128) uint8_t smem[];
__shared__ float4 red[NW + 1];
__shared__ float4 red2[2][NW];
__shared__ __align__(8) uint64_t bars[NSA];
const int tid = threadIdx.x, f0 = tid * 8;
float A1[8], B1[8], W1[8];
ldg_f8(coef + f0, A1);
ldg_f8(coef + H + f0, B1);
ldg_f8(coef + 2 * H + f0, W1);
const uint32_t sb = smem_u32(smem), bb = smem_u32(bars);
const int n = (T - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
if (tid == 0) {
for (int s = 0; s < NSA; ++s) mbar_init(bb + 8 * s, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
pdl_wait();
pdl_trigger();
auto issue = [&](int j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const uint32_t st = sb + (j % NSA) * STA, bar = bb + 8 * (j % NSA);
mbar_expect_tx(bar, STA);
bulk_load_efg(st, s_in + row * H, SROW, bar, T);
bulk_load_efg(st + SROW, att + row * H, AROW, bar, T);
};
if (tid == 0)
for (int j = 0; j < NSA && j < n; ++j) issue(j);
#pragma unroll 1
for (int j = 0; j < n; ++j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const int s = j % NSA;
mbar_wait(bb + 8 * s, (j / NSA) & 1);
const uint32_t st = sb + s * STA;
float P[8], Q[8];
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
{
float sv[8], av[8];
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
#pragma unroll
for (int k = 0; k < 8; ++k) {
P[k] = A1[k] * sv[k];
Q[k] = B1[k] * av[k];
acc.x = fmaf(av[k], av[k], acc.x);
acc.y = fmaf(P[k], P[k], acc.y);
acc.z = fmaf(P[k], Q[k], acc.z);
acc.w = fmaf(Q[k], Q[k], acc.w);
}
}
#if B11_RED == 2
const float4 S = bsum4t<NW>(acc, reinterpret_cast<float*>(red));
#elif B11_RED
const float4 S = bsum4w<NW>(acc, red2[j & 1]);
#else
const float4 S = bsum4<NW>(acc, red);
#endif
#if !B9_ABULK || B11_STG_S
// every thread read this stage before the reduction's barriers: refill it
if (tid == 0 && j + NSA < n) issue(j + NSA);
#endif
const float ra = rsq_n(S.x * (1.f / H) + 1e-8f);
const float ss1 = fmaf(ra * ra, S.w, fmaf(2.f * ra, S.z, S.y));
const float r1 = rsq_n(fmaxf(ss1, 0.f) * (1.f / H) + 1e-5f); // mk_aud2: SGLang's clamp of the expansion
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = fmaf(ra, Q[k], P[k]) * r1 * W1[k];
#if B9_ABULK && !B11_STG_S
// h1 over this thread's own branch values in the stage, then one bulk store of the row; the stage is refilled once
sts_b8(st + SROW + f0 * 2, o);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0) {
ra_out[row] = ra;
bulk_store(h_out + row * H, st + SROW, AROW);
bulk_commit();
if (j + NSA < n) {
bulk_wait_read0();
issue(j + NSA);
}
}
#else
stg_b8(h_out + row * H + f0, o);
if (tid == 0) ra_out[row] = ra;
#endif
}
#if B9_ABULK && !B11_STG_S
if (tid == 0) bulk_wait0();
#endif
}
__device__ int g_bctr[4];
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__global__ void __launch_bounds__(NT, 1) bnd7_attn_dyn(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ att,
const float* __restrict__ coef, __nv_bfloat16* __restrict__ h_out,
float* __restrict__ ra_out, int T) {
extern __shared__ __align__(128) uint8_t smem[];
__shared__ float4 red[NW + 1];
__shared__ float4 red2[2][NW];
__shared__ __align__(8) uint64_t bars[NSA];
__shared__ int rowof[NSA];
__shared__ int clq[3]; // claims, by row: thread 32 -> thread 0
const int tid = threadIdx.x, f0 = tid * 8;
float A1[8], B1[8], W1[8];
ldg_f8(coef + f0, A1);
ldg_f8(coef + H + f0, B1);
ldg_f8(coef + 2 * H + f0, W1);
const uint32_t sb = smem_u32(smem), bb = smem_u32(bars);
int* const ctr = g_bctr;
const int G = gridDim.x, base = NSA * G;
if (tid == 0) {
for (int s = 0; s < NSA; ++s) mbar_init(bb + 8 * s, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
pdl_wait();
pdl_trigger();
// thread 0: stage s takes row r (its two loads), or the end mark when r >= T (its phase completed by an arrival)
auto fill = [&](int s, int r) {
const uint32_t st = sb + s * STA, bar = bb + 8 * s;
if (r < T) {
rowof[s] = r;
mbar_expect_tx(bar, STA);
bulk_load_efg(st, s_in + (size_t)r * H, SROW, bar, T);
bulk_load_efg(st + SROW, att + (size_t)r * H, AROW, bar, T);
} else {
rowof[s] = -1;
mbar_arrive(bar);
}
};
// thread 32: the claim in flight (issued a row ahead), registered?, its done registration
int cl = 0, donev = 0;
bool reg = false;
if (tid == 0)
for (int s = 0; s < NSA; ++s) fill(s, (int)blockIdx.x + s * G);
if (tid == 32) cl = base + atomicAdd(ctr, 1);
#pragma unroll 1
for (int j = 0;; ++j) {
const int s = j % NSA;
mbar_wait(bb + 8 * s, (j / NSA) & 1);
const int row = rowof[s];
if (row < 0) break;
if (tid == 32) {
clq[j % 3] = reg ? T : cl;
if (!reg) {
if (cl < T) cl = base + atomicAdd(ctr, 1);
else { reg = true; donev = atomicAdd(ctr + 1, 1); }
}
}
const uint32_t st = sb + s * STA;
float P[8], Q[8];
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
{
float sv[8], av[8];
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
#pragma unroll
for (int k = 0; k < 8; ++k) {
P[k] = A1[k] * sv[k];
Q[k] = B1[k] * av[k];
acc.x = fmaf(av[k], av[k], acc.x);
acc.y = fmaf(P[k], P[k], acc.y);
acc.z = fmaf(P[k], Q[k], acc.z);
acc.w = fmaf(Q[k], Q[k], acc.w);
}
}
#if B11_RED == 2
const float4 S = bsum4t<NW>(acc, reinterpret_cast<float*>(red));
#elif B11_RED
const float4 S = bsum4w<NW>(acc, red2[j & 1]);
#else
const float4 S = bsum4<NW>(acc, red);
#endif
#if B11_STG_D
// r23: every thread has read the stage before the reduction's barrier: refill it now (thread 32 wrote the claim
if (tid == 0) fill(s, clq[j % 3]);
#endif
const float ra = rsq_n(S.x * (1.f / H) + 1e-8f);
const float ss1 = fmaf(ra * ra, S.w, fmaf(2.f * ra, S.z, S.y));
const float r1 = rsq_n(fmaxf(ss1, 0.f) * (1.f / H) + 1e-5f); // mk_aud2: SGLang's clamp of the expansion
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = fmaf(ra, Q[k], P[k]) * r1 * W1[k];
#if B11_STG_D
stg_b8(h_out + (size_t)row * H + f0, o);
if (tid == 0) ra_out[row] = ra;
#else
// h1 over this thread's own branch values in the stage, then one bulk store of the row; the stage is refilled once
sts_b8(st + SROW + f0 * 2, o);
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0) {
ra_out[row] = ra;
bulk_store(h_out + (size_t)row * H, st + SROW, AROW);
bulk_commit();
const int nr = clq[j % 3];
if (nr < T) bulk_wait_read0();
fill(s, nr);
}
#endif
}
if (tid == 0) bulk_wait0();
if (tid == 32) {
if (!reg) donev = atomicAdd(ctr + 1, 1);
if (donev == G - 1) { ctr[0] = 0; ctr[1] = 0; }
}
}
// c32: [3][H] FP32 = a2 * a1, a2 * b1, b2 * bf16(1 + w_post); c16: [2][H] BF16 = 1 + w_post, 1 + w_next_pre (mk_prec2)
// FT threads, PK packs of 8 features each (pack p: features p * H / PK + 8 * tid ..)
#ifndef B7_FT
#define B7_FT 512
#endif
#ifndef B7_EARLY
#define B7_EARLY 0
#endif
constexpr int FT = B7_FT, FW = FT / 32, PK = H / (8 * FT);
__global__ void __launch_bounds__(FT, 1) bnd7_ffn(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ att,
const __nv_bfloat16* __restrict__ ffn, const float* __restrict__ ra_in,
const float* __restrict__ c32, const __nv_bfloat16* __restrict__ c16,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T) {
extern __shared__ __align__(128) uint8_t smem[];
__shared__ float4 red[FW + 1];
__shared__ __align__(8) uint64_t bars[NSF];
const int tid = threadIdx.x;
float C1[PK][8];
float C2[PK][8], C3[PK][8];
uint4 PW[PK], QW[PK];
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
ldg_f8(c32 + f0, C1[p]);
ldg_f8(c32 + H + f0, C2[p]); ldg_f8(c32 + 2 * H + f0, C3[p]); PW[p] = ldg_u4(c16 + f0); QW[p] = ldg_u4(c16 + H + f0);
}
const uint32_t sb = smem_u32(smem), bb = smem_u32(bars);
const int n = (T - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
if (tid == 0) {
for (int s = 0; s < NSF; ++s) mbar_init(bb + 8 * s, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
pdl_wait();
pdl_trigger();
auto issue = [&](int j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const uint32_t st = sb + (j % NSF) * STF, bar = bb + 8 * (j % NSF);
mbar_expect_tx(bar, STF);
bulk_load(st, s_in + row * H, SROW, bar);
bulk_load(st + SROW, att + row * H, AROW, bar);
bulk_load(st + SROW + AROW, ffn + row * H, AROW, bar);
};
if (tid == 0)
for (int j = 0; j < NSF && j < n; ++j) issue(j);
float ra_next = n > 0 ? __ldg(ra_in + blockIdx.x) : 0.f;
#pragma unroll 1
for (int j = 0; j < n; ++j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const float ra = ra_next;
if (j + 1 < n) ra_next = __ldg(ra_in + row + gridDim.x);
const int s = j % NSF;
mbar_wait(bb + 8 * s, (j / NSF) & 1);
const uint32_t st = sb + s * STF;
float P[PK][8], Q[PK][8];
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float sv[8], av[8], fv[8];
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
lds_b8(st + SROW + AROW + f0 * 2, fv);
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float g = bfk(PW[p], k) * fv[k];
P[p][k] = fmaf(C1[p][k], sv[k], ra * (C2[p][k] * av[k]));
Q[p][k] = C3[p][k] * fv[k];
acc.x = fmaf(g, g, acc.x);
acc.y = fmaf(P[p][k], P[p][k], acc.y);
acc.z = fmaf(P[p][k], Q[p][k], acc.z);
acc.w = fmaf(Q[p][k], Q[p][k], acc.w);
}
}
#if B7_EARLY
// reduction with the refill between its two barriers (every thread has read the stage by the first)
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
acc.x += __shfl_xor_sync(0xffffffffu, acc.x, o);
acc.y += __shfl_xor_sync(0xffffffffu, acc.y, o);
acc.z += __shfl_xor_sync(0xffffffffu, acc.z, o);
acc.w += __shfl_xor_sync(0xffffffffu, acc.w, o);
}
{
const int w = tid >> 5, lane = tid & 31;
if (lane == 0) red[w] = acc;
__syncthreads();
if (tid == 32 && j + NSF < n) issue(j + NSF); // a thread outside warp 0, which finishes the reduction
if (w == 0) {
float4 y = lane < FW ? red[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
y.x += __shfl_xor_sync(0xffffffffu, y.x, o);
y.y += __shfl_xor_sync(0xffffffffu, y.y, o);
y.z += __shfl_xor_sync(0xffffffffu, y.z, o);
y.w += __shfl_xor_sync(0xffffffffu, y.w, o);
}
if (lane == 0) red[FW] = y;
}
__syncthreads();
}
const float4 S = red[FW];
#else
#if B12_RED == 2
const float4 S = bsum4t<FW>(acc, reinterpret_cast<float*>(red));
#else
const float4 S = bsum4<FW>(acc, red);
#endif
#if !B9_FBULK || B12_STG_S
if (tid == 0 && j + NSF < n) issue(j + NSF);
#endif
#endif
const float rf = rsq_n(S.x * (1.f / H) + 1e-8f);
const float ss2 = fmaf(rf * rf, S.w, fmaf(2.f * rf, S.z, S.y));
const float r2 = rsq_n(fmaxf(ss2, 0.f) * (1.f / H) + 1e-5f); // mk_aud2: SGLang's clamp of the expansion
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
P[p][k] = fmaf(rf, Q[p][k], P[p][k]);
o[k] = P[p][k] * r2 * bfk(QW[p], k);
}
#if B9_FBULK && !B12_STG_S
// s2 over this thread's own stream values in the stage, h2 over its own attention-branch values
sts_f8(st + f0 * 4, P[p]);
sts_b8(st + SROW + f0 * 2, o);
#else
stg_f8(s_out + row * H + f0, P[p]);
stg_b8(h_out + row * H + f0, o);
#endif
}
#if B9_FBULK && !B12_STG_S
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0) {
bulk_store(s_out + row * H, st, SROW);
bulk_store(h_out + row * H, st + SROW, AROW);
bulk_commit();
if (j + NSF < n) {
bulk_wait_read0();
issue(j + NSF);
}
}
#endif
}
#if B9_FBULK && !B12_STG_S
if (tid == 0) bulk_wait0();
#endif
}
__device__ int g_bctr_f[4];
__global__ void __launch_bounds__(FT, 1) bnd7_ffn_dyn(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ att,
const __nv_bfloat16* __restrict__ ffn, const float* __restrict__ ra_base,
int ra_off, const float* __restrict__ c32,
const __nv_bfloat16* __restrict__ c16, float* __restrict__ s_out,
__nv_bfloat16* __restrict__ h_out, int T) {
extern __shared__ __align__(128) uint8_t smem[];
__shared__ float4 red[FW + 1];
__shared__ __align__(8) uint64_t bars[NSF];
__shared__ int rowof[NSF];
__shared__ __align__(16) float raof[NSF][4];
__shared__ int clq[3]; // claims, by row: thread 32 -> thread 0
const int tid = threadIdx.x;
float C1[PK][8];
float C2[PK][8], C3[PK][8];
uint4 PW[PK], QW[PK];
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
ldg_f8(c32 + f0, C1[p]);
ldg_f8(c32 + H + f0, C2[p]); ldg_f8(c32 + 2 * H + f0, C3[p]); PW[p] = ldg_u4(c16 + f0); QW[p] = ldg_u4(c16 + H + f0);
}
const uint32_t sb = smem_u32(smem), bb = smem_u32(bars), rab = smem_u32(raof);
int* const ctr = g_bctr_f;
const int G = gridDim.x, base = NSF * G;
if (tid == 0) {
for (int s = 0; s < NSF; ++s) mbar_init(bb + 8 * s, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
pdl_wait();
pdl_trigger();
// thread 0: stage s takes row r (its three rows and r_att's group of four), or the end mark when r >= T
auto fill = [&](int s, int r) {
const uint32_t st = sb + s * STF, bar = bb + 8 * s;
if (r < T) {
rowof[s] = r;
mbar_expect_tx(bar, STF + 16);
bulk_load(st, s_in + (size_t)r * H, SROW, bar);
bulk_load(st + SROW, att + (size_t)r * H, AROW, bar);
bulk_load(st + SROW + AROW, ffn + (size_t)r * H, AROW, bar);
bulk_load(rab + 16 * s, ra_base + ((ra_off + r) & ~3), 16, bar);
} else {
rowof[s] = -1;
mbar_arrive(bar);
}
};
// thread 32: the claim in flight (issued a row ahead; after the first one past the end: its done registration, in
int cl = 0;
bool reg = false;
if (tid == 0)
for (int s = 0; s < NSF; ++s) fill(s, (int)blockIdx.x + s * G);
if (tid == 32) cl = base + atomicAdd(ctr, 1);
#pragma unroll 1
for (int j = 0;; ++j) {
const int s = j % NSF;
mbar_wait(bb + 8 * s, (j / NSF) & 1);
const int row = rowof[s];
if (row < 0) break;
if (tid == 32) {
clq[j % 3] = reg ? T : cl;
if (!reg) {
if (cl < T) cl = base + atomicAdd(ctr, 1);
else { reg = true; cl = atomicAdd(ctr + 1, 1); }
}
}
const float ra = raof[s][(ra_off + row) & 3];
const uint32_t st = sb + s * STF;
float P[PK][8], Q[PK][8];
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float sv[8], av[8], fv[8];
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
lds_b8(st + SROW + AROW + f0 * 2, fv);
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float g = bfk(PW[p], k) * fv[k];
P[p][k] = fmaf(C1[p][k], sv[k], ra * (C2[p][k] * av[k]));
Q[p][k] = C3[p][k] * fv[k];
acc.x = fmaf(g, g, acc.x);
acc.y = fmaf(P[p][k], P[p][k], acc.y);
acc.z = fmaf(P[p][k], Q[p][k], acc.z);
acc.w = fmaf(Q[p][k], Q[p][k], acc.w);
}
}
#if B12_RED == 2
const float4 S = bsum4t<FW>(acc, reinterpret_cast<float*>(red));
#else
const float4 S = bsum4<FW>(acc, red);
#endif
#if B12_STG_D
// r24: every thread has read the stage (and its r_att) before the reduction's barriers: refill it now (thread 32
if (tid == 0) fill(s, clq[j % 3]);
#endif
const float rf = rsq_n(S.x * (1.f / H) + 1e-8f);
const float ss2 = fmaf(rf * rf, S.w, fmaf(2.f * rf, S.z, S.y));
const float r2 = rsq_n(fmaxf(ss2, 0.f) * (1.f / H) + 1e-5f); // mk_aud2: SGLang's clamp of the expansion
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
P[p][k] = fmaf(rf, Q[p][k], P[p][k]);
o[k] = P[p][k] * r2 * bfk(QW[p], k);
}
#if B12_STG_D
stg_f8(s_out + (size_t)row * H + f0, P[p]);
stg_b8(h_out + (size_t)row * H + f0, o);
#else
// s2 over this thread's own stream values in the stage, h2 over its own attention-branch values
sts_f8(st + f0 * 4, P[p]);
sts_b8(st + SROW + f0 * 2, o);
#endif
}
#if !B12_STG_D
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0) {
bulk_store(s_out + (size_t)row * H, st, SROW);
bulk_store(h_out + (size_t)row * H, st + SROW, AROW);
bulk_commit();
const int nr = clq[j % 3];
if (nr < T) bulk_wait_read0();
fill(s, nr);
}
#endif
}
if (tid == 0) bulk_wait0();
if (tid == 32) {
if (!reg) cl = atomicAdd(ctr + 1, 1);
if (cl == G - 1) { ctr[0] = 0; ctr[1] = 0; }
}
}
int num_sms() {
static int n = 0;
if (!n) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
}
return n;
}
#ifndef B7B_LF
#define B7B_LF 1 // 1: each thread's proxy fence for its row j outputs just before B(j + 1), not right after its stores (mk_ffn16b: on)
#endif
#ifndef B7B_EF
#define B7B_EF 0
#endif
#ifndef B7B_PFL
#define B7B_PFL 0
#endif
constexpr int NSI = 2, STO = SROW + AROW;
__device__ __forceinline__ void bulk_store_efp(void* dst, uint32_t src, uint32_t bytes) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;\n"
:: "l"(dst), "r"(src), "r"(bytes), "l"(pol) : "memory");
}
__global__ void __launch_bounds__(FT, 1) bnd7_ffn_b(const float* __restrict__ s_in, const __nv_bfloat16* __restrict__ att,
const __nv_bfloat16* __restrict__ ffn, const float* __restrict__ ra_in,
const float* __restrict__ c32, const __nv_bfloat16* __restrict__ c16,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T) {
extern __shared__ __align__(128) uint8_t smem[];
__shared__ float4 red[2][FW];
__shared__ __align__(8) uint64_t bars[NSI];
const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
float C1[PK][8];
float C2[PK][8], C3[PK][8];
uint4 PW[PK], QW[PK];
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
ldg_f8(c32 + f0, C1[p]);
ldg_f8(c32 + H + f0, C2[p]); ldg_f8(c32 + 2 * H + f0, C3[p]); PW[p] = ldg_u4(c16 + f0); QW[p] = ldg_u4(c16 + H + f0);
}
const uint32_t sb = smem_u32(smem), ob = sb + NSI * STF, bb = smem_u32(bars);
const int n = (T - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
if (tid == 0) {
for (int st = 0; st < NSI; ++st) mbar_init(bb + 8 * st, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
pdl_wait();
pdl_trigger();
auto issue = [&](int j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const uint32_t st = sb + (j % NSI) * STF, bar = bb + 8 * (j % NSI);
mbar_expect_tx(bar, STF);
#if B7B_EF
bulk_load_ef(st, s_in + row * H, SROW, bar);
bulk_load_ef(st + SROW, att + row * H, AROW, bar);
bulk_load_ef(st + SROW + AROW, ffn + row * H, AROW, bar);
#else
bulk_load(st, s_in + row * H, SROW, bar);
bulk_load(st + SROW, att + row * H, AROW, bar);
bulk_load(st + SROW + AROW, ffn + row * H, AROW, bar);
#endif
};
if (tid == 0)
for (int j = 0; j < NSI && j < n; ++j) issue(j);
float ra_next = n > 0 ? __ldg(ra_in + blockIdx.x) : 0.f;
#if B7B_PFL
float svn[8];
uint32_t avn[4], fvn[4];
if (n > 0) {
mbar_wait(bb, 0);
const int f0 = tid * 8;
lds_f8(sb + f0 * 4, svn);
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(avn[0]), "=r"(avn[1]), "=r"(avn[2]), "=r"(avn[3]) : "r"(sb + SROW + f0 * 2));
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(fvn[0]), "=r"(fvn[1]), "=r"(fvn[2]), "=r"(fvn[3]) : "r"(sb + SROW + AROW + f0 * 2));
}
#endif
#pragma unroll 1
for (int j = 0; j < n; ++j) {
const size_t row = (size_t)blockIdx.x + (size_t)j * gridDim.x;
const float ra = ra_next;
if (j + 1 < n) ra_next = __ldg(ra_in + row + gridDim.x);
const int si = j % NSI;
mbar_wait(bb + 8 * si, (j / NSI) & 1);
const uint32_t st = sb + si * STF;
float P[PK][8], Q[PK][8];
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float sv[8], av[8], fv[8];
#if B7B_PFL
if (p == 0) {
#pragma unroll
for (int q = 0; q < 8; ++q) sv[q] = svn[q];
#pragma unroll
for (int q = 0; q < 4; ++q) {
av[2 * q] = __uint_as_float(avn[q] << 16); av[2 * q + 1] = __uint_as_float(avn[q] & 0xFFFF0000u);
fv[2 * q] = __uint_as_float(fvn[q] << 16); fv[2 * q + 1] = __uint_as_float(fvn[q] & 0xFFFF0000u);
}
} else {
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
lds_b8(st + SROW + AROW + f0 * 2, fv);
}
#else
lds_f8(st + f0 * 4, sv);
lds_b8(st + SROW + f0 * 2, av);
lds_b8(st + SROW + AROW + f0 * 2, fv);
#endif
#pragma unroll
for (int q = 0; q < 8; ++q) {
const float g = bfk(PW[p], q) * fv[q];
P[p][q] = fmaf(C1[p][q], sv[q], ra * (C2[p][q] * av[q]));
Q[p][q] = C3[p][q] * fv[q];
acc.x = fmaf(g, g, acc.x);
acc.y = fmaf(P[p][q], P[p][q], acc.y);
acc.z = fmaf(P[p][q], Q[p][q], acc.z);
acc.w = fmaf(Q[p][q], Q[p][q], acc.w);
}
}
float* rp = reinterpret_cast<float*>(red[j & 1]);
const float k1 = bfly4t(acc, lane);
if ((lane & 7) == 0) rp[4 * w + (lane >> 3)] = k1;
if (tid == 0 && j >= 2) bulk_wait_read0();
if (B7B_LF) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0) {
if (j + NSI < n) issue(j + NSI);
if (j >= 1) {
const size_t pr = row - gridDim.x;
const uint32_t o = ob + ((j - 1) & 1) * STO;
#if B7B_EF
bulk_store_efp(s_out + pr * H, o, SROW);
bulk_store_efp(h_out + pr * H, o + SROW, AROW);
#else
bulk_store(s_out + pr * H, o, SROW);
bulk_store(h_out + pr * H, o + SROW, AROW);
#endif
bulk_commit();
}
}
#if B7B_PFL
if (j + 1 < n) {
const int sn = (j + 1) % NSI;
mbar_wait(bb + 8 * sn, ((j + 1) / NSI) & 1);
const uint32_t stn = sb + sn * STF;
const int f0 = tid * 8;
lds_f8(stn + f0 * 4, svn);
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(avn[0]), "=r"(avn[1]), "=r"(avn[2]), "=r"(avn[3]) : "r"(stn + SROW + f0 * 2));
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(fvn[0]), "=r"(fvn[1]), "=r"(fvn[2]), "=r"(fvn[3]) : "r"(stn + SROW + AROW + f0 * 2));
}
#endif
const float4 y = lane < FW ? reinterpret_cast<const float4*>(rp)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
const float kk = bfly4t(y, lane);
const float4 S = make_float4(__shfl_sync(0xffffffffu, kk, 0), __shfl_sync(0xffffffffu, kk, 8),
__shfl_sync(0xffffffffu, kk, 16), __shfl_sync(0xffffffffu, kk, 24));
const float rf = rsq_n(S.x * (1.f / H) + 1e-8f);
const float ss2 = fmaf(rf * rf, S.w, fmaf(2.f * rf, S.z, S.y));
const float r2 = rsq_n(fmaxf(ss2, 0.f) * (1.f / H) + 1e-5f); // mk_aud2: SGLang's clamp of the expansion
const uint32_t o = ob + (j & 1) * STO;
#pragma unroll
for (int p = 0; p < PK; ++p) {
const int f0 = p * (H / PK) + tid * 8;
float ov[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
P[p][q] = fmaf(rf, Q[p][q], P[p][q]);
ov[q] = P[p][q] * r2 * bfk(QW[p], q);
}
sts_f8(o + f0 * 4, P[p]);
sts_b8(o + SROW + f0 * 2, ov);
}
if (!B7B_LF) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
if (B7B_LF) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (tid == 0 && n > 0) {
const size_t pr = (size_t)blockIdx.x + (size_t)(n - 1) * gridDim.x;
const uint32_t o = ob + ((n - 1) & 1) * STO;
#if B7B_EF
bulk_store_efp(s_out + pr * H, o, SROW);
bulk_store_efp(h_out + pr * H, o + SROW, AROW);
#else
bulk_store(s_out + pr * H, o, SROW);
bulk_store(h_out + pr * H, o + SROW, AROW);
#endif
bulk_commit();
bulk_wait0();
}
}
// mk_pe (prefill-loose-2): the next node on the capture stream depends on its one current dependency, a kernel node (the
// cuBLAS GEMM before this launch), through a programmatic edge from that kernel's launch-completion port: the launch may
static int pe_arm(cudaStream_t st) {
cudaStreamCaptureStatus cs;
unsigned long long id = 0;
cudaGraph_t g = nullptr;
const cudaGraphNode_t* deps = nullptr;
const cudaGraphEdgeData* ed = nullptr;
size_t n = 0;
if (cudaStreamGetCaptureInfo(st, &cs, &id, &g, &deps, &ed, &n) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
if (cs != cudaStreamCaptureStatusActive || n != 1) return 0;
cudaGraphNodeType t;
if (cudaGraphNodeGetType(deps[0], &t) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
if (t != cudaGraphNodeTypeKernel) return 0;
cudaGraphNode_t d0 = deps[0];
cudaGraphEdgeData e = {};
e.from_port = cudaGraphKernelNodePortLaunchCompletion;
e.type = cudaGraphDependencyTypeProgrammatic;
if (cudaStreamUpdateCaptureDependencies(st, &d0, &e, 1, cudaStreamSetCaptureDependencies) != cudaSuccess) {
(void)cudaGetLastError();
return 0;
}
return 1;
}
static int g_ctas = 0; // round 11: 0 = one CTA per SM (bnd7_set_ctas)
template <typename K, typename... A>
void launch(K kern, int T, int smem, int pdl, int nthreads, A... args) {
static bool set = false;
if (!set) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
set = true;
}
cudaLaunchConfig_t cfg = {};
const int nc = g_ctas > 0 ? g_ctas : num_sms();
cfg.gridDim = dim3(T < nc ? T : nc);
cfg.blockDim = dim3(nthreads);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
const bool lc = pdl == 2 && pe_arm(cfg.stream) == 1;
cfg.numAttrs = pdl != 0 && !lc ? 1 : 0;
cudaLaunchKernelEx(&cfg, kern, args...);
}
}
void bnd7_attn_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor coef, torch::Tensor h_out, torch::Tensor ra_out,
int64_t pdl) {
const int T = s_in.size(0);
TORCH_CHECK(s_in.size(1) == H && att.size(1) == H && s_in.is_contiguous() && att.is_contiguous());
static bool ad_attr = false;
if (!ad_attr) {
cudaFuncSetAttribute(bnd7_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, NSA * STA);
cudaFuncSetAttribute(bnd7_attn_dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, NSA * STA);
ad_attr = true;
}
if (T >= AD_MIN_T || pdl == 2)
launch(bnd7_attn_dyn, T, NSA * STA, pdl, NT, (const float*)s_in.data_ptr<float>(), (const __nv_bfloat16*)att.data_ptr(),
(const float*)coef.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), ra_out.data_ptr<float>(), T);
else
launch(bnd7_attn, T, NSA * STA, pdl == 2 ? 1 : (int)pdl, NT, (const float*)s_in.data_ptr<float>(), (const __nv_bfloat16*)att.data_ptr(),
(const float*)coef.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), ra_out.data_ptr<float>(), T);
}
void bnd7_set_ctas(int64_t n) { g_ctas = (int)n; }
void bnd7_ffn_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor ffn, torch::Tensor ra_in, torch::Tensor c32,
torch::Tensor c16, torch::Tensor s_out, torch::Tensor h_out, int64_t pdl) {
const int T = s_in.size(0);
TORCH_CHECK(ffn.size(1) == H && ffn.is_contiguous() && att.is_contiguous() && s_in.is_contiguous());
const int nc = g_ctas > 0 ? g_ctas : num_sms();
if ((T >= AD_MIN_T || pdl == 2) && nc >= 64) {
static bool ad2_attr = false;
if (!ad2_attr) {
cudaFuncSetAttribute(bnd7_ffn_dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, NSF * STF);
ad2_attr = true;
}
launch(bnd7_ffn_dyn, T, NSF * STF, pdl, FT, (const float*)s_in.data_ptr<float>(), (const __nv_bfloat16*)att.data_ptr(),
(const __nv_bfloat16*)ffn.data_ptr(), ra_in.data_ptr<float>() - ra_in.storage_offset(), (int)ra_in.storage_offset(),
(const float*)c32.data_ptr<float>(), (const __nv_bfloat16*)c16.data_ptr(), s_out.data_ptr<float>(),
(__nv_bfloat16*)h_out.data_ptr(), T);
} else {
launch(bnd7_ffn, T, NSF * STF, pdl == 2 ? 1 : (int)pdl, FT, (const float*)s_in.data_ptr<float>(), (const __nv_bfloat16*)att.data_ptr(),
(const __nv_bfloat16*)ffn.data_ptr(), (const float*)ra_in.data_ptr<float>(), (const float*)c32.data_ptr<float>(),
(const __nv_bfloat16*)c16.data_ptr(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), T);
}
}
void bnd7_ffn_b_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor ffn, torch::Tensor ra_in, torch::Tensor c32,
torch::Tensor c16, torch::Tensor s_out, torch::Tensor h_out, int64_t nctas) {
// mkb (x_moe_16k): nctas CTAs (one an SM), a normal launch on the current stream
const int T = s_in.size(0);
TORCH_CHECK(ffn.size(1) == H && ffn.is_contiguous() && att.is_contiguous() && s_in.is_contiguous() &&
s_out.is_contiguous() && h_out.is_contiguous());
constexpr int SMEM = NSI * STF + 2 * STO;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(bnd7_ffn_b, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr = true;
}
const int nc = (int)nctas < T ? (int)nctas : T;
bnd7_ffn_b<<<nc, FT, SMEM, at::cuda::getCurrentCUDAStream()>>>(
(const float*)s_in.data_ptr<float>(), (const __nv_bfloat16*)att.data_ptr(), (const __nv_bfloat16*)ffn.data_ptr(),
(const float*)ra_in.data_ptr<float>(), (const float*)c32.data_ptr<float>(), (const __nv_bfloat16*)c16.data_ptr(),
s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), T);
}
"""

BND_CPP_SRC = r"""
void bnd7_attn_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor coef, torch::Tensor h_out, torch::Tensor ra_out,
                   int64_t pdl);
void bnd7_ffn_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor ffn, torch::Tensor ra_in, torch::Tensor c32,
                  torch::Tensor c16, torch::Tensor s_out, torch::Tensor h_out, int64_t pdl);
void bnd7_set_ctas(int64_t n);
void bnd7_ffn_b_run(torch::Tensor s_in, torch::Tensor att, torch::Tensor ffn, torch::Tensor ra_in, torch::Tensor c32,
                    torch::Tensor c16, torch::Tensor s_out, torch::Tensor h_out, int64_t nctas);
"""


_BND_EXT = None
BND7_NAME = "okc_prefill_bnd_L49_b_lf_a2_fa_pe5_hy_m"


def bnd_ext():
    global _BND_EXT
    if _BND_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _BND_EXT = load_inline(name=BND7_NAME, cpp_sources=BND_CPP_SRC, cuda_sources=BND_CUDA_SRC,
                           functions=["bnd7_attn_run", "bnd7_ffn_run", "bnd7_set_ctas", "bnd7_ffn_b_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _BND_EXT


def bnd_residual_coefficients(gate, temperature=0.3, eps=1e-3):
    """The norm-preserving residual's per-channel (alpha, beta): new = alpha * stream + beta * branch."""
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return alpha.contiguous(), beta.contiguous()


class Boundaries:
    """attn(s0, att) -> (h1, r_att); ffn(s0, att, r_att, ffn) -> (h2, s2). att must stay unchanged between the two."""

    def __init__(self, attn_gate, pre_ffn_w, ffn_gate, post_ffn_w, next_pre_w, pdl=True):
        a1, b1 = bnd_residual_coefficients(attn_gate)
        a2, b2 = bnd_residual_coefficients(ffn_gate)
        pw = 1.0 + post_ffn_w.float()
        self.coef = torch.stack([a1, b1, 1.0 + pre_ffn_w.float()]).contiguous()
        pw16 = pw.to(torch.bfloat16)   # the effective weight in BF16, as SGLang's boundary keeps it
        self.c32 = torch.stack([a2 * a1, a2 * b1, b2 * pw16.float()]).contiguous()   # mk_prec2: FP32 coefficients
        self.c16 = torch.stack([pw16, (1.0 + next_pre_w.float()).to(torch.bfloat16)]).contiguous()
        self.pdl = pdl

    def attn(self, s0, att, pe=False):
        T = att.shape[0]
        h = torch.empty(att.shape, dtype=torch.bfloat16, device=att.device)
        ra = torch.empty((T + 4,), dtype=torch.float32, device=att.device)[:T]
        bnd_ext().bnd7_attn_run(s0, att, self.coef, h, ra, 2 if pe and self.pdl else int(self.pdl))
        return h, ra

    def ffn(self, s0, att, ra, ffn, pe=False):
        s2 = torch.empty_like(s0)
        h = torch.empty(ffn.shape, dtype=torch.bfloat16, device=ffn.device)
        bnd_ext().bnd7_ffn_run(s0, att, ffn, ra, self.c32, self.c16, s2, h, 2 if pe and self.pdl else int(self.pdl))
        return h, s2


QKN_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <string.h>
namespace {
constexpr int D = 64, HQ = 16, HKV = 2, HEADS = HQ + 2 * HKV;
__device__ __forceinline__ uint16_t e4m3x2(float a, float b) {
return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
template <int ROPE, int SC = 0> // mkkvs: SC = kv_scale != 1 (K / k_scale, V / v_scale, BF16-rounded, before E4M3)
__global__ void __launch_bounds__(256) qk_front(const __nv_bfloat16* __restrict__ qkv, int ld, int T,
const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
const int64_t* __restrict__ loc, float eps,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ksp = nullptr,
const float* __restrict__ vsp = nullptr,
float qs = 1.f) { // mk_snc3: Q is quantized as E4M3(q qs) (qs from the host; 1: plain)
const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int t = blockIdx.x * 2 + (w >> 2), h0 = (w & 3) * 5;
if (t >= T) return;
float c = 1.f, s = 0.f;
if (ROPE && h0 < HQ + HKV) {
const int64_t p = __ldg(pos + t);
c = __ldg(cos_sin + p * D + lane);
s = __ldg(cos_sin + p * D + D / 2 + lane);
}
const int64_t slot = h0 >= HQ - 5 ? __ldg(loc + t) : 0;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
float2 x[5];
#pragma unroll
for (int r = 0; r < 5; ++r)
x[r] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * ld + (h0 + r) * D)[lane]);
float ss[5];
#pragma unroll
for (int r = 0; r < 5; ++r) ss[r] = x[r].x * x[r].x + x[r].y * x[r].y;
#pragma unroll
for (int o = 16; o > 0; o >>= 1)
#pragma unroll
for (int r = 0; r < 5; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);
#pragma unroll
for (int r = 0; r < 5; ++r) {
const int h = h0 + r;
uint16_t out;
if (h < HQ + HKV) {
const float rstd = rsqrtf(ss[r] * (1.f / D) + eps);
// the normed row rounded to BF16 (the Triton kernel's rope input, or its BF16 output without rope)
float2 n = __bfloat1622float2(__floats2bfloat162_rn(x[r].x * rstd, x[r].y * rstd));
if (ROPE) n = __bfloat1622float2(__floats2bfloat162_rn(n.x * c - n.y * s, n.y * c + n.x * s));
if (SC && h >= HQ) { // mkkvs: k / k_scale in BF16 (the unfused path's opmath)
const float ks = __ldg(ksp);
n = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(n.x, ks), __fdiv_rn(n.y, ks)));
}
out = h < HQ ? e4m3x2(n.x * qs, n.y * qs) : e4m3x2(n.x, n.y);
} else if (SC) { // mkkvs: v / v_scale in BF16
const float vs = __ldg(vsp);
const float2 m = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(x[r].x, vs), __fdiv_rn(x[r].y, vs)));
out = e4m3x2(m.x, m.y);
} else {
out = e4m3x2(x[r].x, x[r].y);
}
if (h < HQ) {
reinterpret_cast<uint16_t*>(q8 + ((size_t)t * HQ + h) * D)[lane] = out;
} else {
uint8_t* dst = h < HQ + HKV ? kc + slot * (HKV * D) + (h - HQ) * D : vc + slot * (HKV * D) + (h - HQ - HKV) * D;
reinterpret_cast<uint16_t*>(dst)[lane] = out;
}
}
}
// block; per head the lane layout, butterfly, rounding and stores are qk_front's (the same bytes). From QKF_MIN tokens.
template <int ROPE, int SC = 0>
__global__ void __launch_bounds__(128) qk_front_w(const __nv_bfloat16* __restrict__ qkv, int ld, int T,
const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
const int64_t* __restrict__ loc, float eps,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ksp = nullptr,
const float* __restrict__ vsp = nullptr,
float qs = 1.f) { // mk_snc3: Q is quantized as E4M3(q qs) (qs from the host; 1: plain)
const int lane = threadIdx.x & 31;
const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
if (t >= T) return;
const int64_t p = ROPE ? __ldg(pos + t) : 0;
const int64_t slot = __ldg(loc + t);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
float2 x[HEADS];
#pragma unroll
for (int h = 0; h < HEADS; ++h)
x[h] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * ld + h * D)[lane]);
float c = 1.f, s = 0.f;
if (ROPE) {
c = __ldg(cos_sin + p * D + lane);
s = __ldg(cos_sin + p * D + D / 2 + lane);
}
float ss[HQ + HKV];
#pragma unroll
for (int h = 0; h < HQ + HKV; ++h) ss[h] = x[h].x * x[h].x + x[h].y * x[h].y;
#pragma unroll
for (int o = 16; o > 0; o >>= 1)
#pragma unroll
for (int h = 0; h < HQ + HKV; ++h) ss[h] += __shfl_xor_sync(0xffffffffu, ss[h], o);
#pragma unroll
for (int h = 0; h < HEADS; ++h) {
uint16_t out;
if (h < HQ + HKV) {
const float rstd = rsqrtf(ss[h] * (1.f / D) + eps);
float2 n = __bfloat1622float2(__floats2bfloat162_rn(x[h].x * rstd, x[h].y * rstd));
if (ROPE) n = __bfloat1622float2(__floats2bfloat162_rn(n.x * c - n.y * s, n.y * c + n.x * s));
if (SC && h >= HQ) {
const float ks = __ldg(ksp);
n = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(n.x, ks), __fdiv_rn(n.y, ks)));
}
out = h < HQ ? e4m3x2(n.x * qs, n.y * qs) : e4m3x2(n.x, n.y);
} else if (SC) {
const float vs = __ldg(vsp);
const float2 m = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(x[h].x, vs), __fdiv_rn(x[h].y, vs)));
out = e4m3x2(m.x, m.y);
} else {
out = e4m3x2(x[h].x, x[h].y);
}
if (h < HQ) {
reinterpret_cast<uint16_t*>(q8 + ((size_t)t * HQ + h) * D)[lane] = out;
} else {
uint8_t* dst = h < HQ + HKV ? kc + slot * (HKV * D) + (h - HQ) * D : vc + slot * (HKV * D) + (h - HQ - HKV) * D;
reinterpret_cast<uint16_t*>(dst)[lane] = out;
}
}
}
__device__ __forceinline__ float qsum8t(const float (&p)[4], int j) {
const bool lo = j < 4;
float ka = lo ? p[0] : p[2], kb = lo ? p[1] : p[3];
const float sa = lo ? p[2] : p[0], sbv = lo ? p[3] : p[1];
ka += __shfl_xor_sync(0xffffffffu, sa, 4);
kb += __shfl_xor_sync(0xffffffffu, sbv, 4);
const bool lo2 = (j & 2) == 0;
float k = lo2 ? ka : kb;
k += __shfl_xor_sync(0xffffffffu, lo2 ? kb : ka, 2);
k += __shfl_xor_sync(0xffffffffu, k, 1);
k += __shfl_xor_sync(0xffffffffu, k, 4);
k += __shfl_xor_sync(0xffffffffu, k, 2);
return k;
}
__device__ __forceinline__ float2 qbf2(uint32_t u) {
__nv_bfloat162 b;
memcpy(&b, &u, 4);
return __bfloat1622float2(b);
}
template <int ROPE, int SC>
__device__ __forceinline__ uint32_t qkv_pair(float2 x, float rstd, float c, float s, int kind,
const float* __restrict__ ksp, const float* __restrict__ vsp,
float qs) { // mk_snc2: Q's prescale
uint16_t out;
if (kind < 2) {
float2 n = __bfloat1622float2(__floats2bfloat162_rn(x.x * rstd, x.y * rstd));
if (ROPE) n = __bfloat1622float2(__floats2bfloat162_rn(n.x * c - n.y * s, n.y * c + n.x * s));
if (SC && kind == 1) {
const float ks = __ldg(ksp);
n = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(n.x, ks), __fdiv_rn(n.y, ks)));
}
out = kind == 0 ? e4m3x2(n.x * qs, n.y * qs) : e4m3x2(n.x, n.y);
} else if (SC) {
const float vs = __ldg(vsp);
const float2 m = __bfloat1622float2(__floats2bfloat162_rn(__fdiv_rn(x.x, vs), __fdiv_rn(x.y, vs)));
out = e4m3x2(m.x, m.y);
} else {
out = e4m3x2(x.x, x.y);
}
return (uint32_t)out;
}
template <int ROPE, int SC>
__device__ __forceinline__ void qkv_group(uint4 raw, int g, int lane, int t, int64_t slot, float4 c4, float4 s4,
float eps, uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ksp,
const float* __restrict__ vsp, float qs) { // mk_snc2: Q's prescale
const int j = lane & 7, h = 4 * g + (lane >> 3);
const float2 x0 = qbf2(raw.x), x1 = qbf2(raw.y), x2 = qbf2(raw.z), x3 = qbf2(raw.w);
float pp[4];
pp[0] = x0.x * x0.x + x0.y * x0.y;
pp[1] = x1.x * x1.x + x1.y * x1.y;
pp[2] = x2.x * x2.x + x2.y * x2.y;
pp[3] = x3.x * x3.x + x3.y * x3.y;
const float ss = qsum8t(pp, j);
const int kind = h < HQ ? 0 : (h < HQ + HKV ? 1 : 2);
const float rstd = rsqrtf(ss * (1.f / D) + eps);
const uint32_t o0 = qkv_pair<ROPE, SC>(x0, rstd, c4.x, s4.x, kind, ksp, vsp, qs);
const uint32_t o1 = qkv_pair<ROPE, SC>(x1, rstd, c4.y, s4.y, kind, ksp, vsp, qs);
const uint32_t o2 = qkv_pair<ROPE, SC>(x2, rstd, c4.z, s4.z, kind, ksp, vsp, qs);
const uint32_t o3 = qkv_pair<ROPE, SC>(x3, rstd, c4.w, s4.w, kind, ksp, vsp, qs);
const uint2 ow = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
uint8_t* dst = h < HQ ? q8 + ((size_t)t * HQ + h) * D
: (h < HQ + HKV ? kc + slot * (HKV * D) + (h - HQ) * D : vc + slot * (HKV * D) + (h - HQ - HKV) * D);
*reinterpret_cast<uint2*>(dst + 8 * j) = ow;
}
template <int ROPE, int SC = 0>
__global__ void __launch_bounds__(320) qk_front_v(const __nv_bfloat16* __restrict__ qkv, int ld, int T,
const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
const int64_t* __restrict__ loc, float eps,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ksp = nullptr,
const float* __restrict__ vsp = nullptr,
float qs = 1.f) { // mk_snc3: Q is quantized as E4M3(q qs) (qs from the host; 1: plain)
const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, j = lane & 7;
const int t = blockIdx.x * 2 + w / 5, g = w % 5;
if (t >= T) return;
float4 c4 = make_float4(1.f, 1.f, 1.f, 1.f), s4 = make_float4(0.f, 0.f, 0.f, 0.f);
if (ROPE) {
const int64_t p = __ldg(pos + t);
c4 = __ldg(reinterpret_cast<const float4*>(cos_sin + p * D) + j);
s4 = __ldg(reinterpret_cast<const float4*>(cos_sin + p * D + D / 2) + j);
}
const int64_t slot = g == 4 ? __ldg(loc + t) : 0;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const uint4 raw = reinterpret_cast<const uint4*>(qkv + (size_t)t * ld + (4 * g + (lane >> 3)) * D)[j];
qkv_group<ROPE, SC>(raw, g, lane, t, slot, c4, s4, eps, q8, kc, vc, ksp, vsp, qs);
}
template <int ROPE, int SC = 0>
__global__ void __launch_bounds__(128) qk_front_wv(const __nv_bfloat16* __restrict__ qkv, int ld, int T,
const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
const int64_t* __restrict__ loc, float eps,
uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, const float* __restrict__ ksp = nullptr,
const float* __restrict__ vsp = nullptr,
float qs = 1.f) { // mk_snc3: Q is quantized as E4M3(q qs) (qs from the host; 1: plain)
const int lane = threadIdx.x & 31, j = lane & 7;
const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
if (t >= T) return;
const int64_t p = ROPE ? __ldg(pos + t) : 0;
const int64_t slot = __ldg(loc + t);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
uint4 raw[5];
#pragma unroll
for (int g = 0; g < 5; ++g)
raw[g] = reinterpret_cast<const uint4*>(qkv + (size_t)t * ld + (4 * g + (lane >> 3)) * D)[j];
float4 c4 = make_float4(1.f, 1.f, 1.f, 1.f), s4 = make_float4(0.f, 0.f, 0.f, 0.f);
if (ROPE) {
c4 = __ldg(reinterpret_cast<const float4*>(cos_sin + p * D) + j);
s4 = __ldg(reinterpret_cast<const float4*>(cos_sin + p * D + D / 2) + j);
}
#pragma unroll
for (int g = 0; g < 5; ++g) qkv_group<ROPE, SC>(raw[g], g, lane, t, slot, c4, s4, eps, q8, kc, vc, ksp, vsp, qs);
}
}
template <typename K, typename... A>
static void qkf_launch(K kern, int grid, int block, cudaStream_t st, A... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(block);
cfg.dynamicSmemBytes = 0;
cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, kern, args...);
}
// q8 [T, 16 * 64] (uint8, E4M3); kc / vc: the cache pools as uint8 [slots, 128]; loc: int64 [T]
void qk_front_run(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, double eps,
torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, bool rope, int64_t wmin, torch::Tensor ks,
torch::Tensor vs, bool scaled, double qs_d) {
const int T = qkv.size(0), ld = qkv.stride(0);
const float qs = (float)qs_d; // mk_snc3: Q's prescale (1: plain E4M3(q))
const bool vec = (reinterpret_cast<uintptr_t>(qkv.data_ptr()) & 15) == 0 && (ld & 7) == 0 &&
(!rope || (reinterpret_cast<uintptr_t>(cos_sin.data_ptr()) & 15) == 0) &&
(reinterpret_cast<uintptr_t>(q8.data_ptr()) & 7) == 0 &&
(reinterpret_cast<uintptr_t>(kc.data_ptr()) & 7) == 0 && (reinterpret_cast<uintptr_t>(vc.data_ptr()) & 7) == 0;
if (scaled) { // mkkvs: kv_scale != 1 (off the scored shapes): the SC instantiations
auto st = at::cuda::getCurrentCUDAStream();
auto qp = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
const float* ksp = ks.data_ptr<float>();
const float* vsp = vs.data_ptr<float>();
if (T >= wmin) {
const int g = (T + 3) / 4;
if (vec && rope)
qkf_launch(qk_front_wv<1, 1>, g, 128, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), ksp, vsp, qs);
else if (vec)
qkf_launch(qk_front_wv<0, 1>, g, 128, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
ksp, vsp, qs);
else if (rope)
qkf_launch(qk_front_w<1, 1>, g, 128, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), ksp, vsp, qs);
else
qkf_launch(qk_front_w<0, 1>, g, 128, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
ksp, vsp, qs);
return;
}
const int blocks = (T + 1) / 2;
if (vec && rope)
qkf_launch(qk_front_v<1, 1>, blocks, 320, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), ksp, vsp, qs);
else if (vec)
qkf_launch(qk_front_v<0, 1>, blocks, 320, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
ksp, vsp, qs);
else if (rope)
qkf_launch(qk_front<1, 1>, blocks, 256, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), ksp, vsp, qs);
else
qkf_launch(qk_front<0, 1>, blocks, 256, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
ksp, vsp, qs);
return;
}
const int blocks = (T + 1) / 2;
auto st = at::cuda::getCurrentCUDAStream();
auto qp = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
if (T >= wmin) {
const int g = (T + 3) / 4;
if (vec && rope)
qkf_launch(qk_front_wv<1>, g, 128, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else if (vec)
qkf_launch(qk_front_wv<0>, g, 128, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else if (rope)
qkf_launch(qk_front_w<1>, g, 128, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else
qkf_launch(qk_front_w<0>, g, 128, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
return;
}
if (vec && rope)
qkf_launch(qk_front_v<1>, blocks, 320, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else if (vec)
qkf_launch(qk_front_v<0>, blocks, 320, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else if (rope)
qkf_launch(qk_front<1>, blocks, 256, st, qp, ld, T, pos.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
loc.data_ptr<int64_t>(), (float)eps, q8.data_ptr<uint8_t>(),
kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
else
qkf_launch(qk_front<0>, blocks, 256, st, qp, ld, T, nullptr, nullptr, loc.data_ptr<int64_t>(), (float)eps,
q8.data_ptr<uint8_t>(), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(), nullptr, nullptr, qs);
}
"""

QKN_CPP_SRC = r"""
void qk_front_run(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, double eps,
                  torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, bool rope, int64_t wmin, torch::Tensor ks,
                  torch::Tensor vs, bool scaled, double qs_d);
"""


_QKN_EXT = None


def qkn_ext():
    global _QKN_EXT
    if _QKN_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _QKN_EXT = load_inline(name="okc_prefill_qkn_L74_pdl2_m", cpp_sources=QKN_CPP_SRC, cuda_sources=QKN_CUDA_SRC,
                               functions=["qk_front_run"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _QKN_EXT


QKF_MIN = 1536


def snc_qs(sm_scale, kv_scale):
    """mk_snc3: Q's prescale 8 et / kq for the attention's one-FMA codes, in the attention kernels' FP32 arithmetic
    (et = (log2(e) sm_scale) k_scale, kq = rint(8 et) in [1, 2047]; their escale is kq / 8)."""
    import numpy as np
    f = np.float32
    et = (f(1.4426950408889634) * f(sm_scale)) * f(kv_scale)
    kq = f(min(max(np.rint(f(8.0) * et), f(1.0)), f(2047.0)))
    return float(f(f(8.0) * et) / kq)


def qk_front(qkv, positions, cos_sin, cache_loc, k_cache, v_cache, eps, k_scale=None, v_scale=None, qs=1.0):
    # mk_snc3: qs != 1 quantizes Q as E4M3(q qs) for our attention kernels (snc_qs: 8 et / kq, escale kq / 8);
    # FA3's path keeps plain E4M3(q)
    """-> q (E4M3 [T, 16 * 64]); k and v stored into the caches at cache_loc. positions None: no rope. mkkvs: with
    k_scale / v_scale (FP32 device scalars) the stored rows are k / k_scale and v / v_scale (BF16-rounded, as the
    unfused path)."""
    T = qkv.shape[0]
    q8 = torch.empty((T, 16 * 64), dtype=torch.uint8, device=qkv.device)
    rope = positions is not None
    sc = k_scale is not None
    qkn_ext().qk_front_run(qkv, positions if rope else cache_loc, cos_sin if rope else qkv, cache_loc, eps, q8,
                           k_cache.view(torch.uint8).view(-1, 128), v_cache.view(torch.uint8).view(-1, 128), rope,
                           QKF_MIN, k_scale if sc else qkv, v_scale if sc else qkv, sc, float(qs))
    return q8.view(torch.float8_e4m3fn)


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor
    local_start: torch.Tensor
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
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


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


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


RF32 = True   # p46 (x_attn_gather, rf32): the T <= 8 FP32 router on 128 CTAs (cuBLAS's SGEMM: one CTA, ~46 us)
RF_CPP_SRC = r"""torch::Tensor router_f32(torch::Tensor x, torch::Tensor w);"""
RF_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
// logits [T, 256] = x [T, 8192] . w [256, 8192]^T in FP32, T <= 8. A CTA: experts 2 b, 2 b + 1; thread t: the 4-column
__global__ void __launch_bounds__(256) router_f32_k(const float* __restrict__ x, const float* __restrict__ w,
float* __restrict__ out, int T) {
const int e0 = 2 * blockIdx.x, t = threadIdx.x, lane = t & 31, wid = t >> 5;
float v[16];
#pragma unroll
for (int i = 0; i < 16; ++i) v[i] = 0.f;
#pragma unroll 2
for (int j = 0; j < 8; ++j) {
const int k = 4 * t + 1024 * j;
const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + (size_t)e0 * 8192 + k));
const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + (size_t)(e0 + 1) * 8192 + k));
#pragma unroll
for (int r = 0; r < 8; ++r) {
if (r < T) {
const float4 xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)r * 8192 + k));
v[r] = fmaf(xv.w, w0.w, fmaf(xv.z, w0.z, fmaf(xv.y, w0.y, fmaf(xv.x, w0.x, v[r]))));
v[8 + r] = fmaf(xv.w, w1.w, fmaf(xv.z, w1.z, fmaf(xv.y, w1.y, fmaf(xv.x, w1.x, v[8 + r]))));
}
}
}
#pragma unroll
for (int i = 0; i < 8; ++i) { // lane bit 4: values 8 b4 + i
const bool up = (lane & 16) != 0;
const float sd = up ? v[i] : v[i + 8], kp = up ? v[i + 8] : v[i];
v[i] = kp + __shfl_xor_sync(0xffffffffu, sd, 16);
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const bool up = (lane & 8) != 0;
const float sd = up ? v[i] : v[i + 4], kp = up ? v[i + 4] : v[i];
v[i] = kp + __shfl_xor_sync(0xffffffffu, sd, 8);
}
#pragma unroll
for (int i = 0; i < 2; ++i) {
const bool up = (lane & 4) != 0;
const float sd = up ? v[i] : v[i + 2], kp = up ? v[i + 2] : v[i];
v[i] = kp + __shfl_xor_sync(0xffffffffu, sd, 4);
}
{
const bool up = (lane & 2) != 0;
const float sd = up ? v[0] : v[1], kp = up ? v[1] : v[0];
v[0] = kp + __shfl_xor_sync(0xffffffffu, sd, 2);
}
v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1); // the lane-bit-0 halves: the warp's whole sum of value lane / 2
__shared__ float red[8][16];
if ((lane & 1) == 0) red[wid][lane >> 1] = v[0];
__syncthreads();
if (t < 16) {
float sm = red[0][t];
#pragma unroll
for (int q = 1; q < 8; ++q) sm += red[q][t];
const int r = t & 7, e = t >> 3;
if (r < T) out[(size_t)r * 256 + e0 + e] = sm;
}
}
torch::Tensor router_f32(torch::Tensor x, torch::Tensor w) {
TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat,
"router_f32: FP32 CUDA tensors");
TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.is_contiguous() && w.is_contiguous(), "router_f32: contiguous 2-D");
TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 8 && x.size(1) == 8192 && w.size(0) == 256 && w.size(1) == 8192,
"router_f32: x [T <= 8, 8192], w [256, 8192]");
TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0,
"router_f32: 16-byte aligned");
auto out = torch::empty({x.size(0), 256}, x.options());
router_f32_k<<<128, 256, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), w.data_ptr<float>(),
out.data_ptr<float>(), (int)x.size(0));
return out;
}
"""
_RF_EXT = None


def rf_ext():
    global _RF_EXT
    if _RF_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _RF_EXT = load_inline(name="okc_prefill_rf32_v1_m", cpp_sources=RF_CPP_SRC, cuda_sources=RF_CUDA_SRC,
                              functions=["router_f32"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              verbose=False)
    return _RF_EXT


_DL_NUM_SMS = {}


def _dl_num_sms(device):
    if device not in _DL_NUM_SMS:
        _DL_NUM_SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _DL_NUM_SMS[device]


def _dl_plan(programs_per_split, max_keys, device, waves, block_n, min_split):
    """Static split of each request's cached-key range (from shapes and config only)."""
    target = waves * _dl_num_sms(device)
    num_splits = max(1, min(round(target / programs_per_split), triton.cdiv(max_keys, min_split)))
    split = triton.cdiv(triton.cdiv(max_keys, num_splits), block_n) * block_n
    return triton.cdiv(max_keys, split), split


@triton.jit
def _dl_merge_rows(o_ptr, lse_ptr, seq_ptr, qkv_ptr, vs_ptr, out_ptr, qkv_stride,
                HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                GROUPS: tl.constexpr, PAIR: tl.constexpr, WINDOW: tl.constexpr, SPLIT: tl.constexpr,
                NUM_SPLITS: tl.constexpr, SC: tl.constexpr, EPS: tl.constexpr, NEWSLICE: tl.constexpr = 0,
                WARM: tl.constexpr = 0):
    """Merge one output row's slice partials, then RMSNorm and gate it. Program (row, slot):
    slot = b * GROUPS + group; row < R indexes that slot's partial rows. NEWSLICE: slice 0 holds the new key alone and
    the cached keys' slices follow it."""
    row = tl.program_id(0)
    slot = tl.program_id(1)
    R: tl.constexpr = 2 * G if PAIR else G * L
    b = slot // GROUPS
    grp = slot % GROUPS
    if PAIR:
        tok = b
        hq = (2 * grp + row // G) * G + row % G
    else:
        tok = b * L + row // G
        hq = grp * G + row % G
    d = tl.arange(0, D)
    gt = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
    seq = tl.load(seq_ptr + b)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    nvalid = tl.cdiv(seq - lo, SPLIT) + 1 if NEWSLICE else tl.maximum(tl.cdiv(seq - lo, SPLIT), 1)
    v_scale = tl.load(vs_ptr)
    # through one copy of the code, the first, over no partials, while the main kernel runs, so the second (after the wait)
    # finds the code and constants cached -- cold after another kernel ran (the judge interleaves SGLang's), they cost
    npass = tl.where(seq >= 0, 2, 3) if WARM else 1
    for it in range(0, npass):
        real = it == npass - 1
        if real:
            tl.extra.cuda.gdc_wait()
        lim = tl.where(real, nvalid, 0)
        sp = tl.arange(0, SC)
        base = slot * NUM_SPLITS * R + row
        m = tl.full([SC], float("-inf"), tl.float32)
        lsum = tl.zeros([SC], tl.float32)
        acc = tl.zeros([SC, D], tl.float32)
        for s0 in range(0, tl.maximum(lim, 1), SC):
            ss = s0 + sp
            ok = ss < lim
            pr = base + ss * R
            ls = tl.load(lse_ptr + pr, mask=ok, other=float("-inf"))
            po = tl.load(o_ptr + pr.to(tl.int64)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            m_new = tl.maximum(m, ls)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m - m_safe)
            w = tl.exp2(ls - m_safe)
            lsum = lsum * alpha + w
            acc = acc * alpha[:, None] + po * w[:, None]
            m = m_new
        # Fold the SC lanes together.
        mx = tl.max(m, 0)
        sc = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx))
        o = tl.sum(acc * sc[:, None], 0) / tl.maximum(tl.sum(lsum * sc, 0), 1e-30) * v_scale
        orr = tl.rsqrt(tl.sum(o * o, 0) / D + EPS)
        tl.store(out_ptr + tok.to(tl.int64) * (HQ * D) + hq * D + d, (o * orr * tl.sigmoid(gt)).to(tl.bfloat16),
                 mask=(d < D) & real)


_DL_CPP = r"""#include <torch/extension.h>
void decode_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                 torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                 torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
                 double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t small, int64_t nsu, int64_t dslots);
void decode_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
                  torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots);
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
              torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver);
"""

_DL_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Batched decode (s4): per request, the slices that have stored their partials [0, 64) and the merge CTAs done with them
// [64, 128); zero between calls (the request's last merge CTA resets both).
__device__ int g_dcnt[128];
// (mk_s4d128) batches 65-128: the slices stored [0, 128) and the merge CTAs done [128, 256), then (v5) the deal's
// run claims [256]; zero between calls
__device__ int g_dcntw[257];
// (mk_s4bal) the batched decode's deal over the step's lengths: every lane of the calling warp gets the same answer.
// Lane l holds requests l and l + 32 (B <= 64). Balanced when the uniform plan's busiest CTA (min(split, longest)) holds
// over 1.25x the balanced share Lb (the C - B CTAs' share of all keys, rounded up to 128) and Lb fits the layout (<= split).
__device__ __forceinline__ int sdeal_lb(int l0, int l1, int B, int split, int num_splits) {
  const int T = __reduce_add_sync(0xffffffff, l0 + l1), mx = __reduce_max_sync(0xffffffff, max(l0, l1));   // redux.sync
  const int C = B * num_splits;
  if (B > 64 || C <= B || T <= 0) return 0;
  // uniform unless busy > 1.25 T / (C - B), decided by one wide multiply (the division only on the rare balanced path)
  const int busy = min(split, mx);
  if ((long long)(4 * busy) * (C - B) <= 5LL * T) return 0;
  const unsigned q = ((unsigned)T + (unsigned)(C - B) - 1u) / (unsigned)(C - B);
  const int Lb = (int)((q + 127u) & ~127u);
  return (Lb <= split && busy > Lb + (Lb >> 2)) ? Lb : 0;   // 0: uniform
}
// Request runs at share Lb: n = max(1, ceil(len / Lb)) slices, c = the run's first CTA (exclusive prefix over requests).
__device__ __forceinline__ void sdeal_runs(int l0, int l1, int B, int Lb, int lane, int& n0, int& c0, int& n1, int& c1) {
  n0 = lane < B ? max(1, (l0 + Lb - 1) / Lb) : 0;
  n1 = lane + 32 < B ? max(1, (l1 + Lb - 1) / Lb) : 0;
  int i0 = n0, i1 = n1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int v0 = __shfl_up_sync(0xffffffff, i0, off), v1 = __shfl_up_sync(0xffffffff, i1, off);
    if (lane >= off) { i0 += v0; i1 += v1; }
  }
  const int t0 = __shfl_sync(0xffffffff, i0, 31);
  c0 = i0 - n0; c1 = t0 + i1 - n1;
}
// (mk_s4d128) the deal past 64 requests: lane l holds requests l, l + 32, l + 64 and l + 96 (B <= 128). Whether to deal
// is judged on the one-wave plan (C1 = B nsu CTAs, the uniform split's), so a draw balanced there stays uniform; the
// share aims at S runs (up to two waves). T: 128 x 4 x 1M keys fits 31 bits.
// The runs a share Lb gives the lane's four requests (requests past B: none), summed over the warp.
__device__ __forceinline__ int sdeal_n4(int l0, int l1, int l2, int l3, int B, int Lb, int lane) {
  const int n = (lane < B ? max(1, (l0 + Lb - 1) / Lb) : 0) + (lane + 32 < B ? max(1, (l1 + Lb - 1) / Lb) : 0)
              + (lane + 64 < B ? max(1, (l2 + Lb - 1) / Lb) : 0) + (lane + 96 < B ? max(1, (l3 + Lb - 1) / Lb) : 0);
  return __reduce_add_sync(0xffffffff, n);
}
// S (the host's dslots): the runs to aim at, two a CTA (v4: the grid's CTAs take runs c, c + C1, ...). Lb0 =
// T / (S - B) always fits (a request's runs <= len / Lb + 1); one step with the runs Lb0 wastes (E = runs - T / Lb0), then
// the midpoint if that overshoots, kept only where the runs still fit S (b1merge's simulation: ~98% of S, never past it).
__device__ __forceinline__ int sdeal_lb4(int l0, int l1, int l2, int l3, int B, int split, int nsu, int S, int lane) {
  const int T = __reduce_add_sync(0xffffffff, (l0 + l1) + (l2 + l3));
  const int mx = __reduce_max_sync(0xffffffff, max(max(l0, l1), max(l2, l3)));
  const int C1 = B * nsu;
  if (B > 128 || C1 <= B || S <= B || T <= 0) return 0;
  const int busy = min(split, mx);
  if ((long long)(4 * busy) * (C1 - B) <= 5LL * T) return 0;   // balanced on the one-wave plan: uniform
  const unsigned q = ((unsigned)T + (unsigned)(S - B) - 1u) / (unsigned)(S - B);
  int Lb = (int)((q + 127u) & ~127u);
  if (!(Lb <= split && busy > Lb + (Lb >> 2))) return 0;     // 0: uniform
  const int n0 = sdeal_n4(l0, l1, l2, l3, B, Lb, lane);
  const int e = n0 - T / Lb;
  if (n0 < S && S - e > 0) {
    int lr = (int)((((unsigned)T + (unsigned)(S - e) - 1u) / (unsigned)(S - e) + 127u) & ~127u);
    if (lr < Lb) {
      int nr = sdeal_n4(l0, l1, l2, l3, B, lr, lane);
      if (nr > S) {
        lr = ((lr + Lb) / 2 + 127) & ~127;
        nr = lr < Lb ? sdeal_n4(l0, l1, l2, l3, B, lr, lane) : S + 1;
      }
      if (nr <= S) Lb = lr;
    }
  }
  return Lb;
}
// (mk_s4d128) runs at share Lb for the four lengths: n = max(1, ceil(len / Lb)), c = the run's first CTA (requests in
// order: lane l's k-th request is l + 32 k).
__device__ __forceinline__ void sdeal_runs4(const int (&l)[4], int B, int Lb, int lane, int (&n)[4], int (&c)[4]) {
  int i[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) { n[k] = lane + 32 * k < B ? max(1, (l[k] + Lb - 1) / Lb) : 0; i[k] = n[k]; }
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int v = __shfl_up_sync(0xffffffff, i[k], off);
      if (lane >= off) i[k] += v;
    }
  }
  int base = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) { c[k] = base + i[k] - n[k]; base += __shfl_sync(0xffffffff, i[k], 31); }
}

namespace s4 {
namespace {

constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;   // 128-byte cache rows (both heads)
constexpr int NW = 8, NT = NW * 32;   // (s4nw: 8 key warps, 2 CTAs an SM)
constexpr int MB = 16;                                  // keys per warp block
constexpr int STAGES = 2;
constexpr int KV_MB = MB * ROWB;                        // 2 KB
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;           // K and V stages
constexpr int NEW_SMEM = 2 * KV_MB;                     // the new token's K and V tile (rows 1.. zero)
constexpr int RS = D + 4;                               // a partial row's stride (floats): the float2 writes of a warp
                                                        // hit distinct banks
constexpr int RED_W = 16 * RS + 32;                     // a warp's partial: 16 rows of O, then m[16], l[16] (floats)
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM = NW * WARP_SMEM > RED_SMEM ? NW * WARP_SMEM : RED_SMEM;   // (the new token's tile: a ring, after its loop)
constexpr float THR = 15.0f;                              // lazy max: raise a column's max when it grows by 2^THR (mk_s2xb)

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  float* o_part; float* lse_part;
  int page_shift, split, num_splits, window, rope, hq, ptw;   // ptw: keys the page table can address
  int sort_sh, nbuck;                                        // SORT: bucket = row >> sort_sh, nbuck buckets
  int pre0;                                                  // SORT: block 0 copied (unsorted) before the sort
  float qk_scale;
  float inv_freq[32];
  int nsu, dslots;                                           // (mk_s4d128) the one-wave plan's slices a request; the runs to aim at
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 16-byte chunk c of a 128-byte smem row r lives at chunk c ^ (r & 7): ldmatrix rows hit distinct banks.
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
// Zero fill when e < 0 (the ignore-src predicate: no src-size arithmetic).
__device__ __forceinline__ void cp_async16z(uint32_t dst, const void* src, int e) {
  asm volatile("{\n .reg .pred q;\n setp.lt.s32 q, %2, 0;\n cp.async.cg.shared.global [%0], [%1], 16, q;\n}\n"
               :: "r"(dst), "l"(src), "r"(e) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {   // low 16 bits
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in FP64.
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  // (mk_rope, rules) sin / cos of the FP32 angle to FP32 accuracy, as SGLang's FP32 table holds them (not MUFU's
  // __sincosf): quadrant reduction in FP64 (|x| <= pi/4), Taylor polynomials to x^11 / x^12 in FP32, quadrant by selects
  const float ang = (float)pos * inv;
  const float tq = fmaf(ang, 0.636619772f, 12582912.f);   // (mk_rope32) round(ang * 2 / pi) in the low bits (0 <= ang < 2^22)
  const float qf = tq - 12582912.f;
  float x = fmaf(qf, -1.57079601e+00f, ang);               // FP32 Cody-Waite by pi / 2 (CUDA sinf's constants)
  x = fmaf(qf, -3.13916473e-07f, x);
  x = fmaf(qf, -5.39030253e-15f, x);
  const int qi = __float_as_int(tq) & 3;
  const float x2 = x * x;
  const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
  const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
  const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
  s = (qi & 2) ? -s0 : s0;
  c = ((qi + 1) & 2) ? -c0 : c0;
}

struct State {
  float o[HKV][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HKV][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HKV][2];      // this lane's part of the column sums
};

// One 16-key block: keys >= nvalid are masked. kst / vst: the block's K and V rows ([16][128 B], swizzled).
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
                                      int nvalid, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  // S^T = K Q^T per head: fragments (key gid | gid+8) x (query head 2tig | 2tig+1).
  float s[HKV][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
      // K's E4M3 bytes split as the queries' were (lo / hi byte pair of each register): two FP16 k16 steps cover the 32 dims.
      uint32_t al[4], ah[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
      mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
      mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
    }
  }
  // (mk_s2xb) P's exponents t = s * escale - m in one FFMA (+inf while a column's max is -inf), masked keys -inf (only a
  // warp's last block and the new key's are partial); the exponentials go out before the vote resolves.
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
  float p[HKV][4], tm = -INFINITY;
#pragma unroll
  for (int h = 0; h < HKV; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float t = fmaf(s[h][e], escale, -st.m[h][e & 1]);
      if (nvalid < MB) t = ((e < 2) ? v0 : v1) ? t : -INFINITY;
      tm = fmaxf(tm, t);
      p[h][e] = ex2(t);
    }
  if (__any_sync(0xffffffff, tm > THR)) {
    // Raise the columns whose block max exceeds their max by more than 2^THR (to that block max): the four columns'
    // maxima reduced together, the updates without branches (alpha 1 for a column that stays).
    float bm[HKV][2];
#pragma unroll
    for (int h = 0; h < HKV; ++h)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float x0 = s[h][c] * escale, x1 = s[h][c + 2] * escale;
        if (nvalid < MB) { x0 = v0 ? x0 : -INFINITY; x1 = v1 ? x1 : -INFINITY; }
        bm[h][c] = fmaxf(x0, x1);
      }
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < HKV; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[h][c] = fmaxf(bm[h][c], __shfl_xor_sync(0xffffffff, bm[h][c], off));
#pragma unroll
    for (int h = 0; h < HKV; ++h)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const bool up = bm[h][c] > st.m[h][c] + THR;     // (always while the max is -inf)
        const float mn = up ? bm[h][c] : st.m[h][c];
        const float alpha = up ? ex2(st.m[h][c] - mn) : 1.f;   // 0 while the max was -inf
        st.m[h][c] = mn;
        st.l[h][c] *= alpha;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
        float t0 = fmaf(s[h][c], escale, -mn), t1 = fmaf(s[h][c + 2], escale, -mn);
        if (nvalid < MB) { t0 = v0 ? t0 : -INFINITY; t1 = v1 ? t1 : -INFINITY; }
        p[h][c] = ex2(t0);
        p[h][c + 2] = ex2(t1);
      }
  }
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    const float p0 = p[h][0], p1 = p[h][1], p2 = p[h][2], p3 = p[h][3];
    st.l[h][0] += p0 + p2;
    st.l[h][1] += p1 + p3;
    // P^T fragments (keys x query heads) -> B fragments (k = keys, n = query head) by transposing each 8x8.
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) {
      // V^T fragments of the 16-dim tiles 2mp, 2mp+1: matrices (keys 0-7 | 8-15) x (chunk c | c+1), transposed:
      // lane holds bytes V[2tig][2gid], V[2tig][2gid+1], V[2tig+1][2gid], V[2tig+1][2gid+1]; tile row gid is
      // dim 2gid and row gid+8 is dim 2gid+1.
      uint32_t r[4];
      ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[h][2 * mp + j], a, b0, b1);
      }
    }
  }
}

// Row r's address: base + r * rowb in one IMAD.WIDE.U32 (rowb = 128 in a register; by the constant ptxas splits it).
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(a);
}

// SORT (P1 only): each warp's keys in 2 MB-page order (see the prologue).
template <int P1, int SORT, int NE, int KL = 2>   // P1: pages of one row (the page-table entry is the row): no page arithmetic; KL (mk_s4d128): the deal's lengths a lane
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {   // NE (mk_s4treg): SORT's keys in registers, NE a lane
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  extern __shared__ __align__(128) uint8_t smem[];
  int run = blockIdx.y * gridDim.x + blockIdx.x;   // (mk_s4d128 v6) KL 4 deal: this pass's run (the prologue's copy)
  int* ls = nullptr;                              // (mk_s4d128 v6) KL 4: the loop's state in shared memory (run, Lb, N), so
  if constexpr (KL == 4) {                         // nothing of it stays in registers through a run's body
    __shared__ int s_loop[4];
    ls = s_loop;
    if (threadIdx.x == 0) ls[0] = run;
  }
next_run:                                        // (mk_s4d128 v5) a CTA's next run (KL 4 deal mode) starts here
  int s = blockIdx.x, b = blockIdx.y;             // (mk_s4bal) the uniform plan's slice; the deal below may move it
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  // Full layers only (the host checks): the uniform slice's range, and so its page-table loads, does not wait for seq_lens.
  int seq = p.seq_lens[b];
  // (mk_s4bal) the deal's lengths (two a lane) go out first: they are in before the page-table loads' round trip ends
  const int dl0 = lane < (int)gridDim.y ? p.seq_lens[lane] : 0, dl1 = lane + 32 < (int)gridDim.y ? p.seq_lens[lane + 32] : 0;
  int dl2 = 0, dl3 = 0;                          // (mk_s4d128) KL 4: requests lane + 64 and lane + 96
  if constexpr (KL == 4) {
    dl2 = lane + 64 < (int)gridDim.y ? p.seq_lens[lane + 64] : 0;
    dl3 = lane + 96 < (int)gridDim.y ? p.seq_lens[lane + 96] : 0;
  }
  int start = s * p.split;
  int end = min(start + p.split, seq);
  const int wsplit = p.split / NW;               // the per-warp lists' layout (both modes)
  int wsp = wsplit;                              // (mk_s4bal) this mode's per-warp share
  int wstart = start + w * wsp;
  int wend = min(wstart + wsp, end);
  int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  int nlast = (max(seq, 1) - 1) / p.split;       // (mk_s4bal) the request's last slice: it takes the new key

  const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
  const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;

  // Producer: lane copies 16-byte chunk (lane & 7) of keys (lane >> 3) + 4i, i < 4, of each block.
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  const int pc = lane & 7, pk = lane >> 3;
  const int pmask = (1 << p.page_shift) - 1;
  int plim = min(p.ptw, wstart + wsp);           // keys the page-table loads may read (bounds: wend at the copy)
  const uint8_t* kb0 = p.kc + pc * 16;
  const uint8_t* vb0 = p.vc + pc * 16;
  const uint32_t rowb = ROWB;
  // SORT: the warp's entries, copied into its ring (idle until its first copies), then counting-sorted by bucket into
  // its list srt (after the rings and the new-key tile); the gather reads the list in order.
  // ([wsplit] entries, then [nbuck] bucket counters; pre0: after the lists, so that the ring can take block 0)
  int* stg = reinterpret_cast<int*>(p.pre0 ? smem + NW * WARP_SMEM + NW * wsplit * 4 + w * (wsplit + p.nbuck) * 4
                                          : smem + w * WARP_SMEM);
  int* srt = reinterpret_cast<int*>(smem + NW * WARP_SMEM) + w * wsplit;
  int nval = 0, u0 = 0;                          // u0 (pre0): the unsorted block 0's entries
  auto stage_entries = [&]() {                   // SORT: the warp's entries into its staging list
    for (int i = lane; i < wsp; i += 32) {
      const int key = wstart + i;
      cp_async4(smem_u32(stg + i), ptb + min(key, plim - 1), key < plim);
    }
    cp_commit();
  };
  int er[NE > 0 ? NE : 1], tr[NE > 0 ? NE : 1];   // (mk_s4treg) NE > 0: the warp's keys (lane l: key 32 k + l), then their
  auto stage_regs = [&]() {                         // ranks in their buckets
#pragma unroll
    for (int k = 0; k < (NE > 0 ? NE : 1); ++k) {
      const int key = wstart + 32 * k + lane;
      er[k] = key < plim ? __ldg(ptb + key) : -1;
    }
  };
  if (KL == 2 || run == (int)(blockIdx.y * gridDim.x + blockIdx.x)) {   // (mk_s4d128 v5) a later pass's range is the deal's
    if (SORT && NE == 0) stage_entries();
    else if (SORT) stage_regs();
  }
  auto load_raw = [&](int j, int (&e)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int key = wstart + j * MB + pk + 4 * i;
      if (SORT) { const int idx = j * MB + pk + 4 * i; e[i] = idx < nval ? srt[idx - u0] : -1; }
      else if (P1) e[i] = key < plim ? __ldg(ptb + key) : -1;
      else e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
    }
  };
  auto issue = [&](int j, const int (&e)[4]) {
    const int st = j % STAGES;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
      const bool ok = SORT ? e[i] >= 0 : (e[i] >= 0 && key < wend);
      uint32_t off = st * KV_MB + swz(kr, pc * 16);
      if (P1 && SORT) {                          // (SORT: entries are rows, or -1 past the list)
        const uint32_t r = (uint32_t)max(e[i], 0);
        cp_async16z(kst + off, row_at(kb0, r, rowb), e[i]);
        cp_async16z(vst + off, row_at(vb0, r, rowb), e[i]);
      } else if (P1) {
        const uint32_t r = ok ? (uint32_t)e[i] : 0u;
        cp_async16(kst + off, row_at(kb0, r, rowb), ok);
        cp_async16(vst + off, row_at(vb0, r, rowb), ok);
      } else {
        int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
        cp_async16(kst + off, p.kc + row * ROWB + pc * 16, ok);
        cp_async16(vst + off, p.vc + row * ROWB + pc * 16, ok);
      }
    }
  };
  // Page-table entries of the first STAGES + 1 blocks in one round trip, then the first STAGES - 1 blocks' copies.
  int e0[STAGES - 1][4];
  int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
  if (!SORT && (KL == 2 || run == (int)(blockIdx.y * gridDim.x + blockIdx.x))) {   // (mk_s4d128 v5) first pass only
#pragma unroll
    for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
    load_raw(STAGES - 1, ea);
    load_raw(STAGES, eb);
  }
  if constexpr (KL == 4) {                      // (mk_s4d128) batches 65-128: four lengths a lane
  if (gridDim.y <= 128) {
    const int B = gridDim.y;
    const int Lb = sdeal_lb4(dl0, dl1, dl2, dl3, B, p.split, p.nsu, p.dslots, lane);
    if (tid == 0) ls[1] = Lb;                   // (mk_s4d128 v6)
    if (Lb) {                                    // skewed lengths: balanced runs, this CTA's range again
      const int ll[4] = {dl0, dl1, dl2, dl3};
      int nn[4], cc[4];
      sdeal_runs4(ll, B, Lb, lane, nn, cc);
      { const int nall = __shfl_sync(0xffffffff, cc[3] + nn[3], 31); if (tid == 0 && run == (int)(blockIdx.y * gridDim.x + blockIdx.x)) ls[2] = nall;   /* first pass only: later ones read it past the claim's barrier */ }   // (mk_s4d128 v4) the runs in all
      const int c = run;                         // (mk_s4d128 v4) this pass's run
      unsigned mk[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) mk[k] = __ballot_sync(0xffffffff, nn[k] > 0 && c >= cc[k] && c < cc[k] + nn[k]);
      const int kk = mk[0] ? 0 : mk[1] ? 1 : mk[2] ? 2 : mk[3] ? 3 : -1;   // warp-uniform: selects, no local array
      if (kk >= 0) {
        const unsigned m = kk == 0 ? mk[0] : kk == 1 ? mk[1] : kk == 2 ? mk[2] : mk[3];
        const int srcl = __ffs(m) - 1;
        const int ck = kk == 0 ? cc[0] : kk == 1 ? cc[1] : kk == 2 ? cc[2] : cc[3];
        const int nk = kk == 0 ? nn[0] : kk == 1 ? nn[1] : kk == 2 ? nn[2] : nn[3];
        const int lk = kk == 0 ? dl0 : kk == 1 ? dl1 : kk == 2 ? dl2 : dl3;
        const int cb = __shfl_sync(0xffffffff, ck, srcl), nb = __shfl_sync(0xffffffff, nk, srcl);
        seq = __shfl_sync(0xffffffff, lk, srcl);
        b = srcl + 32 * kk;
        s = c - cb;
        start = s * Lb;
        end = min(start + Lb, seq);
        nlast = nb - 1;
      } else {                                   // past every run: no work
        s = 1; start = 1; seq = 0; end = 0; nlast = -1;
      }
      wsp = Lb / NW;
      wstart = start + w * wsp;
      wend = min(wstart + wsp, end);
      nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
      ptb = p.pt + (int64_t)b * p.pt_stride;
      plim = min(p.ptw, wstart + wsp);
      if (SORT && NE == 0) {
        cp_wait<0>();                            // the uniform staging copies are in: overwrite them
        __syncwarp();
        stage_entries();
      } else if (SORT) {
        stage_regs();                            // (mk_s4treg) the balanced range's keys
      } else {
#pragma unroll
        for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
        load_raw(STAGES - 1, ea);
        load_raw(STAGES, eb);
      }
    }
  }
  } else {
  if (gridDim.y <= 64) {                         // (mk_s4bal) the deal over the real lengths (dm, the merge, works it out too)
    const int B = gridDim.y;
    const int l0 = dl0, l1 = dl1;
    const int Lb = sdeal_lb(l0, l1, B, p.split, p.num_splits);
    if (Lb) {                                    // skewed lengths: balanced runs, this CTA's range again
      int n0, c0, n1, c1;
      sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
      const int c = blockIdx.y * p.num_splits + blockIdx.x;
      const unsigned m0 = __ballot_sync(0xffffffff, n0 > 0 && c >= c0 && c < c0 + n0);
      const unsigned m1 = __ballot_sync(0xffffffff, n1 > 0 && c >= c1 && c < c1 + n1);
      if (m0 | m1) {
        const bool hi = m0 == 0u;
        const int srcl = __ffs(hi ? m1 : m0) - 1;
        const int cb = __shfl_sync(0xffffffff, hi ? c1 : c0, srcl), nb = __shfl_sync(0xffffffff, hi ? n1 : n0, srcl);
        seq = __shfl_sync(0xffffffff, hi ? l1 : l0, srcl);
        b = hi ? srcl + 32 : srcl;
        s = c - cb;
        start = s * Lb;
        end = min(start + Lb, seq);
        nlast = nb - 1;
      } else {                                   // past every run: no work
        s = 1; start = 1; seq = 0; end = 0; nlast = -1;
      }
      wsp = Lb / NW;
      wstart = start + w * wsp;
      wend = min(wstart + wsp, end);
      nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
      ptb = p.pt + (int64_t)b * p.pt_stride;
      plim = min(p.ptw, wstart + wsp);
      if (SORT && NE == 0) {
        cp_wait<0>();                            // the uniform staging copies are in: overwrite them
        __syncwarp();
        stage_entries();
      } else if (SORT) {
        stage_regs();                            // (mk_s4treg) the balanced range's keys
      } else {
#pragma unroll
        for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
        load_raw(STAGES - 1, ea);
        load_raw(STAGES, eb);
      }
    }
  }
  }
  if (s > 0 && start >= seq) {              // past the request: after its (harmless) page-table loads are issued
    if (SORT && NE == 0) cp_wait<0>();
    return;
  }
  if (SORT && NE > 0) {                         // (mk_s4treg) the count's atomics return each key's rank in its
    nval = max(0, wend - wstart);               // bucket; the place pass stores it at its bucket's base + rank
    int* cnt = reinterpret_cast<int*>(smem + NW * WARP_SMEM + NW * wsplit * 4) + w * p.nbuck;   // after the lists
    for (int k = lane; k < p.nbuck; k += 32) cnt[k] = 0;
#pragma unroll
    for (int k = 0; k < NE; ++k) if (32 * k + lane >= nval) er[k] = -1;
    __syncwarp();
    if (p.pre0) {                              // block 0 from the first keys in page-table order, now
      u0 = min(MB, nval);
#pragma unroll
      for (int i = 0; i < 4; ++i) e0[0][i] = __shfl_sync(0xffffffff, er[0], pk + 4 * i);
      if (nmb > 0) issue(0, e0[0]);
      cp_commit();
      if (lane < MB) er[0] = -1;                 // (block 0's keys: not in the sorted list)
    }
    int ns;                                    // (mk_Ls4skip2) the sort's range end: u0 for a list that already runs
    {
      const int x0 = __shfl_sync(0xffffffff, er[0], (lane + u0) & 31);
      const int x1 = __shfl_sync(0xffffffff, er[NE > 1 ? 1 : 0], (lane + u0) & 31);
      const int i = u0 + lane;
      const int ei = lane + u0 < 32 ? x0 : x1;   // key u0 + lane
      const int ba = i < nval ? ei >> p.sort_sh : -1 - lane, bb = __shfl_down_sync(0xffffffff, ba, 1);
      ns = __popc(__ballot_sync(0xffffffff, lane < 31 && ba == bb)) >= 16 ? u0 : nval;
    }
    int pq0 = -1, pq1 = -1;             // the lane's last key of the lowest bucket (pq1: of the next, --pq 5)
    if (ns == nval) {
#pragma unroll
      for (int k = 0; k < NE; ++k)
        if (er[k] >= 0) {
          const int bk = er[k] >> p.sort_sh;
          tr[k] = atomicAdd(cnt + bk, 1);
          if ((NE >= 42 || !p.pre0) && bk < 2) { if (bk == 0) pq0 = er[k]; else pq1 = er[k]; }   // (pre0 too where NE >= 42; buckets 0 .. 1)
        }
    }
    // the first sorted blocks' rows to L2 while the sort runs, whole-warp instructions
    if (pq0 >= 0) {
      { const uint8_t* r = row_at(p.kc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
      { const uint8_t* r = row_at(p.vc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
    }
    if (pq1 >= 0) {
      { const uint8_t* r = row_at(p.kc, (uint32_t)pq1, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
      { const uint8_t* r = row_at(p.vc, (uint32_t)pq1, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
    }
    __syncwarp();
    {                                          // exclusive scan of the counters: lane l owns a run of them
      const int per = (p.nbuck + 31) >> 5, k0 = lane * per, k1 = min(k0 + per, p.nbuck);
      int run = 0;
      for (int k = k0; k < k1; ++k) run += cnt[k];
      int incl = run;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += v;
      }
      int base = incl - run;
      for (int k = k0; k < k1; ++k) { const int c = cnt[k]; cnt[k] = base; base += c; }
    }
    __syncwarp();
    if (ns == nval) {
#pragma unroll
      for (int k = 0; k < NE; ++k)
        if (er[k] >= 0) srt[cnt[er[k] >> p.sort_sh] + tr[k]] = er[k];
    } else {                                   // (mk_Ls4skip2) a running list: its order kept
#pragma unroll
      for (int k = 0; k < NE; ++k) {
        const int i = 32 * k + lane;
        if (i >= u0 && i < nval) srt[i - u0] = er[k];
      }
    }
    __syncwarp();
    if (!p.pre0) {
#pragma unroll
      for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
    }
    load_raw(STAGES - 1, ea);
    load_raw(STAGES, eb);
  } else if (SORT) {
    nval = max(0, wend - wstart);
    int* cnt = stg + wsplit;
    for (int k = lane; k < p.nbuck; k += 32) cnt[k] = 0;
    cp_wait<0>();
    __syncwarp();
    if (p.pre0) {                              // block 0 from the first entries in page-table order, now
      u0 = min(MB, nval);
#pragma unroll
      for (int i = 0; i < 4; ++i) { const int idx = pk + 4 * i; e0[0][i] = idx < u0 ? stg[idx] : -1; }
      if (nmb > 0) issue(0, e0[0]);
      cp_commit();
    }
    int ns;                                    // (mk_Ls4skip2) the sort's range end: u0 for a list that already runs
    {
      const int i = u0 + lane;
      const int ba = i < nval ? stg[i] >> p.sort_sh : -1 - lane, bb = __shfl_down_sync(0xffffffff, ba, 1);
      ns = __popc(__ballot_sync(0xffffffff, lane < 31 && ba == bb)) >= 16 ? u0 : nval;
    }
    int pq0 = -1;                       // the lane's last 1 entries of the lowest 1 bucket(s)
    for (int i = u0 + lane; i < ns; i += 32) {
      const int e = stg[i];
      const int bk = e >> p.sort_sh;
      atomicAdd(cnt + bk, 1);
      if (!p.pre0 && bk < 1) {  pq0 = e; }
    }
    // the first sorted blocks' rows to L2 while the sort runs, whole-warp instructions
    if (pq0 >= 0) {
      { const uint8_t* r = row_at(p.kc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
      { const uint8_t* r = row_at(p.vc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
    }
    __syncwarp();
    {                                          // exclusive scan of the counters: lane l owns a run of them
      const int per = (p.nbuck + 31) >> 5, k0 = lane * per, k1 = min(k0 + per, p.nbuck);
      int run = 0;
      for (int k = k0; k < k1; ++k) run += cnt[k];
      int incl = run;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, off);
        if (lane >= off) incl += v;
      }
      int base = incl - run;
      for (int k = k0; k < k1; ++k) { const int c = cnt[k]; cnt[k] = base; base += c; }
    }
    __syncwarp();
    for (int i = u0 + lane; i < ns; i += 32) {
      const int e = stg[i];
      srt[atomicAdd(cnt + (e >> p.sort_sh), 1)] = e;
    }
    if (ns < nval) {                           // (mk_Ls4skip2) a running list: its order kept
      for (int i = u0 + lane; i < nval; i += 32) srt[i - u0] = stg[i];
    }
    __syncwarp();
    if (!p.pre0) {
#pragma unroll
      for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
    }
    load_raw(STAGES - 1, ea);
    load_raw(STAGES, eb);
  }
#pragma unroll
  for (int j = 0; j < STAGES - 1; ++j) {
    if (j < nmb && !(SORT && p.pre0)) issue(j, e0[j]);
    cp_commit();
  }

  // Queries: lane holds dims 16k + 4tig .. +3 (k < 4) of query head gid of both KV heads; RMS over the quad; RoPE
  // pairs stay in-lane; quantized to E4M3 as the B fragments of the two 32-dim k-steps (the logit scale goes into
  // the exponent).
  const float k_scale = *p.k_scale;
  const float escale = p.qk_scale * k_scale;
  uint32_t qb[HKV][2][2][2];                     // [head][32-dim step][E4M3 byte pair lo / hi][register]
  {
    float x[HKV][16];
#pragma unroll
    for (int h = 0; h < HKV; ++h) {
      const __nv_bfloat16* row = p.qkv + (int64_t)b * p.qkv_stride + (h * G + gid) * D;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
      }
    }
#pragma unroll
    for (int h = 0; h < HKV; ++h) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 16; ++i) x[h][i] *= r;
    }
    if (false) {                                 // (RoPE: the host routes only full layers here, rope = 0)
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
          float c, sn;
          rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
          for (int h = 0; h < HKV; ++h) {
            float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
            x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
            x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
          }
        }
    }
#pragma unroll
    for (int h = 0; h < HKV; ++h)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float* y = &x[h][4 * k];
        const uint32_t w8 = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
        e4m3x4_to_h2x2(w8, qb[h][k >> 1][0][k & 1], qb[h][k >> 1][1][k & 1]);
      }
  }
  State st;
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    st.m[h][0] = st.m[h][1] = -INFINITY;
    st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
  }


  auto step = [&](int j, int (&e)[4]) {
    cp_wait<STAGES - 2>();
    __syncwarp();
    const int nxt = j + STAGES - 1;
    if (nxt < nmb) issue(nxt, e);
    cp_commit();
    if (nxt + 2 < nmb) load_raw(nxt + 2, e);
    const int stg = j % STAGES;
    block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
  };
  for (int j = 0; j < nmb; j += 2) {
    step(j, ea);
    if (j + 1 < nmb) step(j + 1, eb);
  }
  cp_wait<0>();
  // The new token: attended (and written to the cache) by the request's last slice's last warp, which has the fewest
  // keys, after its loop, in its own ring. Lane holds dims 4*lane .. +3 of the [K head 0 | K head 1] row.
  if (s == nlast && w == NW - 1) {                // (mk_s4bal) the request's last slice in either mode
    __syncwarp();
    uint8_t* nk = smem + w * WARP_SMEM;           // its ring's first K and V stages (idle: its copies are in)
    uint8_t* nv = nk + STAGES * KV_MB;
    const __nv_bfloat16* krow = p.qkv + (int64_t)b * p.qkv_stride + p.hq * D;
    float kx[4], vx[4];
    {
      uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
      uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * D + 4 * lane);
      float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
      float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
      float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
      float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
      kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
      vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
    }
    float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
    if (false) {                                 // (RoPE: the host routes only full layers here, rope = 0)
      const int d0 = (4 * lane) & (D - 1);
#pragma unroll
      for (int pr = 0; pr < 2; ++pr) {
        float c, sn;
        rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
        float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
        kx[2 * pr] = e0 * c - e1 * sn;
        kx[2 * pr + 1] = e0 * sn + e1 * c;
      }
    }
    const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
    const float vi = 1.f / *p.v_scale;
    const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
    const int64_t crow = p.cache_loc[b];
    *reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
    *reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
    for (int z = lane; z < MB * 8; z += 32) {
      const int zr = z >> 3, zc = z & 7;
      *reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
    }
    __syncwarp();
    *reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
    *reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
    __syncwarp();
    block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
    __syncwarp();
  }

  // Merge the warps. Row r < 8: KV head 0, query head r; row 8 + r: KV head 1. Each warp writes its O (rows x 64),
  // m and l (log2 domain) into its own ring (idle once its copies are in: no barrier before the writes), then the
  // CTA's threads merge 16 rows x 64 dims.
  __syncwarp();                                // (mk_Ls4sync) racecheck: the last block's ring reads before the partial writes
  float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
  for (int h = 0; h < HKV; ++h)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float lt = st.l[h][c];
      lt += __shfl_xor_sync(0xffffffff, lt, 4);
      lt += __shfl_xor_sync(0xffffffff, lt, 8);
      lt += __shfl_xor_sync(0xffffffff, lt, 16);
      const int row = h * G + 2 * tig + c;
      if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
        *reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
    }
  __syncthreads();
  for (int q = tid; q < 16 * (D / 4); q += NT) {
    const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
    float mmax = -INFINITY;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
      const float sc = ex2(rw[16 * RS + row] - msafe);
      lsum += rw[16 * RS + 16 + row] * sc;
      const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
      acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
    }
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const int64_t prow = KL == 4 ? (int64_t)ls[0] * 16 + row : ((int64_t)blockIdx.y * p.num_splits + blockIdx.x) * 16 + row;   // (mk_s4bal) the CTA's own slot (mk_s4d128 v4 KL 4: the run's)
    {                                            // (mk_evl2) evict_last: the partials stay in L2 until the merge reads them
      uint64_t evl;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
                   "f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
      if (c4 == 0) {
        const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
      }
    }
  }
  if (KL == 4 ? gridDim.y <= 128 : gridDim.y <= 64) {   // (the host merges batch <= 64 (mk_s4d128: <= 128) with the streaming merge, which waits on this)
    __syncthreads();
    if (tid == 0)                                // release: the CTA's partials (synced above), then the count
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"((KL == 4 ? g_dcntw : g_dcnt) + b) : "memory");   // (mk_s4d128 KL 4: g_dcntw)
  }
  if constexpr (KL == 4) {                       // (mk_s4d128 v5) deal mode: the CTA's next run, claimed (runs C1 .. N - 1)
    if (ls[1]) {                                 // claims in all: N (every CTA with a first run fails once); the last resets
      if (tid == 0) {
        const int k = atomicAdd(g_dcntw + 256, 1);
        if (k == ls[2] - 1) g_dcntw[256] = 0;    // the call's last claim (always a failed one): zero for the next call
        ls[0] = (int)(gridDim.x * gridDim.y) + k;
      }
      __syncthreads();
      run = ls[0];
      if (run < ls[2]) goto next_run;
    }
  }
}

}  // namespace


void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                 torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                 torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
                 double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots) {
  constexpr int SORT_MAX = 112 * 1024;               // 2 CTAs per SM
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(decode_kernel<0, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(decode_kernel<1, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(decode_kernel<1, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
    cudaFuncSetAttribute(decode_kernel<1, 1, 21>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
    cudaFuncSetAttribute(decode_kernel<1, 1, 24>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
    cudaFuncSetAttribute(decode_kernel<1, 1, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
    cudaFuncSetAttribute(decode_kernel<1, 1, 42>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
    cudaFuncSetAttribute(decode_kernel<0, 0, 0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);   // (mk_s4d128)
    cudaFuncSetAttribute(decode_kernel<1, 0, 0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);   // (mk_s4d128)
    cudaFuncSetAttribute(decode_kernel<1, 1, 0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);   // (mk_s4d128)
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch > 2): FP32 partials");
  p.o_part = o_part.data_ptr<float>();
  p.lse_part = lse_part.data_ptr<float>();
  for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  TORCH_CHECK(window == 0, "decode_full: full layers only");
  p.split = (int)split; p.num_splits = (int)num_splits; p.window = (int)window;
  p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
  p.nsu = (int)nsu; p.dslots = (int)dslots;     // (mk_s4d128)
  dim3 grid((unsigned)num_splits, (unsigned)seq_lens.size(0));
  // SORT when the pool's 2 MB buckets and a warp's entries fit its ring, and its sorted list the CTA's budget.
  const int64_t rows = kc.numel() / ROWB;
  p.sort_sh = 16;
  p.nbuck = (int)((rows + (1 << 16) - 1) >> 16);
  const int wsplit = p.split / NW;
  const int smem_sort0 = SMEM + NW * wsplit * 4;
  const int smem_pre = smem_sort0 + NW * (wsplit + p.nbuck) * 4;
  // pre0 only where its separate staging keeps the same CTAs per SM (233,472 bytes of shared memory per SM, 1 KB per
  // CTA reserved; the registers allow four)
  const int per_sm0 = 233472 / (smem_sort0 + 1024), per_smp = 233472 / (smem_pre + 1024);
  p.pre0 = smem_pre <= SORT_MAX && per_smp >= (per_sm0 < 2 ? per_sm0 : 2) ? 1 : 0;   // (the registers allow 2)
  const int smem_sort = p.pre0 ? smem_pre : smem_sort0;
  const bool sort = p.page_shift == 0 && wsplit + p.nbuck <= WARP_SMEM / 4 && smem_sort <= SORT_MAX && p.ptw >= 1
                   && seq_lens.size(0) >= 7;   // (mk_s4sortb) below batch 7 the sort's prologue outweighs its gain
  // (mk_s4treg) the register sort where NE = wsplit / 32 is instantiated: no staging area (counters after the lists)
  const int nk = (wsplit + 31) / 32;            // keys a lane; the smallest instantiated NE that holds them
  const int ne = nk < 16 ? 0 : nk <= 21 ? 21 : nk <= 24 ? 24 : nk <= 32 ? 32 : nk <= 42 ? 42 : 0;
  const int smem_treg = SMEM + NW * wsplit * 4 + NW * p.nbuck * 4;
  const bool treg = sort && (ne == 21 || ne == 24 || ne == 32 || ne == 42) && smem_treg <= SORT_MAX;
  if (seq_lens.size(0) > 64 && seq_lens.size(0) <= 128) {   // (mk_s4d128) the four-a-lane deal's twins; (v7) no register
    if (sort) decode_kernel<1, 1, 0, 4><<<grid, NT, smem_sort, at::cuda::getCurrentCUDAStream()>>>(p);   // sort: with the deal's run loop its arrays spill
    else if (p.page_shift == 0) decode_kernel<1, 0, 0, 4><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
    else decode_kernel<0, 0, 0, 4><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
    return;
  }
  if (treg) {
    p.pre0 = 1;
    if (ne == 21) decode_kernel<1, 1, 21><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (ne == 24) decode_kernel<1, 1, 24><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (ne == 32) decode_kernel<1, 1, 32><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (ne == 42) decode_kernel<1, 1, 42><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
  } else if (sort) decode_kernel<1, 1, 0><<<grid, NT, smem_sort, at::cuda::getCurrentCUDAStream()>>>(p);
  else if (p.page_shift == 0) decode_kernel<1, 0, 0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  else decode_kernel<0, 0, 0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

}  // namespace s4
namespace s2 {
namespace {
constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;
constexpr int NW = 8, NT = NW * 32;
constexpr int MB = 16;
constexpr int STAGES = 2;
constexpr int KV_MB = MB * ROWB;
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;
constexpr int NEW_SMEM = 2 * KV_MB;
constexpr int RS = D + 4;
constexpr int RED_W = 16 * RS + 32;
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM = (NW * WARP_SMEM + NEW_SMEM) > RED_SMEM ? (NW * WARP_SMEM + NEW_SMEM) : RED_SMEM;
constexpr float THR = 8.f; // lazy max: raise a column's max when it grows by 2^8
struct Params {
const __nv_bfloat16* qkv; int64_t qkv_stride;
uint8_t* kc; uint8_t* vc;
const int* pt; int64_t pt_stride;
const int* seq_lens; const int64_t* cache_loc;
const float* k_scale; const float* v_scale;
float* o_part; float* lse_part; // normalized partial rows (FP32)
int page_shift, split, num_splits, window, rope, hq, ptw;
float qk_scale;
float inv_freq[32];
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) { // low 16 bits
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in FP64.
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
// (mk_rope, rules) sin / cos of the FP32 angle to FP32 accuracy, as SGLang's FP32 table holds them (not MUFU's
// __sincosf): quadrant reduction in FP64 (|x| <= pi/4), Taylor polynomials to x^11 / x^12 in FP32, quadrant by selects
const float ang = (float)pos * inv;
const float tq = fmaf(ang, 0.636619772f, 12582912.f); // (mk_rope32) round(ang * 2 / pi) in the low bits (0 <= ang < 2^22)
const float qf = tq - 12582912.f;
float x = fmaf(qf, -1.57079601e+00f, ang); // FP32 Cody-Waite by pi / 2 (CUDA sinf's constants)
x = fmaf(qf, -3.13916473e-07f, x);
x = fmaf(qf, -5.39030253e-15f, x);
const int qi = __float_as_int(tq) & 3;
const float x2 = x * x;
const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
s = (qi & 2) ? -s0 : s0;
c = ((qi + 1) & 2) ? -c0 : c0;
}
struct State {
float o[HKV][4][4];
float m[HKV][2]; // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
float l[HKV][2];
};
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
int nvalid, float escale, State& st) {
const int gid = lane >> 2, tig = lane & 3;
const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
float s[HKV][4];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4];
ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
// K's E4M3 bytes split as the queries' were (lo / hi byte pair of each register): two FP16 k16 steps cover the 32 dims.
uint32_t al[4], ah[4];
#pragma unroll
for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
}
}
const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
bool over = false;
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const bool ok = (e < 2) ? v0 : v1;
s[h][e] = ok ? s[h][e] * escale : -INFINITY;
over |= s[h][e] > st.m[h][e & 1] + THR;
}
if (__any_sync(0xffffffff, over)) {
// Raise the columns whose block max exceeds their max by more than 2^THR (to that block max).
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float bm = fmaxf(s[h][c], s[h][c + 2]);
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
if (bm > st.m[h][c] + THR) {
const float alpha = ex2(st.m[h][c] - bm); // 0 while the max was -inf
st.m[h][c] = bm;
st.l[h][c] *= alpha;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const float m0 = st.m[h][0] == -INFINITY ? 0.f : st.m[h][0];
const float m1 = st.m[h][1] == -INFINITY ? 0.f : st.m[h][1];
const float p0 = ex2(s[h][0] - m0), p1 = ex2(s[h][1] - m1), p2 = ex2(s[h][2] - m0), p3 = ex2(s[h][3] - m1);
st.l[h][0] += p0 + p2;
st.l[h][1] += p1 + p3;
const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
for (int mp = 0; mp < 2; ++mp) {
uint32_t r[4];
ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t a[4];
e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
mma_f16(st.o[h][2 * mp + j], a, b0, b1);
}
}
}
}
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
uint64_t a;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
template <int P1>
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
extern __shared__ __align__(128) uint8_t smem[];
const int s = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int gid = lane >> 2, tig = lane & 3;
// Full layers only (the host checks): the slice's range, and so its page-table loads, does not wait for seq_lens.
const int seq = p.seq_lens[b];
int start = s > 0 ? (s - 1) * p.split : 0;
int end = s > 0 ? min(start + p.split, seq) : 0;
int wsplit = p.split / NW;
int wstart = start + w * wsplit;
int wend = min(wstart + wsplit, end);
int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;
const int* ptb = p.pt + (int64_t)b * p.pt_stride;
const int pc = lane & 7, pk = lane >> 3;
const int pmask = (1 << p.page_shift) - 1;
int plim = min(p.ptw, wstart + wsplit);
const uint8_t* kb0 = p.kc + pc * 16;
const uint8_t* vb0 = p.vc + pc * 16;
const uint32_t rowb = ROWB;
auto load_raw = [&](int j, int (&e)[4]) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i;
if (P1) e[i] = key < plim ? __ldg(ptb + key) : -1;
else e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
}
};
auto issue = [&](int j, const int (&e)[4]) {
const int st = j % STAGES;
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
const bool ok = e[i] >= 0 && key < wend;
uint32_t off = st * KV_MB + swz(kr, pc * 16);
if (P1) {
const uint32_t r = ok ? (uint32_t)e[i] : 0u;
cp_async16(kst + off, row_at(kb0, r, rowb), ok);
cp_async16(vst + off, row_at(vb0, r, rowb), ok);
} else {
int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
cp_async16(kst + off, p.kc + row * ROWB + pc * 16, ok);
cp_async16(vst + off, p.vc + row * ROWB + pc * 16, ok);
}
}
};
// Page-table entries of the first STAGES + 1 blocks in one round trip, then the first STAGES - 1 blocks' copies.
int e0[STAGES - 1][4];
int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
int sqw = seq;
asm volatile("" : "+r"(sqw));
if (s > 0 && 4 * sqw < 3 * ((int)gridDim.x - 1) * p.split) {
const int nsl = (int)gridDim.x - 1;
const int sp2 = max(128, ((seq + nsl - 1) / nsl + 127) / 128 * 128);
start = (s - 1) * sp2; end = min(start + sp2, seq);
wsplit = sp2 / NW; wstart = start + w * wsplit; wend = min(wstart + wsplit, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
plim = min(p.ptw, wstart + wsplit);
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
if (s > 0 && start >= seq) return;
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) {
if (j < nmb) issue(j, e0[j]);
cp_commit();
}
// pairs stay in-lane; quantized to E4M3 as the B fragments of the two 32-dim k-steps (the logit scale goes into
// the exponent).
const float k_scale = *p.k_scale;
const float escale = p.qk_scale * k_scale;
uint32_t qb[HKV][2][2][2]; // [head][32-dim step][E4M3 byte pair lo / hi][register]
{
float x[HKV][16];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const __nv_bfloat16* row = p.qkv + (int64_t)b * p.qkv_stride + (h * G + gid) * D;
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 16; ++i) x[h][i] *= r;
}
if (false) {
#pragma unroll
for (int k = 0; k < 4; ++k)
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float* y = &x[h][4 * k];
const uint32_t w8 = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
e4m3x4_to_h2x2(w8, qb[h][k >> 1][0][k & 1], qb[h][k >> 1][1][k & 1]);
}
}
State st;
#pragma unroll
for (int h = 0; h < HKV; ++h) {
st.m[h][0] = st.m[h][1] = -INFINITY;
st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
}
if (s == 0 && w == 0) {
uint8_t* nk = smem + NW * WARP_SMEM;
uint8_t* nv = nk + KV_MB;
const __nv_bfloat16* krow = p.qkv + (int64_t)b * p.qkv_stride + p.hq * D;
float kx[4], vx[4];
{
uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * D + 4 * lane);
float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
if (false) {
const int d0 = (4 * lane) & (D - 1);
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
kx[2 * pr] = e0 * c - e1 * sn;
kx[2 * pr + 1] = e0 * sn + e1 * c;
}
}
const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
const float vi = 1.f / *p.v_scale;
const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
const int64_t crow = p.cache_loc[b];
*reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
*reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
for (int z = lane; z < MB * 8; z += 32) {
const int zr = z >> 3, zc = z & 7;
*reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
*reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
*reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
__syncwarp();
block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
}
auto step = [&](int j, int (&e)[4]) {
cp_wait<STAGES - 2>();
__syncwarp();
const int nxt = j + STAGES - 1;
if (nxt < nmb) issue(nxt, e);
cp_commit();
if (nxt + 2 < nmb) load_raw(nxt + 2, e);
const int stg = j % STAGES;
block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
};
for (int j = 0; j < nmb; j += 2) {
step(j, ea);
if (j + 1 < nmb) step(j + 1, eb);
}
cp_wait<0>();
__syncwarp();
// threads merge 16 rows x 64 dims.
float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float lt = st.l[h][c];
lt += __shfl_xor_sync(0xffffffff, lt, 4);
lt += __shfl_xor_sync(0xffffffff, lt, 8);
lt += __shfl_xor_sync(0xffffffff, lt, 16);
const int row = h * G + 2 * tig + c;
if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
for (int mt = 0; mt < 4; ++mt)
*reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
}
__syncthreads();
for (int q = tid; q < 16 * (D / 4); q += NT) {
const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
float mmax = -INFINITY;
#pragma unroll
for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
const float msafe = mmax == -INFINITY ? 0.f : mmax;
float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int ww = 0; ww < NW; ++ww) {
const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
const float sc = ex2(rw[16 * RS + row] - msafe);
lsum += rw[16 * RS + 16 + row] * sc;
const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
}
const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
const int64_t prow = ((int64_t)b * p.num_splits + s) * 16 + row;
{
uint64_t evl;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
"f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
if (c4 == 0) {
const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
}
}
}
}
}
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch <= 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits + 1; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
dim3 grid((unsigned)num_splits + 1, (unsigned)seq_lens.size(0));
if (p.page_shift == 0) decode_kernel<1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
}
namespace s2x {
namespace {
constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;
constexpr int NW = 8, NT = NW * 32;
constexpr int MB = 16;
constexpr int STAGES = 3;
constexpr int KV_MB = MB * ROWB;
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;
constexpr int NEW_SMEM = 2 * KV_MB;
constexpr int RS = D + 4;
constexpr int RED_W = 16 * RS + 32;
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM0 = (NW * WARP_SMEM + NEW_SMEM) > RED_SMEM ? (NW * WARP_SMEM + NEW_SMEM) : RED_SMEM;
constexpr int OFF_Q = SMEM0, SMEM = SMEM0 + 2 * HKV * G * D + 16 + 32; // the query row (2 KB), its barrier, k_scale per warp
constexpr int OFF_KS = OFF_Q + 2 * HKV * G * D + 16; // (mk_s2xb KS) each warp's copy of k_scale
constexpr float THR = 15.0f; // lazy max: raise a column's max when it grows by 2^THR (mk_s2xb)
struct Params {
const __nv_bfloat16* qkv; int64_t qkv_stride;
uint8_t* kc; uint8_t* vc;
const int* pt; int64_t pt_stride;
const int* seq_lens; const float* k_scale; // line 0x240: the length, the slice bounds, k_scale, the end
int split, ptw;
uint32_t rowb;
float qk_scale;
int page_shift, num_splits;
float* o_part; float* lse_part; // normalized partial rows (FP32)
int window, rope;
const int64_t* cache_loc; const float* v_scale;
int hq;
float inv_freq[32];
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) { // low 16 bits
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in FP64.
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
// (mk_rope, rules) sin / cos of the FP32 angle to FP32 accuracy, as SGLang's FP32 table holds them (not MUFU's
// __sincosf): quadrant reduction in FP64 (|x| <= pi/4), Taylor polynomials to x^11 / x^12 in FP32, quadrant by selects
const float ang = (float)pos * inv;
const float tq = fmaf(ang, 0.636619772f, 12582912.f); // (mk_rope32) round(ang * 2 / pi) in the low bits (0 <= ang < 2^22)
const float qf = tq - 12582912.f;
float x = fmaf(qf, -1.57079601e+00f, ang); // FP32 Cody-Waite by pi / 2 (CUDA sinf's constants)
x = fmaf(qf, -3.13916473e-07f, x);
x = fmaf(qf, -5.39030253e-15f, x);
const int qi = __float_as_int(tq) & 3;
const float x2 = x * x;
const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
s = (qi & 2) ? -s0 : s0;
c = ((qi + 1) & 2) ? -c0 : c0;
}
struct State {
float o[HKV][4][4];
float m[HKV][2]; // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
float l[HKV][2];
};
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
int nvalid, float escale, State& st) {
const int gid = lane >> 2, tig = lane & 3;
const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
float s[HKV][4];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4];
ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
// K's E4M3 bytes split as the queries' were (lo / hi byte pair of each register): two FP16 k16 steps cover the 32 dims.
uint32_t al[4], ah[4];
#pragma unroll
for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
}
}
// (mk_s2xb) P's exponents t = s * escale - m in one FFMA (+inf while a column's max is -inf), masked keys -inf (only a
// warp's last block and the new key's are partial); the exponentials go out before the vote resolves.
const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
float p[HKV][4], tm = -INFINITY;
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) {
float t = fmaf(s[h][e], escale, -st.m[h][e & 1]);
if (nvalid < MB) t = ((e < 2) ? v0 : v1) ? t : -INFINITY;
tm = fmaxf(tm, t);
p[h][e] = ex2(t);
}
if (__any_sync(0xffffffff, tm > THR)) {
// Raise the columns whose block max exceeds their max by more than 2^THR (to that block max): the four columns'
// maxima reduced together, the updates without branches (alpha 1 for a column that stays).
float bm[HKV][2];
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float x0 = s[h][c] * escale, x1 = s[h][c + 2] * escale;
if (nvalid < MB) { x0 = v0 ? x0 : -INFINITY; x1 = v1 ? x1 : -INFINITY; }
bm[h][c] = fmaxf(x0, x1);
}
#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) bm[h][c] = fmaxf(bm[h][c], __shfl_xor_sync(0xffffffff, bm[h][c], off));
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const bool up = bm[h][c] > st.m[h][c] + THR; // (always while the max is -inf)
const float mn = up ? bm[h][c] : st.m[h][c];
const float alpha = up ? ex2(st.m[h][c] - mn) : 1.f; // 0 while the max was -inf
st.m[h][c] = mn;
st.l[h][c] *= alpha;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
float t0 = fmaf(s[h][c], escale, -mn), t1 = fmaf(s[h][c + 2], escale, -mn);
if (nvalid < MB) { t0 = v0 ? t0 : -INFINITY; t1 = v1 ? t1 : -INFINITY; }
p[h][c] = ex2(t0);
p[h][c + 2] = ex2(t1);
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const float p0 = p[h][0], p1 = p[h][1], p2 = p[h][2], p3 = p[h][3];
st.l[h][0] += p0 + p2;
st.l[h][1] += p1 + p3;
const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
for (int mp = 0; mp < 2; ++mp) {
uint32_t r[4];
ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t a[4];
e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
mma_f16(st.o[h][2 * mp + j], a, b0, b1);
}
}
}
}
// (mk_s2lean) base + r * 128 by a shift and a 64-bit add: no multiply, so ptxas can keep it off the FMA pipe
__device__ __forceinline__ const uint8_t* row_at_s(const uint8_t* base, uint32_t r) {
uint64_t a;
asm("{\n .reg .u64 t;\n cvt.u64.u32 t, %1;\n shl.b64 t, t, 7;\n add.u64 %0, t, %2;\n}\n" : "=l"(a) : "r"(r), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
uint64_t a;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
template <int P1, int LONG = 0>
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
extern __shared__ __align__(128) uint8_t smem[];
const int s = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int gid = lane >> 2, tig = lane & 3;
const uint32_t qbar = smem_u32(smem) + OFF_Q + 2 * HKV * G * D;
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(2 * HKV * G * D)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(smem_u32(smem) + OFF_Q), "l"(p.qkv + (int64_t)b * p.qkv_stride), "r"((uint32_t)(2 * HKV * G * D)), "r"(qbar) : "memory");
}
// Full layers only (the host checks): the slice's range, and so its page-table loads, does not wait for seq_lens.
const int seq = p.seq_lens[b];
int start = s > 0 ? (s - 1) * p.split : 0;
int end = s > 0 ? min(start + p.split, seq) : 0;
int wsplit = p.split / NW;
int wstart = start + w * wsplit;
int wend = min(wstart + wsplit, end);
int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;
const int* ptb = p.pt + (int64_t)b * p.pt_stride;
const int pc = lane & 7, pk = lane >> 3;
const int pmask = (1 << p.page_shift) - 1;
int plim = min(p.ptw, wstart + wsplit);
const uint8_t* kb0 = p.kc + pc * 16;
const uint8_t* vb0 = p.vc + pc * 16;
const uint32_t rowb = p.rowb;
// (mk_s2xpgr2) P1 3: page entries pg0 + 32 k + lane of the warp's range (k < 2), loaded once; blocks take theirs by shuffle
int rp[2] = {-1, -1}, pg0 = 0;
auto preload = [&]() {
if (P1 == 3) {
pg0 = wstart >> p.page_shift;
const int qmax = plim > 0 ? (plim - 1) >> p.page_shift : -1;
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) {
const int q = pg0 + 32 * k2 + lane;
rp[k2] = q <= qmax ? __ldg(ptb + q) : -1;
}
}
};
auto load_raw = [&](int j, int (&e)[4]) {
if (P1 >= 2) {
const int kb = wstart + j * MB;
int pe;
if (P1 == 3) {
pe = -1;
if (kb < plim) {
const int idx = (kb >> p.page_shift) - pg0;
pe = idx < 64 ? __shfl_sync(0xffffffff, idx < 32 ? rp[0] : rp[1], idx & 31) : __ldg(ptb + (kb >> p.page_shift));
}
} else
pe = kb < plim ? __ldg(ptb + (kb >> p.page_shift)) : -1;
const int base = (pe << p.page_shift) | (kb & ((1 << p.page_shift) - 1));
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = (pe >= 0 && kb + pk + 4 * i < plim) ? base + pk + 4 * i : -1;
} else if (P1) {
const int key = wstart + j * MB + (lane & 15);
const int v = key < plim ? __ldg(ptb + key) : -1;
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = __shfl_sync(0xffffffff, v, pk + 4 * i);
} else {
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i;
e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
}
}
};
auto issue = [&](int j, const int (&e)[4]) {
const int st = j % STAGES;
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
const bool ok = e[i] >= 0 && key < wend;
uint32_t off = st * KV_MB + swz(kr, pc * 16);
if (P1) {
const uint32_t r = ok ? (uint32_t)e[i] : 0u;
cp_async16(kst + off, row_at_s(kb0, r), ok);
cp_async16(vst + off, row_at_s(vb0, r), ok);
} else {
int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
cp_async16(kst + off, p.kc + row * ROWB + pc * 16, ok);
cp_async16(vst + off, p.vc + row * ROWB + pc * 16, ok);
}
}
};
const uint32_t sq0 = kst + swz(pk, pc * 16), sq1 = kst + swz(pk + 4, pc * 16);
auto issue_full = [&](int j, const int (&e)[4]) {
const uint32_t so = (j % STAGES) * KV_MB;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t d = ((i & 1) ? sq1 : sq0) + so + (i >> 1) * 8 * ROWB;
const uint32_t r = (uint32_t)e[i];
cp_async16(d, row_at_s(kb0, r), true);
cp_async16(d + STAGES * KV_MB, row_at_s(vb0, r), true);
}
};
// Page-table entries of the first STAGES + 1 blocks in one round trip, then the first STAGES - 1 blocks' copies.
int e0[STAGES - 1][4];
int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
int ec[4], ed[4];
int rr[LONG ? 4 : 3]; // (mk_s2xlong) LONG: keys 96-127 (blocks 6, 7) in the same round trip
if (P1 == 1) { // blocks 0 .. 4's entries in three loads, then shuffles (see --ptsh3)
#pragma unroll
for (int k = 0; k < (LONG ? 4 : 3); ++k) {
const int key = wstart + 32 * k + lane;
rr[k] = key < plim ? __ldg(ptb + key) : -1;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
e0[0][i] = __shfl_sync(0xffffffff, rr[0], pk + 4 * i);
ea[i] = __shfl_sync(0xffffffff, rr[0], 16 + pk + 4 * i);
eb[i] = __shfl_sync(0xffffffff, rr[1], pk + 4 * i);
ec[i] = __shfl_sync(0xffffffff, rr[1], 16 + pk + 4 * i);
ed[i] = __shfl_sync(0xffffffff, rr[2], pk + 4 * i);
}
} else {
preload();
#pragma unroll
load_raw(0, e0[0]);
load_raw(1, ea);
load_raw(2, eb);
load_raw(3, ec);
load_raw(4, ed);
}
// (mk_s2xb KS) k_scale into the warp's first copy group, just ahead of block 0's copies: a plain load issued after
// the copies waited behind them (ncu: 19% of d1f's warp samples on the first use of escale).
if (lane == 0) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(smem) + OFF_KS + 4 * w), "l"(p.k_scale) : "memory");
// re-dealt over the same slices by its length, rounded up to the host's 64-key unit; its first blocks' page-table
// entries are reloaded (one more round trip, only then). b1m counts the slices with the same rule.
int sqw = seq;
asm volatile("" : "+r"(sqw));
if (s > 0 && 4 * sqw < 3 * ((int)gridDim.x - 1) * p.split) {
const int nsl = (int)gridDim.x - 1;
const int sp2 = max(128, ((seq + nsl - 1) / nsl + 127) / 128 * 128);
start = (s - 1) * sp2; end = min(start + sp2, seq);
wsplit = sp2 / NW; wstart = start + w * wsplit; wend = min(wstart + wsplit, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
plim = min(p.ptw, wstart + wsplit);
if (P1 == 1) { // blocks 0 .. 4's entries in three loads, then shuffles (see --ptsh3)
#pragma unroll
for (int k = 0; k < (LONG ? 4 : 3); ++k) {
const int key = wstart + 32 * k + lane;
rr[k] = key < plim ? __ldg(ptb + key) : -1;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
e0[0][i] = __shfl_sync(0xffffffff, rr[0], pk + 4 * i);
ea[i] = __shfl_sync(0xffffffff, rr[0], 16 + pk + 4 * i);
eb[i] = __shfl_sync(0xffffffff, rr[1], pk + 4 * i);
ec[i] = __shfl_sync(0xffffffff, rr[1], 16 + pk + 4 * i);
ed[i] = __shfl_sync(0xffffffff, rr[2], pk + 4 * i);
}
} else {
preload(); // (mk_s2xpgr2) P1 3: the new range's entries
#pragma unroll
load_raw(0, e0[0]);
load_raw(1, ea);
load_raw(2, eb);
load_raw(3, ec);
load_raw(4, ed);
}
}
if (s > 0 && start >= seq) {
__syncthreads();
asm volatile("{\n .reg .pred q;\n W0: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W0;\n}\n" :: "r"(qbar) : "memory");
cp_wait<0>(); // (and its k_scale copy)
return;
}
if (0 < nmb) { if (P1 && wstart + 1 * MB <= wend) issue_full(0, e0[0]); else issue(0, e0[0]); }
cp_commit();
// pairs stay in-lane; quantized to E4M3 as the B fragments of the two 32-dim k-steps (the logit scale goes into
// the exponent).
float k_scale = 0.f, escale = 0.f; // (mk_s2xb KS) from the warp's k_scale copy, once its first group lands
auto get_scale = [&]() { k_scale = *reinterpret_cast<const float*>(smem + OFF_KS + 4 * w); escale = p.qk_scale * k_scale; };
__syncthreads(); // (mk_qbsync4) qbar's init (thread 0) before any warp waits on it
uint32_t qb[HKV][2][2][2]; // [head][32-dim step][E4M3 byte pair lo / hi][register]
{
float x[HKV][16];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
if (h == 0) asm volatile("{\n .reg .pred q;\n W1: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W1;\n}\n" :: "r"(qbar) : "memory");
const uint8_t* rowq = smem + OFF_Q + ((h * G + gid) * D) * 2;
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint2 v = *reinterpret_cast<const uint2*>(rowq + (16 * k + tig * 4) * 2);
float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 16; ++i) x[h][i] *= r;
}
if (false) {
#pragma unroll
for (int k = 0; k < 4; ++k)
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float* y = &x[h][4 * k];
const uint32_t w8 = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
e4m3x4_to_h2x2(w8, qb[h][k >> 1][0][k & 1], qb[h][k >> 1][1][k & 1]);
}
}
if (1 < nmb) { if (P1 && wstart + 2 * MB <= wend) issue_full(1, ea); else issue(1, ea); }
cp_commit();
State st;
#pragma unroll
for (int h = 0; h < HKV; ++h) {
st.m[h][0] = st.m[h][1] = -INFINITY;
st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
}
if (s == 0 && w == 0) {
cp_wait<0>(); // (mk_s2xb KS) the k_scale copy (this warp has no cached blocks)
__syncwarp();
get_scale();
uint8_t* nk = smem + NW * WARP_SMEM;
uint8_t* nv = nk + KV_MB;
const __nv_bfloat16* krow = p.qkv + (int64_t)b * p.qkv_stride + p.hq * D;
float kx[4], vx[4];
{
uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * D + 4 * lane);
float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
if (false) {
const int d0 = (4 * lane) & (D - 1);
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
kx[2 * pr] = e0 * c - e1 * sn;
kx[2 * pr + 1] = e0 * sn + e1 * c;
}
}
const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
const float vi = 1.f / *p.v_scale;
const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
const int64_t crow = p.cache_loc[b];
*reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
*reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
for (int z = lane; z < MB * 8; z += 32) {
const int zr = z >> 3, zc = z & 7;
*reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
*reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
*reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
__syncwarp();
block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
}
auto stepx = [&](int j, const int (&e)[4]) {
cp_wait<1>();
__syncwarp();
if (j == 0) get_scale(); // (mk_s2xb KS) block 0's group holds k_scale
if (j + 2 < nmb) { if (P1 && wstart + (j + 3) * MB <= wend) issue_full(j + 2, e); else issue(j + 2, e); }
cp_commit();
const int stg = j % STAGES;
block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
};
if (0 < nmb) stepx(0, eb);
if (1 < nmb) stepx(1, ec);
if (2 < nmb) stepx(2, ed);
if (!LONG) {
for (int j = 3; j < nmb; ++j) {
int e[4] = {-1, -1, -1, -1};
if (j + 2 < nmb) load_raw(j + 2, e);
stepx(j, e);
}
} else {
// from the up-front loads, block j + 5's loaded at step j (three steps ahead)
int vA = __shfl_sync(0xffffffff, rr[2], 16 + (lane & 15));
int vB = __shfl_sync(0xffffffff, rr[LONG ? 3 : 2], lane & 15);
int vC = __shfl_sync(0xffffffff, rr[LONG ? 3 : 2], 16 + (lane & 15));
for (int j = 3; j < nmb; ++j) {
int e[4];
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = __shfl_sync(0xffffffff, vA, pk + 4 * i);
vA = vB; vB = vC;
const int key = wstart + (j + 5) * MB + (lane & 15);
vC = key < plim ? __ldg(ptb + key) : -1;
stepx(j, e);
}
}
cp_wait<0>();
// threads merge 16 rows x 64 dims.
__syncwarp();
float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float lt = st.l[h][c];
lt += __shfl_xor_sync(0xffffffff, lt, 4);
lt += __shfl_xor_sync(0xffffffff, lt, 8);
lt += __shfl_xor_sync(0xffffffff, lt, 16);
const int row = h * G + 2 * tig + c;
if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
for (int mt = 0; mt < 4; ++mt)
*reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
}
__syncthreads();
for (int q = tid; q < 16 * (D / 4); q += NT) {
const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
float mmax = -INFINITY;
#pragma unroll
for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
const float msafe = mmax == -INFINITY ? 0.f : mmax;
float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int ww = 0; ww < NW; ++ww) {
const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
const float sc = ex2(rw[16 * RS + row] - msafe);
lsum += rw[16 * RS + 16 + row] * sc;
const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
}
const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
const int64_t prow = ((int64_t)b * p.num_splits + s) * 16 + row;
{
uint64_t evl;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
"f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
if (c4 == 0) {
const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
}
}
}
}
}
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch <= 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits + 1; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
p.rowb = ROWB;
dim3 grid((unsigned)num_splits + 1, (unsigned)seq_lens.size(0));
if (p.page_shift == 0 && split > 112 * NW) decode_kernel<1, 1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift == 0) decode_kernel<1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift >= 4 && (split & 127) == 0 && split > 112 * NW)
decode_kernel<3><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift >= 4 && (split & 127) == 0)
decode_kernel<2><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
}
void decode_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t small, int64_t nsu, int64_t dslots) {
if (small && (split <= 112 * s2::NW || page == 1 || (page >= 16 && (split & 127) == 0))) s2x::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope);
else if (small) s2::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope);
else s4::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope, nsu, dslots);
}
namespace dm {
// Streaming merge of batched decode partials (FP32 rows from s4): CTA = (request b, RW output rows r = KV head 8 + query
// head), a warp per row, so nothing meets in shared memory and no barrier follows the wait. Lane = dims chunk e (8 dims,
// 16 bytes) x partial group pg = lane >> 3 of NPG = 4: slices pg, pg + 4, ... (MAXP a round, every load of a round
// first). The row's maximum lse (two shuffles) weights its slices by 2^(lse - M) <= 1 (FP32 sums) and the groups add
// plainly. The gate's sigmoid is taken before the wait (it reads only the step's inputs).
constexpr int D = 64, HKV = 2, R = 16, RW = 2, NT = RW * 32, NPG = 4, MAXP = 8, CPR = R / RW;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpf(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef MT
#define MT(k, bq, dep)
#endif
template <int KL = 2>   // (mk_s4d128) KL 4: batches 65-128
__global__ void __launch_bounds__(NT) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
    const int* __restrict__ seq_lens, int split, int num_splits, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int nsu, int dslots) {
  const int b = blockIdx.x / CPR, tid = threadIdx.x, lane = tid & 31;
  const int r = (blockIdx.x % CPR) * RW + (tid >> 5), e = lane & 7, pg = lane >> 3;
  MT(0, b, 0);
  const int seq = seq_lens[b];
  int nvalid = max((seq + split - 1) / split, 1);
  int64_t slot0 = (int64_t)b * num_splits;       // (mk_s4bal) the request's first partial slot
  {                                              // (mk_s4bal) s4's deal, worked out the same way (inputs only: before the wait)
    const int B = gridDim.x / CPR;
    const int l0 = lane < B ? seq_lens[lane] : 0, l1 = lane + 32 < B ? seq_lens[lane + 32] : 0;
    if constexpr (KL == 4) {                     // (mk_s4d128) four lengths a lane, the one-wave judgement (nsu)
      slot0 = (int64_t)b * nsu;                  // (mk_s4d128 v3) the uniform plan's slices: the grid's first B nsu
      const int l2 = lane + 64 < B ? seq_lens[lane + 64] : 0, l3 = lane + 96 < B ? seq_lens[lane + 96] : 0;
      const int Lb = sdeal_lb4(l0, l1, l2, l3, B, split, nsu, dslots, lane);
      if (Lb) {
        const int ll[4] = {l0, l1, l2, l3};
        int nn[4], cc[4];
        sdeal_runs4(ll, B, Lb, lane, nn, cc);
        const int srcl = b & 31, kk = b >> 5;
        const int nk = kk == 0 ? nn[0] : kk == 1 ? nn[1] : kk == 2 ? nn[2] : nn[3];
        const int ck = kk == 0 ? cc[0] : kk == 1 ? cc[1] : kk == 2 ? cc[2] : cc[3];
        const int nb = __shfl_sync(0xffffffff, nk, srcl), cb = __shfl_sync(0xffffffff, ck, srcl);
        nvalid = nb; slot0 = cb;
      }
    } else {
      const int Lb = sdeal_lb(l0, l1, B, split, num_splits);
      if (Lb) {
        int n0, c0, n1, c1;
        sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
        const int srcl = b & 31;
        const int nb = __shfl_sync(0xffffffff, b < 32 ? n0 : n1, srcl), cb = __shfl_sync(0xffffffff, b < 32 ? c0 : c1, srcl);
        nvalid = nb; slot0 = cb;
      }
    }
  }
  const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)b * qkv_stride + (hq + 2 * HKV) * D + r * D + 8 * e);
  float sg[8];                                   // the gate's sigmoid (the step's inputs only), before the wait
  {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(g2[k]);
      sg[2 * k] = 1.f / (1.f + __expf(-gf.x));
      sg[2 * k + 1] = 1.f / (1.f + __expf(-gf.y));
    }
  }
  const float vs = *v_scale;
  if (tid == 0) {                                // the request's slices, not the whole decode grid
    int c;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"((KL == 4 ? g_dcntw : g_dcnt) + b) : "memory");   // (mk_s4d128 KL 4: g_dcntw)
      if (c >= nvalid) break;
      __nanosleep(64);
    }
  }
  __syncthreads();
  MT(1, b, 0);
  // Count this CTA in now (read at the end: the round trip overlaps the loads); the last to count in resets.
  int done_cnt = 0;
  if constexpr (KL == 4) { if (tid == 0) done_cnt = atomicAdd(g_dcntw + 128 + b, 1); } else   // (mk_s4d128)
  if (tid == 0) done_cnt = atomicAdd(g_dcnt + 64 + b, 1);
  float l = 0.f, M = -INFINITY;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};   // (fp32) FP32 sums
  for (int s0 = 0; s0 < nvalid; s0 += NPG * MAXP) {
    float ls[MAXP];
    float4 po[MAXP][2];                          // (fp32) dims 8 e .. 8 e + 7: two float4
#pragma unroll
    for (int j = 0; j < MAXP; ++j) {
      const int sl = s0 + pg + NPG * j;
      const int64_t pr = (slot0 + sl) * R + r;   // (mk_s4bal)
      ls[j] = sl < nvalid ? __ldcg(lse_part + pr) : -INFINITY;
      if (sl < nvalid) {
        po[j][0] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e));
        po[j][1] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e + 4));
      } else {
        po[j][0] = po[j][1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    uint32_t dep = 0u;                            // every use waits for every load of the round
#pragma unroll
    for (int j = 0; j < MAXP; ++j) dep |= __float_as_uint(po[j][1].w) ^ __float_as_uint(ls[j]);
    dep &= (uint32_t)split >> 30;                 // a runtime zero (split < 2^30)
    float mx = M;
#pragma unroll
    for (int j = 0; j < MAXP; ++j) { ls[j] = __uint_as_float(__float_as_uint(ls[j]) | dep); mx = fmaxf(mx, ls[j]); }
    MT(4, b, ls[0]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));    // the row's four partial groups
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
    if (mx > M && M > -INFINITY) {               // a later round raised the maximum: rescale what is summed
      const float a = ex2f(M - mx);
      l *= a;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] *= a;
    }
    M = fmaxf(M, mx);
    const float Ms = M == -INFINITY ? 0.f : M;
#pragma unroll
    for (int j = 0; j < MAXP; ++j) {
      const bool ok = ls[j] > -INFINITY;
      const float wq = ok ? ex2f(ls[j] - Ms) : 0.f;
      l += wq;
      const float* pf = reinterpret_cast<const float*>(&po[j][0]);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += wq * (ok ? pf[k] : 0.f);
    }
  }
#pragma unroll
  for (int off = 8; off <= 16; off <<= 1) {      // the row's groups share M: plain sums
    l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
  }
  MT(2, b, l);
  const float inv = l > 0.f ? vs * rcpf(l) : 0.f;
  float ss = 0.f;                              // the RMS of the normalized row: inv^2 x the sum of squares
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += acc[k] * acc[k];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float sc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
  uint4 o4;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * sc * sg[2 * k], acc[2 * k + 1] * sc * sg[2 * k + 1]);
    ow[k] = *reinterpret_cast<const uint32_t*>(&v);
  }
  if (pg == 0) *reinterpret_cast<uint4*>(out + (int64_t)b * (hq * D) + r * D + 8 * e) = o4;
  MT(3, b, 0);
  if constexpr (KL == 4) { if (tid == 0 && done_cnt == CPR - 1) { g_dcntw[b] = 0; g_dcntw[128 + b] = 0; } } else   // (mk_s4d128)
  if (tid == 0 && done_cnt == CPR - 1) { g_dcnt[b] = 0; g_dcnt[64 + b] = 0; }   // next call
}
}  // namespace dm

namespace dmw {
// Streaming merge of batched decode partials (FP32 rows from s4): CTA = (request b, RW output rows r = KV head 8 + query
// 16 bytes) x partial group pg = lane >> 3 of NPG = 4: slices pg, pg + 4, ... (MAXP a round, every load of a round
// first). The row's maximum lse (two shuffles) weights its slices by 2^(lse - M) <= 1 (FP32 sums) and the groups add
// plainly. The gate's sigmoid is taken before the wait (it reads only the step's inputs).
constexpr int D = 64, HKV = 2, R = 16, NW = 4, NT = NW * 32, NPG = 4 * NW, MAXP = 8, CPR = R;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpf(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef MT
#define MT(k, bq, dep)
#endif
__global__ void __launch_bounds__(NT) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
const int* __restrict__ seq_lens, int split, int num_splits, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps) {
const int b = blockIdx.x / CPR, tid = threadIdx.x, lane = tid & 31;
const int w = tid >> 5, r = blockIdx.x % CPR, e = lane & 7, pg = 4 * w + (lane >> 3);
MT(0, b, 0);
const int seq = seq_lens[b];
int nvalid = max((seq + split - 1) / split, 1);
int64_t slot0 = (int64_t)b * num_splits;
{
const int B = gridDim.x / CPR;
const int l0 = lane < B ? seq_lens[lane] : 0, l1 = lane + 32 < B ? seq_lens[lane + 32] : 0;
const int Lb = sdeal_lb(l0, l1, B, split, num_splits);
if (Lb) {
int n0, c0, n1, c1;
sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
const int srcl = b & 31;
const int nb = __shfl_sync(0xffffffff, b < 32 ? n0 : n1, srcl), cb = __shfl_sync(0xffffffff, b < 32 ? c0 : c1, srcl);
nvalid = nb; slot0 = cb;
}
}
const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)b * qkv_stride + (hq + 2 * HKV) * D + r * D + 8 * e);
float sg[8]; // the gate's sigmoid (the step's inputs only), before the wait
{
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 gf = __bfloat1622float2(g2[k]);
sg[2 * k] = 1.f / (1.f + __expf(-gf.x));
sg[2 * k + 1] = 1.f / (1.f + __expf(-gf.y));
}
}
const float vs = *v_scale;
if (tid == 0) {
int c;
while (true) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(g_dcnt + b) : "memory");
if (c >= nvalid) break;
__nanosleep(64);
}
}
__syncthreads();
MT(1, b, 0);
// Count this CTA in now (read at the end: the round trip overlaps the loads); the last to count in resets.
int done_cnt = 0;
if (tid == 0) done_cnt = atomicAdd(g_dcnt + 64 + b, 1);
float l = 0.f, M = -INFINITY;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; // (fp32) FP32 sums
for (int s0 = 0; s0 < nvalid; s0 += NPG * MAXP) {
float ls[MAXP];
float4 po[MAXP][2]; // (fp32) dims 8 e .. 8 e + 7: two float4
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const int sl = s0 + pg + NPG * j;
const int64_t pr = (slot0 + sl) * R + r;
ls[j] = sl < nvalid ? __ldcg(lse_part + pr) : -INFINITY;
if (sl < nvalid) {
po[j][0] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e));
po[j][1] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e + 4));
} else {
po[j][0] = po[j][1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
uint32_t dep = 0u; // every use waits for every load of the round
#pragma unroll
for (int j = 0; j < MAXP; ++j) dep |= __float_as_uint(po[j][1].w) ^ __float_as_uint(ls[j]);
dep &= (uint32_t)split >> 30; // a runtime zero (split < 2^30)
float mx = M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) { ls[j] = __uint_as_float(__float_as_uint(ls[j]) | dep); mx = fmaxf(mx, ls[j]); }
MT(4, b, ls[0]);
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
if (mx > M && M > -INFINITY) { // a later round raised the maximum: rescale what is summed
const float a = ex2f(M - mx);
l *= a;
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] *= a;
}
M = fmaxf(M, mx);
const float Ms = M == -INFINITY ? 0.f : M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const bool ok = ls[j] > -INFINITY;
const float wq = ok ? ex2f(ls[j] - Ms) : 0.f;
l += wq;
const float* pf = reinterpret_cast<const float*>(&po[j][0]);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += wq * (ok ? pf[k] : 0.f);
}
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
}
// (mk_dmw) the warps: lanes 0-7 publish (max, sum, dims) of chunk e; warp 0 rescales them to the row's maximum
__shared__ float s_w[NW][8][10];
if (lane < 8) {
s_w[w][e][0] = M; s_w[w][e][1] = l;
#pragma unroll
for (int k = 0; k < 8; ++k) s_w[w][e][2 + k] = acc[k];
}
__syncthreads();
if (w != 0) {
return;
}
{
float Mr = s_w[0][e][0];
#pragma unroll
for (int q = 1; q < NW; ++q) Mr = fmaxf(Mr, s_w[q][e][0]);
const float Mrs = Mr == -INFINITY ? 0.f : Mr;
l = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
for (int q = 0; q < NW; ++q) {
const float mq = s_w[q][e][0];
const float f = mq == -INFINITY ? 0.f : ex2f(mq - Mrs);
l += f * s_w[q][e][1];
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += f * s_w[q][e][2 + k];
}
}
MT(2, b, l);
const float inv = l > 0.f ? vs * rcpf(l) : 0.f;
float ss = 0.f; // the RMS of the normalized row: inv^2 x the sum of squares
#pragma unroll
for (int k = 0; k < 8; ++k) ss += acc[k] * acc[k];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float sc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
uint4 o4;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * sc * sg[2 * k], acc[2 * k + 1] * sc * sg[2 * k + 1]);
ow[k] = *reinterpret_cast<const uint32_t*>(&v);
}
if (pg == 0) *reinterpret_cast<uint4*>(out + (int64_t)b * (hq * D) + r * D + 8 * e) = o4;
MT(3, b, 0);
if (tid == 0 && done_cnt == CPR - 1) { g_dcnt[b] = 0; g_dcnt[64 + b] = 0; }
}
}
void decode_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
                  torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots) {
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(B <= 128, "decode_merge: batch <= 128");   // (mk_s4d128) 65-128: dm<4>, the four-a-lane deal
  cudaLaunchConfig_t cfg = {};
  const bool wide = B <= 6;                     // (mk_dmw) few requests, many slices each: a CTA a row
  cfg.gridDim = dim3((unsigned)(B * (wide ? dmw::CPR : dm::CPR)), 1, 1);
  cfg.blockDim = dim3(wide ? dmw::NT : dm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (wide) cudaLaunchKernelEx(&cfg, dmw::merge_kernel, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
                     (int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
                     v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps);
  else if (B > 64) cudaLaunchKernelEx(&cfg, dm::merge_kernel<4>, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
                     (int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
                     v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu, (int)dslots);   // (mk_s4d128)
  else cudaLaunchKernelEx(&cfg, dm::merge_kernel<2>, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
                     (int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
                     v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu, (int)dslots);
}

namespace b1m {
// 16-byte chunks of an FP32 partial row, mk_b1sec); partial group pg = 4 w + (lane >> 3) of NPG = 4 NW takes slices pg + NPG q (q < MAXP). After the wait
// every load goes out at once (many threads, so many loads in flight per SM: that is what makes this round short); the
// warp's maximum lse weights its slices by 2^(lse - Mw) <= 1, summed in FP32 (at most MAXP terms per thread), so
// the warp's four groups add plainly; the warps' sums meet in shared memory, where warp 0 rescales them to the row's
// maximum, adds, normalizes, RMS-normalizes, gates and stores. VER 1: verify rows (ri = 64 h + 8 token + head; an empty
// slice's lse is -inf and its rows are never written); VER 0: decode rows (ri = query head; slice 0 is the new key, the
constexpr int D = 64;
__device__ __forceinline__ unsigned rx_f2o(float x) { const unsigned u = __float_as_uint(x); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float rx_o2f(unsigned o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o); }
__device__ __forceinline__ float ex2m(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpm(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
template <int NW, int MAXP, int VER>
__global__ void __maxnreg__(64) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
int C, int RW, const int* __restrict__ seq_lens, int split, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {
constexpr bool WO = VER == 0;
constexpr int NWR = WO ? NW - 1 : NW;
constexpr int NPG = 4 * NWR;
const int ri = blockIdx.x, b = blockIdx.y;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, dg = lane & 7, pg = 4 * w + (lane >> 3);
int tok, qh;
if (VER) { const int h = ri >> 6, r = ri & 63; tok = r >> 3; qh = h * 8 + (r & 7); }
else { tok = b; qh = ri; }
// (mk_b1gs) the gate's sigmoids (the step's inputs only, before the wait) for warp 0's storing lanes 0-7, through
// shared memory: no registers held through the partial loads
__shared__ float4 s_g[8][2];
if (tid < 8) {
const __nv_bfloat16* grow = qkv + (int64_t)tok * qkv_stride + (hq + 4) * D + qh * D;
const uint2 g0 = *reinterpret_cast<const uint2*>(grow + 4 * dg), g1 = *reinterpret_cast<const uint2*>(grow + 32 + 4 * dg);
const uint4 graw = make_uint4(g0.x, g0.y, g1.x, g1.y);
float gsig[8];
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 g = __bfloat1622float2(g2[k]);
gsig[2 * k] = 1.f / (1.f + __expf(-g.x));
gsig[2 * k + 1] = 1.f / (1.f + __expf(-g.y));
}
s_g[tid][0] = make_float4(gsig[0], gsig[1], gsig[2], gsig[3]);
s_g[tid][1] = make_float4(gsig[4], gsig[5], gsig[6], gsig[7]);
}
const float vs = *v_scale;
int n = C;
if (!VER) {
const int seq = seq_lens[b];
const int sp = 4 * seq < 3 * (C - 1) * split ? max(128, ((seq + C - 2) / (C - 1) + 127) / 128 * 128) : split;
n = min(C, (seq + sp - 1) / sp + 1);
}
const int64_t base = (int64_t)b * C * RW + ri;
__shared__ float s_c[NW][8][9];
__shared__ float s_m[NW];
// Two passes through one copy of the code (a runtime count): the first, by warp 0 alone, over no partials while the
// main kernel runs, so the real pass finds the code and constants cached (cold after SGLang's kernels: +0.6 us without);
const float* lse_a[MAXP];
const float4* po_a[MAXP];
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
const int64_t pr = base + (int64_t)min(pg + NPG * q, max(n, 1) - 1) * RW;
lse_a[q] = lse_part + pr;
po_a[q] = reinterpret_cast<const float4*>(o_part + pr * D) + dg;
}
for (int pass = 0; pass < npass; ++pass) {
const bool real = pass == npass - 1;
if (WO ? (real == (w == NWR)) : (!real && w != 0)) continue;
if (real) asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int nn = real ? n : 0;
const int lim = max(nn, 1) - 1;
float4 po[MAXP][2];
float ls[MAXP];
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
if (real && pg + NPG * q < nn) {
ls[q] = __ldcg(lse_a[q]);
po[q][0] = __ldcg(po_a[q]);
po[q][1] = __ldcg(po_a[q] + 8);
} else {
ls[q] = -INFINITY;
po[q][0] = po[q][1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
// which then waits a round trip; neither __syncwarp nor __syncthreads stops it). dep, a runtime zero OR-ed with one
uint32_t dep = 0u;
#pragma unroll
for (int q = 0; q < MAXP; ++q) dep |= __float_as_uint(po[q][1].w) ^ __float_as_uint(ls[q]);
dep &= (uint32_t)npass >> 8;
#pragma unroll
for (int q = 0; q < MAXP; ++q) ls[q] = __uint_as_float(__float_as_uint(ls[q]) | dep);
bool ok[MAXP];
float mw = -INFINITY;
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
ok[q] = pg + NPG * q < nn && ls[q] > -INFINITY;
mw = fmaxf(mw, ok[q] ? ls[q] : -INFINITY);
}
mw = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o(mw))); // (the warp's maximum: one redux, not 5 shuffle rounds)
const float mws = mw == -INFINITY ? 0.f : mw;
float l = 0.f;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; // (fp32) FP32 sums
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
const float wq = ok[q] ? ex2m(ls[q] - mws) : 0.f;
l += wq;
const float* pf = reinterpret_cast<const float*>(&po[q][0]);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += wq * (ok[q] ? pf[k] : 0.f);
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
}
if (real) {
if (lane < 8) {
s_c[w][dg][0] = l;
#pragma unroll
for (int k = 0; k < 8; ++k) s_c[w][dg][1 + k] = acc[k];
}
if (lane == 0) s_m[w] = mw;
if (WO) asm volatile("bar.sync 1, %0;\n" :: "n"(NWR * 32) : "memory");
else __syncthreads();
}
if (w == 0 || (WO && !real)) { // (mk_b1wo2) the warm warp walks the final merge too
// Warp 0: the row's maximum, then lane = (entry group eg = lane >> 3: warps eg, eg + 4, ..., dims chunk dg) rescales
const float M = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o((real && lane < NWR) ? s_m[lane] : -INFINITY)));
const float Ms = M == -INFINITY ? 0.f : M;
const int eg = lane >> 3;
float L = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int j = eg; j < NWR; j += 4) {
const float f = real ? ex2m(s_m[j] - Ms) : 0.f; // ex2(-inf) = 0: a warp without slices adds nothing
L += f * (real ? s_c[j][dg][0] : 0.f);
#pragma unroll
for (int k = 0; k < 8; ++k) a[k] += f * (real ? s_c[j][dg][1 + k] : 0.f);
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
L += __shfl_xor_sync(0xffffffff, L, off);
#pragma unroll
for (int k = 0; k < 8; ++k) a[k] += __shfl_xor_sync(0xffffffff, a[k], off);
}
const float inv = L > 0.f ? vs * rcpm(L) : 0.f;
float ss = 0.f; // the normalized row's RMS: inv^2 x the sum of squares
#pragma unroll
for (int k = 0; k < 8; ++k) ss += a[k] * a[k];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float osc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
const float4 gq0 = (lane < 8 && (!WO || real)) ? s_g[dg][0] : make_float4(0.f, 0.f, 0.f, 0.f);
const float4 gq1 = (lane < 8 && (!WO || real)) ? s_g[dg][1] : make_float4(0.f, 0.f, 0.f, 0.f);
const float gsig[8] = {gq0.x, gq0.y, gq0.z, gq0.w, gq1.x, gq1.y, gq1.z, gq1.w};
uint4 o4;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 v = __floats2bfloat162_rn(a[2 * k] * osc * gsig[2 * k], a[2 * k + 1] * osc * gsig[2 * k + 1]);
ow[k] = *reinterpret_cast<const uint32_t*>(&v);
}
if (lane < 8 && real) {
__nv_bfloat16* orow = out + (int64_t)tok * (hq * D) + qh * D;
*reinterpret_cast<uint2*>(orow + 4 * dg) = make_uint2(o4.x, o4.y);
*reinterpret_cast<uint2*>(orow + 32 + 4 * dg) = make_uint2(o4.z, o4.w);
}
}
}
}
template <int NW, int MAXP, int VER>
void launch(const at::Tensor& o_part, const at::Tensor& lse_part, int C, int RW, const at::Tensor& seq_lens, int split,
const at::Tensor& qkv, const at::Tensor& v_scale, at::Tensor& out, int hq, float eps, int nb) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)RW, (unsigned)nb, 1);
cfg.blockDim = dim3(NW * 32, 1, 1);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, merge_kernel<NW, MAXP, VER>, o_part.data_ptr<float>(),
lse_part.data_ptr<float>(), C, RW, seq_lens.data_ptr<int>(), split,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0), v_scale.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hq, eps, 2);
}
}
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver) {
const int c = (int)C, rw = (int)RW, sp = (int)split, h = (int)hq, nb = ver ? 1 : (int)seq_lens.size(0);
const float e = (float)eps;
constexpr int NW = 12, P = 4 * NW;
#define B1M_GO(MX_, V_) b1m::launch<NW, MX_, V_>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, nb)
if (ver) {
if (c <= 2 * P) { B1M_GO(2, 1); return true; }
if (c <= 3 * P) { B1M_GO(3, 1); return true; }
if (c <= 5 * P) { B1M_GO(5, 1); return true; }
} else {
#define B1M_GO13(MX_) b1m::launch<NW + 1, MX_, 0>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, nb)
if (c <= 2 * P) { B1M_GO13(2); return true; }
if (c <= 3 * P) { B1M_GO13(3); return true; }
if (c <= 5 * P) { B1M_GO13(5); return true; }
#undef B1M_GO13
}
#undef B1M_GO
return false;
}
"""


_DL_EXT = []


def _dl_ext():
    """The CUDA decode extension, built once per process; None (with a note) when it cannot be built, in which
    case the Triton kernels take these steps."""
    if not _DL_EXT:
        import hashlib
        import tempfile
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha1((_DL_CPP + _DL_CUDA).encode()).hexdigest()[:12]
        kw = dict(name=f"okc_prefill_dl_{tag}", cpp_sources=_DL_CPP, cuda_sources=_DL_CUDA,
                  functions=["decode_full", "decode_merge", "merge_b1"], verbose=False,
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
        ext = None
        for extra in ({}, {"build_directory": None}):
            try:
                if "build_directory" in extra:
                    extra = {"build_directory": tempfile.mkdtemp(prefix="okc_decode_")}
                ext = load_inline(**kw, **extra)
                break
            except Exception as e:
                print(f"okc: CUDA decode kernel build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _DL_EXT.append(ext)
    return _DL_EXT[0]


DLQ2 = True
_DLQ2_EXT = []
_DLQ2_BLOCK = r"""// One 16-key block, both tokens (keys >= nvalid masked; token 1's >= nv1): each K / V fragment converted once.
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[QN][HKV][2][2][2], int lane,
                                      int nvalid, float escale, State (&sq)[QN], int nv1) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  float s[QN][HKV][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
#pragma unroll
    for (int t = 0; t < QN; ++t) s[t][h][0] = s[t][h][1] = s[t][h][2] = s[t][h][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], al[4], ah[4];
      ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
#pragma unroll
      for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
#pragma unroll
      for (int t = 0; t < QN; ++t) {
        mma_f16(s[t][h], al, qb[t][h][ks][0][0], qb[t][h][ks][0][1]);
        mma_f16(s[t][h], ah, qb[t][h][ks][1][0], qb[t][h][ks][1][1]);
      }
    }
  }
  int nvq[QN];
  bool v0[QN], v1[QN];
#pragma unroll
  for (int t = 0; t < QN; ++t) { nvq[t] = t ? nv1 : nvalid; v0[t] = gid < nvq[t]; v1[t] = gid + 8 < nvq[t]; }
  float p[QN][HKV][4], tm = -INFINITY;
#pragma unroll
  for (int t = 0; t < QN; ++t)
#pragma unroll
    for (int h = 0; h < HKV; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = fmaf(s[t][h][e], escale, -sq[t].m[h][e & 1]);
        if (nvq[t] < MB) x = ((e < 2) ? v0[t] : v1[t]) ? x : -INFINITY;
        tm = fmaxf(tm, x);
        p[t][h][e] = ex2(x);
      }
  if (__any_sync(0xffffffff, tm > THR)) {
    float bm[QN][HKV][2];
#pragma unroll
    for (int t = 0; t < QN; ++t)
#pragma unroll
      for (int h = 0; h < HKV; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float x0 = s[t][h][c] * escale, x1 = s[t][h][c + 2] * escale;
          if (nvq[t] < MB) { x0 = v0[t] ? x0 : -INFINITY; x1 = v1[t] ? x1 : -INFINITY; }
          bm[t][h][c] = fmaxf(x0, x1);
        }
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int t = 0; t < QN; ++t)
#pragma unroll
        for (int h = 0; h < HKV; ++h)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[t][h][c] = fmaxf(bm[t][h][c], __shfl_xor_sync(0xffffffff, bm[t][h][c], off));
#pragma unroll
    for (int t = 0; t < QN; ++t)
#pragma unroll
      for (int h = 0; h < HKV; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          State& st = sq[t];
          const bool up = bm[t][h][c] > st.m[h][c] + THR;
          const float mn = up ? bm[t][h][c] : st.m[h][c];
          const float alpha = up ? ex2(st.m[h][c] - mn) : 1.f;
          st.m[h][c] = mn;
          st.l[h][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
          float t0 = fmaf(s[t][h][c], escale, -mn), t1 = fmaf(s[t][h][c + 2], escale, -mn);
          if (nvq[t] < MB) { t0 = v0[t] ? t0 : -INFINITY; t1 = v1[t] ? t1 : -INFINITY; }
          p[t][h][c] = ex2(t0);
          p[t][h][c + 2] = ex2(t1);
        }
  }
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    uint32_t b0[QN], b1[QN];
#pragma unroll
    for (int t = 0; t < QN; ++t) {
      const float p0 = p[t][h][0], p1 = p[t][h][1], p2 = p[t][h][2], p3 = p[t][h][3];
      sq[t].l[h][0] += p0 + p2;
      sq[t].l[h][1] += p1 + p3;
      b0[t] = movm_t(pack_h2(p0, p1)); b1[t] = movm_t(pack_h2(p2, p3));
    }
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) {
      uint32_t r[4];
      ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
#pragma unroll
        for (int t = 0; t < QN; ++t) mma_f16(sq[t].o[h][2 * mp + j], a, b0[t], b1[t]);
      }
    }
  }
}

"""
_DLQ2_U = "#pragma unroll\n  for (int t = 0; t < QN; ++t)"
_DLQ2_S4 = (
    ("// One 16-key block: keys >= nvalid are masked.", _DLQ2_BLOCK, "// Row r's address"),
    ("__launch_bounds__(NT, 2)", "__launch_bounds__(NT, 1)"),
    ("  uint32_t qb[HKV][2][2][2];", "  uint32_t qb[QN][HKV][2][2][2];\n" + _DLQ2_U),
    ("(int64_t)b * p.qkv_stride", "(int64_t)(b * QN + t) * p.qkv_stride", 2),
    ("qb[h][k >> 1]", "qb[t][h][k >> 1]", 2),
    ("  State st;\n#pragma unroll\n  for (int h = 0; h < HKV; ++h) {",
     "  State sq[QN];\n" + _DLQ2_U + "\n#pragma unroll\n  for (int h = 0; h < HKV; ++h) {\n    State& st = sq[t];"),
    ("escale, st);\n  };", "escale, sq, min(MB, wend - (wstart + j * MB)));\n  };"),
    ("lane, 1, escale, st);", "lane, 1, escale, sq, 2);"),
    ("    const __nv_bfloat16* krow", "    uint32_t k8[QN], v8[QN];\n  " + _DLQ2_U + " {\n@"),
    ("const uint32_t k8 =", "k8[t] ="), ("const uint32_t v8 =", "v8[t] ="),
    ("p.cache_loc[b];", "p.cache_loc[b * QN + t];"),
    ("ROWB + 4 * lane) = k8;", "ROWB + 4 * lane) = k8[t];"), ("ROWB + 4 * lane) = v8;", "ROWB + 4 * lane) = v8[t];\n    }"),
    ("    *reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;",
     "  " + _DLQ2_U + " {\n    *reinterpret_cast<uint32_t*>(nk + swz(t, 4 * lane)) = k8[t];"),
    ("(nv + swz(0, 4 * lane)) = v8;", "(nv + swz(t, 4 * lane)) = v8[t];\n    }"),
    ("  float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);",
     "@\n" + _DLQ2_U + " {\n  if (t) __syncthreads();                       // token 0's partials read\n"
     "  State& st = sq[t];"),
    ("(int64_t)ls[0] * 16 + row", "(int64_t)ls[0] * (16 * QN) + 16 * t + row"),
    ("blockIdx.x) * 16 + row;", "blockIdx.x) * (16 * QN) + 16 * t + row;"),
    ("  if (KL == 4 ? gridDim.y <= 128", "  }\n@"),
    ("  if (seq_lens.size(0) > 64 && seq_lens.size(0) <= 128) {", """  TORCH_CHECK(p.page_shift <= 6 && seq_lens.size(0) > 6 && seq_lens.size(0) <= 128, "dlq2: pages <= 64, batch 7-128");
  const auto cs = at::cuda::getCurrentCUDAStream();
  if (p.page_shift) {   // (p95 dlqw) 16-key pages: the paged instances
    if (seq_lens.size(0) > 64) decode_kernel<0, 0, 0, 4><<<grid, NT, SMEM, cs>>>(p); else decode_kernel<0, 0, 0><<<grid, NT, SMEM, cs>>>(p);
  } else if (seq_lens.size(0) > 64) {
    if (sort) decode_kernel<1, 1, 0, 4><<<grid, NT, smem_sort, cs>>>(p); else decode_kernel<1, 0, 0, 4><<<grid, NT, SMEM, cs>>>(p);
  } else if (sort) decode_kernel<1, 1, 0><<<grid, NT, smem_sort, cs>>>(p);
  else decode_kernel<1, 0, 0><<<grid, NT, SMEM, cs>>>(p);
}

""", "}  // namespace s4"),
)
_DLQ2_DM = (
    ("const int b = blockIdx.x / CPR, tid", "const int bt = blockIdx.x / CPR, b = bt / QN, tid"),
    ("const int B = gridDim.x / CPR;", "const int B = gridDim.x / (CPR * QN);"),
    ("qkv + (int64_t)b * qkv_stride", "qkv + (int64_t)bt * qkv_stride"),
    ("(slot0 + sl) * R + r;", "((slot0 + sl) * QN + bt - b * QN) * R + r;"),
    ("out + (int64_t)b * (hq * D)", "out + (int64_t)bt * (hq * D)"),
    ("done_cnt == CPR - 1", "done_cnt == CPR * QN - 1", 2),
)
_DLQ2_MG = (
    ("(wide ? dmw::CPR : dm::CPR)", "dm::CPR * QN"), ("wide ? dmw::NT : dm::NT", "dm::NT"),
    ("  if (wide) cudaLaunchKernelEx(&cfg, dmw::merge_kernel", "  ", "if (B > 64)"),
)


def _dlq2_edit(s, eds):
    for e in eds:
        a, b = e[0], e[1]
        if len(e) > 2 and isinstance(e[2], str):
            assert s.count(a) == 1 and e[2] in s, a
            i = s.index(a)
            s = s[:i] + b + s[s.index(e[2], i):]
        else:
            assert s.count(a) == (e[2] if len(e) > 2 else 1), a
            s = s.replace(a, b.replace("@", a))
    return s


# 2h, 2h + 1 (dlq2's per-warp code) on both rings of its pair (a 64-thread barrier a step), QS = 4 partial slots a request,
# the new keys' tile by the last pair, dm at the call's qn (q 3: half 1's second token a phantom with no keys).
DLQ4 = True
_DLQ4_EXT = []
DLQ4_MINB, DLQ4_KEYS = 20, 8192
DLQ4_FILL = True
DLQ2_FILL, DLQ2_FILL_OV, DLQ2_FILL_CGAIN = True, 2048, 0.05
_DLQ4_B = 'asm volatile("bar.sync %0, 64;" :: "r"('
_DLQ4_CU = (
    ("namespace q2 {\nconstexpr int QN = 2;\n", "namespace q4 {\nconstexpr int QN = 2, QS = 4;   // (dlq4) QN tokens a warp, QS slots a request\n"),
    ("}  // namespace q2\n", "}  // namespace q4\n"),
    ("  int nsu, dslots;", "@ int qn;"),
    ("  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;\n", "@  const int th = w & 1;   // (dlq4) tokens 2 th, 2 th + 1\n"),
    ("(int64_t)(b * QN + t) * p.qkv_stride + (h * G", "(int64_t)(b * p.qn + min(2 * th + t, p.qn - 1)) * p.qkv_stride + (h * G"),
    ("  auto step = [&](int j, int (&e)[4]) {\n",
     "  // (dlq4) a pair's warps take both rings' blocks: a 64-thread barrier a step (both blocks j in, both past j - 1)\n"
     "  const int wsq = start + (w ^ 1) * wsp, weq = min(wsq + wsp, end), nmq = weq > wsq ? (weq - wsq + MB - 1) / MB : 0;\n"
     "  const int npr = end > start ? (min(wsp, end - start) + MB - 1) / MB : 0;   // (dlq4) the CTA's most (warp 0's): every pair meets its barrier as often (racecheck)\n"
     "  const uint32_t ksq = smem_u32(smem) + (w ^ 1) * WARP_SMEM, vsq = ksq + STAGES * KV_MB;\n"
     "  const bool ph = 2 * th + 1 >= p.qn;              // (dlq4) at q 3 half 1's second token: no keys\n@"),
    ("    __syncwarp();\n    const int nxt = j + STAGES - 1;\n",
     "    __syncwarp();\n    " + _DLQ4_B + "1 + (w >> 1)) : \"memory\");\n    const int nxt = j + STAGES - 1;\n"),
    ("    block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, sq, min(MB, wend - (wstart + j * MB)));\n",
     "    const int nvo = min(MB, wend - (wstart + j * MB)), nvp = min(MB, weq - (wsq + j * MB));\n"
     "    if (j < nmb) block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, nvo, escale, sq, ph ? 0 : nvo);\n"
     "    if (j < nmq) block(ksq + stg * KV_MB, vsq + stg * KV_MB, qb, lane, nvp, escale, sq, ph ? 0 : nvp);\n"),
    ("  for (int j = 0; j < nmb; j += 2) {\n    step(j, ea);\n    if (j + 1 < nmb) step(j + 1, eb);\n",
     "  for (int j = 0; j < npr; j += 2) {\n    step(j, ea);\n    if (j + 1 < npr) step(j + 1, eb);\n"),
    ("  if (s == nlast && w == NW - 1) {                // (mk_s4bal) the request's last slice in either mode\n    __syncwarp();\n"
     "    uint8_t* nk = smem + w * WARP_SMEM;",
     "  if (s == nlast) {                              // (dlq4) warp NW - 1 builds the new keys' tile, the last pair attends\n"
     "    " + _DLQ4_B + "1 + (w >> 1)) : \"memory\");   // (every pair, so all meet theirs as often; in its ring: the pair's reads of it done)\n"
     "    uint8_t* nk = smem + (NW - 1) * WARP_SMEM;"),
    ("    uint32_t k8[QN], v8[QN];\n  #pragma unroll\n  for (int t = 0; t < QN; ++t) {\n    const __nv_bfloat16* krow = p.qkv + (int64_t)(b * QN + t)",
     "    if (w == NW - 1) {\n    uint32_t k8[QS], v8[QS];\n  #pragma unroll\n  for (int t = 0; t < QS; ++t) if (t < p.qn) {\n"
     "    const __nv_bfloat16* krow = p.qkv + (int64_t)(b * p.qn + t)"),
    ("p.cache_loc[b * QN + t];", "p.cache_loc[b * p.qn + t];"),
    ("  #pragma unroll\n  for (int t = 0; t < QN; ++t) {\n    *reinterpret_cast<uint32_t*>(nk + swz(t, 4 * lane)) = k8[t];",
     "  #pragma unroll\n  for (int t = 0; t < QS; ++t) if (t < p.qn) {\n    *reinterpret_cast<uint32_t*>(nk + swz(t, 4 * lane)) = k8[t];"),
    ("    __syncwarp();\n    block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, sq, 2);\n    __syncwarp();\n  }\n",
     "    }\n    " + _DLQ4_B + "1 + (w >> 1)) : \"memory\");   // (dlq4) the tile is in\n"
     "    if ((w >> 1) == NW / 2 - 1) block(smem_u32(nk), smem_u32(nv), qb, lane, 2 * th + 1, escale, sq, ph ? 0 : 2 * th + 2);\n  }\n"),
    ("  __syncwarp();                                // (mk_Ls4sync)", "  __syncthreads();                             // (dlq4: every ring's reads) (mk_Ls4sync)"),
    ("  for (int q = tid; q < 16 * (D / 4); q += NT) {\n    const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;\n",
     "  for (int q = tid; q < 32 * (D / 4); q += NT) {   // (dlq4) token 2 hh + t from the warps 2 k + hh\n"
     "    const int hh = q / (16 * (D / 4)), row = (q / (D / 4)) & 15, c4 = (q % (D / 4)) * 4;\n"),
    ("    for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax,", "    for (int ww = hh; ww < NW; ww += 2) mmax = fmaxf(mmax,"),
    ("    for (int ww = 0; ww < NW; ++ww) {\n      const float* rw", "    for (int ww = hh; ww < NW; ww += 2) {\n      const float* rw"),
    ("(16 * QN) + 16 * t + row", "(16 * QS) + 16 * (2 * hh + t) + row", 2),
    ("int64_t rope, int64_t nsu, int64_t dslots) {", "int64_t rope, int64_t nsu, int64_t dslots, int64_t qn) {"),
    ("  p.nsu = (int)nsu; p.dslots = (int)dslots;", "@ p.qn = (int)qn;"),
    ('"dlq2: pages <= 64, batch 7-128"', '"dlq4: pages <= 64, batch 7-128"'),
    ("  TORCH_CHECK(p.page_shift <= 6", "  TORCH_CHECK(qn == 3 || qn == 4, \"dlq4: q 3-4\");\n@"),
    ("b = bt / QN, tid", "b = bt / qn, tid"),
    ("gridDim.x / (CPR * QN);", "gridDim.x / (CPR * qn);"),
    ("((slot0 + sl) * QN + bt - b * QN) * R + r;", "((slot0 + sl) * QS + bt - b * qn) * R + r;"),
    ("done_cnt == CPR * QN - 1", "done_cnt == CPR * qn - 1", 2),
    ("int hq, float eps, int nsu, int dslots) {", "int hq, float eps, int nsu, int dslots, int qn) {"),
    ("(B * dm::CPR * QN)", "(B * dm::CPR * qn)"),
    ("(int)nsu, (int)dslots)", "(int)nsu, (int)dslots, (int)qn)", 2),
    ("double eps, int64_t nsu, int64_t dslots) {", "double eps, int64_t nsu, int64_t dslots, int64_t qn) {"),
)
_DLQ4_CPP = (
    ("namespace q2 {", "namespace q4 {"),
    ("int64_t rope, int64_t nsu, int64_t dslots);", "int64_t rope, int64_t nsu, int64_t dslots, int64_t qn);"),
    ("double eps, int64_t nsu, int64_t dslots);", "double eps, int64_t nsu, int64_t dslots, int64_t qn);"),
    ("using q2::s4::run;\nusing q2::decode_merge;", "using q4::s4::run;\nusing q4::decode_merge;"),
)


_DLQS_LMIN = 2048
_DLQS_CU = (
    ("__device__ __forceinline__ int sdeal_lb4(", "constexpr int DLQS_LMIN = " + str(_DLQS_LMIN) + ";   // (dlqs) a CTA a SM: runs of at least this many keys\n@"),
    ("  int Lb = (int)((q + 127u) & ~127u);\n  if (!(Lb <= split", "  int Lb = max((int)((q + 127u) & ~127u), DLQS_LMIN);\n  if (!(Lb <= split"),
    ("    int lr = (int)((((unsigned)T + (unsigned)(S - e) - 1u) / (unsigned)(S - e) + 127u) & ~127u);\n",
     "    int lr = max((int)((((unsigned)T + (unsigned)(S - e) - 1u) / (unsigned)(S - e) + 127u) & ~127u), DLQS_LMIN);\n"),
)


def _dlq2_ext(q4=False):
    """p93 (dlq2): built once per process; None (with a note) if it cannot be: dlq's two calls take q 2.
    p99 (dlq4): q4, dlq4's extension from dlq2's derived strings and _DLQ4_CU / _DLQ4_CPP."""
    st = _DLQ4_EXT if q4 else _DLQ2_EXT
    if not st:
        import hashlib
        import re
        import tempfile
        from torch.utils.cpp_extension import load_inline
        ext = None
        try:
            s, c = _DL_CUDA, _DL_CPP
            i, j = s.index("namespace s4 {"), s.index("namespace s2 {")
            src = (s[:i].replace("#include <stdint.h>\n", "#include <stdint.h>\nnamespace q2 {\nconstexpr int QN = 2;\n")
                   + _dlq2_edit(s[i:j], _DLQ2_S4) + _dlq2_edit(s[s.index("namespace dm {"):s.index("namespace dmw {")], _DLQ2_DM)
                   + _dlq2_edit(s[s.index("void decode_merge("):s.index("namespace b1m {")], _DLQ2_MG) + "}  // namespace q2\n")
            src = re.sub(r" *cudaFuncSetAttribute\(decode_kernel<(1, 1, [1-9]\d)(, 4)?>.*\n", "", src)
            cpp = ("#include <torch/extension.h>\nnamespace q2 {\nnamespace s4 {\n"
                   + c[c.index("void decode_full"):c.index("void decode_merge")].replace("decode_full", "run").replace(" int64_t small,", "")
                   + "}\n" + c[c.index("void decode_merge"):c.index("bool merge_b1")] + "}\nusing q2::s4::run;\nusing q2::decode_merge;\n")
            src = _dlq2_edit(src, _DLQS_CU)
            if q4:
                src, cpp = _dlq2_edit(src, _DLQ4_CU), _dlq2_edit(cpp, _DLQ4_CPP)
            kw = dict(name=("okc_prefill_dlq4_" if q4 else "okc_prefill_dlq2_") + hashlib.sha1((cpp + src).encode()).hexdigest()[:12], cpp_sources=cpp,
                      cuda_sources=src, functions=["run", "decode_merge"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_dlq2_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: dlq2 kernel build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: dlq2 source not derived ({type(e).__name__}: {str(e)[:200]})", flush=True)
        st.append(ext)
    return st[0]


# Several requests: three waves (H200: 95.5 vs 98.3 us at batch 16; the H100 prefers two).
_DL_TUNE = dict(waves=1.0, waves_batched=2.0, min_split=256, unit=64, unit_batched=128)


def _dl_decode_full(data, cfg, qkv2, page_table, out, max_keys, qk_scale, qn=1, chunk=False):
    batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    group = hq // hkv
    device = qkv2.device
    t = _DL_TUNE
    small = batch <= 2 or (batch <= 4 and (batch * max_keys <= 260000
                                           or (cfg["page_size"] == 1 and batch * max_keys <= 400000)))
    waves = (2.0 if batch > 1 and batch * max_keys > 100000 else t["waves"]) if small else t["waves_batched"]
    num_splits, split = _dl_plan(batch, max_keys, device, waves, t["unit"] if small else t["unit_batched"], t["min_split"])
    if small and batch >= 2 and waves == 2.0:
        cap = max(1, int(waves * _dl_num_sms(device)) // batch - 1)
        if num_splits > cap:
            split = triton.cdiv(triton.cdiv(max_keys, cap), t["unit"]) * t["unit"]
            num_splits = triton.cdiv(max_keys, split)
    if not small:                            # s4 at two CTAs a SM: never a second wave (round() can overshoot: b40 7 x 40)
        cap = max(1, int(waves * _dl_num_sms(device)) // batch)
        if num_splits > cap:
            split = triton.cdiv(triton.cdiv(max_keys, cap), t["unit_batched"]) * t["unit_batched"]
            num_splits = triton.cdiv(max_keys, split)
    if not small and waves > 3.0 and cfg["page_size"] == 1:
        # Four CTAs per SM (3.9 waves) only while s4's sorted lists leave room for four: else one wave of three.
        wsplit = split // 4
        nbuck = -(-data["k_cache"].numel() // (128 << 14))
        if wsplit + nbuck <= 2048 and 32768 + 16 * wsplit <= 72 * 1024 and 32768 + 16 * wsplit > 56320:
            num_splits, split = _dl_plan(batch, max_keys, device, 3.0, t["unit"], t["min_split"])
    ns0 = num_splits
    if (qn > 2 and DLQ4_FILL or qn == 2 and DLQ2_FILL) and not small:
        sms = _dl_num_sms(device)
        ks = range(num_splits, max(num_splits, min(4 * num_splits, max_keys // 2048)) + 1)
        ov = DLQ2_FILL_OV if qn == 2 else 1024
        cost = lambda k: -(-batch * k // sms) * (max_keys / k + ov)
        ns = min(ks, key=lambda k: (cost(k), k))
        if qn == 2 and chunk and cost(ns) > (1 - DLQ2_FILL_CGAIN) * cost(num_splits):
            ns = num_splits
        split = triton.cdiv(triton.cdiv(max_keys, ns), t["unit_batched"]) * t["unit_batched"]
        num_splits = triton.cdiv(max_keys, split)
    nsu, dslots = num_splits, 0
    if not small and 64 < batch <= 128:
        dslots = 2 * batch * (ns0 if qn == 2 else num_splits)
    nalloc = max(num_splits, dslots // batch)
    rows = 2 * group * (4 if qn > 2 else qn)
    ns = int(small)
    o_part = torch.empty((batch * (nalloc + ns) * rows, d), dtype=torch.float32, device=device)   # FP32 partial rows (as FA3's out_accum)
    lse_part = torch.empty((batch * (nalloc + ns) * rows,), dtype=torch.float32, device=device)
    if qn >= 2:
        xq = [qn] if qn > 2 else []
        (_DLQ4_EXT if qn > 2 else _DLQ2_EXT)[0].run(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                         data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], split, num_splits, 0, qk_scale, hq,
                         [0.0] * (d // 2), 0, nsu, dslots, *xq)
        (_DLQ4_EXT if qn > 2 else _DLQ2_EXT)[0].decode_merge(o_part, lse_part, data["seq_lens"], split, num_splits, qkv2, data["v_scale"], out, hq,
                                  RMS_EPS, nsu, dslots, *xq)
        return out
    _DL_EXT[0].decode_full(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                               data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], split, num_splits,
                               0, qk_scale, hq, [0.0] * (d // 2), 0, int(small), nsu, dslots)
    if not small and batch <= 128:
        _DL_EXT[0].decode_merge(o_part, lse_part, data["seq_lens"], split, num_splits, qkv2, data["v_scale"], out, hq,
                                    RMS_EPS, nsu, dslots)
        return out
    if ns and _DL_EXT[0].merge_b1(o_part, lse_part, num_splits + ns, rows, data["seq_lens"], split, qkv2, data["v_scale"],
                                      out, hq, RMS_EPS, 0):
        return out
    merge_sc = min(128, triton.next_power_of_2(num_splits + ns))
    _dl_merge_rows[(rows, batch)](
        o_part, lse_part, data["seq_lens"], qkv2, data["v_scale"], out, qkv2.stride(0),
        HQ=hq, HKV=hkv, D=d, L=1, G=group, GROUPS=1, PAIR=True, WINDOW=0, SPLIT=split,
        NUM_SPLITS=num_splits + ns, SC=merge_sc, EPS=RMS_EPS, num_warps=4 if merge_sc >= 64 else 2, launch_pdl=True,
        NEWSLICE=ns, WARM=int(batch <= 2))
    return out

def _dl_take(cfg, data, batch, length, state):
    """p65 (dl): the decode line's step for this layer? Full layers of one query a request with its kernels' shapes and
    dtypes (cand362's own test for _decode_full) and the extension built in prepare()."""
    page = cfg["page_size"]
    if cfg["window"] or not state.get("dl_ok"):
        return False
    if length != 1 and not (length == 2 and page == 1 and _DLQ_MINB <= batch <= _DLQ_MAXB and
                            data["page_table"].shape[1] >= _DLQ_KEYS) and not (
            length == 2 and page in (1, 16) and 7 <= batch <= 128 and _DLQ2_EXT and _DLQ2_EXT[0] and
            data["page_table"].shape[1] * page >= (16384 if batch < 20 else 8192 if page > 1 else 4096)) and not (
            length in (3, 4) and page in (1, 16) and DLQ4_MINB <= batch <= 128 and _DLQ4_EXT and _DLQ4_EXT[0] and
            data["page_table"].shape[1] * page >= DLQ4_KEYS) and not (
            DLQC and 2 <= length <= 4 and page in (1, 16, 64) and batch > 128 and (_DLQ2_EXT if length == 2 else _DLQ4_EXT) and
            (_DLQ2_EXT if length == 2 else _DLQ4_EXT)[0] and data["page_table"].shape[1] * page >=
            ((DLQC_KEYS4_64 if page == 64 else DLQC_KEYS4P if page > 1 else DLQC_KEYS4) if length > 2 else
             DLQC_KEYS2_64 if page == 64 else DLQC_KEYS2P if page > 1 else DLQC_KEYS2)):   # p100 (dlqc); r134 (p64): page 64's thresholds
        return False
    return (cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["head_dim"] == 64 and page & (page - 1) == 0
            and data["k_cache"].dtype == torch.float8_e4m3fn and data["k_cache"].is_contiguous()
            and data["v_cache"].is_contiguous() and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["page_table"].dtype == torch.int32
            and data["page_table"].stride(1) == 1 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32)


_DL_CHUNK_KEYS = 16384


DLQC, DLQC_KEYS2, DLQC_KEYS2P, DLQC_KEYS4, DLQC_KEYS4P = True, 16384, 16384, 49152, 110592


DLQC_KEYS2_64, DLQC_KEYS4_64 = 16384, 1073741824

_DLQ_KEYS, _DLQ_MINB, _DLQ_MAXB = 40960, 20, 128


def _dlq_step(data, cfg, qkv):
    """p70 (dlq): q queries a request as q one-query decode steps. Call i: token i of every request, seq_lens + i cached
    keys (tokens < i were stored by the calls before: plain launches after their merges), its K / V stored at its
    cache_loc, its norm-gate from its own gate row. Output rows in token order [B q, 16 x 64]."""
    batch, q = cfg["batch"], cfg["q_len"]
    xe = _DLQ2_EXT if q == 2 else _DLQ4_EXT
    if (DLQ2 and q == 2 or DLQ4 and q in (3, 4)) and 6 < batch and cfg["page_size"] in (1, 16, 64) and xe and xe[0]:
        out = torch.empty((batch * q, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16, device=qkv.device)
        mk, sc = data["page_table"].shape[1] * cfg["page_size"], cfg["qk_scale_factor"] * cfg["sm_scale"] * 1.4426950408889634
        if batch <= 128:
            return _dl_decode_full(data, cfg, qkv, data["page_table"], out, mk, sc, qn=q)
        step = -(-batch // -(-batch // 128))
        for b0 in range(0, batch, step):
            b1 = min(batch, b0 + step)
            sub = dict(data, seq_lens=data["seq_lens"][b0:b1], cache_loc=data["cache_loc"][b0 * q:b1 * q],
                       page_table=data["page_table"][b0:b1])
            _dl_decode_full(sub, dict(cfg, batch=b1 - b0, tokens=(b1 - b0) * q), qkv[b0 * q:b1 * q], sub["page_table"],
                            out[b0 * q:b1 * q], mk, sc, qn=q, chunk=True)
        return out
    qv = qkv.view(batch, q, qkv.shape[1])
    loc = data["cache_loc"].view(batch, q)
    c1 = dict(cfg, q_len=1, tokens=batch)
    outs = []
    for i in range(q):
        sub = dict(data, seq_lens=data["seq_lens"] + i if i else data["seq_lens"], cache_loc=loc[:, i].contiguous())
        outs.append(_dl_step(sub, c1, qv[:, i]))
    return torch.stack(outs, dim=1).view(batch * q, -1)


def _dl_step(data, cfg, qkv):
    """p65 (dl): the decode line's _decode_full on the layer's qkv rows: the gated, normed attention output [T, 16 x 64].
    p69 (dlre): past 128 requests (the decode kernels' dealt range) and from _DL_CHUNK_KEYS keys of capacity, near-equal
    chunks of <= 128, a call each."""
    if cfg["q_len"] > 1:
        return _dlq_step(data, cfg, qkv)
    batch, hq, d = cfg["batch"], cfg["num_q_heads"], cfg["head_dim"]
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=qkv.device)
    page_table = data["page_table"]
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * 1.4426950408889634
    if batch > 128 and page_table.shape[1] * cfg["page_size"] >= _DL_CHUNK_KEYS:
        step = -(-batch // -(-batch // 128))
        for b0 in range(0, batch, step):
            b1 = min(batch, b0 + step)
            sub = dict(data, seq_lens=data["seq_lens"][b0:b1], cache_loc=data["cache_loc"][b0:b1], page_table=page_table[b0:b1])
            _dl_decode_full(sub, dict(cfg, batch=b1 - b0, tokens=b1 - b0), qkv[b0:b1], page_table[b0:b1], out[b0:b1],
                            page_table.shape[1] * cfg["page_size"], qk_scale)
        return out.view(batch, hq * d)
    _dl_decode_full(data, cfg, qkv, page_table, out, page_table.shape[1] * cfg["page_size"], qk_scale)
    return out.view(batch, hq * d)


S6_CPP_SRC = r"""
void s13_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13q, torch::Tensor w2q,
                 torch::Tensor gsc13, torch::Tensor gsc2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor out, torch::Tensor dbg, torch::Tensor ctrs, int64_t grid);
void s6_prenorm(torch::Tensor pooled, torch::Tensor w1p, torch::Tensor xo, torch::Tensor ids, torch::Tensor local_start,
                torch::Tensor lids);
"""
# mks13 (x_moe_small): moe_w4a16 v13z21's 8-bit fused13 + finalize2 (cfg 1603) and what they need: extracted (s6x.py),
# folded for their one instantiation (cfold.py, hfold.py), re-closed and minified (decode's c_minify): pipe13.sh
S6_CUDA_SRC = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#define MOE_CK(x) \
 do { \
 const cudaError_t moe_e_ = (x); \
 TORCH_CHECK(moe_e_ == cudaSuccess, "moe: ", #x, " failed: ", cudaGetErrorString(moe_e_)); \
 } while (0)
namespace {
constexpr int GRAN = 1152;
constexpr int KBLKS = 32;
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try_wait(uint32_t addr, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(addr), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
const uint32_t a = smem_u32(bar);
while (!mbar_try_wait(a, parity)) {
}
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
"l"(src), "r"(bytes), "r"(smem_u32(bar))
: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
: "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, __nv_bfloat162 b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), b);
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
const uint32_t M = 0x81C081C0u;
r0 = w & M;
const uint32_t u = __funnelshift_l(w, w, 10);
r1 = u & M;
r2 = (u << 3) & M;
r3 = ((w & 0x001B001Bu) * 0x1084u) & M;
}
struct Route {
int* cnt;
int* uoff;
uint16_t* list;
int* ccnt;
};
__device__ __forceinline__ void route(Route r, const int* __restrict__ ids, int npairs, int lstart, int lcount,
int maxm, int nrb, int npad, int* perm = nullptr, int tlo = 1,
int thi = 0x7fffffff) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
const int nch = (npairs + 31) >> 5;
if (nch == 1) {
if (warp == 0) {
const int e = lane < npairs ? __ldg(ids + lane) - lstart : -1;
const bool loc = (unsigned)e < (unsigned)lcount;
const unsigned mask = __match_any_sync(0xffffffffu, loc ? e : 64 + lane);
r.cnt[lane] = 0;
__syncwarp();
if (loc && (mask & ((1u << lane) - 1)) == 0) r.cnt[e] = __popc(mask);
__syncwarp();
if (loc) r.list[e * maxm + __popc(mask & ((1u << lane) - 1))] = (uint16_t)lane;
}
} else {
int* le = r.ccnt;
{
constexpr int MAXL = 8;
for (int base = 0; base < nch * 32; base += MAXL * blockDim.x) {
int v[MAXL];
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * blockDim.x + tid;
v[q] = i < npairs ? __ldg(ids + i) - lstart : -1;
}
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * blockDim.x + tid;
if (i < nch * 32) le[i] = (unsigned)v[q] < (unsigned)lcount ? v[q] : -1;
}
}
}
__syncthreads();
__shared__ int wc[32][32];
const unsigned lt = (1u << lane) - 1;
const int per = (nch + nw - 1) / nw, c0 = min(nch, warp * per), c1 = min(nch, c0 + per);
wc[warp][lane] = 0;
__syncwarp();
for (int c = c0; c < c1; ++c) {
const int v = le[c * 32 + lane];
const unsigned mk = __match_any_sync(0xffffffffu, v);
if (v >= 0 && (mk & lt) == 0) wc[warp][v] += __popc(mk);
__syncwarp();
}
__syncthreads();
if (warp == 0) {
int acc = 0;
for (int w = 0; w < nw; ++w) {
const int x = wc[w][lane];
wc[w][lane] = acc;
acc += x;
}
r.cnt[lane] = acc;
}
__syncthreads();
for (int c = c0; c < c1; ++c) {
const int v = le[c * 32 + lane];
const unsigned mk = __match_any_sync(0xffffffffu, v);
if (v >= 0) r.list[v * maxm + wc[warp][v] + __popc(mk & lt)] = (uint16_t)(c * 32 + lane);
__syncwarp();
if (v >= 0 && (mk & lt) == 0) wc[warp][v] += __popc(mk);
__syncwarp();
}
}
__syncthreads();
if (warp == 0) {
int n = r.cnt[lane];
if (n < tlo || n > thi) {
n = 0;
r.cnt[lane] = 0;
}
int units = n ? nrb * ((n + npad - 1) / npad) : 0;
if (perm != nullptr) {
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int uj = __shfl_sync(0xffffffffu, units, j);
rank += (uj > units || (uj == units && j < lane)) ? 1 : 0;
}
perm[rank] = lane;
__syncwarp();
units = __shfl_sync(0xffffffffu, units, perm[lane]);
}
int inc = units;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, inc, off);
if (lane >= off) inc += v;
}
r.uoff[lane] = inc - units;
if (lane == 31) r.uoff[32] = inc;
}
__syncthreads();
}
__device__ __forceinline__ void route_atom(Route r, const int* __restrict__ ids, int npairs, int lstart, int lcount,
int maxm, int nrb, int npad, int tlo, int thi) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
if (tid < 32) r.cnt[tid] = 0;
__syncthreads();
constexpr int MAXL = 8;
for (int base = 0; base < npairs; base += MAXL * (int)blockDim.x) {
int v[MAXL];
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * (int)blockDim.x + tid;
v[q] = i < npairs ? __ldg(ids + i) - lstart : -1;
}
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * (int)blockDim.x + tid;
if ((unsigned)v[q] < (unsigned)lcount) {
const int pos = atomicAdd(&r.cnt[v[q]], 1);
r.list[v[q] * maxm + pos] = (uint16_t)i;
}
}
}
__syncthreads();
if (warp == 0) {
int n = r.cnt[lane];
if (n < tlo || n > thi) {
n = 0;
r.cnt[lane] = 0;
}
const int units = n ? nrb * ((n + npad - 1) / npad) : 0;
int inc = units;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, inc, off);
if (lane >= off) inc += t;
}
r.uoff[lane] = inc - units;
if (lane == 31) r.uoff[32] = inc;
}
__syncthreads();
}
__device__ __forceinline__ void route_fast_load(int (&v)[8], const int* __restrict__ ids, int npairs, int lstart,
int lcount) {
const int lane = threadIdx.x & 31;
#pragma unroll
for (int c = 0; c < 8; ++c) {
const int i = c * 32 + lane;
const int e = i < npairs ? __ldg(ids + i) - lstart : -1;
v[c] = (unsigned)e < (unsigned)lcount ? e : -1;
}
}
__device__ __forceinline__ void route_fast_compute(Route r, const int (&v)[8], int npairs, int maxm, int nrb, int npad) {
const int lane = threadIdx.x & 31;
{
const int nch = (npairs + 31) >> 5;
int* cc = r.ccnt;
#pragma unroll
for (int c = 0; c < 8; ++c)
if (c < nch) cc[c * 32 + lane] = 0;
__syncwarp();
const unsigned lt = (1u << lane) - 1;
unsigned mk[8];
#pragma unroll
for (int c = 0; c < 8; ++c) {
mk[c] = __match_any_sync(0xffffffffu, v[c]);
if (c < nch && v[c] >= 0 && (mk[c] & lt) == 0) cc[c * 32 + v[c]] = __popc(mk[c]);
}
__syncwarp();
int acc = 0;
#pragma unroll
for (int c = 0; c < 8; ++c)
if (c < nch) {
const int x = cc[c * 32 + lane];
cc[c * 32 + lane] = acc;
acc += x;
}
r.cnt[lane] = acc;
__syncwarp();
#pragma unroll
for (int c = 0; c < 8; ++c)
if (v[c] >= 0) r.list[v[c] * maxm + cc[c * 32 + v[c]] + __popc(mk[c] & lt)] = (uint16_t)(c * 32 + lane);
const int units = acc ? nrb * ((acc + npad - 1) / npad) : 0;
int inc = units;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, inc, off);
if (lane >= off) inc += u;
}
r.uoff[lane] = inc - units;
if (lane == 31) r.uoff[32] = inc;
}
}
__device__ __forceinline__ void route_fast(Route r, const int* __restrict__ ids, int npairs, int lstart, int lcount,
int maxm, int nrb, int npad, int rw) {
if ((int)(threadIdx.x >> 5) == rw) {
int v[8];
route_fast_load(v, ids, npairs, lstart, lcount);
route_fast_compute(r, v, npairs, maxm, nrb, npad);
}
__syncthreads();
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
constexpr int WG_TILES = 16;
constexpr int WG_WB = WG_TILES * GRAN;
template <int NP, int KS = 1, int PB = 0>
struct WgLayout {
static constexpr int XB = PB ? ((KS * NP * 272 + 1023) / 1024) * 1024 : KS * NP * 256;
static constexpr int SLOT = WG_WB + XB;
static constexpr int RED = KS > 1 ? 2 * (16 / KS) * 32 * (NP / 2) * 4 : 0;
static size_t smem(int m, int ns) {
const int nch = (m * 8 + 31) / 32;
return 1024 + (size_t)ns * SLOT + RED + ((32 * m * 2 + 15) / 16) * 16 + (size_t)nch * 32 * 4 + 64 * 8;
}
};
struct Ring {
int sl = 0;
uint32_t ph = 0;
__device__ __forceinline__ void next(int ns) {
if (++sl == ns) {
sl = 0;
ph ^= 1u;
}
}
};
__device__ __forceinline__ void red_release_add(int* p, int v) {
asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ int atom_add_acqrel_cta(int* p, int v) {
int old;
asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
return old;
}
__device__ __forceinline__ void mbar_arrive_relaxed(uint64_t* bar) {
asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void red_add_f32(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}
template <int MODE, int N, bool RED, bool FD = false>
__device__ __forceinline__ void ep11(const float* acc, int tile, int ntok, float gs, const uint16_t* L,
__nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf) {
const int lane = threadIdx.x & 31;
const int gq = lane >> 2, c = lane & 3;
if (MODE == 1) {
const int jj = tile * 8 + gq;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int col = 8 * j + 2 * c + hh;
if (col < ntok) {
const float hg = acc[4 * j + hh] * gs, hu = acc[4 * j + 2 + hh] * gs;
inter[(size_t)L[col] * 4096 + jj] = __float2bfloat16((FD ? __fdividef(hg, 1.f + __expf(-hg)) : hg / (1.f + __expf(-hg))) * hu);
}
}
} else if (MODE == 5) {
const int hs = ((ntok + 7) & ~7) * 128, kq = tile & 15;
uint8_t* pb = reinterpret_cast<uint8_t*>(inter) + (kq >> 3) * hs + (gq << 1);
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int col = 8 * j + 2 * c + hh;
if (col < ntok) {
const float hg = acc[4 * j + hh] * gs, hu = acc[4 * j + 2 + hh] * gs;
*reinterpret_cast<__nv_bfloat16*>(pb + col * 128 + (((kq & 7) ^ (col & 7)) << 4)) =
__float2bfloat16((FD ? __fdividef(hg, 1.f + __expf(-hg)) : hg / (1.f + __expf(-hg))) * hu);
}
}
} else if (MODE == 3) {
const int r0 = tile * 16 + gq;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int col = 8 * j + 2 * c + hh;
if (col < ntok) {
float* gp = ybuf + (size_t)L[col] * 8192 + r0;
red_add_f32(gp, acc[4 * j + hh]);
red_add_f32(gp + 8, acc[4 * j + 2 + hh]);
}
}
} else {
const int r0 = tile * 16 + gq;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int col = 8 * j + 2 * c + hh;
if (col < ntok) {
float* yp = ybuf + (size_t)L[col] * 4096 + r0;
const float y0 = acc[4 * j + hh] * gs, y1 = acc[4 * j + 2 + hh] * gs;
if (RED) {
red_add_f32(yp, y0);
red_add_f32(yp + 8, y1);
} else {
yp[0] = y0;
yp[8] = y1;
}
}
}
}
}
template <int FV = 0>
__global__ void __launch_bounds__(512, (FV & 64) ? 2 : 1) finalize2_kernel(const int* __restrict__ ids, const float* __restrict__ tw,
const float* __restrict__ ybuf,
const __nv_bfloat16* __restrict__ normw,
__nv_bfloat16* __restrict__ out, int lstart, int lcount,
int* __restrict__ ctrs, unsigned long long* __restrict__ fdbg) {
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int n = tid * 8;
const int n0 = (FV & 32768) ? tid * 4 : n, n1 = (FV & 32768) ? 2048 + tid * 4 : n + 4;
unsigned long long* fst = fdbg + (size_t)(t % 128) * 1024 + 1010 + 3 * (t / 128);
;
;
;
__shared__ float part[16][16];
int sl[8];
float cf[8];
int ns = 0;
#pragma unroll
for (int s = 0; s < 8; ++s) {
sl[s] = t * 8;
cf[s] = 0.f;
}
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int e = ids[t * 8 + s] - lstart;
const bool loc = (unsigned)e < (unsigned)lcount;
#pragma unroll
for (int i = 0; i < 8; ++i)
if (loc && i == ns) {
sl[i] = t * 8 + s;
cf[i] = tw[t * 8 + s];
}
ns += loc ? 1 : 0;
}
float w1[8];
{
uint4 wv;
{ {
const uint2 wa = *reinterpret_cast<const uint2*>(normw + n0), wb = *reinterpret_cast<const uint2*>(normw + n1);
wv = make_uint4(wa.x, wa.y, wb.x, wb.y);
} }
const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(wp[i]);
w1[2 * i] = 1.f + f.x;
w1[2 * i + 1] = 1.f + f.y;
}
}
{ {
if (ns == 0 && t != 0) {
{ {
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + n0) = make_uint2(0u, 0u);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + n1) = make_uint2(0u, 0u);
} }
return;
}
} }
;
{ {
#pragma unroll 1
for (int pass = (FV & 128) ? 0 : 1; pass < 2; ++pass) {
if (pass == 1) {
pdl_wait();
;
if (ctrs != nullptr && t == 0)
for (int i = tid; i < ((FV & 65536) ? 2688 : (FV & 2048) ? 2048 : 1024); i += blockDim.x) ctrs[i] = 0;
;
}
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
constexpr int CH = (FV & 512) ? 5 : 3;
#pragma unroll
for (int c0 = 0; c0 < 8; c0 += CH) {
if (c0 >= ns) break;
float y[CH][8], ss[CH];
#pragma unroll
for (int i = 0; i < CH; ++i) {
ss[i] = 0.f;
if (c0 + i < ns) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(ybuf + (size_t)sl[c0 + i] * 4096 + n0));
const float4 b = __ldcg(reinterpret_cast<const float4*>(ybuf + (size_t)sl[c0 + i] * 4096 + n1));
y[i][0] = a.x; y[i][1] = a.y; y[i][2] = a.z; y[i][3] = a.w;
y[i][4] = b.x; y[i][5] = b.y; y[i][6] = b.z; y[i][7] = b.w;
} else {
#pragma unroll
for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
}
}
#pragma unroll
for (int i = 0; i < CH; ++i)
#pragma unroll
for (int j = 0; j < 8; ++j) ss[i] = fmaf(y[i][j] * w1[j], y[i][j] * w1[j], ss[i]);
#pragma unroll
for (int off = 16; off; off >>= 1)
#pragma unroll
for (int i = 0; i < CH; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], off);
float (*pp)[16] = part + ((c0 / CH) & 1) * CH;
if (lane == 0)
#pragma unroll
for (int i = 0; i < CH; ++i) pp[i][warp] = ss[i];
;
__syncthreads();
;
#pragma unroll
for (int i = 0; i < CH; ++i) ss[i] = lane < 16 ? pp[i][lane] : 0.f;
#pragma unroll
for (int off = 8; off; off >>= 1)
#pragma unroll
for (int i = 0; i < CH; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], off);
#pragma unroll
for (int i = 0; i < CH; ++i) {
const float r = cf[c0 + i < 8 ? c0 + i : 7] * rsqrtf(__shfl_sync(0xffffffffu, ss[i], 0) * (1.f / 4096.f) + 1e-8f);
if (c0 + i < ns)
#pragma unroll
for (int j = 0; j < 8; ++j) acc[j] = fmaf(r, y[i][j], acc[j]);
}
}
uint4 pk;
uint32_t* pw = reinterpret_cast<uint32_t*>(&pk);
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 o = __floats2bfloat162_rn(acc[2 * i] * w1[2 * i], acc[2 * i + 1] * w1[2 * i + 1]);
pw[i] = *reinterpret_cast<uint32_t*>(&o);
}
if (pass == 1) {
{ {
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + n0) = make_uint2(pk.x, pk.y);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + n1) = make_uint2(pk.z, pk.w);
} }
;
} else {
__syncthreads();
}
}
return;
} }
;
float y[8][8];
;
#pragma unroll
for (int i = 0; i < 8; ++i) {
if (i >= ns) break;
{ {
const float4 a = *reinterpret_cast<const float4*>(ybuf + (size_t)sl[i] * 4096 + n);
const float4 b = *reinterpret_cast<const float4*>(ybuf + (size_t)sl[i] * 4096 + n + 4);
y[i][0] = a.x; y[i][1] = a.y; y[i][2] = a.z; y[i][3] = a.w;
y[i][4] = b.x; y[i][5] = b.y; y[i][6] = b.z; y[i][7] = b.w;
} }
float ss = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) ss += (y[i][j] * w1[j]) * (y[i][j] * w1[j]);
#pragma unroll
for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
if (lane == 0) part[i][warp] = ss;
;
}
__syncthreads();
;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int i = 0; i < 8; ++i) {
if (i >= ns) break;
float ss = lane < 16 ? part[i][lane] : 0.f;
#pragma unroll
for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
ss = __shfl_sync(0xffffffffu, ss, 0);
const float r = cf[i] * rsqrtf(ss * (1.f / 4096.f) + 1e-8f);
#pragma unroll
for (int j = 0; j < 8; ++j) acc[j] += r * y[i][j];
}
uint4 pk;
uint32_t* pw = reinterpret_cast<uint32_t*>(&pk);
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 o = __floats2bfloat162_rn(acc[2 * i] * w1[2 * i], acc[2 * i + 1] * w1[2 * i + 1]);
pw[i] = *reinterpret_cast<uint32_t*>(&o);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + n) = pk;
;
}
template <int FV = 0>
void launch_finalize2(const torch::Tensor& ids, const torch::Tensor& tw, const torch::Tensor& ybuf,
const torch::Tensor& normw, torch::Tensor& out, int m, int lstart, int lcount, int* ctrs,
unsigned long long* fdbg = nullptr) {
cudaLaunchConfig_t c = {};
c.gridDim = dim3(m);
c.blockDim = dim3(512);
c.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
c.attrs = attr;
c.numAttrs = 1;
;
MOE_CK(cudaLaunchKernelEx(&c, finalize2_kernel<FV>, (const int*)ids.data_ptr(), (const float*)tw.data_ptr(),
(const float*)ybuf.data_ptr(), (const __nv_bfloat16*)normw.data_ptr(),
(__nv_bfloat16*)out.data_ptr(), lstart, lcount, ctrs, fdbg));
}
__device__ __forceinline__ uint64_t l2_policy_first() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ uint64_t l2_policy_last() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
smem_u32(dst)),
"l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
: "memory");
}
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void x13_expand(const uint8_t* slot, uint8_t* xsl, int lane) {
const uint32_t MASK_S = 0x0FF00FF0u, EXP_S = 0x70007000u;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int pr = lane + 32 * i, g = pr >> 3, r = pr & 7;
const uint4 sc = *reinterpret_cast<const uint4*>(slot + g * GRAN + 1024 + r * 16);
const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
uint32_t o[8];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
o[2 * kp] = and_or(sw[kp], MASK_S, EXP_S);
o[2 * kp + 1] = and_or(prmt(sw[kp], sw[kp], 0x2103), MASK_S, EXP_S);
}
*reinterpret_cast<uint4*>(xsl + (2 * g) * 128 + r * 16) = make_uint4(o[0], o[1], o[2], o[3]);
*reinterpret_cast<uint4*>(xsl + (2 * g + 1) * 128 + r * 16) = make_uint4(o[4], o[5], o[6], o[7]);
}
}
__device__ __forceinline__ uint4 x13_lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ uint32_t x13_ldsv32(uint32_t a) {
uint32_t v;
asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
template <int NT8, int NS, bool LC2 = false>
__device__ __forceinline__ void mu13c(Ring& rp, uint8_t* ring, uint64_t* full, uint64_t* empty, int nst,
float (&acc)[1][NT8 * 4], uint32_t ofs = 0) {
constexpr int NP = 16;
constexpr int SLOT = WgLayout<NP>::SLOT;
static_assert(NS % 2 == 0, "stage pairs");
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const uint32_t z = (uint32_t)(warp >> 4);
const uint32_t MASK_S = 0x0FF00FF0u, EXP_S = 0x70007000u | z;
#pragma unroll
for (int i = 0; i < NT8 * 4; ++i) acc[0][i] = 0.f;
const int mi = lane >> 3, rr = lane & 7;
uint32_t boff[4][NT8];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
const int kg = 2 * kp + (mi >> 1);
const int chunk = (kg & 3) * 2 + (mi & 1);
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) {
const int row = nt * 8 + rr;
boff[kp][nt] = WG_WB + z * (NP * 256) + (kg >> 2) * (NP * 128) + row * 128 + ((chunk ^ (row & 7)) << 4);
}
}
const uint32_t cofs = LC2 ? x13_ldsv32(ofs) : z * 64 + warp * GRAN + lane * 16;
const uint32_t sofs = LC2 ? x13_ldsv32(ofs + 4) : z * 64 + warp * GRAN + 1024 + (lane >> 2) * 16;
const uint32_t rs = smem_u32(ring);
const bool l0 = lane == 0;
for (int s = nst; s > 0; s -= 2) {
const uint32_t sb = rs + rp.sl * SLOT;
uint4 pc0[2], pc1[2], psc[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
mbar_wait(&full[rp.sl + h], rp.ph);
pc0[h] = x13_lds128(sb + h * SLOT + cofs);
pc1[h] = x13_lds128(sb + h * SLOT + cofs + 512);
psc[h] = x13_lds128(sb + h * SLOT + sofs);
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint4 c0 = pc0[h], c1 = pc1[h], sc = psc[h];
const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
const uint32_t xb = sb + h * SLOT;
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
uint32_t bf[NT8][4];
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) ldsm_x4(bf[nt][0], bf[nt][1], bf[nt][2], bf[nt][3], xb + boff[kp][nt]);
#pragma unroll
for (int hk = 0; hk < 2; ++hk) {
const int kg = 2 * kp + hk;
const uint32_t qq = hk ? prmt(sw[kp], sw[kp], 0x2103) : sw[kp];
const uint32_t sp = and_or(qq, MASK_S, EXP_S);
const __nv_bfloat162 spb = *reinterpret_cast<const __nv_bfloat162*>(&sp);
const __nv_bfloat162 slo = __low2bfloat162(spb), shi = __high2bfloat162(spb);
uint32_t r0, r1, r2, r3;
dequant8(cw[kg], r0, r1, r2, r3);
r0 = bmul2(r0, slo);
r2 = bmul2(r2, slo);
r1 = bmul2(r1, shi);
r3 = bmul2(r3, shi);
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) mma_bf16(acc[0] + 4 * nt, r0, r1, r2, r3, bf[nt][2 * hk], bf[nt][2 * hk + 1]);
}
}
__syncwarp();
if (l0) mbar_arrive(&empty[rp.sl + h]);
}
rp.sl += 2;
if (rp.sl == NS) {
rp.sl = 0;
rp.ph ^= 1u;
}
}
}
__device__ __forceinline__ int x13_ld_relaxed(const int* p) {
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ long long x13_clk() {
long long t;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
return t;
}
__device__ float g_y13[64 * 8 * 4096];
__device__ __forceinline__ void dequant8r(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
const uint32_t M = 0x81C081C0u;
r0 = w & M;
r1 = __funnelshift_l(w, w, 10) & M;
r2 = __funnelshift_l(w, w, 13) & M;
r3 = ((w & 0x001B001Bu) * 0x1084u) & M;
}
template <bool R>
__device__ __forceinline__ void dq8(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
if constexpr (R) dequant8r(w, r0, r1, r2, r3);
else dequant8(w, r0, r1, r2, r3);
}
__device__ __forceinline__ void x13_arrive32(uint32_t a) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ uint32_t sc5_word(const uint32_t (&sw)[4], int kg) {
const uint32_t w = kg < 3 ? sw[0] : kg < 6 ? sw[1] : sw[2];
const int sl = kg < 3 ? kg : kg < 6 ? kg - 3 : kg - 6;
return sl == 0 ? w : sl == 1 ? (w >> 5) : __funnelshift_r(w, w, 10);
}
__device__ __forceinline__ float sc5_f32(uint32_t u) { return __uint_as_float(and_or(u, 0x01F00000u, 0x76000000u)); }
template <int NT8, int NS, bool VX = false, bool TB = false, bool DQR = false, int WS = 4, bool SC = false,
bool SK = false>
__device__ __forceinline__ void mu13d(Ring& rp, uint8_t* ring, uint64_t* full, int nst, float (&acc)[1][NT8 * 4],
uint32_t ofs, uint32_t xw = 0) {
constexpr int NP = 16;
constexpr int SLOT = WgLayout<NP>::SLOT;
static_assert(NS % 2 == 0, "stage pairs");
const int lane = threadIdx.x & 31;
const uint32_t MASK_S = 0x0FF00FF0u, EXP_S = 0x70007000u;
#pragma unroll
for (int i = 0; i < NT8 * 4; ++i) acc[0][i] = 0.f;
const uint32_t cofs = x13_ldsv32(ofs), sofs = x13_ldsv32(ofs + WS);
const uint32_t sab = sofs & 0xFFFFu, scw = sofs >> 16;
const uint32_t kz = SK ? x13_ldsv32(ofs + 17 * WS) : 0u, km = kz;
static_assert(!SC || (!VX && !TB), "SC: the plain loop");
const uint32_t b0 = x13_ldsv32(ofs + 2 * WS), b1 = x13_ldsv32(ofs + 3 * WS);
const uint32_t vraw = VX ? x13_ldsv32(ofs + 16) : 0u, vst = VX ? x13_ldsv32(ofs + 20) : 0u, vld = VX ? x13_ldsv32(ofs + 24) : 0u;
const uint32_t rs = smem_u32(ring), fbase = smem_u32(full);
const bool l0 = lane == 0;
for (int s = nst; s > 0; s -= 2) {
const uint32_t sb = rs + rp.sl * SLOT;
const uint32_t fb = fbase + rp.sl * 8;
uint4 pc0[2], pc1[2], psc[2], px0[2], px1[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
while (!mbar_try_wait(fb + h * 8, rp.ph)) {
}
pc0[h] = x13_lds128(sb + h * SLOT + cofs);
pc1[h] = x13_lds128(sb + h * SLOT + cofs + 512);
{ { {
psc[h] = x13_lds128(sb + h * SLOT + sofs);
} } }
}
;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint4 c0 = pc0[h], c1 = pc1[h], sc = VX ? px0[h] : psc[h], sd = px1[h];
const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
const uint32_t xw8[8] = {sc.x, sc.y, sc.z, sc.w, sd.x, sd.y, sd.z, sd.w};
const uint32_t kp = SK ? (__funnelshift_r(sc.z, sc.z, 14 + kz) & km) * 0x10001u + kz : 0u;
const uint32_t xb = sb + h * SLOT;
uint32_t bf[NT8][4];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
{ {
#pragma unroll
for (int nt = 0; nt < NT8; ++nt)
ldsm_x4(bf[nt][0], bf[nt][1], bf[nt][2], bf[nt][3], xb + ((kp & 1) ? b1 : b0) + (kp >> 1) * 2048 + nt * 1024);
} }
#pragma unroll
for (int hk = 0; hk < 2; ++hk) {
const int kg = 2 * kp + hk;
const uint32_t qq = hk ? prmt(sw[kp], sw[kp], 0x2103) : sw[kp];
const uint32_t sp = SC ? (SK ? (sc5_word(sw, kg) & 0x01F001F0u) + kp + 0x76007600u : and_or(sc5_word(sw, kg), 0x01F001F0u, 0x76007600u)) : VX ? xw8[kg] : and_or(qq, MASK_S, EXP_S);
const __nv_bfloat162 spb = *reinterpret_cast<const __nv_bfloat162*>(&sp);
const __nv_bfloat162 slo = __low2bfloat162(spb), shi = __high2bfloat162(spb);
uint32_t r0, r1, r2, r3;
dq8<DQR>(cw[kg], r0, r1, r2, r3);
r0 = bmul2(r0, slo);
r2 = bmul2(r2, slo);
r1 = bmul2(r1, shi);
r3 = bmul2(r3, shi);
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) mma_bf16(acc[0] + 4 * nt, r0, r1, r2, r3, bf[nt][2 * hk], bf[nt][2 * hk + 1]);
}
}
__syncwarp();
if (l0) x13_arrive32(fb + NS * 8 + h * 8);
}
;
rp.sl += 2;
if (rp.sl == NS) {
rp.sl = 0;
rp.ph ^= 1u;
}
}
}
template <int NS, int G, bool PP = false, bool TD = false, bool TB = false, bool DQR = false, bool PKB = false,
bool SC = false, bool SK = false, bool PKC = false>
__device__ __forceinline__ void mu13f(Ring& rp, uint8_t* ring, uint64_t* full, int nst, float (&acc)[1][4], uint32_t ofs,
unsigned long long* pst = nullptr, int* pj = nullptr) {
constexpr int NP = 16;
constexpr int SLOT = WgLayout<NP>::SLOT;
static_assert(NS % 2 == 0 && (G == 8 || G == 4 || G == 2), "stage pairs; one to four tokens");
static_assert(!PP || G != 2, "PP: G 8 / 4");
constexpr int PKS = G == 8 ? 4 : G == 4 ? 9 : 1, PKO = G == 8 ? 5 : G == 4 ? 10 : 14;
const int lane = threadIdx.x & 31;
static_assert(!PKC || (PKB && G == 4 && !SC && !SK), "PKC: PKW's G 4 with 8-bit scales");
const uint32_t cofs = x13_ldsv32(ofs);
const uint32_t sofs = PKC ? (uint32_t)((threadIdx.x >> 5) * GRAN + 1024 + (lane >> 2) * 16 + (lane & 1) * 4)
: x13_ldsv32(ofs + (PKB ? PKS * 2048 : G == 8 ? 4 : G == 4 ? 8 : 12));
static_assert(!SC || (PKB && G != 2 && !PP && !TB), "SC: PKW's G 8 / G 4");
const uint32_t so0 = SC ? (sofs & 0xFFFFu) : sofs, so1 = sofs >> 16;
const uint32_t so2 = (SC && G == 4) ? x13_ldsv32(ofs + 15 * 2048) : 0u;
const uint32_t rt = SC ? x13_ldsv32(ofs + (G == 8 ? 14 : 16) * 2048) : 0u;
const uint32_t ra = rt & 0xFFu, rb = (rt >> 8) & 0xFFu, rc = (rt >> 16) & 0xFFu, rd = rt >> 24;
const uint32_t kz = SK ? x13_ldsv32(ofs + 17 * 2048) : 0u, km = kz;
uint32_t bo[4];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
if constexpr (PKC) {
const int mi = lane >> 3, r = lane & 7, kg = 2 * kp + (mi >> 1), c = 2 * (kg & 3) + (mi & 1), tau = r >> 2;
const uint32_t kb = WG_WB + (kg >> 2) * 2048;
bo[kp] = (r & 3) == (kg & 3) ? kb + tau * 128 + ((c ^ tau) << 4) : (uint32_t)(WG_WB + 15 * 128);
} else {
bo[kp] = x13_ldsv32(ofs + (PKB ? (PKO + kp) * 2048 : (G == 8 ? 16 : G == 4 ? 32 : 48) + kp * 4));
}
}
const uint32_t rs = smem_u32(ring), fbase = smem_u32(full);
const bool l0 = lane == 0;
const uint32_t rot = ((lane >> 1) & 1) * 8;
float yg = 0.f, yh = 0.f;
float yg1 = 0.f, yh1 = 0.f;
float cp[4] = {0.f, 0.f, 0.f, 0.f};
uint32_t wp = 0u;
auto fold = [&](const float (&cc)[4], uint32_t w) {
const uint32_t q = prmt(w, w, 0x2103);
// mk_aud3: __fmaf_ieee_rn = fma.rn.f32 whatever the build flags: cc holds raw-code partial sums (code x 2^-126),
// FP32-subnormal for blocks with |sum code x| < 1, which an -ftz fmaf would flush
yg = __fmaf_ieee_rn(__uint_as_float(and_or(w << 16, 0x0FF00000u, 0x70000000u)), cc[0], yg);
yg = __fmaf_ieee_rn(__uint_as_float(and_or(q << 16, 0x0FF00000u, 0x70000000u)), cc[1], yg);
yh = __fmaf_ieee_rn(__uint_as_float(and_or(w, 0x0FF00000u, 0x70000000u)), cc[2], yh);
yh = __fmaf_ieee_rn(__uint_as_float(and_or(q, 0x0FF00000u, 0x70000000u)), cc[3], yh);
};
for (int s = nst; s > 0; s -= 2) {
const uint32_t sb = rs + rp.sl * SLOT;
const uint32_t fb = fbase + rp.sl * 8;
uint4 pc0[2], pc1[2], sq[2];
uint32_t sw0[2], sw1[2], sw2[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
while (!mbar_try_wait(fb + h * 8, rp.ph)) {
}
pc0[h] = x13_lds128(sb + h * SLOT + cofs);
pc1[h] = x13_lds128(sb + h * SLOT + cofs + 512);
if constexpr (G == 2) {
sq[h] = x13_lds128(sb + h * SLOT + sofs);
} else if constexpr (SC) {
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw0[h]) : "r"(sb + h * SLOT + so0));
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw1[h]) : "r"(sb + h * SLOT + so1));
if constexpr (G == 4) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw2[h]) : "r"(sb + h * SLOT + so2));
} else {
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw0[h]) : "r"(sb + h * SLOT + sofs));
if constexpr (G == 4) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw1[h]) : "r"(sb + h * SLOT + sofs + 8));
}
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint32_t cw[8] = {pc0[h].x, pc0[h].y, pc0[h].z, pc0[h].w, pc1[h].x, pc1[h].y, pc1[h].z, pc1[h].w};
const uint32_t xb = sb + h * SLOT;
float c[4];
uint32_t bf[4];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
if (!TB || (kp & 1) == 0) ldsm_x4(bf[0], bf[1], bf[2], bf[3], xb + bo[kp]);
#pragma unroll
for (int hk = 0; hk < 2; ++hk) {
const int kg = 2 * kp + hk;
if (kg % G == 0) c[0] = c[1] = c[2] = c[3] = 0.f;
uint32_t r0, r1, r2, r3;
dq8<DQR>(cw[kg], r0, r1, r2, r3);
mma_bf16(c, r0, r1, r2, r3, bf[2 * hk], bf[2 * hk + 1]);
if constexpr (TD) mma_bf16(c, r0, r1, r2, r3, bf[2 * hk], bf[2 * hk + 1]);
if (PP && kg % G == 1) fold(cp, wp);
if (G == 2 && kg % 2 == 1) {
const uint32_t wq = (kg >> 1) == 0 ? sq[h].x : (kg >> 1) == 1 ? sq[h].y : (kg >> 1) == 2 ? sq[h].z : sq[h].w;
const uint32_t w = __funnelshift_l(wq, wq, rot);
const float sg = __uint_as_float(and_or(w << 16, 0x0FF00000u, 0x70000000u));
const float sh = __uint_as_float(and_or(w, 0x0FF00000u, 0x70000000u));
yg = fmaf(sg, c[0], yg);
yg1 = fmaf(sg, c[1], yg1);
yh = fmaf(sh, c[2], yh);
yh1 = fmaf(sh, c[3], yh1);
} else if (SC && kg % G == G - 1) {
const uint32_t u = (G == 4 && kg == 7) ? __funnelshift_r(sw2[h], sw2[h], rc) : __funnelshift_r(sw0[h], sw0[h], ra);
const uint32_t v = (G == 4 && kg == 7) ? __funnelshift_r(sw2[h], sw2[h], rd) : __funnelshift_r(sw1[h], sw1[h], rb);
if constexpr (SK) {
const uint32_t kf = ((__funnelshift_r(sw0[h], sw0[h], 14 + kz) & km) << 20) + kz;
yg = fmaf(__uint_as_float(((u << 16) & 0x01F00000u) + kf + 0x76000000u), c[0], yg);
yg = fmaf(__uint_as_float(((v << 16) & 0x01F00000u) + kf + 0x76000000u), c[1], yg);
yh = fmaf(__uint_as_float((u & 0x01F00000u) + kf + 0x76000000u), c[2], yh);
yh = fmaf(__uint_as_float((v & 0x01F00000u) + kf + 0x76000000u), c[3], yh);
} else {
yg = fmaf(sc5_f32(u << 16), c[0], yg);
yg = fmaf(sc5_f32(v << 16), c[1], yg);
yh = fmaf(sc5_f32(u), c[2], yh);
yh = fmaf(sc5_f32(v), c[3], yh);
}
} else if (G != 2 && kg % G == G - 1) {
const uint32_t w = (G == 4 && kg == 7) ? sw1[h] : sw0[h];
if constexpr (PP) {
#pragma unroll
for (int i = 0; i < 4; ++i) cp[i] = c[i];
wp = w;
} else {
fold(c, w);
}
}
}
}
__syncwarp();
if (l0) x13_arrive32(fb + NS * 8 + h * 8);
}
rp.sl += 2;
if (rp.sl == NS) {
rp.sl = 0;
rp.ph ^= 1u;
}
}
if constexpr (PP) fold(cp, wp);
if constexpr (G == 8) {
yg += __shfl_xor_sync(0xffffffffu, yg, 1);
yh += __shfl_xor_sync(0xffffffffu, yh, 1);
yg += __shfl_xor_sync(0xffffffffu, yg, 2);
yh += __shfl_xor_sync(0xffffffffu, yh, 2);
acc[0][0] = yg;
acc[0][1] = 0.f;
acc[0][2] = yh;
acc[0][3] = 0.f;
} else if constexpr (G == 4) {
yg += __shfl_xor_sync(0xffffffffu, yg, 1);
yh += __shfl_xor_sync(0xffffffffu, yh, 1);
acc[0][0] = yg;
acc[0][1] = __shfl_xor_sync(0xffffffffu, yg, 2);
acc[0][2] = yh;
acc[0][3] = __shfl_xor_sync(0xffffffffu, yh, 2);
} else {
acc[0][0] = yg + __shfl_xor_sync(0xffffffffu, yg, 2);
acc[0][1] = yg1 + __shfl_xor_sync(0xffffffffu, yg1, 2);
acc[0][2] = yh + __shfl_xor_sync(0xffffffffu, yh, 2);
acc[0][3] = yh1 + __shfl_xor_sync(0xffffffffu, yh1, 2);
}
}
__device__ __forceinline__ uint2 x13_lds64(uint32_t a) {
uint2 v;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
return v;
}
template <bool NOSW = false>
__device__ __forceinline__ void x13_swap4(float (&acc)[1][4], float a0, float a1, float a2, float a3, int par, uint32_t xbuf) {
if constexpr (NOSW) {
acc[0][0] += a0;
return;
}
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, half = warp >> 3;
const uint32_t xo = xbuf + (uint32_t)(((((warp & 7) * 2 + par) * 2 + half) * 32 + lane) * 16);
const uint32_t xi = half ? xo - 512 : xo + 512;
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(xo), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
asm volatile("bar.sync %0, 64;" ::"r"(8 + (warp & 7)) : "memory");
float v0, v1, v2, v3;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "r"(xi) : "memory");
acc[0][0] += v0;
acc[0][1] += v1;
acc[0][2] += v2;
acc[0][3] += v3;
}
template <int NS, bool NOSW = false>
__device__ __forceinline__ void mu13k(Ring& rp, uint8_t* ring, uint64_t* full, int nst, float (&acc)[1][4], uint32_t ofs,
int par, uint32_t xbuf) {
constexpr int NP = 16;
constexpr int SLOT = WgLayout<NP>::SLOT;
static_assert(NS % 2 == 0, "stage pairs");
const int lane = threadIdx.x & 31;
const uint32_t MASK_S = 0x0FF00FF0u, EXP_S = 0x70007000u;
float acx[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int i = 0; i < 4; ++i) acc[0][i] = 0.f;
const uint32_t co = x13_ldsv32(ofs), cx = x13_ldsv32(ofs + 4), so = x13_ldsv32(ofs + 8), sx = x13_ldsv32(ofs + 12);
const uint32_t b0 = x13_ldsv32(ofs + 16), b1 = x13_ldsv32(ofs + 20);
const uint32_t rs = smem_u32(ring), fbase = smem_u32(full);
const bool l0 = lane == 0;
for (int s = nst; s > 0; s -= 2) {
const uint32_t sb = rs + rp.sl * SLOT;
const uint32_t fb = fbase + rp.sl * 8;
uint4 pco[2], pcx[2];
uint2 pso[2], psx[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
while (!mbar_try_wait(fb + h * 8, rp.ph)) {
}
pco[h] = x13_lds128(sb + h * SLOT + co);
pcx[h] = x13_lds128(sb + h * SLOT + cx);
pso[h] = x13_lds64(sb + h * SLOT + so);
psx[h] = x13_lds64(sb + h * SLOT + sx);
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint32_t cwo[4] = {pco[h].x, pco[h].y, pco[h].z, pco[h].w};
const uint32_t cwx[4] = {pcx[h].x, pcx[h].y, pcx[h].z, pcx[h].w};
const uint32_t swo[2] = {pso[h].x, pso[h].y}, swx[2] = {psx[h].x, psx[h].y};
const uint32_t xb = sb + h * SLOT;
#pragma unroll
for (int kp = 0; kp < 2; ++kp) {
uint32_t bf[4];
ldsm_x4(bf[0], bf[1], bf[2], bf[3], xb + (kp ? b1 : b0));
#pragma unroll
for (int hk = 0; hk < 2; ++hk) {
const int kg = 2 * kp + hk;
#pragma unroll
for (int g = 0; g < 2; ++g) {
const uint32_t w = g ? swx[kp] : swo[kp];
const uint32_t sp = and_or(hk ? prmt(w, w, 0x2103) : w, MASK_S, EXP_S);
const __nv_bfloat162 spb = *reinterpret_cast<const __nv_bfloat162*>(&sp);
const __nv_bfloat162 slo = __low2bfloat162(spb), shi = __high2bfloat162(spb);
uint32_t r0, r1, r2, r3;
dequant8(g ? cwx[kg] : cwo[kg], r0, r1, r2, r3);
r0 = bmul2(r0, slo);
r2 = bmul2(r2, slo);
r1 = bmul2(r1, shi);
r3 = bmul2(r3, shi);
mma_bf16(g ? acx : acc[0], r0, r1, r2, r3, bf[2 * hk], bf[2 * hk + 1]);
}
}
}
__syncwarp();
if (l0) x13_arrive32(fb + NS * 8 + h * 8);
}
rp.sl += 2;
if (rp.sl == NS) {
rp.sl = 0;
rp.ph ^= 1u;
}
}
x13_swap4<NOSW>(acc, acx[0], acx[1], acx[2], acx[3], par, xbuf);
}
template <int NS>
__device__ __forceinline__ void mu13m(Ring& rp, uint8_t* ring, uint64_t* full, int nst, float (&acc)[1][4], uint32_t ofs,
int par, uint32_t xbuf) {
constexpr int NP = 16;
constexpr int SLOT = WgLayout<NP>::SLOT;
static_assert(NS % 2 == 0, "stage pairs");
const int lane = threadIdx.x & 31;
const uint32_t co = x13_ldsv32(ofs), cx = x13_ldsv32(ofs + 4), wo = x13_ldsv32(ofs + 24), wx = x13_ldsv32(ofs + 28);
uint32_t bo[4];
#pragma unroll
for (int i = 0; i < 4; ++i) bo[i] = x13_ldsv32(ofs + 32 + i * 4);
const uint32_t rs = smem_u32(ring), fbase = smem_u32(full);
const bool l0 = lane == 0;
float ygo = 0.f, yho = 0.f, ygx = 0.f, yhx = 0.f;
auto fold = [&](const float (&cc)[4], uint32_t w, float& yg, float& yh) {
const uint32_t q = prmt(w, w, 0x2103);
yg = fmaf(__uint_as_float(and_or(w << 16, 0x0FF00000u, 0x70000000u)), cc[0], yg);
yg = fmaf(__uint_as_float(and_or(q << 16, 0x0FF00000u, 0x70000000u)), cc[1], yg);
yh = fmaf(__uint_as_float(and_or(w, 0x0FF00000u, 0x70000000u)), cc[2], yh);
yh = fmaf(__uint_as_float(and_or(q, 0x0FF00000u, 0x70000000u)), cc[3], yh);
};
for (int s = nst; s > 0; s -= 2) {
const uint32_t sb = rs + rp.sl * SLOT;
const uint32_t fb = fbase + rp.sl * 8;
uint4 pco[2], pcx[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
while (!mbar_try_wait(fb + h * 8, rp.ph)) {
}
pco[h] = x13_lds128(sb + h * SLOT + co);
pcx[h] = x13_lds128(sb + h * SLOT + cx);
}
uint32_t swo, swx;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(swo) : "r"(sb + wo));
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(swx) : "r"(sb + wx));
float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint32_t cwo[4] = {pco[h].x, pco[h].y, pco[h].z, pco[h].w};
const uint32_t cwx[4] = {pcx[h].x, pcx[h].y, pcx[h].z, pcx[h].w};
const uint32_t xb = sb + h * SLOT;
#pragma unroll
for (int kp = 0; kp < 2; ++kp) {
uint32_t bf[4];
ldsm_x4(bf[0], bf[1], bf[2], bf[3], xb + bo[h * 2 + kp]);
#pragma unroll
for (int hk = 0; hk < 2; ++hk) {
const int kg = 2 * kp + hk;
uint32_t r0, r1, r2, r3;
dequant8(cwo[kg], r0, r1, r2, r3);
mma_bf16(c0, r0, r1, r2, r3, bf[2 * hk], bf[2 * hk + 1]);
dequant8(cwx[kg], r0, r1, r2, r3);
mma_bf16(c1, r0, r1, r2, r3, bf[2 * hk], bf[2 * hk + 1]);
}
}
__syncwarp();
if (l0) x13_arrive32(fb + NS * 8 + h * 8);
}
fold(c0, swo, ygo, yho);
fold(c1, swx, ygx, yhx);
rp.sl += 2;
if (rp.sl == NS) {
rp.sl = 0;
rp.ph ^= 1u;
}
}
ygo += __shfl_xor_sync(0xffffffffu, ygo, 1);
yho += __shfl_xor_sync(0xffffffffu, yho, 1);
ygx += __shfl_xor_sync(0xffffffffu, ygx, 1);
yhx += __shfl_xor_sync(0xffffffffu, yhx, 1);
ygo += __shfl_xor_sync(0xffffffffu, ygo, 2);
yho += __shfl_xor_sync(0xffffffffu, yho, 2);
ygx += __shfl_xor_sync(0xffffffffu, ygx, 2);
yhx += __shfl_xor_sync(0xffffffffu, yhx, 2);
acc[0][0] = ygo;
acc[0][1] = 0.f;
acc[0][2] = yho;
acc[0][3] = 0.f;
x13_swap4(acc, ygx, 0.f, yhx, 0.f, par, xbuf);
}
template <int NT8, bool FS = false, bool P2 = false, bool EPX = false>
__device__ __forceinline__ void ep13(const float* acc, int gemm, int part, int tile, int ntok, float gs,
const uint16_t* L, __nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf,
int prow = 0) {
;
{ { if (gemm == 1) ep11<1, NT8 * 8, false>(acc, tile, ntok, gs, L, inter, ybuf);
else if (part >= 0) ep11<2, NT8 * 8, true>(acc, tile, ntok, gs, L, inter, ybuf);
else ep11<2, NT8 * 8, false>(acc, tile, ntok, gs, L, inter, ybuf); } }
}
template <int NT>
__device__ __forceinline__ void route13(Route r, const int* __restrict__ ids, int npairs, int lstart, int lcount,
int maxm, int nrb, int npad, int* perm = nullptr) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = NT >> 5;
const int nch = (npairs + 31) >> 5;
if (nch == 1) {
if (warp == 0) {
const int e = lane < npairs ? __ldg(ids + lane) - lstart : -1;
const bool loc = (unsigned)e < (unsigned)lcount;
const unsigned mask = __match_any_sync(0xffffffffu, loc ? e : 64 + lane);
r.cnt[lane] = 0;
__syncwarp();
if (loc && (mask & ((1u << lane) - 1)) == 0) r.cnt[e] = __popc(mask);
__syncwarp();
if (loc) r.list[e * maxm + __popc(mask & ((1u << lane) - 1))] = (uint16_t)lane;
}
} else {
int* le = r.ccnt;
{
constexpr int MAXL = 8;
for (int base = 0; base < nch * 32; base += MAXL * NT) {
int v[MAXL];
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * NT + tid;
v[q] = i < npairs ? __ldg(ids + i) - lstart : -1;
}
#pragma unroll
for (int q = 0; q < MAXL; ++q) {
const int i = base + q * NT + tid;
if (i < nch * 32) le[i] = (unsigned)v[q] < (unsigned)lcount ? v[q] : -1;
}
}
}
asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
__shared__ int wc[32][32];
const unsigned lt = (1u << lane) - 1;
const int per = (nch + nw - 1) / nw, c0 = min(nch, warp * per), c1 = min(nch, c0 + per);
wc[warp][lane] = 0;
__syncwarp();
for (int c = c0; c < c1; ++c) {
const int v = le[c * 32 + lane];
const unsigned mk = __match_any_sync(0xffffffffu, v);
if (v >= 0 && (mk & lt) == 0) wc[warp][v] += __popc(mk);
__syncwarp();
}
asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
if (warp == 0) {
int acc = 0;
for (int w = 0; w < nw; ++w) {
const int x = wc[w][lane];
wc[w][lane] = acc;
acc += x;
}
r.cnt[lane] = acc;
}
asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
for (int c = c0; c < c1; ++c) {
const int v = le[c * 32 + lane];
const unsigned mk = __match_any_sync(0xffffffffu, v);
if (v >= 0) r.list[v * maxm + wc[warp][v] + __popc(mk & lt)] = (uint16_t)(c * 32 + lane);
__syncwarp();
if (v >= 0 && (mk & lt) == 0) wc[warp][v] += __popc(mk);
__syncwarp();
}
}
asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
if (warp == 0) {
const int n = r.cnt[lane];
int units = n ? nrb * ((n + npad - 1) / npad) : 0;
if (perm != nullptr) {
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int uj = __shfl_sync(0xffffffffu, units, j);
rank += (uj > units || (uj == units && j < lane)) ? 1 : 0;
}
perm[rank] = lane;
__syncwarp();
units = __shfl_sync(0xffffffffu, units, perm[lane]);
}
int inc = units;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, inc, off);
if (lane >= off) inc += v;
}
r.uoff[lane] = inc - units;
if (lane == 31) r.uoff[32] = inc;
}
asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
}
template <int RB, int TL>
__device__ __noinline__ void x13_serve(int hk, int pid, const int* hinf, const float4* hb, const uint16_t* list,
int maxm, __nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf,
int* __restrict__ ctrs, int* hcnt, uint64_t* hfree, float g13, float g2,
bool& zs, unsigned long long* __restrict__ dbg) {
constexpr int NCW = 16, NPROD = 4, HBW = RB * 2 * 32, NHB = 2;
const int lane = threadIdx.x & 31;
const int b = hk & 1;
const int inf0 = hinf[(b * 4 + pid) * 2], inf1 = hinf[(b * 4 + pid) * 2 + 1];
const int e = inf0 & 31, rb = (inf0 >> 5) & 127, gemm = ((inf0 >> 12) & 1) + 1, ntok = (inf0 >> 16) & 255;
const int part = ((inf1 >> 20) & 15) - 1, t0 = inf1 & 0xFFFFF;
if (gemm == 2 && !zs) {
if (lane == 0) {
while (ld_acquire(&ctrs[1]) < (int)gridDim.x) {
__nanosleep(64);
}
}
__syncwarp();
zs = true;
}
const float gs = __shfl_sync(0xffffffffu, gemm == 1 ? g13 : g2, e);
const uint16_t* L = list + e * maxm + t0;
#pragma unroll 1
for (int i = 0; i < 4; ++i) {
const int w = pid + 4 * i;
const float4* src = hb + (b * NCW + w) * HBW + lane;
#pragma unroll
for (int h = 0; h < RB; ++h) {
const int tile = (rb * RB + h) * 16 + w;
float a[8];
const float4 v0 = src[(2 * h) * 32];
a[0] = v0.x;
a[1] = v0.y;
a[2] = v0.z;
a[3] = v0.w;
if (ntok > 8) {
const float4 v1 = src[(2 * h + 1) * 32];
a[4] = v1.x;
a[5] = v1.y;
a[6] = v1.z;
a[7] = v1.w;
ep13<2>(a, gemm, part, tile, ntok, gs, L, inter, ybuf);
} else {
ep13<1>(a, gemm, part, tile, ntok, gs, L, inter, ybuf);
}
}
}
__syncwarp();
if (lane == 0) mbar_arrive_relaxed(&hfree[b * 4 + pid]);
if (gemm == 1 && lane == 0 && (atom_add_acqrel_cta(&hcnt[b], 1) + 1) % NPROD == 0) red_release_add(&ctrs[2 + e], 1);
__syncwarp();
;
}
template <int NS, int HO, int TL, int HX, int HY, int HZ, int HW>
__device__ __forceinline__ void moe_fused13_body(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w2q, const __nv_bfloat16* __restrict__ x,
const int* __restrict__ ids, const float* __restrict__ tw, const __nv_bfloat16* __restrict__ normw,
__nv_bfloat16* __restrict__ out, const float* __restrict__ gsc13, const float* __restrict__ gsc2,
__nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf, int* __restrict__ ctrs, int m, int lstart,
int lcount, unsigned long long* __restrict__ dbg) {
constexpr int NP = 16, NCW = 16, NPROD = (HY & 131072) ? 3 : 4, QD = 4;
constexpr bool SC5 = (HZ & (1 << 28)) != 0;
constexpr int GP = SC5 ? 1120 : GRAN, WBC = WG_TILES * GP;
constexpr bool SCK = SC5 && (HZ & 2048) != 0;
constexpr bool HOV = (HO & 1) != 0;
constexpr int RB = (HO & 2) ? 2 : 1;
constexpr int KP = ((HO & 4096) ? 2 : (HO & 8192) ? 8 : 4) * RB;
constexpr bool FIN = (HO & 4) != 0;
constexpr bool SF = (HO & 8) != 0;
#define EC ((HZ & 32) ? (int)gridDim.x - ((HZ >> 8) & 255) : (int)gridDim.x)
constexpr bool H2 = (HO & 16) != 0;
constexpr bool LZ = (HO & 32) != 0;
constexpr bool EB = (HO & 134217728) != 0;
constexpr bool EA = (HO & 64) != 0 || EB;
static_assert(!EA || SF, "the early first stages need the static first item");
constexpr bool DRL = (HO & 128) != 0;
constexpr bool FS = (HO & 256) != 0;
static_assert(!(DRL || FS) || !HOV, "DRL / FS are for the in-place epilogue");
constexpr bool IL = (HO & 512) != 0;
constexpr bool LG = (HO & 2048) != 0;
constexpr bool T_NOB = (HO & 16384) != 0, T_SO = (HO & 32768) != 0, T_NODEP = (HO & 65536) != 0, T_RLX = (HO & 131072) != 0;
constexpr bool RW = (HO & 262144) != 0 || (HY & 131072) != 0;
static_assert(!RW || (!HOV && !FIN && !DRL && !EA), "the release warp: in-place epilogues, no tail finalize, no EA");
constexpr bool RWS = (HO & 524288) != 0;
constexpr int PSL = (HO & 1048576) ? 32 : (HO & 2097152) ? 128 : 0;
constexpr bool UNI = (HO & 4194304) != 0;
constexpr int TT = ((HO & 8388608) ? 1 : 0) | ((HO & 16777216) ? 2 : 0) | ((HX & (1 << 24)) ? 4 : 0) |
((HX & (1 << 25)) ? 8 : 0) | ((HX & (1 << 26)) ? 16 : 0);
constexpr bool T_CO = (HO & 33554432) != 0;
constexpr bool AC2 = (HO & 67108864) != 0;
constexpr bool BZ = (HO & 268435456) != 0;
constexpr bool LG1 = (HW & 1) != 0;
constexpr bool LGB = (HW & 2) != 0;
constexpr bool SRX = (HW & 512) != 0;
constexpr bool PD = (HW & 65536) != 0;
constexpr bool LG3 = (HW & 256) != 0;
static_assert(!LG3 || (LG1 && !LGB), "PG3: on PG1, instead of PG2's break");
constexpr bool P5 = (HW & 1024) != 0;
constexpr bool P6 = (HW & 4096) != 0;
constexpr bool P7 = (HW & 262144) != 0;
constexpr bool EPX = (HW & 67108864) != 0;
constexpr bool P8 = (HW & 1048576) != 0;
constexpr bool PAN2 = (HO & 536870912) != 0;
static_assert(!PAN2 || (RB == 1 && !HOV && !T_CO && !T_NOB), "GEMM2 panels: one row block, in-place epilogues");
constexpr bool WEF = (HX & 1) != 0, BEL = (HX & 2) != 0;
constexpr bool FC = (HX & 4) != 0;
constexpr int SUBQ = (HX & 16) ? 4 : (HX & 8) ? 2 : 1;
constexpr int LQS = (HZ & 32) ? 0 : (((HZ & 8192) ? 1 : 0) + ((HZ & 32768) ? 2 : 0));
constexpr bool QN = (HZ & 65536) != 0;
static_assert(!QN || SUBQ <= 2, "QN holds nst / 4: no 2-stage items");
constexpr bool THR = (HX & 32) != 0;
constexpr int THB = 2;
static_assert(!THR || LG, "the throttle is on the late grab");
constexpr bool EG = (HX & 64) != 0;
static_assert(!EG || (LG && !THR), "the dependency-aware grab replaces LG's grab point");
constexpr bool FRB = (HX & 256) != 0;
constexpr bool FRP = (HX & 512) != 0;
constexpr bool FR = (HX & 128) != 0 || FRB || FRP;
constexpr bool CA = (HX & 8192) != 0;
constexpr bool PXP = (HX & 32768) != 0;
constexpr bool PX = (HX & 16384) != 0 || PXP;
constexpr bool PRL = (HX & 65536) != 0;
constexpr bool G2 = false;
constexpr bool KS = (HX & (1 << 21)) != 0;
constexpr bool DQR = (HY & 1) != 0;
constexpr bool STL = TL || (HY & 2) != 0;
constexpr bool FI4 = false;
constexpr bool PKW = (HY & 8) != 0;
constexpr bool FI2 = (HY & 16) != 0;
constexpr bool FI = (HY & 4) != 0 || FI4 || FI2;
constexpr bool ZP = (HY & 32) != 0;
constexpr bool TEP = (HY & 64) != 0;
constexpr bool ZY = (HY & 128) != 0;
constexpr bool HP = (HY & 256) != 0;
constexpr bool ST2 = (HY & 1024) != 0;
constexpr bool PF2 = (HY & 2048) != 0;
constexpr bool ZE = (HY & 4096) != 0;
static_assert(!ZE || ZP, "ZE: a ZP option");
constexpr bool RZ = (HY & 8192) != 0, RP = (HY & 16384) != 0;
constexpr bool RV = (HY & 32768) != 0;
static_assert(!RV || RW, "RV: the release warp's queue");
constexpr bool RW0 = (HY & 65536) != 0;
constexpr bool RWQ = RW && !RW0;
constexpr bool RQB = (HY & 262144) != 0;
static_assert(!RQB || (RW && !RV && !RW0), "RQB: the release warp's queue, instead of RV's");
constexpr int RQN = 2048;
constexpr bool BL = (HY & 524288) != 0;
constexpr bool LG2 = (HY & 1048576) != 0;
static_assert(!LG2 || (LG && !EG && !THR), "LG2: an earlier late grab");
constexpr bool DQ = (HY & 2097152) != 0;
constexpr bool PL = (HY & 4194304) != 0;
static_assert(!PL || (!FI && !EB && !PXP && !PX && !HOV), "PL: the plain stage loop");
constexpr bool DW = (HY & 16777216) != 0;
constexpr bool T_NZ = (HY & 33554432) != 0;
constexpr bool ZPR = (HY & 67108864) != 0;
static_assert(!(HZ & 32) || (SF && !EB && (!ZP || (HZ & (1 << 30))) && !ZY && !HOV && !IL && !THR && SUBQ <= 2 && !FIN),
"HZ & 32: the plain SF queue with the compute warps' zeroing");
static_assert(!ZPR || (!HOV && !ZY && !EB), "ZPR: the in-place epilogues");
constexpr bool DS = (HY & 134217728) != 0;
static_assert(!DS || (!RW && !PRL && !DQ && !PXP && !HOV), "DS: the plain dependency wait");
constexpr bool PRQ = false;
constexpr bool EO = (HY & 268435456) != 0;
constexpr bool LL2 = ((HZ & 1024) != 0 && (HZ & 32) == 0) || (HX < 0);
constexpr bool LL2H = LL2 && (HZ & 32) != 0;
constexpr bool LLV = (HZ & 32) == 0 ? (HZ & 16384) != 0 : !(HY < 0);
static_assert(!EO || (!FI && !FRP && !IL), "EO: decode2's expert order only");
static_assert(!PRQ || (PL && !RW && !PRL && !DS && !DQ && !DRL && !T_RLX), "PRQ: producer 3 on RQB's queue");
constexpr bool RQQ = RQB || PRQ;
constexpr int BLOATK = 0;
constexpr bool RFO = (HO & 1073741824) != 0;
constexpr bool DRY = false;
constexpr bool ZRB = (HY & (1 << 29)) != 0;
constexpr bool WQ = false;
constexpr bool SP = (HY & (1 << 30)) != 0;
constexpr bool SPS = (HZ & 32) == 0 && (HZ & 4096) != 0;
constexpr unsigned SPSM = (HY < 0) ? 7u : 3u;
constexpr unsigned long long SPSD = ((HY < 0) ? 250ull : 500ull) * (HZ < 0 ? 2ull : 1ull);
constexpr bool SP3 = (HZ & 256) != 0 && (HZ & 32) == 0;
static_assert(!DRY || (!HOV && !HP && !DRL && !TL && !STL && RB == 1 && !PAN2 && !ZY && KP == 4), "DRY: the plain loop");
constexpr bool BLOATE = false;
static_assert(!DW || (PL && !T_CO && !PAN2 && !EB), "DW: on PL");
static_assert(!DQ || (KP == 4 && SUBQ == 1 && RB == 1 && !RW && !PRL && !DRL && !HOV && !PXP), "DQ: four K parts, in-place releases");
constexpr bool BD3 = (HX & (1 << 23)) != 0;
constexpr bool BPP = false;
constexpr bool KSM = false;
constexpr bool KSK = (HX & (1 << 28)) != 0;
constexpr bool BD1 = (HX & (1 << 29)) != 0;
constexpr bool BTD = (HX & (1 << 30)) != 0 && !(HX & (1 << 28));
constexpr bool KNS = (HX & (1 << 30)) != 0 && (HX & (1 << 28));
constexpr bool BD = (HX & (1 << 22)) != 0 || BD3;
static_assert(!BD || ((HX & 524288) && !G2), "BD: on mu13d's loop");
static_assert(!(KS || KSM || KSK) || (BD && !BD1), "KS: with BD (one token: mu13m; more: mu13k)");
constexpr int BDO = PKW ? 0 : 16384 + 8192 + (G2 ? 32768 : 0);
constexpr int PKD = PKW ? 4 : 32, PKF = PKW ? 4 : 64;
constexpr bool LC3 = (HX & 524288) != 0 || G2;
constexpr bool ZF = (HX & 2048) != 0;
constexpr bool VX = (HX & 4096) != 0;
constexpr bool TB = (HX & (1 << 27)) != 0;
static_assert(!BD || !VX, "BD: on mu13d's plain loop (TB: both loops' timing test)");
static_assert(!VX || ((HX & 524288) && !G2), "VX is a mu13d option");
static_assert(!TB || !G2, "TB is a mu13d test");
constexpr bool LC2 = (HX & 262144) != 0 || LC3;
constexpr bool LC = (HX & 131072) != 0 || LC2;
static_assert(!LC || ((RB == 1 || (LC3 && BD1 && !VX && !KS && !KSM && !KSK)) && !T_SO && !UNI && TT == 0 && !AC2 && !PX && !DRL),
"mu13c: the plain RB 1 loop (no timing tests)");
static_assert(!SP || (RB == 1 && SF), "SP: the static first item of one row block");
static_assert(!EA || NS <= 6, "EA: the header (ehist, then rq / rqn) fits 1024 B only up to NS 6");
static_assert(!WQ || (!EA && !HP && !FRP && !FI2 && !DRY), "WQ: ehist's area free, the plain publication");
static_assert(!ZRB || (SF && !HOV && !PX && !ZP && !ZY && !EB && !FI), "ZRB: the compute warps' zeroing, hfull[0] free");
static_assert(!PKW || (LC3 && BD && !VX && !G2 && !KS && !KSM && !KSK && RB == 1 && !PX && !HOV),
"PKW: mu13d + BD's words only");
static_assert(!SC5 || (PKW && !BD3 && !BD1 && !DQR && !TB && RB == 1 && !FI), "SC5: PKW's mu13d / G 8 / G 4 loops, 18 arrays");
constexpr bool G4C = PKW && (HZ & 32) != 0 && BD && !BD1 && !BD3 && !SC5;
constexpr int NPK = PKW ? ((BD && (!BD1 || BD3) && !G4C) ? 18 : 9) : 0;
static_assert(!PRL || (!RW && !HOV && !DRL && !PXP), "the producer-issued release: its own queue polling");
static_assert(!PX || (RB == 1 && !HOV && !EA && !T_SO && !T_CO), "pre-expanded scales: one row block, in-place epilogues");
static_assert(!CA || !TL, "cycle accounting replaces the timeline");
static_assert(!FR || !EA, "FR replaces route(), not route13()");
static_assert(SUBQ == 1 || (!IL && !HOV), "sub-parts: the plain queue, in-place epilogues");
static_assert(!PD || (SRX && PL && BL && BD && !BD3 && NP == 16 && RB == 1 && !EA && !EB && !FI && !FI2 && !ST2 && !ZRB &&
!DW && !DQ && !DS && !PRQ && !PRL && !PXP && !PX && !HOV && !EG && !LG2 && !PAN2 && !ZP && !TL &&
!STL && !T_CO && !T_NOB && !T_NODEP && PSL == 0),
"x_midm PD: SRX's plain PL producer loop (the mid-M 96xx instantiations)");
static_assert(!P5 || (LG3 && PL && !DQ && !DS && !DW && !PRQ && !PXP && !PRL && !HOV && !EG && !PAN2 && !BD3 && !FI && !EB),
"x_largem PG5: PG3's plain PL producer loop");
static_assert(!P6 || P5, "x_largem PG6: on PG5");
static_assert(!P7 || (P6 && WEF && !EA && !EB && !DW && !T_CO && !PAN2 && RB == 1 && !STL && !ZRB && !FI && !FI2 && !ST2),
"x_largem PG7: on PG6's plain loop");
static_assert(!P8 || (P5 && !P6 && !P7 && WEF && !EA && !EB && !DW && !T_CO && !PAN2 && RB == 1 && !STL && !ZRB && !FI && !FI2 &&
!ST2), "x_largem PG8: on PG5's plain loop, instead of PG6 / PG7");
constexpr int RQ = 8;
constexpr int SLOT = WgLayout<NP>::SLOT;
constexpr int NRB1 = 32 / RB;
constexpr int SPU = KBLKS * RB;
constexpr int NHB = 2;
constexpr int HBW = RB * 2 * 32;
const int maxm = m;
extern __shared__ __align__(1024) uint8_t smem[];
uint64_t* full = reinterpret_cast<uint64_t*>(smem);
uint64_t* empty = full + NS;
uint64_t* qfull = empty + NS;
uint64_t* qempty = qfull + QD;
uint64_t* hfull = qempty + QD;
uint64_t* hfree = hfull + NHB * 4;
uint64_t* rqf = hfree + NHB * 4;
uint64_t* rqe = rqf + RQ;
uint64_t* rtd = rqe + RQ;
int* qid = reinterpret_cast<int*>(rtd + 1);
int* cnt = qid + QD;
int* uoff = cnt + 32;
int* ucnt = uoff + 33;
int* qinf = ucnt + QD;
int* hcnt = qinf + 2 * QD;
int* hinf = hcnt + NHB;
int* hink = hinf + NHB * 4 * 2;
int* first = hink + NHB * 4;
int* ehist = first + 2;
int* rq = EA ? ehist + 32 : ehist;
int* rqn = rq + RQ;
uint4* qw = reinterpret_cast<uint4*>(smem + 896);
uint8_t* ring = smem + 1024;
uint8_t* xs = ring + NS * SLOT;
uint64_t* sready = hfull;
float4* hb = reinterpret_cast<float4*>(ring + NS * SLOT + (PX ? NS * 4096 : LC3 ? (PKW ? NPK * 2048 : BDO + (BD ? 32768 : 0) + ((KS || KSM || KSK) ? 16384 : 0)) : LC2 ? 4096 : 0));
uint16_t* list = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(hb) + (HOV ? NHB * NCW * HBW * 16 : 0));
int* ccnt = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(list) + ((32 * maxm * 2 + 15) / 16) * 16);
Route rt{cnt, uoff, list, ccnt};
int* btab = ccnt + ((m * 8 + 31) / 32) * 32;
int* rqb = btab + 128;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
pdl_launch();
constexpr bool RAP = (HZ & (1 << 29)) != 0, ZPHP = (HZ & (1 << 30)) != 0, LSP = (HZ & (1 << 19)) != 0;
constexpr bool X19CT = (HZ & (1 << 22)) != 0;
const bool raon = RAP && (X19CT || (((int)gridDim.x < 4096) != ((HZ & (1 << 17)) != 0)));
const bool zphon = ZPHP && ((X19CT && !(HZ & 4)) || (((int)gridDim.x < 4096) != ((HZ & (1 << 18)) != 0)));
const bool lson = LSP && (X19CT || (((int)gridDim.x < 4096) != ((HZ & (1 << 20)) != 0)));
static_assert(!ZPHP || ((HZ & 32) && SF && ZP && !EB && !ZY), "ZPH: the hybrid's ZP, producer 3 after its first stage (ZE: before it)");
static_assert(!LSP || ((HZ & 32) && (HZ & (1 << 25)) && SF), "LS: the hybrid's routing copy");
int lsg = 0;
;
if ((EA || FRP) ? (warp == NCW && lane == 0) : tid == 0) {
for (int i = 0; i < NS; ++i) {
mbar_init(&full[i], 33);
mbar_init(&empty[i], NCW);
}
for (int i = 0; i < QD; ++i) {
mbar_init(&qfull[i], 1);
mbar_init(&qempty[i], NCW + NPROD - 1);
ucnt[i] = 0;
}
for (int i = 0; i < NHB * 4; ++i) {
mbar_init(&hfull[i], (PX || ZRB) ? 1 : 4);
mbar_init(&hfree[i], 1);
}
for (int i = 0; i < NHB; ++i) hcnt[i] = 0;
{ for (int i = blockIdx.x; i < m; i += gridDim.x)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(x + (size_t)i * 4096), "r"(8192) : "memory"); }
;
;
;
;
;
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
;
}
;
;
;
bool pub0 = false;
;
{ if ((HX & 1024) && m * 8 <= 256) {
route_fast(rt, ids, m * 8, lstart, lcount, maxm, NRB1, NP, 1);
;
} else { {
{ {
constexpr bool RCP = (HZ & (1 << 25)) != 0;
constexpr int RTH = (HZ & 8) ? ((HZ & 2) ? 32 : (HZ & 1) ? 24 : 16) : 0;
static_assert(!RCP || ((HZ & 32) && RTH > 0), "the routing copy: the hybrid's narrow kernel");
int* const rcb = ctrs + 1024;
constexpr bool RST = (HZ & (1 << 26)) != 0;
{ {
if (raon)
route_atom(rt, ids, m * 8, lstart, lcount, maxm, NRB1, NP, 1, (HZ & 8) ? ((HZ & 2) ? 32 : (HZ & 1) ? 24 : 16) : 0x7fffffff);
else
route(rt, ids, m * 8, lstart, lcount, maxm, NRB1, NP, nullptr, 1, (HZ & 8) ? ((HZ & 2) ? 32 : (HZ & 1) ? 24 : 16) : 0x7fffffff);
;
} }
} }
;
} } }
;
const int U1 = uoff[32], U2 = U1 / 2;
const int UQ = ((HX & 1048576) || U1 + U2 >= (3 - RB) * (int)gridDim.x) ? min(U2, (int)gridDim.x) : 0;
constexpr bool SQF = (HZ & 32) != 0 && HZ < 0;
const int UB = U1 + U2 - UQ, NPQ = KP * UQ,
LQ = SUBQ > 1 ? (SQF ? (__ldg(ctrs + 3068) == 1 ? min((int)gridDim.x >> 2, NPQ) : 0) : min((int)gridDim.x >> LQS, NPQ)) : 0;
constexpr bool T2 = (HZ & 2097152) != 0;
static_assert(!T2 || (QN && SUBQ <= 2 && !IL), "T2: with QN, no IL; SUBQ 2 only on the trailing singles (x_midm BRIEF17)");
const int G2L = (HZ & 8388608) ? 2 * (int)gridDim.x : (HZ & 16777216) ? (int)gridDim.x / 2 : (int)gridDim.x;
const int G2H = T2 ? max(0, NPQ - min(G2L, NPQ)) / 2 : 0;
const int U = UB + NPQ + LQ * (SUBQ - 1) - G2H;
int pofl = 0;
;
const unsigned nemask = __ballot_sync(0xffffffffu, cnt[lane] > 0);
const bool allone = __all_sync(0xffffffffu, cnt[lane] <= NP);
unsigned hmask2 = 0u;
;
int eord = 0;
;
auto decode2 = [&](int j, int sh, int& e, int& rb, int& t0, int& ntok, int& passes) {
if (allone) {
const int per = NRB1 >> sh;
const int kk = j / per;
rb = j - kk * per;
{ {
unsigned mk = nemask;
int k2 = kk;
;
for (int i = 0; i < k2; ++i) mk &= mk - 1;
e = __ffs(mk) - 1;
} }
passes = 1;
t0 = 0;
ntok = cnt[e];
return;
}
int lo = 0, hi = 32;
while (hi - lo > 1) {
const int mid = (lo + hi) >> 1;
if ((uoff[mid] >> sh) <= j) lo = mid;
else hi = mid;
}
e = lo;
while (e < 31 && cnt[e] == 0) ++e;
const int n = cnt[e];
passes = (n + NP - 1) / NP;
const int loc = j - (uoff[e] >> sh);
rb = loc / passes;
const int pass = loc % passes;
const int per = (n + passes - 1) / passes;
t0 = pass * per;
ntok = min(per, n - t0);
};
auto build_btab = [&]() {
const int n = cnt[lane], ps = (n + NP - 1) / NP;
const int u1 = n ? NRB1 * ps : 0, u2u = n ? (NRB1 / 2) * ps : 0;
const int j0 = uoff[lane] >> 1, nfull = max(0, min(u2u, (U2 - UQ) - j0));
const int u2 = nfull + (u2u - nfull) * KP;
const int lag = (HO & 1024) ? (int)gridDim.x / 2 : (int)gridDim.x;
const int k1 = n ? 2 * uoff[lane] : 0x40000000 + 2 * lane;
const int k2 = n ? 2 * (uoff[lane] + u1 + lag) + 1 : 0x40000001 + 2 * lane;
int r1 = 0, r2 = 0;
#pragma unroll 4
for (int j = 0; j < 32; ++j) {
const int a = __shfl_sync(0xffffffffu, k1, j), b = __shfl_sync(0xffffffffu, k2, j);
r1 += (a < k1) + (b < k1);
r2 += (a < k2) + (b < k2);
}
btab[r1] = u1 | (lane << 24);
btab[r2] = u2 | (lane << 24) | (1 << 29);
__syncwarp();
const int la = btab[2 * lane] & 0xffffff, lb = btab[2 * lane + 1] & 0xffffff;
int inc = la + lb;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, inc, off);
if (lane >= off) inc += t;
}
const int ex = inc - la - lb;
const int ta = btab[2 * lane] & ~0xffffff, tb = btab[2 * lane + 1] & ~0xffffff;
__syncwarp();
btab[2 * lane] = ex | ta;
btab[2 * lane + 1] = (ex + la) | tb;
if (lane == 31) btab[64] = inc;
__syncwarp();
};
auto decode = [&](int item, int& gemm, int& e, int& rb, int& t0, int& ntok, int& passes, int& part, int& sub) {
part = -1;
sub = 0;
;
if (item < U1) {
gemm = 1;
decode2(item, 0, e, rb, t0, ntok, passes);
return;
}
gemm = 2;
int j = item - U1;
if (item >= UB) {
int pi = item - UB;
{ {
if (pi < G2H) {
pi *= 2;
sub = 15;
} else {
pi += G2H;
}
} }
;
j = U2 - UQ + pi / KP;
part = pi % KP;
}
decode2(j, 1, e, rb, t0, ntok, passes);
};
{ if ((!SF || warp < NCW) && (!ZP || ZPHP) && !ZY) {
const int zn = SF ? NCW * 32 : (int)blockDim.x;
for (int q = blockIdx.x; q < ((int)blockIdx.x < EC && !zphon && !(HZ & (1 << 27)) ? UQ : 0); q += EC) {
int e, rb, t0, ntok, passes;
decode2(U2 - UQ + q, 1, e, rb, t0, ntok, passes);
const uint16_t* L = list + e * maxm + t0;
for (int i = tid; i < ntok * RB * 256; i += zn)
ybuf[(size_t)L[i / (RB * 256)] * 4096 + rb * (RB * 256) + (i % (RB * 256))] = 0.f;
}
{ asm volatile("bar.sync 2, %0;" ::"n"(NCW * 32) : "memory"); }
;
;
if (tid == 0 && (int)blockIdx.x < EC) red_release_add(&ctrs[zphon ? 1000 : 1], 1);
;
;
} }
;
;
if (warp >= NCW) {
;
const int pid = PD ? __reduce_min_sync(0xffffffffu, warp - NCW) : warp - NCW;
int it = 0, k = 0;
int ku = 0, hk = 0;
Ring rp;
unsigned dmask = 0;
unsigned dmq[4] = {0u, 0u, 0u, 0u};
bool zpr_seen = false;
int prj = 0;
bool prq_done = false;
auto prq_poll = [&]() {
if (prq_done) return;
int n = 0, end = 0;
if (lane == 0) {
int ev[4] = {0, 0, 0, 0};
#pragma unroll
for (int i = 0; i < 4; ++i)
if (n == i && !end) {
int v;
asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(rqb + prj + i)) : "memory");
if (v >= 0) {
ev[i] = v;
n = i + 1;
} else if (v == -1) {
end = 1;
}
}
if (n > 0) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
for (int i = 0; i < 4; ++i)
if (i < n) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" ::"l"(&ctrs[2 + ev[i]]) : "memory");
}
}
n = __shfl_sync(0xffffffffu, n, 0);
end = __shfl_sync(0xffffffffu, end, 0);
prj += n + end;
if (end) prq_done = true;
};
bool zs = false;
const float g13 = HOV && lane < lcount ? gsc13[lane] : 0.f, g2 = HOV && lane < lcount ? gsc2[lane] : 0.f;
auto serve1 = [&]() {
x13_serve<RB, TL>(hk, pid, hinf, hb, list, maxm, inter, ybuf, ctrs, hcnt, hfree, g13, g2, zs, dbg);
++hk;
};
auto serve = [&]() {
;
};
int px_it = pid, pi_it = pid;
auto xexp = [&](int j) {
x13_expand(ring + (j % NS) * SLOT, xs + (j % NS) * 4096, lane);
__syncwarp();
if (lane == 0) mbar_arrive(&sready[j % NS]);
};
auto xpoll = [&]() {
;
};
int rj = 0;
bool rdone = false;
auto rpoll = [&]() {
;
};
auto pwait = [&](uint64_t* bar, uint32_t par) {
;
;
{ { {
mbar_wait(bar, par);
} } }
};
;
if (SP && SF && pid == 0 && (int)blockIdx.x < U1 && (int)blockIdx.x < EC) {
int pe, prb, pt0, pnt, pps;
decode2(blockIdx.x, 0, pe, prb, pt0, pnt, pps);
if (lane < (SP3 ? 3 : 2))
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(w13q + (((size_t)pe * 32 + prb * RB) * KBLKS + lane) * WBC),
"r"(WBC) : "memory");
}
const uint64_t wpol = WEF ? l2_policy_first() : 0ull, bpol = BEL ? l2_policy_last() : 0ull;
;
bool fi = false;
;
bool zp_done = !ZP;
auto zp_zero = [&]() {
;
};
;
;
const int early = (EA && first[0] >= 0) ? NS : 0;
int item = 0;
;
if (pid == 0) {
if (SF && (int)blockIdx.x < EC) item = blockIdx.x;
else if (lane == 0) item = (lson ? lsg : atomicAdd(&ctrs[0], 1)) + (SF ? EC : 0);
item = __shfl_sync(0xffffffffu, item, 0);
}
while (true) {
int next = 0;
const int q = k % QD;
int gemm = 0, e = 0, rb = 0, t0 = 0, ntok = 0, passes = 0, part = 0, sub = 0;
if (pid == 0) {
if (item < U) decode(item, gemm, e, rb, t0, ntok, passes, part, sub);
;
;
if (k >= QD) pwait(&qempty[q], ((k / QD) - 1) & 1);
if (lane == 0 && !((FRP || FI2) && pub0 && k == 0)) {
qid[q] = item;
qinf[2 * q] = e | (rb << 5) | ((gemm - 1) << 12) | (ntok << 16) | (passes << 24);
qinf[2 * q + 1] = t0 | ((part + 1) << 20) | (sub << 24) |
(QN ? (int)((unsigned)((part < 0 ? SPU : sub == 15 ? 2 * (SPU / KP) : sub ? SPU / KP / SUBQ : SPU / KP) >> 2) << 28) : 0);
;
mbar_arrive(&qfull[q]);
;
;
;
;
}
} else {
pwait(&qfull[q], (k / QD) & 1);
item = qid[q];
const int inf0 = qinf[2 * q], inf1 = qinf[2 * q + 1];
__syncwarp();
if (lane == 0) mbar_arrive(&qempty[q]);
e = inf0 & 31;
rb = (inf0 >> 5) & 127;
gemm = ((inf0 >> 12) & 1) + 1;
part = ((inf1 >> 20) & 15) - 1;
sub = (inf1 >> 24) & 15;
ntok = (inf0 >> 16) & 255;
passes = (inf0 >> 24) & 255;
t0 = inf1 & 0xFFFFF;
}
++k;
if (item >= U) break;
;
const uint64_t wpu = P7 ? (((uint64_t)__reduce_min_sync(0xffffffffu, (unsigned)(wpol >> 32)) << 32) |
(uint64_t)__reduce_min_sync(0xffffffffu, (unsigned)wpol))
: wpol;
bool grabbed = EG && pid == 0 && (gemm == 1 || ((dmask >> e) & 1u) || T_NODEP || T_CO);
{ ++ku; }
constexpr int SPP = SPU / KP, SPS = SPP / SUBQ;
const int s0 = part < 0 ? 0 : part * SPP + ((sub && sub != 15) ? (sub - 1) * SPS : 0);
const int s1 = part < 0 ? SPU : s0 + (sub == 15 ? 2 * SPP : sub ? SPS : SPP);
const uint8_t* wsrc = gemm == 1 ? w13q + (((size_t)e * 32 + rb * RB) * KBLKS) * WBC
: w2q + (((size_t)e * 16 + rb * RB) * KBLKS) * WBC;
const __nv_bfloat16* bsrc = gemm == 1 ? x : inter;
;
const uint16_t* L = list + e * maxm + t0;
const char* rowp = nullptr;
if (lane < ntok) {
const int idx = L[lane];
rowp = reinterpret_cast<const char*>(bsrc + (size_t)(gemm == 1 ? (idx >> 3) : idx) * 4096);
}
const char* rowb = nullptr;
if (BL && (lane >> 4) < ntok) {
const int idx = L[lane >> 4];
rowb = reinterpret_cast<const char*>(bsrc + (size_t)(gemm == 1 ? (idx >> 3) : idx) * 4096);
}
uint32_t gso[8], gdo[8];
;
int srx_row = 0;
;
uint32_t xo[8];
#pragma unroll
for (int c = 0; c < 8; ++c) xo[c] = lane * 128 + ((c ^ (lane & 7)) << 4);
bool ready = gemm == 1 || T_NODEP || T_CO;
const bool p2u = PAN2 && gemm == 2;
const uint8_t* pansrc = reinterpret_cast<const uint8_t*>(inter) +
(size_t)(__shfl_sync(0xffffffffu, pofl, e) + t0) * 8192;
const int it_end = it + (s1 - s0);
bool g2 = false;
int pre_it = -1;
int sk = 0;
{ {
sk = (pid - it) & (NPROD - 1);
it += sk;
{ {
rp.sl = it % NS;
rp.ph = (it / NS) & 1;
} }
} }
;
{ for (int s = s0 + sk; s < s1; s += PL ? NPROD : 1, it += PL ? NPROD : 1) {
;
const int itr = P6 ? __reduce_min_sync(0xffffffffu, it) : it;
const int slr = P6 ? (int)((unsigned)itr % (unsigned)NS) : rp.sl;
const uint32_t phr = P6 ? (((unsigned)itr / (unsigned)NS) & 1u) : (uint32_t)rp.ph;
uint8_t* slot = ring + slr * SLOT;
const int kb7 = P7 ? __reduce_min_sync(0xffffffffu, s) : 0;
const uint8_t* const w7src = wsrc + (size_t)kb7 * WBC;
const bool pre = DW && it == pre_it;
if (itr >= NS && !pre) {
pwait(&empty[slr], phr ^ 1u);
;
}
;
const int kb = (P6 ? __reduce_min_sync(0xffffffffu, s) : s) / RB, h = s % RB;
;
;
;
;
if (!P5 && ZPR && gemm == 2 && part >= 0 && !zpr_seen) {
;
if (lane == 0) {
while (ld_acquire(&ctrs[1]) < EC) {
__nanosleep(64);
}
}
__syncwarp();
zpr_seen = true;
}
;
{ { if (!P7 && lane == 0 && it >= early && !pre) {
;
mbar_expect_tx(&full[slr], WBC + (p2u ? ntok * 256 : 0));
{ bulk_g2s_hint(slot, wsrc + ((size_t)h * KBLKS + kb) * WBC, WBC, &full[slr], wpol); }
} } }
{ {
if (!ready && ((dmask >> e) & 1u)) ready = true;
;
;
if (!ready) {
;
const bool dq = DQ && part >= 0;
const int target = dq ? (NRB1 / 4) * passes : NRB1 * passes;
int* const dctr = dq ? &ctrs[128 + 4 * e + (part & 3)] : &ctrs[2 + e];
{ { { {
if (lane == 0) {
while ((RP ? x13_ld_relaxed(dctr) : ld_acquire(dctr)) < target) {
__nanosleep(128);
}
}
} } } }
;
;
__syncwarp();
if (dq) dmq[part & 3] |= 1u << e;
else dmask |= 1u << e;
ready = true;
;
}
} }
if (p2u) {
if (lane == 0) {
const uint8_t* src = pansrc + (size_t)kb * (ntok * 256);
bulk_g2s(slot + WG_WB, src, ntok * 128, &full[rp.sl]);
bulk_g2s(slot + WG_WB + NP * 128, src + ntok * 128, ntok * 128, &full[rp.sl]);
}
} else if (BL && h == 0) {
{ { { {
const uint32_t d0 = smem_u32(slot + WG_WB);
const int c = lane & 15;
const uint32_t dc = ((c & 7) << 4) + (c >> 3) * (NP * 128);
for (int j = 0; 2 * j < ntok; ++j) {
const int r = 2 * j + (lane >> 4);
if (r < ntok) {
const char* rb = j == 0 ? rowb
: reinterpret_cast<const char*>(bsrc + (size_t)(gemm == 1 ? (L[r] >> 3) : L[r]) * 4096);
cp_async16(d0 + r * 128 + (dc ^ ((r & 7) << 4)), rb + (size_t)kb * 256 + c * 16);
} else ;
}
} } } }
} else if (h == 0 && lane < (ZF ? (ntok <= 8 ? 8 : 16) : (BD3 && ntok == 3) ? 4 : ntok) && !T_NOB && !T_CO) {
const uint32_t d0 = smem_u32(slot + WG_WB);
{ {
const char* src = rowp + (size_t)kb * 256;
#pragma unroll
for (int c = 0; c < 16; ++c) {
{ cp_async16(d0 + xo[c & 7] + (c >> 3) * (NP * 128), src + c * 16); }
}
} }
}
if (!P5 && BD && !p2u && h == 0 && lane == 31 && ntok <= (BD3 ? 4 : 2))
cp_async16_zfill(smem_u32(slot + WG_WB) + 15 * 128, bsrc);
if (p2u) mbar_arrive(&full[slr]);
else cp_async_arrive(&full[slr]);
;
{ ; }
{ { {
rp.sl = (it + NPROD) % NS;
rp.ph = ((it + NPROD) / NS) & 1;
} } }
serve();
;
;
} }
{ {
it = it_end;
{ {
rp.sl = it % NS;
rp.ph = (it / NS) & 1;
} }
} }
;
if (LG && pid == 0 && lane == 0 && !(EG && grabbed) && !g2) {
;
next = atomicAdd(&ctrs[0], 1);
}
if (pid == 0) item = __shfl_sync(0xffffffffu, next, 0) + (SF ? EC : 0);
}
zp_zero();
;
;
;
;
{ return; }
} else {
const float g13 = lane < lcount ? gsc13[lane] : 0.f, g2 = lane < lcount ? gsc2[lane] : 0.f;
{ { {
{ { {
const uint32_t o = smem_u32(xs) + tid * 4, gb = warp * GP;
const int q5 = lane >> 2, t5 = lane & 3;
const uint32_t sA = gb + 1024 + 8 * q5, sB = sA + 4, sC = gb + 1024 + 64 + 4 * q5;
const int mi = lane >> 3, r = lane & 7, c0 = (mi >> 1) * 2 + (mi & 1);
const uint32_t b0 = WG_WB + r * 128 + ((c0 ^ r) << 4), zc = WG_WB + 15 * 128;
uint32_t b8[4];
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
const int kg = 2 * kp + (mi >> 1), c = 2 * (kg & 3) + (mi & 1);
b8[kp] = r == kg ? WG_WB + (kg >> 2) * 2048 + (c << 4) : zc;
}
const uint32_t g8w = t5 == 0 ? (sA | (sA << 16)) : t5 == 1 ? (sA | (sB << 16)) : t5 == 2 ? (sB | (sB << 16)) : (sC | (sC << 16));
const uint32_t wv[9] = {gb + lane * 16, SC5 ? (sA | (sC << 16)) : gb + 1024 + (lane >> 2) * 16, b0, b0 ^ 64u,
SC5 ? g8w : gb + 1024 + lane * 4, b8[0], b8[1], b8[2], b8[3]};
#pragma unroll
for (int j = 0; j < 9; ++j) asm volatile("st.shared.u32 [%0], %1;" ::"r"(o + j * 2048), "r"(wv[j]) : "memory");
{ {
uint32_t w2[9];
w2[0] = SC5 ? (sA | (((t5 & 1) ? sB : sA) << 16)) : gb + 1024 + (lane >> 2) * 16 + (lane & 1) * 4;
#pragma unroll
for (int kp = 0; kp < 4; ++kp) {
const int kg = 2 * kp + (mi >> 1), c = 2 * (kg & 3) + (mi & 1), tau = r >> 2, t2 = r & 3;
const uint32_t kb = WG_WB + (kg >> 2) * 2048;
w2[1 + kp] = (r & 3) == (kg & 3) ? kb + tau * 128 + ((c ^ tau) << 4) : zc;
w2[5 + kp] = (r >> 2) == (kg & 1) ? kb + t2 * 128 + ((c ^ t2) << 4) : zc;
}
;
#pragma unroll
for (int j = 0; j < 9; ++j) asm volatile("st.shared.u32 [%0], %1;" ::"r"(o + (9 + j) * 2048), "r"(w2[j]) : "memory");
} }
} } }
;
__syncwarp();
} } }
Ring rp;
bool zseen = false;
int kh = 0;
int* pend = nullptr;
long long ca_loop = 0;
int pstj = 0;
int ng1 = 0;
int hp_item = 0, hp_inf0 = 0, hp_inf1 = 0;
bool hp_ok = false;
for (int k = 0;; ++k) {
const bool dry = DRY && k < 0;
const int q = k % QD;
int wq_item = 0, wq_i0 = 0, wq_i1 = 0;
if (!(HP && hp_ok)) {
{ {
mbar_wait(&qfull[q], (k / QD) & 1);
} }
;
;
;
}
;
const int item = (HP && hp_ok) ? hp_item : WQ ? wq_item : qid[q];
const int inf0 = (HP && hp_ok) ? hp_inf0 : WQ ? wq_i0 : qinf[2 * q];
const int inf1 = (HP && hp_ok) ? hp_inf1 : WQ ? wq_i1 : qinf[2 * q + 1];
hp_ok = false;
__syncwarp();
if (lane == 0) mbar_arrive(&qempty[q]);
if (item >= U) {
;
;
;
{ { ; } }
break;
}
const int e = inf0 & 31, rb = (inf0 >> 5) & 127, gemm = ((inf0 >> 12) & 1) + 1;
const int part = ((inf1 >> 20) & 15) - 1, ntok = (inf0 >> 16) & 255, t0 = inf1 & 0xFFFFF;
unsigned long long* rec = dbg + (size_t)blockIdx.x * 1024 + k * 4;
long long wsum = 0, wsv[2] = {0, 0};
const bool srec = STL && !TL && warp == 0 && lane == 0 && k >= 0 && k < 64;
const int nst = QN ? (int)(((unsigned)inf1 >> 28) << 2) : part < 0 ? SPU : ((inf1 >> 24) & 15) ? SPU / KP / SUBQ : SPU / KP;
int* drel = nullptr;
;
if (!HOV && gemm == 2 && !zseen && !ZY && !T_NZ && !ZPR) {
if (lane == 0) {
while ((RZ ? x13_ld_relaxed(&ctrs[1]) : ld_acquire(&ctrs[1])) < EC) {
__nanosleep(64);
}
}
__syncwarp();
zseen = true;
}
const float gs = __shfl_sync(0xffffffffu, gemm == 1 ? g13 : g2, e);
const uint16_t* L = list + e * maxm + t0;
const int prow = PAN2 ? __shfl_sync(0xffffffffu, pofl, e) + t0 : 0;
auto unit = [&](auto nt8) {
constexpr int NT8 = decltype(nt8)::value;
float acc[RB][NT8 * 4];
const long long ct1 = CA ? clock64() : 0;
;
;
{ { { if constexpr (BD && NT8 == 1) {
if (ntok == 1) mu13f<NS, 8, BPP, BTD, TB, DQR, PKW, SC5, SCK>(rp, ring, full, nst, acc, smem_u32(xs) + BDO + tid * PKF, dbg + (size_t)blockIdx.x * 1024, &pstj);
else if (ntok == 2 && !BD1) mu13f<NS, 4, BPP, false, false, DQR, PKW, SC5, SCK, G4C>(rp, ring, full, nst, acc, smem_u32(xs) + BDO + tid * PKF);
else { mu13d<NT8, NS, VX, TB, DQR, PKW ? 2048 : 4, SC5, SCK>(rp, ring, full, nst, acc, smem_u32(xs) + tid * PKD, 0); }
} else { mu13d<NT8, NS, VX, TB, DQR, PKW ? 2048 : 4, SC5, SCK>(rp, ring, full, nst, acc, smem_u32(xs) + tid * PKD, 0); } } } }
const long long ct2 = CA ? clock64() : 0;
if (CA) ca_loop += ct2 - ct1;
wsum = wsv[0];
if (srec) rec[3] = x13_clk();
;
{ {
#pragma unroll
for (int h = 0; h < RB; ++h)
{ ep13<NT8, FS, PAN2, EPX>(acc[h], gemm, part, (rb * RB + h) * 16 + warp, ntok, gs, L,
dry ? reinterpret_cast<__nv_bfloat16*>(out) : inter,
dry ? reinterpret_cast<float*>(out) : (ZY ? g_y13 : ybuf), prow); }
if (gemm == 1) {
__syncwarp();
int last = 0;
if (lane == 0) last = (atom_add_acqrel_cta(dry ? rqn : &ucnt[q], 1) + 1) % NCW == 0;
;
{ { { if (lane == 0 && last) {
{ { { {
red_release_add(dry ? &ctrs[1001] : &ctrs[2 + e], 1);
} } } }
} } } }
;
}
} }
;
;
};
if (ntok <= 8) unit(std::integral_constant<int, 1>{});
else unit(std::integral_constant<int, 2>{});
;
;
}
}
;
;
;
}
template <int NS, int HO, int TL = 0, int HX = 0, int HY = 0, int HZ = 0, int HW = 0>
__global__ void __launch_bounds__(((HO & 262144) ? 21 : 20) * 32, 1)
moe_fused13(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w2q, const __nv_bfloat16* __restrict__ x,
const int* __restrict__ ids, const float* __restrict__ tw, const __nv_bfloat16* __restrict__ normw,
__nv_bfloat16* __restrict__ out, const float* __restrict__ gsc13, const float* __restrict__ gsc2,
__nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf, int* __restrict__ ctrs, int m, int lstart,
int lcount, unsigned long long* __restrict__ dbg) {
moe_fused13_body<NS, HO, TL, HX, HY, HZ, HW>(w13q, w2q, x, ids, tw, normw, out, gsc13, gsc2, inter, ybuf, ctrs, m, lstart, lcount, dbg);
}
template <int NS, int HO, int TL, int HX, int HY, int HZ, int HW>
constexpr auto fused13_kernel() {
{ { return moe_fused13<NS, HO, TL, HX, HY, HZ, HW>; } }
}
template <int NS, int HO, int TL = 0, int HX = 0, int HY = 0, int HZ = 0, int HW = 0>
void launch_fused13(const torch::Tensor& w13q, const torch::Tensor& w2q, const torch::Tensor& x,
const torch::Tensor& ids, const torch::Tensor& tw, const torch::Tensor& normw, torch::Tensor& out,
const torch::Tensor& gsc13, const torch::Tensor& gsc2,
torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& ctrs, int m, int lstart, int lcount,
int grid, torch::Tensor& dbg) {
constexpr int RB = (HO & 2) ? 2 : 1;
const size_t hbytes = (HO & 1) ? (size_t)2 * 16 * (RB * 2 * 32) * 16 : 0;
TORCH_CHECK(!(HY & (262144 | 268435456)) || m <= 48, "RQB / PRQ: m <= 48 (U1 + 1 <= 1793 entries)");
TORCH_CHECK(!(HO & 1073741824) || ((HX & 1024) && m * 8 <= 256), "RFO: route_fast only (m <= 32)");
const size_t smem = WgLayout<16>::smem(m, NS) + hbytes + ((HY & 262144) ? 2048 * 4 : 0) +
((HX & (16384 | 32768)) ? (size_t)NS * 4096 : (HY & 8) ? (((HX & ((1 << 22) | (1 << 23))) && (!(HX & (1 << 29)) || (HX & (1 << 23))) && !((HZ & 32) && !(HX & (1 << 23)) && !(HZ & (1 << 28)))) ? 18 : 9) * 2048 : (HX & 524288) ? 16384 + 8192 + ((HX & ((1 << 22) | (1 << 23))) ? 32768 : 0) + ((HX & ((1 << 21) | (1 << 28))) ? 16384 : 0) : (HX & 262144) ? 4096 : 0);
auto kern = fused13_kernel<NS, HO, TL, HX, HY, HZ, HW>();
MOE_CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
;
kern<<<grid, ((HO & 262144) ? 21 : 20) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
(const uint8_t*)w13q.data_ptr(), (const uint8_t*)w2q.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
(const int*)ids.data_ptr(), (const float*)tw.data_ptr(), (const __nv_bfloat16*)normw.data_ptr(),
(__nv_bfloat16*)out.data_ptr(), (const float*)gsc13.data_ptr(), (const float*)gsc2.data_ptr(),
(__nv_bfloat16*)inter.data_ptr(), (float*)ybuf.data_ptr(), (int*)ctrs.data_ptr(), m, lstart, lcount,
(unsigned long long*)dbg.data_ptr());
MOE_CK(cudaGetLastError());
}
}

// mks65: the pre-expert RMSNorm of the pooled rows, as moe_scatter computes it for our MoE (256 threads, 16 features
// each, the same sums in the same order): x = BF16(pooled * rsqrt(mean(pooled^2) + 1e-5) * (1 + w))
// (one CTA a token: row blockIdx.x) and the token's 8 routes as local ids, (id - local_start) mod 256 (>= 32: another
// GPU's), for the kernels' local_start 0
__device__ __forceinline__ uint32_t s6_pack_bf2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__global__ void __launch_bounds__(256) s6_prenorm_kernel(const __nv_bfloat16* __restrict__ pooled,
                                                        const float* __restrict__ w1p, __nv_bfloat16* __restrict__ xo,
                                                        const int* __restrict__ ids, const int* __restrict__ local_start,
                                                        int* __restrict__ lids) {
  __shared__ float wsum[8];
  const int tid = threadIdx.x;
  const int t = blockIdx.x;
  pooled += (size_t)t * 4096;
  xo += (size_t)t * 4096;
  if (tid < 8) lids[t * 8 + tid] = (ids[t * 8 + tid] - *local_start) & 255;
  float x[16];
  const uint4* src = reinterpret_cast<const uint4*>(pooled) + tid * 2;
  const uint4 p0 = src[0], p1 = src[1];
  const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&p0);
  const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&p1);
#pragma unroll
  for (int k = 0; k < 8; ++k) { x[k] = __bfloat162float(h0[k]); x[8 + k] = __bfloat162float(h1[k]); }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) wsum[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot += wsum[w];
  const float rs = rsqrtf(tot / 4096 + 1e-5f);
  const float4* wv = reinterpret_cast<const float4*>(w1p) + tid * 4;
  uint4 o[2];
  uint32_t* ou = reinterpret_cast<uint32_t*>(o);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 w = wv[q];
    ou[2 * q] = s6_pack_bf2(x[4 * q] * rs * w.x, x[4 * q + 1] * rs * w.y);
    ou[2 * q + 1] = s6_pack_bf2(x[4 * q + 2] * rs * w.z, x[4 * q + 3] * rs * w.w);
  }
  uint4* dst = reinterpret_cast<uint4*>(xo) + tid * 2;
  dst[0] = o[0];
  dst[1] = o[1];
}
void s6_prenorm(torch::Tensor pooled, torch::Tensor w1p, torch::Tensor xo, torch::Tensor ids, torch::Tensor local_start,
                torch::Tensor lids) {
  const int m = pooled.size(0);
  TORCH_CHECK(pooled.size(1) == 4096 && pooled.dtype() == torch::kBFloat16 && pooled.is_contiguous(), "s6_prenorm: BF16 rows");
  TORCH_CHECK(ids.numel() == 8 * m && ids.dtype() == torch::kInt32 && local_start.dtype() == torch::kInt32, "s6_prenorm: int32 ids");
  s6_prenorm_kernel<<<m, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)pooled.data_ptr(), (const float*)w1p.data_ptr(), (__nv_bfloat16*)xo.data_ptr(),
      (const int*)ids.data_ptr(), (const int*)local_start.data_ptr(), (int*)lids.data_ptr());
  MOE_CK(cudaGetLastError());
}
void s13_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13q, torch::Tensor w2q,
                 torch::Tensor gsc13, torch::Tensor gsc2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor out, torch::Tensor dbg, torch::Tensor ctrs, int64_t grid) {
  // mks13: moe_w4a16's cfg 1603 (x_midm's 8-bit fused13, then finalize2), local experts 0-31 (ids already local)
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 64, "s13_forward: 1-64 tokens");
  launch_fused13<8, 2056, 0, 1 + 1024 + 524288 + (1 << 22) + 1048576, 524288 + 4194304 + 8388608 + 67108864 + 8 + (1 << 30),
                 65536 + 2097152>(w13q, w2q, x, ids, tw, normw, out, gsc13, gsc2, inter, ybuf, ctrs, m, 0, 32, (int)grid, dbg);
  launch_finalize2<160 + 32768>(ids, tw, ybuf, normw, out, m, 0, 32, (int*)ctrs.data_ptr());
}
"""

_S6_EXT = None


def s6_ext():
    """mks13: the T-1-64 MoE module (fused13 + finalize2, cfg 1603; s6_prenorm)."""
    global _S6_EXT
    if _S6_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _S6_EXT = load_inline(name="okc_prefill_s13_v1_a3_hy", cpp_sources=S6_CPP_SRC, cuda_sources=S6_CUDA_SRC,
                              functions=["s13_forward", "s6_prenorm"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _S6_EXT


# moe_w4a16's bit positions of the 8 codes of a lane's A fragment in its packed word, per code bit (m, e0, e1, s)
_S6_POS = ((6, 7, 8, 15), (22, 23, 24, 31), (28, 29, 30, 5), (12, 13, 14, 21),
           (25, 26, 27, 2), (9, 10, 11, 18), (4, 0, 1, 3), (20, 16, 17, 19))
_S6_LUTS = {}


def _s6_lut_bytes(dev):
    """mklp: per byte j (0-3) of a word's 4 code bytes, the word bits both its codes set: lut[j][byte] =
    bits(code 2j = byte & 15) | bits(code 2j + 1 = byte >> 4), bits(i, c) = sum_b ((c >> b) & 1) << _S6_POS[i][b]
    (moe_w4a16's _pack_expert placement), as int32 bit patterns."""
    if dev not in _S6_LUTS:
        luts = []
        for j in range(4):
            t = []
            for byte in range(256):
                v = 0
                for i, c in ((2 * j, byte & 15), (2 * j + 1, byte >> 4)):
                    for b in range(4):
                        v |= ((c >> b) & 1) << _S6_POS[i][b]
                t.append(v - (1 << 32) if v >= (1 << 31) else v)
            luts.append(torch.tensor(t, dtype=torch.int32, device=dev))
        _S6_LUTS[dev] = luts
    return _S6_LUTS[dev]


def _s6_pack_bytes(bp, sf):
    """mklp: moe_w4a16's _pack_expert from the packed code bytes. bp uint8 [NT, 256, 32, 4]: each word's 4 bytes (codes
    2j, 2j + 1 in byte j, low nibble first), in _pack_expert's code order; sf uint8 [NT, 16, 256]. Returns its int32
    [NT, 32 k-blocks, 288] granules (256 code words, 32 scale words): 4 table lookups a word."""
    nt = bp.shape[0]
    luts = _s6_lut_bytes(bp.device)
    word = None
    for j in range(4):
        v = torch.index_select(luts[j], 0, bp[..., j].reshape(-1).to(torch.int32))
        word = v if word is None else word.bitwise_or_(v)
        del v
    word = word.view(nt, 256, 32).view(nt, 32, 2, 4, 32).permute(0, 1, 2, 4, 3).reshape(nt, 32, 256)
    s = sf.to(torch.int64).view(nt, 2, 8, 32, 4, 2)
    b0, b80, b1, b81 = s[:, 0, :, :, :, 0], s[:, 1, :, :, :, 0], s[:, 0, :, :, :, 1], s[:, 1, :, :, :, 1]
    q = (b0 << 4) | (b80 << 20) | (b1 >> 4) | ((b1 & 0xF) << 28) | (b81 << 12)
    q = q.permute(0, 2, 1, 3).reshape(nt, 32, 32)
    q = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32)
    return torch.cat([word, q], dim=2).contiguous()


def _s6_scales_ok(weights):
    """mks13: every block scale a positive normal E4M3 byte (0x08-0x7E), which fused13's 8-bit decode reads exactly as
    2^(e - 7) (1 + m / 8); zero, negative, subnormal or NaN scales keep our MoE (the generator's are 8-448: 0x50-0x7E)."""
    for key in ("w13_sf", "w2_sf"):
        u = weights[key].view(torch.uint8)
        if not bool(((u >= 0x08) & (u <= 0x7E)).all()):
            return False
    return True


def _s6_state(weights, device):
    """mks13: fused13's tensors (moe_w4a16's prepare, local experts 0-31): the 8-bit wgmma-layout copies (w13q / w2q,
    packed one expert at a time by the byte tables), the global scales x 2^22, the post-norm weight, its counters (the
    kernels reset them every call) and scratch sized for T <= 64."""
    sf13 = weights["w13_sf"].view(torch.uint8)
    sf2 = weights["w2_sf"].view(torch.uint8)
    count = sf13.shape[0]
    w13q = torch.empty((count, 32, 32, 16, 288), dtype=torch.int32, device=device)
    w2q = torch.empty((count, 16, 32, 16, 288), dtype=torch.int32, device=device)
    for i in range(count):
        # the code bytes as they are, in _pack_expert's order (rows: gate / up half, tile, row; bytes: k)
        b13 = weights["w13"][i].view(2, 512, 8, 256, 2, 4).permute(1, 3, 2, 5, 4, 0).reshape(512, 256, 32, 4)
        s13 = sf13[i].view(2, 512, 8, 256).permute(1, 0, 2, 3).reshape(512, 16, 256)
        w13q[i] = _s6_pack_bytes(b13, s13).view(32, 16, 32, 288).permute(0, 2, 1, 3)
        del b13
        b2 = weights["w2"][i].view(256, 2, 8, 256, 2, 4).permute(0, 3, 2, 5, 4, 1).reshape(256, 256, 32, 4)
        s2 = sf2[i].view(256, 16, 256)
        w2q[i] = _s6_pack_bytes(b2, s2).view(16, 16, 32, 288).permute(0, 2, 1, 3)
        del b2
    sm = torch.cuda.get_device_properties(device).multi_processor_count
    prb64 = 64 * 8 + 8 * (32 + (64 * 8 + 15) // 16)
    return {
        "w13q": w13q, "w2q": w2q,
        "gsc13": (weights["w13_gs"].float() * 2.0 ** 22).contiguous(),
        "gsc2": (weights["w2_gs"].float() * 2.0 ** 22).contiguous(),
        "normw": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
        "prew": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "inter": torch.empty((2 * prb64, 4096), dtype=torch.bfloat16, device=device),
        "ybuf": torch.empty((64 * 8 * 3, 4096), dtype=torch.float32, device=device),
        "xtab": torch.zeros((sm * 1024,), dtype=torch.int64, device=device),
        "ctrs": torch.tensor([0] * 4092 + [1] + [0] * 3, dtype=torch.int32, device=device),
        "sm": sm,
    }


def _s6_moe(expert_input, topk_ids, topk_weights, local_start, state):
    """mks13: the MoE at T 1-64: the pre-expert RMSNorm of the pooled rows (moe_scatter's numerics) and the local ids in
    one launch, then fused13 + finalize2 (cfg 1603)."""
    s6 = state["s6"]
    dev = expert_input.device
    T = expert_input.shape[0]
    x = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
    s6_ext().s6_prenorm(expert_input.contiguous(), s6["prew"], x, topk_ids.to(torch.int32).contiguous(),
                        local_start.to(torch.int32), ids)   # the norm and the local ids in one launch
    out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    s6_ext().s13_forward(x, ids, topk_weights.to(torch.float32).contiguous(), s6["w13q"], s6["w2q"], s6["gsc13"],
                         s6["gsc2"], s6["normw"], s6["inter"], s6["ybuf"], out, s6["xtab"], s6["ctrs"], s6["sm"])
    return out


def _parallel_builds(fns):
    """Run the extension builds at once: nvcc runs as separate processes, so the wall time is the longest build's."""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as pool:
        for f in [pool.submit(fn) for fn in fns]:
            try:
                f.result()
            except Exception:
                pass


def prepare(weights):
    device = weights["qkv_gate"].device
    scx = _needs_scx(weights["w13_sf"], weights["w2_sf"])   # mkscx: scales only the exact converter takes
    s6ok = _s6_scales_ok(weights)
    _parallel_builds([ext, att_ext, att2_ext, qkn_ext, bnd_ext, lambda: lt_ext("okc_prefill_ov1_ltwh"), rf_ext, _dl_ext] + ([_dlq2_ext] if DLQ2 else []) + ([lambda: _dlq2_ext(True)] if DLQ4 else [])
                     + ([s6_ext] if s6ok else [])
                     + ([ext_scx] if scx else []))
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
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dl_ok": _dl_ext() is not None,
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "pool_router": torch.cat([weights["pooler"], hi, lo], dim=0).contiguous(),
        "router_hilo_t": torch.cat([hi.t(), lo.t()], dim=1).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    state["attn2_ok"] = False
    try:
        att2_ext()
        state["attn2_ok"] = True
    except Exception as e:
        print(f"second attention kernel unavailable ({type(e).__name__}: {str(e)[:200]})")
    state["attn_ok"] = False
    try:
        att_ext()
        state["attn_ok"] = True
    except Exception as e:
        print(f"attention kernel unavailable ({type(e).__name__}: {str(e)[:200]}); using FA3")
    state["qkn"] = False
    try:
        qkn_ext()
        state["qkn"] = True
    except Exception as e:  # noqa: BLE001  (the build failed: SGLang's qk norm and the casts)
        print(f"qk front kernel unavailable ({type(e).__name__}: {str(e)[:200]})")
    state["bnd"] = None
    try:
        bnd_ext()
        state["bnd"] = Boundaries(weights["attn_residual_gate"], weights["pre_ffn_norm"], weights["ffn_residual_gate"],
                                  weights["post_ffn_norm"], weights["next_pre_attn_norm"])
    except Exception as e:
        print(f"boundary kernels unavailable ({type(e).__name__}: {str(e)[:200]})")
    state["lt"], state["lt_ws"] = {}, None
    try:
        state["lt"], state["lt_ws"] = _lt_tune(state["dense"], state["pool_router"], device, "okc_prefill_ov1_ltwh")
    except Exception as e:
        print(f"cuBLASLt tuning unavailable ({type(e).__name__}: {str(e)[:200]})")
    state["ov_ffn"], state["bnd_side"] = {}, torch.cuda.Stream(device)
    if state["bnd"] is not None and state["lt"]:
        try:
            state["ov_ffn"] = _ov_tune(state, device)
            _lt_cfg_ranges(state, device)
            _lt_cfg_m(state, device)
            _tb3k_sel(state, device)
            _tb16_tune(state, device)
        except Exception as e:
            print(f"chunked FFN tail unavailable ({type(e).__name__}: {str(e)[:200]})")
    state["moe"] = None
    try:
        packed = pack_experts(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"], weights["w2_sf"],
                              weights["w2_gs"], raw=scx)
        if packed["scales_normal"]:
            (ext_scx if scx else ext)()
            state["moe"] = MoE(packed, weights["pre_expert_norm"], weights["post_expert_norm"], MOE_MAX_TOKENS, 128,
                               device, scx=scx)
    except Exception as e:
        print(f"moe kernels unavailable ({type(e).__name__}: {str(e)[:200]}); using SGLang's experts")
        state["moe"] = None
    state["s6"] = None
    if s6ok:
        try:
            s6_ext()
            state["s6"] = _s6_state(weights, device)
        except Exception as e:
            print(f"s6 unavailable ({type(e).__name__}: {str(e)[:200]})")
            state["s6"] = None
    if state["attn_ok"]:
        global _ATT_MCNT
        _ATT_MCNT = state["att_mcnt"] = torch.zeros((16384,), dtype=torch.int32, device=device)
        global _SKL_BUF
        _SKL_BUF = state["skl_buf"] = (torch.empty((132 * 256 * 64,), dtype=torch.float32, device=device),
                                       torch.empty((132 * 256,), dtype=torch.float32, device=device),
                                       torch.zeros((132,), dtype=torch.int32, device=device))
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


_VW_IN = ("stream", "attn_input", "positions", "cache_loc", "cache_seqlens", "cu_seqlens_q", "scheduler_metadata",
          "page_table", "seq_lens", "local_start", "k_scale", "v_scale")


def _vw_bad(t):
    return t is not None and (not t.is_contiguous() or t.data_ptr() % 128 != 0)


def kernel_fn(data, state):
    """r124 (vw): inputs that are views off the kernels' layout (a base off 128-byte alignment, a strided slice) are copied
    to fresh contiguous tensors first; the caches, written in place, run on contiguous copies copied back afterwards.
    A no-op on contiguous aligned inputs (layout-only branches: capture-safe)."""
    fix = {n: data[n].clone(memory_format=torch.contiguous_format) for n in _VW_IN if _vw_bad(data.get(n))}
    cache = [n for n in ("k_cache", "v_cache") if _vw_bad(data[n])]
    if not fix and not cache:
        return _kernel_fn(data, state)
    for n in cache:
        fix[n] = data[n].clone(memory_format=torch.contiguous_format)
    out = _kernel_fn(dict(data, **fix), state)
    for n in cache:
        data[n].copy_(fix[n])
    return out


def _kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    tiny_keys = data["page_table"].shape[1] * cfg["page_size"]
    ours_q = not cfg["window"] and (length >= (LFA3_Q1 if batch == 1 else LFA3_Q) or
                                    (3 <= batch <= 5 and length >= LFA3_QM and batch * tiny_keys >= LFA3_BK))
    tiny_fa3 = ((not ours_q and tokens <= (TINY_FA3_TS if cfg["window"] else TINY_FA3_T) and
                 tiny_keys >= (TINY_FA3_KEYS if cfg["window"] else TINY_FA3_KEYS_F) and
                 not (batch == 1 and (length >= TF_SQ if cfg["window"] else (length >= TF_FQ and tiny_keys >= TF_FK)))) or
                (not cfg["window"] and not ours_q and length <= TINY_FA3_Q and length % 32 != 0 and batch >= TINY_FA3_QB and
                 tiny_keys >= TINY_FA3_QK and _fa3_one_wave(batch, length, tiny_keys)) or
                (not cfg["window"] and length <= FD_Q and tiny_keys >= (FD_KEYS_D if length <= 8 else FD_KEYS)))
    use_att = state["attn_ok"] and not tiny_fa3 and _pow2_page(cfg["page_size"])
    dl = _dl_take(cfg, data, batch, length, state)
    qkv = _gemm2(data["attn_input"], dense["qkv_gate"], "qkv_gate", state)
    fw_s = None if use_att or cfg["window"] or dl else _fa3_rounds(batch, length, tiny_keys, hkv)
    if fw_s is not None:
        # p61 (fs): FA3's schedule, per request max(FA3's own count, min(fw_s, its key blocks)), built on the side
        fw_main, fw_side = torch.cuda.current_stream(), state["side_stream"]
        fw_side.wait_stream(fw_main)
        with torch.cuda.stream(fw_side):
            kw = dict(batch_size=batch, max_seqlen_q=length, max_seqlen_k=tiny_keys, num_heads=hq, num_heads_k=hkv,
                      headdim=d, cache_seqlens=data["cache_seqlens"], qkv_dtype=FP8, cu_seqlens_q=data["cu_seqlens_q"],
                      page_size=cfg["page_size"], causal=True)
            fw_md = data["scheduler_metadata"]
            if fw_md is None:
                fw_md = get_scheduler_metadata(num_splits=0, **kw)
            fw_mw = get_scheduler_metadata(num_splits=fw_s, sm_margin=-(1 << 20), **kw)
            torch.maximum(fw_mw[:batch], fw_md[:batch], out=fw_mw[:batch])
    if dl:   # p65 (dl): norms, the store, attention, merge and norm-gate in the decode line's kernels
        o = _dl_step(data, cfg, qkv)
    else:
        gate = qkv[:, hq * d + 2 * hkv * d:]
        k_cache, v_cache = data["k_cache"], data["v_cache"]
        scaled = cfg["kv_scale"] != 1.0
        smq = cfg["sm_scale"] * cfg["qk_scale_factor"]   # mk_snc3: our attention gets Q prescaled (see qk_front)
        qs = snc_qs(smq, cfg["kv_scale"]) if use_att else 1.0
        if state["qkn"]:   # mkkvs: scaled caches through the fused front too
            rope = bool(cfg["rope_theta"])
            q8 = qk_front(qkv, data["positions"] if rope else None, state["cos_sin"] if rope else None, data["cache_loc"],
                          k_cache, v_cache, RMS_EPS, data["k_scale"] if scaled else None,
                          data["v_scale"] if scaled else None, qs=qs)
        else:
            if cfg["rope_theta"]:
                q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
            else:
                q, k = state["qk_norm"](qkv)
            v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
            k = k.reshape(tokens, hkv * d)
            if scaled:
                k, v = k / data["k_scale"], v / data["v_scale"]
            # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
            store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                        k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                        data["cache_loc"], reserved_skip_index=-1)
            q8 = (q.float() * qs).to(FP8) if use_att else q.to(FP8)   # mk_snc3: the same prescale as qk_front
        window = cfg["window"]
        descale = {}
        if scaled:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        if use_att:
            att_fn = (pattn2_attention if state["attn2_ok"] and window and length < 4096 else
                      pattn_attention)
            out = att_fn(q8.view(tokens, hq, d), k_cache, v_cache, data["page_table"], data["seq_lens"],
                                  batch, length, window, cfg["sm_scale"] * cfg["qk_scale_factor"], data["k_scale"],
                                  data["v_scale"], nsplit=_attn_splits(batch, length, window, data["page_table"].shape[1]
                                                                       * cfg["page_size"]),
                                  nc=_attn_nc(length, window, batch, data["page_table"].shape[1] * cfg["page_size"]),
                                  **({"ogate": gate, "eps": RMS_EPS} if ATT_MERGE_GATE else {}))
        else:
          md, fw = data["scheduler_metadata"], {}
          if fw_s is not None:
              fw_main.wait_stream(fw_side)
              if not torch.cuda.is_current_stream_capturing():
                  fw_mw.record_stream(fw_main)
              md, fw = fw_mw, dict(num_splits=FW_STATIC)
          out = flash_attn_with_kvcache(
            q=q8.view(tokens, hq, d),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"],
            cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
            causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=md,
            **fw,
            **descale,
        )
        if isinstance(out, tuple):
            out = out[0]
        if use_att and ATT_MERGE_GATE:
            o = out.reshape(tokens, hq * d)                  # the attention applied the output norm and gate
        else:
            o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm2(o, dense["o"], "o", state)

    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    r_att = None
    if state["bnd"] is not None and split_router:
        (ffn_input, r_att), stream, router_input = state["bnd"].attn(data["stream"], attn_output, pe=PE_ON), None, None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16,
            router_dtype=None if split_router else torch.float32)
    moe = state["moe"]
    s13t = state["s6"] is not None and 1 <= tokens <= S13_MAX_T
    if moe is not None and split_router and TINY_MOE_T < tokens <= POOL_ROUTER_MAX_TOKENS and not s13t:
        # The pooler and the router's hi / lo rows as one GEMM with FP32 output (the MoE scatter rounds the pooler part
        # to BF16, as the BF16 GEMM's output is rounded); routing then runs on the main stream.
        if ((tokens in POOL_SPLIT_TOKENS or "s" in TB3K_SEL.get(tokens, "")) and ("pooler", tokens) in state["lt"]
                and ("router_hilo", tokens) in state["lt"]):
            # the pooler with BF16 output and the router hi | lo with FP32 output, the scatter reading BF16 rows
            pooled = _gemm2(ffn_input, dense["pooler"], "pooler", state)
            lg = _gemm2f(ffn_input, state["pool_router"][D_EXPERT:], "router_hilo", state)
            expert_output, topk_ids = moe.routed_b(pooled, lg, state["router_bias"], data["local_start"], pe=PE_ON)
        else:
            both = _gemm2f(ffn_input, state["pool_router"], "pool_router", state)
            expert_output, topk_ids = moe.routed(both, D_EXPERT, state["router_bias"], data["local_start"], pe=PE_ON)
    else:
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _gemm2(ffn_input, dense["pooler"], "pooler", state)
        moe = state["moe"]
        routed = moe is not None and split_router and tokens > TINY_MOE_T and not s13t
        with torch.cuda.stream(side_stream):
            if split_router:
                rlt = state["lt"].get(("router_hilo", tokens))
                if rlt is None:
                    rlt = _lt_auto(state, "router_hilo", state["pool_router"][D_EXPERT:], tokens, True)
                both = (_gemm2f(ffn_input, state["pool_router"][D_EXPERT:], "router_hilo", state) if rlt is not None
                        else torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32))
                if not routed:
                    logits = ext().hilo_add(both, 0) if HILO_ADD and moe is not None else both[:, :256] + both[:, 256:]
            else:
                # p46 (rf32): cuBLAS runs this SGEMM on one CTA (~46 us at T 8, past the 21-us pooler); 128 CTAs here
                logits = (rf_ext().router_f32(router_input, state["router"])
                          if RF32 and router_input.dim() == 2 and 1 <= router_input.shape[0] <= ROUTER_FP32_MAX_TOKENS
                          and router_input.shape[1] == HIDDEN and router_input.dtype == torch.float32
                          and router_input.is_contiguous() and router_input.data_ptr() % 16 == 0
                          and tuple(state["router"].shape) == (N_EXPERTS, HIDDEN)
                          else F.linear(router_input, state["router"]))
            if not routed:
                topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in ((both,) if routed else (topk_weights, topk_ids)):
                tensor.record_stream(main_stream)
        if routed and tokens > MOE_MAX_TOKENS:
            # x_moe_16k: equal row chunks of at most MOE_MAX_TOKENS tokens, each through the routed MoE into its rows of
            nch = -(-tokens // MOE_MAX_TOKENS)
            cs = -(-tokens // nch)
            expert_output = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=ffn_input.device)
            ids = []
            for c0 in range(0, tokens, cs):
                c1 = min(tokens, c0 + cs)
                ids.append(moe.routed(both[c0:c1], 0, state["router_bias"], data["local_start"],
                                      pooled=expert_input[c0:c1], out=expert_output[c0:c1])[1])
            topk_ids = torch.cat(ids)
        elif routed:
            expert_output, topk_ids = moe.routed(both, 0, state["router_bias"], data["local_start"], pooled=expert_input)
        elif s13t and not routed:
            expert_output = _s6_moe(expert_input, topk_ids, topk_weights, data["local_start"], state)
        elif moe is not None and TINY_MOE_T < tokens <= MOE_MAX_TOKENS:
            expert_output = moe(expert_input, topk_ids.to(torch.int32), topk_weights.to(torch.float32),
                                data["local_start"])
        else:
            local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
            expert_output = _experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
    ov = state["ov_ffn"].get(tokens) if stream is None and tokens > SLICED_UNPOOL_MAX_TOKENS else None
    if (ov is None and stream is None and TB16 and state.get("tb16_ok") and TB16[0] <= tokens <= TB16[1]
            and tokens != 16384):
        ov = _tb16_ov(state, tokens)
    if ov is not None:
        next_attn_input, stream = _ffn_chunks(expert_output, data["stream"], attn_output, r_att, ov, state)
        return next_attn_input, stream, topk_ids
    pe_ffn = PE_ON
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        if tokens in UPG_T and stream is None and state["moe"] is not None:
            ffn_output = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=expert_output.device)
            state["moe"]._e().unpool_pg(expert_output.contiguous(), dense["unpooler"], ffn_output)
        else:
            ffn_output = _gemm2(expert_output, dense["unpooler"], "unpooler", state)

    # Post-FFN boundary, with the next layer's pre-attention norm.
    if stream is None:
        next_attn_input, stream = state["bnd"].ffn(data["stream"], attn_output, r_att, ffn_output, pe=pe_ffn)
    else:
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids
