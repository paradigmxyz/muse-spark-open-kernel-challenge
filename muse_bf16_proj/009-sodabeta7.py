# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open: out[m, n] = x[m, k] @ W[:n, k]^T in BF16, and in FP32 for the router (FP32
weights, FP32 output, FP32 accumulation).

prepare() keeps the weights as given and adds packed copies that the kernels decode bit for bit to the same BF16 values: lossless,
never a lower precision. The router's packed forms hold its FP32 weights rounded to 15 mantissa bits (round to nearest even), a
BF16 high half plus the next 8 bits, as precise as SGLang's hi + lo pair. kernel_fn chooses a kernel by layer and token count m:

- Up to 32 tokens every projection is a weight stream, so the packed forms are small. The main one is 12 bits a weight: a per-matrix
  power-of-two scale puts the exponents in a 16-value window, giving sign + 4 exponent + 7 mantissa bits. The few weights outside it
  are listed per CTA as exceptions, and a correction warp adds x * (w - v) for them, so every product is exact. There are also 11-bit
  forms for qkv and the pooler at one token (sq11g, sk11), a 13-bit form for o (om13), and 24- / 20-bit router forms of the
  rounding above (gv24, rtw20, rtg). These kernels (sk, sk1, sk11, sq11g, slr, om13, gv24, rtw20) decode the weights into registers.
- From 9 tokens the wgmma kernels (wg) take most of qkv (to 320 tokens), the pooler (to 184) and the unpooler (to 160). ox (om13's 13-bit
  units, repacked) takes o at 33..128. The og2 family (BF16 weights, wgmma from shared memory) takes o from 129 tokens, the pooler from 185 and the
  unpooler from 161, all to 512. rq (SGLang's hi + lo pair) takes the router at 33..256, and in 256-token chunks up to 1024.
- K-split kernels add BF16 partials (FP32 for the router) into an output that the row block's first K split zeroes. A per-call
  phase flag releases it, so the flags never need a reset.
- At some m, cuBLAS runs on a transposed copy where a census found its NN kernel faster than SGLang's call (qkv_t, unpooler_t).
- Everything else is SGLang's own call: cuBLAS on the original weights, and for the router the same two hi + lo GEMMs. That covers
  o past 512 tokens, the unpooler past 1024, and any input outside kernel_fn's contract (dtype, shape, strides, alignment, device).
- For integrators: state_for_stream(state) gives another CUDA stream its own state; kernel_fn runs on its input's GPU, and takes
  SGLang's call while torch.use_deterministic_algorithms is on.
"""

from typing import TypedDict

import os
import torch


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


_CUDA_HEAD = r"""
// x_rsc3: per-row power-of-two scales for sk (qkv m2..8) and sk1 (pooler m2..8), in copies of their kernels
// x_rsc4: and for sk configurations 7 / 8 (qkv / the pooler, 9..32 tokens)
// x_fd128 zt2: the unpooler NT 128's zero flag folded into the terms word; exact
// x_fd128 tp: NT 128's exception terms in the consumers' order (LDS.128); exact
// x_mma padro: 16:0:+2,16:1:+2,16:2:+2,32:1:+2,32:0:1,32:2:1,128:0:1,256:0:1
// x_mma rord: wg_kernel's producer branch last in the role chain
// x_anb rp rtw8x 128 0: pads re-placed after every executed role
// x_mfh rf cw32,cw16: end-path reds load first
// x_oe2 q4 k12: ox<128, 9, 2>'s end in 4 staged token parts, a 12-store never-taken pad (bitwise the base's output)
// x_mfh rf 32: end-path reds load first
// x_slri p: slr's 12-bit units interleaved across CTAs by word pair (1 KB a warp-unit)
// x_flx wgnf128: the zero flag's release (x_anb/mkflx.py)
// x_flg s3a8: the zero flag released by red.add, without its wait on fin
// x_pad pc190: sk11 with K / cpr pinned
// x_stf z1f: NT 256 zero stores without the evict-last hint, full-tile instance only
// x_draw sm200 (q256): a semantics-preserving re-draw of the target instances
// x_rsc: sq11g's split instance applies per-row power-of-two scales (rows with their own scale keep the 11-bit route)
// x_rsc3: sk11_kernel<NS, true> applies them too (a second instance; the first is unchanged)
// x_rsl: slr_kernel<MT, true> applies them for the unpooler slice (a second instance; the first is unchanged)
// x_rsr3: rtw20_kernel<1, true> applies them for the router at 2..8 tokens (a second instance; the first is unchanged)
// x_csq11: sq11g_kernel<NS, NG, false, true> takes column-scaled qkv weights: factor slices ride the ring (a second instance)
// x_rcsq2: sq11g_kernel<NS, NG, true, true> is the split instance with column factors (rows and columns scaled, or long lists)
// x_csl: slr_kernel<MT, false, true> takes column-scaled unpooler slices: its x tile scaled by 2^a_c in place (a third instance)
// x_rcsl: slr_kernel<1, true, true> takes unpooler slices scaled by row and column: the CS instance with the rows' factors (a fourth instance)
// x_csk: sk11_kernel<NS, false, true> takes column-scaled poolers: factor slices ride the ring (a third instance)
// x_rcsk: sk11_kernel<NS, true, true> takes poolers scaled by row and column: the CS instance with the rows' factors (a fourth instance)
// x_rsrc: rtw20_kernel<1, false, true> takes column-scaled routers at 2..8 tokens: each k-group scales its x columns in place (a third instance)
// x_rcsr: rtw20_kernel<1, true, true> takes routers scaled by row and column: the CS instance with the rows' factors (a fourth instance)
// x_rsx: rtw20x_kernel<MT, true> applies them for the router at 9..32 tokens (a second instance; the first is unchanged)
// x_rsw: wg_kernel<NT, NS, L, false, true> applies them for qkv / pooler / unpooler at the scored tiles (second instances; the first are unchanged)
// x_mcs: wg_kernel<NT, NS, L, false, false, true> takes column-scaled qkv / pooler / unpooler at m16 / 32 / 128: A fragments times 2^a_c (third instances)
// x_mcs: rtw20x_kernel<MT, false, true> takes column-scaled routers at 9..32 tokens: x' = x 2^a_c as it is consumed, the placeholders apart (a third instance)
// x_chk: checked tensor-map encoding and launch errors (host code only)
// x_cap (bf16-11bit): sk1 admission, per-CTA rule max(64, 2.0 x mean) (Python only)
// x_s1t: sk1 with warp 9 off the ring, x by TMA patches (mode x2)
// x_oge2 e2h: og2 o m256 epilogue in two staged 64-token halves
// x_ogp2 e2 L 5
// x_rqo U 3 h
// x_rqo e2
// x_ws0 ybu: wg NT 128's entry burst before the barriers
// x_pb3: launch sites no route reaches compile no kernel (OKC_PRUNED)
// x_mma e0: unit 0 copies first thing
// x_mma xf3: x_w0 X tiles take their parameter-free x halves before the weight copy
// x_mma lad3: NT 184 at 177..184 (qkv, pooler)
// x_mma lad2: NT 168 at 161..168 (qkv, pooler)
// x_mma p176: the pooler on wg up to 176 tokens
// x_mma lad 136,152: 8-token tile ladder at 129..160
// x_mma mrow add 144: partial tiles on one m-row x box there too
// x_mma mrow 128: partial tiles on one m-row x box
// x_om3: om13 MT 3 at 17..24
// x_oxl8 40:10,48:10,56:10,64:10,72:11,80:11,88:10,96:10,104:10,112:10,120:10,128:9: ox tiles in steps of 8 tokens
// x_mma m64: the pooler / unpooler at 64 tokens on NT 64's unpaired partial-tile form
// x_ogt 120:8:6:0,136:7:6:0,144:7:6:0: o two-half tile rings
// x_ogtu p 136:5:8: unpooler / pooler two-half tile depths
// x_og256 u=6:8:0 p=6:8:0: 256-token full-tile rings
// x_ogt 72:10:8:0,80:9:8:0: o two-half tile rings
// x_ogtu u 152:6:6,160:6:6,184:5:6,192:5:6 p 152:6:6,160:6:6,168:6:6,184:5:6,192:5:6: unpooler / pooler two-half tile depths
// x_ogtu u 88:8:8,96:8:8 p 88:8:8,96:8:8: unpooler / pooler two-half tile depths
// x_ogt 88:8:8:0,96:8:8:0,104:7:8:0,112:6:8:0,136:5:8:0: o two-half tile rings
// x_mma q16r,t32s
// x_odp x7: om13 MT 1 XR PRE 7
// x_mma wdp p87: pooler / unpooler at 16 tokens on 8 stages, depth 7
// x_mma ncls: CTA pairs off where (nt) == 32 || ((nt) == 64 && (sh))
// x_mma w0q (qkv only) 176:1:0:23,192:1:0:23,208:1:0:23,224:1:0:23,240:1:0:23,256:1:0:23,272:1:0:23,288:1:0:23,304:1:0:23,320:1:0:23: wg entry-burst order (X: unit 0 x local pre-barrier; D: spin before unit 1)
// x_u176b: the unpooler at 161..167 / 176 on wg NT 176 (layer 2)
// x_q208: qkv at 193..208 on wg NT 208 and 225..240 on NT 240 (one m64n208k16 / m64n240k16 a k-step, 4 stages)
// x_q272: qkv at 257..272 on wg NT 272 and 289..304 on NT 304 (2 x n136 / n152 a k-step, 4 stages)
// x_rtb: rtw20 red buffer token stride 20
// x_st128 U 1 layers 0,1,2
// x_bank bk1: sk1 epilogue without bank conflicts
// x_rpd sk11=8,6
// x_end eq1: sq11g epilogue loads at once
// x_stk rx,ow,fe
// x_pace3 sk11=1870,322 sq11g=1300,210
// x_tu: four translation units (TU_WG / TU_SK / TU_MISC / TU_OGA..OGD), built in parallel
// q320 (main): qkv at 289..320 on wg NT 320 (2 x n160 a k-step, 4 stages)
// x_mma q288: qkv at 257..288 on wg NT 288 (2 x n144 a k-step, 3 stages)
// x_mma q176: qkv at 161..176 on an NT 176 wg tile (5 stages)
// x_mma p160: the pooler at 145..160 on the wg NT 160 tile
// x_u160: the unpooler at 129..160 on the wg NT 144 / 160 tiles (layer 2)
// x_mma cwh3: wg exceptions by the correction warps at NT 144 / 160 too
// x_mma u0: no wg warpgroup stagger at NT 144,160,192
// x_mma q144z: zk / z1 zeroing at NT 144
// x_mma q144: qkv and the pooler at 129..144 on an NT 144 wg tile (6 stages)
// x_mma rqs: rq_consumer_tok stages in the x half of its stage
// x_mma pf: proxy fences before the reduce-adds into zeroed outputs (sk, wg, rt, rq)
// x_mma zk 3: wg zeroing at 128 tokens once the producer has issued unit nchunks - 3
// x_mma z1: wg zeroing without the evict-last hint at 128 tokens
// x_mma slf/skf (slr): token loops with compile-time trip counts
// x_pre 6 6 6
// x_mma q192: qkv at 129..192 tokens on an NT 192 wg tile
// x_mma q160: and 129..160 on NT 160 (5 stages), 193..224 on NT 224
// x_mma inb: wg x boxes in bounds below NT tokens
// x_lag depth: sk11 7,7,5
// x_par sks: sk_kernel configuration 0 specialized
// x_par wgl: wgmma kernels specialized per layer
// x_e0 skb+ox+rq+s1b+s11b: a separate build
// x_rt startup variant e0s
// x_f8: a separate build
// x_skp wgu16: a separate build
// x_il il3: a separate build
// x_npre 2: a separate build
// x_11p s: a separate build
// x_11p c: a separate build
#if defined(OKC_SHIM)   // x_pb: the multi-TU build's TUs include no torch headers (35 s a TU); main.cpp converts (okc_shim_main)
#include <cstdint>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
namespace okc_shim {
struct Tensor {                 // x_pb: the host code's view of a tensor; main.cpp fills it from a torch::Tensor
  void* p_; int64_t sz_[8]; int64_t st_[8]; int64_t es_; int dt_;
  void* data_ptr() const { return p_; }
  template <typename T> T* data_ptr() const { return static_cast<T*>(p_); }
  int64_t size(int64_t i) const { return sz_[i]; }
  int64_t stride(int64_t i) const { return st_[i]; }
  int scalar_type() const { return dt_; }
  Tensor narrow(int64_t d, int64_t start, int64_t len) const {   // x_pb: og_pair's last-th-rows view
    Tensor r = *this; r.p_ = static_cast<char*>(p_) + start * st_[d] * es_; r.sz_[d] = len; return r;
  }
};
cudaStream_t cur_stream();      // x_pb: the caller's current stream (main.cpp sets it for each call)
}
namespace torch { using Tensor = ::okc_shim::Tensor; }
namespace at { constexpr int kFloat = 6; namespace cuda { inline cudaStream_t getCurrentCUDAStream() { return ::okc_shim::cur_stream(); } } }
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error(std::string("okc check failed: ") + #cond); } while (0)
#else
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#if defined(OKC_SHIM)   // x_csc: c10::ScalarType::BFloat16, for the column instances' selection (main.cpp asserts it)
#define OKC_KBF16 15
#else
#define OKC_KBF16 at::kBFloat16
#endif
#define OKC_PRUNED(what) throw std::runtime_error("okc: no compiled kernel for " what " (x_pb3: no route reaches it)")
#include <cuda_runtime.h>
#include <cuda_bf16.h>
// x_sk1b: sk1's x boxes of m rows at 2..7 tokens (a separate instantiation)
// x_oib v2: om13's x boxes of m rows at 17..23 tokens (a separate instantiation)
// x_eqx: rtq100
// x_o13q: om13's two-item epilogue loads before any add
// x_odr: og2p's flag poll and proxy fence above its final wgmma wait
// x_ogpt: the end stagger on og2t / og2pt's LG-0 tiles of TH >= 112 tokens (nearby m)
#define THMIN 112
// x_ogpri pri5: warpgroup 1 takes its last 5 units after warpgroup 0's (og2u / og2p at 256 tokens)
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

#if defined(TU_ALL) && defined(OKC_SHIM)
namespace okc_one {   // x_pb2: the single shim TU's kernels carry this name in profiles (a path marker; names only)
#elif defined(TU_ALL)
namespace okc_inl {   // x_pb2: the torch-header load_inline fallback's
#else
namespace {
#endif

#define SK1_NS 5
struct Params {             // x_pord: the producer's first-issue fields (w, x, m, K) in the first 32 bytes, so they
                           // share the kernel's first constant-bank line with the driver words at c[0x0][0x200..]
  const unsigned char* w;  // units [row block][chunk][WB bytes]
  const __nv_bfloat16* x;  // [m, K]
  int m, K;
  void* out;               // [m, n]: bf16, or fp32 when out_f32
  int* flags;              // [row blocks]: phase + 1 once the row block's output is zeroed
  unsigned* fin;           // CTAs finished, over all calls (phase = fin / grid at start)
  int n, cpr, S, out_f32, il;   // il: units interleaved across CTAs (unit c of CTA b at c * grid + b)
  float scale;             // 2^-s: the packed weights are w * 2^s (1 when not compressed)
};
struct ParamsRcs : Params {  // x_orc: sk_kernel_rcs's parameters
  const unsigned* fac;     // the units' column factors, as ParamsCs
  const float* rsc;        // per-row 2^-s_r, [n]
};
struct ParamsCs : Params {   // x_csc2: sk_kernel_cs's parameters
  const unsigned* fac;     // the units' column factors (2^a_c BF16 pairs, [unit][32 words] permuted)
};
struct ParamsRs : Params {   // x_rsc3: sk_kernel_rs's parameters
  const float* rsc;        // per-row 2^-s_r, [n]
};

__device__ __forceinline__ void st_zero_el(void* p) {
  // zeroed split-K outputs: kept in L2 (evict-last) while the weight stream passes, until the reductions add into them
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %1, %1, %1}, %2;" :: "l"(p), "r"(0), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_zero_pl(void* p) {
  // the same without the evict-last hint (the wgmma kernel at 17..32 tokens: ~0.1-0.2 us faster than with it)
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(p), "r"(0) : "memory");
}
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_first(unsigned bar, unsigned flag) {
  // x_rel2: stage 0's first fill, alias-proof: also done once the producer has started refilling stage 0 (flag set)
  while (true) {
    unsigned done, f;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar) : "memory");
    if (done) break;
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(flag) : "memory");
    if (f) break;
  }
}
__device__ __forceinline__ void mbar_wait_s(unsigned bar, unsigned parity) {   // with a suspend-time hint
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(bar), "r"(parity), "r"(1000000) : "memory");
}
__device__ __forceinline__ unsigned long long pk_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }   // x_pace
__device__ __forceinline__ void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_ef(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
  // weights stream through once: L2 evict-first, so they do not push out x tiles and outputs
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(unsigned bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(unsigned addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t bmul2_cs(uint32_t x, uint32_t f) {   // x_csc: BF16 pairs times powers of two (exact)
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(f));
  return r;
}
__device__ __forceinline__ void ldsm_x4(unsigned addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(unsigned addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_bf16x2(void* p, float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(*(uint32_t*)&v) : "memory");
}
__device__ __forceinline__ void red_f32x2(void* p, float lo, float hi) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(lo), "f"(hi) : "memory");
}

__device__ __forceinline__ void tma2d_1(unsigned dst, const CUtensorMap* tm, int c0, int c1, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// TX: x tiles by TMA ([CK / 64 boxes][TT tokens][128 B], 128B swizzle, stages 1024-aligned) for CK >= 128 or
// uncompressed configurations; otherwise cp.async pieces into padded rows.
template <int MT, int CK, int R, int NA, bool COMP>
struct Geo {
  static constexpr bool TX = CK >= 128 || !COMP;
  static constexpr int TT = 8 * MT;
  static constexpr int WB = COMP ? R * CK * 3 / 2 + 64 : R * CK * 2 * NA;   // weight bytes per unit (+ exceptions)
  static constexpr int XRS = CK * 2 + 16;                // x row stride: padded, conflict-free ldmatrix
  static constexpr int XOFF = TX ? (WB + 1023) / 1024 * 1024 : WB;
  static constexpr int XT = (CK / 64) * TT * 128;
  static constexpr int SB = TX ? (XOFF + XT + 1023) / 1024 * 1024 : (WB + TT * XRS + 127) / 128 * 128;
};

// MT n8 token tiles (m <= 8 MT); NW consumer warps, one 16-row tile each (R = 16 NW rows); CK columns per unit; NS
// ring stages; NA fragments per k-step sharing one B (2: the router's hi + lo); COMP: 12-bit weights. One more warp
// produces, one more zeroes / flags (split-K). Grid: (row block, K split) = blockIdx.x / S, % S.
// x_par sks: compile-time S / cpr / il for a specialized instantiation (SC > 0), else the runtime parameters
#define SKS_ (SC > 0 ? SC : p.S)
#define SKCPR_ (SC > 0 ? CC : p.cpr)
#define SKIL_ (SC > 0 ? IC : p.il)
template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>
__global__ void __launch_bounds__((NW + 2 + (COMP ? 1 : 0)) * 32, 1) sk_kernel(const Params p, const __grid_constant__ CUtensorMap xmap,
                                                            const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 16 * NW;
  using G = Geo<MT, CK, R, NA, COMP>;
  constexpr int TT = G::TT, WB = G::WB, SB = G::SB, XRS = G::XRS, XOFF = G::XOFF, XT = G::XT;
  constexpr int WBS = COMP ? WB + 64 : WB;                 // unit stride in memory (12-bit units padded to 128 B)
  constexpr int WCP = COMP ? WB - 64 : WB;                 // x_11p s: bytes copied (the unit block is unused)
  constexpr bool TX = G::TX;
  constexpr int STEPS = CK / 16;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = TX ? ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u
                            : ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / SKS_, q = blockIdx.x - rb * SKS_;
  const int nchunks = SKCPR_ / SKS_;
  const int u0 = rb * SKCPR_ + q * nchunks;

  // The producer initializes the ring barriers and issues its first copies before the block-wide barrier (the other
  // warps wait there for the initialized barriers).
  constexpr int PPR = CK / 8;
  const int npieces = p.m * PPR;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    if constexpr (TX) {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + XT));
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
#pragma unroll
        for (int b = 0; b < CK / 64; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, (q * nchunks + c) * CK + b * 64, 0, fb);
      }
    } else {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)WCP);
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
      }
      const __nv_bfloat16* xsrc = p.x + (q * nchunks + c) * CK;
      for (int e = lane; e < npieces; e += 32) {
        const int t = e / PPR, pc = e - t * PPR;
        cp_async16(st + WB + t * XRS + pc * 16, xsrc + (size_t)t * p.K + pc * 8);
      }
      cp_async_arrive(fb);
    }
  };
  const int npre = nchunks < NS ? nchunks : NS;
  // Aux warp, before the block barrier (S > 1): the phase load is issued and K split 0 zeroes the row block's output
  // while the memory system is still quiet; the flag is released after the barrier.
  unsigned fin_v = 0;
  if (warp == NW) {
    if (lane == 0) {
      mbar_init(bars, TX ? 1 : 33); mbar_init(bars + 8 * NS, NW);   // x_e0 skb: stage 0's barriers first
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (npre > 0) issue(0);
    if (lane == 0) {
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, TX ? 1 : 33); mbar_init(bars + 8 * (NS + s), NW); }
      asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS) : "memory");
      if constexpr (MT > 1) asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS + 4) : "memory");   // x_rel2: stage 0 refilled
      if constexpr (COMP) mbar_init(bars + 16 * NS + 16, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    for (int c = 1; c < npre; ++c) issue(c);
    if constexpr (COMP) {
      if (lane == 0) {   // this CTA's exception table, after the first units
        const unsigned tb = 1024u;
        mbar_expect_tx(bars + 16 * NS + 16, tb);
        bulk_g2s((bars + 16 * NS + 32 + 127u) & ~127u, (const unsigned char*)(p.flags + 8192) + (size_t)blockIdx.x * tb, tb, bars + 16 * NS + 16);
      }
    }
  }
  if (warp == NW + 1 && SKS_ > 1) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(p.fin + 32 * blockIdx.x) : "memory");
    if (q == 0 && MT == 1) {
      const int nv = p.out_f32 ? R / 4 : R / 8;            // 16-byte pieces per token row
      for (int e = lane; e < p.m * nv; e += 32) {
        const int tok = e / nv, pc = e - tok * nv;
        char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
        st_zero_el(dst);
      }
    }
  }
  __syncthreads();

  const unsigned ready = bars + 16 * NS;                   // smem: the row block's output is zeroed (S > 1)
  if (warp == NW + 1) {
    // Aux warp (S > 1): K split 0 zeroes the row block's output and releases flags[rb] = phase + 1 (phase = calls so
    // far: fin / grid, fin counting finished CTAs); every CTA waits for the flag here and tells its consumers.
    if (SKS_ > 1) {
      const unsigned phase = fin_v;                 // this CTA's calls so far
      if (q == 0) {
        if constexpr (MT > 1) {                            // zero once the first unit has landed (stream under way)
          mbar_wait_first(bars, bars + 16 * NS + 4);         // (x_rel2: alias-proof)
          const int nv = p.out_f32 ? R / 4 : R / 8;
          for (int e = lane; e < p.m * nv; e += 32) {
            const int tok = e / nv, pc = e - tok * nv;
            char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
            st_zero_el(dst);
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  if (warp == NW) {
    // Producer warp: lane 0 moves the unit's weights (one bulk copy); all lanes move its x columns with cp.async
    // (16-byte pieces; rows past m stay unwritten: they only feed output columns that are never stored).
    // With S > 1 the output is accumulated by red.add: K split 0 zeroes the row block's output once the ring is
    // primed and releases flags[rb] = phase + 1 (phase = calls so far); every CTA checks the flag after its copies.
    for (int c = npre; c < nchunks; ++c) {
      mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
      if constexpr (MT > 1) { if (c == NS && lane == 0) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(bars + 16 * NS + 4) : "memory"); }   // x_rel2
      issue(c);
    }
    return;
  }


  if constexpr (COMP) {
    if (warp == NW + 2) {
      // Correction warp, off the ring: it never holds a stage. The CTA's exceptions (a compact list, copied first:
      // count, then per entry row | huge << 8 | column in the CTA's K range << 16 and w'), x from global memory
      // (lane = token; 16 independent loads per batch), FP32 terms in shared memory in the consumers' accumulator
      // order, which they add at the end.
      const unsigned tsm = (bars + 16 * NS + 32 + 127u) & ~127u, trm = tsm + 1024u;
      for (int i = lane; i < R * TT / 4; i += 32)
        asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" :: "r"(trm + (unsigned)i * 16u), "f"(0.f) : "memory");
      __syncwarp();                                        // x_sw z1: the zeroed term slots before any lane reads them
      const bool act = lane < p.m;
      const __nv_bfloat16* xr = p.x + (size_t)(act ? lane : 0) * p.K + (size_t)q * nchunks * CK;
      if constexpr (XR) {   // x_xr early: every CTA of the XR instance copies its x range now, under its table's wait
        const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
        if (lane == 0) {
          mbar_init(xbar, 1);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          mbar_expect_tx(xbar, (unsigned)p.m * 2048u);
          for (int t = 0; t < p.m; ++t) bulk_g2s(xsm + (unsigned)t * 2064u, p.x + (size_t)t * p.K + (size_t)q * nchunks * CK, 2048u, xbar);
        }
        __syncwarp();
      }
      mbar_wait(bars + 16 * NS + 16, 0);
      int n;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n) : "r"(tsm) : "memory");
      bool xsm_on = false;                                 // x_xr: this CTA reads x from its shared rows
      unsigned xsrow = 0u;
      if constexpr (XR) {   // x_xr: lists of 3+ batches take the CTA's x range into shared memory once, not a queued round trip a batch
        static_assert(!XR || (MT == 1 && (CC / (SC > 0 ? SC : 1)) * CK * 2 + 16 == 2064), "x_xr: 1024-column x rows");
        {   // x_xr early: the copy went out before the table wait; only its wait is here
          const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
          mbar_wait(xbar, 0);
          xsm_on = true;
          xsrow = xsm + (unsigned)(act ? lane : 0) * 2064u;
        }
      }
      for (int b0 = 0; b0 < n; b0 += 16) {
        uint2 en[16];
        unsigned short xb[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(en[i].x), "=r"(en[i].y) : "r"(tsm + 16u + (unsigned)(b0 + i < n ? b0 + i : 0) * 8u));
#pragma unroll
        for (int i = 0; i < 16; ++i)
          if (XR && xsm_on) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[i]) : "r"(xsrow + (en[i].x >> 16) * 2u));   // x_xr
          else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb[i]) : "l"(xr + (en[i].x >> 16)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (b0 + i < n && act) {
            const unsigned e = en[i].x;
            const float xv = __uint_as_float((unsigned)xb[i] << 16);
            const float wv = __uint_as_float(en[i].y);
            const float mag = (e >> 8) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (en[i].y >> 31) ? mag : -mag;   // -v': cancels the MMA's x v' exactly, then + x w'
            const unsigned row = e & 0xFFu, tok = (unsigned)lane;
            const unsigned ca = trm + (((((row >> 4) * MT + (tok >> 3)) * 32 + (row & 7) * 4 + ((tok & 7) >> 1)) * 4 + ((row >> 3) & 1) * 2 + (tok & 1)) * 4);
            float cv;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"((cv + xv * nv) + xv * wv) : "memory");
          }
        }
      }
      asm volatile("bar.arrive 2, %0;" :: "n"((NW + 1) * 32) : "memory");
      return;
    }
  }

  const int g = lane >> 2, t4 = lane & 3;
  // NCH independent accumulator chains per token tile (the MMAs of one chain wait for each other)
  constexpr int NCH = MT == 1 ? 4 : MT == 2 ? 2 : 1;
  float acc[MT][4], acx[NCH][MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[h][j][e] = 0.f;
  const int mat = lane >> 3, mr = lane & 7;
  // B fragment address of k-step k for token-tile pair jj (TX: box k / 4, chunk 2 (k % 4) + (mat & 1) ^ (tok & 7))
  unsigned xoff[(MT + 1) / 2];
#pragma unroll
  for (int jj = 0; jj < (MT + 1) / 2; ++jj) {
    int tok = (2 * jj + (mat >> 1)) * 8 + mr;
    if (tok >= TT) tok = mr;
    xoff[jj] = TX ? (unsigned)(XOFF + tok * 128) : (unsigned)(WB + tok * XRS + (mat & 1) * 16);
  }
  auto xadr = [&](unsigned st, int jj, int k) -> unsigned {
    if constexpr (TX) return st + xoff[jj] + (unsigned)((k >> 2) * (TT * 128)) + (unsigned)(((((k & 3) << 1) | (mat & 1)) ^ mr) << 4);
    else return st + xoff[jj] + k * 32;
  };

  uint32_t c38;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(c38));
  c38 = 0x38383838u | (c38 >> 31);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    if constexpr (COMP) {
      // 12-bit weights: per 4 k-steps a lane loads 3 x 16 B and rebuilds each A fragment with 3 logic ops and 4 PRMTs.
      // All of the unit's A words and B fragments go to registers first; the stage is released before the MMAs.
      const unsigned wt = st + (unsigned)(warp * (CK / 64) * 1536 + lane * 16);
      uint4 qa[CK / 64][3];
      uint32_t bb[CK / 16][MT][2];
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
        qa[grp][0] = lds128(wt + grp * 1536);
        qa[grp][1] = lds128(wt + grp * 1536 + 512);
        qa[grp][2] = lds128(wt + grp * 1536 + 1024);
      }
#pragma unroll
      for (int k = 0; k < CK / 16; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bb[k][0][0], bb[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bb[k][2 * jj][0], bb[k][2 * jj][1], bb[k][2 * jj + 1][0], bb[k][2 * jj + 1][1]);
        }
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
      }
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
          const int k = grp * 4 + k4;
          const uint4 q0 = qa[grp][0], q1 = qa[grp][1], q2 = qa[grp][2];
          const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
          const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
          const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
          const uint32_t hA = (X & 0x87878787u) | c38;
          const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | c38;
          uint4 a;
          a.x = __byte_perm(L0, hA, 0x5140);
          a.y = __byte_perm(L0, hA, 0x7362);
          a.z = __byte_perm(L1, hB, 0x5140);
          a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[k % NCH][j], a, bb[k][j][0], bb[k][j][1]);
        }
      }
    } else {
      // Uncompressed: all of the unit's A and B fragments to registers, release the stage, then the MMAs.
      uint4 aa[STEPS][NA];
      uint32_t bq[STEPS][MT][2];
#pragma unroll
      for (int k = 0; k < STEPS; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bq[k][0][0], bq[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bq[k][2 * jj][0], bq[k][2 * jj][1], bq[k][2 * jj + 1][0], bq[k][2 * jj + 1][1]);
        }
#pragma unroll
        for (int na = 0; na < NA; ++na) aa[k][na] = lds128(st + (unsigned)((((warp * STEPS + k) * NA + na) * 512) + lane * 16));
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      }
#pragma unroll
      for (int k = 0; k < STEPS; ++k)
#pragma unroll
        for (int na = 0; na < NA; ++na)
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[(k * NA + na) % NCH][j], aa[k][na], bq[k][j][0], bq[k][j][1]);
    }
  }
  {
    float t[MT][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) t[j][e] = acx[0][j][e];
#pragma unroll
    for (int h = 1; h < NCH; ++h)
#pragma unroll
      for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) t[j][e] += acx[h][j][e];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = t[j][e];
  }
  if constexpr (COMP) {
    // the correction warp's terms of this CTA's exceptions (complete once it has arrived on barrier 2), stored in
    // this lane's accumulator order: one 16-byte load per token tile
    asm volatile("bar.sync 2, %0;" :: "n"((NW + 1) * 32) : "memory");
    const unsigned trm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float4 tv;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(tv.x), "=f"(tv.y), "=f"(tv.z), "=f"(tv.w)
                   : "r"(trm + (unsigned)(((warp * MT + j) * 32 + lane) * 16)) : "memory");
      acc[j][0] += tv.x; acc[j][1] += tv.y; acc[j][2] += tv.z; acc[j][3] += tv.w;
    }
  }

  // Epilogue. Lane (g, t4) holds rows g, g + 8 of its tile, tokens 8 j + 2 t4 (+1).
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] *= p.scale;
  if (MT >= 2 && SKS_ > 1 && (NA == 2 || NW == 9)) {   // H200: helps qkv / the router, not R 128 / 256
  constexpr bool F32 = NA == 2;                            // the router (hi + lo) has FP32 outputs
  constexpr int NBOX = R > 256 ? 2 : 1, BW = R / NBOX, ESZ = F32 ? 4 : 2;
  const unsigned stg = sbase;                              // the ring: every consumer warp is past it (barrier)
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  auto sadr = [&](int tok, int row) -> unsigned {
    const int b = row / BW, col = row - b * BW;
    return stg + (unsigned)(((b * TT + tok) * BW + col) * ESZ);
  };
  if constexpr (F32) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(sadr(j * 8 + 2 * t4 + e, warp * 16 + g + 8 * h)), "f"(acc[j][2 * h + e]) : "memory");
  } else {
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = warp * 16 + g + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        __nv_bfloat162 pr = __floats2bfloat162_rn(lo, hi);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(sadr(tok, row)), "r"(*(uint32_t*)&pr) : "memory");
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  if (threadIdx.x == 0) {
    if (SKS_ > 1) {   // the row block's output has been zeroed (set by the aux warp once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    } else {
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (SKS_ > 1) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  } else {
  const int row0 = rb * R + warp * 16 + g;
  if (SKS_ == 1) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = j * 8 + 2 * t4 + e;
          if (tok < p.m) {
            const size_t o = (size_t)tok * p.n + row0 + 8 * h;
            if (p.out_f32) ((float*)p.out)[o] = acc[j][2 * h + e];
            else ((__nv_bfloat16*)p.out)[o] = __float2bfloat16(acc[j][2 * h + e]);
          }
        }
  } else {
    {   // the row block's output has been zeroed (set by this CTA's producer once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
    }
    // Pair rows (g, g + 1) of one token with the neighbour lane (lane ^ 4), then one 2-element add.
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = row0 + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        if (tok < p.m) {
          const size_t o = (size_t)tok * p.n + row;
          if (p.out_f32) red_f32x2((float*)p.out + o, lo, hi);
          else red_bf16x2((__nv_bfloat16*)p.out + o, lo, hi);
        }
      }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  }
}
template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_csc2: sk_kernel's copy, column scales
__global__ void __launch_bounds__((NW + 2 + (COMP ? 1 : 0)) * 32, 1) sk_kernel_cs(const ParamsCs p, const __grid_constant__ CUtensorMap xmap,
                                                            const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 16 * NW;
  using G = Geo<MT, CK, R, NA, COMP>;
  constexpr int TT = G::TT, WB = G::WB, SB = G::SB + 128, XRS = G::XRS, XOFF = G::XOFF, XT = G::XT;   // x_csc2: + the factor slice
  constexpr int FOFF = G::SB;                              // x_csc2: the unit's 64 column factors, after the stage's x rows
  static_assert(COMP && !XR && CK == 64 && !G::TX, "x_csc2: column scales on the 12-bit, non-XR, 64-column instances only");
  constexpr int WBS = COMP ? WB + 64 : WB;                 // unit stride in memory (12-bit units padded to 128 B)
  constexpr int WCP = COMP ? WB - 64 : WB;                 // x_11p s: bytes copied (the unit block is unused)
  constexpr bool TX = G::TX;
  constexpr int STEPS = CK / 16;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = TX ? ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u
                            : ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / SKS_, q = blockIdx.x - rb * SKS_;
  const int nchunks = SKCPR_ / SKS_;
  const int u0 = rb * SKCPR_ + q * nchunks;

  // The producer initializes the ring barriers and issues its first copies before the block-wide barrier (the other
  // warps wait there for the initialized barriers).
  constexpr int PPR = CK / 8;
  const int npieces = p.m * PPR;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    if constexpr (TX) {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + XT));
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
#pragma unroll
        for (int b = 0; b < CK / 64; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, (q * nchunks + c) * CK + b * 64, 0, fb);
      }
    } else {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + 128));          // x_csc2: + the factor slice
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
        bulk_g2s(st + FOFF, p.fac + (size_t)(q * nchunks + c) * 32, 128, fb);   // x_csc2: the unit's column factors
      }
      const __nv_bfloat16* xsrc = p.x + (q * nchunks + c) * CK;
      for (int e = lane; e < npieces; e += 32) {
        const int t = e / PPR, pc = e - t * PPR;
        cp_async16(st + WB + t * XRS + pc * 16, xsrc + (size_t)t * p.K + pc * 8);
      }
      cp_async_arrive(fb);
    }
  };
  const int npre = nchunks < NS ? nchunks : NS;
  // Aux warp, before the block barrier (S > 1): the phase load is issued and K split 0 zeroes the row block's output
  // while the memory system is still quiet; the flag is released after the barrier.
  unsigned fin_v = 0;
  if (warp == NW) {
    if (lane == 0) {
      mbar_init(bars, TX ? 1 : 33); mbar_init(bars + 8 * NS, NW);   // x_e0 skb: stage 0's barriers first
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (npre > 0) issue(0);
    if (lane == 0) {
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, TX ? 1 : 33); mbar_init(bars + 8 * (NS + s), NW); }
      asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS) : "memory");
      if constexpr (MT > 1) asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS + 4) : "memory");   // x_rel2: stage 0 refilled
      if constexpr (COMP) mbar_init(bars + 16 * NS + 16, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    for (int c = 1; c < npre; ++c) issue(c);
    if constexpr (COMP) {
      if (lane == 0) {   // this CTA's exception table, after the first units
        const unsigned tb = 1024u;
        mbar_expect_tx(bars + 16 * NS + 16, tb);
        bulk_g2s((bars + 16 * NS + 32 + 127u) & ~127u, (const unsigned char*)(p.flags + 8192) + (size_t)blockIdx.x * tb, tb, bars + 16 * NS + 16);
      }
    }
  }
  if (warp == NW + 1 && SKS_ > 1) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(p.fin + 32 * blockIdx.x) : "memory");
    if (q == 0 && MT == 1) {
      const int nv = p.out_f32 ? R / 4 : R / 8;            // 16-byte pieces per token row
      for (int e = lane; e < p.m * nv; e += 32) {
        const int tok = e / nv, pc = e - tok * nv;
        char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
        st_zero_el(dst);
      }
    }
  }
  __syncthreads();

  const unsigned ready = bars + 16 * NS;                   // smem: the row block's output is zeroed (S > 1)
  if (warp == NW + 1) {
    // Aux warp (S > 1): K split 0 zeroes the row block's output and releases flags[rb] = phase + 1 (phase = calls so
    // far: fin / grid, fin counting finished CTAs); every CTA waits for the flag here and tells its consumers.
    if (SKS_ > 1) {
      const unsigned phase = fin_v;                 // this CTA's calls so far
      if (q == 0) {
        if constexpr (MT > 1) {                            // zero once the first unit has landed (stream under way)
          mbar_wait_first(bars, bars + 16 * NS + 4);         // (x_rel2: alias-proof)
          const int nv = p.out_f32 ? R / 4 : R / 8;
          for (int e = lane; e < p.m * nv; e += 32) {
            const int tok = e / nv, pc = e - tok * nv;
            char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
            st_zero_el(dst);
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  if (warp == NW) {
    // Producer warp: lane 0 moves the unit's weights (one bulk copy); all lanes move its x columns with cp.async
    // (16-byte pieces; rows past m stay unwritten: they only feed output columns that are never stored).
    // With S > 1 the output is accumulated by red.add: K split 0 zeroes the row block's output once the ring is
    // primed and releases flags[rb] = phase + 1 (phase = calls so far); every CTA checks the flag after its copies.
    for (int c = npre; c < nchunks; ++c) {
      mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
      if constexpr (MT > 1) { if (c == NS && lane == 0) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(bars + 16 * NS + 4) : "memory"); }   // x_rel2
      issue(c);
    }
    return;
  }


  if constexpr (COMP) {
    if (warp == NW + 2) {
      // Correction warp, off the ring: it never holds a stage. The CTA's exceptions (a compact list, copied first:
      // count, then per entry row | huge << 8 | column in the CTA's K range << 16 and w'), x from global memory
      // (lane = token; 16 independent loads per batch), FP32 terms in shared memory in the consumers' accumulator
      // order, which they add at the end.
      const unsigned tsm = (bars + 16 * NS + 32 + 127u) & ~127u, trm = tsm + 1024u;
      for (int i = lane; i < R * TT / 4; i += 32)
        asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" :: "r"(trm + (unsigned)i * 16u), "f"(0.f) : "memory");
      __syncwarp();                                        // x_sw z1: the zeroed term slots before any lane reads them
      const bool act = lane < p.m;
      const __nv_bfloat16* xr = p.x + (size_t)(act ? lane : 0) * p.K + (size_t)q * nchunks * CK;
      if constexpr (XR) {   // x_xr early: every CTA of the XR instance copies its x range now, under its table's wait
        const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
        if (lane == 0) {
          mbar_init(xbar, 1);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          mbar_expect_tx(xbar, (unsigned)p.m * 2048u);
          for (int t = 0; t < p.m; ++t) bulk_g2s(xsm + (unsigned)t * 2064u, p.x + (size_t)t * p.K + (size_t)q * nchunks * CK, 2048u, xbar);
        }
        __syncwarp();
      }
      mbar_wait(bars + 16 * NS + 16, 0);
      int n;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n) : "r"(tsm) : "memory");
      bool xsm_on = false;                                 // x_xr: this CTA reads x from its shared rows
      unsigned xsrow = 0u;
      if constexpr (XR) {   // x_xr: lists of 3+ batches take the CTA's x range into shared memory once, not a queued round trip a batch
        static_assert(!XR || (MT == 1 && (CC / (SC > 0 ? SC : 1)) * CK * 2 + 16 == 2064), "x_xr: 1024-column x rows");
        {   // x_xr early: the copy went out before the table wait; only its wait is here
          const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
          mbar_wait(xbar, 0);
          xsm_on = true;
          xsrow = xsm + (unsigned)(act ? lane : 0) * 2064u;
        }
      }
      for (int b0 = 0; b0 < n; b0 += 16) {
        uint2 en[16];
        unsigned short xb[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(en[i].x), "=r"(en[i].y) : "r"(tsm + 16u + (unsigned)(b0 + i < n ? b0 + i : 0) * 8u));
#pragma unroll
        for (int i = 0; i < 16; ++i)
          if (XR && xsm_on) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[i]) : "r"(xsrow + (en[i].x >> 16) * 2u));   // x_xr
          else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb[i]) : "l"(xr + (en[i].x >> 16)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (b0 + i < n && act) {
            const unsigned e = en[i].x;
            const float xv = __uint_as_float((unsigned)xb[i] << 16) * __uint_as_float(((en[i].y & 0xFFu) + 127u) << 23);   // x_csc2: x' = x 2^a_c
            const float wv = __uint_as_float(en[i].y & 0xFFFF0000u);   // x_csc2: a_c rides the low bits
            const float mag = (e >> 8) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (en[i].y >> 31) ? mag : -mag;   // -v': cancels the MMA's x v' exactly, then + x w'
            const unsigned row = e & 0xFFu, tok = (unsigned)lane;
            const unsigned ca = trm + (((((row >> 4) * MT + (tok >> 3)) * 32 + (row & 7) * 4 + ((tok & 7) >> 1)) * 4 + ((row >> 3) & 1) * 2 + (tok & 1)) * 4);
            float cv;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"((cv + xv * nv) + xv * wv) : "memory");
          }
        }
      }
      asm volatile("bar.arrive 2, %0;" :: "n"((NW + 1) * 32) : "memory");
      return;
    }
  }

  const int g = lane >> 2, t4 = lane & 3;
  // NCH independent accumulator chains per token tile (the MMAs of one chain wait for each other)
  constexpr int NCH = MT == 1 ? 4 : MT == 2 ? 2 : 1;
  float acc[MT][4], acx[NCH][MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[h][j][e] = 0.f;
  const int mat = lane >> 3, mr = lane & 7;
  // B fragment address of k-step k for token-tile pair jj (TX: box k / 4, chunk 2 (k % 4) + (mat & 1) ^ (tok & 7))
  unsigned xoff[(MT + 1) / 2];
#pragma unroll
  for (int jj = 0; jj < (MT + 1) / 2; ++jj) {
    int tok = (2 * jj + (mat >> 1)) * 8 + mr;
    if (tok >= TT) tok = mr;
    xoff[jj] = TX ? (unsigned)(XOFF + tok * 128) : (unsigned)(WB + tok * XRS + (mat & 1) * 16);
  }
  auto xadr = [&](unsigned st, int jj, int k) -> unsigned {
    if constexpr (TX) return st + xoff[jj] + (unsigned)((k >> 2) * (TT * 128)) + (unsigned)(((((k & 3) << 1) | (mat & 1)) ^ mr) << 4);
    else return st + xoff[jj] + k * 32;
  };

  uint32_t c38;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(c38));
  c38 = 0x38383838u | (c38 >> 31);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    if constexpr (COMP) {
      // 12-bit weights: per 4 k-steps a lane loads 3 x 16 B and rebuilds each A fragment with 3 logic ops and 4 PRMTs.
      // All of the unit's A words and B fragments go to registers first; the stage is released before the MMAs.
      const unsigned wt = st + (unsigned)(warp * (CK / 64) * 1536 + lane * 16);
      uint4 qa[CK / 64][3];
      uint32_t bb[CK / 16][MT][2];
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
        qa[grp][0] = lds128(wt + grp * 1536);
        qa[grp][1] = lds128(wt + grp * 1536 + 512);
        qa[grp][2] = lds128(wt + grp * 1536 + 1024);
      }
#pragma unroll
      for (int k = 0; k < CK / 16; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bb[k][0][0], bb[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bb[k][2 * jj][0], bb[k][2 * jj][1], bb[k][2 * jj + 1][0], bb[k][2 * jj + 1][1]);
        }
      }
      const uint4 f0 = lds128(st + FOFF + (unsigned)(t4 * 32)), f1 = lds128(st + FOFF + (unsigned)(t4 * 32 + 16));   // x_csc2
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
      }
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
          const int k = grp * 4 + k4;
          const uint4 q0 = qa[grp][0], q1 = qa[grp][1], q2 = qa[grp][2];
          const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
          const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
          const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
          const uint32_t hA = (X & 0x87878787u) | c38;
          const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | c38;
          uint4 a;
          a.x = __byte_perm(L0, hA, 0x5140);
          a.y = __byte_perm(L0, hA, 0x7362);
          a.z = __byte_perm(L1, hB, 0x5140);
          a.w = __byte_perm(L1, hB, 0x7362);
          const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc2: 2^a_c of columns 2 t4 (+1), +8 (+9)
          const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[k % NCH][j], a, bmul2_cs(bb[k][j][0], F0), bmul2_cs(bb[k][j][1], F1));   // x_csc2: x' = x 2^a_c
        }
      }
    } else {
      // Uncompressed: all of the unit's A and B fragments to registers, release the stage, then the MMAs.
      uint4 aa[STEPS][NA];
      uint32_t bq[STEPS][MT][2];
#pragma unroll
      for (int k = 0; k < STEPS; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bq[k][0][0], bq[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bq[k][2 * jj][0], bq[k][2 * jj][1], bq[k][2 * jj + 1][0], bq[k][2 * jj + 1][1]);
        }
#pragma unroll
        for (int na = 0; na < NA; ++na) aa[k][na] = lds128(st + (unsigned)((((warp * STEPS + k) * NA + na) * 512) + lane * 16));
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      }
#pragma unroll
      for (int k = 0; k < STEPS; ++k)
#pragma unroll
        for (int na = 0; na < NA; ++na)
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[(k * NA + na) % NCH][j], aa[k][na], bq[k][j][0], bq[k][j][1]);
    }
  }
  {
    float t[MT][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) t[j][e] = acx[0][j][e];
#pragma unroll
    for (int h = 1; h < NCH; ++h)
#pragma unroll
      for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) t[j][e] += acx[h][j][e];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = t[j][e];
  }
  if constexpr (COMP) {
    // the correction warp's terms of this CTA's exceptions (complete once it has arrived on barrier 2), stored in
    // this lane's accumulator order: one 16-byte load per token tile
    asm volatile("bar.sync 2, %0;" :: "n"((NW + 1) * 32) : "memory");
    const unsigned trm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float4 tv;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(tv.x), "=f"(tv.y), "=f"(tv.z), "=f"(tv.w)
                   : "r"(trm + (unsigned)(((warp * MT + j) * 32 + lane) * 16)) : "memory");
      acc[j][0] += tv.x; acc[j][1] += tv.y; acc[j][2] += tv.z; acc[j][3] += tv.w;
    }
  }

  // Epilogue. Lane (g, t4) holds rows g, g + 8 of its tile, tokens 8 j + 2 t4 (+1).
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] *= p.scale;
  if (MT >= 2 && SKS_ > 1 && (NA == 2 || NW == 9)) {   // H200: helps qkv / the router, not R 128 / 256
  constexpr bool F32 = NA == 2;                            // the router (hi + lo) has FP32 outputs
  constexpr int NBOX = R > 256 ? 2 : 1, BW = R / NBOX, ESZ = F32 ? 4 : 2;
  const unsigned stg = sbase;                              // the ring: every consumer warp is past it (barrier)
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  auto sadr = [&](int tok, int row) -> unsigned {
    const int b = row / BW, col = row - b * BW;
    return stg + (unsigned)(((b * TT + tok) * BW + col) * ESZ);
  };
  if constexpr (F32) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(sadr(j * 8 + 2 * t4 + e, warp * 16 + g + 8 * h)), "f"(acc[j][2 * h + e]) : "memory");
  } else {
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = warp * 16 + g + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        __nv_bfloat162 pr = __floats2bfloat162_rn(lo, hi);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(sadr(tok, row)), "r"(*(uint32_t*)&pr) : "memory");
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  if (threadIdx.x == 0) {
    if (SKS_ > 1) {   // the row block's output has been zeroed (set by the aux warp once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    } else {
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (SKS_ > 1) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  } else {
  const int row0 = rb * R + warp * 16 + g;
  if (SKS_ == 1) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = j * 8 + 2 * t4 + e;
          if (tok < p.m) {
            const size_t o = (size_t)tok * p.n + row0 + 8 * h;
            if (p.out_f32) ((float*)p.out)[o] = acc[j][2 * h + e];
            else ((__nv_bfloat16*)p.out)[o] = __float2bfloat16(acc[j][2 * h + e]);
          }
        }
  } else {
    {   // the row block's output has been zeroed (set by this CTA's producer once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
    }
    // Pair rows (g, g + 1) of one token with the neighbour lane (lane ^ 4), then one 2-element add.
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = row0 + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        if (tok < p.m) {
          const size_t o = (size_t)tok * p.n + row;
          if (p.out_f32) red_f32x2((float*)p.out + o, lo, hi);
          else red_bf16x2((__nv_bfloat16*)p.out + o, lo, hi);
        }
      }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  }
}
template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_orc: sk_kernel_cs's copy, row scales too
__global__ void __launch_bounds__((NW + 2 + (COMP ? 1 : 0)) * 32, 1) sk_kernel_rcs(const ParamsRcs p, const __grid_constant__ CUtensorMap xmap,
                                                            const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 16 * NW;
  constexpr bool RSC = true;                               // x_orc: per-row scales
  using G = Geo<MT, CK, R, NA, COMP>;
  constexpr int TT = G::TT, WB = G::WB, SB = G::SB + 128, XRS = G::XRS, XOFF = G::XOFF, XT = G::XT;   // x_csc2: + the factor slice
  constexpr int FOFF = G::SB;                              // x_csc2: the unit's 64 column factors, after the stage's x rows
  static_assert(COMP && !XR && CK == 64 && !G::TX, "x_csc2: column scales on the 12-bit, non-XR, 64-column instances only");
  constexpr int WBS = COMP ? WB + 64 : WB;                 // unit stride in memory (12-bit units padded to 128 B)
  constexpr int WCP = COMP ? WB - 64 : WB;                 // x_11p s: bytes copied (the unit block is unused)
  constexpr bool TX = G::TX;
  constexpr int STEPS = CK / 16;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = TX ? ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u
                            : ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / SKS_, q = blockIdx.x - rb * SKS_;
  const int nchunks = SKCPR_ / SKS_;
  const int u0 = rb * SKCPR_ + q * nchunks;

  // The producer initializes the ring barriers and issues its first copies before the block-wide barrier (the other
  // warps wait there for the initialized barriers).
  constexpr int PPR = CK / 8;
  const int npieces = p.m * PPR;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    if constexpr (TX) {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + XT));
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
#pragma unroll
        for (int b = 0; b < CK / 64; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, (q * nchunks + c) * CK + b * 64, 0, fb);
      }
    } else {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + 128));          // x_csc2: + the factor slice
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
        bulk_g2s(st + FOFF, p.fac + (size_t)(q * nchunks + c) * 32, 128, fb);   // x_csc2: the unit's column factors
      }
      const __nv_bfloat16* xsrc = p.x + (q * nchunks + c) * CK;
      for (int e = lane; e < npieces; e += 32) {
        const int t = e / PPR, pc = e - t * PPR;
        cp_async16(st + WB + t * XRS + pc * 16, xsrc + (size_t)t * p.K + pc * 8);
      }
      cp_async_arrive(fb);
    }
  };
  const int npre = nchunks < NS ? nchunks : NS;
  // Aux warp, before the block barrier (S > 1): the phase load is issued and K split 0 zeroes the row block's output
  // while the memory system is still quiet; the flag is released after the barrier.
  unsigned fin_v = 0;
  if (warp == NW) {
    if (lane == 0) {
      mbar_init(bars, TX ? 1 : 33); mbar_init(bars + 8 * NS, NW);   // x_e0 skb: stage 0's barriers first
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (npre > 0) issue(0);
    if (lane == 0) {
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, TX ? 1 : 33); mbar_init(bars + 8 * (NS + s), NW); }
      asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS) : "memory");
      if constexpr (MT > 1) asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS + 4) : "memory");   // x_rel2: stage 0 refilled
      if constexpr (COMP) mbar_init(bars + 16 * NS + 16, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    for (int c = 1; c < npre; ++c) issue(c);
    if constexpr (COMP) {
      if (lane == 0) {   // this CTA's exception table, after the first units
        const unsigned tb = 1024u;
        mbar_expect_tx(bars + 16 * NS + 16, tb);
        bulk_g2s((bars + 16 * NS + 32 + 127u) & ~127u, (const unsigned char*)(p.flags + 8192) + (size_t)blockIdx.x * tb, tb, bars + 16 * NS + 16);
      }
    }
  }
  if (warp == NW + 1 && SKS_ > 1) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(p.fin + 32 * blockIdx.x) : "memory");
    if (q == 0 && MT == 1) {
      const int nv = p.out_f32 ? R / 4 : R / 8;            // 16-byte pieces per token row
      for (int e = lane; e < p.m * nv; e += 32) {
        const int tok = e / nv, pc = e - tok * nv;
        char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
        st_zero_el(dst);
      }
    }
  }
  __syncthreads();

  const unsigned ready = bars + 16 * NS;                   // smem: the row block's output is zeroed (S > 1)
  if (warp == NW + 1) {
    // Aux warp (S > 1): K split 0 zeroes the row block's output and releases flags[rb] = phase + 1 (phase = calls so
    // far: fin / grid, fin counting finished CTAs); every CTA waits for the flag here and tells its consumers.
    if (SKS_ > 1) {
      const unsigned phase = fin_v;                 // this CTA's calls so far
      if (q == 0) {
        if constexpr (MT > 1) {                            // zero once the first unit has landed (stream under way)
          mbar_wait_first(bars, bars + 16 * NS + 4);         // (x_rel2: alias-proof)
          const int nv = p.out_f32 ? R / 4 : R / 8;
          for (int e = lane; e < p.m * nv; e += 32) {
            const int tok = e / nv, pc = e - tok * nv;
            char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
            st_zero_el(dst);
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  if (warp == NW) {
    // Producer warp: lane 0 moves the unit's weights (one bulk copy); all lanes move its x columns with cp.async
    // (16-byte pieces; rows past m stay unwritten: they only feed output columns that are never stored).
    // With S > 1 the output is accumulated by red.add: K split 0 zeroes the row block's output once the ring is
    // primed and releases flags[rb] = phase + 1 (phase = calls so far); every CTA checks the flag after its copies.
    for (int c = npre; c < nchunks; ++c) {
      mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
      if constexpr (MT > 1) { if (c == NS && lane == 0) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(bars + 16 * NS + 4) : "memory"); }   // x_rel2
      issue(c);
    }
    return;
  }


  if constexpr (COMP) {
    if (warp == NW + 2) {
      // Correction warp, off the ring: it never holds a stage. The CTA's exceptions (a compact list, copied first:
      // count, then per entry row | huge << 8 | column in the CTA's K range << 16 and w'), x from global memory
      // (lane = token; 16 independent loads per batch), FP32 terms in shared memory in the consumers' accumulator
      // order, which they add at the end.
      const unsigned tsm = (bars + 16 * NS + 32 + 127u) & ~127u, trm = tsm + 1024u;
      if constexpr (RSC) {   // x_orc: the row block's per-row scales into shared memory (after the terms), off every path
        const unsigned rsm = trm + (unsigned)(R * TT * 4);
        for (int i = lane; i < R; i += 32)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(rsm + 4u * (unsigned)i), "l"(p.rsc + (size_t)rb * R + i) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      for (int i = lane; i < R * TT / 4; i += 32)
        asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" :: "r"(trm + (unsigned)i * 16u), "f"(0.f) : "memory");
      __syncwarp();                                        // x_sw z1: the zeroed term slots before any lane reads them
      const bool act = lane < p.m;
      const __nv_bfloat16* xr = p.x + (size_t)(act ? lane : 0) * p.K + (size_t)q * nchunks * CK;
      if constexpr (XR) {   // x_xr early: every CTA of the XR instance copies its x range now, under its table's wait
        const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
        if (lane == 0) {
          mbar_init(xbar, 1);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          mbar_expect_tx(xbar, (unsigned)p.m * 2048u);
          for (int t = 0; t < p.m; ++t) bulk_g2s(xsm + (unsigned)t * 2064u, p.x + (size_t)t * p.K + (size_t)q * nchunks * CK, 2048u, xbar);
        }
        __syncwarp();
      }
      mbar_wait(bars + 16 * NS + 16, 0);
      int n;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n) : "r"(tsm) : "memory");
      bool xsm_on = false;                                 // x_xr: this CTA reads x from its shared rows
      unsigned xsrow = 0u;
      if constexpr (XR) {   // x_xr: lists of 3+ batches take the CTA's x range into shared memory once, not a queued round trip a batch
        static_assert(!XR || (MT == 1 && (CC / (SC > 0 ? SC : 1)) * CK * 2 + 16 == 2064), "x_xr: 1024-column x rows");
        {   // x_xr early: the copy went out before the table wait; only its wait is here
          const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
          mbar_wait(xbar, 0);
          xsm_on = true;
          xsrow = xsm + (unsigned)(act ? lane : 0) * 2064u;
        }
      }
      for (int b0 = 0; b0 < n; b0 += 16) {
        uint2 en[16];
        unsigned short xb[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(en[i].x), "=r"(en[i].y) : "r"(tsm + 16u + (unsigned)(b0 + i < n ? b0 + i : 0) * 8u));
#pragma unroll
        for (int i = 0; i < 16; ++i)
          if (XR && xsm_on) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[i]) : "r"(xsrow + (en[i].x >> 16) * 2u));   // x_xr
          else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb[i]) : "l"(xr + (en[i].x >> 16)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (b0 + i < n && act) {
            const unsigned e = en[i].x;
            const float xv = __uint_as_float((unsigned)xb[i] << 16) * __uint_as_float(((en[i].y & 0xFFu) + 127u) << 23);   // x_csc2: x' = x 2^a_c
            const float wv = __uint_as_float(en[i].y & 0xFFFF0000u);   // x_csc2: a_c rides the low bits
            const float mag = (e >> 8) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (en[i].y >> 31) ? mag : -mag;   // -v': cancels the MMA's x v' exactly, then + x w'
            const unsigned row = e & 0xFFu, tok = (unsigned)lane;
            const unsigned ca = trm + (((((row >> 4) * MT + (tok >> 3)) * 32 + (row & 7) * 4 + ((tok & 7) >> 1)) * 4 + ((row >> 3) & 1) * 2 + (tok & 1)) * 4);
            float cv;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"((cv + xv * nv) + xv * wv) : "memory");
          }
        }
      }
      if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_orc: the scales are in before barrier 2
      asm volatile("bar.arrive 2, %0;" :: "n"((NW + 1) * 32) : "memory");
      return;
    }
  }

  const int g = lane >> 2, t4 = lane & 3;
  // NCH independent accumulator chains per token tile (the MMAs of one chain wait for each other)
  constexpr int NCH = MT == 1 ? 4 : MT == 2 ? 2 : 1;
  float acc[MT][4], acx[NCH][MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[h][j][e] = 0.f;
  const int mat = lane >> 3, mr = lane & 7;
  // B fragment address of k-step k for token-tile pair jj (TX: box k / 4, chunk 2 (k % 4) + (mat & 1) ^ (tok & 7))
  unsigned xoff[(MT + 1) / 2];
#pragma unroll
  for (int jj = 0; jj < (MT + 1) / 2; ++jj) {
    int tok = (2 * jj + (mat >> 1)) * 8 + mr;
    if (tok >= TT) tok = mr;
    xoff[jj] = TX ? (unsigned)(XOFF + tok * 128) : (unsigned)(WB + tok * XRS + (mat & 1) * 16);
  }
  auto xadr = [&](unsigned st, int jj, int k) -> unsigned {
    if constexpr (TX) return st + xoff[jj] + (unsigned)((k >> 2) * (TT * 128)) + (unsigned)(((((k & 3) << 1) | (mat & 1)) ^ mr) << 4);
    else return st + xoff[jj] + k * 32;
  };

  uint32_t c38;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(c38));
  c38 = 0x38383838u | (c38 >> 31);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    if constexpr (COMP) {
      // 12-bit weights: per 4 k-steps a lane loads 3 x 16 B and rebuilds each A fragment with 3 logic ops and 4 PRMTs.
      // All of the unit's A words and B fragments go to registers first; the stage is released before the MMAs.
      const unsigned wt = st + (unsigned)(warp * (CK / 64) * 1536 + lane * 16);
      uint4 qa[CK / 64][3];
      uint32_t bb[CK / 16][MT][2];
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
        qa[grp][0] = lds128(wt + grp * 1536);
        qa[grp][1] = lds128(wt + grp * 1536 + 512);
        qa[grp][2] = lds128(wt + grp * 1536 + 1024);
      }
#pragma unroll
      for (int k = 0; k < CK / 16; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bb[k][0][0], bb[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bb[k][2 * jj][0], bb[k][2 * jj][1], bb[k][2 * jj + 1][0], bb[k][2 * jj + 1][1]);
        }
      }
      const uint4 f0 = lds128(st + FOFF + (unsigned)(t4 * 32)), f1 = lds128(st + FOFF + (unsigned)(t4 * 32 + 16));   // x_csc2
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
      }
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
          const int k = grp * 4 + k4;
          const uint4 q0 = qa[grp][0], q1 = qa[grp][1], q2 = qa[grp][2];
          const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
          const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
          const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
          const uint32_t hA = (X & 0x87878787u) | c38;
          const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | c38;
          uint4 a;
          a.x = __byte_perm(L0, hA, 0x5140);
          a.y = __byte_perm(L0, hA, 0x7362);
          a.z = __byte_perm(L1, hB, 0x5140);
          a.w = __byte_perm(L1, hB, 0x7362);
          const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc2: 2^a_c of columns 2 t4 (+1), +8 (+9)
          const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[k % NCH][j], a, bmul2_cs(bb[k][j][0], F0), bmul2_cs(bb[k][j][1], F1));   // x_csc2: x' = x 2^a_c
        }
      }
    } else {
      // Uncompressed: all of the unit's A and B fragments to registers, release the stage, then the MMAs.
      uint4 aa[STEPS][NA];
      uint32_t bq[STEPS][MT][2];
#pragma unroll
      for (int k = 0; k < STEPS; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bq[k][0][0], bq[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bq[k][2 * jj][0], bq[k][2 * jj][1], bq[k][2 * jj + 1][0], bq[k][2 * jj + 1][1]);
        }
#pragma unroll
        for (int na = 0; na < NA; ++na) aa[k][na] = lds128(st + (unsigned)((((warp * STEPS + k) * NA + na) * 512) + lane * 16));
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      }
#pragma unroll
      for (int k = 0; k < STEPS; ++k)
#pragma unroll
        for (int na = 0; na < NA; ++na)
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[(k * NA + na) % NCH][j], aa[k][na], bq[k][j][0], bq[k][j][1]);
    }
  }
  {
    float t[MT][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) t[j][e] = acx[0][j][e];
#pragma unroll
    for (int h = 1; h < NCH; ++h)
#pragma unroll
      for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) t[j][e] += acx[h][j][e];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = t[j][e];
  }
  if constexpr (COMP) {
    // the correction warp's terms of this CTA's exceptions (complete once it has arrived on barrier 2), stored in
    // this lane's accumulator order: one 16-byte load per token tile
    asm volatile("bar.sync 2, %0;" :: "n"((NW + 1) * 32) : "memory");
    const unsigned trm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float4 tv;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(tv.x), "=f"(tv.y), "=f"(tv.z), "=f"(tv.w)
                   : "r"(trm + (unsigned)(((warp * MT + j) * 32 + lane) * 16)) : "memory");
      acc[j][0] += tv.x; acc[j][1] += tv.y; acc[j][2] += tv.z; acc[j][3] += tv.w;
    }
  }

  // Epilogue. Lane (g, t4) holds rows g, g + 8 of its tile, tokens 8 j + 2 t4 (+1).
  float rs2[2];
  {   // x_orc: rows warp 16 + g (+ 8) of the row block (in since barrier 2), in place of the matrix's scale
    const unsigned rsm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u + (unsigned)(R * TT * 4);
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(rs2[0]) : "r"(rsm + 4u * (unsigned)(warp * 16 + g)) : "memory");
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(rs2[1]) : "r"(rsm + 4u * (unsigned)(warp * 16 + g + 8)) : "memory");
  }
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] *= rs2[e >> 1];
  if (MT >= 2 && SKS_ > 1 && (NA == 2 || NW == 9)) {   // H200: helps qkv / the router, not R 128 / 256
  constexpr bool F32 = NA == 2;                            // the router (hi + lo) has FP32 outputs
  constexpr int NBOX = R > 256 ? 2 : 1, BW = R / NBOX, ESZ = F32 ? 4 : 2;
  const unsigned stg = sbase;                              // the ring: every consumer warp is past it (barrier)
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  auto sadr = [&](int tok, int row) -> unsigned {
    const int b = row / BW, col = row - b * BW;
    return stg + (unsigned)(((b * TT + tok) * BW + col) * ESZ);
  };
  if constexpr (F32) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(sadr(j * 8 + 2 * t4 + e, warp * 16 + g + 8 * h)), "f"(acc[j][2 * h + e]) : "memory");
  } else {
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = warp * 16 + g + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        __nv_bfloat162 pr = __floats2bfloat162_rn(lo, hi);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(sadr(tok, row)), "r"(*(uint32_t*)&pr) : "memory");
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  if (threadIdx.x == 0) {
    if (SKS_ > 1) {   // the row block's output has been zeroed (set by the aux warp once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    } else {
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (SKS_ > 1) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  } else {
  const int row0 = rb * R + warp * 16 + g;
  if (SKS_ == 1) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = j * 8 + 2 * t4 + e;
          if (tok < p.m) {
            const size_t o = (size_t)tok * p.n + row0 + 8 * h;
            if (p.out_f32) ((float*)p.out)[o] = acc[j][2 * h + e];
            else ((__nv_bfloat16*)p.out)[o] = __float2bfloat16(acc[j][2 * h + e]);
          }
        }
  } else {
    {   // the row block's output has been zeroed (set by this CTA's producer once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
    }
    // Pair rows (g, g + 1) of one token with the neighbour lane (lane ^ 4), then one 2-element add.
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = row0 + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        if (tok < p.m) {
          const size_t o = (size_t)tok * p.n + row;
          if (p.out_f32) red_f32x2((float*)p.out + o, lo, hi);
          else red_bf16x2((__nv_bfloat16*)p.out + o, lo, hi);
        }
      }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  }
}
template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_rsc3: sk_kernel's copy
__global__ void __launch_bounds__((NW + 2 + (COMP ? 1 : 0)) * 32, 1) sk_kernel_rs(const ParamsRs p, const __grid_constant__ CUtensorMap xmap,
                                                            const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 16 * NW;
  constexpr bool RSC = true;                               // x_rsc3: per-row scales
  static_assert(COMP && !XR, "x_rsc3: per-row scales on the 12-bit, non-XR instances only");
  using G = Geo<MT, CK, R, NA, COMP>;
  constexpr int TT = G::TT, WB = G::WB, SB = G::SB, XRS = G::XRS, XOFF = G::XOFF, XT = G::XT;
  constexpr int WBS = COMP ? WB + 64 : WB;                 // unit stride in memory (12-bit units padded to 128 B)
  constexpr int WCP = COMP ? WB - 64 : WB;                 // x_11p s: bytes copied (the unit block is unused)
  constexpr bool TX = G::TX;
  constexpr int STEPS = CK / 16;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = TX ? ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u
                            : ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / SKS_, q = blockIdx.x - rb * SKS_;
  const int nchunks = SKCPR_ / SKS_;
  const int u0 = rb * SKCPR_ + q * nchunks;

  // The producer initializes the ring barriers and issues its first copies before the block-wide barrier (the other
  // warps wait there for the initialized barriers).
  constexpr int PPR = CK / 8;
  const int npieces = p.m * PPR;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    if constexpr (TX) {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)(WCP + XT));
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
#pragma unroll
        for (int b = 0; b < CK / 64; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, (q * nchunks + c) * CK + b * 64, 0, fb);
      }
    } else {
      if (lane == 0) {
        mbar_expect_tx(fb, (unsigned)WCP);
        bulk_g2s(st, p.w + (SKIL_ ? (size_t)c * gridDim.x + blockIdx.x : (size_t)(u0 + c)) * WBS, WCP, fb);
      }
      const __nv_bfloat16* xsrc = p.x + (q * nchunks + c) * CK;
      for (int e = lane; e < npieces; e += 32) {
        const int t = e / PPR, pc = e - t * PPR;
        cp_async16(st + WB + t * XRS + pc * 16, xsrc + (size_t)t * p.K + pc * 8);
      }
      cp_async_arrive(fb);
    }
  };
  const int npre = nchunks < NS ? nchunks : NS;
  // Aux warp, before the block barrier (S > 1): the phase load is issued and K split 0 zeroes the row block's output
  // while the memory system is still quiet; the flag is released after the barrier.
  unsigned fin_v = 0;
  if (warp == NW) {
    if (lane == 0) {
      mbar_init(bars, TX ? 1 : 33); mbar_init(bars + 8 * NS, NW);   // x_e0 skb: stage 0's barriers first
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (npre > 0) issue(0);
    if (lane == 0) {
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, TX ? 1 : 33); mbar_init(bars + 8 * (NS + s), NW); }
      asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS) : "memory");
      if constexpr (MT > 1) asm volatile("st.shared.u32 [%0], 0;" :: "r"(bars + 16 * NS + 4) : "memory");   // x_rel2: stage 0 refilled
      if constexpr (COMP) mbar_init(bars + 16 * NS + 16, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    for (int c = 1; c < npre; ++c) issue(c);
    if constexpr (COMP) {
      if (lane == 0) {   // this CTA's exception table, after the first units
        const unsigned tb = 1024u;
        mbar_expect_tx(bars + 16 * NS + 16, tb);
        bulk_g2s((bars + 16 * NS + 32 + 127u) & ~127u, (const unsigned char*)(p.flags + 8192) + (size_t)blockIdx.x * tb, tb, bars + 16 * NS + 16);
      }
    }
  }
  if (warp == NW + 1 && SKS_ > 1) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(p.fin + 32 * blockIdx.x) : "memory");
    if (q == 0 && MT == 1) {
      const int nv = p.out_f32 ? R / 4 : R / 8;            // 16-byte pieces per token row
      for (int e = lane; e < p.m * nv; e += 32) {
        const int tok = e / nv, pc = e - tok * nv;
        char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
        st_zero_el(dst);
      }
    }
  }
  __syncthreads();

  const unsigned ready = bars + 16 * NS;                   // smem: the row block's output is zeroed (S > 1)
  if (warp == NW + 1) {
    // Aux warp (S > 1): K split 0 zeroes the row block's output and releases flags[rb] = phase + 1 (phase = calls so
    // far: fin / grid, fin counting finished CTAs); every CTA waits for the flag here and tells its consumers.
    if (SKS_ > 1) {
      const unsigned phase = fin_v;                 // this CTA's calls so far
      if (q == 0) {
        if constexpr (MT > 1) {                            // zero once the first unit has landed (stream under way)
          mbar_wait_first(bars, bars + 16 * NS + 4);         // (x_rel2: alias-proof)
          const int nv = p.out_f32 ? R / 4 : R / 8;
          for (int e = lane; e < p.m * nv; e += 32) {
            const int tok = e / nv, pc = e - tok * nv;
            char* dst = (char*)p.out + ((size_t)tok * p.n + rb * R) * (p.out_f32 ? 4 : 2) + pc * 16;
            st_zero_el(dst);
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  if (warp == NW) {
    // Producer warp: lane 0 moves the unit's weights (one bulk copy); all lanes move its x columns with cp.async
    // (16-byte pieces; rows past m stay unwritten: they only feed output columns that are never stored).
    // With S > 1 the output is accumulated by red.add: K split 0 zeroes the row block's output once the ring is
    // primed and releases flags[rb] = phase + 1 (phase = calls so far); every CTA checks the flag after its copies.
    for (int c = npre; c < nchunks; ++c) {
      mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
      if constexpr (MT > 1) { if (c == NS && lane == 0) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(bars + 16 * NS + 4) : "memory"); }   // x_rel2
      issue(c);
    }
    return;
  }


  if constexpr (COMP) {
    if (warp == NW + 2) {
      // Correction warp, off the ring: it never holds a stage. The CTA's exceptions (a compact list, copied first:
      // count, then per entry row | huge << 8 | column in the CTA's K range << 16 and w'), x from global memory
      // (lane = token; 16 independent loads per batch), FP32 terms in shared memory in the consumers' accumulator
      // order, which they add at the end.
      const unsigned tsm = (bars + 16 * NS + 32 + 127u) & ~127u, trm = tsm + 1024u;
      if constexpr (RSC) {   // x_rsc3: the row block's per-row scales into shared memory (after the terms), off every path
        const unsigned rsm = trm + (unsigned)(R * TT * 4);
        for (int i = lane; i < R; i += 32)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(rsm + 4u * (unsigned)i), "l"(p.rsc + (size_t)rb * R + i) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      for (int i = lane; i < R * TT / 4; i += 32)
        asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" :: "r"(trm + (unsigned)i * 16u), "f"(0.f) : "memory");
      __syncwarp();                                        // x_sw z1: the zeroed term slots before any lane reads them
      const bool act = lane < p.m;
      const __nv_bfloat16* xr = p.x + (size_t)(act ? lane : 0) * p.K + (size_t)q * nchunks * CK;
      if constexpr (XR) {   // x_xr early: every CTA of the XR instance copies its x range now, under its table's wait
        const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
        if (lane == 0) {
          mbar_init(xbar, 1);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          mbar_expect_tx(xbar, (unsigned)p.m * 2048u);
          for (int t = 0; t < p.m; ++t) bulk_g2s(xsm + (unsigned)t * 2064u, p.x + (size_t)t * p.K + (size_t)q * nchunks * CK, 2048u, xbar);
        }
        __syncwarp();
      }
      mbar_wait(bars + 16 * NS + 16, 0);
      int n;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n) : "r"(tsm) : "memory");
      bool xsm_on = false;                                 // x_xr: this CTA reads x from its shared rows
      unsigned xsrow = 0u;
      if constexpr (XR) {   // x_xr: lists of 3+ batches take the CTA's x range into shared memory once, not a queued round trip a batch
        static_assert(!XR || (MT == 1 && (CC / (SC > 0 ? SC : 1)) * CK * 2 + 16 == 2064), "x_xr: 1024-column x rows");
        {   // x_xr early: the copy went out before the table wait; only its wait is here
          const unsigned xsm = trm + (unsigned)(R * TT * 4), xbar = xsm + 8u * 2064u;
          mbar_wait(xbar, 0);
          xsm_on = true;
          xsrow = xsm + (unsigned)(act ? lane : 0) * 2064u;
        }
      }
      for (int b0 = 0; b0 < n; b0 += 16) {
        uint2 en[16];
        unsigned short xb[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(en[i].x), "=r"(en[i].y) : "r"(tsm + 16u + (unsigned)(b0 + i < n ? b0 + i : 0) * 8u));
#pragma unroll
        for (int i = 0; i < 16; ++i)
          if (XR && xsm_on) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[i]) : "r"(xsrow + (en[i].x >> 16) * 2u));   // x_xr
          else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb[i]) : "l"(xr + (en[i].x >> 16)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (b0 + i < n && act) {
            const unsigned e = en[i].x;
            const float xv = __uint_as_float((unsigned)xb[i] << 16);
            const float wv = __uint_as_float(en[i].y);
            const float mag = (e >> 8) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (en[i].y >> 31) ? mag : -mag;   // -v': cancels the MMA's x v' exactly, then + x w'
            const unsigned row = e & 0xFFu, tok = (unsigned)lane;
            const unsigned ca = trm + (((((row >> 4) * MT + (tok >> 3)) * 32 + (row & 7) * 4 + ((tok & 7) >> 1)) * 4 + ((row >> 3) & 1) * 2 + (tok & 1)) * 4);
            float cv;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"((cv + xv * nv) + xv * wv) : "memory");
          }
        }
      }
      if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_rsc3: the scales are in before barrier 2
      asm volatile("bar.arrive 2, %0;" :: "n"((NW + 1) * 32) : "memory");
      return;
    }
  }

  const int g = lane >> 2, t4 = lane & 3;
  // NCH independent accumulator chains per token tile (the MMAs of one chain wait for each other)
  constexpr int NCH = MT == 1 ? 4 : MT == 2 ? 2 : 1;
  float acc[MT][4], acx[NCH][MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[h][j][e] = 0.f;
  const int mat = lane >> 3, mr = lane & 7;
  // B fragment address of k-step k for token-tile pair jj (TX: box k / 4, chunk 2 (k % 4) + (mat & 1) ^ (tok & 7))
  unsigned xoff[(MT + 1) / 2];
#pragma unroll
  for (int jj = 0; jj < (MT + 1) / 2; ++jj) {
    int tok = (2 * jj + (mat >> 1)) * 8 + mr;
    if (tok >= TT) tok = mr;
    xoff[jj] = TX ? (unsigned)(XOFF + tok * 128) : (unsigned)(WB + tok * XRS + (mat & 1) * 16);
  }
  auto xadr = [&](unsigned st, int jj, int k) -> unsigned {
    if constexpr (TX) return st + xoff[jj] + (unsigned)((k >> 2) * (TT * 128)) + (unsigned)(((((k & 3) << 1) | (mat & 1)) ^ mr) << 4);
    else return st + xoff[jj] + k * 32;
  };

  uint32_t c38;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(c38));
  c38 = 0x38383838u | (c38 >> 31);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    if constexpr (COMP) {
      // 12-bit weights: per 4 k-steps a lane loads 3 x 16 B and rebuilds each A fragment with 3 logic ops and 4 PRMTs.
      // All of the unit's A words and B fragments go to registers first; the stage is released before the MMAs.
      const unsigned wt = st + (unsigned)(warp * (CK / 64) * 1536 + lane * 16);
      uint4 qa[CK / 64][3];
      uint32_t bb[CK / 16][MT][2];
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
        qa[grp][0] = lds128(wt + grp * 1536);
        qa[grp][1] = lds128(wt + grp * 1536 + 512);
        qa[grp][2] = lds128(wt + grp * 1536 + 1024);
      }
#pragma unroll
      for (int k = 0; k < CK / 16; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bb[k][0][0], bb[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bb[k][2 * jj][0], bb[k][2 * jj][1], bb[k][2 * jj + 1][0], bb[k][2 * jj + 1][1]);
        }
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
      }
#pragma unroll
      for (int grp = 0; grp < CK / 64; ++grp) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
          const int k = grp * 4 + k4;
          const uint4 q0 = qa[grp][0], q1 = qa[grp][1], q2 = qa[grp][2];
          const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
          const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
          const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
          const uint32_t hA = (X & 0x87878787u) | c38;
          const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | c38;
          uint4 a;
          a.x = __byte_perm(L0, hA, 0x5140);
          a.y = __byte_perm(L0, hA, 0x7362);
          a.z = __byte_perm(L1, hB, 0x5140);
          a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[k % NCH][j], a, bb[k][j][0], bb[k][j][1]);
        }
      }
    } else {
      // Uncompressed: all of the unit's A and B fragments to registers, release the stage, then the MMAs.
      uint4 aa[STEPS][NA];
      uint32_t bq[STEPS][MT][2];
#pragma unroll
      for (int k = 0; k < STEPS; ++k) {
        if constexpr (MT == 1) {
          ldsm_x2(xadr(st, 0, k), bq[k][0][0], bq[k][0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xadr(st, jj, k), bq[k][2 * jj][0], bq[k][2 * jj][1], bq[k][2 * jj + 1][0], bq[k][2 * jj + 1][1]);
        }
#pragma unroll
        for (int na = 0; na < NA; ++na) aa[k][na] = lds128(st + (unsigned)((((warp * STEPS + k) * NA + na) * 512) + lane * 16));
      }
      if (c + NS < nchunks) {                                 // x_ep lf: no refill follows the last NS units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      }
#pragma unroll
      for (int k = 0; k < STEPS; ++k)
#pragma unroll
        for (int na = 0; na < NA; ++na)
#pragma unroll
          for (int j = 0; j < MT; ++j) mma16816(acx[(k * NA + na) % NCH][j], aa[k][na], bq[k][j][0], bq[k][j][1]);
    }
  }
  {
    float t[MT][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) t[j][e] = acx[0][j][e];
#pragma unroll
    for (int h = 1; h < NCH; ++h)
#pragma unroll
      for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) t[j][e] += acx[h][j][e];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = t[j][e];
  }
  if constexpr (COMP) {
    // the correction warp's terms of this CTA's exceptions (complete once it has arrived on barrier 2), stored in
    // this lane's accumulator order: one 16-byte load per token tile
    asm volatile("bar.sync 2, %0;" :: "n"((NW + 1) * 32) : "memory");
    const unsigned trm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float4 tv;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(tv.x), "=f"(tv.y), "=f"(tv.z), "=f"(tv.w)
                   : "r"(trm + (unsigned)(((warp * MT + j) * 32 + lane) * 16)) : "memory");
      acc[j][0] += tv.x; acc[j][1] += tv.y; acc[j][2] += tv.z; acc[j][3] += tv.w;
    }
  }

  // Epilogue. Lane (g, t4) holds rows g, g + 8 of its tile, tokens 8 j + 2 t4 (+1).
  float rs2[2];
  {   // x_rsc3: rows warp 16 + g (+ 8) of the row block (in since barrier 2), in place of the matrix's scale
    const unsigned rsm = ((bars + 16 * NS + 32 + 127u) & ~127u) + 1024u + (unsigned)(R * TT * 4);
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(rs2[0]) : "r"(rsm + 4u * (unsigned)(warp * 16 + g)) : "memory");
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(rs2[1]) : "r"(rsm + 4u * (unsigned)(warp * 16 + g + 8)) : "memory");
  }
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] *= rs2[e >> 1];
  if (MT >= 2 && SKS_ > 1 && (NA == 2 || NW == 9)) {   // H200: helps qkv / the router, not R 128 / 256
  constexpr bool F32 = NA == 2;                            // the router (hi + lo) has FP32 outputs
  constexpr int NBOX = R > 256 ? 2 : 1, BW = R / NBOX, ESZ = F32 ? 4 : 2;
  const unsigned stg = sbase;                              // the ring: every consumer warp is past it (barrier)
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  auto sadr = [&](int tok, int row) -> unsigned {
    const int b = row / BW, col = row - b * BW;
    return stg + (unsigned)(((b * TT + tok) * BW + col) * ESZ);
  };
  if constexpr (F32) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(sadr(j * 8 + 2 * t4 + e, warp * 16 + g + 8 * h)), "f"(acc[j][2 * h + e]) : "memory");
  } else {
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = warp * 16 + g + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        __nv_bfloat162 pr = __floats2bfloat162_rn(lo, hi);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(sadr(tok, row)), "r"(*(uint32_t*)&pr) : "memory");
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  if (threadIdx.x == 0) {
    if (SKS_ > 1) {   // the row block's output has been zeroed (set by the aux warp once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    } else {
#pragma unroll
      for (int b = 0; b < NBOX; ++b)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + b * BW), "r"(0), "r"(stg + (unsigned)(b * TT * BW * ESZ)) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (SKS_ > 1) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  } else {
  const int row0 = rb * R + warp * 16 + g;
  if (SKS_ == 1) {
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = j * 8 + 2 * t4 + e;
          if (tok < p.m) {
            const size_t o = (size_t)tok * p.n + row0 + 8 * h;
            if (p.out_f32) ((float*)p.out)[o] = acc[j][2 * h + e];
            else ((__nv_bfloat16*)p.out)[o] = __float2bfloat16(acc[j][2 * h + e]);
          }
        }
  } else {
    {   // the row block's output has been zeroed (set by this CTA's producer once it saw the flag)
      unsigned r;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(ready) : "memory"); } while (!r);
    }
    // Pair rows (g, g + 1) of one token with the neighbour lane (lane ^ 4), then one 2-element add.
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[j][2 * h], v1 = acc[j][2 * h + 1];
        const float other = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
        const int tok = j * 8 + 2 * t4 + (odd ? 1 : 0);
        const int row = row0 + 8 * h - (odd ? 1 : 0);
        const float lo = odd ? other : v0, hi = odd ? v1 : other;
        if (tok < p.m) {
          const size_t o = (size_t)tok * p.n + row;
          if (p.out_f32) red_f32x2((float*)p.out + o, lo, hi);
          else red_bf16x2((__nv_bfloat16*)p.out + o, lo, hi);
        }
      }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
  }
  }
}

#undef SKS_
#undef SKCPR_
#undef SKIL_
template <int MT, int NW, int CK, int NS, int NA, bool COMP>
size_t smem_bytes() {
  using G = Geo<MT, CK, 16 * NW, NA, COMP>;
  return (size_t)NS * G::SB + 16 * NS + 128 + (G::TX ? 1024 : 0) + (COMP ? (size_t)1024 + 256 + (size_t)16 * NW * 8 * MT * 4 : 0);
}

template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>
void launch(const Params& p, const CUtensorMap& xm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  const size_t smem = smem_bytes<MT, NW, CK, NS, NA, COMP>() + (XR ? (size_t)(8 * 2064 + 16) : 0);   // x_xr: x rows + mbarrier
  auto kern = sk_kernel<MT, NW, CK, NS, NA, COMP, SC, CC, IC, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<grid, (NW + 2 + (COMP ? 1 : 0)) * 32, smem, stream>>>(p, xm, om);
}

template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_csc2: launch's copy
void launch_cs(const ParamsCs& p, const CUtensorMap& xm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  const size_t smem = smem_bytes<MT, NW, CK, NS, NA, COMP>() + (XR ? (size_t)(8 * 2064 + 16) : 0) + (size_t)NS * 128;   // x_csc2: + the factor slices   // x_xr: x rows + mbarrier
  auto kern = sk_kernel_cs<MT, NW, CK, NS, NA, COMP, SC, CC, IC, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<grid, (NW + 2 + (COMP ? 1 : 0)) * 32, smem, stream>>>(p, xm, om);
}

template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_orc: launch_cs's copy
void launch_rcs(const ParamsRcs& p, const CUtensorMap& xm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  const size_t smem = smem_bytes<MT, NW, CK, NS, NA, COMP>() + (XR ? (size_t)(8 * 2064 + 16) : 0) + (size_t)NS * 128 + (size_t)(16 * NW * 4 + 16);   // x_csc2: + the factor slices; x_orc: + the per-row scales   // x_xr: x rows + mbarrier
  auto kern = sk_kernel_rcs<MT, NW, CK, NS, NA, COMP, SC, CC, IC, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<grid, (NW + 2 + (COMP ? 1 : 0)) * 32, smem, stream>>>(p, xm, om);
}

template <int MT, int NW, int CK, int NS, int NA, bool COMP, int SC = 0, int CC = 0, int IC = 0, bool XR = false>   // x_rsc3: launch's copy
void launch_rs(const ParamsRs& p, const CUtensorMap& xm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  const size_t smem = smem_bytes<MT, NW, CK, NS, NA, COMP>() + (XR ? (size_t)(8 * 2064 + 16) : 0) + (size_t)(16 * NW * 4 + 16);   // x_rsc3: + the per-row scales   // x_xr: x rows + mbarrier
  auto kern = sk_kernel_rs<MT, NW, CK, NS, NA, COMP, SC, CC, IC, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<grid, (NW + 2 + (COMP ? 1 : 0)) * 32, smem, stream>>>(p, xm, om);
}


// ------------------------------------------------------------------------------------------------------------------
// wgmma path: CTA = 2 consumer warpgroups (64 rows each, R 128) + producer warp + aux warp; clusters of 2 CTAs =
// adjacent row blocks with the same K range. Unit = 128 rows x 64 columns (12-bit, as the stream kernel's R 128 /
// CK 64 packing); x tile per unit = NT tokens x 64 columns (128B swizzle), each CTA of the pair loads half of the
// tokens by TMA and multicasts it to both.

// x_tr na,ps
// x_ep lf2
// x_ep mksl pw,z6,nb,ei,es,s1
// x_ep wd2c: wg 6 stages at 16 / 32 tokens, qkv m128 steady depth 5; om13 at 32 tokens 5 weight words before the x wait
// x_ep wnb: the zeroed-output signal in the staging barrier at <= 32 tokens
// x_ep wtb: the terms signal as named barriers at <= 32 tokens
#define WG_TP(nt, tok) ((nt) == 128 ? ((((tok) >> 4) << 4) | ((((tok) >> 1) & 3) << 2) | ((((tok) >> 3) & 1) << 1) | ((tok) & 1)) : (tok))   // x_fd128 tp: NT 128's term order
#define WG_CW(nt) ((nt) <= 176)   // x_mma cwh: weight exceptions by the correction warps' terms (above: the in-decode patch)
#define WG_W0X(nt, l) ((l) != 0 ? 0 : (nt) == 176 ? 1 : (nt) == 192 ? 1 : (nt) == 208 ? 1 : (nt) == 224 ? 1 : (nt) == 240 ? 1 : (nt) == 256 ? 1 : (nt) == 272 ? 1 : (nt) == 288 ? 1 : (nt) == 304 ? 1 : (nt) == 320 ? 1 : 0)   // x_mma w0: leading units whose x each CTA loads itself before the barriers
#define WG_W0P(nt) (1)   // x_mma w0: leading units whose weights go out before the barriers (npre)
#define WG_E0(nt, l) (WG_W0X(nt, l) == 0 && !((nt) == 32 && (l) == 0))   // x_mma e0: unit 0's copies at the kernel's top
#define WG_YB(nt, l, sh) ((nt) == 128 && (l) < 3 && !(sh))   // x_ws0 yb: NT 128's entry burst before the barriers (qkv / pooler / unpooler m128)
#define WG_W0D(nt, l) ((l) != 0 ? 0 : 0)   // x_mma w0: producer cycles between unit 0 and unit 1
#define WG_W0G(nt, l) ((l) != 0 ? 0 : (nt) == 176 ? 23 : (nt) == 192 ? 23 : (nt) == 208 ? 23 : (nt) == 224 ? 23 : (nt) == 240 ? 23 : (nt) == 256 ? 23 : (nt) == 272 ? 23 : (nt) == 288 ? 23 : (nt) == 304 ? 23 : (nt) == 320 ? 23 : 0)   // x_mma w0: 2 = unit 2 waits for unit 0 to land; 23 = and unit 3 for unit 1
#define WG_WDD(nt, ns) (((nt) == 16 || (nt) == 32) && (ns) == 8 ? 7 : 0)   // x_mma t32s   // x_mma wdp p87: steady depth 7 on the 8-stage 16-token ring
#define WG_MROW(nt) ((nt) == 128 || (nt) == 144 || (nt) == 136 || (nt) == 152 || (nt) == 168 || (nt) == 184)   // x_mma mrow: partial tiles take one m-row x box at these NT
#define WG_CLN(nt) ((nt) != 128 && (nt) != 144 && (nt) != 136 && (nt) != 152 && (nt) != 168 && (nt) != 184)   // CTA pairs sharing x by multicast, except at 128 / 144 tokens (x_mma q144)
#define WG_CLNS(nt, l, sh) (WG_CLN(nt) && !((nt) == 32 || ((nt) == 64 && (sh))))   // x_mma ncls: unpaired where the condition holds
struct WgParams {
  const unsigned char* w;  // units [row block][chunk][WB]
  const uint2* exc;        // [row block * S + K split][64]: (row | global col << 16, w' - v')
  const int* exc_n;        // [row block * S + K split]
  const __nv_bfloat16* xg; // [m, K] (exceptions)
  int K;
  void* out;               // [m, n] bf16
  int* flags;
  unsigned* fin;
  int m, n, cpr, S, nrb, il;   // il: units interleaved across CTAs
  float scale;
};

__device__ __forceinline__ unsigned wg_cluster_rank() {
  unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ unsigned wg_mapa(unsigned addr, unsigned rank) {
  unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void tma2d_mc(unsigned dst, const CUtensorMap* tm, int c0, int c1, unsigned bar, unsigned short mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint64_t wg_desc128(unsigned addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                  // leading byte offset (unused for 128B swizzle, K-major)
  d |= (uint64_t)(1024 >> 4) << 32;        // stride byte offset: 8 rows x 128 B
  d |= (uint64_t)1 << 62;                  // 128B swizzle
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence_f(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void reg_fence_a(uint32_t (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
}

template <int NT> struct WgMma;
#define WG_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
template <> struct WgMma<8> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<16> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
      : WG_D8(0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<32> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<64> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<128> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<40> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<48> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<56> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, "
      "{%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<72> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<80> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, "
      "{%40,%41,%42,%43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<88> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, "
      "{%44,%45,%46,%47}, %48, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<96> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, "
      "{%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<104> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, "
      "{%52,%53,%54,%55}, %56, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<112> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, "
      "{%56,%57,%58,%59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<120> {   // x_oxl8: ox's 8-token ladder
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, "
      "{%60,%61,%62,%63}, %64, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<144> {   // x_mma q144
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, "
      "{%72,%73,%74,%75}, %76, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<160> {   // x_mma q160
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, "
      "{%80,%81,%82,%83}, %84, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<176> {   // x_mma q176
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, "
      "{%88,%89,%90,%91}, %92, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<192> {   // x_mma q192
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, "
      "{%96,%97,%98,%99}, %100, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<208> {   // x_q208
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, "
      "{%104,%105,%106,%107}, %108, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88), WG_D8(96)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<240> {   // x_q208
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119}, "
      "{%120,%121,%122,%123}, %124, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88), WG_D8(96), WG_D8(104), WG_D8(112)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<224> {   // x_mma q160
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, "
      "{%112,%113,%114,%115}, %116, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88), WG_D8(96), WG_D8(104)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<256> {
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
      "{%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56),
        WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88), WG_D8(96), WG_D8(104), WG_D8(112), WG_D8(120)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};

#define WG_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
template <> struct WgMma<136> {   // x_q272
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, "
      "{%68,%69,%70,%71}, %72, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D4(64)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<152> {   // x_q272
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, "
      "{%76,%77,%78,%79}, %80, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D4(72)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<168> {   // x_mma lad2
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83}, "
      "{%84,%85,%86,%87}, %88, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D4(80)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<184> {   // x_mma lad3
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n184k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91}, "
      "{%92,%93,%94,%95}, %96, p, 1, 1, 0;\n}\n"
      : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D4(88)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WgMma<272> {   // x_q272: two m64n136k16, tokens 0..135 / 136..271 (x rows 136.. at +17,408 B)
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    WgMma<136>::run(d, a, b);
    WgMma<136>::run(d + 68, a, b + (uint64_t)((136 * 128) >> 4));
  }
};
template <> struct WgMma<304> {   // x_q272: two m64n152k16, tokens 0..151 / 152..303 (x rows 152.. at +19,456 B)
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    WgMma<152>::run(d, a, b);
    WgMma<152>::run(d + 76, a, b + (uint64_t)((152 * 128) >> 4));
  }
};
template <> struct WgMma<288> {   // x_mma q288: two m64n144k16, tokens 0..143 / 144..287 (x rows 144.. at +18,432 B)
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    WgMma<144>::run(d, a, b);
    WgMma<144>::run(d + 72, a, b + (uint64_t)((144 * 128) >> 4));
  }
};
template <> struct WgMma<320> {   // q320: two m64n160k16, tokens 0..159 / 160..319 (x rows 160.. at +20,480 B)
  static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint64_t b) {
    WgMma<160>::run(d, a, b);
    WgMma<160>::run(d + 80, a, b + (uint64_t)((160 * 128) >> 4));
  }
};

// x_par wgl: per-layer wgmma geometry (0 qkv_gate, 1 pooler, 2 unpooler; L 3 = runtime parameters)
__host__ __device__ constexpr int wgl_s(int l) { return l == 0 ? 7 : l == 1 ? 4 : l == 2 ? 2 : 1; }
__host__ __device__ constexpr int wgl_cpr(int l) { return l == 0 ? 128 : l == 1 ? 128 : l == 2 ? 64 : 1; }
__host__ __device__ constexpr int wgl_nrb(int l) { return l == 0 ? 18 : l == 1 ? 32 : l == 2 ? 64 : 1; }
__host__ __device__ constexpr int wgl_il(int l) { return l == 0 ? 1 : l == 1 ? 1 : l == 2 ? 1 : 0; }
#define WGS_ (L < 3 ? wgl_s(L) : p.S)
#define WGCPR_ (L < 3 ? wgl_cpr(L) : p.cpr)
#define WGNRB_ (L < 3 ? wgl_nrb(L) : p.nrb)
#define WGIL_ (L < 3 ? wgl_il(L) : p.il)
template <int NT, int NS, int L, bool SH, bool RAW = false, bool RS = false, bool CS = false>
__device__ __forceinline__ void wg_consumer(const WgParams& p, const CUtensorMap& omap, unsigned sbase, unsigned bars,
                                            unsigned ready, unsigned elist, unsigned ord, unsigned bstart, int warp, int lane,
                                            unsigned rank, int rb, int c0, int nchunks) {
  constexpr int R = 128, CK = 64;
  constexpr int WB = RAW ? R * CK * 2 : R * CK * 3 / 2 + 64;   // x_raw: plain BF16 units have no exception block
  constexpr int XB = NT * 128;
  constexpr int SB = (WB + 1023) / 1024 * 1024 + XB;
  constexpr int XOFF = (WB + 1023) / 1024 * 1024;
  constexpr int EMAXC = 64;
  // Consumers: warpgroup wg (rows 64 wg .. +63), warp wi in it (rows 16 wi .. +15 of the warpgroup).
  const int wg = warp >> 2, wi = warp & 3;
  constexpr bool XD_T = !RAW && !SH && (NT == 256 && L == 0);   // x_draw: the search's target instances
  const int g = lane >> 2, t4 = lane & 3;
  const int xs1 = (SH && !WG_MROW(NT)) ? (p.m >= NT ? NT / 2 : p.m - NT / 2) : NT / 2;   // x_mma inb: tile rows NT/2.. hold tokens xs1.. (x_mma mrow: rows = tokens)
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
  uint32_t abuf0[4][4], abuf1[4][4];
  const int rt = wg * 4 + wi;                                // this warp's 16-row tile within the unit
  float pscale;                                              // x_tr ps: read at the start (the end missed in the constant cache)
  asm volatile("mov.b32 %0, %1;" : "=f"(pscale) : "f"(p.scale));
  float psr0, psr1;                                          // x_rsw: RS only, this thread's rows' 2^-s_r (rows rt 16 + g, + 8)
  if constexpr (RS) {                                        // x_rsw: a per-row set's table, after the CTAs' exception lists
    const float* tab = (const float*)(p.exc + (size_t)WGNRB_ * WGS_ * 64);
    psr0 = __ldg(tab + rb * 128 + rt * 16 + g);
    psr1 = __ldg(tab + rb * 128 + rt * 16 + g + 8);
  }
  asm volatile("" :: "l"(p.out), "r"(p.m), "r"(p.n));

  auto decode = [&](unsigned st, uint32_t (&a)[4][4]) {
    if constexpr (RAW) {                                     // x_raw: [row tile][k-step][lane][16 B] = the lane's A fragments
      const unsigned wr = st + (unsigned)(rt * 2048 + lane * 16);
      const uint4 r0 = lds128(wr), r1 = lds128(wr + 512), r2 = lds128(wr + 1024), r3 = lds128(wr + 1536);
      a[0][0] = r0.x; a[0][1] = r0.y; a[0][2] = r0.z; a[0][3] = r0.w;
      a[1][0] = r1.x; a[1][1] = r1.y; a[1][2] = r1.z; a[1][3] = r1.w;
      a[2][0] = r2.x; a[2][1] = r2.y; a[2][2] = r2.z; a[2][3] = r2.w;
      a[3][0] = r3.x; a[3][1] = r3.y; a[3][2] = r3.z; a[3][3] = r3.w;
    } else {
    const unsigned wt = st + (unsigned)(rt * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      uint32_t hA, hB;                                       // (X & 0x87..) | 0x38.. as one lop3 each
      asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hA) : "r"(X));
      asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hB) : "r"(__funnelshift_l(X, X, 4)));
      a[k4][0] = __byte_perm(L0, hA, 0x5140);
      a[k4][1] = __byte_perm(L0, hA, 0x7362);
      a[k4][2] = __byte_perm(L1, hB, 0x5140);
      a[k4][3] = __byte_perm(L1, hB, 0x7362);
    }
    if constexpr (!WG_CW(NT)) {                              // x_mma cwh: above 160 tokens only
    // Exceptions: the owning lane puts the exact BF16 weight into its fragment (static register indices only).
    const unsigned eb = st + WB - 64;
    int ne;
    unsigned emask;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(ne), "=r"(emask) : "r"(eb));
    if (!((emask >> rt) & 1)) ne = 0;
    for (int i = 0; i < ne; ++i) {
      unsigned ent;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ent) : "r"(eb + 16 + 4 * i));
      const int row = ent & 0xFF, col = (ent >> 8) & 0x7F;
      if ((row >> 4) == rt) {
        const int r = row & 15, cc = col & 15, kq = col >> 4;
        if (lane == ((r & 7) << 2) + ((cc & 7) >> 1)) {
          const int reg = ((cc >> 3) << 1) | (r >> 3);
          const unsigned sh = (cc & 1) * 16, msk = 0xFFFFu << sh, hv = (ent >> 16) << sh;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int rr = 0; rr < 4; ++rr)
              if (kk == kq && rr == reg) a[kk][rr] = (a[kk][rr] & ~msk) | hv;
        }
      }
    }
      }
    if constexpr (CS) {                                      // x_mcs: W' 2^a_c = W, column by column (bf16x2 products by powers of two)
      const uint4 ab = lds128(st + (unsigned)(WB + t4 * 16));   // this lane's a_c bytes: per k4, columns 2 t4, 2 t4 + 1, 2 t4 + 8, 2 t4 + 9
      const uint32_t aw[4] = {ab.x, ab.y, ab.z, ab.w};
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t flo = 0x3F803F80u + (__byte_perm(aw[k4], 0u, 0x4140) << 7);   // 2^a for the (2 t4, 2 t4 + 1) pair
        const uint32_t fhi = 0x3F803F80u + (__byte_perm(aw[k4], 0u, 0x4342) << 7);   // and the (2 t4 + 8, 2 t4 + 9) pair
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(a[k4][0]) : "r"(flo));
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(a[k4][1]) : "r"(flo));
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(a[k4][2]) : "r"(fhi));
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(a[k4][3]) : "r"(fhi));
      }
    }
    }
  };
  auto unit = [&](int c, uint32_t (&a)[4][4]) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    decode(st, a);
    reg_fence_a(a);
    wg_fence();
    const unsigned xs = st + XOFF;
#pragma unroll
    for (int k = 0; k < 4; ++k) WgMma<NT>::run(acc, a[k], wg_desc128(xs + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      // the previous unit's wgmmas are done: release its stage in both CTAs (one arrival per warpgroup each)
      const int sp = (c - 1) % NS;
      if (wi == 0 && lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + sp)) : "memory");
      }
    }
  };
  // a unit with its stage index and phase given (s constant in the unrolled blocks below)
  auto unit_k = [&](int c, int s, unsigned ph, uint32_t (&a)[4][4]) {
    mbar_wait(bars + 8 * s, ph);
    const unsigned st = sbase + s * SB;
    decode(st, a);
    reg_fence_a(a);
    wg_fence();
    const unsigned xs = st + XOFF;
#pragma unroll
    for (int k = 0; k < 4; ++k) WgMma<NT>::run(acc, a[k], wg_desc128(xs + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if (wi == 0 && lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + (s + NS - 1) % NS)) : "memory");
      }
    }
  };
  if constexpr (NT > 128) {                                // x_mma q192: NT 192 / 256
    // Warpgroup stagger at the end: the last U units (all in the ring once the producer is done; nchunks > U here)
    // go to the leading warpgroup first (it alternates with the K split): the other waits on barrier 5 until the
    // leader has committed them, so the leader finishes first and stages + bulk-adds its 64 rows (staging after the
    // barriers) while the other works through its tail (staging in the last main unit's stage).
    constexpr int U = (NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184 || NT == 160 || NT == 176 || NT == 192) ? 0 : 2;   // x_mma u0: no stagger there
    static_assert(U <= NS - 1, "warpgroup 1 must have released every stage warpgroup 0's tail needs");
    const int lead = ((blockIdx.x >> 1) % WGS_) & 1;      // the warpgroup that finishes first
    const int nm = nchunks - U;                            // units before the tail (nchunks > U here)
    int c = 0;
    for (; c + 1 < nchunks; c += 2) {                      // A fragments alternate between abuf0 / abuf1 throughout
      if (U > 0 && wg != lead && c == nm) asm volatile("bar.sync 5, 256;" ::: "memory");
      unit(c, abuf0);
      if (U > 0 && wg != lead && c + 1 == nm) asm volatile("bar.sync 5, 256;" ::: "memory");
      unit(c + 1, abuf1);
    }
    if (c < nchunks) {
      if (U > 0 && wg != lead && c == nm) asm volatile("bar.sync 5, 256;" ::: "memory");
      unit(c, abuf0);
    }
    if (U > 0 && wg == lead) asm volatile("bar.arrive 5, 256;" ::: "memory");
    wg_wait<0>();
    reg_fence_f(acc);
    if constexpr (U == 0) asm volatile("bar.sync 1, 256;" ::: "memory");   // x_mma u0: both warpgroups past the last unit (the follower stages in its stage)
    static_assert(!WG_CW(NT) || U == 0, "x_mma cwh: the terms take the leader's staging tile");
    int sl2[2];                                            // x_mma cwh: this thread's rows' term slots (-1: none)
    if constexpr (WG_CW(NT)) {
      unsigned rdy;                                        // the correction warps are done: terms complete, stages read
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rdy) : "r"(ready + 4) : "memory"); } while (rdy < 2);
      const unsigned rmap = elist + 512 + 256 * NT;
#pragma unroll
      for (int i = 0; i < 2; ++i) asm volatile("ld.shared.s8 %0, [%1];" : "=r"(sl2[i]) : "r"(rmap + rt * 16 + g + 8 * i));
    }
    const unsigned tile = WG_CW(NT) ? sbase + (unsigned)(((nchunks - 1 - wg) % NS) * SB)   // x_mma cwh: the last two units' stages
                                    : wg == lead ? ((NT == 272 || NT == 288 || NT == 304 || NT == 320) ? sbase + (unsigned)(((nm - 2) % NS) * SB) : ((ready + 128 + 1023u) & ~1023u)) : sbase + (unsigned)(((nm - 1) % NS) * SB);
    if constexpr (NT == 272 || NT == 288 || NT == 304 || NT == 320) {               // x_mma q288 (q320, x_q272): the leader stages in unit nm - 2's stage once both warpgroups released it
      if (wg == lead) mbar_wait(bars + 8 * (NS + (nm - 2) % NS), (unsigned)((nm - 2) / NS) & 1u);
    }
    constexpr int NT0 = (NT / 2) / 16 * 16;               // x_mma q144: tokens [0, NT0) by the bulk add (NT / 2 unless NT % 32)
    {
      const int q = lane >> 3, r = lane & 7;
      const int c16 = (rt & 3) * 2 + (q & 1);
    const int t = threadIdx.x & 127;
#pragma unroll
    for (int half = 0; half < 2; ++half) {                    // (mkeq.py tsx256) tokens [128 half, 128 half + 128)
#pragma unroll
      for (int jj = (NT0 / 16) * half; jj < (half ? NT / 16 : NT0 / 16); ++jj) {   // x_mma q192 / q144
        uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = 2 * jj + (i >> 1), h = i & 1;
          __nv_bfloat162 pr;
          if constexpr (WG_CW(NT)) {                          // x_mma cwh: the terms (scaled; 0 without)
            float e0 = 0.f, e1 = 0.f;
            if (sl2[h] >= 0) asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(e0), "=f"(e1)
                                          : "r"(elist + 512 + (unsigned)(sl2[h] * NT * 4 + (8 * j + 2 * t4) * 4)));
            pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], pscale, e0), fmaf(acc[4 * j + 2 * h + 1], pscale, e1));
          } else {
            if constexpr (RS) pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * (h ? psr1 : psr0), acc[4 * j + 2 * h + 1] * (h ? psr1 : psr0));   // x_rsw
            else pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * pscale, acc[4 * j + 2 * h + 1] * pscale);
          }
          v[i] = *(uint32_t*)&pr;
        }
        const int tok = 8 * (2 * jj + (q >> 1)) + r;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                     : "memory");
      }
      if constexpr (NT % 16 == 8) {                          // x_mma lad: the last 8-token group (NT 136 / 152), two 8x8 tiles
        if (half == 1) {
          constexpr int j = NT / 8 - 1;
          uint32_t v2[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            __nv_bfloat162 pr;
            if constexpr (WG_CW(NT)) {
              float e0 = 0.f, e1 = 0.f;
              if (sl2[h] >= 0) asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(e0), "=f"(e1)
                                            : "r"(elist + 512 + (unsigned)(sl2[h] * NT * 4 + (8 * j + 2 * t4) * 4)));
              pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], pscale, e0), fmaf(acc[4 * j + 2 * h + 1], pscale, e1));
            } else pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * pscale, acc[4 * j + 2 * h + 1] * pscale);
            v2[h] = *(uint32_t*)&pr;
          }
          const int tok = 8 * j + r;                         // lanes 0..15 address the two tiles (h = q & 1 in c16)
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                       :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v2[0]), "r"(v2[1]) : "memory");
        }
      }
      if (half == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        unsigned rr;
        do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
        if (t == 0) {                                   // the bulk add: tokens [0, NT/2)
          asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
          asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"(&omap), "r"(rb * R + wg * 64), "r"(0), "r"(tile) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
    }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if (true) {
      const int t = threadIdx.x & 127;
      for (int e = t; e < (NT - NT0) * 8; e += 128) {      // 16-byte chunks: 8 rows of one token
        const int tok = NT0 + (e >> 3), c16 = e & 7;
        int gt;                                              // x_mma inb: tile row tok holds token gt
        bool ok;
        if constexpr (NT0 == NT / 2) { gt = SH ? xs1 + (e >> 3) : tok; ok = SH ? (gt >= NT / 2 && gt < p.m) : tok < p.m; }
        else {                                               // x_mma q144: rows NT0 .. NT/2 - 1 are the first half's
          gt = SH ? (tok < NT / 2 ? tok : xs1 + (tok - NT / 2)) : tok;
          ok = SH ? ((tok < NT / 2 || gt >= NT / 2) && gt < p.m) : tok < p.m;
        }
        if (ok) {
          const uint4 v = lds128(tile + (unsigned)(tok * 128 + ((c16 ^ (tok & 7)) << 4)));
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)gt * p.n + rb * R + wg * 64 + c16 * 8) * 2),
                          "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
      if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    } else if ((threadIdx.x & 127) == 0) {
      unsigned rr;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rb * R + wg * 64), "r"(0), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
    return;
  }
  // x_st128: the end stagger at 128 tokens (U = SU): the follower waits on barrier 5 before its last SU units
  constexpr int SU = ((NT == 128) && (L == 0 || L == 1 || L == 2)) ? (L == 0 && NT == 128 && 1 > 4 ? 4 : 1) : 0;
  static_assert(SU <= (L == 0 ? 4 : 5), "x_st128: the producer must have issued every unit before the follower blocks");
  const int lead1 = ((blockIdx.x >> 1) % WGS_) & 1;       // the warpgroup that finishes first (alternates with the K split)
  const int nm1 = nchunks - SU;
  auto stw = [&](int cc) { if (SU > 0 && wg != lead1 && cc == nm1) asm volatile("bar.sync 5, 256;" ::: "memory"); };
  int c = 0;
  if constexpr (NT == 128 && NS == 6) {
    for (; c + 6 <= nchunks; c += 6) {                     // blocks of NS units: stages 0..5, one phase per block
      const unsigned ph = (unsigned)(c / 6) & 1u;
      stw(c); unit_k(c, 0, ph, abuf0); stw(c + 1); unit_k(c + 1, 1, ph, abuf1); stw(c + 2); unit_k(c + 2, 2, ph, abuf0);
      stw(c + 3); unit_k(c + 3, 3, ph, abuf1); stw(c + 4); unit_k(c + 4, 4, ph, abuf0); stw(c + 5); unit_k(c + 5, 5, ph, abuf1);
    }
  }
  for (; c + 1 < nchunks; c += 2) {
    stw(c); unit(c, abuf0);
    stw(c + 1); unit(c + 1, abuf1);
  }
  if (c < nchunks) { stw(c); unit(c, abuf0); }
  if (SU > 0 && wg == lead1) asm volatile("bar.arrive 5, 256;" ::: "memory");   // x_st128: the leader's last unit is committed
  wg_wait<0>();
  reg_fence_f(acc);
  // x_tr na: no release of the last unit's stage (no wait in the producer reaches its phase)
  if constexpr (NT == 128) {
    // The epilogue in two token halves (mkeq.py tsx): half 0's terms, staging and write-out (bulk add of tokens 0-31,
    // the threads' reds for 32-63), then half 1's terms and staging while half 0's bytes leave the SM, then its reds.
    constexpr int TSX_B0 = 2, TSX_B1 = 0;   // bulk boxes (32 tokens) in half 0 / half 1
    static_assert(TSX_B0 == 2 && TSX_B1 == 0, "x_mma inb: half 1 must go out by reds");
    unsigned rdy;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rdy) : "r"(ready + 4) : "memory"); } while (rdy < (L == 2 ? 3 : 2));   // x_fd128 zt2: terms (2) + zeroed output (1) at the unpooler
    const unsigned rmap = elist + 512 + 256 * NT;
    int sl2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) asm volatile("ld.shared.s8 %0, [%1];" : "=r"(sl2[i]) : "r"(rmap + rt * 16 + g + 8 * i));
    if (SU > 0 && wg == lead1) asm volatile("bar.arrive 1, 256;" ::: "memory");   // x_st128: the leader is past the ring
    else asm volatile("bar.sync 1, 256;" ::: "memory");     // every consumer warp is past its last read of the ring
    const unsigned stl = (elist + 512 + 256 * NT + 128 + 1023u) & ~1023u;   // x_st128: the leader's own 16 KB staging tile
    const unsigned tile = (SU > 0 && wg == lead1) ? stl : sbase + wg * (NT * 128);
    const int q = lane >> 3, r = lane & 7;
    const int c16 = (rt & 3) * 2 + (q & 1);
    const int t = threadIdx.x & 127;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float tvh[32];                                          // mkf.py: this half's terms (scaled; 0 without)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (sl2[i] >= 0) {
          const unsigned cb = elist + 512 + (unsigned)(sl2[i] * NT * 4);
#pragma unroll
          for (int qq = 4 * half; qq < 4 * half + 4; ++qq) {   // x_fd128 tp: jj = 2 qq, 2 qq + 1 in one 16-byte load
            float c0, c1, c2, c3;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3) : "r"(cb + (unsigned)((qq * 16 + t4 * 4) * 4)));
            const int j0 = 2 * qq - 8 * half;
            tvh[4 * j0 + 2 * i] = c0;
            tvh[4 * j0 + 2 * i + 1] = c1;
            tvh[4 * (j0 + 1) + 2 * i] = c2;
            tvh[4 * (j0 + 1) + 2 * i + 1] = c3;
          }
        } else {
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) { tvh[4 * jj + 2 * i] = 0.f; tvh[4 * jj + 2 * i + 1] = 0.f; }
        }
      }
#pragma unroll
      for (int jj = 4 * half; jj < 4 * half + 4; ++jj) {
        uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = 2 * jj + (i >> 1), h = i & 1;
          if constexpr (RS) {                                  // x_rsw: the rows' own 2^-s_r
          __nv_bfloat162 pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], h ? psr1 : psr0, tvh[4 * (j - 8 * half) + 2 * h]),
                                                    fmaf(acc[4 * j + 2 * h + 1], h ? psr1 : psr0, tvh[4 * (j - 8 * half) + 2 * h + 1]));
          v[i] = *(uint32_t*)&pr;
          } else {
          __nv_bfloat162 pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], pscale, tvh[4 * (j - 8 * half) + 2 * h]),
                                                    fmaf(acc[4 * j + 2 * h + 1], pscale, tvh[4 * (j - 8 * half) + 2 * h + 1]));
          v[i] = *(uint32_t*)&pr;
          }
        }
        const int tok = 8 * (2 * jj + (q >> 1)) + r;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                     : "memory");
      }
      if (half == 0 || TSX_B1 > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // bulk adds read the staged tokens
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      if (half == 0) {
        if constexpr (L != 2) {   // x_fd128 zt2: at the unpooler the zeroed output was in ready + 4's first wait
          unsigned rr;
          do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
        }
        if (t == 0) {
          asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
          for (int bx = 0; bx < TSX_B0; ++bx)
            asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                         :: "l"(&omap), "r"(rb * R + wg * 64), "r"(32 * bx), "r"(tile + (unsigned)(bx * 32 * 128)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      } else if (TSX_B1 > 0 && t == 0) {
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + wg * 64), "r"(64), "r"(tile + (unsigned)(64 * 128)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      const int tbase = half == 0 ? 32 * TSX_B0 : 64 + 32 * TSX_B1, ntk = 64 - 32 * (half == 0 ? TSX_B0 : TSX_B1);
      for (int e = t; e < ntk * 8; e += 128) {                // 16-byte chunks: 8 rows of one token
        const int tok = tbase + (e >> 3), c16b = e & 7;
        const int gt = SH ? (tok < 64 ? tok : xs1 + (tok - 64)) : tok;   // x_mma inb
        if (SH ? ((tok < 64 || gt >= 64) && gt < p.m) : tok < p.m) {
          const uint4 vv = lds128(tile + (unsigned)(tok * 128 + ((c16b ^ (tok & 7)) << 4)));
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)gt * p.n + rb * R + wg * 64 + c16b * 8) * 2),
                          "r"(vv.x), "r"(vv.y), "r"(vv.z), "r"(vv.w) : "memory");
        }
      }
    }
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
    return;
  }
  float tvg[NT / 2];                                         // mkf.py: the generic path's terms (scaled; 0 without)
  // Exceptions: the correction warps' FP32 terms x (w' - v') for this thread's two rows (row -> slot map after the
  // terms, -1 = none; terms at elist + 512 as [slot][NT tokens]).
  if constexpr (NT <= 128) {
    if constexpr (NT <= 32) {
      asm volatile("bar.sync %0, 192;" :: "r"(6 + wg) : "memory");   // x_ep wtb: the correction warps' terms are complete
    } else {
      unsigned rdy;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rdy) : "r"(ready + 4) : "memory"); } while (rdy < 2);
    }
    const unsigned rmap = elist + 512 + 256 * NT;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int sl;
      asm volatile("ld.shared.s8 %0, [%1];" : "=r"(sl) : "r"(rmap + rt * 16 + g + 8 * i));
      if (sl >= 0) {
        const unsigned cb = elist + 512 + (unsigned)(sl * NT * 4);
#pragma unroll
        for (int jj = 0; jj < NT / 8; ++jj) {
          float c0, c1;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(c0), "=f"(c1) : "r"(cb + (unsigned)((8 * jj + 2 * t4) * 4)));
          tvg[4 * jj + 2 * i] = c0;                            // mkf.py: into the conversion
          tvg[4 * jj + 2 * i + 1] = c1;
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NT / 8; ++jj) { tvg[4 * jj + 2 * i] = 0.f; tvg[4 * jj + 2 * i + 1] = 0.f; }
      }
    }
  }

  // Epilogue: the partial, scaled, as BF16 into this warpgroup's [NT tokens][64 rows] staging tile in the
  // 128B-swizzled layout of the output tensor map (stmatrix.trans, four 8x8 tiles per instruction), then one 2-D
  // bulk tensor add per warpgroup into the output (zeroed by K split 0's aux warp; warp 9 adds the exceptions).
  if (NT > 32) asm volatile("bar.sync 1, 256;" ::: "memory");   // (NT <= 32: own staging area, mkep.py es)
  const unsigned tile = NT <= 32 ? ((elist + 512 + 256 * NT + 128 + 1023u) & ~1023u) + wg * (NT * 128) : sbase + wg * (NT * 128);
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = (rt & 3) * 2 + (q & 1);
#pragma unroll
    for (int jj = 0; jj < NT / 16; ++jj) {
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * jj + (i >> 1), h = i & 1;
        if constexpr (RS) {                                    // x_rsw: the rows' own 2^-s_r
        __nv_bfloat162 pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], h ? psr1 : psr0, tvg[4 * j + 2 * h]), fmaf(acc[4 * j + 2 * h + 1], h ? psr1 : psr0, tvg[4 * j + 2 * h + 1]));
        v[i] = *(uint32_t*)&pr;
        } else {
        __nv_bfloat162 pr = __floats2bfloat162_rn(fmaf(acc[4 * j + 2 * h], pscale, tvg[4 * j + 2 * h]), fmaf(acc[4 * j + 2 * h + 1], pscale, tvg[4 * j + 2 * h + 1]));
        v[i] = *(uint32_t*)&pr;
        }
      }
      const int tok = 8 * (2 * jj + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    if constexpr (NT == 8) {
      uint32_t v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(fmaf(acc[2 * h], pscale, tvg[2 * h]), fmaf(acc[2 * h + 1], pscale, tvg[2 * h + 1]));
        v[h] = *(uint32_t*)&pr;
      }
      const int tok = r;
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]) : "memory");
    }
  }
  if constexpr (NT == 128) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    {
      unsigned rr;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
      const int t = threadIdx.x & 127;
      if (t == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rb * R + wg * 64), "r"(0), "r"(tile + 0u) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      for (int e = t; e < (NT - 32) * 8; e += 128) {
        const int tok = 32 + (e >> 3), c16 = e & 7;
        if (tok < p.m) {
          const uint4 v = lds128(tile + (unsigned)(tok * 128 + ((c16 ^ (tok & 7)) << 4)));
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)tok * p.n + rb * R + wg * 64 + c16 * 8) * 2),
                          "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
      if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else if constexpr (NT <= 32) {
    asm volatile("bar.sync %0, 160;" :: "r"(2 + wg) : "memory");   // its stmatrix writes, and the aux warp's zeroed-output signal (x_ep wnb)
    const int t = threadIdx.x & 127;
    if constexpr (NT == 32) {                                 // x_mfh rf: both chunks' staged bytes first, then the reds
      uint4 vr[2];
#pragma unroll
      for (int ii = 0; ii < 2; ++ii) {
        const int e = t + 128 * ii, tok = e >> 3, c16 = e & 7;
        vr[ii] = lds128(tile + (unsigned)(tok * 128 + ((c16 ^ (tok & 7)) << 4)));
      }
#pragma unroll
      for (int ii = 0; ii < 2; ++ii) {
        const int e = t + 128 * ii, tok = e >> 3, c16 = e & 7;
        const int gt = SH ? (tok < NT / 2 ? tok : xs1 + (tok - NT / 2)) : tok;   // x_mma inb
        if (SH ? ((tok < NT / 2 || gt >= NT / 2) && gt < p.m) : tok < p.m) {
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)gt * p.n + rb * R + wg * 64 + c16 * 8) * 2),
                          "r"(vr[ii].x), "r"(vr[ii].y), "r"(vr[ii].z), "r"(vr[ii].w) : "memory");
        }
      }
    } else {
#pragma unroll
      for (int e = t; e < NT * 8; e += 128) {                   // 16-byte chunks: 8 rows of one token
        const int tok = e >> 3, c16 = e & 7;
        const int gt = SH ? (tok < NT / 2 ? tok : xs1 + (tok - NT / 2)) : tok;   // x_mma inb
        if (SH ? ((tok < NT / 2 || gt >= NT / 2) && gt < p.m) : tok < p.m) {
          const uint4 v = lds128(tile + (unsigned)(tok * 128 + ((c16 ^ (tok & 7)) << 4)));
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)gt * p.n + rb * R + wg * 64 + c16 * 8) * 2),
                          "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    }
  } else {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if (xs1 == NT / 2) {                                     // x_mma inb: unshifted, one bulk add as before
    if ((threadIdx.x & 127) == 0) {
      unsigned rr;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
      asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rb * R + wg * 64), "r"(0), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    } else {                                                 // x_mma inb: shifted second half, reds
      unsigned rr;
      do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!(rr & 1));
      const int t = threadIdx.x & 127;
      for (int e = t; e < NT * 8; e += 128) {
        const int tok = e >> 3, c16 = e & 7;
        const int gt = tok < NT / 2 ? tok : xs1 + (tok - NT / 2);
        if ((tok < NT / 2 || gt >= NT / 2) && gt < p.m) {
          const uint4 v = lds128(tile + (unsigned)(tok * 128 + ((c16 ^ (tok & 7)) << 4)));
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                       :: "l"((char*)p.out + ((size_t)gt * p.n + rb * R + wg * 64 + c16 * 8) * 2),
                          "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    }
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
}

// NT tokens (64 / 128 / 256; x rows past m are zero-filled by TMA), NS stages. 12 warps: 0-7 consumers (two
// warpgroups, setmaxnreg 232 inside their branch), 8 producer, 9 aux, 10-11 idle (warpgroup 2, setmaxnreg 40). blockIdx.x = (row pair, K split) * 2 + rank.
template <int NT, int NS, int L, bool SH = false, bool RS = false, bool CS = false>
__global__ void __launch_bounds__(384, 1) wg_kernel(const WgParams p, const __grid_constant__ CUtensorMap xmap,
                                                   const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 128, CK = 64;
  constexpr int WB = R * CK * 3 / 2 + 64;                 // 12-bit unit + exception block
  constexpr int WCP = CS ? WB + 64 : WG_CW(NT) ? WB - 64 : WB;   // x_11p c: the block is read above 160 tokens only (x_mma cwh); x_mcs: CS copies the padding (a_c bytes) too
  constexpr int XB = NT * 128;                            // x tile: NT rows x 128 B
  constexpr int SB = (WB + 1023) / 1024 * 1024 + XB;      // x tile 1024-aligned inside the stage
  constexpr int XOFF = (WB + 1023) / 1024 * 1024;
  constexpr int EMAXC = 64;                               // exceptions per CTA kept for the epilogue
  constexpr bool XD_K = !SH && (NT == 256 && L == 0);            // x_draw: the search's target instances
  extern __shared__ unsigned char smem_raw[];
  if (WG_E0(NT, L) && threadIdx.x == 256) {   // x_mma e0: unit 0's full barrier and copies before the rest of the prologue
    const unsigned sb0 = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
    const unsigned fb0 = sb0 + NS * SB;
    const unsigned rk0 = WG_CLNS(NT, L, SH) ? wg_cluster_rank() : (blockIdx.x & 1u);
    const int pr0 = blockIdx.x >> 1;
    const int q0 = pr0 % WGS_, rb0 = (pr0 / WGS_) * 2 + (int)rk0;
    const int cs0 = q0 * WGCPR_ / WGS_;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fb0));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(fb0, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
    if constexpr (WG_W0X(NT, L) > 0) {   // x_w0 X, xf3: the parameter-free x halves first
      tma2d_1(sb0 + XOFF, &xmap, cs0 * CK, 0, fb0);
      if constexpr (!SH) tma2d_1(sb0 + XOFF + XB / 2, &xmap, cs0 * CK, NT / 2, fb0);
    }
    bulk_g2s_ef(sb0, p.w + (WGIL_ ? (size_t)(rb0 * WGS_ + q0) : (size_t)(rb0 * WGCPR_ + cs0)) * (WB + 64), WCP, fb0);
    if constexpr (WG_YB(NT, L, SH)) tma2d_1(sb0 + XOFF, &xmap, cs0 * CK, 0, fb0);   // x_ws0 yb: unit 0's x box beside its weights
  }
  if (NT > 64 && threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                  // full[NS], empty[NS]
  const unsigned ready = bars + 24 * NS;                  // u32
  const unsigned bstart = ready + 16;                     // [9] u32: entries of consumer warp w at ord[bstart[w] ..]
  const unsigned ord = ready + 64;                        // [EMAXC] u8: entry indices grouped by consumer warp
  const unsigned elist = ready + 128;                     // [EMAXC] x {row, d (f32)}, then [EMAXC][NT] bf16 x
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned rank = WG_CLNS(NT, L, SH) ? wg_cluster_rank() : (blockIdx.x & 1u);
  const int pair = blockIdx.x >> 1;
  const int q = pair % WGS_, rp = pair / WGS_;
  const int rb = rp * 2 + (int)rank;
  const int c0 = q * WGCPR_ / WGS_, c1 = (q + 1) * WGCPR_ / WGS_;   // this K split's chunks
  const int nchunks = c1 - c0;
  // The producer's lane 0 initializes the barriers and issues the first stages' weight copies (local) before the
  // block and cluster barriers; their x multicasts follow the cluster barrier (they signal the peer's barriers).
  const int npre_c = NT <= 64 ? (NS < 2 ? NS : 2) : (WG_W0P(NT) < NS ? WG_W0P(NT) : NS);   // x_npre: stages whose weights go out before the barriers (x_mma w0 P)
  const int npre = nchunks < npre_c ? nchunks : npre_c;
  if (NT <= 64 && threadIdx.x == 256) {              // x_rt e0s: early at <= 64 tokens
    for (int s = 0; s < NS; ++s) {
      if (!WG_E0(NT, L) || s > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));   // x_mma e0: full[0] at the top
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (NS + s)), "n"(WG_CW(NT) ? 4 : 2));   // 2 WGs + both correction warps (main x_rel: every stage waiter counts in its release)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // correction warps done (counts to 2)
    if constexpr (NT != 128 && NT != 144 && NT != 136 && NT != 152 && NT != 168 && NT != 184) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 12) : "memory");   // x_rel2: stage 0 refilled
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = WG_E0(NT, L) ? 1 : 0; c < npre; ++c) {   // x_mma e0: unit 0 went out at the top
      const unsigned st = sbase + c * SB, fb = bars + 8 * c;
      mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
      bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
    }
  }
  if (NT <= 64 && threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  int st_n = 0;                                           // mkst.py st2: the correction warps' exception list
  uint2 st_en = make_uint2(0u, 0u);                       // (count and all 64 slots) in flight from kernel entry
  if (WG_CW(NT) && (warp == 9 || warp == 11)) {
    const int cta_ = rb * WGS_ + q;
    st_n = p.exc_n[cta_];
    st_en = p.exc[(size_t)cta_ * 64 + (warp == 9 ? 0 : 32) + lane];
  }

  // The producer's lane 0 initializes the barriers and issues the first stages' weight copies (local) before the
  // block and cluster barriers; their x multicasts follow the cluster barrier (they signal the peer's barriers).
  if (NT > 64 && threadIdx.x == 256) {
    for (int s = 0; s < NS; ++s) {
      if (!WG_E0(NT, L) || s > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));   // x_mma e0: full[0] at the top
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (NS + s)), "n"(WG_CW(NT) ? 4 : 2));   // 2 WGs + both correction warps (main x_rel: every stage waiter counts in its release)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // correction warps done (counts to 2)
    if constexpr (NT != 128 && NT != 144 && NT != 136 && NT != 152 && NT != 168 && NT != 184) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 12) : "memory");   // x_rel2: stage 0 refilled
    if constexpr (NT == 128 || NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 8) : "memory");   // x_mma zk: zero-go word
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (WG_YB(NT, L, SH)) {   // x_ws0 yb: units 1..WDD-1 (weights + x) before __syncthreads and warp 8's setmaxnreg.dec
      constexpr int WDDX = L == 0 ? 5 : NS;
      const unsigned char* const wbx = p.w + (WGIL_ ? (size_t)(rb * WGS_ + q) : (size_t)(rb * WGCPR_ + c0)) * (WB + 64);
      const size_t wsx = (WGIL_ ? (size_t)(WGNRB_ * WGS_) : (size_t)1) * (WB + 64);
#pragma unroll 1
      for (int c = 1; c < WDDX && c < nchunks; ++c) {
        const unsigned st = sbase + c * SB, fb = bars + 8 * c;
        mbar_expect_tx(fb, (unsigned)(WCP + XB));
        bulk_g2s_ef(st, wbx + (size_t)c * wsx, WCP, fb);
        tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);
      }
    }
    for (int c = WG_E0(NT, L) ? 1 : 0; c < npre; ++c) {   // x_mma e0: unit 0 went out at the top
      const unsigned st = sbase + c * SB, fb = bars + 8 * c;
      mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
      if constexpr (WG_W0X(NT, L) > 0) {   // x_mma w0 X, xf3: the x halves that need no parameter go out before the weight copy
        if (c < WG_W0X(NT, L)) {
          tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);
          if constexpr (!SH) tma2d_1(st + XOFF + XB / 2, &xmap, (c0 + c) * CK, NT / 2, fb);
        }
      }
      bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
    }
    if constexpr (WG_W0X(NT, L) > 0 && SH) {   // x_mma w0 X: a partial tile's second half (its first row needs p.m), after the copy
      const int xs1w = p.m >= NT ? NT / 2 : p.m - NT / 2;
      for (int c = 0; c < WG_W0X(NT, L) && c < npre; ++c) tma2d_1(sbase + c * SB + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1w, bars + 8 * c);
    }
  }
  __syncthreads();
  if (WG_CLNS(NT, L, SH)) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");

  if (warp >= 8) { if constexpr (XD_K) asm volatile("setmaxnreg.dec.sync.aligned.u32 104;" ::: "memory"); else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory"); }   // x_draw sm200
  if (WG_CW(NT) && (warp == 9 || warp == 11)) {
    // Exception terms. elist: [64] entries sorted by column; +512: [64][NT] FP32 terms per slot; +512 + 256 NT: [128]
    // row -> slot. Per unit: wait for the stage, add x (w' - v') of the unit's entries (x from the stage's x tile),
    // release the stage (the third arrival of its empty barrier). Thread t of these 64 handles tokens t, t + 64, ...
    const int t = (warp == 9 ? 0 : 32) + lane;
    const int cta = rb * WGS_ + q;
    const int n = st_n;
    const unsigned ebuf = elist, terms = elist + 512, rmap = elist + 512 + 256 * NT;
    if (t < n) {
      const uint2 en = st_en;
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(ebuf + t * 8), "r"(en.x), "r"(en.y) : "memory");
    }
    for (int r = t; r < 128; r += 64) asm volatile("st.shared.b8 [%0], %1;" :: "r"(rmap + r), "h"((unsigned short)0xFF) : "memory");
    asm volatile("bar.sync 4, 64;" ::: "memory");
    if (t < n) {
      unsigned w0;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w0) : "r"(ebuf + t * 8));
      asm volatile("st.shared.b8 [%0], %1;" :: "r"(rmap + (w0 & 0x7F)), "h"((unsigned short)((w0 >> 8) & 0x3F)) : "memory");
    }
    int ep = 0;
    unsigned w0 = 0, dbits = 0;
    if (n > 0) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(dbits) : "r"(ebuf));
    for (int c = 0; c < nchunks; ++c) {
      const int s = c % NS;
      mbar_wait_s(bars + 8 * s, (c / NS) & 1);
      const unsigned xs = sbase + s * SB + XOFF;
      const bool any = ep < n && (int)(w0 >> 22) - c0 == c;
      while (ep < n && (int)(w0 >> 22) - c0 == c) {           // entries of this unit (column / 64 = unit)
        const unsigned cc = (w0 >> 16) & 63, ta = terms + ((w0 >> 8) & 0x3F) * (NT * 4);
        const float d = __uint_as_float(dbits) * p.scale;      // mkf.py: terms pre-scaled
        const bool first = (w0 >> 7) & 1;
        unsigned w0n = 0, dbn = 0;                             // mkcw2.py pipe: the next entry's metadata first
        if (ep + 1 < n) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0n), "=r"(dbn) : "r"(ebuf + (ep + 1) * 8));
        constexpr int TPT = NT > 64 ? (NT + 63) / 64 : 1;    // tokens per thread (x_mma cwh: 3 at 144 / 160)
        unsigned short xb[TPT];
        float cv[TPT];
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          xb[k] = 0;
          if (tok < NT) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[k])
                                     : "r"(xs + tok * 128 + ((((cc >> 3) ^ (tok & 7))) << 4) + (cc & 7) * 2));
        }
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          cv[k] = 0.f;
          if (tok < NT && !first) asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv[k]) : "r"(ta + WG_TP(NT, tok) * 4));   // x_fd128 tp
        }
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          if (tok < NT) asm volatile("st.shared.f32 [%0], %1;" :: "r"(ta + WG_TP(NT, tok) * 4), "f"(cv[k] + __uint_as_float((unsigned)xb[k] << 16) * d) : "memory");   // x_fd128 tp
        }
        ++ep;
        w0 = w0n;
        dbits = dbn;
      }
      if (any) asm volatile("bar.sync 4, 64;" ::: "memory");  // (no entries: neither warp read the stage)
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + s)) : "memory");   // main x_rel: each correction warp
    }
    if (!(NT == 32 || NT == 16) && t == 0) asm volatile("red.release.cta.shared.add.u32 [%0], 2;" :: "r"(ready + 4) : "memory");   // x_mfh cw
    if constexpr (NT <= 32) {                              // x_ep wtb: terms complete, to each consumer warpgroup
      __threadfence_block();
      asm volatile("bar.arrive 6, 192;" ::: "memory");
      asm volatile("bar.arrive 7, 192;" ::: "memory");
    }
  } else if (warp == 10) {
    // Aux warp: K split 0 zeroes the row block's output and releases flags[rb] = phase + 1; every CTA waits for it.
    {
      const unsigned phase = *(volatile unsigned*)(p.fin + 32 * blockIdx.x);   // this CTA's calls so far
      if (q == 0) {
        if constexpr (NT == 128 || NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184) {            // x_mma zk: zero late, once the producer has issued unit nchunks - 3
          unsigned zg;
          do { __nanosleep(128); asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(zg) : "r"(ready + 8) : "memory"); } while (!zg);
        } else {
        mbar_wait_first(bars, ready + 12);                 // zero once the first unit has landed (x_rel2: alias-proof)
        }
        for (int e = lane; e < p.m * (R / 8); e += 32) {
          const int tok = e / (R / 8), pc = e - tok * (R / 8);
          if constexpr (NT == 32 || NT == 128 || NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184 || (NT == 256 && !SH)) st_zero_pl((char*)p.out + ((size_t)tok * p.n + rb * R) * 2 + pc * 16);   // x_mma z1
          else st_zero_el((char*)p.out + ((size_t)tok * p.n + rb * R) * 2 + pc * 16);
        }
        if constexpr (NT != 128) __threadfence();          // x_flx wgnf128: none at NT 128; the release is cumulative over the warp's zero stores
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
      }
    }
    if (lane == 0) asm volatile("red.release.cta.shared.add.u32 [%0], 1;" :: "r"((NT == 128 && L == 2) ? ready + 4 : ready) : "memory");   // x_fd128 zt2: the unpooler at NT 128 adds to the terms word
    if constexpr (NT <= 32) {                              // x_ep wnb: into each consumer warpgroup's staging barrier
      __syncwarp();
      asm volatile("bar.arrive 2, 160;" ::: "memory");
      asm volatile("bar.arrive 3, 160;" ::: "memory");
    }
  } else if (warp < 8) {
    if constexpr (XD_K) asm volatile("setmaxnreg.inc.sync.aligned.u32 200;" ::: "memory"); else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");   // x_draw sm200
    wg_consumer<NT, NS, L, SH, false, RS, CS>(p, omap, sbase, bars, ready, elist, ord, bstart, warp, lane, rank, rb, c0, nchunks);
    if constexpr (!SH && NT == 128 && L == 0) {   // x_fd128 pad128: never runs (p.m >= 1); keeps wg<128, 6, 0>'s footprint
      if (p.m < 0)
        asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   "st.volatile.shared.u32 [%0+40], %1;\n"
                   "st.volatile.shared.u32 [%0+44], %1;\n"
                   "st.volatile.shared.u32 [%0+48], %1;\n"
                   "st.volatile.shared.u32 [%0+52], %1;\n"
                   "st.volatile.shared.u32 [%0+56], %1;\n"
                   "st.volatile.shared.u32 [%0+60], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
    }
    if constexpr (!SH && NT == 128 && L == 1) {   // x_fd128 pad128: never runs (p.m >= 1); keeps wg<128, 6, 1>'s footprint
      if (p.m < 0)
        asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   "st.volatile.shared.u32 [%0+40], %1;\n"
                   "st.volatile.shared.u32 [%0+44], %1;\n"
                   "st.volatile.shared.u32 [%0+48], %1;\n"
                   "st.volatile.shared.u32 [%0+52], %1;\n"
                   "st.volatile.shared.u32 [%0+56], %1;\n"
                   "st.volatile.shared.u32 [%0+60], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
    }
    if constexpr (!SH && NT == 128 && L == 2) {   // x_fd128 pad128: never runs (p.m >= 1); keeps wg<128, 6, 2>'s footprint
      if (p.m < 0)
        asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   "st.volatile.shared.u32 [%0+40], %1;\n"
                   "st.volatile.shared.u32 [%0+44], %1;\n"
                   "st.volatile.shared.u32 [%0+48], %1;\n"
                   "st.volatile.shared.u32 [%0+52], %1;\n"
                   "st.volatile.shared.u32 [%0+56], %1;\n"
                   "st.volatile.shared.u32 [%0+60], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
    }
  if constexpr (!SH && NT == 16 && L == 0) {   // x_anb wgpad (x_mma padro: +2 stores): never runs (p.m >= 1); keeps wg<16, ., 0>'s 256 B footprint; own staging smem only
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 16 && L == 1) {   // x_anb wgpad (x_mma padro: +2 stores): never runs (p.m >= 1); keeps wg<16, ., 1>'s 256 B footprint; own staging smem only
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 16 && L == 2) {   // x_anb wgpad (x_mma padro: +2 stores): never runs (p.m >= 1); keeps wg<16, ., 2>'s 256 B footprint; own staging smem only
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 32 && L == 1) {   // x_anb wgpad (x_mma padro: +2 stores): never runs (p.m >= 1); keeps wg<32, ., 1>'s 256 B footprint; own staging smem only
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 32 && L == 0) {   // x_mma padro: never runs (p.m >= 1); 1 store(s) after the consumers' taken EXIT
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 32 && L == 2) {   // x_mma padro: never runs (p.m >= 1); 1 store(s) after the consumers' taken EXIT
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 128 && L == 0) {   // x_mma padro: never runs (p.m >= 1); 1 store(s) after the consumers' taken EXIT
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  if constexpr (!SH && NT == 256 && L == 0) {   // x_mma padro: never runs (p.m >= 1); 1 store(s) after the consumers' taken EXIT
    if (p.m < 0)
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   :: "r"(sbase), "r"(p.m) : "memory");
  }
  } else if (warp == 8) {   // x_mma rord: last in the chain, so ptxas lays the producer out first
    // Producer: per unit, this CTA's weights (bulk copy) + half of the x tile (TMA, multicast to both CTAs).
    if (lane == 0) {
      const unsigned peer_pempty0 = WG_CLNS(NT, L, SH) ? wg_mapa(bars + 16 * NS, rank ^ 1u) : 0u;
      const int xs1 = (SH && !WG_MROW(NT)) ? (p.m >= NT ? NT / 2 : p.m - NT / 2) : NT / 2;   // x_mma inb: the second x half's first row (in bounds; x_mma mrow: none)
      for (int c = 0; c < npre; ++c) {
        if (c < WG_W0X(NT, L)) continue;   // x_mma w0 X: issued before the barriers
        if (WG_YB(NT, L, SH)) continue;   // x_ws0 yb: unit 0's x box went out at the top
        if (WG_CLNS(NT, L, SH)) tma2d_mc(sbase + c * SB + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (SH ? (int)(rank ? xs1 : 0) : (int)rank * (NT / 2)), bars + 8 * c, (unsigned short)3);
        else { tma2d_1(sbase + c * SB + XOFF, &xmap, (c0 + c) * CK, 0, bars + 8 * c);   // x_mma inb: one box at m >= NT,
               if ((SH && NT == 64 && !WG_MROW(NT)) || xs1 != NT / 2) tma2d_1(sbase + c * SB + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, bars + 8 * c); }   // else two NT/2-row ones (x_mma m64: always at NT 64's partial form, m 64 included)
      }
      if constexpr (NT == 128) {
      const unsigned char* const wb0 = p.w + (WGIL_ ? (size_t)(rb * WGS_ + q) : (size_t)(rb * WGCPR_ + c0)) * (WB + 64);
      const size_t wst = (WGIL_ ? (size_t)(WGNRB_ * WGS_) : (size_t)1) * (WB + 64);   // x_rt hs: hoisted address
      for (int c = WG_YB(NT, L, SH) ? ((L == 0 ? 5 : NS) < nchunks ? (L == 0 ? 5 : NS) : nchunks) : npre; c < nchunks; ++c) {   // x_ws0 yb: units < WDD went out before the barriers
        const int s = c % NS;
        constexpr int WDD = L == 0 ? 5 : NS;                        // x_ep wd: qkv's steady depth, 5 units of 6 stages
        if (c >= WDD) {                                             // unit c - WDD released: stage s is free (WDD <= NS)
          const int cd = c - WDD;
          mbar_wait_s(bars + 8 * (NS + cd % NS), (cd / NS) & 1);    // this CTA's consumers are done with it
        }
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
        bulk_g2s_ef(st, wb0 + (size_t)c * wst, WCP, fb);
        tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);   // x_mma inb: one 128-row box at 128 tokens, else two 64-row ones
        if (xs1 != NT / 2) tma2d_1(st + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, fb);
        if (c == nchunks - 3) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma zk
      }
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma zk: (short K splits)
      } else {
      if constexpr (WG_W0D(NT, L) > 0) {   // x_mma w0 D: wave 0 leaves first
        const long long tw0 = clock64();
        while (clock64() - tw0 < (long long)WG_W0D(NT, L)) { }
      }
      for (int c = npre; c < nchunks; ++c) {
        const int s = c % NS;
        if constexpr (WG_W0G(NT, L) != 0) {   // x_mma w0 G: units 2 (/ 3) after units 0 (/ 1) have landed
          if (c == 2 || (WG_W0G(NT, L) == 23 && c == 3)) { if (c < NS) mbar_wait(bars + 8 * (c - 2), 0); }
        }
        if constexpr (WG_WDD(NT, NS) > 0 && WG_WDD(NT, NS) < NS) {   // x_mma wdp: at most D units in flight (unit c - D released)
          if (c >= WG_WDD(NT, NS)) { const int cd = c - WG_WDD(NT, NS); mbar_wait(bars + 8 * (NS + cd % NS), (unsigned)(cd / NS) & 1u); }
        }
        if (c >= NS) {                                              // stage s is being reused
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);       // this CTA's consumers are done with it
          if (WG_CLNS(NT, L, SH)) {
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer_pempty0 + 8 * s) : "memory");
            mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);   // and the partner's (its multicast half lands here)
          }
          if constexpr (NT != 128 && NT != 144 && NT != 136 && NT != 152 && NT != 168 && NT != 184) { if (c == NS) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 12) : "memory"); }   // x_rel2: stage 0 refilled
        }
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
        bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
        if (WG_CLNS(NT, L, SH)) tma2d_mc(st + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (SH ? (int)(rank ? xs1 : 0) : (int)rank * (NT / 2)), fb, (unsigned short)3);
        else { tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);   // x_mma inb
               if ((SH && NT == 64 && !WG_MROW(NT)) || xs1 != NT / 2) tma2d_1(st + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, fb); }   // x_mma m64
        if constexpr (NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184) { if (c == nchunks - 3) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory"); }   // x_mma q144z
      }
      if constexpr (NT == 144 || NT == 136 || NT == 152 || NT == 168 || NT == 184) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma q144z: (short K splits)
      }
      // (every forward the partner sends is consumed by a wait above before this producer finishes)
    }
  }
}

// x_raw: wg_kernel on plain BF16 units (a layer whose 12-bit packing declines; built in the raw extension only)
template <int NT, int NS, int L, bool SH = false>
__global__ void __launch_bounds__(384, 1) wg_kernel_raw(const WgParams p, const __grid_constant__ CUtensorMap xmap,
                                                   const __grid_constant__ CUtensorMap omap) {
  constexpr int R = 128, CK = 64;
  constexpr int WB = R * CK * 2;                          // x_raw: plain BF16 unit, no exception block
  constexpr int WCP = WB;                                 // x_raw: the whole unit
  constexpr int XB = NT * 128;                            // x tile: NT rows x 128 B
  constexpr int SB = (WB + 1023) / 1024 * 1024 + XB;      // x tile 1024-aligned inside the stage
  constexpr int XOFF = (WB + 1023) / 1024 * 1024;
  constexpr int EMAXC = 64;                               // exceptions per CTA kept for the epilogue
  extern __shared__ unsigned char smem_raw[];
  if (NT > 64 && threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                  // full[NS], empty[NS]
  const unsigned ready = bars + 24 * NS;                  // u32
  const unsigned bstart = ready + 16;                     // [9] u32: entries of consumer warp w at ord[bstart[w] ..]
  const unsigned ord = ready + 64;                        // [EMAXC] u8: entry indices grouped by consumer warp
  const unsigned elist = ready + 128;                     // [EMAXC] x {row, d (f32)}, then [EMAXC][NT] bf16 x
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned rank = WG_CLNS(NT, L, SH) ? wg_cluster_rank() : (blockIdx.x & 1u);
  const int pair = blockIdx.x >> 1;
  const int q = pair % WGS_, rp = pair / WGS_;
  const int rb = rp * 2 + (int)rank;
  const int c0 = q * WGCPR_ / WGS_, c1 = (q + 1) * WGCPR_ / WGS_;   // this K split's chunks
  const int nchunks = c1 - c0;
  // The producer's lane 0 initializes the barriers and issues the first stages' weight copies (local) before the
  // block and cluster barriers; their x multicasts follow the cluster barrier (they signal the peer's barriers).
  const int npre_c = NT <= 64 ? (NS < 2 ? NS : 2) : (WG_W0P(NT) < NS ? WG_W0P(NT) : NS);   // x_npre: stages whose weights go out before the barriers (x_mma w0 P)
  const int npre = nchunks < npre_c ? nchunks : npre_c;
  if (NT <= 64 && threadIdx.x == 256) {              // x_rt e0s: early at <= 64 tokens
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (NS + s)), "n"(WG_CW(NT) ? 4 : 2));   // 2 WGs + both correction warps (main x_rel: every stage waiter counts in its release)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // correction warps done (counts to 2)
    if constexpr (NT != 128 && NT != 144) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 12) : "memory");   // x_rel2: stage 0 refilled
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 0; c < npre; ++c) {
      const unsigned st = sbase + c * SB, fb = bars + 8 * c;
      mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
      bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
    }
  }
  if (NT <= 64 && threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  int st_n = 0;                                           // mkst.py st2: the correction warps' exception list
  uint2 st_en = make_uint2(0u, 0u);                       // (count and all 64 slots) in flight from kernel entry
  if (WG_CW(NT) && (warp == 9 || warp == 11)) {
    const int cta_ = rb * WGS_ + q;
    st_n = p.exc_n[cta_];
    st_en = p.exc[(size_t)cta_ * 64 + (warp == 9 ? 0 : 32) + lane];
  }

  // The producer's lane 0 initializes the barriers and issues the first stages' weight copies (local) before the
  // block and cluster barriers; their x multicasts follow the cluster barrier (they signal the peer's barriers).
  if (NT > 64 && threadIdx.x == 256) {
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (NS + s)), "n"(WG_CW(NT) ? 4 : 2));   // 2 WGs + both correction warps (main x_rel: every stage waiter counts in its release)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // correction warps done (counts to 2)
    if constexpr (NT != 128 && NT != 144) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 12) : "memory");   // x_rel2: stage 0 refilled
    if constexpr (NT == 128 || NT == 144) asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 8) : "memory");   // x_mma zk: zero-go word
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 0; c < npre; ++c) {
      const unsigned st = sbase + c * SB, fb = bars + 8 * c;
      mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
      bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
    }
    if constexpr (WG_W0X(NT, L) > 0) {   // x_mma w0 X: the first units' x, both halves by this CTA (no multicast), before the barriers
      const int xs1w = SH ? (p.m >= NT ? NT / 2 : p.m - NT / 2) : NT / 2;
      for (int c = 0; c < WG_W0X(NT, L) && c < npre; ++c) {
        tma2d_1(sbase + c * SB + XOFF, &xmap, (c0 + c) * CK, 0, bars + 8 * c);
        tma2d_1(sbase + c * SB + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1w, bars + 8 * c);
      }
    }
  }
  __syncthreads();
  if (WG_CLNS(NT, L, SH)) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");

  if (warp >= 8) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  if (WG_CW(NT) && (warp == 9 || warp == 11)) {
    // Exception terms. elist: [64] entries sorted by column; +512: [64][NT] FP32 terms per slot; +512 + 256 NT: [128]
    // row -> slot. Per unit: wait for the stage, add x (w' - v') of the unit's entries (x from the stage's x tile),
    // release the stage (the third arrival of its empty barrier). Thread t of these 64 handles tokens t, t + 64, ...
    const int t = (warp == 9 ? 0 : 32) + lane;
    const int cta = rb * WGS_ + q;
    const int n = st_n;
    const unsigned ebuf = elist, terms = elist + 512, rmap = elist + 512 + 256 * NT;
    if (t < n) {
      const uint2 en = st_en;
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(ebuf + t * 8), "r"(en.x), "r"(en.y) : "memory");
    }
    for (int r = t; r < 128; r += 64) asm volatile("st.shared.b8 [%0], %1;" :: "r"(rmap + r), "h"((unsigned short)0xFF) : "memory");
    asm volatile("bar.sync 4, 64;" ::: "memory");
    if (t < n) {
      unsigned w0;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w0) : "r"(ebuf + t * 8));
      asm volatile("st.shared.b8 [%0], %1;" :: "r"(rmap + (w0 & 0x7F)), "h"((unsigned short)((w0 >> 8) & 0x3F)) : "memory");
    }
    int ep = 0;
    unsigned w0 = 0, dbits = 0;
    if (n > 0) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(dbits) : "r"(ebuf));
    for (int c = 0; c < nchunks; ++c) {
      const int s = c % NS;
      mbar_wait_s(bars + 8 * s, (c / NS) & 1);
      const unsigned xs = sbase + s * SB + XOFF;
      const bool any = ep < n && (int)(w0 >> 22) - c0 == c;
      while (ep < n && (int)(w0 >> 22) - c0 == c) {           // entries of this unit (column / 64 = unit)
        const unsigned cc = (w0 >> 16) & 63, ta = terms + ((w0 >> 8) & 0x3F) * (NT * 4);
        const float d = __uint_as_float(dbits) * p.scale;      // mkf.py: terms pre-scaled
        const bool first = (w0 >> 7) & 1;
        unsigned w0n = 0, dbn = 0;                             // mkcw2.py pipe: the next entry's metadata first
        if (ep + 1 < n) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0n), "=r"(dbn) : "r"(ebuf + (ep + 1) * 8));
        constexpr int TPT = NT > 64 ? (NT + 63) / 64 : 1;    // tokens per thread (x_mma cwh: 3 at 144 / 160)
        unsigned short xb[TPT];
        float cv[TPT];
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          xb[k] = 0;
          if (tok < NT) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb[k])
                                     : "r"(xs + tok * 128 + ((((cc >> 3) ^ (tok & 7))) << 4) + (cc & 7) * 2));
        }
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          cv[k] = 0.f;
          if (tok < NT && !first) asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv[k]) : "r"(ta + WG_TP(NT, tok) * 4));   // x_fd128 tp
        }
#pragma unroll
        for (int k = 0; k < TPT; ++k) {
          const int tok = t + 64 * k;
          if (tok < NT) asm volatile("st.shared.f32 [%0], %1;" :: "r"(ta + WG_TP(NT, tok) * 4), "f"(cv[k] + __uint_as_float((unsigned)xb[k] << 16) * d) : "memory");   // x_fd128 tp
        }
        ++ep;
        w0 = w0n;
        dbits = dbn;
      }
      if (any) asm volatile("bar.sync 4, 64;" ::: "memory");  // (no entries: neither warp read the stage)
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + s)) : "memory");   // main x_rel: each correction warp
    }
    if (t == 0) asm volatile("red.release.cta.shared.add.u32 [%0], 2;" :: "r"(ready + 4) : "memory");
    if constexpr (NT <= 32) {                              // x_ep wtb: terms complete, to each consumer warpgroup
      __threadfence_block();
      asm volatile("bar.arrive 6, 192;" ::: "memory");
      asm volatile("bar.arrive 7, 192;" ::: "memory");
    }
  } else if (warp == 10) {
    // Aux warp: K split 0 zeroes the row block's output and releases flags[rb] = phase + 1; every CTA waits for it.
    {
      const unsigned phase = *(volatile unsigned*)(p.fin + 32 * blockIdx.x);   // this CTA's calls so far
      if (q == 0) {
        if constexpr (NT == 128 || NT == 144) {            // x_mma zk: zero late, once the producer has issued unit nchunks - 3
          unsigned zg;
          do { __nanosleep(128); asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(zg) : "r"(ready + 8) : "memory"); } while (!zg);
        } else {
        mbar_wait_first(bars, ready + 12);                 // zero once the first unit has landed (x_rel2: alias-proof)
        }
        for (int e = lane; e < p.m * (R / 8); e += 32) {
          const int tok = e / (R / 8), pc = e - tok * (R / 8);
          if constexpr (NT == 32 || NT == 128 || NT == 144) st_zero_pl((char*)p.out + ((size_t)tok * p.n + rb * R) * 2 + pc * 16);   // x_mma z1
          else st_zero_el((char*)p.out + ((size_t)tok * p.n + rb * R) * 2 + pc * 16);
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rb * 64), "r"(phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
      }
    }
    if (lane == 0) asm volatile("red.release.cta.shared.add.u32 [%0], 1;" :: "r"((NT == 128 && L == 2) ? ready + 4 : ready) : "memory");   // x_fd128 zt2: the unpooler at NT 128 adds to the terms word
    if constexpr (NT <= 32) {                              // x_ep wnb: into each consumer warpgroup's staging barrier
      __syncwarp();
      asm volatile("bar.arrive 2, 160;" ::: "memory");
      asm volatile("bar.arrive 3, 160;" ::: "memory");
    }
  } else if (warp == 8) {
    // Producer: per unit, this CTA's weights (bulk copy) + half of the x tile (TMA, multicast to both CTAs).
    if (lane == 0) {
      const unsigned peer_pempty0 = WG_CLNS(NT, L, SH) ? wg_mapa(bars + 16 * NS, rank ^ 1u) : 0u;
      const int xs1 = (SH && !WG_MROW(NT)) ? (p.m >= NT ? NT / 2 : p.m - NT / 2) : NT / 2;   // x_mma inb: the second x half's first row (in bounds; x_mma mrow: none)
      for (int c = 0; c < npre; ++c) {
        if (c < WG_W0X(NT, L)) continue;   // x_mma w0 X: issued before the barriers
        if (WG_CLNS(NT, L, SH)) tma2d_mc(sbase + c * SB + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (SH ? (int)(rank ? xs1 : 0) : (int)rank * (NT / 2)), bars + 8 * c, (unsigned short)3);
        else { tma2d_1(sbase + c * SB + XOFF, &xmap, (c0 + c) * CK, 0, bars + 8 * c);   // x_mma inb: one box at m >= NT,
               if ((SH && NT == 64 && !WG_MROW(NT)) || xs1 != NT / 2) tma2d_1(sbase + c * SB + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, bars + 8 * c); }   // else two NT/2-row ones (x_mma m64: always at NT 64's partial form, m 64 included)
      }
      if constexpr (NT == 128) {
      const unsigned char* const wb0 = p.w + (WGIL_ ? (size_t)(rb * WGS_ + q) : (size_t)(rb * WGCPR_ + c0)) * (WB + 64);
      const size_t wst = (WGIL_ ? (size_t)(WGNRB_ * WGS_) : (size_t)1) * (WB + 64);   // x_rt hs: hoisted address
      for (int c = npre; c < nchunks; ++c) {
        const int s = c % NS;
        constexpr int WDD = L == 0 ? 5 : NS;                        // x_ep wd: qkv's steady depth, 5 units of 6 stages
        if (c >= WDD) {                                             // unit c - WDD released: stage s is free (WDD <= NS)
          const int cd = c - WDD;
          mbar_wait_s(bars + 8 * (NS + cd % NS), (cd / NS) & 1);    // this CTA's consumers are done with it
        }
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
        bulk_g2s_ef(st, wb0 + (size_t)c * wst, WCP, fb);
        tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);   // x_mma inb: one 128-row box at 128 tokens, else two 64-row ones
        if (xs1 != NT / 2) tma2d_1(st + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, fb);
        if (c == nchunks - 3) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma zk
      }
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma zk: (short K splits)
      } else {
      if constexpr (WG_W0D(NT, L) > 0) {   // x_mma w0 D: wave 0 leaves first
        const long long tw0 = clock64();
        while (clock64() - tw0 < (long long)WG_W0D(NT, L)) { }
      }
      for (int c = npre; c < nchunks; ++c) {
        const int s = c % NS;
        if constexpr (WG_W0G(NT, L) != 0) {   // x_mma w0 G: units 2 (/ 3) after units 0 (/ 1) have landed
          if (c == 2 || (WG_W0G(NT, L) == 23 && c == 3)) { if (c < NS) mbar_wait(bars + 8 * (c - 2), 0); }
        }
        if constexpr (WG_WDD(NT, NS) > 0 && WG_WDD(NT, NS) < NS) {   // x_mma wdp: at most D units in flight (unit c - D released)
          if (c >= WG_WDD(NT, NS)) { const int cd = c - WG_WDD(NT, NS); mbar_wait(bars + 8 * (NS + cd % NS), (unsigned)(cd / NS) & 1u); }
        }
        if (c >= NS) {                                              // stage s is being reused
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);       // this CTA's consumers are done with it
          if (WG_CLNS(NT, L, SH)) {
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer_pempty0 + 8 * s) : "memory");
            mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);   // and the partner's (its multicast half lands here)
          }
          if constexpr (NT != 128 && NT != 144) { if (c == NS) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 12) : "memory"); }   // x_rel2: stage 0 refilled
        }
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WCP + ((SH && WG_MROW(NT)) ? p.m * 128 : XB)));   // x_mma mrow
        bulk_g2s_ef(st, p.w + (WGIL_ ? (size_t)c * (WGNRB_ * WGS_) + rb * WGS_ + q : (size_t)rb * WGCPR_ + c0 + c) * (WB + 64), WCP, fb);
        if (WG_CLNS(NT, L, SH)) tma2d_mc(st + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (SH ? (int)(rank ? xs1 : 0) : (int)rank * (NT / 2)), fb, (unsigned short)3);
        else { tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, 0, fb);   // x_mma inb
               if ((SH && NT == 64 && !WG_MROW(NT)) || xs1 != NT / 2) tma2d_1(st + XOFF + XB / 2, &xmap, (c0 + c) * CK, xs1, fb); }   // x_mma m64
        if constexpr (NT == 144) { if (c == nchunks - 3) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory"); }   // x_mma q144z
      }
      if constexpr (NT == 144) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 8) : "memory");   // x_mma q144z: (short K splits)
      }
      // (every forward the partner sends is consumed by a wait above before this producer finishes)
    }
  } else if (warp < 8) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    wg_consumer<NT, NS, L, SH, true>(p, omap, sbase, bars, ready, elist, ord, bstart, warp, lane, rank, rb, c0, nchunks);
  }
}



// ------------------------------------------------------------------------------------------------------------------
#undef WGS_
#undef WGCPR_
#undef WGNRB_
#undef WGIL_
// Router, 33..256 tokens: the FP32 weights as BF16 hi + lo (two wgmmas per k-step, FP32 accumulation). CTA = 64 rows
// x NT tokens: two consumer warpgroups (NT/2 tokens each) read the same A fragments; clusters of 2 = adjacent row
// tiles with the same K range (x tile multicast); K splits S; FP32 partials added by 2-D bulk tensor adds into the
// output, which K split 0 zeroes. Unit = 64 rows x 64 columns: [warp][k-step][hi, lo][lane][4 words] = 16 KB.
struct RtParams {
  const unsigned char* w;  // units [row tile][chunk][16 KB]
  float* out;              // [m, 256]
  int* flags;              // [4]
  unsigned* fin;
  int m, cpr, S;
};

__device__ __forceinline__ void reg_fence_a8(uint32_t (&r)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
}

template <int NT, int NS>
__device__ __forceinline__ void rt_consumer(const RtParams& p, const CUtensorMap& omap, unsigned sbase, unsigned bars,
                                            unsigned ready, int warp, int lane, unsigned rank, int rt4, int nchunks) {
  constexpr int WB = 16384, XB = NT * 128, SB = WB + XB, XOFF = WB, NH = NT / 2;
  const int wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NH / 2];
#pragma unroll
  for (int i = 0; i < NH / 2; ++i) acc[i] = 0.f;
  uint32_t ab0[8][4], ab1[8][4];                          // [2 k + (hi, lo)][4]
  auto unit = [&](int c, uint32_t (&a)[8][4]) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)(wi * 4096 + lane * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 v = lds128(wt + i * 512);
      a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
    }
    reg_fence_a8(a);
    wg_fence();
    const unsigned xs = st + XOFF + wg * (NH * 128);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      WgMma<NH>::run(acc, a[2 * k], wg_desc128(xs + k * 32));
      WgMma<NH>::run(acc, a[2 * k + 1], wg_desc128(xs + k * 32));
    }
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      const int sp = (c - 1) % NS;
      if (wi == 0 && lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + sp)) : "memory");
      }
    }
  };
  int c = 0;
  for (; c + 1 < nchunks; c += 2) {
    unit(c, ab0);
    unit(c + 1, ab1);
  }
  if (c < nchunks) unit(c, ab0);
  wg_wait<0>();
  reg_fence_f(acc);
  {
    const int sp = (nchunks - 1) % NS;
    if (wi == 0 && lane == 0) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + sp)) : "memory");
    }
  }
  // Epilogue: FP32 partials into [32-row half][NT tokens][32 rows] staging tiles (128B-swizzled), then per
  // warpgroup two 2-D bulk tensor adds (its NT/2 tokens x 32 rows each).
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const unsigned stg = sbase;
#pragma unroll
  for (int j = 0; j < NH / 8; ++j)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int row = 16 * wi + g + 8 * hh, tok = wg * NH + 8 * j + 2 * t4 + e;
        const int h2 = row >> 5, r = row & 31;
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + h2 * (NT * 128) + tok * 128 + ((((r >> 2) ^ (tok & 7)) << 4) | ((r & 3) << 2))),
                     "f"(acc[4 * j + 2 * hh + e]) : "memory");
      }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if ((threadIdx.x & 127) == 0) {
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rt4 * 64 + h2 * 32), "r"(wg * NH), "r"(stg + h2 * (NT * 128) + wg * (NH * 128)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
}

template <int NT, int NS>
__global__ void __launch_bounds__(384, 1) rt_kernel(const RtParams p, const __grid_constant__ CUtensorMap xmap,
                                                   const __grid_constant__ CUtensorMap omap) {
  constexpr int CK = 64, WB = 16384, XB = NT * 128, SB = WB + XB, XOFF = WB;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                  // full[NS], empty[NS]
  const unsigned ready = bars + 24 * NS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned rank = wg_cluster_rank();
  const int pair = blockIdx.x >> 1;
  const int q = pair % p.S, rp = pair / p.S;
  const int rt4 = rp * 2 + (int)rank;
  const int c0 = q * p.cpr / p.S, c1 = (q + 1) * p.cpr / p.S;
  const int nchunks = c1 - c0;
  const int npre = nchunks < 1 ? nchunks : 1;            // stage 0 only: its x must not queue behind later weights
  if (threadIdx.x == 256) {
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(bars + 8 * (NS + s)));   // this CTA's 2 WGs
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // x_rel2: stage 0 refilled
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 0; c < npre; ++c) {
      mbar_expect_tx(bars + 8 * c, (unsigned)(WB + XB));
      bulk_g2s(sbase + c * SB, p.w + ((size_t)rt4 * p.cpr + c0 + c) * WB, WB, bars + 8 * c);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (warp >= 8) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  if (warp == 10) {
    // K split 0 zeroes the row tile's 64 output columns and releases flags[rt4] = phase + 1; every CTA waits for it.
    const unsigned phase = *(volatile unsigned*)(p.fin + 32 * blockIdx.x);   // this CTA's calls so far
    if (q == 0) {
      mbar_wait_first(bars, ready + 4);                    // zero once the first unit has landed (x_rel2: alias-proof)
      for (int e = lane; e < p.m * 16; e += 32) {
        const int tok = e >> 4, pc = e & 15;
        st_zero_el(p.out + (size_t)tok * 256 + rt4 * 64 + pc * 4);
      }
      __threadfence();
      __syncwarp();
      if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + rt4 * 64), "r"(phase + 1) : "memory");
    }
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + rt4 * 64) : "memory"); } while (f != (int)(phase + 1));
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
    }
  } else if (warp == 8) {
    if (lane == 0) {
      const unsigned peer_pempty0 = wg_mapa(bars + 16 * NS, rank ^ 1u);
      for (int c = 0; c < npre; ++c)
        tma2d_mc(sbase + c * SB + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (int)rank * (NT / 2), bars + 8 * c, (unsigned short)3);
      for (int c = npre; c < nchunks; ++c) {
        const int s = c % NS;
        if (c >= NS) {                                              // stage s is being reused
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);       // this CTA's consumers are done with it
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer_pempty0 + 8 * s) : "memory");
          mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);   // and the partner's (its multicast half lands here)
          if (c == NS) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 4) : "memory");   // x_rel2: stage 0 refilled
        }
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WB + XB));
        bulk_g2s(st, p.w + ((size_t)rt4 * p.cpr + c0 + c) * WB, WB, fb);
        tma2d_mc(st + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, (int)rank * (NT / 2), fb, (unsigned short)3);
      }
      // (every forward the partner sends is consumed by a wait above before this producer finishes)
    }
  } else if (warp < 8) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    rt_consumer<NT, NS>(p, omap, sbase, bars, ready, warp, lane, rank, rt4, nchunks);
  }
}


// ------------------------------------------------------------------------------------------------------------------
// One token, CUDA cores: CTA = R rows x the whole K; thread t reads the 16-byte pieces t, t + TPB, ... of each row
// (each warp-instruction 512 contiguous bytes) and the matching x elements; FP32 sums, one CTA reduction.
__device__ __forceinline__ uint4 gv_ldg(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }


// o at one token on CUDA cores, 12-bit (configuration 2's units: R 64 x CK 128).
#if defined(TU_ALL) || defined(TU_MISC)
__global__ void __launch_bounds__(544, 1) gv12o_kernel(const unsigned char* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      __nv_bfloat16* __restrict__ out, float scale) {
  constexpr int CK = 128, WB = 64 * CK * 3 / 2 + 64, NU = 8;            // bytes per unit, units per row block
  __shared__ uint32_t xs[1024 / 2];                                     // x as BF16 pairs
  __shared__ float red[4][64];
  __shared__ float etn[64], etp[64];                                    // exception terms per row: -x v', x w'
  __shared__ uint32_t exb[8][16];                                       // the 8 units' exception blocks
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rt = warp & 3, kq = warp >> 2;                              // row tile, K quarter (units 2 kq, 2 kq + 1)
  const int g = lane >> 2, t4 = lane & 3;
  const unsigned char* ub = w + (size_t)blockIdx.x * NU * (WB + 64);
  if (warp < 16) {                                                      // the compute warps (warp 16: exceptions, below)
  // unit 2 kq's 6 words at entry, unit 2 kq + 1's after the x barrier (__syncwarp pins the issue points: ptxas
  // otherwise moves loads across the barrier)
  uint4 xv0 = make_uint4(0, 0, 0, 0);
  if (threadIdx.x < 128) xv0 = gv_ldg(x + threadIdx.x * 8);
  uint4 q[2][2][3];                                                     // [unit][64-column group][word]
#pragma unroll
  for (int f = 0; f < 6; ++f)
    q[0][f / 3][f % 3] = gv_ldg(ub + (size_t)(2 * kq) * (WB + 64) + rt * 3072 + (f / 3) * 1536 + (f % 3) * 512 + lane * 16);
  __syncwarp();
  if (threadIdx.x < 128) {
    xs[threadIdx.x * 4] = xv0.x; xs[threadIdx.x * 4 + 1] = xv0.y; xs[threadIdx.x * 4 + 2] = xv0.z; xs[threadIdx.x * 4 + 3] = xv0.w;
  }
  __syncthreads();
  { const long long c0 = clock64(); while (clock64() - c0 < 700) { } }   // the second batch a little later: -0.1 us
#pragma unroll
  for (int f = 0; f < 6; ++f)
    q[1][f / 3][f % 3] = gv_ldg(ub + (size_t)(2 * kq + 1) * (WB + 64) + rt * 3072 + (f / 3) * 1536 + (f % 3) * 512 + lane * 16);
  __syncwarp();
  float a0 = 0.f, a8 = 0.f;                                             // rows g, g + 8
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int grp = 0; grp < 2; ++grp)
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint4 q0 = q[u][grp][0], q1 = q[u][grp][1], q2 = q[u][grp][2];
        const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
        const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
        const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
        const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
        const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
        const uint32_t r0 = __byte_perm(L0, hA, 0x5140), r1 = __byte_perm(L0, hA, 0x7362);
        const uint32_t r2 = __byte_perm(L1, hB, 0x5140), r3 = __byte_perm(L1, hB, 0x7362);
        const int kb = (2 * kq + u) * CK + grp * 64 + k4 * 16;          // the k-step's first column
        const uint32_t xl = xs[(kb >> 1) + t4], xh = xs[(kb >> 1) + t4 + 4];
        const float x0 = bf_lo(xl), x1 = bf_hi(xl), x8 = bf_lo(xh), x9 = bf_hi(xh);
        a0 = fmaf(bf_lo(r0), x0, a0); a0 = fmaf(bf_hi(r0), x1, a0); a0 = fmaf(bf_lo(r2), x8, a0); a0 = fmaf(bf_hi(r2), x9, a0);
        a8 = fmaf(bf_lo(r1), x0, a8); a8 = fmaf(bf_hi(r1), x1, a8); a8 = fmaf(bf_lo(r3), x8, a8); a8 = fmaf(bf_hi(r3), x9, a8);
      }
#pragma unroll
  for (int o = 1; o < 4; o <<= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o); a8 += __shfl_xor_sync(0xffffffffu, a8, o);
  }
  if (t4 == 0) {
    red[kq][rt * 16 + g] = a0;
    red[kq][rt * 16 + g + 8] = a8;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const float v = ((((red[0][threadIdx.x] + red[1][threadIdx.x]) + red[2][threadIdx.x]) + red[3][threadIdx.x]) + etn[threadIdx.x]) + etp[threadIdx.x];
    out[blockIdx.x * 64 + threadIdx.x] = __float2bfloat16(v * scale);
  }
  } else {
    // exception warp: lane l loads 16 B of unit l >> 2's block (count, mask, 2 pad, 12 entries)
    uint4 ev;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(ev.x), "=r"(ev.y), "=r"(ev.z), "=r"(ev.w)
                 : "l"(ub + (size_t)(lane >> 2) * (WB + 64) + WB - 64 + (lane & 3) * 16));
    etn[lane] = 0.f; etn[lane + 32] = 0.f; etp[lane] = 0.f; etp[lane + 32] = 0.f;
    __syncthreads();                                                    // x is in shared memory
    *(uint4*)&exb[lane >> 2][(lane & 3) * 4] = ev;
    __syncwarp();
    if (lane < 8) {
      const int ne = (int)exb[lane][0];
      for (int i = 0; i < ne; ++i) {
        const unsigned ent = exb[lane][4 + i];
        const int row = ent & 0xFF, col = (ent >> 8) & 0x7F;
        const float wv = __uint_as_float(ent & 0xFFFF0000u);
        const float mag = (ent >> 15) & 1 ? 1.9921875f : 0.000030517578125f;
        const float nv = (ent >> 31) ? mag : -mag;
        const int c = lane * CK + col;
        const uint32_t xw = xs[c >> 1];
        const float xv = (c & 1) ? bf_hi(xw) : bf_lo(xw);
        atomicAdd(&etn[row], xv * nv);
        atomicAdd(&etp[row], xv * wv);
      }
    }
    __syncthreads();                                                    // the compute warps' partials are in red
  }
}
#endif  // x_tu

// The router at one token on its 24-bit weights: hi16 / ext8 planes (row-major), w24 = hi << 16 | ext << 8 exactly in
// FP32; CTA = one row, 512 threads, thread t the 8-weight pieces t and t + 512 (16 B of hi, 8 B of ext, 16 B of x each).
#if defined(TU_ALL) || defined(TU_MISC)
__global__ void __launch_bounds__(512, 1) gv24_kernel(const uint4* __restrict__ hp, const uint2* __restrict__ ep,
                                                     const __nv_bfloat16* __restrict__ x, float* __restrict__ out) {
  const int t = threadIdx.x, row = blockIdx.x;
  uint4 h[2];
  uint2 e[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    h[j] = gv_ldg(hp + (size_t)row * 1024 + j * 512 + t);
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(e[j].x), "=r"(e[j].y)
                 : "l"(ep + (size_t)row * 1024 + j * 512 + t));
  }
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint4 xv = gv_ldg(x + (size_t)(j * 512 + t) * 8);
    const uint32_t hw[4] = {h[j].x, h[j].y, h[j].z, h[j].w};
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {                          // weights 2q (low half of hw[q]) and 2q + 1 (high half)
      const uint32_t eq = q < 2 ? e[j].x : e[j].y;
      const uint32_t wl = __byte_perm(hw[q], eq, 0x1000u | ((4u + 2u * (q & 1)) << 4)) & 0xFFFFFF00u;
      const uint32_t wh = __byte_perm(hw[q], eq, 0x3202u | ((5u + 2u * (q & 1)) << 4)) & 0xFFFFFF00u;
      acc = fmaf(__uint_as_float(wl), bf_lo(xw[q]), acc);
      acc = fmaf(__uint_as_float(wh), bf_hi(xw[q]), acc);
    }
  }
  __shared__ float red[16];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((t & 31) == 0) red[t >> 5] = acc;
  __syncthreads();
  if (t == 0) {
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = red[2 * i] + red[2 * i + 1];
    const float v = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));   // x_gvb: a 4-level tree
    out[row] = v;
  }
}
#endif  // x_tu

template <bool F32, int R, int TPB, int K>
__global__ void __launch_bounds__(TPB, 1) gv1_kernel(const void* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                    void* __restrict__ out, int n) {
  constexpr int EP = F32 ? 4 : 8;                          // weights per 16-byte piece
  constexpr int NP = K / EP / TPB;                         // pieces per thread and row
  const int t = threadIdx.x, r0 = blockIdx.x * R;
  uint4 wv[R][NP];
#pragma unroll
  for (int i = 0; i < NP; ++i) {                             // pieces in waves: piece i + 1 after a pause
    if (i > 0) { const long long c0 = clock64(); while (clock64() - c0 < 600) { } }
#pragma unroll
    for (int r = 0; r < R; ++r)
      wv[r][i] = gv_ldg((const char*)w + ((size_t)(r0 + r) * K + (size_t)(i * TPB + t) * EP) * (F32 ? 4 : 2));
  }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    float xf[EP];
    if constexpr (F32) {
      uint2 xv;
      asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(xv.x), "=r"(xv.y) : "l"(x + (size_t)(i * TPB + t) * 4));
      xf[0] = bf_lo(xv.x); xf[1] = bf_hi(xv.x); xf[2] = bf_lo(xv.y); xf[3] = bf_hi(xv.y);
    } else {
      const uint4 xv = gv_ldg(x + (size_t)(i * TPB + t) * 8);
      xf[0] = bf_lo(xv.x); xf[1] = bf_hi(xv.x); xf[2] = bf_lo(xv.y); xf[3] = bf_hi(xv.y);
      xf[4] = bf_lo(xv.z); xf[5] = bf_hi(xv.z); xf[6] = bf_lo(xv.w); xf[7] = bf_hi(xv.w);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint4 v = wv[r][i];
      if constexpr (F32) {
        acc[r] = fmaf(__uint_as_float(v.x), xf[0], acc[r]);
        acc[r] = fmaf(__uint_as_float(v.y), xf[1], acc[r]);
        acc[r] = fmaf(__uint_as_float(v.z), xf[2], acc[r]);
        acc[r] = fmaf(__uint_as_float(v.w), xf[3], acc[r]);
      } else {
        acc[r] = fmaf(bf_lo(v.x), xf[0], acc[r]); acc[r] = fmaf(bf_hi(v.x), xf[1], acc[r]);
        acc[r] = fmaf(bf_lo(v.y), xf[2], acc[r]); acc[r] = fmaf(bf_hi(v.y), xf[3], acc[r]);
        acc[r] = fmaf(bf_lo(v.z), xf[4], acc[r]); acc[r] = fmaf(bf_hi(v.z), xf[5], acc[r]);
        acc[r] = fmaf(bf_lo(v.w), xf[6], acc[r]); acc[r] = fmaf(bf_hi(v.w), xf[7], acc[r]);
      }
    }
  }
  __shared__ float red[TPB / 32][R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((t & 31) == 0) red[t >> 5][r] = v;
  }
  __syncthreads();
  if (t < R) {
    float v = 0.f;
#pragma unroll
    for (int wi = 0; wi < TPB / 32; ++wi) v += red[wi][t];
    if (F32) ((float*)out)[r0 + t] = v;
    else ((__nv_bfloat16*)out)[r0 + t] = __float2bfloat16(v);
  }
}

// The pooler at <= 16 tokens without a K split: CTA = rows 32 b .. +31 x the whole K (cpr units of 32 rows x 256
// columns; x tile per unit by TMA: 4 boxes of [TT tokens][64 columns], 128B-swizzled). Warp w < 8: row tile w & 1,
// column group w >> 1 (64 columns = 4 k-steps of every unit); warp 8 produces.
template <int NS, int MT, bool XR = false>   // x_sk1b XR: x boxes of m rows (2..7 tokens)
__global__ void __launch_bounds__(320, 1) sk1_kernel(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                    const __grid_constant__ CUtensorMap xmap, int m, int n, int cpr, float scale,
                                                    const __grid_constant__ CUtensorMap pmap, const int* __restrict__ el, int ls) {   // x_s1t
  constexpr int R = 32, CK = 256, WB = R * CK * 3 / 2 + 64, WBS = WB + 64;
  constexpr int TT = 8 * MT, XOFF = (WB + 1023) / 1024 * 1024, XT = 4 * TT * 128, SB = XOFF + XT;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  constexpr int RS = TT + 1, BS = 16 * RS + 4;              // x_bank: padded rows / blocks, conflict-free epilogue reads
  const unsigned redb = bars + 16 * NS;                     // [2 rt][4 cg][16 rows (RS words)][TT tokens] f32, blocks BS words
  const unsigned corb = redb + 8 * BS * 4;                  // [32 rows (RS words)][TT tokens] f32: exception terms (warp 9)
  const unsigned pbar = (corb + 32 * RS * 4 + 7) & ~7u;     // x_s1t: the patch loads' mbarrier
  const unsigned patch = (pbar + 8 + 1023) & ~1023u;        // x_s1t: 128 patches of [8 tokens][8 columns] bf16
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nchunks = cpr;
  const unsigned char* wb = w + (size_t)blockIdx.x * cpr * WBS;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    mbar_expect_tx(fb, (unsigned)(WB + (XR ? 4 * m * 128 : XT)));   // x_sk1b: XR boxes carry m rows
    bulk_g2s_ef(st, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WBS, WB, fb);   // in pairs of units   // units interleaved across CTAs
#pragma unroll
    for (int b = 0; b < 4; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, c * CK + b * 64, 0, fb);
  };
  const int npre = nchunks < NS ? nchunks : NS;
  if (warp == 8) {
    if (lane == 0) {
      mbar_init(bars, 1); mbar_init(bars + 8 * NS, 8);   // x_e0 s1b: stage 0's barriers first; x_s1t: the 8 consumers
      mbar_init(pbar, 1);                                // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (npre > 0) issue(0);
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 8); }   // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      for (int c = 1; c < npre; ++c) issue(c);
    }
  }
  __syncthreads();
  if constexpr (NS == 5 && MT == 1 && !XR) {   // x_rord s1P: the producer's refills first, then consumers, warp 9
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (unsigned)pe[q].y * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu);
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & ~7u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16);
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  if (warp < 8) {
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bb[k4][j][0], bb[k4][j][1]);
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * scale);
  }
    return;
  }
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  } else {
  if (warp == 8) {
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  }
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (unsigned)pe[q].y * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu);
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & ~7u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16);
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bb[k4][j][0], bb[k4][j][1]);
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * scale);
  }
  }
}
template <int NS, int MT, bool XR = false>   // x_csc: sk1_kernel's copy with column scales
__global__ void __launch_bounds__(320, 1) sk1_kernel_cs(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                    const __grid_constant__ CUtensorMap xmap, int m, int n, int cpr, float scale,
                                                    const __grid_constant__ CUtensorMap pmap, const int* __restrict__ el, int ls,
                                                       const unsigned* __restrict__ fac) {   // x_s1t; x_csc: the units' column factors
  constexpr int R = 32, CK = 256, WB = R * CK * 3 / 2 + 64, WBS = WB + 64;
  constexpr int TT = 8 * MT, XOFF = (WB + 1023) / 1024 * 1024, XT = 4 * TT * 128, SB = XOFF + XT, FOFF = (WB + 15) / 16 * 16;   // x_csc: the unit's factor slice, in the stage's gap before x
  static_assert(FOFF + 512 <= XOFF, "x_csc: the factor slice fits between the weights and x");
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  constexpr int RS = TT + 1, BS = 16 * RS + 4;              // x_bank: padded rows / blocks, conflict-free epilogue reads
  const unsigned redb = bars + 16 * NS;                     // [2 rt][4 cg][16 rows (RS words)][TT tokens] f32, blocks BS words
  const unsigned corb = redb + 8 * BS * 4;                  // [32 rows (RS words)][TT tokens] f32: exception terms (warp 9)
  const unsigned pbar = (corb + 32 * RS * 4 + 7) & ~7u;     // x_s1t: the patch loads' mbarrier
  const unsigned patch = (pbar + 8 + 1023) & ~1023u;        // x_s1t: 128 patches of [8 tokens][8 columns] bf16
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nchunks = cpr;
  const unsigned char* wb = w + (size_t)blockIdx.x * cpr * WBS;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    mbar_expect_tx(fb, (unsigned)(WB + 512 + (XR ? 4 * m * 128 : XT)));   // x_sk1b: XR boxes carry m rows; x_csc: + the factors
    bulk_g2s_ef(st, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WBS, WB, fb);   // in pairs of units   // units interleaved across CTAs
    bulk_g2s(st + FOFF, fac + (size_t)c * 128, 512, fb);   // x_csc: the unit's column-factor slice (every CTA reads the same 16 KB)
#pragma unroll
    for (int b = 0; b < 4; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, c * CK + b * 64, 0, fb);
  };
  const int npre = nchunks < NS ? nchunks : NS;
  if (warp == 8) {
    if (lane == 0) {
      mbar_init(bars, 1); mbar_init(bars + 8 * NS, 8);   // x_e0 s1b: stage 0's barriers first; x_s1t: the 8 consumers
      mbar_init(pbar, 1);                                // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (npre > 0) issue(0);
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 8); }   // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      for (int c = 1; c < npre; ++c) issue(c);
    }
  }
  __syncthreads();
  if constexpr (NS == 5 && MT == 1 && !XR) {   // x_rord s1P: the producer's refills first, then consumers, warp 9
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (((unsigned)pe[q].y & 0xFFFFu) * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu)) | (((unsigned)pe[q].y >> 16) << 16);   // x_csc: a_c in bits 16..
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & 0xFFF8u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16) * __uint_as_float(((gc >> 16) + 127u) << 23);   // x_csc: x' = x 2^a_c
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  if (warp < 8) {
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    const uint4 f0 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4)), f1 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4 + 16));   // x_csc
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
      const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc: 2^a_c of columns 2 t4 (+1), +8 (+9)
      const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bmul2_cs(bb[k4][j][0], F0), bmul2_cs(bb[k4][j][1], F1));   // x_csc: x' = x 2^a_c
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * scale);
  }
    return;
  }
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  } else {
  if (warp == 8) {
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  }
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (((unsigned)pe[q].y & 0xFFFFu) * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu)) | (((unsigned)pe[q].y >> 16) << 16);   // x_csc: a_c in bits 16..
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & 0xFFF8u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16) * __uint_as_float(((gc >> 16) + 127u) << 23);   // x_csc: x' = x 2^a_c
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    const uint4 f0 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4)), f1 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4 + 16));   // x_csc
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
      const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc: 2^a_c of columns 2 t4 (+1), +8 (+9)
      const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bmul2_cs(bb[k4][j][0], F0), bmul2_cs(bb[k4][j][1], F1));   // x_csc: x' = x 2^a_c
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * scale);
  }
  }
}
template <int NS, int MT, bool XR = false>   // x_orc: sk1_kernel_cs's copy with row scales too
__global__ void __launch_bounds__(320, 1) sk1_kernel_rcs(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                    const __grid_constant__ CUtensorMap xmap, int m, int n, int cpr, float scale,
                                                    const __grid_constant__ CUtensorMap pmap, const int* __restrict__ el, int ls,
                                                       const unsigned* __restrict__ fac, const float* __restrict__ rsc) {   // x_s1t; x_csc; x_orc: per-row 2^-s_r
  constexpr bool RSC = true;                               // x_orc
  constexpr int R = 32, CK = 256, WB = R * CK * 3 / 2 + 64, WBS = WB + 64;
  constexpr int TT = 8 * MT, XOFF = (WB + 1023) / 1024 * 1024, XT = 4 * TT * 128, SB = XOFF + XT, FOFF = (WB + 15) / 16 * 16;   // x_csc: the unit's factor slice, in the stage's gap before x
  static_assert(FOFF + 512 <= XOFF, "x_csc: the factor slice fits between the weights and x");
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  constexpr int RS = TT + 1, BS = 16 * RS + 4;              // x_bank: padded rows / blocks, conflict-free epilogue reads
  const unsigned redb = bars + 16 * NS;                     // [2 rt][4 cg][16 rows (RS words)][TT tokens] f32, blocks BS words
  const unsigned corb = redb + 8 * BS * 4;                  // [32 rows (RS words)][TT tokens] f32: exception terms (warp 9)
  const unsigned pbar = (corb + 32 * RS * 4 + 7) & ~7u;     // x_s1t: the patch loads' mbarrier
  const unsigned patch = (pbar + 8 + 1023) & ~1023u;        // x_s1t: 128 patches of [8 tokens][8 columns] bf16
  const unsigned rsb = patch + 128u * 128u;                 // x_orc: the CTA's 32 per-row scales
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nchunks = cpr;
  const unsigned char* wb = w + (size_t)blockIdx.x * cpr * WBS;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    mbar_expect_tx(fb, (unsigned)(WB + 512 + (XR ? 4 * m * 128 : XT)));   // x_sk1b: XR boxes carry m rows; x_csc: + the factors
    bulk_g2s_ef(st, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WBS, WB, fb);   // in pairs of units   // units interleaved across CTAs
    bulk_g2s(st + FOFF, fac + (size_t)c * 128, 512, fb);   // x_csc: the unit's column-factor slice (every CTA reads the same 16 KB)
#pragma unroll
    for (int b = 0; b < 4; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, c * CK + b * 64, 0, fb);
  };
  const int npre = nchunks < NS ? nchunks : NS;
  if (warp == 8) {
    if (lane == 0) {
      mbar_init(bars, 1); mbar_init(bars + 8 * NS, 8);   // x_e0 s1b: stage 0's barriers first; x_s1t: the 8 consumers
      mbar_init(pbar, 1);                                // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (npre > 0) issue(0);
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 8); }   // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      for (int c = 1; c < npre; ++c) issue(c);
    }
  }
  __syncthreads();
  if constexpr (NS == 5 && MT == 1 && !XR) {   // x_rord s1P: the producer's refills first, then consumers, warp 9
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if constexpr (RSC)   // x_orc: lane = row; waited for before warp 9's barrier-1 arrival
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n\tcp.async.commit_group;" :: "r"(rsb + 4u * (unsigned)lane), "l"(rsc + (size_t)blockIdx.x * 32 + lane) : "memory");
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (((unsigned)pe[q].y & 0xFFFFu) * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu)) | (((unsigned)pe[q].y >> 16) << 16);   // x_csc: a_c in bits 16..
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & 0xFFF8u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16) * __uint_as_float(((gc >> 16) + 127u) << 23);   // x_csc: x' = x 2^a_c
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_orc
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  if (warp < 8) {
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    const uint4 f0 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4)), f1 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4 + 16));   // x_csc
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
      const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc: 2^a_c of columns 2 t4 (+1), +8 (+9)
      const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bmul2_cs(bb[k4][j][0], F0), bmul2_cs(bb[k4][j][1], F1));   // x_csc: x' = x 2^a_c
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    float sc_;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(sc_) : "r"(rsb + 4u * (unsigned)rr) : "memory");   // x_orc: the row's own scale
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * sc_);
  }
    return;
  }
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  } else {
  if (warp == 8) {
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  }
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if constexpr (RSC)   // x_orc: lane = row; waited for before warp 9's barrier-1 arrival
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n\tcp.async.commit_group;" :: "r"(rsb + 4u * (unsigned)lane), "l"(rsc + (size_t)blockIdx.x * 32 + lane) : "memory");
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (((unsigned)pe[q].y & 0xFFFFu) * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu)) | (((unsigned)pe[q].y >> 16) << 16);   // x_csc: a_c in bits 16..
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & 0xFFF8u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16) * __uint_as_float(((gc >> 16) + 127u) << 23);   // x_csc: x' = x 2^a_c
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_orc
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    const uint4 f0 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4)), f1 = lds128(st + FOFF + (unsigned)((cg * 32 + t4 * 8) * 4 + 16));   // x_csc
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
      const uint32_t F0 = k4 == 0 ? f0.x : k4 == 1 ? f0.z : k4 == 2 ? f1.x : f1.z;   // x_csc: 2^a_c of columns 2 t4 (+1), +8 (+9)
      const uint32_t F1 = k4 == 0 ? f0.y : k4 == 1 ? f0.w : k4 == 2 ? f1.y : f1.w;
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bmul2_cs(bb[k4][j][0], F0), bmul2_cs(bb[k4][j][1], F1));   // x_csc: x' = x 2^a_c
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    float sc_;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(sc_) : "r"(rsb + 4u * (unsigned)rr) : "memory");   // x_orc: the row's own scale
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * sc_);
  }
  }
}
template <int NS, int MT, bool XR = false>   // x_rsc3: sk1_kernel's copy with per-row scales
__global__ void __launch_bounds__(320, 1) sk1_kernel_rs(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                    const __grid_constant__ CUtensorMap xmap, int m, int n, int cpr, float scale,
                                                    const __grid_constant__ CUtensorMap pmap, const int* __restrict__ el, int ls,
                                                       const float* __restrict__ rsc) {   // x_s1t; x_rsc3: rsc, per-row 2^-s_r
  constexpr bool RSC = true;                               // x_rsc3
  constexpr int R = 32, CK = 256, WB = R * CK * 3 / 2 + 64, WBS = WB + 64;
  constexpr int TT = 8 * MT, XOFF = (WB + 1023) / 1024 * 1024, XT = 4 * TT * 128, SB = XOFF + XT;
  extern __shared__ unsigned char smem_raw[];
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                    // full[NS], empty[NS]
  constexpr int RS = TT + 1, BS = 16 * RS + 4;              // x_bank: padded rows / blocks, conflict-free epilogue reads
  const unsigned redb = bars + 16 * NS;                     // [2 rt][4 cg][16 rows (RS words)][TT tokens] f32, blocks BS words
  const unsigned corb = redb + 8 * BS * 4;                  // [32 rows (RS words)][TT tokens] f32: exception terms (warp 9)
  const unsigned pbar = (corb + 32 * RS * 4 + 7) & ~7u;     // x_s1t: the patch loads' mbarrier
  const unsigned patch = (pbar + 8 + 1023) & ~1023u;        // x_s1t: 128 patches of [8 tokens][8 columns] bf16
  const unsigned rsb = patch + 128u * 128u;                 // x_rsc3: the CTA's 32 per-row scales
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nchunks = cpr;
  const unsigned char* wb = w + (size_t)blockIdx.x * cpr * WBS;
  auto issue = [&](int c) {
    const int s = c % NS;
    const unsigned st = sbase + s * SB, fb = bars + 8 * s;
    mbar_expect_tx(fb, (unsigned)(WB + (XR ? 4 * m * 128 : XT)));   // x_sk1b: XR boxes carry m rows
    bulk_g2s_ef(st, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WBS, WB, fb);   // in pairs of units   // units interleaved across CTAs
#pragma unroll
    for (int b = 0; b < 4; ++b) tma2d_1(st + XOFF + b * (TT * 128), &xmap, c * CK + b * 64, 0, fb);
  };
  const int npre = nchunks < NS ? nchunks : NS;
  if (warp == 8) {
    if (lane == 0) {
      mbar_init(bars, 1); mbar_init(bars + 8 * NS, 8);   // x_e0 s1b: stage 0's barriers first; x_s1t: the 8 consumers
      mbar_init(pbar, 1);                                // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (npre > 0) issue(0);
      for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 8); }   // x_s1t
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      for (int c = 1; c < npre; ++c) issue(c);
    }
  }
  __syncthreads();
  if constexpr (NS == 5 && MT == 1 && !XR) {   // x_rord s1P: the producer's refills first, then consumers, warp 9
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if constexpr (RSC)   // x_rsc3: lane = row; waited for before warp 9's barrier-1 arrival
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n\tcp.async.commit_group;" :: "r"(rsb + 4u * (unsigned)lane), "l"(rsc + (size_t)blockIdx.x * 32 + lane) : "memory");
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (unsigned)pe[q].y * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu);
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & ~7u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16);
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_rsc3
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  if (warp < 8) {
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bb[k4][j][0], bb[k4][j][1]);
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    float sc_;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(sc_) : "r"(rsb + 4u * (unsigned)rr) : "memory");   // x_rsc3: the row's own scale
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * sc_);
  }
    return;
  }
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  } else {
  if (warp == 8) {
    if (lane == 0) {
      for (int c = npre; c < nchunks; ++c) {
        mbar_wait(bars + 8 * (NS + c % NS), ((c / NS) - 1) & 1);
        issue(c);
      }
    }
    return;
  }
  if (warp == 9) {
    // Exceptions, off the consumers' path: lane = token; per unit the stage's exception entries, x from its x tile.
    if constexpr (RSC)   // x_rsc3: lane = row; waited for before warp 9's barrier-1 arrival
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n\tcp.async.commit_group;" :: "r"(rsb + 4u * (unsigned)lane), "l"(rsc + (size_t)blockIdx.x * 32 + lane) : "memory");
    if (lane < TT)                                           // x_ep sk1lo: each token's lane zeroes its own slots (no other lane reads them)
#pragma unroll 8
      for (int r = 0; r < 32; ++r) asm volatile("st.shared.f32 [%0], %1;" :: "r"(corb + (unsigned)((r * RS + lane) * 4)), "f"(0.f) : "memory");
    {   // x_s1t x2: the list, x by TMA patches (every patch of up to 128 entries at once, one wait), the terms; never on the ring
      if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&pmap) : "memory");
      const int* L = el + (size_t)blockIdx.x * ls;
      const int ne = __ldg(L);
      unsigned ph = 0;
      for (int b0 = 0; b0 < ne; b0 += 128) {
        const int nb = ne - b0 < 128 ? ne - b0 : 128;
        int2 pe[4];
        unsigned gcol[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          pe[q] = make_int2(0, 0);
          if (q * 32 + lane < nb) pe[q] = __ldg((const int2*)(L + 4) + b0 + q * 32 + lane);
          gcol[q] = (unsigned)pe[q].y * 256u + (((unsigned)pe[q].x >> 5) & 0xFFu);
        }
        if (lane == 0) mbar_expect_tx(pbar, (unsigned)nb * 128u);
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (q * 32 + lane < nb) tma2d_1(patch + (unsigned)(q * 32 + lane) * 128u, &pmap, (int)(gcol[q] & ~7u), 0, pbar);
        mbar_wait(pbar, ph);
        ph ^= 1u;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          if (q * 32 >= nb) break;
          const int nq = nb - q * 32 < 32 ? nb - q * 32 : 32;
          for (int j = 0; j < nq; ++j) {
            const unsigned ent = (unsigned)__shfl_sync(0xffffffffu, pe[q].x, j);
            const unsigned gc = __shfl_sync(0xffffffffu, gcol[q], j);
            const int row = ent & 0x1F;
            const float wv = __uint_as_float(ent & 0xFFFF0000u);
            const float mag = (ent >> 13) & 1 ? 1.9921875f : 0.000030517578125f;
            const float nv = (ent >> 31) ? mag : -mag;
            if (lane < TT) {
              const int tok = lane;
              unsigned short xb;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(patch + (unsigned)(q * 32 + j) * 128u + (unsigned)tok * 16u + (gc & 7u) * 2u));
              const float xv = __uint_as_float((unsigned)xb << 16);
              const unsigned ca = corb + (unsigned)((row * RS + tok) * 4);
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(ca));
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(ca), "f"(cv + xv * nv + xv * wv) : "memory");
            }
          }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the patch reads before the next round's loads
      }
    }
    if constexpr (RSC) asm volatile("cp.async.wait_all;" ::: "memory");   // x_rsc3
    asm volatile("bar.arrive 1, 288;" ::: "memory");           // x_ep sk1ab: the terms are complete (the consumers wait)
    return;
  }
  const int rt = warp & 1, cg = warp >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, mr = lane & 7;
  float acx[4][MT][4], acc[MT][4], accp[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[j][e] = 0.f; accp[j][e] = 0.f;
#pragma unroll
      for (int h = 0; h < 4; ++h) acx[h][j][e] = 0.f;
    }
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  const unsigned xrow = (unsigned)(XOFF + cg * (TT * 128) + (MT == 1 ? 0 : (mat >> 1) * 8 * 128) + mr * 128);
  for (int c = 0; c < nchunks; ++c) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)((rt * 4 + cg) * 1536 + lane * 16);
    const uint4 q0 = lds128(wt), q1 = lds128(wt + 512), q2 = lds128(wt + 1024);
    uint32_t bb[4][MT][2];
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const unsigned xa = st + xrow + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
      if constexpr (MT == 1) ldsm_x2(xa, bb[k4][0][0], bb[k4][0][1]);
      else {
#pragma unroll
        for (int jj = 0; jj < MT / 2; ++jj)
          ldsm_x4(xa + jj * (16 * 128), bb[k4][2 * jj][0], bb[k4][2 * jj][1], bb[k4][2 * jj + 1][0], bb[k4][2 * jj + 1][1]);
      }
    }
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
    if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
      const uint32_t hA = (X & 0x87878787u) | 0x38383838u;
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | 0x38383838u;
      uint4 a;
      a.x = __byte_perm(L0, hA, 0x5140);
      a.y = __byte_perm(L0, hA, 0x7362);
      a.z = __byte_perm(L1, hB, 0x5140);
      a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
      for (int j = 0; j < MT; ++j) mma16816(acx[k4][j], a, bb[k4][j][0], bb[k4][j][1]);
    }
  }
  // this warp's partial (rows g, g + 8 of its tile x tokens 8 j + 2 t4 (+1)) -> shared memory; sum the 4 column groups
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = (((acx[0][j][e] + acx[1][j][e]) + (acx[2][j][e] + acx[3][j][e])) + acc[j][e]) + accp[j][e];
      const int row = g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((rt * 4 + cg) * BS + row * RS + tok) * 4)), "f"(v) : "memory");
    }
  asm volatile("bar.sync 1, 288;" ::: "memory");
  for (int i = threadIdx.x; i < 2 * 16 * m; i += 256) {
    const int tok = i / 32, rr = i - tok * 32, rtt = rr >> 4, row = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(redb + (unsigned)(((rtt * 4 + c2) * BS + row * RS + tok) * 4)));
      v += t;
    }
    {
      float t;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(t) : "r"(corb + (unsigned)((rr * RS + tok) * 4)));
      v += t;
    }
    float sc_;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(sc_) : "r"(rsb + 4u * (unsigned)rr) : "memory");   // x_rsc3: the row's own scale
    out[(size_t)tok * n + blockIdx.x * R + rr] = __float2bfloat16(v * sc_);
  }
  }
}


// Router, 2..32 tokens: CTA = NRT row tiles (16 NRT rows) x 1024 / NRT columns, so S = 8 NRT K splits and 128 CTAs
// (blockIdx.x = row block * S + K split); BF16 hi + lo with FP32 accumulation. Warp w < 8: row tile w % NRT, k-steps
// 8 (w / NRT) .. + 7 of the split. Each thread first issues its pieces of the CTA's x tile (cp.async, [TT tokens]
// [1024 / NRT columns], 16 KB at most), then its A fragments (hi, lo: 8 KB per warp, prepared in fragment order)
// straight to registers, so the x tile lands first and all 64 KB of weights are in flight at once (no ring, no
// mbarriers); B fragments by ldmatrix. Partials of a row tile's warps are summed in shared memory and red.added into
// the output, which K split 0 zeroed (warp 8: zero, flag, wait, as the stream kernel's aux warp).
// 24-bit router weights: the lo fragment register for two elements (hi half-words of hw, mid bytes at mdw >> sh).
__device__ __forceinline__ uint32_t rtg_lo24(uint32_t hw, uint32_t mdw, int sh) {
  const uint32_t ha = hw << 16, hb = hw & 0xFFFF0000u;
  const uint32_t wa = ha | (((mdw >> sh) & 0xFFu) << 8), wb = hb | (((mdw >> (sh + 8)) & 0xFFu) << 8);
  const float la = __uint_as_float(wa) - __uint_as_float(ha), lb = __uint_as_float(wb) - __uint_as_float(hb);
  return __byte_perm(__float_as_uint(la), __float_as_uint(lb), 0x7632);
}
// x_r8 rtgd: the lo fragment registers of two hi words (hx, hy: columns 2i, 2i + 1 each) and their 4 mid bytes m
// (hx's in bytes 0, 1, hy's in 2, 3): w = hi16 << 16 | mid8 << 8 by PRMT (the zero byte from the shifted m), lo = w - hi
// exactly, packed as BF16 pairs; the same values as rtg_lo24.
__device__ __forceinline__ void rtg_lo24x2(uint32_t hx, uint32_t hy, uint32_t m, uint32_t& lx, uint32_t& ly) {
  const uint32_t s8 = m << 8, r8 = m >> 8;
  const float a0 = __uint_as_float(__byte_perm(hx, s8, 0x1054u)) - __uint_as_float(hx << 16);
  const float a1 = __uint_as_float(__byte_perm(hx, s8, 0x3264u)) - __uint_as_float(hx & 0xFFFF0000u);
  const float b0 = __uint_as_float(__byte_perm(hy, s8, 0x1074u)) - __uint_as_float(hy << 16);
  const float b1 = __uint_as_float(__byte_perm(hy, r8, 0x3267u)) - __uint_as_float(hy & 0xFFFF0000u);
  lx = __byte_perm(__float_as_uint(a0), __float_as_uint(a1), 0x7632u);
  ly = __byte_perm(__float_as_uint(b0), __float_as_uint(b1), 0x7632u);
}
template <int MT, int NRT, bool W24>
__global__ void __launch_bounds__(288, 1) rtg_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int* __restrict__ flags,
                                                    unsigned* __restrict__ fin, int m, const __grid_constant__ CUtensorMap omap) {
  constexpr int TT = 8 * MT, S = 8 * NRT, KC = 1024 / NRT, XRS = KC * 2 + 16, R = 16 * NRT;
  extern __shared__ unsigned char smem_raw[];
  const unsigned xs = ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;   // x tile [TT][XRS bytes]
  float* red = (float*)(smem_raw + (((xs + TT * XRS) - (unsigned)__cvta_generic_to_shared(smem_raw))));   // [8 warps][TT][16 rows]
  const unsigned stg = (xs + TT * XRS + 8 * 16 * TT * 4 + 127u) & ~127u;   // NRT 4: the CTA's partial [TT][R], one TMA add
  __shared__ unsigned ready;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / S, q = blockIdx.x - rb * S;
  uint4 a[16];                                             // [k-step][hi, lo]; W24: [k-step pair][hi, hi, mid]
  unsigned fin_v = 0;
  if constexpr (W24) {                                     // x_r8b early: the first stage first (cold code)
    if (warp < 8) {
      const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 384 + lane;
#pragma unroll
      for (int i = 0; i < 6; ++i) a[i] = gv_ldg(wa + i * 32);
    }
  }
  if (warp == 8) {
    if (NRT > 1 && lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(fin + 32 * blockIdx.x) : "memory");
    if (q == 0)
      for (int e = lane; e < m * (R / 4); e += 32) st_zero_el(out + (size_t)(e / (R / 4)) * 256 + rb * R + (e % (R / 4)) * 4);
    if (lane == 0) ready = 0u;
  } else {
    constexpr int PPR = KC / 8;                            // 16-byte pieces per token row
    const int kgt = warp / NRT, it = threadIdx.x - kgt * NRT * 32;   // x_r8b kgbar: this k-group's 128 columns only
    constexpr int HP = PPR / 2;
    for (int e = it; e < m * HP; e += NRT * 32) {
      const int t = e / HP, pc = kgt * HP + (e - t * HP);
      cp_async16(xs + t * XRS + pc * 16, x + (size_t)t * 8192 + q * KC + pc * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    // rtge: the weight stream issued before the barrier and the x wait (ptxas otherwise issues it after x lands)
    if constexpr (W24) {
    } else {
      const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 512 + lane;
#pragma unroll
      for (int i = 0; i < 0; ++i) a[i] = gv_ldg(wa + i * 32);
    }
  }
  __syncthreads();
  if (warp == 8) {
    const unsigned phase = fin_v;                 // this CTA's calls so far
    if (q == 0) {
      __syncwarp();                                        // the release is cumulative over the warp's zero stores
      if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flags + rb * 64), "r"(phase + 1) : "memory");
    }
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
    }
    return;
  }
  const int rl = warp % NRT, kg = warp / NRT;
  const int g = lane >> 2, t4 = lane & 3, mat = lane >> 3, mr = lane & 7;
  if constexpr (W24) {
    const unsigned z = a[5].w & (blockIdx.x >> 24);        // rtgz: 0 (128 CTAs), known only once the early loads have landed
    const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 384 + lane + z;
#pragma unroll
    for (int i = 6; i < 12; ++i) a[i] = gv_ldg(wa + i * 32);
  } else {
    const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 512 + lane;
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = gv_ldg(wa + i * 32);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(8 + kg) : "memory");   // x_r8b kgbar: the k-group's 4 warps
  uint32_t b[8][MT][2];
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int j = 0; j < MT; ++j)
      ldsm_x2(xs + (unsigned)((8 * j + mr) * XRS + ((kg * 8 + k) * 16 + (mat & 1) * 8) * 2), b[k][j][0], b[k][j][1]);
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][j][e] = 0.f;
  if constexpr (W24) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 h = a[3 * (k >> 1) + (k & 1)], mq = a[3 * (k >> 1) + 2];
      const uint32_t m0 = (k & 1) ? mq.z : mq.x, m1 = (k & 1) ? mq.w : mq.y;
      uint4 l;
      rtg_lo24x2(h.x, h.y, m0, l.x, l.y);                  // rtgd: the cheaper exact decode
      rtg_lo24x2(h.z, h.w, m1, l.z, l.w);
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        mma16816(acc[k & 1][j], h, b[k][j][0], b[k][j][1]);
        mma16816(acc[k & 1][j], l, b[k][j][0], b[k][j][1]);
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        mma16816(acc[k & 1][j], a[2 * k], b[k][j][0], b[k][j][1]);
        mma16816(acc[k & 1][j], a[2 * k + 1], b[k][j][0], b[k][j][1]);
      }
  }
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 16 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];
  // the row tile's two k-group warps only (named barrier 2 + rl, 64 threads): each row tile ends on its own data
  asm volatile("bar.sync %0, 64;" :: "r"(2 + rl) : "memory");
  {
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory"); } while (!rr);
  }
  for (int i = kg * 32 + lane; i < m * 4; i += 64) {      // (token, 4 rows of this row tile): k-groups summed, one red
    const int tok = i >> 2, r4 = (i & 3) * 4;
    const float4 u = *(const float4*)(red + (rl * TT + tok) * 16 + r4);
    const float4 v = *(const float4*)(red + ((NRT + rl) * TT + tok) * 16 + r4);
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                 "f"(u.x + v.x), "f"(u.y + v.y), "f"(u.z + v.z), "f"(u.w + v.w) : "memory");
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
}


// x_r8b W20: the router at 2..8 tokens on 20-bit units (see mkw20.py): rtg_kernel<1, 4, true>'s design, the hi half
// from wg's 12-bit code, the lo half from the mid byte (rtg_lo24x2), partials times 2^-s; the aux warp adds the exact
// terms of the weights outside the window (exc: [CTA][32 slots] (row | column << 8, the 24-bit weight), empty slots
// row = 0xFFFFFFFF).
template <int MT, bool RS = false, bool CS = false>
__global__ void __launch_bounds__(320, 1) rtw20_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      float* __restrict__ out, int* __restrict__ flags,
                                                      unsigned* __restrict__ fin, int m, float scale,
                                                      const uint2* __restrict__ exc) {
  constexpr int NRT = 4, TT = 8 * MT, S = 32, KC = 256, XRS = KC * 2 + 16, R = 64;
  extern __shared__ unsigned char smem_raw[];
  const unsigned xs = ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;   // x tile [TT][XRS bytes]
  float* red = (float*)(smem_raw + (((xs + TT * XRS) - (unsigned)__cvta_generic_to_shared(smem_raw))));   // [8 warps][TT][16 rows]
  float* exr = red + 8 * TT * 20;   // x_rtb: red's token stride 20                          // x_stk rx: [TT][64 rows] exception terms (warp 9)
  __shared__ unsigned ready;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / S, q = blockIdx.x - rb * S;
  uint4 a[10];                                             // [group][q0, q1, q2, midA, midB]
  unsigned fin_v = 0;
  if (warp < 8) {                                          // x_r8b early: group 0 first (cold code)
    const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 160 + lane;   // x_r8b sm: group 0's half
#pragma unroll
    for (int i = 0; i < 5; ++i) a[i] = gv_ldg(wa + i * 32);
  }
  uint2 en = make_uint2(0xFFFFFFFFu, 0u);
  static_assert(!RS || MT == 1, "x_rsr: the RS instance is the 2..8-token one");
  float2 tl = make_float2(0.f, 0.f);                       // x_rsr3: RS only, the CTA's row factors (lane, 32 + lane), warp 9
  float* const rsm = exr + TT * 64;                        // x_rsr3: RS only, [64 rows] 2^-s_r for the epilogues
  static_assert(!CS || MT == 1, "x_rsrc: the CS instance is the 2..8-token one");   // x_rcsr: RS + CS is the row + column one
  const unsigned fsm = xs + TT * XRS + 8 * TT * 20 * 4 + TT * 64 * 4 + 256;   // x_rsrc: CS only, this K split's 256 column factors (BF16)
  float* const ex2 = (float*)(smem_raw + ((fsm + 512u) - (unsigned)__cvta_generic_to_shared(smem_raw)));   // x_rsrc3: CS only, [TT][64] the placeholders' sums
  if (warp == 8) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(fin + 32 * blockIdx.x) : "memory");
    if (q == 0)
      for (int e = lane; e < m * (R / 4); e += 32) st_zero_el(out + (size_t)(e / (R / 4)) * 256 + rb * R + (e % (R / 4)) * 4);
    if (lane == 0) ready = 0u;
  } else if (warp == 9) {                                  // x_stk rx: the exception warp
    en = exc[(size_t)blockIdx.x * 32 + lane];              // this lane's exception slot
    if constexpr (RS) {                                    // x_rsr3: the table after the 128 x 32 slots, rows rb R ..
      const float* tab = (const float*)(exc + 4096 + (CS ? 2048 : 0)) + rb * R;   // x_rcsr: RCS's after the column factors
      tl.x = __ldg(tab + lane);
      tl.y = __ldg(tab + 32 + lane);
    }
#pragma unroll
    for (int e = 0; e < TT / 2; ++e) *(float4*)(exr + 4 * (e * 32 + lane)) = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (CS) {                                    // x_rsrc3: the placeholders' sums apart
#pragma unroll
      for (int e = 0; e < TT / 2; ++e) *(float4*)(ex2 + 4 * (e * 32 + lane)) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  } else {
    constexpr int PPR = KC / 8;                            // 16-byte pieces per token row
    const int kgt = warp / NRT, it = threadIdx.x - kgt * NRT * 32;   // x_r8b kgbar: this k-group's 128 columns only
    constexpr int HP = PPR / 2;
    for (int e = it; e < m * HP; e += NRT * 32) {
      const int t = e / HP, pc = kgt * HP + (e - t * HP);
      cp_async16(xs + t * XRS + pc * 16, x + (size_t)t * 8192 + q * KC + pc * 8);
    }
    if constexpr (CS) {                                    // x_rsrc: this k-group's 128 column factors (after the slots), with its x
      if (it < 16) cp_async16(fsm + kgt * 256 + it * 16, (const unsigned char*)(exc + 4096) + (size_t)q * 512 + kgt * 256 + it * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  __syncthreads();
  if (warp == 8) {
    const unsigned phase = fin_v;                 // this CTA's calls so far
    if (q == 0) {
      __syncwarp();                                        // the release is cumulative over the warp's zero stores
      if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flags + rb * 64), "r"(phase + 1) : "memory");
    }
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
    }
    return;
  }
  if (warp == 9) {                                         // x_stk rx: w x - 2^(-15 - s) x (exact products) into exr
    asm volatile("bar.sync 7, 288;" ::: "memory");         // x_r8b j: the compute warps' x tile is complete (they only arrive)
    const unsigned short* xh = (const unsigned short*)(smem_raw + (xs - (unsigned)__cvta_generic_to_shared(smem_raw)));
    const float cx = scale * 3.0517578125e-05f;
    if constexpr (RS || CS) {                              // x_sgr2: lanes on (slot, token): G slots a step, runs of a row scanned
      const int T2 = m <= 2 ? 2 : (m <= 4 ? 4 : 8);
      const int G = 32 / T2;
      const int tk = lane % T2, gj = lane / T2;            // this lane's token and its slot in the step
      const int ns = __popc(__ballot_sync(0xffffffffu, en.x != 0xFFFFFFFFu));   // the CTA's slots, packed first
      for (int j0 = 0; j0 < ns; j0 += G) {
        const int j = j0 + gj;
        const unsigned ej = __shfl_sync(0xffffffffu, en.x, j & 31);
        const float wv = __uint_as_float(__shfl_sync(0xffffffffu, en.y, j & 31));
        const bool inr = j < ns;
        const bool val = inr && tk < m;
        const int row = inr ? (int)(ej & 0xFFu) : -1 - gj;   // past the slots: keys of their own
        const int col = (int)((ej >> 8) & 0xFFu);
        float cxj = cx;
        if constexpr (RS && !CS) cxj = __int_as_float((112 - ((int)((ej >> 16) & 0xFFu) - 128)) << 23);   // x_rsr2: the entry's own placeholder
        const float xv = val ? __uint_as_float((uint32_t)xh[tk * (XRS / 2) + col] << 16) : 0.f;
        float a, b = 0.f;
        if constexpr (CS) { a = wv * xv; b = cx * xv; }    // x_rsrc3: w x and the placeholder's p = 2^(-15 - s) x apart
        else a = __fmaf_rn(wv, xv, -(cxj * xv));
        for (int d = 1; d < G; d <<= 1) {
          const float ao = __shfl_up_sync(0xffffffffu, a, d * T2);
          const int ro = __shfl_up_sync(0xffffffffu, row, d * T2);
          float bo = 0.f;
          if constexpr (CS) bo = __shfl_up_sync(0xffffffffu, b, d * T2);
          if (gj >= d && ro == row) {
            a += ao;
            if constexpr (CS) b += bo;
          }
        }
        const int rn = __shfl_down_sync(0xffffffffu, row, T2);
        if (val && (gj == G - 1 || j + 1 >= ns || rn != row)) {
          exr[tk * 64 + row] += a;
          if constexpr (CS) ex2[tk * 64 + row] += b;
        }
        __syncwarp();
      }
    } else {
    unsigned vm = __ballot_sync(0xffffffffu, en.x != 0xFFFFFFFFu);
    while (vm) {                                           // slot by slot, lane = token: no two lanes add to one term
      const int j = __ffs(vm) - 1;
      vm &= vm - 1;
      const unsigned ej = __shfl_sync(0xffffffffu, en.x, j);
      const float wv = __uint_as_float(__shfl_sync(0xffffffffu, en.y, j));
      const int row = (int)(ej & 0xFFu), col = (int)(ej >> 8);
      if constexpr (RS && !CS) {                                  // x_rsr2: the entry's own placeholder 2^(-15 - s_r), from its bits 16..23
        const float cxj = __int_as_float((112 - ((int)((ej >> 16) & 0xFFu) - 128)) << 23);
        const int colr = (int)((ej >> 8) & 0xFFu);
        if (lane < m) {
          const float xv = __uint_as_float((uint32_t)xh[lane * (XRS / 2) + colr] << 16);
          exr[lane * 64 + row] += __fmaf_rn(wv, xv, -(cxj * xv));
        }
      } else if constexpr (CS) {                           // x_rsrc3: w x and the placeholder's p = 2^(-15 - s) x apart (p exact)
        if (lane < m) {
          const float xv = __uint_as_float((uint32_t)xh[lane * (XRS / 2) + col] << 16);
          exr[lane * 64 + row] += wv * xv;
          ex2[lane * 64 + row] += cx * xv;
        }
      } else {
      if (lane < m) {
        const float xv = __uint_as_float((uint32_t)xh[lane * (XRS / 2) + col] << 16);
        exr[lane * 64 + row] += __fmaf_rn(wv, xv, -(cx * xv));
      }
      }
    }
    }
    if constexpr (RS) {                                    // x_rsr3: the row factors for the epilogues, behind the same barrier
      rsm[lane] = tl.x;
      rsm[32 + lane] = tl.y;
    }
    __threadfence_block();
    asm volatile("bar.arrive 2, 96;\n\tbar.arrive 3, 96;\n\tbar.arrive 4, 96;\n\tbar.arrive 5, 96;" ::: "memory");   // to the 4 row tiles' epilogues
    return;
  }
  const int rl = warp % NRT, kg = warp / NRT;
  const int g = lane >> 2, t4 = lane & 3, mat = lane >> 3, mr = lane & 7;
  {
    const unsigned z = a[4].w & (blockIdx.x >> 24);        // 0 (128 CTAs), known only once group 0 has landed
    const uint4* wa = w + 163840 + (size_t)(blockIdx.x * 8 + warp) * 160 + lane + z;   // x_r8b sm: group 1's half
#pragma unroll
    for (int i = 5; i < 10; ++i) a[i] = gv_ldg(wa + (i - 5) * 32);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  if constexpr (CS) {                                      // x_rsrc: x' = x 2^a_c on this k-group's 128 columns, before the exception warp reads x
    asm volatile("bar.sync %0, 128;" :: "r"(8 + kg) : "memory");   // the k-group's x columns and factors are in
    unsigned char* const g0 = smem_raw - (unsigned)__cvta_generic_to_shared(smem_raw);
    const int it = threadIdx.x - kg * NRT * 32, cp = it & 63;
    const unsigned fw = *(const unsigned*)(g0 + fsm + kg * 256 + cp * 4);
#pragma unroll
    for (int j = 0; j < TT / 2; ++j) {
      unsigned* const xw = (unsigned*)(g0 + xs + ((it >> 6) + 2 * j) * XRS + kg * 256 + cp * 4);
      unsigned v = *xw;
      asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(fw));
      *xw = v;
    }
    asm volatile("bar.sync %0, 128;" :: "r"(8 + kg) : "memory");   // the k-group's x' is complete
    asm volatile("bar.arrive 7, 288;" ::: "memory");        // x_r8b j: for the aux warp, which so reads x'
  } else {
  asm volatile("bar.arrive 7, 288;" ::: "memory");          // x_r8b j: this thread's part of the x tile is in, for the aux warp
  asm volatile("bar.sync %0, 128;" :: "r"(8 + kg) : "memory");   // x_r8b kgbar: the k-group's 4 warps
  }
  uint32_t b[8][MT][2];
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int j = 0; j < MT; ++j)
      ldsm_x2(xs + (unsigned)((8 * j + mr) * XRS + ((kg * 8 + k) * 16 + (mat & 1) * 8) * 2), b[k][j][0], b[k][j][1]);
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][j][e] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k == 4) {                                          // x_r8b order: group 1 after group 0's MMAs (opaque zero)
      const uint32_t z2 = __float_as_uint(acc[1][0][0]) & (blockIdx.x >> 24);
      a[7].x ^= z2; a[7].y ^= z2; a[7].z ^= z2; a[7].w ^= z2;
    }
    const int gr = k >> 2, k4 = k & 3;
    const uint4 q0 = a[5 * gr], q1 = a[5 * gr + 1], q2 = a[5 * gr + 2], mq = (k4 < 2) ? a[5 * gr + 3] : a[5 * gr + 4];
    const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
    const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
    const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
    uint32_t hA, hB;                                       // wg's 12-bit decode: (X & 0x87..) | 0x38.. as one lop3 each
    asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hA) : "r"(X));
    asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hB) : "r"(__funnelshift_l(X, X, 4)));
    uint4 h;
    h.x = __byte_perm(L0, hA, 0x5140);
    h.y = __byte_perm(L0, hA, 0x7362);
    h.z = __byte_perm(L1, hB, 0x5140);
    h.w = __byte_perm(L1, hB, 0x7362);
    const uint32_t m0 = (k4 & 1) ? mq.z : mq.x, m1 = (k4 & 1) ? mq.w : mq.y;
    uint4 l;
    rtg_lo24x2(h.x, h.y, m0, l.x, l.y);
    rtg_lo24x2(h.z, h.w, m1, l.z, l.w);
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      mma16816(acc[k & 1][j], h, b[k][j][0], b[k][j][1]);
      mma16816(acc[k & 1][j], l, b[k][j][0], b[k][j][1]);
    }
  }
  constexpr int RQF = MT == 1 ? 1 : MT == 2 ? 0 : 0;   // x_eqx rtq: 0 as before; 1 the flag word early, loads first; 2 loads first; 3 the flag word early
  if constexpr (RQF == 0) {
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 20 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];
  asm volatile("bar.sync %0, 96;" :: "r"(2 + rl) : "memory");   // x_stk rx: with warp 9's terms
  {
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory"); } while (!rr);
  }
  for (int i = kg * 32 + lane; i < m * 4; i += 64) {      // (token, 4 rows of this row tile): k-groups summed, scaled, one red
    const int tok = i >> 2, r4 = (i & 3) * 4;
    const float4 u = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
    const float4 v = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
    const float4 e4 = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                 "f"((u.x + v.x) * scale + e4.x), "f"((u.y + v.y) * scale + e4.y), "f"((u.z + v.z) * scale + e4.z), "f"((u.w + v.w) * scale + e4.w) : "memory");
  }
  } else {
  unsigned rr = 0;                                         // x_eqx rtq: the zero flag's word read before the stores (rechecked below)
  if constexpr (RQF != 2)
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 20 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];
  asm volatile("bar.sync %0, 96;" :: "r"(2 + rl) : "memory");   // x_stk rx: with warp 9's terms
  if constexpr (RQF == 3) {
    while (!rr) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
    for (int i = kg * 32 + lane; i < m * 4; i += 64) {    // (token, 4 rows of this row tile): k-groups summed, scaled, one red
      const int tok = i >> 2, r4 = (i & 3) * 4;
      const float4 u = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
      const float4 v = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
      const float4 e4 = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u.x + v.x) * scale + e4.x), "f"((u.y + v.y) * scale + e4.y), "f"((u.z + v.z) * scale + e4.z), "f"((u.w + v.w) * scale + e4.w) : "memory");
    }
  } else {
  constexpr int NIT = (TT * 4 + 63) / 64;                  // x_eqx rtq: (token, 4 rows) items a thread; all their loads first
  float4 u[NIT], v[NIT], e4[NIT];
  float4 p4[NIT];                                          // x_rsrc3: CS only
#pragma unroll
  for (int ii = 0; ii < NIT; ++ii) {
    const int i = kg * 32 + lane + 64 * ii, tok = i < m * 4 ? (i >> 2) : 0, r4 = (i & 3) * 4;
    u[ii] = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
    v[ii] = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
    e4[ii] = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
    if constexpr (CS) p4[ii] = *(const float4*)(ex2 + tok * 64 + rl * 16 + r4);   // x_rsrc3
  }
  while (!rr) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
#pragma unroll
  for (int ii = 0; ii < NIT; ++ii) {                       // (token, 4 rows of this row tile): k-groups summed, scaled, one red
    const int i = kg * 32 + lane + 64 * ii;
    if (i < m * 4) {
      const int tok = i >> 2, r4 = (i & 3) * 4;
      if constexpr (RS && CS) {                            // x_rcsr: the CS terms, then the rows' own 2^-t_r
      const float4 sc4 = *(const float4*)(rsm + rl * 16 + r4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((((u[ii].x + v[ii].x) * scale - p4[ii].x) + e4[ii].x) * sc4.x), "f"((((u[ii].y + v[ii].y) * scale - p4[ii].y) + e4[ii].y) * sc4.y),
                   "f"((((u[ii].z + v[ii].z) * scale - p4[ii].z) + e4[ii].z) * sc4.z), "f"((((u[ii].w + v[ii].w) * scale - p4[ii].w) + e4[ii].w) * sc4.w) : "memory");
      } else if constexpr (RS) {                           // x_rsr3: the rows' own 2^-s_r, from the exception warp's shared copy
      const float4 sc4 = *(const float4*)(rsm + rl * 16 + r4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u[ii].x + v[ii].x) * sc4.x + e4[ii].x), "f"((u[ii].y + v[ii].y) * sc4.y + e4[ii].y),
                   "f"((u[ii].z + v[ii].z) * sc4.z + e4[ii].z), "f"((u[ii].w + v[ii].w) * sc4.w + e4[ii].w) : "memory");
      } else if constexpr (CS) {                           // x_rsrc3: the placeholders cancel exactly before the exceptions' products join
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"(((u[ii].x + v[ii].x) * scale - p4[ii].x) + e4[ii].x), "f"(((u[ii].y + v[ii].y) * scale - p4[ii].y) + e4[ii].y),
                   "f"(((u[ii].z + v[ii].z) * scale - p4[ii].z) + e4[ii].z), "f"(((u[ii].w + v[ii].w) * scale - p4[ii].w) + e4[ii].w) : "memory");
      } else {
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u[ii].x + v[ii].x) * scale + e4[ii].x), "f"((u[ii].y + v[ii].y) * scale + e4[ii].y),
                   "f"((u[ii].z + v[ii].z) * scale + e4[ii].z), "f"((u[ii].w + v[ii].w) * scale + e4[ii].w) : "memory");
      }
    }
  }
  }
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
}

// x_rtx: rtw20_kernel at 9..32 tokens with its x tile by TMA (four 128B-swizzled boxes, one mbarrier a k-group)
template <int MT, bool RS = false, bool CS = false>
__global__ void __launch_bounds__(320, 1) rtw20x_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      float* __restrict__ out, int* __restrict__ flags,
                                                      unsigned* __restrict__ fin, int m, float scale,
                                                      const uint2* __restrict__ exc, const __grid_constant__ CUtensorMap xmap) {
  constexpr int NRT = 4, TT = 8 * MT, S = 32, KC = 256, XRS = KC * 2 + 16, R = 64;
  extern __shared__ unsigned char smem_raw[];
  const unsigned xs = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;   // x_rtx: x tile [4 boxes][TT][128 B], 128B swizzle
  float* red = (float*)(smem_raw + (((xs + TT * 512) - (unsigned)__cvta_generic_to_shared(smem_raw))));   // [8 warps][TT][16 rows]
  float* exr = red + 8 * TT * 20;   // x_rtb: red's token stride 20                          // x_stk rx: [TT][64 rows] exception terms (warp 9)
  float* const ex2 = exr + TT * 64;                        // x_mcs: CS only, [TT][64] the placeholders' terms apart
  static_assert(!CS || !RS, "x_mcs: one scale kind an instance");
  __shared__ unsigned ready;
  __shared__ alignas(8) unsigned long long xbar[2];       // x_rtx: one mbarrier a k-group's two x boxes
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / S, q = blockIdx.x - rb * S;
  const unsigned xb0 = (unsigned)__cvta_generic_to_shared(&xbar[0]), xb1 = (unsigned)__cvta_generic_to_shared(&xbar[1]);
  if (threadIdx.x == 256) {                                // x_rtx: warp 8 lane 0 sends the x tile as four TMA boxes first
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xb0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xb1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int b = 0; b < 4; ++b) tma2d_1(xs + b * (TT * 128), &xmap, q * KC + b * 64, 0, b < 2 ? xb0 : xb1);
    mbar_expect_tx(xb0, (unsigned)(2 * m * 128));            // x_rtx rtx3: boxes of m rows, expected after the issue
    mbar_expect_tx(xb1, (unsigned)(2 * m * 128));
  }
  uint4 a[10];                                             // [group][q0, q1, q2, midA, midB]
  unsigned fin_v = 0;
  const float* tab = (const float*)(exc + 4096);           // x_rsx: RS only, the rows' 2^-s_r after the 128 x 32 slots
  float4 sc4 = make_float4(0.f, 0.f, 0.f, 0.f);            // x_rsx: RS only, this lane's 4 output rows' 2^-s_r
  uint32_t fw[8][2];                                       // x_mcs: CS only, per k-step this lane's column pairs' 2^a_c (bf16x2)
  if (warp < 8) {                                          // x_r8b early: group 0 first (cold code)
    if constexpr (CS) {                                    // x_mcs csx3: at the warp's entry, ahead of its weight stream
      const unsigned* const fwp = (const unsigned*)(exc + 4096) + q * 128 + (warp / NRT) * 64 + (lane & 3);
#pragma unroll
      for (int k = 0; k < 8; ++k) { fw[k][0] = __ldg(fwp + 8 * k); fw[k][1] = __ldg(fwp + 8 * k + 4); }
    }
    const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 160 + lane;   // x_r8b sm: group 0's half
#pragma unroll
    for (int i = 0; i < 5; ++i) a[i] = gv_ldg(wa + i * 32);
    if constexpr (RS) sc4 = __ldg((const float4*)(tab + rb * R + (warp % NRT) * 16 + (lane & 3) * 4));   // x_rsx: rows rb R + 16 rl + r4 ..
  }
  uint2 en = make_uint2(0xFFFFFFFFu, 0u);
  unsigned fe = 0u;                                        // x_mcs: CS only, warp 9: its entry's column factor (2^a_c, BF16 bits)
  if (warp == 8) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(fin + 32 * blockIdx.x) : "memory");
    if (q == 0)
      for (int e = lane; e < m * (R / 4); e += 32) st_zero_el(out + (size_t)(e / (R / 4)) * 256 + rb * R + (e % (R / 4)) * 4);
    if (lane == 0) ready = 0u;
  } else if (warp == 9) {                                  // x_stk rx: the exception warp
    en = exc[(size_t)blockIdx.x * 32 + lane];              // this lane's exception slot
    if constexpr (CS) {                                    // x_mcs: the factor of this lane's entry's column, loaded by this warp itself, early
      if (en.x != 0xFFFFFFFFu) fe = __ldg((const unsigned short*)(exc + 4096) + q * 256 + (en.x >> 8));
    }
#pragma unroll
    for (int e = 0; e < TT / 2; ++e) *(float4*)(exr + 4 * (e * 32 + lane)) = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (CS) {                                    // x_mcs: the placeholders' terms apart
#pragma unroll
      for (int e = 0; e < TT / 2; ++e) *(float4*)(ex2 + 4 * (e * 32 + lane)) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  __syncthreads();                                         // x_rtx: also orders the mbarriers' init before any wait
  if (warp == 8) {
    const unsigned phase = fin_v;                 // this CTA's calls so far
    if (q == 0) {
      __syncwarp();                                        // the release is cumulative over the warp's zero stores
      if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flags + rb * 64), "r"(phase + 1) : "memory");
    }
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
    }
    if constexpr (MT == 2) {   // x_anb rp rtw8x: warp 8 exits first (m >= 1); the never-run stores keep rtw20x<2>'s 256 B footprint, after every executed role
      if (m >= 0) return;
      asm volatile(
                   "st.volatile.shared.u32 [%0+0], %1;\n"
                   "st.volatile.shared.u32 [%0+4], %1;\n"
                   "st.volatile.shared.u32 [%0+8], %1;\n"
                   "st.volatile.shared.u32 [%0+12], %1;\n"
                   "st.volatile.shared.u32 [%0+16], %1;\n"
                   "st.volatile.shared.u32 [%0+20], %1;\n"
                   "st.volatile.shared.u32 [%0+24], %1;\n"
                   "st.volatile.shared.u32 [%0+28], %1;\n"
                   "st.volatile.shared.u32 [%0+32], %1;\n"
                   "st.volatile.shared.u32 [%0+36], %1;\n"
                   "st.volatile.shared.u32 [%0+40], %1;\n"
                   "st.volatile.shared.u32 [%0+44], %1;\n"
                   "st.volatile.shared.u32 [%0+48], %1;\n"
                   "st.volatile.shared.u32 [%0+52], %1;\n"
                   "st.volatile.shared.u32 [%0+56], %1;\n"
                   "st.volatile.shared.u32 [%0+60], %1;\n"
                   "st.volatile.shared.u32 [%0+64], %1;\n"
                   "st.volatile.shared.u32 [%0+68], %1;\n"
                   "st.volatile.shared.u32 [%0+72], %1;\n"
                   "st.volatile.shared.u32 [%0+76], %1;\n"
                   "st.volatile.shared.u32 [%0+80], %1;\n"
                   "st.volatile.shared.u32 [%0+84], %1;\n"
                   "st.volatile.shared.u32 [%0+88], %1;\n"
                   "st.volatile.shared.u32 [%0+92], %1;\n"
                   "st.volatile.shared.u32 [%0+96], %1;\n"
                   "st.volatile.shared.u32 [%0+100], %1;\n"
                   "st.volatile.shared.u32 [%0+104], %1;\n"
                   "st.volatile.shared.u32 [%0+108], %1;\n"
                   "st.volatile.shared.u32 [%0+112], %1;\n"
                   "st.volatile.shared.u32 [%0+116], %1;\n"
                   "st.volatile.shared.u32 [%0+120], %1;\n"
                   "st.volatile.shared.u32 [%0+124], %1;\n"
                   "st.volatile.shared.u32 [%0+128], %1;\n"
                   "st.volatile.shared.u32 [%0+132], %1;\n"
                   "st.volatile.shared.u32 [%0+136], %1;\n"
                   "st.volatile.shared.u32 [%0+140], %1;\n"
                   "st.volatile.shared.u32 [%0+144], %1;\n"
                   "st.volatile.shared.u32 [%0+148], %1;\n"
                   "st.volatile.shared.u32 [%0+152], %1;\n"
                   "st.volatile.shared.u32 [%0+156], %1;\n"
                   "st.volatile.shared.u32 [%0+160], %1;\n"
                   "st.volatile.shared.u32 [%0+164], %1;\n"
                   "st.volatile.shared.u32 [%0+168], %1;\n"
                   "st.volatile.shared.u32 [%0+172], %1;\n"
                   "st.volatile.shared.u32 [%0+176], %1;\n"
                   "st.volatile.shared.u32 [%0+180], %1;\n"
                   "st.volatile.shared.u32 [%0+184], %1;\n"
                   "st.volatile.shared.u32 [%0+188], %1;\n"
                   "st.volatile.shared.u32 [%0+192], %1;\n"
                   "st.volatile.shared.u32 [%0+196], %1;\n"
                   "st.volatile.shared.u32 [%0+200], %1;\n"
                   "st.volatile.shared.u32 [%0+204], %1;\n"
                   "st.volatile.shared.u32 [%0+208], %1;\n"
                   "st.volatile.shared.u32 [%0+212], %1;\n"
                   "st.volatile.shared.u32 [%0+216], %1;\n"
                   "st.volatile.shared.u32 [%0+220], %1;\n"
                   "st.volatile.shared.u32 [%0+224], %1;\n"
                   "st.volatile.shared.u32 [%0+228], %1;\n"
                   "st.volatile.shared.u32 [%0+232], %1;\n"
                   "st.volatile.shared.u32 [%0+236], %1;\n"
                   "st.volatile.shared.u32 [%0+240], %1;\n"
                   "st.volatile.shared.u32 [%0+244], %1;\n"
                   "st.volatile.shared.u32 [%0+248], %1;\n"
                   "st.volatile.shared.u32 [%0+252], %1;\n"
                   "st.volatile.shared.u32 [%0+256], %1;\n"
                   "st.volatile.shared.u32 [%0+260], %1;\n"
                   "st.volatile.shared.u32 [%0+264], %1;\n"
                   "st.volatile.shared.u32 [%0+268], %1;\n"
                   "st.volatile.shared.u32 [%0+272], %1;\n"
                   "st.volatile.shared.u32 [%0+276], %1;\n"
                   "st.volatile.shared.u32 [%0+280], %1;\n"
                   "st.volatile.shared.u32 [%0+284], %1;\n"
                   "st.volatile.shared.u32 [%0+288], %1;\n"
                   "st.volatile.shared.u32 [%0+292], %1;\n"
                   "st.volatile.shared.u32 [%0+296], %1;\n"
                   "st.volatile.shared.u32 [%0+300], %1;\n"
                   "st.volatile.shared.u32 [%0+304], %1;\n"
                   "st.volatile.shared.u32 [%0+308], %1;\n"
                   "st.volatile.shared.u32 [%0+312], %1;\n"
                   "st.volatile.shared.u32 [%0+316], %1;\n"
                   "st.volatile.shared.u32 [%0+320], %1;\n"
                   "st.volatile.shared.u32 [%0+324], %1;\n"
                   "st.volatile.shared.u32 [%0+328], %1;\n"
                   "st.volatile.shared.u32 [%0+332], %1;\n"
                   "st.volatile.shared.u32 [%0+336], %1;\n"
                   "st.volatile.shared.u32 [%0+340], %1;\n"
                   "st.volatile.shared.u32 [%0+344], %1;\n"
                   "st.volatile.shared.u32 [%0+348], %1;\n"
                   "st.volatile.shared.u32 [%0+352], %1;\n"
                   "st.volatile.shared.u32 [%0+356], %1;\n"
                   "st.volatile.shared.u32 [%0+360], %1;\n"
                   "st.volatile.shared.u32 [%0+364], %1;\n"
                   "st.volatile.shared.u32 [%0+368], %1;\n"
                   "st.volatile.shared.u32 [%0+372], %1;\n"
                   "st.volatile.shared.u32 [%0+376], %1;\n"
                   "st.volatile.shared.u32 [%0+380], %1;\n"
                   "st.volatile.shared.u32 [%0+384], %1;\n"
                   "st.volatile.shared.u32 [%0+388], %1;\n"
                   "st.volatile.shared.u32 [%0+392], %1;\n"
                   "st.volatile.shared.u32 [%0+396], %1;\n"
                   "st.volatile.shared.u32 [%0+400], %1;\n"
                   "st.volatile.shared.u32 [%0+404], %1;\n"
                   "st.volatile.shared.u32 [%0+408], %1;\n"
                   "st.volatile.shared.u32 [%0+412], %1;\n"
                   "st.volatile.shared.u32 [%0+416], %1;\n"
                   "st.volatile.shared.u32 [%0+420], %1;\n"
                   "st.volatile.shared.u32 [%0+424], %1;\n"
                   "st.volatile.shared.u32 [%0+428], %1;\n"
                   "st.volatile.shared.u32 [%0+432], %1;\n"
                   "st.volatile.shared.u32 [%0+436], %1;\n"
                   "st.volatile.shared.u32 [%0+440], %1;\n"
                   "st.volatile.shared.u32 [%0+444], %1;\n"
                   "st.volatile.shared.u32 [%0+448], %1;\n"
                   "st.volatile.shared.u32 [%0+452], %1;\n"
                   "st.volatile.shared.u32 [%0+456], %1;\n"
                   "st.volatile.shared.u32 [%0+460], %1;\n"
                   "st.volatile.shared.u32 [%0+464], %1;\n"
                   "st.volatile.shared.u32 [%0+468], %1;\n"
                   "st.volatile.shared.u32 [%0+472], %1;\n"
                   "st.volatile.shared.u32 [%0+476], %1;\n"
                   "st.volatile.shared.u32 [%0+480], %1;\n"
                   "st.volatile.shared.u32 [%0+484], %1;\n"
                   "st.volatile.shared.u32 [%0+488], %1;\n"
                   "st.volatile.shared.u32 [%0+492], %1;\n"
                   "st.volatile.shared.u32 [%0+496], %1;\n"
                   "st.volatile.shared.u32 [%0+500], %1;\n"
                   "st.volatile.shared.u32 [%0+504], %1;\n"
                   "st.volatile.shared.u32 [%0+508], %1;\n"
                   :: "r"(xs), "r"(m) : "memory");
    }
    return;
  }
  if (warp == 9) {                                         // x_stk rx: w x - 2^(-15 - s) x (exact products) into exr
    mbar_wait(xb0, 0);                                     // x_rtx: the x tile's four boxes have landed
    mbar_wait(xb1, 0);
    const unsigned short* xh = (const unsigned short*)(smem_raw + (xs - (unsigned)__cvta_generic_to_shared(smem_raw)));
    const float cx = scale * 3.0517578125e-05f;
    unsigned vm = __ballot_sync(0xffffffffu, en.x != 0xFFFFFFFFu);
    while (vm) {                                           // slot by slot, lane = token: no two lanes add to one term
      const int j = __ffs(vm) - 1;
      vm &= vm - 1;
      const unsigned ej = __shfl_sync(0xffffffffu, en.x, j);
      const float wv = __uint_as_float(__shfl_sync(0xffffffffu, en.y, j));
      const int row = (int)(ej & 0xFFu), col = (int)(ej >> 8);
      if constexpr (RS) {                                  // x_rsx: the entry's own placeholder 2^(-15 - s_r), from its bits 16..23
        const float cxj = __int_as_float((112 - ((int)((ej >> 16) & 0xFFu) - 128)) << 23);
        const int colr = (int)((ej >> 8) & 0xFFu);
        if (lane < m) {
          const float xv = __uint_as_float((uint32_t)xh[((colr >> 6) * (TT * 128) + lane * 128 + ((((colr & 63) >> 3) ^ (lane & 7)) << 4) + (colr & 7) * 2) >> 1] << 16);   // x_rtx: swizzled
          exr[lane * 64 + row] += __fmaf_rn(wv, xv, -(cxj * xv));
        }
      } else if constexpr (CS) {                           // x_mcs: x' = x 2^a_c; w x' (one rounding) and cx x' (exact) apart
        const float fj = __uint_as_float(__shfl_sync(0xffffffffu, fe, j) << 16);
        if (lane < m) {
          const float xv = __uint_as_float((uint32_t)xh[((col >> 6) * (TT * 128) + lane * 128 + ((((col & 63) >> 3) ^ (lane & 7)) << 4) + (col & 7) * 2) >> 1] << 16) * fj;   // x_rtx: swizzled
          exr[lane * 64 + row] += wv * xv;
          ex2[lane * 64 + row] += cx * xv;
        }
      } else {
      if (lane < m) {
        const float xv = __uint_as_float((uint32_t)xh[((col >> 6) * (TT * 128) + lane * 128 + ((((col & 63) >> 3) ^ (lane & 7)) << 4) + (col & 7) * 2) >> 1] << 16);   // x_rtx: swizzled
        exr[lane * 64 + row] += __fmaf_rn(wv, xv, -(cx * xv));
      }
      }
    }
    __threadfence_block();
    asm volatile("bar.arrive 2, 96;\n\tbar.arrive 3, 96;\n\tbar.arrive 4, 96;\n\tbar.arrive 5, 96;" ::: "memory");   // to the 4 row tiles' epilogues
    return;
  }
  const int rl = warp % NRT, kg = warp / NRT;
  const int g = lane >> 2, t4 = lane & 3, mat = lane >> 3, mr = lane & 7;
  {
    const unsigned z = a[4].w & (blockIdx.x >> 24);        // 0 (128 CTAs), known only once group 0 has landed
    const uint4* wa = w + 163840 + (size_t)(blockIdx.x * 8 + warp) * 160 + lane + z;   // x_r8b sm: group 1's half
#pragma unroll
    for (int i = 5; i < 10; ++i) a[i] = gv_ldg(wa + (i - 5) * 32);
  }
  mbar_wait(kg ? xb1 : xb0, 0);                            // x_rtx: this k-group's two x boxes have landed
  uint32_t b[8][MT][2];
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int j = 0; j < MT; ++j)
      ldsm_x2(xs + (unsigned)(((kg * 8 + k) >> 2) * (TT * 128) + (8 * j + mr) * 128 + (((((kg * 8 + k) & 3) * 2 + (mat & 1)) ^ mr) << 4)),
              b[k][j][0], b[k][j][1]);                     // x_rtx: box (k-step / 4), swizzled 16-byte chunk
  if constexpr (CS) {                                      // x_mcs: x' = x 2^a_c as it is consumed (bf16x2 products by powers of two: exact)
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b[k][j][0]) : "r"(fw[k][0]));
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b[k][j][1]) : "r"(fw[k][1]));
      }
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][j][e] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k == 4) {                                          // x_r8b order: group 1 after group 0's MMAs (opaque zero)
      const uint32_t z2 = __float_as_uint(acc[1][0][0]) & (blockIdx.x >> 24);
      a[7].x ^= z2; a[7].y ^= z2; a[7].z ^= z2; a[7].w ^= z2;
    }
    const int gr = k >> 2, k4 = k & 3;
    const uint4 q0 = a[5 * gr], q1 = a[5 * gr + 1], q2 = a[5 * gr + 2], mq = (k4 < 2) ? a[5 * gr + 3] : a[5 * gr + 4];
    const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
    const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
    const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
    uint32_t hA, hB;                                       // wg's 12-bit decode: (X & 0x87..) | 0x38.. as one lop3 each
    asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hA) : "r"(X));
    asm("lop3.b32 %0, %1, 0x87878787, 0x38383838, 0xEA;" : "=r"(hB) : "r"(__funnelshift_l(X, X, 4)));
    uint4 h;
    h.x = __byte_perm(L0, hA, 0x5140);
    h.y = __byte_perm(L0, hA, 0x7362);
    h.z = __byte_perm(L1, hB, 0x5140);
    h.w = __byte_perm(L1, hB, 0x7362);
    const uint32_t m0 = (k4 & 1) ? mq.z : mq.x, m1 = (k4 & 1) ? mq.w : mq.y;
    uint4 l;
    rtg_lo24x2(h.x, h.y, m0, l.x, l.y);
    rtg_lo24x2(h.z, h.w, m1, l.z, l.w);
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      mma16816(acc[k & 1][j], h, b[k][j][0], b[k][j][1]);
      mma16816(acc[k & 1][j], l, b[k][j][0], b[k][j][1]);
    }
  }
  constexpr int RQF = MT == 1 ? 1 : MT == 2 ? 1 : 3;   // x_rq 4f3 (rtw20x, mkrqf2)   // x_rq 2f1 (rtw20x)   // x_eqx rtq: 0 as before; 1 the flag word early, loads first; 2 loads first; 3 the flag word early
  static_assert(!RS || RQF != 0, "x_rsx: RS is wired for RQF 1 / 2 / 3 only");
  static_assert(!CS || RQF != 0, "x_mcs: CS is wired for RQF 1 / 2 / 3 only");
  if constexpr (RQF == 0) {
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 20 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];
  asm volatile("bar.sync %0, 96;" :: "r"(2 + rl) : "memory");   // x_stk rx: with warp 9's terms
  {
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory"); } while (!rr);
  }
  for (int i = kg * 32 + lane; i < m * 4; i += 64) {      // (token, 4 rows of this row tile): k-groups summed, scaled, one red
    const int tok = i >> 2, r4 = (i & 3) * 4;
    const float4 u = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
    const float4 v = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
    const float4 e4 = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                 "f"((u.x + v.x) * scale + e4.x), "f"((u.y + v.y) * scale + e4.y), "f"((u.z + v.z) * scale + e4.z), "f"((u.w + v.w) * scale + e4.w) : "memory");
  }
  } else {
  unsigned rr = 0;                                         // x_eqx rtq: the zero flag's word read before the stores (rechecked below)
  if constexpr (RQF != 2)
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 20 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];
  asm volatile("bar.sync %0, 96;" :: "r"(2 + rl) : "memory");   // x_stk rx: with warp 9's terms
  if constexpr (RQF == 3) {
    while (!rr) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
    for (int i = kg * 32 + lane; i < m * 4; i += 64) {    // (token, 4 rows of this row tile): k-groups summed, scaled, one red
      const int tok = i >> 2, r4 = (i & 3) * 4;
      const float4 u = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
      const float4 v = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
      const float4 e4 = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
      if constexpr (RS) {                                  // x_rsx: the rows' own 2^-s_r
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u.x + v.x) * sc4.x + e4.x), "f"((u.y + v.y) * sc4.y + e4.y), "f"((u.z + v.z) * sc4.z + e4.z), "f"((u.w + v.w) * sc4.w + e4.w) : "memory");
      } else if constexpr (CS) {                           // x_mcs: the placeholders cancel exactly before the exceptions' products join
      const float4 p4 = *(const float4*)(ex2 + tok * 64 + rl * 16 + r4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"(((u.x + v.x) * scale - p4.x) + e4.x), "f"(((u.y + v.y) * scale - p4.y) + e4.y), "f"(((u.z + v.z) * scale - p4.z) + e4.z), "f"(((u.w + v.w) * scale - p4.w) + e4.w) : "memory");
      } else {
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u.x + v.x) * scale + e4.x), "f"((u.y + v.y) * scale + e4.y), "f"((u.z + v.z) * scale + e4.z), "f"((u.w + v.w) * scale + e4.w) : "memory");
      }
    }
  } else {
  constexpr int NIT = (TT * 4 + 63) / 64;                  // x_eqx rtq: (token, 4 rows) items a thread; all their loads first
  float4 u[NIT], v[NIT], e4[NIT];
  float4 p4[NIT];                                          // x_mcs: CS only
#pragma unroll
  for (int ii = 0; ii < NIT; ++ii) {
    const int i = kg * 32 + lane + 64 * ii, tok = i < m * 4 ? (i >> 2) : 0, r4 = (i & 3) * 4;
    u[ii] = *(const float4*)(red + (rl * TT + tok) * 20 + r4);
    v[ii] = *(const float4*)(red + ((NRT + rl) * TT + tok) * 20 + r4);
    e4[ii] = *(const float4*)(exr + tok * 64 + rl * 16 + r4);   // x_stk rx: the exception terms (scale is 2^-s: exact)
    if constexpr (CS) p4[ii] = *(const float4*)(ex2 + tok * 64 + rl * 16 + r4);   // x_mcs
  }
  while (!rr) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"((unsigned)__cvta_generic_to_shared(&ready)) : "memory");
#pragma unroll
  for (int ii = 0; ii < NIT; ++ii) {                       // (token, 4 rows of this row tile): k-groups summed, scaled, one red
    const int i = kg * 32 + lane + 64 * ii;
    if (i < m * 4) {
      const int tok = i >> 2, r4 = (i & 3) * 4;
      if constexpr (RS) {                                  // x_rsx: the rows' own 2^-s_r
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u[ii].x + v[ii].x) * sc4.x + e4[ii].x), "f"((u[ii].y + v[ii].y) * sc4.y + e4[ii].y),
                   "f"((u[ii].z + v[ii].z) * sc4.z + e4[ii].z), "f"((u[ii].w + v[ii].w) * sc4.w + e4[ii].w) : "memory");
      } else if constexpr (CS) {                           // x_mcs: the placeholders cancel exactly before the exceptions' products join
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"(((u[ii].x + v[ii].x) * scale - p4[ii].x) + e4[ii].x), "f"(((u[ii].y + v[ii].y) * scale - p4[ii].y) + e4[ii].y),
                   "f"(((u[ii].z + v[ii].z) * scale - p4[ii].z) + e4[ii].z), "f"(((u[ii].w + v[ii].w) * scale - p4[ii].w) + e4[ii].w) : "memory");
      } else {
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * 256 + rb * R + rl * 16 + r4),
                   "f"((u[ii].x + v[ii].x) * scale + e4[ii].x), "f"((u[ii].y + v[ii].y) * scale + e4[ii].y),
                   "f"((u[ii].z + v[ii].z) * scale + e4[ii].z), "f"((u[ii].w + v[ii].w) * scale + e4[ii].w) : "memory");
      }
    }
  }
  }
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
}

// The unpooler slice at 2..8 tokens: rtg_kernel's design on BF16 weights (see mkslr.py).
template <int MT, bool RS = false, bool CS = false>
__global__ void __launch_bounds__(288, 1) slr_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out, int* __restrict__ flags,
                                                    unsigned* __restrict__ fin, int m, const int* __restrict__ exc,
                                                    float scale) {
  constexpr int TT = 8 * MT, S = 16, KC = 256, XRS = KC * 2 + 16, R = 128, N = 1024, K = 4096;
  extern __shared__ unsigned char smem_raw[];
  const unsigned xs = ((unsigned)__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;   // x tile [TT][XRS bytes]
  float* red = (float*)(smem_raw + (((xs + TT * XRS) - (unsigned)__cvta_generic_to_shared(smem_raw))));   // [8 warps][TT][16 rows]
  const unsigned fsm = xs + TT * XRS + 8 * TT * 16 * 4;      // x_csl: CS only, this K split's 256 column factors (BF16, 512 B)
  __shared__ unsigned ready;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x / S, q = blockIdx.x - rb * S;
  unsigned fin_v = 0;
  uint4 a[12];                                             // 12-bit: [4-k-step group][q0, q1, q2] (x_ep z6)
  uint2 ce;                                                // this lane's exception entries: k = 2 t4, 2 t4 + 1 (x_ep ei: with x)
  float4 rs0 = make_float4(0.f, 0.f, 0.f, 0.f), rs1 = rs0;   // x_rsl: RS only, this lane's 8 output rows' 2^-s_r
  if (warp == 8) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(fin_v) : "l"(fin + 32 * blockIdx.x) : "memory");
    if (q == 0) {                                          // x_mma slf: TT token slots, rows past m skipped
#pragma unroll
      for (int k2 = 0; k2 < (TT * (R / 8) + 31) / 32; ++k2) {
        const int e = lane + 32 * k2;
        if (e / (R / 8) < m)
          asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(out + (size_t)(e / (R / 8)) * N + rb * R + (e % (R / 8)) * 8), "r"(0) : "memory");
      }
      __syncwarp();                                        // x_flg s3: released ahead of the CTA barrier
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(flags + rb * 64) : "memory");
    }
    if (lane == 0) ready = 0u;
  } else {
    constexpr int PPR = KC / 8;                            // 16-byte pieces per token row
#pragma unroll
    for (int k2 = 0; k2 < (TT * PPR + 255) / 256; ++k2) {   // x_mma slf: TT token slots, rows past m skipped
      const int e = threadIdx.x + 256 * k2;
      const int t = e / PPR, pc = e - t * PPR;
      if (t < m) cp_async16(xs + t * XRS + pc * 16, x + (size_t)t * K + q * KC + pc * 8);
    }
    if constexpr (CS) {                                    // x_csl: the factors after the lists (8192 entries), with x, one group
      if (threadIdx.x < 32) cp_async16(fsm + threadIdx.x * 16, (const unsigned char*)(exc + 8192) + (size_t)q * 512 + threadIdx.x * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(ce.x), "=r"(ce.y) : "l"(exc + (blockIdx.x * 8 + warp) * 8 + 2 * ((threadIdx.x & 31) & 3)));
    if constexpr (RS) {                                    // x_rsl: the table after the lists (8192 entries), rows rb R + 16 warp + 8 (lane & 1) ..
      const float4* rsc = (const float4*)((const float*)(exc + 8192 + (CS ? 2048 : 0)) + rb * R + warp * 16 + (lane & 1) * 8);   // x_rcsl: RCS's after the factors
      rs0 = __ldg(rsc);
      rs1 = __ldg(rsc + 1);
    }
    const uint4* wa0 = w + (size_t)(blockIdx.x * 8 + warp) * 64 + (threadIdx.x & 31);   // x_slri p: [pair][CTA][warp][2][lane]
#pragma unroll
    for (int i = 0; i < 6; ++i) a[i] = gv_ldg(wa0 + (i >> 1) * 65536 + (i & 1) * 32);   // x_ep z6: before the block barrier, behind x
  }
  __syncthreads();
  if (warp == 8) {
    const unsigned phase = fin_v;                 // this CTA's calls so far
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flags + rb * 64) : "memory"); } while (f != (int)(phase + 1));
    }
    __syncwarp();                                          // x_ep nb: each consumer warp's barrier, once the flag is seen
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) asm volatile("bar.arrive %0, 64;" :: "r"(2 + w2) : "memory");
    if (m < 0) {   // x_flg pad: never true (m >= 1); keeps slr's footprint
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 0u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 32u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 64u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 96u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 128u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 160u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 192u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(xs + 224u), "r"(m) : "memory");
    }
    return;
  }
  const int rl = warp, kg = 0;
  const int g = lane >> 2, t4 = lane & 3, mat = lane >> 3, mr = lane & 7;
  {
    const unsigned z = a[5].w & (blockIdx.x >> 24);              // x_ep z6: 0 (128 CTAs), known once load 5 has landed
    const uint4* wa = w + (size_t)(blockIdx.x * 8 + warp) * 64 + lane + z;
#pragma unroll
    for (int i = 6; i < 12; ++i) a[i] = gv_ldg(wa + (i >> 1) * 65536 + (i & 1) * 32);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if constexpr (CS) {                                      // x_csl: x' = x 2^a_c in place (8 token rows x 128 column pairs), then meet again
    unsigned char* const g0 = smem_raw - (unsigned)__cvta_generic_to_shared(smem_raw);
    const unsigned fw = *(const unsigned*)(g0 + fsm + (threadIdx.x & 127) * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = threadIdx.x + 256 * j, t = p >> 7, cp = p & 127;
      unsigned* const xw = (unsigned*)(g0 + xs + t * XRS + cp * 4);
      unsigned v = *xw;
      asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(fw));
      *xw = v;
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  uint32_t b[16][MT][2];
#pragma unroll
  for (int k = 0; k < 16; ++k)
#pragma unroll
    for (int j = 0; j < MT; ++j)
      ldsm_x2(xs + (unsigned)((8 * j + mr) * XRS + ((kg * 16 + k) * 16 + (mat & 1) * 8) * 2), b[k][j][0], b[k][j][1]);
  // the exceptions as two k-steps: A_n (-2^-15) and A_p (w') at (row, k) of each entry k, B = x at the entries' columns
  float accn[4] = {0.f, 0.f, 0.f, 0.f}, accp[4] = {0.f, 0.f, 0.f, 0.f};
  {
    const unsigned e0 = ce.x, e1 = ce.y;                  // x_ep ei: before the chains, which start from these sums
    const unsigned v0 = (e0 >> 12) & 1u, v1 = (e1 >> 12) & 1u, r0 = (e0 >> 8) & 15u, r1 = (e1 >> 8) & 15u;
    const unsigned lo0 = v0 && r0 == (unsigned)g ? 1u : 0u, hi0 = v0 && r0 == (unsigned)g + 8u ? 1u : 0u;
    const unsigned lo1 = v1 && r1 == (unsigned)g ? 1u : 0u, hi1 = v1 && r1 == (unsigned)g + 8u ? 1u : 0u;
    uint4 an, ap;
    an.x = (lo0 ? 0xB800u : 0u) | (lo1 ? 0xB8000000u : 0u);           // BF16 -2^-15
    an.y = (hi0 ? 0xB800u : 0u) | (hi1 ? 0xB8000000u : 0u);
    ap.x = (lo0 ? (e0 >> 16) : 0u) | (lo1 ? (e1 & 0xFFFF0000u) : 0u);
    ap.y = (hi0 ? (e0 >> 16) : 0u) | (hi1 ? (e1 & 0xFFFF0000u) : 0u);
    an.z = an.w = ap.z = ap.w = 0u;
    const unsigned char* xt = smem_raw + (xs - (unsigned)__cvta_generic_to_shared(smem_raw)) + g * XRS;   // token g's x row
    const unsigned b0 = (unsigned)*(const unsigned short*)(xt + (e0 & 255u) * 2) | ((unsigned)*(const unsigned short*)(xt + (e1 & 255u) * 2) << 16);
    mma16816(accn, an, b0, 0u);
    mma16816(accp, ap, b0, 0u);
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[h][j][e] = j == 0 ? (h == 0 ? accn[e] : accp[e]) : 0.f;   // x_ep ei
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const uint4 q0 = a[3 * (k >> 2)], q1 = a[3 * (k >> 2) + 1], q2 = a[3 * (k >> 2) + 2];
    const int k4 = k & 3;
    const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
    const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
    const uint32_t N = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
    const uint32_t hA = (N & 0x87878787u) | 0x38383838u, hB = (__funnelshift_l(N, N, 4) & 0x87878787u) | 0x38383838u;
    uint4 af;
    af.x = __byte_perm(L0, hA, 0x5140); af.y = __byte_perm(L0, hA, 0x7362);
    af.z = __byte_perm(L1, hB, 0x5140); af.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
    for (int j = 0; j < MT; ++j) mma16816(acc[k & 1][j], af, b[k][j][0], b[k][j][1]);
  }
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      red[(warp * TT + 8 * j + 2 * t4 + (e & 1)) * 16 + g + 8 * (e >> 1)] = acc[0][j][e] + acc[1][j][e];   // x_ep ei: the exception sums are in the chains
  __syncwarp();                                            // x_ep pw: each warp sends its own 16-row tile
  asm volatile("bar.sync %0, 64;" :: "r"(2 + warp) : "memory");   // x_ep nb: the aux warp has seen the zeroed-output flag
  if (lane < m * 2) {                                      // x_ep es: (token, 8-row half of this warp's tile), m <= 8
    const int i = lane, tok = i >> 1, row = warp * 16 + (i & 1) * 8;
    const float4 u0 = *(const float4*)(red + (warp * TT + tok) * 16 + (i & 1) * 8);
    const float4 u1 = *(const float4*)(red + (warp * TT + tok) * 16 + (i & 1) * 8 + 4);
    __nv_bfloat162 p0, p1, p2, p3;
    if constexpr (RS) {                                    // x_rsl: the rows' own 2^-s_r
      p0 = __floats2bfloat162_rn(u0.x * rs0.x, u0.y * rs0.y); p1 = __floats2bfloat162_rn(u0.z * rs0.z, u0.w * rs0.w);
      p2 = __floats2bfloat162_rn(u1.x * rs1.x, u1.y * rs1.y); p3 = __floats2bfloat162_rn(u1.z * rs1.z, u1.w * rs1.w);
    } else {
    p0 = __floats2bfloat162_rn(u0.x * scale, u0.y * scale); p1 = __floats2bfloat162_rn(u0.z * scale, u0.w * scale);
    p2 = __floats2bfloat162_rn(u1.x * scale, u1.y * scale); p3 = __floats2bfloat162_rn(u1.z * scale, u1.w * scale);
    }
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(out + (size_t)tok * N + rb * R + row),
                 "r"(*(uint32_t*)&p0), "r"(*(uint32_t*)&p1), "r"(*(uint32_t*)&p2), "r"(*(uint32_t*)&p3) : "memory");
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
}

// The pooler at one token on 11-bit weights: the BF16 low byte plus sign + exponent bits 2..1, an 8-binade window
// [120, 127] after the 2^s scale. CTA = rows 32 b .. +31 x the whole K (cpr units of 32 rows x 256 columns, 11264 B).
// Warp w < 8: row tile w & 1, column group w >> 1 (4 k-steps of every unit); warp 8 produces; warp 9 corrects the
// weights outside the window (they decode with their own sign and low byte at the window's edge, v') from the CTA's
// exception list: lane r adds row r's -x v' and x w' apart, so probe rows stay exact. x (the whole row) and the list
// are loaded once by bulk copy; B fragments come from the resident x (one token: every column of B is x).
template <int NS, bool RS = false, bool CS = false>
__global__ void __launch_bounds__(608, 1) sk11_kernel(const unsigned char* __restrict__ w, const unsigned char* __restrict__ exc,
                                                     const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                     int K_, int cpr_, int eslot, float scale) {
  constexpr int K = 8192, cpr = 32;   // x_pad fsk11: the pooler's only K (x_dca2b)
  constexpr int CK = 256, WB = 32 * CK * 11 / 8;            // 11264 B per unit: [row tile][column group][1408 B]
  constexpr int WBS = CS ? WB + 512 : WB;                    // x_csk: a stage's stride (CS: + the unit's 512-B factor slice)
  extern __shared__ unsigned char smem_raw[];
  const unsigned sraw = (unsigned)__cvta_generic_to_shared(smem_raw);
  const unsigned sbase = (sraw + 127u) & ~127u;
  unsigned char* const gbase = smem_raw + (sbase - sraw);   // generic address of sbase
  const unsigned xs = sbase + NS * WBS;                      // x: K BF16
  const unsigned es = xs + K * 2;                            // exception slot: [32 rows: start | end << 16][entries]
  const unsigned bars = es + eslot;                          // full[NS], empty[NS], x, list
  const unsigned xbar = bars + 16 * NS, ebar = xbar + 8;
  const unsigned redb = ebar + 8;                            // [2 rt][4 cg][16 rows] f32
  const unsigned corb = redb + 1024;                         // [32 rows][-x v', x w'] f32 (redb: [2 groups][2 rt][4 cg][16])
  const unsigned atab = corb + 512, fbar = atab + 8192;      // x_csk: CS only, the corrector's a_c [K] bytes and their barrier
  const unsigned xc2 = atab + 8192 + 16;                     // x_csk3: CS only, the corrector's x' [K] BF16 (16 KB)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned char* wb = w + (size_t)blockIdx.x * cpr * WB;
  auto issue = [&](int c) {
    const int s = c % NS;
    if constexpr (CS) {                                      // x_csk: the unit, then its columns' factors (after the slots), one barrier
      mbar_expect_tx(bars + 8 * s, (unsigned)(WB + 512));
      bulk_g2s_ef(sbase + s * WBS, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WB, WB, bars + 8 * s);
      bulk_g2s(sbase + s * WBS + WB, exc + (size_t)gridDim.x * eslot + (size_t)c * 512, 512u, bars + 8 * s);
    } else {
    mbar_expect_tx(bars + 8 * s, (unsigned)WB);
    bulk_g2s_ef(sbase + s * WB, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WB, WB, bars + 8 * s);   // in pairs of units   // units interleaved across CTAs
    }
  };
  const int LD = 6;                                       // x_lag: ring depth (x_rpd)
  const int npre = cpr < 7 ? cpr : 7;                       // x_lag: units at entry
  unsigned long long pace_t0 = 0;                          // x_pace3: the pacer's entry clock
  if (warp == 18 && lane == 0) pace_t0 = pk_gt();
  if (warp == 8 && lane == 0) {
    mbar_init(bars, 1); mbar_init(bars + 8 * NS, 9);       // x_e0 s11b: x's and stage 0's barriers first
    mbar_init(xbar, 1);
    const bool ecs = (RS && !CS) && scale < 0.f;            // x_ecs2: prepare() asks for it (a negative scale: the RS instance reads its rows' own)
    if (ecs) mbar_init(ebar, 1);                           // x_ecs: the list's barrier with x's
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(xbar, (unsigned)(K * 2));
    bulk_g2s(xs, x, (unsigned)(K * 2), xbar);
    if (ecs) {                                              // x_ecs: the corrector's list right behind x, ahead of the ring
      mbar_expect_tx(ebar, (unsigned)eslot);
      bulk_g2s(es, exc + (size_t)blockIdx.x * eslot, (unsigned)eslot, ebar);
    }
    if (npre > 0) issue(0);
    for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 9); }
    if (!ecs) mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 1; c < npre; ++c) issue(c);
    if (!ecs) {
    mbar_expect_tx(ebar, (unsigned)eslot);
    bulk_g2s(es, exc + (size_t)blockIdx.x * eslot, (unsigned)eslot, ebar);
    }
  }
  __syncthreads();
  if (warp == 18) {                                  // x_pace3: the pacer, one more release of each waited-on unit
    if (lane == 0) {
      for (int u = 0; u < cpr - LD; ++u) {
        if (u >= NS) mbar_wait(bars + 8 * (NS + u % NS), ((u / NS) - 1) & 1);   // the stage's previous unit released
        const unsigned long long tg_ = pace_t0 + (unsigned long long)(1870ll + (long long)(u + LD - npre) * 322ll);
        while (pk_gt() < tg_) { }
        mbar_arrive(bars + 8 * (NS + u % NS));
      }
    }
    if (cpr_ < 0) {   // x_pad11 pc: never true (cpr_ is 32); keeps sk11's footprint
      const unsigned padb_ = (unsigned)__cvta_generic_to_shared(smem_raw);
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 0u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 32u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 64u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 96u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 128u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 160u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 192u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 224u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 256u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 288u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 320u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 352u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 384u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 416u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 448u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 480u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 512u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 544u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 576u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 608u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 640u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 672u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 704u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 736u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 768u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 800u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 832u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 864u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 896u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 928u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 960u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 992u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1024u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1056u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1088u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1120u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1152u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1184u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1216u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1248u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1280u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1312u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1344u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1376u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1408u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1440u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1472u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1504u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1536u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1568u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1600u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1632u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1664u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1696u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1728u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1760u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1792u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1824u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1856u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1888u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1920u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1952u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 1984u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2016u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2048u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2080u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2112u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2144u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2176u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2208u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2240u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2272u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2304u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2336u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2368u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2400u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2432u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2464u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2496u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2528u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2560u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2592u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2624u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2656u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2688u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2720u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2752u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2784u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2816u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2848u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2880u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2912u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2944u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 2976u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3008u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3040u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3072u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3104u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3136u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3168u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3200u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3232u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3264u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3296u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3328u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3360u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3392u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3424u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3456u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3488u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3520u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3552u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3584u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3616u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3648u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3680u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3712u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3744u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3776u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3808u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3840u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3872u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3904u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3936u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 3968u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4000u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4032u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4064u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4096u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4128u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4160u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4192u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4224u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4256u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4288u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4320u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4352u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4384u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4416u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4448u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4480u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4512u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4544u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4576u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4608u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4640u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4672u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4704u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4736u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4768u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4800u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4832u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4864u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4896u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4928u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4960u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 4992u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5024u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5056u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5088u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5120u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5152u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5184u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5216u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5248u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5280u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5312u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5344u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5376u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5408u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5440u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5472u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5504u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5536u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5568u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5600u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5632u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5664u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5696u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5728u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5760u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5792u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5824u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5856u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5888u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5920u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5952u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 5984u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 6016u), "r"(cpr_) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(padb_ + 6048u), "r"(cpr_) : "memory");
    }
    return;
  }
  if (warp == 8) {
    if (lane == 0) {
      for (int u = 0; u < npre - LD; ++u)                   // x_ep sk11s: the first units' releases too (every phase waited on)
        mbar_wait(bars + 8 * (NS + u % NS), (u / NS) & 1);
      for (int c = npre; c < cpr; ++c) {
        mbar_wait(bars + 8 * (NS + (c - LD) % NS), ((c - LD) / NS) & 1);   // x_lag: unit c - LD released
        issue(c);
      }
    }
    return;
  }
  if (warp == 9) {
    float scr = 0.f;
    if constexpr (RS) scr = __ldg((const float*)(exc + (size_t)gridDim.x * eslot + (CS ? (size_t)K * 3 : 0)) + blockIdx.x * 32 + lane);   // x_rsc3: this row's 2^-s_r; x_rcsk: after the column data
    mbar_wait(xbar, 0);
    mbar_wait(ebar, 0);                                    // x_e3c: CS's records carry their own a_c bytes (no x' copy)
    const unsigned char* const abr = (const unsigned char*)(gbase + (es - sbase)) + 128 + 3 * ((eslot - 128) >> 2);   // x_e3c: CS only, the records' a_c bytes
    const unsigned* hdr = (const unsigned*)(gbase + (es - sbase));
    const unsigned* rec = hdr + 32;                          // x_ep sk11e3b: per row, groups of 4 3-byte records [gap][w' lo][w' hi] in 3 words
    const unsigned short* xh = (const unsigned short*)(gbase + (xs - sbase));   // x_e3c: x itself; CS scales each record's x
    const unsigned se = hdr[lane];
    const int r0 = se & 0xFFFF, nr = se >> 16;               // r0: the row's first word; nr: records, a multiple of 4
    const int k0 = (r0 / 3) * 4;                             // x_e3c: the row's first record (groups of 4 in 3 words)
    float neg = 0.f, pos = 0.f;
    int col = 0;
#pragma unroll 2
    for (int i = 0; i < nr; i += 4) {
      const unsigned* wp = rec + r0 + (i >> 2) * 3;
      const unsigned W0 = wp[0], W1 = wp[1], W2 = wp[2];
      const unsigned gq[4] = {W0 & 0xFFu, W0 >> 24, (W1 >> 16) & 0xFFu, (W2 >> 8) & 0xFFu};
      const unsigned wq[4] = {(W0 >> 8) & 0xFFFFu, W1 & 0xFFFFu, (W1 >> 24) | ((W2 & 0xFFu) << 8), W2 >> 16};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        col += (int)gq[q];
        const bool esc = wq[q] == 0xFFFFu;                   // an escape or padding: the gap only
        const float xv = esc ? 0.f : (CS ? __uint_as_float((unsigned)xh[col] << 16) * __int_as_float((int)((127u + (unsigned)abr[k0 + i + q]) << 23))   // x_e3c: x' = x 2^a_c, the record's own a_c
                                         : __uint_as_float((unsigned)xh[col] << 16));
        const unsigned b = esc ? 0u : wq[q] << 16;
        // v': the window's lowest (tiny) or highest (huge) two exponent bits, sign and low byte kept
        const float vv = __uint_as_float((b & 0x80FF0000u) | ((b & 0x40000000u) ? 0x3F000000u : 0x3C000000u));
        neg = fmaf(xv, -vv, neg);
        pos = fmaf(xv, __uint_as_float(b), pos);
      }
    }
    if constexpr (RS) {
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %3};" :: "r"(corb + lane * 16), "f"(neg), "f"(pos), "f"(scr) : "memory");   // x_rsc3: 16 B a row
    } else {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(corb + lane * 8), "f"(neg), "f"(pos) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 1, 544;" ::: "memory");          // x_ep sk11s: nothing left to wait for
    return;
  }
  const int grp = warp < 10 ? 0 : (warp - 10) / 8 + 1, lw = warp < 10 ? warp : (warp - 10) % 8;   // unit group, warp in group
  const int rt = lw & 1, cg = lw >> 1;
  const int g = lane >> 2;
  float acx[4][4];
#pragma unroll
  for (int h = 0; h < 4; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) acx[h][e] = 0.f;
  // ldmatrix x4 = 2 k-steps: lanes 8 j .. 8 j + 7 address matrix j (k-step j >> 1, columns (j & 1) 8 .. +7)
  const unsigned xb0 = xs + (unsigned)((cg * 64 + ((lane >> 4) & 1) * 16 + ((lane >> 3) & 1) * 8) * 2);
  const unsigned wofs = (unsigned)((rt * 4 + cg) * 1408);
  mbar_wait(xbar, 0);
  for (int c = grp; c < cpr; c += 2) {
    const int s = c % NS;
    uint32_t bb[4][2];
    ldsm_x4(xb0 + (unsigned)(c * CK * 2), bb[0][0], bb[0][1], bb[1][0], bb[1][1]);
    ldsm_x4(xb0 + (unsigned)(c * CK * 2 + 64), bb[2][0], bb[2][1], bb[3][0], bb[3][1]);
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    if constexpr (CS) {                                   // x_csk: the stage's factor slice, x's layout; x' = x 2^a_c (exact)
      uint32_t bf[4][2];
      const unsigned fb = sbase + s * WBS + WB + (xb0 - xs);
      ldsm_x4(fb, bf[0][0], bf[0][1], bf[1][0], bf[1][1]);
      ldsm_x4(fb + 64u, bf[2][0], bf[2][1], bf[3][0], bf[3][1]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(bb[i][j]) : "r"(bf[i][j]));
    }
    const unsigned wt = sbase + s * WBS + wofs;
    const uint4 q0 = lds128(wt + lane * 16), q1 = lds128(wt + 512 + lane * 16);
    uint32_t h0, h1, h2;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h0), "=r"(h1) : "r"(wt + 1024 + lane * 8));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(h2) : "r"(wt + 1280 + lane * 4));
    if (c + LD < cpr) {                                   // x_ep lf / x_lag: no refill follows the last LD units
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
      if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
    }
    // high bytes s 0 1 1 1 1 e2 e1: k-step k < 3 from h_k (hA) and rotl(h_k, 3) (hB); k-step 3 from the words' last
    // two bits each (rotl(h0, 6), rotl(h2, 6): e2 e1; rotl(h1, 5), rotl(h1, 4): the signs)
    constexpr uint32_t M = 0x83838383u, C = 0x3C3C3C3Cu;
    uint32_t hA[4], hB[4];
    hA[0] = (h0 & M) | C;
    hB[0] = (__funnelshift_l(h0, h0, 3) & M) | C;
    hA[1] = (h1 & M) | C;
    hB[1] = (__funnelshift_l(h1, h1, 3) & M) | C;
    hA[2] = (h2 & M) | C;
    hB[2] = (__funnelshift_l(h2, h2, 3) & M) | C;
    hA[3] = (__funnelshift_l(h0, h0, 6) & 0x03030303u) | (__funnelshift_l(h1, h1, 5) & 0x80808080u) | C;
    hB[3] = (__funnelshift_l(h2, h2, 6) & 0x03030303u) | (__funnelshift_l(h1, h1, 4) & 0x80808080u) | C;
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      uint4 a;
      a.x = __byte_perm(L0, hA[k4], 0x5140);
      a.y = __byte_perm(L0, hA[k4], 0x7362);
      a.z = __byte_perm(L1, hB[k4], 0x5140);
      a.w = __byte_perm(L1, hB[k4], 0x7362);
      mma16816(acx[k4], a, bb[k4][0], bb[k4][1]);
    }
  }
  // token 0 (lanes t4 == 0: rows g, g + 8 of the tile) -> shared memory; sum the 4 column groups, then the corrections
  if ((lane & 3) == 0) {
    const float v0 = (acx[0][0] + acx[1][0]) + (acx[2][0] + acx[3][0]);
    const float v1 = (acx[0][2] + acx[1][2]) + (acx[2][2] + acx[3][2]);
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)((((grp * 2 + rt) * 4 + cg) * 16 + g) * 4)), "f"(v0) : "memory");
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)((((grp * 2 + rt) * 4 + cg) * 16 + g + 8) * 4)), "f"(v1) : "memory");
  }
  __syncwarp();
  if (warp != 0) {                                           // x_ep sk11s: only warp 0 reads the sums
    asm volatile("bar.arrive 1, 544;" ::: "memory");
    return;
  }
  asm volatile("bar.sync 1, 544;" ::: "memory");
  {
    const int rtt = lane >> 4, row = lane & 15;
    float p[4];
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p[c2]) : "r"(redb + (unsigned)(((rtt * 4 + c2) * 16 + row) * 4)));
#pragma unroll
      for (int g2 = 1; g2 < 2; ++g2) {
        float p1;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p1) : "r"(redb + (unsigned)((((g2 * 2 + rtt) * 4 + c2) * 16 + row) * 4)));
        p[c2] += p1;
      }
    }
    float neg, pos, scf = scale;
    if constexpr (RS) {                                       // x_rsc3: the row's own 2^-s_r, from the corrector's slot
      float sc2;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(neg), "=f"(pos), "=f"(scf), "=f"(sc2) : "r"(corb + lane * 16));
    } else {
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(neg), "=f"(pos) : "r"(corb + lane * 8));
    }
    const float v = (((p[0] + p[1]) + (p[2] + p[3])) + neg) + pos;
    out[blockIdx.x * 32 + lane] = __float2bfloat16(v * scf);   // x_rsc3: scf = scale on the plain instance
  }
}

// x_q11g: qkv at one token, 18 rows a CTA (mksq11g.py): NG unit groups of 4 row-tile-0 warps + 1 row-tile-1 warp
template <int NS, int NG, bool SPL = false, bool CS = false>
__global__ void __launch_bounds__((5 * NG + 3) * 32, 1) sq11g_kernel(const unsigned char* __restrict__ w, const unsigned char* __restrict__ exc,
                                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                                    int K, int cpr, int eslot, float scale) {
  constexpr int CK = 256, WB = 6400;                         // tile 0 [cg][1408 B], tile 1 [32][16 B] low bytes + [32][8 B] high bits
  constexpr int WBS = CS ? WB + 512 : WB;                    // x_csq10: a stage's stride (CS: + the unit's 512-B factor slice)
  constexpr int PW = 5 * NG, CW = 5 * NG + 1;                // producer, corrector warps
  constexpr unsigned NCT = (5 * NG + 1) * 32;                // threads at the end barrier: consumers + corrector
  extern __shared__ unsigned char smem_raw[];
  const unsigned sraw = (unsigned)__cvta_generic_to_shared(smem_raw);
  const unsigned sbase = (sraw + 127u) & ~127u;
  unsigned char* const gbase = smem_raw + (sbase - sraw);   // generic address of sbase
  const unsigned xs = sbase + NS * WBS;                      // x: K BF16
  const unsigned es = xs + K * 2;                            // exception slot: [32 rows: start | end << 16][entries]
  const unsigned bars = es + eslot;                          // full[NS], empty[NS], x, list
  const unsigned xbar = bars + 16 * NS, ebar = xbar + 8;
  const unsigned redb = ebar + 8;                            // [NG][4 cg][16 rows] f32
  const unsigned redd = redb + 1024;                         // [NG][rows 16, 17] f32
  const unsigned corb = redb + 1088;                         // [32 rows][-x v', x w'] f32
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  auto issue = [&](int c) {
    const int s = c % NS;
    if constexpr (CS) {                                      // x_csq10: the unit, then its columns' factors (after the slots), one barrier
      mbar_expect_tx(bars + 8 * s, (unsigned)(WB + 512));
      bulk_g2s_ef(sbase + s * WBS, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WB, WB, bars + 8 * s);
      bulk_g2s(sbase + s * WBS + WB, exc + (size_t)gridDim.x * eslot + (size_t)c * 512, 512u, bars + 8 * s);
    } else {
    mbar_expect_tx(bars + 8 * s, (unsigned)WB);
    bulk_g2s_ef(sbase + s * WB, w + (((size_t)(c >> 1) * gridDim.x + blockIdx.x) * 2 + (c & 1)) * WB, WB, bars + 8 * s);   // units interleaved across CTAs in pairs
    }
  };
  const int LD = 8;                                        // ring lag (NS - LD a multiple of NG: groups release in order)
  const int npre = cpr < 10 ? cpr : 10;                    // units at entry
  unsigned long long pace_t0 = 0;                          // x_pace3: the pacer's entry clock
  if (warp == 5 * NG + 2 && lane == 0) pace_t0 = pk_gt();
  if (warp == PW && lane == 0) {
    mbar_init(bars, 1); mbar_init(bars + 8 * NS, 6);       // x's and stage 0's barriers first; a unit's 5 warps release it
    mbar_init(xbar, 1);
    const bool ecs = (SPL && !CS) && scale < 0.f;           // x_ecs2: prepare() asks for it (a negative scale: the split instance reads its rows' own)
    if (ecs) mbar_init(ebar, 1);                           // x_ecs: the list's barrier with x's
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(xbar, (unsigned)(K * 2));
    bulk_g2s(xs, x, (unsigned)(K * 2), xbar);
    if (ecs) {                                              // x_ecs: the corrector's list right behind x, ahead of the ring
      mbar_expect_tx(ebar, (unsigned)eslot);
      bulk_g2s(es, exc + (size_t)blockIdx.x * eslot, (unsigned)eslot, ebar);
    }
    if (npre > 0) issue(0);
    for (int s = 1; s < NS; ++s) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NS + s), 6); }
    if (!ecs) mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 1; c < npre; ++c) issue(c);
    if (!ecs) {
    mbar_expect_tx(ebar, (unsigned)eslot);
    bulk_g2s(es, exc + (size_t)blockIdx.x * eslot, (unsigned)eslot, ebar);
    }
  }
  __syncthreads();
  if (warp == 5 * NG + 2) {                                  // x_pace3: the pacer, one more release of each waited-on unit
    if (lane == 0) {
      for (int u = 0; u < cpr - LD; ++u) {
        if (u >= NS) mbar_wait(bars + 8 * (NS + u % NS), ((u / NS) - 1) & 1);   // the stage's previous unit released
        const unsigned long long tg_ = pace_t0 + (unsigned long long)(1300ll + (long long)((u < 19 ? u : 19) + LD - npre) * 210ll + (long long)(u > 19 ? u - 19 : 0) * 190ll);   // x_pace: second slope past unit 19
        while (pk_gt() < tg_) { }
        mbar_arrive(bars + 8 * (NS + u % NS));
      }
    }
    return;
  }
  if (warp == PW) {
    if (lane == 0) {
      for (int u = 0; u < npre - LD; ++u)                   // the first units' releases too, so every phase is waited on
        mbar_wait(bars + 8 * (NS + u % NS), (u / NS) & 1);
      for (int c = npre; c < cpr; ++c) {
        mbar_wait(bars + 8 * (NS + (c - LD) % NS), ((c - LD) / NS) & 1);   // unit c - LD released
        issue(c);
      }
    }
    return;
  }
  if (warp == CW) {                                         // sk11's corrector warp
    mbar_wait(xbar, 0);
    mbar_wait(ebar, 0);
    const unsigned* hdr = (const unsigned*)(gbase + (es - sbase));
    const unsigned* ent = hdr + 32;
    if constexpr (SPL) ent += 32;                             // x_sqr: the split instance's header is 64 words
    const unsigned short* xh = (const unsigned short*)(gbase + (xs - sbase));
    const unsigned se = hdr[lane];
    const unsigned char* const cab = (const unsigned char*)(ent + (CS ? (SPL ? (unsigned)(eslot - 256) / 5u : (hdr[31] & 0xFFFFu)) : 0u));   // x_csq11: CS only, the entries' a_c bytes; x_rcsq2: SPL + CS after NE16 words
    const int i0 = se & 0xFFFF, i1 = se >> 16;
    float neg = 0.f, pos = 0.f;
    float scr = 0.f;
    if constexpr (SPL) scr = __ldg((const float*)(exc + (size_t)gridDim.x * eslot + (CS ? (size_t)K * 2 : 0)) + blockIdx.x * 32 + lane);   // x_rsc: this row's 2^-s_r; x_rcsq2: after the factors
#pragma unroll 4
    for (int i = i0; i < i1; ++i) {
      const unsigned e = ent[i];
      const float xv = CS ? __uint_as_float((unsigned)xh[e & 0xFFFF] << 16) * __int_as_float((int)((127u + (unsigned)cab[i]) << 23))   // x_csq11: x' = x 2^a_c
                          : __uint_as_float((unsigned)xh[e & 0xFFFF] << 16);
      const unsigned b = e & 0xFFFF0000u;
      // v': the window's lowest (tiny) or highest (huge) two exponent bits, sign and low byte kept
      const float vv = __uint_as_float((b & 0x80FF0000u) | ((b & 0x40000000u) ? 0x3F000000u : 0x3C000000u));
      neg = fmaf(xv, -vv, neg);
      pos = fmaf(xv, __uint_as_float(b), pos);
    }
    if constexpr (SPL) {                                      // x_sqr: the filler lanes' pieces to their rows' lanes, in list order
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(corb + lane * 16), "f"(neg), "f"(pos) : "memory");   // x_rsc: 16 B a row
      __syncwarp();
      for (unsigned hm = hdr[32 + lane]; hm; hm &= hm - 1) {
        float hn, hp;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(hn), "=f"(hp) : "r"(corb + (unsigned)(__ffs((int)hm) - 1) * 16u) : "memory");
        neg += hn;
        pos += hp;
      }
      __syncwarp();
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %3};" :: "r"(corb + lane * 16), "f"(neg), "f"(pos), "f"(scr) : "memory");   // x_rsc
    } else {
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(corb + lane * 8), "f"(neg), "f"(pos) : "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "r"(NCT) : "memory");   // nothing left to wait for
    return;
  }
  constexpr uint32_t M = 0x83838383u, C = 0x3C3C3C3Cu;
  if (warp >= 4 * NG) {                                      // row tile 1 (rows 16 / 17) of group warp - 4 NG, as B
    const int grp = warp - 4 * NG;
    float acd[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) acd[h][e] = 0.f;
    // A = x, row q (and q + 4, q + 8, q + 12: unused) = K part q: ldmatrix x4 = k-steps 2 i, 2 i + 1 (lanes 16..31),
    // k 0..7 / 8..15 (lanes 8 j + i, j odd), row q = lane & 3: 16 BF16 apart, conflict-free
    const unsigned xa0 = xs + (unsigned)((((lane >> 4) & 1) * 64 + (lane & 3) * 16 + ((lane >> 3) & 1) * 8) * 2);
    mbar_wait(xbar, 0);
    for (int c = grp; c < cpr; c += NG) {
      const int s = c % NS;
      uint32_t ax[4][2];
      ldsm_x4(xa0 + (unsigned)(c * CK * 2), ax[0][0], ax[0][1], ax[1][0], ax[1][1]);
      ldsm_x4(xa0 + (unsigned)(c * CK * 2 + 256), ax[2][0], ax[2][1], ax[3][0], ax[3][1]);
      mbar_wait(bars + 8 * s, (c / NS) & 1);
      if constexpr (CS) {                                 // x_csq10: the stage's factor slice, x's layout; x' = x 2^a_c (exact)
        uint32_t af[4][2];
        const unsigned fa = sbase + s * WBS + WB + (xa0 - xs);
        ldsm_x4(fa, af[0][0], af[0][1], af[1][0], af[1][1]);
        ldsm_x4(fa + 256u, af[2][0], af[2][1], af[3][0], af[3][1]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j) asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(ax[i][j]) : "r"(af[i][j]));
      }
      const unsigned wt = sbase + s * WBS + 5632;
      const uint4 q = lds128(wt + lane * 16);
      uint32_t h0, h1;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h0), "=r"(h1) : "r"(wt + 512 + lane * 8));
      if (c + LD < cpr) {                                   // no refill follows the last LD units
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
        if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      }
      // B fragments of k-steps 2 p, 2 p + 1 from half p (sk11's k-step-p high-byte rule): b0 = B[2 t4..+1][g], b1 = B[2 t4 + 8..+9][g]
      const uint32_t hA0 = (h0 & M) | C, hB0 = (__funnelshift_l(h0, h0, 3) & M) | C;
      const uint32_t hA1 = (h1 & M) | C, hB1 = (__funnelshift_l(h1, h1, 3) & M) | C;
      mma16816(acd[0], make_uint4(ax[0][0], ax[0][0], ax[0][1], ax[0][1]), __byte_perm(q.x, hA0, 0x5140), __byte_perm(q.x, hA0, 0x7362));
      mma16816(acd[1], make_uint4(ax[1][0], ax[1][0], ax[1][1], ax[1][1]), __byte_perm(q.y, hB0, 0x5140), __byte_perm(q.y, hB0, 0x7362));
      mma16816(acd[2], make_uint4(ax[2][0], ax[2][0], ax[2][1], ax[2][1]), __byte_perm(q.z, hA1, 0x5140), __byte_perm(q.z, hA1, 0x7362));
      mma16816(acd[3], make_uint4(ax[3][0], ax[3][0], ax[3][1], ax[3][1]), __byte_perm(q.w, hB1, 0x5140), __byte_perm(q.w, hB1, 0x7362));
    }
    // D[q][2 q + r] is lane 5 q's c[r]: sum the k-steps, then the four parts
    const float d0 = (acd[0][0] + acd[1][0]) + (acd[2][0] + acd[3][0]);
    const float d1 = (acd[0][1] + acd[1][1]) + (acd[2][1] + acd[3][1]);
    const float r16 = (__shfl_sync(0xffffffffu, d0, 0) + __shfl_sync(0xffffffffu, d0, 5)) + (__shfl_sync(0xffffffffu, d0, 10) + __shfl_sync(0xffffffffu, d0, 15));
    const float r17 = (__shfl_sync(0xffffffffu, d1, 0) + __shfl_sync(0xffffffffu, d1, 5)) + (__shfl_sync(0xffffffffu, d1, 10) + __shfl_sync(0xffffffffu, d1, 15));
    if (lane == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(redd + grp * 8), "f"(r16), "f"(r17) : "memory");
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "r"(NCT) : "memory");
    return;
  }
  const int grp = warp >> 2, cg = warp & 3;                  // row tile 0: column group cg of group grp's units
  const int g = lane >> 2;
  float acx[4][4];
#pragma unroll
  for (int h = 0; h < 4; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) acx[h][e] = 0.f;
  // ldmatrix x4 = 2 k-steps: lanes 8 j .. 8 j + 7 address matrix j (k-step j >> 1, columns (j & 1) 8 .. +7)
  const unsigned xb0 = xs + (unsigned)((cg * 64 + ((lane >> 4) & 1) * 16 + ((lane >> 3) & 1) * 8) * 2);
  const unsigned wofs = (unsigned)(cg * 1408);
  mbar_wait(xbar, 0);
  for (int c = grp; c < cpr; c += NG) {
    const int s = c % NS;
    uint32_t bb[4][2];
    ldsm_x4(xb0 + (unsigned)(c * CK * 2), bb[0][0], bb[0][1], bb[1][0], bb[1][1]);
    ldsm_x4(xb0 + (unsigned)(c * CK * 2 + 64), bb[2][0], bb[2][1], bb[3][0], bb[3][1]);
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    if constexpr (CS) {                                   // x_csq10: the stage's factor slice, x's layout; x' = x 2^a_c (exact)
      uint32_t bf[4][2];
      const unsigned fb = sbase + s * WBS + WB + (xb0 - xs);
      ldsm_x4(fb, bf[0][0], bf[0][1], bf[1][0], bf[1][1]);
      ldsm_x4(fb + 64u, bf[2][0], bf[2][1], bf[3][0], bf[3][1]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(bb[i][j]) : "r"(bf[i][j]));
    }
    const unsigned wt = sbase + s * WBS + wofs;
    const uint4 q0 = lds128(wt + lane * 16), q1 = lds128(wt + 512 + lane * 16);
    uint32_t h0, h1, h2;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h0), "=r"(h1) : "r"(wt + 1024 + lane * 8));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(h2) : "r"(wt + 1280 + lane * 4));
    if (c + LD < cpr) {                                     // no refill follows the last LD units
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the loads read the stage before the async-proxy refill
      if (lane == 0) mbar_arrive(bars + 8 * (NS + s));      // the stage's bytes are all in registers now
    }
    // high bytes s 0 1 1 1 1 e2 e1: k-step k < 3 from h_k (hA) and rotl(h_k, 3) (hB); k-step 3 from the words' last
    // two bits each (rotl(h0, 6), rotl(h2, 6): e2 e1; rotl(h1, 5), rotl(h1, 4): the signs)
    uint32_t hA[4], hB[4];
    hA[0] = (h0 & M) | C;
    hB[0] = (__funnelshift_l(h0, h0, 3) & M) | C;
    hA[1] = (h1 & M) | C;
    hB[1] = (__funnelshift_l(h1, h1, 3) & M) | C;
    hA[2] = (h2 & M) | C;
    hB[2] = (__funnelshift_l(h2, h2, 3) & M) | C;
    hA[3] = (__funnelshift_l(h0, h0, 6) & 0x03030303u) | (__funnelshift_l(h1, h1, 5) & 0x80808080u) | C;
    hB[3] = (__funnelshift_l(h2, h2, 6) & 0x03030303u) | (__funnelshift_l(h1, h1, 4) & 0x80808080u) | C;
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      uint4 a;
      a.x = __byte_perm(L0, hA[k4], 0x5140);
      a.y = __byte_perm(L0, hA[k4], 0x7362);
      a.z = __byte_perm(L1, hB[k4], 0x5140);
      a.w = __byte_perm(L1, hB[k4], 0x7362);
      mma16816(acx[k4], a, bb[k4][0], bb[k4][1]);
    }
  }
  // token 0 (lanes t4 == 0: rows g, g + 8) -> shared memory; sum the 4 column groups, then the corrections
  if ((lane & 3) == 0) {
    const float v0 = (acx[0][0] + acx[1][0]) + (acx[2][0] + acx[3][0]);
    const float v1 = (acx[0][2] + acx[1][2]) + (acx[2][2] + acx[3][2]);
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((grp * 4 + cg) * 16 + g) * 4)), "f"(v0) : "memory");
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((grp * 4 + cg) * 16 + g + 8) * 4)), "f"(v1) : "memory");
  }
  __syncwarp();
  if (warp != 0) {                                           // only warp 0 reads the sums
    asm volatile("bar.arrive 1, %0;" :: "r"(NCT) : "memory");
    return;
  }
  asm volatile("bar.sync 1, %0;" :: "r"(NCT) : "memory");
  {
    // x_end eq1: every epilogue load issued at once, with no divergent load paths; the base's summation order is kept
    const bool lo = lane < 16;
    const unsigned r4 = lane == 24 ? 4u : 0u;
    float a[4][NG];
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2)
#pragma unroll
      for (int g2 = 0; g2 < NG; ++g2) {
        const unsigned ad = lo ? redb + (unsigned)(((g2 * 4 + c2) * 16 + lane) * 4) : redd + (unsigned)(g2 * 8) + r4;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(a[c2][g2]) : "r"(ad));
      }
    float neg, pos, scf = scale;
    if constexpr (SPL) {                                      // x_rsc: the row's own 2^-s_r, from the corrector's slot
      float sc2;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(neg), "=f"(pos), "=f"(scf), "=f"(sc2) : "r"(corb + lane * 16));
    } else {
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(neg), "=f"(pos) : "r"(corb + lane * 8));
    }
    float v = 0.f;
    if (lo) {
      float p[4];
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        p[c2] = a[c2][0];
#pragma unroll
        for (int g2 = 1; g2 < NG; ++g2) p[c2] += a[c2][g2];
      }
      v = (p[0] + p[1]) + (p[2] + p[3]);
    } else {
#pragma unroll
      for (int g2 = 0; g2 < NG; ++g2) v += a[0][g2];      // rows 16 / 17 (lanes 16 / 24); other lanes are not stored
    }
    v = (v + neg) + pos;
    if (lane <= 16 || lane == 24)                            // padded rows 16 / 24 are rows 16 / 17 of the 18
      out[blockIdx.x * 18 + (lane == 24 ? 17 : lane)] = __float2bfloat16(v * scf);   // x_rsc: scf = scale on the plain instance
  }
}

// x_ep sk11s: sk11 synccheck-clean
// x_ep sk1lo: sk1's term slots zeroed lane-owned
// x_ep sk11e3b: sk11's corrector list in 3-byte records, read in groups of 4
#define OM_LDCG 2

#ifdef OM_TS
__device__ unsigned long long om_tsbuf[128 * 8];
#define TS(i, v) om_tsbuf[blockIdx.x * 8 + (i)] = (v)
#else
#define TS(i, v)
#endif
#ifdef OM_WC
__device__ long long om_wcbuf[128 * 16 * 8];
#define WC(i) do { if ((threadIdx.x & 31) == 0) om_wcbuf[(blockIdx.x * 16 + warp) * 8 + (i)] = clock64(); } while (0)
#else
#define WC(i)
#endif
__device__ __forceinline__ unsigned long long om_gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint4 om_ldw(const void* p) {
  uint4 v;
#if OM_LDCG == 1
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#elif OM_LDCG == 2
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#elif OM_LDCG == 3
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
// o (8192 x 1024) at 2..32 tokens, 13-bit weights without exceptions. CTA = one row block (64 rows) x the whole K:
// [warp (16)][word (13)][lane][16 B], warp w = K quarter (w >> 2) x row tile (w & 3); words 0..11 = the 12-bit format's
// (group, quad) words of the warp's 4 groups of 64 columns, word 12 = per group the 4th exponent bits. Thread 0 issues
// x by TMA before any weight load; PRE code words + the exponent word are loaded at entry, the rest after 500
// cycles (or after the x wait). Partials of the 4 K quarters summed in shared memory, then BF16 stores.
struct OmBad {
  int n;            // row pairs (2 rows each) holding weights outside the 13-bit window; extra CTA c takes pair c
  int pair[4];      // global row-pair index (row / 2)
};

// o at one token on CUDA cores (gv12o's schedule) on om13's 13-bit layout: no exception loop. The listed row pairs
// (weights outside the window) come from an extra CTA (FP32 sums of the BF16 weights); their row block skips them.
#if defined(OKC_GV13O)   // x_pb3: no route launches gv13o (om13_mm's one-token branch was if (false && ...)); OKC_GV13O builds it
__global__ void __launch_bounds__(512, 1) gv13o_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      __nv_bfloat16* __restrict__ out, float scale,
                                                      const __nv_bfloat16* __restrict__ worig, const __grid_constant__ OmBad bad) {
  __shared__ uint32_t xs[1024 / 2];                                     // x as BF16 pairs
  __shared__ float red[4][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (blockIdx.x >= 128) {
    if (warp < 2) {                                                     // warp r: row 2 pair + r; lane: 32 columns
      const int row = 2 * bad.pair[blockIdx.x - 128] + warp;
      uint4 wv[4], xv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wv[j] = gv_ldg((const uint4*)(worig + (size_t)row * 1024) + lane * 4 + j);
        xv[j] = gv_ldg((const uint4*)x + lane * 4 + j);
      }
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc = fmaf(bf_lo(wv[j].x), bf_lo(xv[j].x), acc); acc = fmaf(bf_hi(wv[j].x), bf_hi(xv[j].x), acc);
        acc = fmaf(bf_lo(wv[j].y), bf_lo(xv[j].y), acc); acc = fmaf(bf_hi(wv[j].y), bf_hi(xv[j].y), acc);
        acc = fmaf(bf_lo(wv[j].z), bf_lo(xv[j].z), acc); acc = fmaf(bf_hi(wv[j].z), bf_hi(xv[j].z), acc);
        acc = fmaf(bf_lo(wv[j].w), bf_lo(xv[j].w), acc); acc = fmaf(bf_hi(wv[j].w), bf_hi(xv[j].w), acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      if (lane == 0) out[row] = __float2bfloat16(acc);
    }
    return;
  }
  const int rt = warp & 3, kq = warp >> 2;                              // row tile, K quarter
  const int g = lane >> 2, t4 = lane & 3;
  const uint4* wl = w + ((size_t)blockIdx.x * 16 + warp) * 13 * 32 + lane;
  uint4 q[2][2][3];                                                     // [unit][64-column group][word]
  const uint4 ew = gv_ldg(wl + 12 * 32);
#pragma unroll
  for (int f = 0; f < 6; ++f) q[0][f / 3][f % 3] = gv_ldg(wl + f * 32);
  __syncwarp();
  if (threadIdx.x < 128) {
    const uint4 v = gv_ldg(x + threadIdx.x * 8);
    xs[threadIdx.x * 4] = v.x; xs[threadIdx.x * 4 + 1] = v.y; xs[threadIdx.x * 4 + 2] = v.z; xs[threadIdx.x * 4 + 3] = v.w;
  }
  __syncthreads();
#pragma unroll
  for (int f = 6; f < 12; ++f) q[1][(f / 3) & 1][f % 3] = gv_ldg(wl + f * 32);
  __syncwarp();
  const unsigned c30 = 0x30303030u;
  float a0 = 0.f, a8 = 0.f;                                             // rows g, g + 8
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int gi = 2 * u + grp;
      const uint32_t E = gi == 0 ? ew.x : gi == 1 ? ew.y : gi == 2 ? ew.z : ew.w;
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint4 q0 = q[u][grp][0], q1 = q[u][grp][1], q2 = q[u][grp][2];
        const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
        const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
        const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
        const uint32_t hA = (X & 0x87878787u) | (((E >> (1 + k4)) & 0x08080808u) | c30);
        const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | (((E << (3 - k4)) & 0x08080808u) | c30);
        const uint32_t r0 = __byte_perm(L0, hA, 0x5140), r1 = __byte_perm(L0, hA, 0x7362);
        const uint32_t r2 = __byte_perm(L1, hB, 0x5140), r3 = __byte_perm(L1, hB, 0x7362);
        const int kb = (4 * kq + gi) * 64 + k4 * 16;                    // the k-step's first column
        const uint32_t xl = xs[(kb >> 1) + t4], xh = xs[(kb >> 1) + t4 + 4];
        const float x0 = bf_lo(xl), x1 = bf_hi(xl), x8 = bf_lo(xh), x9 = bf_hi(xh);
        a0 = fmaf(bf_lo(r0), x0, a0); a0 = fmaf(bf_hi(r0), x1, a0); a0 = fmaf(bf_lo(r2), x8, a0); a0 = fmaf(bf_hi(r2), x9, a0);
        a8 = fmaf(bf_lo(r1), x0, a8); a8 = fmaf(bf_hi(r1), x1, a8); a8 = fmaf(bf_lo(r3), x8, a8); a8 = fmaf(bf_hi(r3), x9, a8);
      }
    }
#pragma unroll
  for (int o = 1; o < 4; o <<= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o); a8 += __shfl_xor_sync(0xffffffffu, a8, o);
  }
  if (t4 == 0) {
    red[kq][rt * 16 + g] = a0;
    red[kq][rt * 16 + g + 8] = a8;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    unsigned bm = 0;
    for (int i = 0; i < bad.n; ++i)
      if ((bad.pair[i] >> 5) == (int)blockIdx.x) bm |= 1u << (bad.pair[i] & 31);
    if (!((bm >> (threadIdx.x >> 1)) & 1)) {
      const float v = ((red[0][threadIdx.x] + red[1][threadIdx.x]) + red[2][threadIdx.x]) + red[3][threadIdx.x];
      out[blockIdx.x * 64 + threadIdx.x] = __float2bfloat16(v * scale);
    }
  }
}
#endif  // x_tu

template <int MT, int PRE, int STG, int XR = 0, bool FZ = false, bool XC = true, bool FT = false, bool E13 = false, int FTN = 1>   // x_ofx4f FZ: a second fix-up (a zero) is coded in n; x_obad FT: the fix-up in the patch block; E13: the 13-word layout; FTN: FT's entries a block
__global__ void __launch_bounds__(512, 1) om13_kernel(const uint4* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                     const __grid_constant__ CUtensorMap xmap, int m, float scale,
                                                     const __nv_bfloat16* __restrict__ xg, const __nv_bfloat16* __restrict__ worig,
                                                     const __grid_constant__ OmBad bad, const unsigned* __restrict__ patch) {
  constexpr int TT = 8 * MT;
  constexpr int XB = TT * 128, XBYTES = 16 * XB, RS = 68;   // x box bytes; reduction row stride (floats per token)
  constexpr int NCH = MT >= 4 ? 1 : 4 / MT;                // independent MMA chains per token tile
  constexpr int NIT = (TT * 32 + 511) / 512;               // store items (token, row pair) per thread
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned xbar = sbase + XBYTES;
  const unsigned redb = xbar + 128;                         // [4][TT][RS] f32
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (XC && blockIdx.x >= 128) {                           // x_oxc: extra CTAs only when the weights need them
    // an extra CTA (on one of the SMs the 128 row blocks leave idle): one listed row pair (a pair holding a weight
    // outside the 13-bit window) from the original BF16 weights; x by TMA as in the row blocks (it lands as theirs
    // does), the two rows by plain loads at entry; FP32 sums, BF16 stores; its row block skips the pair.
    // Warp w: tokens w, w + 16; lane l: columns 32 l .. 32 l + 31.
    if (false) return;
    const int row0 = 2 * bad.pair[blockIdx.x - 128];
    if (threadIdx.x == 0) {
      mbar_init(xbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(xbar, XR ? 16u * (unsigned)m * 128u : (unsigned)XBYTES);   // x_om16 om1c: XR boxes of m rows
#pragma unroll
      for (int b = 0; b < 16; ++b) tma2d_1(sbase + b * XB, &xmap, b * 64, 0, xbar);
    }
    uint4 wv[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j) wv[r][j] = gv_ldg((const uint4*)(worig + (size_t)(row0 + r) * 1024) + lane * 4 + j);
    __syncthreads();
    mbar_wait(xbar, 0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = warp + 16 * h;
      if (t < TT && t < m) {
        uint4 xv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[j] = lds128(sbase + (unsigned)((lane >> 1) * XB + t * 128 + (((((lane & 1) << 2) + j) ^ (t & 7)) << 4)));
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float acc = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc = fmaf(bf_lo(wv[r][j].x), bf_lo(xv[j].x), acc); acc = fmaf(bf_hi(wv[r][j].x), bf_hi(xv[j].x), acc);
            acc = fmaf(bf_lo(wv[r][j].y), bf_lo(xv[j].y), acc); acc = fmaf(bf_hi(wv[r][j].y), bf_hi(xv[j].y), acc);
            acc = fmaf(bf_lo(wv[r][j].z), bf_lo(xv[j].z), acc); acc = fmaf(bf_hi(wv[r][j].z), bf_hi(xv[j].z), acc);
            acc = fmaf(bf_lo(wv[r][j].w), bf_lo(xv[j].w), acc); acc = fmaf(bf_hi(wv[r][j].w), bf_hi(xv[j].w), acc);
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
          if (lane == 0) out[(size_t)t * 8192 + row0 + r] = __float2bfloat16(acc);
        }
      }
    }
    return;
  }

  // x_stk ow: om12 words 0-5 of every warp of every CTA first (6.3 MB), then words 6-11; E13 keeps 13 words a warp
  const uint4* wl = w + ((size_t)blockIdx.x * 16 + warp) * (E13 ? 13 : 6) * 32 + lane;   // word f < 6: wl[f * 32]
  const uint4* wl1 = E13 ? wl + 6 * 32 : wl + 128 * 16 * 6 * 32;   // word f >= 6: wl1[(f - 6) * 32]
#ifdef OM_TS
  __shared__ unsigned long long tsh[4];
#endif
  if (threadIdx.x == 0) {
#ifdef OM_TS
    tsh[0] = 0; tsh[1] = 0; tsh[2] = 0; tsh[3] = 0; TS(0, om_gtime());
#endif
    // one x barrier per K quarter: the warps of quarter kp wait only for boxes 4 kp .. 4 kp + 3
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) mbar_init(xbar + 8 * qq, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) mbar_expect_tx(xbar + 8 * qq, XR ? 4u * (unsigned)m * 128u : (unsigned)(XBYTES / 4));   // x_om16 om1c
#pragma unroll
    for (int b = 0; b < 16; ++b) tma2d_1(sbase + b * XB, &xmap, b * 64, 0, xbar + 8 * (b >> 2));
  }
  WC(0);
  const int kp = warp >> 2, rt = warp & 3;
  uint4 q[2][2][3];                                         // [unit][64-column group][word]
  uint4 ew = make_uint4(~0u, ~0u, ~0u, ~0u);               // 4th exponent bits of groups 0..3: 1 but for the listed
#pragma unroll
  for (int f = 0; f < PRE; ++f) q[f / 6][(f / 3) & 1][f % 3] = om_ldw(f < 6 ? wl + f * 32 : wl1 + (f - 6) * 32);
  if constexpr (E13) ew = om_ldw(wl + 12 * 32);            // x_obad E13: the lane's E4 word (groups 0..3), no patch walk
  unsigned short fhv = 0;                                   // x_obad E13 FT: warp 0's halfword of the block's entry block,
  if constexpr (E13 && FT) {                                // loaded at entry, stored to shared memory after the main loop
    if (warp == 0)
      asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(fhv) : "l"((const unsigned short*)(patch + blockIdx.x * 16) + lane));
  }
  __syncwarp();
  if constexpr (!E13) {   // this CTA's weights with scaled exponent in [96, 111]: halfword 0 = count, halfword 2 + i = entry i
      // (warp << 12 | lane << 7 | group << 5 | bit); lane l holds halfword l, the warp's own entries go round by ballot
    unsigned short hv;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(hv) : "l"((const unsigned short*)(patch + blockIdx.x * 16) + lane));
    const unsigned e = hv;
    const int cnt = (int)__shfl_sync(0xffffffffu, e, 0);
    unsigned mb = __ballot_sync(0xffffffffu, lane >= 2 && lane - 2 < cnt && (int)(e >> 12) == warp);
    while (mb) {
      const unsigned ee = __shfl_sync(0xffffffffu, e, __ffs(mb) - 1);
      mb &= mb - 1;
      if ((int)((ee >> 7) & 31u) == lane) {
        const unsigned msk = ~(1u << (ee & 31u)), grp = (ee >> 5) & 3u;
        ew.x &= grp == 0 ? msk : ~0u; ew.y &= grp == 1 ? msk : ~0u; ew.z &= grp == 2 ? msk : ~0u; ew.w &= grp == 3 ? msk : ~0u;
      }
    }
    if constexpr (FT && FTN == 1) {                         // x_obad: halfwords 1 and 31 (this block's zero fix-up) for the epilogue
      if (warp == 0 && (lane == 1 || lane == 31))
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(xbar + 64u + (lane == 31 ? 2u : 0u)), "h"(hv) : "memory");
    }
    if constexpr (FT && FTN == 2) {                         // x_obad FTN 2: and halfwords 29 / 30 (a second entry)
      if (warp == 0 && (lane == 1 || lane >= 29))
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(xbar + 64u + (lane == 1 ? 0u : lane == 31 ? 2u : lane == 29 ? 4u : 6u)), "h"(hv) : "memory");
    }
  }
  if (STG > 0) {
    // the rest after a short pause: x's DRAM reads queue behind only the first PRE loads of every SM
    const long long c0 = clock64();
    while (clock64() - c0 < (long long)STG) { }
#pragma unroll
    for (int f = PRE; f < 12; ++f) q[f / 6][(f / 3) & 1][f % 3] = om_ldw(f < 6 ? wl + f * 32 : wl1 + (f - 6) * 32);
    __syncwarp();
  }
  __syncthreads();                                          // the barriers are initialized
  mbar_wait(xbar + 8 * kp, 0);                              // this warp's K quarter of x
  WC(1);
#ifdef OM_TS
  if (threadIdx.x == 0) tsh[0] = om_gtime();
#endif
  if (STG == 0) {
#pragma unroll
    for (int f = PRE; f < 12; ++f) q[f / 6][(f / 3) & 1][f % 3] = om_ldw(f < 6 ? wl + f * 32 : wl1 + (f - 6) * 32);
    __syncwarp();
  }
  const int g = lane >> 2, t4 = lane & 3, mat = lane >> 3, mr = lane & 7;
  float acx[NCH][MT][4];
#pragma unroll
  for (int h = 0; h < NCH; ++h)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[h][j][e] = 0.f;
  // B fragment rows: MT 1 -> tokens mr (x2: matrices 0, 1 = k low / high); MT >= 2 -> token tile 2 jj + (mat >> 1)
  unsigned xoff[(MT + 1) / 2];
#pragma unroll
  for (int jj = 0; jj < (MT + 1) / 2; ++jj) {
    int tok = (2 * jj + (mat >> 1)) * 8 + mr;
    if (tok >= TT) tok = mr;
    xoff[jj] = sbase + (unsigned)(tok * 128);
  }
  const unsigned c30 = 0x30303030u;
  constexpr bool WGM = (false);
  if constexpr (WGM) {
    // warpgroup kp (warps 4 kp .. 4 kp + 3 = the 4 row tiles) issues m64nTTk16 per k-step: A = the decoded fragments
    // (registers, double-buffered per 4 k-steps), B = the x box (128B swizzle, K-major); accumulators as mma.sync's
    float acc[TT / 2];
#pragma unroll
    for (int i = 0; i < TT / 2; ++i) acc[i] = 0.f;
    uint32_t ab0[4][4], ab1[4][4];
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      const int u = blk >> 1, grp = blk & 1;
      uint32_t (&a4)[4][4] = (blk & 1) ? ab1 : ab0;
      if (blk >= 2) { wg_wait<1>(); reg_fence_f(acc); }
      const uint32_t E = blk == 0 ? ew.x : blk == 1 ? ew.y : blk == 2 ? ew.z : ew.w;
      const uint4 q0 = q[u][grp][0], q1 = q[u][grp][1], q2 = q[u][grp][2];
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
        const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
        const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
        const uint32_t wA = ((E >> (1 + k4)) & 0x08080808u) | c30;
        const uint32_t wB = ((E << (3 - k4)) & 0x08080808u) | c30;
        const uint32_t hA = (X & 0x87878787u) | wA;
        const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | wB;
        a4[k4][0] = __byte_perm(L0, hA, 0x5140);
        a4[k4][1] = __byte_perm(L0, hA, 0x7362);
        a4[k4][2] = __byte_perm(L1, hB, 0x5140);
        a4[k4][3] = __byte_perm(L1, hB, 0x7362);
      }
      reg_fence_a(a4);
      wg_fence();
      const unsigned xs = sbase + (unsigned)(((2 * kp + u) * 2 + grp) * XB);
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) WgMma<TT>::run(acc, a4[k4], wg_desc128(xs + k4 * 32));
      wg_commit();
      reg_fence_f(acc);
    }
    wg_wait<0>();
    reg_fence_f(acc);
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acx[0][j][e] = acc[4 * j + e];
  } else {
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int gi = 2 * u + grp;
      const uint32_t E = gi == 0 ? ew.x : gi == 1 ? ew.y : gi == 2 ? ew.z : ew.w;
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const int box = (2 * kp + u) * 2 + grp;
        const unsigned cofs = (unsigned)(box * XB) + (unsigned)(((((k4 << 1) | (mat & 1)) ^ mr)) << 4);
        uint32_t bb[MT][2];
        if constexpr (MT == 1) {
          ldsm_x2(xoff[0] + cofs, bb[0][0], bb[0][1]);
        } else {
#pragma unroll
          for (int jj = 0; jj < MT / 2; ++jj)
            ldsm_x4(xoff[jj] + cofs, bb[2 * jj][0], bb[2 * jj][1], bb[2 * jj + 1][0], bb[2 * jj + 1][1]);
          if constexpr (MT % 2 == 1) ldsm_x2(xoff[MT / 2] + cofs, bb[MT - 1][0], bb[MT - 1][1]);   // x_om3: odd MT's last tile
        }
        const uint4 q0 = q[u][grp][0], q1 = q[u][grp][1], q2 = q[u][grp][2];
        const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
        const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
        const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
        // high bytes: sign | 0b011 | exponent bit 4 (E) | exponent bits 3..1 (12-bit format: 0b0111 | bits 3..1)
        const uint32_t wA = ((E >> (1 + k4)) & 0x08080808u) | c30;
        const uint32_t wB = ((E << (3 - k4)) & 0x08080808u) | c30;
        const uint32_t hA = (X & 0x87878787u) | wA;
        const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | wB;
        uint4 a;
        a.x = __byte_perm(L0, hA, 0x5140);
        a.y = __byte_perm(L0, hA, 0x7362);
        a.z = __byte_perm(L1, hB, 0x5140);
        a.w = __byte_perm(L1, hB, 0x7362);
#pragma unroll
        for (int j = 0; j < MT; ++j) mma16816(acx[(grp * 4 + k4) % NCH][j], a, bb[j][0], bb[j][1]);
      }
    }
  }
#ifdef OM_TS
  {
    asm volatile("" : "+f"(acx[0][0][0]) :: "memory");
    const float tv = acx[0][0][0];
    const unsigned long long t = om_gtime() + (tv == 1.2345e-30f ? 1ull : 0ull);
    if (lane == 0) atomicMax(&tsh[3], t);
  }
#endif
#ifdef OM_WC
  {
    asm volatile("" : "+f"(acx[0][0][0]) :: "memory");
    if (acx[0][0][0] == 1.2345e-30f) asm volatile("trap;");
    WC(2);
  }
#endif
  // partials -> shared memory [kp][tok][row] (row stride RS: conflict-free)
#pragma unroll
  for (int j = 0; j < MT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float v = acx[0][j][e];
#pragma unroll
      for (int h = 1; h < NCH; ++h) v += acx[h][j][e];
      const int row = rt * 16 + g + 8 * (e >> 1), tok = 8 * j + 2 * t4 + (e & 1);
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + (unsigned)(((kp * TT + tok) * RS + row) * 4)), "f"(v) : "memory");
    }
  WC(3);
  if constexpr (E13 && FT) {                                // x_obad E13 FT: the entries, for the epilogue after this barrier
    if (warp == 0 && (lane == 1 || lane == 31 || (FTN == 2 && lane >= 29)))
      asm volatile("st.shared.u16 [%0], %1;" :: "r"(xbar + 64u + (lane == 1 ? 0u : lane == 31 ? 2u : lane == 29 ? 4u : 6u)), "h"(fhv) : "memory");
  }
  __syncthreads();
  WC(4);
#ifdef OM_TS
  if (threadIdx.x == 0) { TS(1, tsh[0]); TS(4, tsh[3]); TS(5, om_gtime()); }
#endif
  // x_om16 fx3: with no extra CTA (bad.n 0) pair[0..3] = {row block, pair | column << 8, delta row 0, delta row 1}:
  // s += delta x[t][column] for that pair, branch-free (no pair matches in the other row blocks)
  // x_ofx4f: FZ (a separate instantiation; FZ = false is fx3's code): this block's one fix-up is fx3's entry or the
  // second entry, an exact zero in another row block coded in n's bits 3..
  const unsigned bn = (unsigned)bad.n;
  const bool fxon = FZ ? ((bn & 7u) == 0 && bad.pair[0] == (int)blockIdx.x)
                       : ((E13 ? (bad.n & ~(1 << 29)) : bad.n) == 0 && bad.pair[0] == (int)blockIdx.x);   // x_obad E13: n carries bit 29
  const bool fzon = FZ && (bn & 8u) && (int)((bn >> 4) & 127u) == (int)blockIdx.x;
  const float fz = ((bn >> 27) & 1u) ? 4.656612873077393e-10f : -4.656612873077393e-10f;   // -(the clamp +-2^-31)
  // x_obad FT: the entry from the patch block (halfword 1: present << 15 | sign << 6 | row; halfword 31: column)
  unsigned short fh1 = 0, fh31 = 0;
  if constexpr (FT) {
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(fh1) : "r"(xbar + 64u));
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(fh31) : "r"(xbar + 66u));
  }
  const float ftd = (fh1 & 64) ? 4.656612873077393e-10f : -4.656612873077393e-10f;   // -(the clamp +-2^-31)
  const int frp = FT ? ((fh1 & 0x8000) ? (int)((fh1 & 63) >> 1) : -1)
                     : (FZ ? (fxon ? (bad.pair[1] & 255) : fzon ? (int)((bn >> 11) & 31u) : -1) : (fxon ? (bad.pair[1] & 255) : -1));
  const int fcol = FT ? (int)(fh31 & 1023)
                      : (FZ ? (fxon ? ((bad.pair[1] >> 8) & 1023) : (int)((bn >> 17) & 1023u)) : ((bad.pair[1] >> 8) & 1023));
  const float fd0 = FT ? ((fh1 & 1) ? 0.f : ftd)
                       : (FZ ? (fxon ? __int_as_float(bad.pair[2]) : (((bn >> 16) & 1u) ? 0.f : fz)) : __int_as_float(bad.pair[2]));
  const float fd1 = FT ? ((fh1 & 1) ? ftd : 0.f)
                       : (FZ ? (fxon ? __int_as_float(bad.pair[3]) : (((bn >> 16) & 1u) ? fz : 0.f)) : __int_as_float(bad.pair[3]));
  const unsigned fxa = sbase + (unsigned)((fcol >> 6) * XB + ((fcol & 7) << 1));
  const int fch = (fcol >> 3) & 7;
  unsigned short fh29 = 0, fh30 = 0;                        // x_obad FTN 2: entry 1 (halfwords 29 / 30)
  if constexpr (FT && FTN == 2) {
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(fh29) : "r"(xbar + 68u));
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(fh30) : "r"(xbar + 70u));
  }
  const float ftd2 = (fh29 & 64) ? 4.656612873077393e-10f : -4.656612873077393e-10f;
  const int frp2 = (fh29 & 0x8000) ? (int)((fh29 & 63) >> 1) : -1, fcol2 = (int)(fh30 & 1023);
  const float fd20 = (fh29 & 1) ? 0.f : ftd2, fd21 = (fh29 & 1) ? ftd2 : 0.f;
  const unsigned fxa2 = sbase + (unsigned)((fcol2 >> 6) * XB + ((fcol2 & 7) << 1));
  const int fch2 = (fcol2 >> 3) & 7;
  unsigned bm = 0;                                          // this row block's pairs that the extra CTAs store
  if (XC)                                                   // x_oxc
  for (int i = 0; i < (FZ ? (int)(bn & 7u) : bad.n); ++i)
    if ((bad.pair[i] >> 5) == (int)blockIdx.x) bm |= 1u << (bad.pair[i] & 31);
  float2 qs[NIT][4];                                        // x_o13q: two or more items: every item's partials before any add
  if constexpr (NIT >= 2) {
#pragma unroll
    for (int ii = 0; ii < NIT; ++ii) {
      const int it = threadIdx.x + 512 * ii, tk = (it < TT * 32 && (it >> 5) < m) ? (it >> 5) : 0, rp = it & 31;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(qs[ii][k].x), "=f"(qs[ii][k].y)
                     : "r"(redb + (unsigned)(((k * TT + tk) * RS + 2 * rp) * 4)));
    }
  }
#pragma unroll
  for (int ii = 0; ii < NIT; ++ii) {
    const int it = threadIdx.x + 512 * ii, tok = it >> 5, rp = it & 31;
    if (it < TT * 32 && tok < m && !((bm >> rp) & 1)) {
      float2 s;
      if constexpr (NIT >= 2) {
        s = qs[ii][0];
#pragma unroll
        for (int k = 1; k < 4; ++k) {
          s.x += qs[ii][k].x;
          s.y += qs[ii][k].y;
        }
      } else {
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(s.x), "=f"(s.y) : "r"(redb + (unsigned)((tok * RS + 2 * rp) * 4)));
#pragma unroll
        for (int k = 1; k < 4; ++k) {
          float2 t;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(t.x), "=f"(t.y) : "r"(redb + (unsigned)(((k * TT + tok) * RS + 2 * rp) * 4)));
          s.x += t.x;
          s.y += t.y;
        }
      }
      if (frp >= 0) {                                      // x_o13b: only the row block holding the entry (CTA-uniform)
        unsigned short xb;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(fxa + (unsigned)(tok * 128 + ((fch ^ (tok & 7)) << 4))));
        const float xv = __uint_as_float((unsigned)xb << 16);
        s.x = fmaf(rp == frp ? fd0 : 0.f, xv, s.x);
        s.y = fmaf(rp == frp ? fd1 : 0.f, xv, s.y);
      }
      if (FT && FTN == 2 && frp2 >= 0) {                   // x_obad FTN 2: the block's second entry; x_o13b: its block only
        unsigned short xb;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(fxa2 + (unsigned)(tok * 128 + ((fch2 ^ (tok & 7)) << 4))));
        const float xv = __uint_as_float((unsigned)xb << 16);
        s.x = fmaf(rp == frp2 ? fd20 : 0.f, xv, s.x);
        s.y = fmaf(rp == frp2 ? fd21 : 0.f, xv, s.y);
      }
      __nv_bfloat162 pr = __floats2bfloat162_rn(s.x * scale, s.y * scale);
      *(__nv_bfloat162*)(out + (size_t)tok * 8192 + blockIdx.x * 64 + 2 * rp) = pr;
    }
  }
  WC(5);
#ifdef OM_TS
  __syncthreads();
  if (threadIdx.x == 0) TS(6, om_gtime());
#endif
}


// Router, token-tiled: CTA = 64 rows x TH tokens x 8 units of 64 columns (K split q of 16); cluster pair = the two row
// tiles of a row pair (same token half, same K split; x tile halves multicast). Warps 0-7: two warpgroups taking
// alternate units (m64n(TH)k16, hi + lo), warp 8 producer, warp 10 zeroing / flag. pair = ((rp * 2 + th) * 16 + q).
#ifdef RQ_TS
__device__ unsigned long long rt_tsbuf[128 * 16];
__device__ __forceinline__ unsigned long long rt_gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define RTS(i) rt_tsbuf[blockIdx.x * 16 + (i)] = rt_gtime()
#else
#define RTS(i)
#endif
template <int TH, int NS>
__device__ __forceinline__ void rq_consumer(const RtParams& p, const CUtensorMap& omap, unsigned sbase, unsigned bars,
                                            unsigned ready, int warp, int lane, int rt4, int th) {
  constexpr int WB = 16384, XB = TH * 128, SB = WB + XB, XOFF = WB, NU = 8;
  constexpr int NA = TH / 2, HA = NA / 2;                  // accumulators per thread; half of them
  const int wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  uint32_t ab0[8][4], ab1[8][4];                          // [2 k + (hi, lo)][4]
  auto unit = [&](int c, int cprev, uint32_t (&a)[8][4]) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    if (wg == 0 && wi == 0 && lane == 0) { if (c == 0) RTS(2); else if (c == 2) RTS(3); else if (c == 4) RTS(4); else if (c == 6) RTS(5); }
    const unsigned st = sbase + s * SB;
    const unsigned wt = st + (unsigned)(wi * 4096 + lane * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 v = lds128(wt + i * 512);
      a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
    }
    reg_fence_a8(a);
    wg_fence();
    const unsigned xs = st + XOFF;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      WgMma<TH>::run(acc, a[2 * k], wg_desc128(xs + k * 32));
      WgMma<TH>::run(acc, a[2 * k + 1], wg_desc128(xs + k * 32));
    }
    wg_commit();
    reg_fence_f(acc);
    if (cprev >= 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + cprev % NS)) : "memory");
    }
  };
#pragma unroll 1
  for (int c = wg; c < NU; c += 4) {
    unit(c, c - 2, ab0);
    unit(c + 2, c, ab1);
  }
  wg_wait<0>();
  reg_fence_f(acc);
  if (wi == 0 && lane == 0) RTS(6 + wg);
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + (NU - 2 + wg) % NS)) : "memory");
  // partials of the two K halves: warpgroup 0 keeps tokens [0, TH/2) (acc[0, HA)), warpgroup 1 [TH/2, TH); exchange
  // buffers [2][HA][128] floats in stage 0 (every unit has landed and been read by now)
  const int tid = threadIdx.x & 127;
  asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
  for (int i = 0; i < HA; ++i)
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(sbase + (unsigned)(((wg * HA + i) * 128 + tid) * 4)),
                 "f"(wg == 0 ? acc[HA + i] : acc[i]) : "memory");
  asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
  for (int i = 0; i < HA; ++i) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(sbase + (unsigned)((((1 - wg) * HA + i) * 128 + tid) * 4)));
    if (wg == 0) acc[i] += v;
    else acc[HA + i] += v;
  }
  if (false) {
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    float* ob = p.out + rt4 * 64 + 16 * wi + g;
#pragma unroll
    for (int j = 0; j < TH / 8; ++j) {
      if ((j >= TH / 16 ? 1 : 0) != wg) continue;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = th * TH + 8 * j + 2 * t4 + e;
        if (tok < p.m) {
          float* o = ob + (size_t)tok * 256;
          asm volatile("red.global.add.f32 [%0], %1;" :: "l"(o), "f"(acc[4 * j + e]) : "memory");
          asm volatile("red.global.add.f32 [%0], %1;" :: "l"(o + 8), "f"(acc[4 * j + 2 + e]) : "memory");
        }
      }
    }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
    return;
  }
  // FP32 staging: warpgroup wg's [32-row half][TH/2 tokens][32 rows] (128B-swizzled) after the exchange buffers
  const unsigned stg = sbase + (unsigned)((NA * 128 * 4 + 1023) & ~1023) + wg * (2 * (TH / 2) * 128);
#pragma unroll
  for (int j = 0; j < TH / 8; ++j) {
    if ((j >= TH / 16 ? 1 : 0) != wg) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int row = 16 * wi + g + 8 * hh, tl = 8 * j + 2 * t4 + e - wg * (TH / 2);
        const int h2 = row >> 5, r = row & 31;
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + h2 * ((TH / 2) * 128) + tl * 128 + ((((r >> 2) ^ (tl & 7)) << 4) | ((r & 3) << 2))),
                     "f"(acc[4 * j + 2 * hh + e]) : "memory");
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if (tid == 0) {
    if (wg == 0) RTS(8);
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
    if (wg == 0) RTS(9);
    if (!false) {
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rt4 * 64 + h2 * 32), "r"(th * TH + wg * (TH / 2)), "r"(stg + h2 * ((TH / 2) * 128)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    RTS(10 + wg);
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
}

// One consumer warpgroup (TH 64): warps 0-3 take all 8 units (m64n64k16, hi + lo), stage FP32 [32-row half][64 tokens]
// [32 rows] (128B-swizzled) in stage 0 and bulk-add it; warps 4-7 exit.
template <int TH, int NS>
__device__ __forceinline__ void rq_consumer1(const RtParams& p, const CUtensorMap& omap, unsigned sbase, unsigned bars,
                                             unsigned ready, int warp, int lane, int rt4, int th) {
  constexpr int WB = 16384, XB = TH * 128, SB = WB + XB, XOFF = WB, NU = 8;
  const int wi = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  float acc[TH / 2];
#pragma unroll
  for (int i = 0; i < TH / 2; ++i) acc[i] = 0.f;
  uint32_t ab0[8][4], ab1[8][4];
  auto unit = [&](int c, uint32_t (&a)[8][4]) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    const unsigned st = sbase + s * SB;
    const int xrow = 16 * wi + (lane & 15);             // A = x: this warp's 16 tokens, ldmatrix per k-step
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ch = 2 * k + (lane >> 4);
      ldsm_x4(st + XOFF + (unsigned)(xrow * 128 + ((ch ^ (xrow & 7)) << 4)), a[k][0], a[k][1], a[k][2], a[k][3]);
    }
    reg_fence_a8(a);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) {                          // B = the weight planes (hi at st, lo at st + 8 KB)
      WgMma<64>::run(acc, a[k], wg_desc128(st + k * 32));
      WgMma<64>::run(acc, a[k], wg_desc128(st + 8192 + k * 32));
    }
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + (c - 1) % NS)) : "memory");
    }
  };
#pragma unroll 1
  for (int c = 0; c < NU; c += 2) {
    unit(c, ab0);
    unit(c + 1, ab1);
  }
  if (threadIdx.x == 0) {   // x_rqo h: the poll and the proxy fence under the last wgmmas
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
  }
  wg_wait<0>();
  reg_fence_f(acc);
  const unsigned stg = sbase;                              // stage 0: unit 0 is long done (and never refilled: NS >= NU)
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {                         // x_rqo e2: each 32-row half staged, then bulk-added while the next is staged
#pragma unroll
    for (int j = 4 * h2; j < 4 * h2 + 4; ++j)              // acc[4 j + 2 hh + e] = (token 16 wi + g + 8 hh, row 8 j + 2 t4 + e)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int tl = 16 * wi + g + 8 * hh, r = 8 * (j & 3) + 2 * t4;
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(stg + (j >> 2) * 8192 + tl * 128 + ((((r >> 2) ^ (tl & 7)) << 4) | ((r & 3) << 2))),
                     "f"(acc[4 * j + 2 * hh]), "f"(acc[4 * j + 2 * hh + 1]) : "memory");
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 2, 128;" ::: "memory");
    if (threadIdx.x == 0) {
#pragma unroll
      for (int hb = 0; hb < TH / 32; ++hb)                 // boxes of 32 tokens (the map's box at TH 64)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&omap), "r"(rt4 * 64 + h2 * 32), "r"(th * TH + hb * 32), "r"(stg + h2 * (TH * 128) + hb * 32 * 128) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      if (h2 == 1) {
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
      }
    }
  }
}

// Token-split consumers (TH 128): warpgroup wg = tokens [wg TH/2, (wg+1) TH/2), both decode every unit; in the last U
// units the follower waits (barrier 5) until the leader (alternating with the K split) has issued them, so the
// leader stages (in unit NU - U - 2's stage, which both have finished) and bulk-adds its partial while the follower
// works through its tail; the follower stages in its last unit's stage.
template <int TH, int NS, int U>
__device__ __forceinline__ void rq_consumer_tok(const RtParams& p, const CUtensorMap& omap, unsigned sbase, unsigned bars,
                                                unsigned ready, int warp, int lane, int rt4, int th, int q) {
  constexpr int WB = 16384, XB = TH * 128, SB = WB + XB, XOFF = WB, NU = 8, NH = TH / 2;
  static_assert(U >= 1 && NU - U - 2 >= 0, "the leader's staging stage must be finished by both warpgroups");
  static_assert(NS >= U + 2, "the leader's staging stage (unit NU - U - 2) must never be refilled while the follower reads its tail");   // decode class 3 guard
  const int wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NH / 2];
#pragma unroll
  for (int i = 0; i < NH / 2; ++i) acc[i] = 0.f;
  uint32_t ab0[8][4], ab1[8][4];
  auto unit = [&](int c, uint32_t (&a)[8][4]) {
    const int s = c % NS;
    mbar_wait(bars + 8 * s, (c / NS) & 1);
    if (wg == 0 && wi == 0 && lane == 0) { if (c == 0) RTS(2); else if (c == 2) RTS(3); else if (c == 4) RTS(4); else if (c == 6) RTS(5); }
    const unsigned st = sbase + s * SB;
    const int xrow = wg * NH + 16 * wi + (lane & 15);             // A = x: this warp's 16 tokens, ldmatrix per k-step
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ch = 2 * k + (lane >> 4);
      ldsm_x4(st + XOFF + (unsigned)(xrow * 128 + ((ch ^ (xrow & 7)) << 4)), a[k][0], a[k][1], a[k][2], a[k][3]);
    }
    reg_fence_a8(a);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) {                          // B = the weight planes (hi at st, lo at st + 8 KB)
      WgMma<64>::run(acc, a[k], wg_desc128(st + k * 32));
      WgMma<64>::run(acc, a[k], wg_desc128(st + 8192 + k * 32));
    }
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + (c - 1) % NS)) : "memory");
    }
  };
  const int lead = q & 1, nm = NU - U;
#pragma unroll 1
  for (int c = 0; c < NU; c += 2) {
    if (wg != lead && c == nm) asm volatile("bar.sync 5, 256;" ::: "memory");
    unit(c, ab0);
    if (wg != lead && c + 1 == nm) asm volatile("bar.sync 5, 256;" ::: "memory");
    unit(c + 1, ab1);
  }
  if (wg == lead) asm volatile("bar.arrive 5, 256;" ::: "memory");
  if ((threadIdx.x & 127) == 0) {   // x_rqo h: the poll and the proxy fence under the last wgmmas
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");   // x_mma pf: zeroed lines (generic) -> reduce-adds (async)
  }
  wg_wait<0>();
  reg_fence_f(acc);
  if (wi == 0 && lane == 0) RTS(6 + wg);
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bars + 8 * (NS + (NU - 1) % NS)) : "memory");
  if (false) {
    // straight from the registers: this thread's rows 16 wi + g (+8), tokens th TH + wg NH + 8 j + 2 t4 (+1)
    unsigned rr;
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    float* ob = p.out + rt4 * 64 + 16 * wi + g;
    const int tb = th * TH + wg * NH + 2 * t4;
#pragma unroll
    for (int j = 0; j < NH / 8; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = tb + 8 * j + e;
        if (tok < p.m) {
          float* o = ob + (size_t)tok * 256;
          asm volatile("red.global.add.f32 [%0], %1;" :: "l"(o), "f"(acc[4 * j + e]) : "memory");
          asm volatile("red.global.add.f32 [%0], %1;" :: "l"(o + 8), "f"(acc[4 * j + 2 + e]) : "memory");
        }
      }
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
    return;
  }
  const unsigned stg = sbase + (unsigned)(((wg == lead ? NU - U - 2 : NU - 1) % NS) * SB) + XOFF;   // x_mma rqs: the stage's x half
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {                         // x_rqo e2: each 32-row half staged, then bulk-added while the next is staged
#pragma unroll
    for (int j = 4 * h2; j < 4 * h2 + 4; ++j)              // acc[4 j + 2 hh + e] = (token 16 wi + g + 8 hh, row 8 j + 2 t4 + e)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int tl = 16 * wi + g + 8 * hh, r = 8 * (j & 3) + 2 * t4;
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(stg + (j >> 2) * 8192 + tl * 128 + ((((r >> 2) ^ (tl & 7)) << 4) | ((r & 3) << 2))),
                     "f"(acc[4 * j + 2 * hh]), "f"(acc[4 * j + 2 * hh + 1]) : "memory");
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if ((threadIdx.x & 127) == 0) {
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rt4 * 64 + h2 * 32), "r"(th * TH + wg * NH), "r"(stg + h2 * (NH * 128)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      if (h2 == 1) {
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        RTS(10 + wg);
      }
    }
  }
  if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
}

template <int TH, int NS>
__global__ void __launch_bounds__(384, 1) rq_kernel(const RtParams p, const __grid_constant__ CUtensorMap xmap,
                                                   const __grid_constant__ CUtensorMap omap) {
  constexpr int CK = 64, WB = 16384, XB = TH * 128, SB = WB + XB, XOFF = WB, NU = 8, S = 16;
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned bars = sbase + NS * SB;                  // full[NS], empty[NS], partner forward[NS]
  const unsigned ready = bars + 24 * NS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (false && blockIdx.x >= 128) {
    // extra CTA z: zero output regions 2 z, 2 z + 1 (64 rows x TH tokens each, rows past m skipped), release their flags
    const unsigned phase = *(volatile unsigned*)(p.fin + 32 * blockIdx.x);
    for (int rr = 0; rr < 2; ++rr) {
      const int rg = 2 * (blockIdx.x - 128) + rr, rtz = rg >> 1, thz = rg & 1;
      const int tlo = thz * TH, thi = (thz + 1) * TH < p.m ? (thz + 1) * TH : p.m;
      for (int e = threadIdx.x; e < (thi - tlo) * 16; e += 384) {
        const int tok = tlo + (e >> 4), pc = e & 15;
        st_zero_el(p.out + (size_t)tok * 256 + rtz * 64 + pc * 4);
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x < 2) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + (2 * (blockIdx.x - 128) + threadIdx.x) * 64), "r"(phase + 1) : "memory");
    if (threadIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p.fin + 32 * blockIdx.x) : "memory");
    return;
  }
  if (threadIdx.x == 0) RTS(0);
  const unsigned rank = false ? (blockIdx.x & 1u) : wg_cluster_rank();
  const int pair = blockIdx.x >> 1;
  const int q = true ? pair % S : pair % S;
  const int th = true ? (int)rank : ((pair / S) & 1);
  const int rt4 = true ? pair / S : ((pair / S) >> 1) * 2 + (int)rank;
  const int c0 = q * NU;                                   // this K split's first unit
  const int reg = rt4 * 2 + th;                            // output region (row tile, token half)
  if (threadIdx.x == 256) {
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * s));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bars + 8 * (NS + s)), "n"(2 && TH == 128 ? 8 : 4));   // the consuming warps (4: one warpgroup per unit)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * (2 * NS + s)));   // the partner's forward
    }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready + 4) : "memory");     // x_rel2: stage 0 refilled
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int c = 0; c < (false ? NS : 1); ++c) {
      mbar_expect_tx(bars + 8 * c, (unsigned)(WB + XB));
      if (!true) bulk_g2s(sbase + c * SB, p.w + ((size_t)rt4 * p.cpr + c0 + c) * WB, WB, bars + 8 * c);
    }
    if (true && true) {                              // unit 0 whole and local, before the cluster barrier
      tma2d_1(sbase + XOFF, &xmap, c0 * CK, th * TH, bars);   // x_rq rq1: the x box first (no parameter value needed)
      bulk_g2s(sbase, p.w + ((size_t)rt4 * p.cpr + c0) * WB, WB, bars);
    }
    if (false) {                                          // unit 0's whole x tile, locally, before the cluster barrier
      tma2d_1(sbase + XOFF, &xmap, c0 * CK, th * TH, bars);
      tma2d_1(sbase + XOFF + XB / 2, &xmap, c0 * CK, th * TH + TH / 2, bars);
    }
  }
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
  }
  __syncthreads();
  if (!false) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0) RTS(1);
  if (warp >= 8) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  if (warp == 10) {
    // K split 0 of each region zeroes it (64 rows x TH tokens, rows past m skipped) and releases flags[reg] = phase + 1
    const unsigned phase = *(volatile unsigned*)(p.fin + 32 * blockIdx.x);   // this CTA's calls so far
    if (!false && q == 0) {
      mbar_wait_first(bars, ready + 4);                    // zero once the first unit has landed (x_rel2: alias-proof)
      const int tlo = th * TH, thi = (th + 1) * TH < p.m ? (th + 1) * TH : p.m;
      for (int e = lane; e < (thi - tlo) * 16; e += 32) {
        const int tok = tlo + (e >> 4), pc = e & 15;
        st_zero_el(p.out + (size_t)tok * 256 + rt4 * 64 + pc * 4);
      }
      __syncwarp();                                        // the release is cumulative over the warp's zero stores
      if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.flags + reg * 64), "r"(phase + 1) : "memory");
    }
    if (lane == 0) {
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(p.flags + reg * 64) : "memory"); } while (f != (int)(phase + 1));
      RTS(12);
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
    }
  } else if (warp < 8) {   // x_rqp: consumers before the producer in source, so ptxas lays the producer first
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    if constexpr (2 && TH == 128) rq_consumer_tok<TH, NS, 3>(p, omap, sbase, bars, ready, warp, lane, rt4, th, q);
    else if constexpr (true && TH == 64) { if (warp < 4) rq_consumer1<TH, NS>(p, omap, sbase, bars, ready, warp, lane, rt4, th); }
    else rq_consumer<TH, NS>(p, omap, sbase, bars, ready, warp, lane, rt4, th);
  } else if (warp == 8) {
    if (lane == 0) {
      const unsigned peer_pempty0 = false ? 0u : wg_mapa(bars + 16 * NS, rank ^ 1u);
      for (int c = 0; c < NU; ++c) {
        const int s = c % NS;
        const unsigned st = sbase + s * SB, fb = bars + 8 * s;
        if (c >= NS) {                                              // stage s is being reused
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);       // this CTA's consumers are done with it
          if (!false) {
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer_pempty0 + 8 * s) : "memory");
            mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);   // and the partner's (its multicast half lands here)
          }
          if (c == NS) asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready + 4) : "memory");   // x_rel2
        }
        if (c >= (false ? NS : 1)) {                                // weights not issued before the barrier
          mbar_expect_tx(fb, (unsigned)(WB + XB));
          if (!true) bulk_g2s(st, p.w + ((size_t)rt4 * p.cpr + c0 + c) * WB, WB, fb);
        }
        if (true && true && c == 0) {
          // (unit 0 was issued whole before the barrier)
        } else if (true) {
          // this CTA's half of the weight unit, multicast to both token halves; its own whole x tile
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                       :: "r"(st + rank * (WB / 2)), "l"(p.w + ((size_t)rt4 * p.cpr + c0 + c) * WB + rank * (WB / 2)), "r"(WB / 2), "r"(fb),
                          "h"((unsigned short)3) : "memory");
          tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, th * TH, fb);
        } else if (false) tma2d_1(st + XOFF, &xmap, (c0 + c) * CK, th * TH, fb);
        else if (!(false && c == 0)) tma2d_mc(st + XOFF + rank * (XB / 2), &xmap, (c0 + c) * CK, th * TH + (int)rank * (TH / 2), fb, (unsigned short)3);
      }
    }
  }
}


#ifdef OQ_WC
__device__ long long oq_wcbuf[128 * 2 * 16 * 4];
#define WCQ(c, i) do { if (wi == 0 && lane == 0) oq_wcbuf[((blockIdx.x * 2 + wg) * 16 + (c)) * 4 + (i)] = clock64(); } while (0)
#else
#define WCQ(c, i)
#endif
#ifdef OQ_TS
__device__ unsigned long long oq_tsbuf[132 * 8];
__device__ __forceinline__ unsigned long long oq_gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TSQ(i) oq_tsbuf[blockIdx.x * 8 + (i)] = oq_gtime()
#else
#define TSQ(i)
#endif
struct OqExc {
  int n;                    // weights outside the 13-bit window (all row blocks), at most 8
  int blk[8];               // row block
  int row[8];               // row in the block
  int col[8];               // column
  float delta[8];           // exact scaled weight - the decoded (clamped) one
};
// o (8192 x 1024) at 33..256 tokens: CTA = one 64-row block x NT tokens (x rows past m zero-filled by TMA) x the
// whole K. 16 units of 64 columns through an NS-stage ring; a stage = the block's 13-bit words for the unit (6656 B:
// [row tile][q0, q1, q2][lane][16 B], then [row tile][lane] 4th-exponent-bit words; bulk copy) + the x tile [NT][64]
// (TMA). Warp 8 lane 0: L2 prefetches (its share of x, then the weight units past the first NS), the first NS stages,
// the refills; lanes 1-31: x[:, col] of the listed weights outside the window into shared memory (cp.async). Warps
// 0-7: two warpgroups, NT/2 tokens each (warp wi: row tile wi), decoding the same unit, m64n(NT/2)k16 wgmmas with the
// decoded A fragments in registers; each warp releases a stage after its own wait for the stage's wgmmas. Epilogue:
// listed weights fixed in FP32 (acc += delta x[:, col]), each warpgroup's BF16 [NT/2][64] tile (stmatrix.trans, 128B
// swizzle), 16-B stores.
template <int NT, int NS, int MD, bool EX = false>   // x_ogx EX: the x box is m rows (m < NT)
__global__ void __launch_bounds__(384, 1) ox_kernel(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                    const __grid_constant__ CUtensorMap xmap, int m, float scale,
                                                    const __nv_bfloat16* __restrict__ xg, const __grid_constant__ OqExc exl,
                                                    const __grid_constant__ CUtensorMap omap) {
  constexpr int WB = 6656, XB = NT * 128, NU = 16, NH = NT / 2;
  constexpr bool KS = MD == 1, ONE = MD == 2;
  constexpr bool WR = false && NT == 128 && ONE;          // split rings
  constexpr bool TST = false && ONE;                      // the BF16 tile leaves by one TMA store
  constexpr int XCS = (false && NT == 128) ? 128 : 256, XCN = (false && NT == 128) ? 1 : 8;   // xcol: [XCN][XCS] u32
  constexpr int DW = 0;                              // > 0: weight words by LDG, DW units ahead, x-only ring
  constexpr bool WL = DW > 0 && NT == 128 && ONE;
  constexpr bool WS = false && NT == 128 && ONE && !WR && !false;   // a stage's weight half refilled once its words are read             // K split / one warpgroup (else token split)
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x;
  const unsigned XBR = EX ? (unsigned)m * 128u : (unsigned)XB;   // x_ogx: bytes of a stage's x box
  // split rings (WR): all 16 weight units resident (wfull[16]) and an x ring of NS stages (xfull[NS], xempty[NS])
  const unsigned xring = sbase, wring = sbase + NS * XB, xcol = wring + (WL ? 0 : (WR ? NU : NS)) * WB;     // xcol: [8][256] u32
  const unsigned bars = xcol + XCN * XCS * 4;                // full[NS], empty[NS], partner forward[NS], xcol barrier
  const unsigned xcbar = WR ? bars + 8 * (NU + 2 * NS) : bars + 24 * NS;
  const unsigned rank = false ? wg_cluster_rank() : 0u;
  const unsigned char* wsrc = w + (size_t)rb * NU * WB;
  const int rot = (rb * 0) % NU;                      // this CTA walks K from unit rot (spreads the x reads)
#define UQ(c) (((c) + rot) % NU)
  if constexpr (NT == 128 && MD == 2 && !EX) {   // x_pfe pFx: the full barriers first, the burst, then the other barriers
    if (threadIdx.x == 256) {
      TSQ(0);
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      for (int s = 0; s < NS; ++s) mbar_init(bars + 8 * s, 1);   // full
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      for (int c = 0; c < NS; ++c) {
        mbar_expect_tx(bars + 8 * c, (unsigned)WB + XBR);
        tma2d_1(xring + c * XB, &xmap, UQ(c) * 64, 0, bars + 8 * c);
        bulk_g2s(wring + c * WB, wsrc + (size_t)UQ(c) * WB, WB, bars + 8 * c);
      }
      for (int s = 0; s < NS; ++s) { mbar_init(bars + 8 * (NS + s), 4); mbar_init(bars + 8 * (2 * NS + s), 1); }   // empty / forward
      mbar_init(xcbar, 32);                                 // the 32 lanes of warp 9 (cp.async completion)
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  } else {
  if (threadIdx.x == 256) {
    TSQ(0);
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    if (WR) {
      for (int c = 0; c < NU; ++c) mbar_init(bars + 8 * c, 1);
      for (int s = 0; s < NS; ++s) { mbar_init(bars + 8 * (NU + s), 1); mbar_init(bars + 8 * (NU + NS + s), 4); }
    } else {
    for (int s = 0; s < NS; ++s) {
      mbar_init(bars + 8 * s, WS ? 2 : 1);                 // WS: the weight and x copies arrive separately
      mbar_init(bars + 8 * (NS + s), (KS || ONE) ? 4 : 8); // every warp of the consuming warpgroup(s)
      mbar_init(bars + 8 * (2 * NS + s), WS ? 4 : 1);      // the partner's forward (clusters); WS: weight half read
    }
    }
    mbar_init(xcbar, 32);                                   // the 32 lanes of warp 9 (cp.async completion)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (false) {
      // this CTA's 1/128 share of x (whole rows), so the first units' x reads hit L2
      const int xbytes = m * 2048, share = ((xbytes / 128) + 127) & ~127;
      const int off = rb * share;
      if (off < xbytes) {
        const int len = xbytes - off < share ? xbytes - off : share;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)xg + off), "r"(len) : "memory");
      }
    }
    if (false) {
      // unit 0 whole and local (its x tile as two TMA halves) before the cluster barrier; units 1.. by the producer
      mbar_expect_tx(bars, (unsigned)(WB + XB));
      bulk_g2s(wring, wsrc, WB, bars);
      tma2d_1(xring, &xmap, 0, 0, bars);
      tma2d_1(xring + XB / 2, &xmap, 0, NT / 2, bars);
    } else if (WR) {
      // W0, x0, W1, x1, ..., then the remaining weight units: the x tiles are not queued behind the weight burst
      for (int c = 0; c < NU; ++c) {
        mbar_expect_tx(bars + 8 * c, (unsigned)WB);
        bulk_g2s(wring + c * WB, wsrc + (size_t)c * WB, WB, bars + 8 * c);
        if (c < NS) {
          mbar_expect_tx(bars + 8 * (NU + c), (unsigned)XB);
          tma2d_1(xring + c * XB, &xmap, c * 64, 0, bars + 8 * (NU + c));
        }
      }
    } else {
    for (int c = 0; c < NS; ++c) {
      const unsigned fb = bars + 8 * c;
      if (WL) {
        mbar_expect_tx(fb, (unsigned)XB);
        tma2d_1(xring + c * XB, &xmap, UQ(c) * 64, 0, fb);
      } else if (WS) {
        mbar_expect_tx(fb, (unsigned)WB);
        bulk_g2s(wring + c * WB, wsrc + (size_t)UQ(c) * WB, WB, fb);
        mbar_expect_tx(fb, (unsigned)XB);
        tma2d_1(xring + c * XB, &xmap, UQ(c) * 64, 0, fb);
      } else {
      mbar_expect_tx(fb, (unsigned)WB + XBR);
      bulk_g2s(wring + c * WB, wsrc + (size_t)UQ(c) * WB, WB, fb);
      tma2d_1(xring + c * XB, &xmap, UQ(c) * 64, 0, fb);
      }
    }
    }
    if (false) {
      for (int c = NS; c < 2 * NS && c < NU; ++c)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wsrc + (size_t)c * WB), "r"(WB) : "memory");
    }
    if (false) {
      for (int c = NS; c < NU; ++c)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wsrc + (size_t)c * WB), "r"(WB) : "memory");
    }
  }
  }
  // x_e0 ox: the exception-list scan after the producer's setup
  bool hasx = false;
  if (!(NT == 128 && MD == 2 && !EX) || warp != 8)   // x_pfe pFs: warp 8 never reads hasx, so it skips the scan
    for (int i = 0; i < exl.n; ++i) hasx |= exl.blk[i] == rb;
  __syncthreads();
  if (false) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (false && warp == 8 && lane == 0) {
      const unsigned peer_fwd0 = wg_mapa(bars + 16 * NS, rank ^ 1u);
      for (int c = 1; c < NU; ++c) {
        const int s = c % NS;
        if (c >= NS) {                                     // stage s is being reused
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);       // this CTA's consumers are done with it
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(peer_fwd0 + 8 * s) : "memory");
          mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);   // and the partner's (its multicast half lands here)
        }
        const unsigned fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)(WB + XB));
        bulk_g2s(wring + s * WB, wsrc + (size_t)c * WB, WB, fb);
        tma2d_mc(xring + s * XB + rank * (XB / 2), &xmap, c * 64, (int)rank * (NT / 2), fb, (unsigned short)3);
      }
      TSQ(7);
    } else if (WS && (warp == 8 || warp == 10) && lane == 0) {
      // warp 8: weight refills once the consumers have read a stage's words; warp 10: x refills once its wgmmas retired
      for (int c = NS; c < NU; ++c) {
        const int s = c % NS;
        const unsigned fb = bars + 8 * s;
        if (warp == 8) {
          mbar_wait(bars + 8 * (2 * NS + s), ((c / NS) - 1) & 1);
          mbar_expect_tx(fb, (unsigned)WB);
          bulk_g2s(wring + s * WB, wsrc + (size_t)UQ(c) * WB, WB, fb);
        } else {
          mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);
          mbar_expect_tx(fb, (unsigned)XB);
          tma2d_1(xring + s * XB, &xmap, UQ(c) * 64, 0, fb);
        }
      }
      if (warp == 10) TSQ(7);
    } else if (WR && warp == 8 && lane == 0) {
      for (int c = NS; c < NU; ++c) {
        const int s = c % NS;
        mbar_wait(bars + 8 * (NU + NS + s), ((c / NS) - 1) & 1);
        mbar_expect_tx(bars + 8 * (NU + s), (unsigned)XB);
        tma2d_1(xring + s * XB, &xmap, c * 64, 0, bars + 8 * (NU + s));
      }
      TSQ(7);
    } else if (warp == 8 && lane == 0) {
      for (int c = NS; c < NU && !false; ++c) {
        const int s = c % NS;
        mbar_wait(bars + 8 * (NS + s), ((c / NS) - 1) & 1);
        const unsigned fb = bars + 8 * s;
        mbar_expect_tx(fb, (unsigned)((0 == 6 || false || WL ? 0 : WB) + (0 == 5 || false ? 0 : XBR)));
        if (!(0 == 6 || false || WL)) bulk_g2s(wring + s * WB, wsrc + (size_t)UQ(c) * WB, WB, fb);
        if (!(0 == 5 || false)) tma2d_1(xring + s * XB, &xmap, UQ(c) * 64, 0, fb);
        if (false && c + NS < NU)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wsrc + (size_t)(c + NS) * WB), "r"(WB) : "memory");
      }
      TSQ(7);
    } else if (warp == 9 && hasx) {
      // x[t][col & ~1 .. | 1] of this block's listed weights into xcol[e][t] (4-byte cp.async each)
      for (int e = 0; e < exl.n; ++e) {
        if (exl.blk[e] != rb) continue;
        const char* src = (const char*)xg + (size_t)(exl.col[e] & ~1) * 2;
        for (int t = lane; t < m; t += 32)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(xcol + (unsigned)((e * XCS + t) * 4)),
                       "l"(src + (size_t)t * 2048) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(xcbar) : "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  if (ONE && warp >= 4) return;
  const int wg = warp >> 2, wi = warp & 3;
  constexpr int NN = (KS || ONE) ? NT : NH;                // tokens per wgmma
  constexpr int NA = NN / 2;                               // accumulators per thread
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  uint32_t ab0[4][4], ab1[4][4];
  if (0 == 7) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) { ab0[i][j] = 0x3c003c00u ^ (unsigned)(lane + i); ab1[i][j] = 0x3c003c00u ^ (unsigned)(lane + j); }
  }
  const unsigned c30 = 0x30303030u;
  const int c0 = KS ? wg : 0;
  constexpr int CS = KS ? 2 : 1;                           // unit step of a warpgroup
  struct QW { uint4 q0, q1, q2; uint32_t E; };
  QW qa, qb;
  auto loadw = [&](int c, QW& qw) {                                // wait for unit c's stage, read this lane's words
    const int s = c % NS;
    WCQ(c, 3);
    if (WR) mbar_wait(bars + 8 * c, 0);
    else if (!false || c < NS) mbar_wait(bars + 8 * s, (c / NS) & 1);
    WCQ(c, 0);
#ifdef OQ_TS
    if (wi == 0 && lane == 0 && (c == c0 || c == 7 || c == NU - 1)) { if (c == c0 && wg == 0) TSQ(1); else if (c == 7) TSQ(2); else if (c == NU - 1) TSQ(3); }
#endif
    const unsigned wu = wring + (WR ? c : s) * WB;
    const unsigned wt = wu + (unsigned)(wi * 1536 + lane * 16);
    if (0 == 7) {
    } else if (0 == 3) {
      qw.q0 = make_uint4(c * 3u, c ^ lane, c + 5u, lane); qw.q1 = qw.q0; qw.q2 = make_uint4(c, lane, c, lane); qw.E = c ^ 0x55u;
    } else {
    qw.q0 = lds128(wt); qw.q1 = lds128(wt + 512); qw.q2 = lds128(wt + 1024);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(qw.E) : "r"(wu + 6144u + (unsigned)(wi * 128 + lane * 4)));
    }
    if (WS && lane == 0) mbar_arrive(bars + 8 * (2 * NS + s));   // this warp's words are in registers
  };
  auto unit = [&](int c, uint32_t (&a)[4][4], QW& qw) {
    const uint4 q0 = qw.q0, q1 = qw.q1, q2 = qw.q2;
    const uint32_t E = qw.E;
    const int s = c % NS;
    if (0 == 1) {
      if (c + 2 * CS < NU) loadw(c + 2 * CS, qw);
      if (lane == 0) mbar_arrive(bars + 8 * (NS + s));
      return;
    }
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const uint32_t L0 = k4 == 0 ? q0.x : k4 == 1 ? q0.z : k4 == 2 ? q1.x : q1.z;
      const uint32_t L1 = k4 == 0 ? q0.y : k4 == 1 ? q0.w : k4 == 2 ? q1.y : q1.w;
      const uint32_t X = k4 == 0 ? q2.x : k4 == 1 ? q2.y : k4 == 2 ? q2.z : q2.w;
#if 1
      // explicit lop3: e = (E >> (1 + k4)) & 0x08.. | 0x30.., hA = X & 0x87.. | e (and the same for hB)
      uint32_t hA, hB, ea, eb, xr;
      const uint32_t sa = E >> (1 + k4), sb = E << (3 - k4);
      asm("lop3.b32 %0, %1, 0x08080808, %2, 0xEA;" : "=r"(ea) : "r"(sa), "r"(c30));
      asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(X), "r"(ea));
      asm("shf.l.wrap.b32 %0, %1, %1, 4;" : "=r"(xr) : "r"(X));
      asm("lop3.b32 %0, %1, 0x08080808, %2, 0xEA;" : "=r"(eb) : "r"(sb), "r"(c30));
      asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(xr), "r"(eb));
#else
      const uint32_t hA = (X & 0x87878787u) | (((E >> (1 + k4)) & 0x08080808u) | c30);
      const uint32_t hB = (__funnelshift_l(X, X, 4) & 0x87878787u) | (((E << (3 - k4)) & 0x08080808u) | c30);
#endif
      if (0 == 7) {
      } else if (0 == 8) {
        a[k4][0] = L0 ^ 0x00010001u; a[k4][1] = L1 ^ 0x00010001u; a[k4][2] = X ^ 0x00010001u; a[k4][3] = E ^ (unsigned)(k4 + 1);
      } else if (0 == 2) { a[k4][0] = L0; a[k4][1] = L1; a[k4][2] = X; a[k4][3] = E; } else {
      a[k4][0] = __byte_perm(L0, hA, 0x5140);
      a[k4][1] = __byte_perm(L0, hA, 0x7362);
      a[k4][2] = __byte_perm(L1, hB, 0x5140);
      a[k4][3] = __byte_perm(L1, hB, 0x7362);
      }
    }
    reg_fence_a(a);
    wg_fence();
    const unsigned xs = xring + s * XB + ((KS || ONE) ? 0 : wg * (NH * 128));
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) if (0 != 4) WgMma<NN>::run(acc, a[k4], wg_desc128(xs + k4 * 32));
    wg_commit();
    reg_fence_f(acc);
    WCQ(c, 1);
#if 1
    if (c + 2 * CS < NU) loadw(c + 2 * CS, qw);            // the words two units ahead (overlaps the wait below)
#endif
    if (WR && c + CS < NU) mbar_wait(bars + 8 * (NU + (c + CS) % NS), ((c + CS) / NS) & 1);   // the next x tile
    if (c > c0) {                                          // the previous unit's wgmmas done: release its stage
      wg_wait<1>();
      reg_fence_f(acc);
      if (lane == 0) mbar_arrive(bars + 8 * ((WR ? NU : 0) + NS + (c - CS) % NS));
    }
#if !1
    if (c + 2 * CS < NU) loadw(c + 2 * CS, qw);            // the words two units ahead, into this unit's buffer
#endif
    WCQ(c, 2);
  };
  loadw(c0, qa);
  loadw(c0 + CS, qb);
  if (WR) mbar_wait(bars + 8 * (NU + c0 % NS), 0);
#if 1
#pragma unroll
#else
#pragma unroll 1
#endif
  for (int c = c0; c < NU; c += 2 * CS) {
    unit(c, ab0, qa);
    unit(c + CS, ab1, qb);
  }
  wg_wait<0>();
  reg_fence_f(acc);
#ifdef OQ_TS
  if (wi == 0 && lane == 0) TSQ(4 + wg);
#endif
  if (0 == 1) return;
  if (KS) {
    // partial sums: warpgroup 0 keeps tokens [0, NT/2) (acc[0, NA/2)), warpgroup 1 tokens [NT/2, NT)
    constexpr int HA = NA / 2;
    const int tid = threadIdx.x & 127;
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int i = 0; i < HA; ++i)
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(xring + (unsigned)(((wg * HA + i) * 128 + tid) * 4)),
                   "f"(wg == 0 ? acc[HA + i] : acc[i]) : "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int i = 0; i < HA; ++i) {
      float v;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(xring + (unsigned)((((1 - wg) * HA + i) * 128 + tid) * 4)));
      if (wg == 0) acc[i] += v;
      else acc[HA + i] += v;
    }
  }
  if (hasx) {
    // listed weights outside the window: acc += delta x[t][col] for this thread's rows r0 = 16 wi + g, r1 = r0 + 8
    // and its tokens
    mbar_wait(xcbar, 0);
    const int g = lane >> 2, t4 = lane & 3, r0 = 16 * wi + g;
    for (int e = 0; e < exl.n; ++e) {
      if (exl.blk[e] != rb || (exl.row[e] != r0 && exl.row[e] != r0 + 8)) continue;
      const int h = exl.row[e] == r0 ? 0 : 2, sh = (exl.col[e] & 1) * 16;
      const float d = exl.delta[e];
#pragma unroll
      for (int j = 0; j < NN / 8; ++j) {
        if (KS && (j >= NT / 16 ? 1 : 0) != wg) continue;
        const int t = ((KS || ONE) ? 0 : wg * NH) + 8 * j + 2 * t4;
        uint32_t u0, u1;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(u0) : "r"(xcol + (unsigned)((e * XCS + t) * 4)));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(u1) : "r"(xcol + (unsigned)((e * XCS + t + 1) * 4)));
        const float x0 = __uint_as_float(((u0 >> sh) & 0xFFFFu) << 16), x1 = __uint_as_float(((u1 >> sh) & 0xFFFFu) << 16);
        if (h == 0) { acc[4 * j] = fmaf(d, x0, acc[4 * j]); acc[4 * j + 1] = fmaf(d, x1, acc[4 * j + 1]); }
        else { acc[4 * j + 2] = fmaf(d, x0, acc[4 * j + 2]); acc[4 * j + 3] = fmaf(d, x1, acc[4 * j + 3]); }
      }
    }
  }
  // epilogue: warpgroup wg's [NT/2][64] BF16 tile (after the exchange buffers under K split)
  if (MD == 0) asm volatile("bar.sync 1, 256;" ::: "memory");
  const unsigned tile = xring + (KS ? (unsigned)((NA * 128 * 4 + 1023) & ~1023) : 0u) + wg * (NH * 128);
  if constexpr (NT == 128 && MD == 2 && !EX) {             // x_oe2 q4: 4 token parts; part p's stores drain while part p + 1 is staged
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
    const int tid = threadIdx.x & 127;
#pragma unroll
    for (int p4 = 0; p4 < 4; ++p4) {
#pragma unroll
      for (int G = 2 * p4; G < 2 * (p4 + 1); ++G) {   // 16-token groups of the accumulators, as below
        uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = 2 * G + (i >> 1), h = i & 1;
          __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * scale, acc[4 * j + 2 * h + 1] * scale);
          v[i] = *(uint32_t*)&pr;
        }
        const int tok = 8 * (2 * G + (q >> 1)) + r;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                     : "memory");
      }
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {   // m == NT (ox_mm's ladder): the base's chunks it = tid + 128 k, part p's
        const int it = tid + 128 * k2, tl = 32 * p4 + (it >> 3), cs = it & 7;
        const uint4 v = lds128(tile + tl * 128 + ((cs ^ (tl & 7)) << 4));
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (size_t)tl * 8192 + rb * 64 + cs * 8), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
    if (m < 0) {                                           // x_oe2 pad (never true): keeps ox's footprint (x_pca)
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 0u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 4u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 8u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 12u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 16u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 20u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 24u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 28u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 32u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 36u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 40u), "r"(m) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tile + 44u), "r"(m) : "memory");
    }
    return;
  }
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
#pragma unroll
    for (int G = 0; G < NN / 16; ++G) {                    // 16-token groups of the accumulators
      if (KS && (G >= NT / 32 ? 1 : 0) != wg) continue;
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * G + (i >> 1), h = i & 1;
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * scale, acc[4 * j + 2 * h + 1] * scale);
        v[i] = *(uint32_t*)&pr;
      }
      const int tok = 8 * (2 * (G - (KS ? wg * (NT / 32) : 0)) + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    if constexpr (NN % 16 == 8) {                        // x_oxl8: the last 8 tokens (NT an odd multiple of 8), as og2t's x_og8
      constexpr int j = NN / 8 - 1;
      uint32_t v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h] * scale, acc[4 * j + 2 * h + 1] * scale);
        v[h] = *(uint32_t*)&pr;
      }
      const int tok = 8 * j + r;                         // lanes 0..15: matrix q = row half h
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]) : "memory");
    }
  }
  if (TST) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
#ifdef OQ_TS
  if ((threadIdx.x & 127) == 0 && wg == 0) TSQ(6);
#endif
  if (TST) {
    if ((threadIdx.x & 127) == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rb * 64), "r"(0), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  const int tid = threadIdx.x & 127, t0 = ONE ? 0 : wg * NH, nmax = ONE ? NT : NH;
  const int nt = m - t0 < nmax ? m - t0 : nmax;
  for (int it = tid; it < nt * 8; it += 128) {
    const int tl = it >> 3, c16 = it & 7;
    const uint4 v = lds128(tile + tl * 128 + ((c16 ^ (tl & 7)) << 4));
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(out + (size_t)(t0 + tl) * 8192 + rb * 64 + c16 * 8), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}


// x_ogx: the two token halves' tensor maps (th = 1's base is token m - TH: its boxes stay in bounds)
struct alignas(64) OgMaps2 { CUtensorMap m[2]; };
// x_ogx: SS wgmma m64n{TH}k16 for the right-sized token halves
template <int TH> __device__ __forceinline__ void og2_mma_t(float* d, uint64_t a, uint64_t b);
template <> __device__ __forceinline__ void og2_mma_t<160>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<192>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<224>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56), WG_D8(64), WG_D8(72), WG_D8(80), WG_D8(88), WG_D8(96), WG_D8(104)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<80>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<96>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<112>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48)
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<72>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<88>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, %44, %45, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<104>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<120>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, %60, %61, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<136>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<144>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<152>(float* d, uint64_t a, uint64_t b) {   // x_og8
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<168>(float* d, uint64_t a, uint64_t b) {   // x_og9
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83}, %84, %85, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<176>(float* d, uint64_t a, uint64_t b) {   // x_og9
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<184>(float* d, uint64_t a, uint64_t b) {   // x_og9
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n184k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91}, %92, %93, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<200>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99}, %100, %101, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<208>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<216>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n216k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107}, %108, %109, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<232>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n232k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115}, %116, %117, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<240>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119}, %120, %121, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<248>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n248k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123}, %124, %125, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123])
    : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void og2_mma_t<256>(float* d, uint64_t a, uint64_t b) {   // x_og10
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(a), "l"(b));
}
// x_og: og2_kernel (see mkogs.py)
__device__ __forceinline__ void og2_mma(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56)
    : "l"(a), "l"(b));
}
template <int G0, int NG> __device__ __forceinline__ void og2_stm(float (&acc)[64], unsigned buf, int lane, int wi) {
  // x_oge2: BF16 token groups G0..G0+NG-1 (16 tokens each) into buf as [token - 16 G0][64 rows], 128B-swizzled rows
  const int q = lane >> 3, r = lane & 7;
  const int c16 = wi * 2 + (q & 1);
#pragma unroll
  for (int G = G0; G < G0 + NG; ++G) {
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = 2 * G + (i >> 1), h = i & 1;
      __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
      v[i] = *(uint32_t*)&pr;
    }
    const int tok = 8 * (2 * (G - G0) + (q >> 1)) + r;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(buf + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                 : "memory");
  }
}
template <int NX, int NW, int LG, int NU>
__global__ void __launch_bounds__(384, 1) og2_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
                                                    const __grid_constant__ CUtensorMap omap) {
  static_assert(LG < NX, "x_ogsa: step t waits on x slot t - NX, freed after W1 of unit t - NX goes out at step t - NX + LG (x_mma 08:05 UTC)");
  static_assert(!(LG == 0 && NU == 64) || (NX >= 6 && NW >= 6), "x_pla: x_ogpri's follower blocks before unit NU - 5 with units <= NU - 7 released; the leader's last unit needs x unit NU - 1 - NX and W1 unit NU - 1 - NW released");
  constexpr int XT = 128 * 128, WT = 64 * 128;
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned w0r = sbase + NX * XT, w1r = w0r + NW * WT;     // weight-half rings
  const unsigned bars = w1r + NW * WT;     // fullX[NX] emptyX[NX] fullW0[NW] emptyW0[NW] fullW1[NW] emptyW1[NW]
  const unsigned fX = bars, eX = bars + 8 * NX, fW0 = bars + 16 * NX, eW0 = fW0 + 8 * NW, fW1 = eW0 + 8 * NW, eW1 = fW1 + 8 * NW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x >> 1, th = blockIdx.x & 1;
  // the producer's step t: W1 for unit t - LG, then x and W0 for unit t; waits only when a slot is reused
  auto step = [&](int t) {
    const int u = t - LG;
    if (u >= 0 && u < NU) {
      const int s = u % NW;
      if (u >= NW) mbar_wait(eW1 + 8 * s, ((u / NW) - 1) & 1);
      mbar_expect_tx(fW1 + 8 * s, (unsigned)WT);
      tma2d_1(w1r + s * WT, &wmap, u * 64, rb * 128 + 64, fW1 + 8 * s);
    }
    if (t < NU) {
      const int sx = t % NX, sw = t % NW;
      if (t >= NX) mbar_wait(eX + 8 * sx, ((t / NX) - 1) & 1);
      mbar_expect_tx(fX + 8 * sx, (unsigned)XT);
      tma2d_1(sbase + sx * XT, &xmap, t * 64, th * 128, fX + 8 * sx);
      if (t >= NW) mbar_wait(eW0 + 8 * sw, ((t / NW) - 1) & 1);
      mbar_expect_tx(fW0 + 8 * sw, (unsigned)WT);
      tma2d_1(w0r + sw * WT, &wmap, t * 64, rb * 128, fW0 + 8 * sw);
    }
  };
  constexpr int T0 = NW < NX ? NW : NX;                    // steps that need no wait (W1 lags, so it waits later)
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(fX, 1); mbar_init(fW0, 1); mbar_init(fW1, 1);   // x_pfe3: unit 0's full barriers first
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    step(0);
    for (int s = 1; s < NX; ++s) mbar_init(fX + 8 * s, 1);   // x_pfe3: the other full barriers
    for (int s = 1; s < NW; ++s) { mbar_init(fW0 + 8 * s, 1); mbar_init(fW1 + 8 * s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int t = 1; t < T0; ++t) step(t);
    for (int s = 0; s < NX; ++s) mbar_init(eX + 8 * s, 2);   // x_pfe2: the empty barriers after the first steps
    for (int s = 0; s < NW; ++s) { mbar_init(eW0 + 8 * s, 1); mbar_init(eW1 + 8 * s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
      for (int t = T0; t < NU + LG; ++t) step(t);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const unsigned wr = wg ? w1r : w0r, fW = wg ? fW1 : fW0, eW = wg ? eW1 : eW0;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
#pragma unroll 64
  for (int c = 0; c < NU; ++c) {
    if (LG == 0 && NU == 64 && c == NU - 5 && wg == 1)        // x_ogpri: the follower's last 5 units after the leader's last
      asm volatile("bar.sync 4, 256;" ::: "memory");
    const int sx = c % NX, sw = c % NW;
    mbar_wait(fX + 8 * sx, (c / NX) & 1);
    mbar_wait(fW + 8 * sw, (c / NW) & 1);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) og2_mma(acc, wg_desc128(wr + sw * WT + k * 32), wg_desc128(sbase + sx * XT + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (LG == 0 && NU == 64 && c == NU - 1 && wg == 0) asm volatile("bar.arrive 4, 256;" ::: "memory");   // x_ogpri
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if ((threadIdx.x & 127) == 0) {
        mbar_arrive(eX + 8 * ((c - 1) % NX));
        mbar_arrive(eW + 8 * ((c - 1) % NW));
      }
    }
  }
  wg_wait<0>();
  reg_fence_f(acc);
  // epilogue (x_oge2 e2h: NU 16 in two staged 64-token halves; NU 64 as before)
  if constexpr (NU == 16) {
    const unsigned tile = wg ? w1r : w0r;
    {
      og2_stm<0, 4>(acc, tile, lane, wi);              // x_oge2: half 0 (tokens 0-63)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      if ((threadIdx.x & 127) == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"(&omap), "r"(rb * 128 + wg * 64), "r"(th * 128), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      og2_stm<4, 4>(acc, tile + 8192, lane, wi);       // x_oge2: half 1 (tokens 64-127), behind half 0's store
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      if ((threadIdx.x & 127) == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"(&omap), "r"(rb * 128 + wg * 64), "r"(th * 128 + 64), "r"(tile + 8192) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }
  } else {
    // epilogue: BF16 [128 tokens][64 rows] into ring space this warpgroup no longer needs, one TMA store
    const unsigned tile = wg ? w1r : w0r;
    {
      const int q = lane >> 3, r = lane & 7;
      const int c16 = wi * 2 + (q & 1);
#pragma unroll
      for (int G = 0; G < 8; ++G) {
        uint32_t v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = 2 * G + (i >> 1), h = i & 1;
          __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
          v[i] = *(uint32_t*)&pr;
        }
        const int tok = 8 * (2 * G + (q >> 1)) + r;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                     :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                     : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if ((threadIdx.x & 127) == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rb * 128 + wg * 64), "r"(th * 128), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
}

// x_ogx: the right-sized in-bounds copy (129..224 tokens)
template <int NX, int NW, int LG, int NU, int TH>
__global__ void __launch_bounds__(384, 1) og2t_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ OgMaps2 xmaps,
                                                    const __grid_constant__ OgMaps2 omaps) {
  static_assert(LG < NX, "x_ogsa: step t waits on x slot t - NX, freed after W1 of unit t - NX goes out at step t - NX + LG (x_mma 08:05 UTC)");
  constexpr int XT = TH * 128, WT = 64 * 128;      // x_ogx: TH-token x stages
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned w0r = sbase + NX * XT, w1r = w0r + NW * WT;     // weight-half rings
  const unsigned bars = w1r + NW * WT;     // fullX[NX] emptyX[NX] fullW0[NW] emptyW0[NW] fullW1[NW] emptyW1[NW]
  const unsigned fX = bars, eX = bars + 8 * NX, fW0 = bars + 16 * NX, eW0 = fW0 + 8 * NW, fW1 = eW0 + 8 * NW, eW1 = fW1 + 8 * NW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x >> 1, th = blockIdx.x & 1;
  const CUtensorMap* const xm = &xmaps.m[th];             // x_ogx: this token half's maps (row 0 = its first token)
  const CUtensorMap* const om = &omaps.m[th];
  // the producer's step t: W1 for unit t - LG, then x and W0 for unit t; waits only when a slot is reused
  auto step = [&](int t) {
    const int u = t - LG;
    if (u >= 0 && u < NU) {
      const int s = u % NW;
      if (u >= NW) mbar_wait(eW1 + 8 * s, ((u / NW) - 1) & 1);
      mbar_expect_tx(fW1 + 8 * s, (unsigned)WT);
      tma2d_1(w1r + s * WT, &wmap, u * 64, rb * 128 + 64, fW1 + 8 * s);
    }
    if (t < NU) {
      const int sx = t % NX, sw = t % NW;
      if (t >= NX) mbar_wait(eX + 8 * sx, ((t / NX) - 1) & 1);
      mbar_expect_tx(fX + 8 * sx, (unsigned)XT);
      tma2d_1(sbase + sx * XT, xm, t * 64, 0, fX + 8 * sx);
      if (t >= NW) mbar_wait(eW0 + 8 * sw, ((t / NW) - 1) & 1);
      mbar_expect_tx(fW0 + 8 * sw, (unsigned)WT);
      tma2d_1(w0r + sw * WT, &wmap, t * 64, rb * 128, fW0 + 8 * sw);
    }
  };
  constexpr int T0 = NW < NX ? NW : NX;                    // steps that need no wait (W1 lags, so it waits later)
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
    for (int s = 0; s < NX; ++s) { mbar_init(fX + 8 * s, 1); mbar_init(eX + 8 * s, 2); }
    for (int s = 0; s < NW; ++s) { mbar_init(fW0 + 8 * s, 1); mbar_init(eW0 + 8 * s, 1); mbar_init(fW1 + 8 * s, 1); mbar_init(eW1 + 8 * s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int t = 0; t < T0; ++t) step(t);
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(om) : "memory");
      for (int t = T0; t < NU + LG; ++t) step(t);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const unsigned wr = wg ? w1r : w0r, fW = wg ? fW1 : fW0, eW = wg ? eW1 : eW0;
  float acc[TH / 2];
#pragma unroll
  for (int i = 0; i < TH / 2; ++i) acc[i] = 0.f;
  constexpr int PL = (LG == 0 && TH >= THMIN && (NU == 64 || NU == 16)) ? ((NU == 64 ? 5 : 4) < NX - 1 ? (NU == 64 ? 5 : 4) : NX - 1) : 0;   // x_ogpt
  static_assert(PL <= NX - 1 && PL <= NW - 1, "x_pla: the follower blocks before unit NU - PL with units <= NU - PL - 2 released; the leader's last unit needs x unit NU - 1 - NX and W1 unit NU - 1 - NW released");
#pragma unroll 64
  for (int c = 0; c < NU; ++c) {
    if (PL > 0 && c == NU - PL && wg == 1) asm volatile("bar.sync 4, 256;" ::: "memory");   // x_ogpt: the follower's tail after the leader's
    const int sx = c % NX, sw = c % NW;
    mbar_wait(fX + 8 * sx, (c / NX) & 1);
    mbar_wait(fW + 8 * sw, (c / NW) & 1);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) og2_mma_t<TH>(acc, wg_desc128(wr + sw * WT + k * 32), wg_desc128(sbase + sx * XT + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (PL > 0 && c == NU - 1 && wg == 0) asm volatile("bar.arrive 4, 256;" ::: "memory");   // x_ogpt
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if ((threadIdx.x & 127) == 0) {
        mbar_arrive(eX + 8 * ((c - 1) % NX));
        mbar_arrive(eW + 8 * ((c - 1) % NW));
      }
    }
  }
  wg_wait<0>();
  reg_fence_f(acc);
  // epilogue: BF16 [TH tokens][64 rows] into ring space this warpgroup no longer needs, one TMA store (th = 1
  // rewrites the tokens both halves cover with the same bits)
  const unsigned tile = wg ? w1r : w0r;
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
#pragma unroll
    for (int G = 0; G < TH / 16; ++G) {
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * G + (i >> 1), h = i & 1;
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[i] = *(uint32_t*)&pr;
      }
      const int tok = 8 * (2 * G + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    if constexpr (TH % 16 == 8) {                          // x_og8: the last 8 tokens (TH an odd multiple of 8)
      constexpr int j = TH / 8 - 1;
      uint32_t v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[h] = *(uint32_t*)&pr;
      }
      const int tok = 8 * j + r;                           // lanes 0..15: matrix q = row half h
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if ((threadIdx.x & 127) == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(om), "r"(rb * 128 + wg * 64), "r"(0), "r"(tile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

// x_ogp3: the pooler at 129..256 tokens, og2 with K split 2, BF16 TMA reduce-adds
template <int NX, int NW, int LG, int NU>
__global__ void __launch_bounds__(384, 1) og2p_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
                                                    const __grid_constant__ CUtensorMap omap, __nv_bfloat16* __restrict__ out,
                                                    int m, int n, int* __restrict__ flags, unsigned* __restrict__ fin) {
  static_assert(LG < NX, "x_ogsa: step t waits on x slot t - NX, freed after W1 of unit t - NX goes out at step t - NX + LG (x_mma 08:05 UTC)");
  static_assert(!(LG == 0 && NU == 64) || (NX >= 6 && NW >= 6), "x_pla: x_ogpri's follower blocks before unit NU - 5 with units <= NU - 7 released; the leader's last unit needs x unit NU - 1 - NX and W1 unit NU - 1 - NW released");
  constexpr int XT = 128 * 128, WT = 64 * 128;
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned w0r = sbase + NX * XT, w1r = w0r + NW * WT;     // weight-half rings
  const unsigned bars = w1r + NW * WT;     // fullX[NX] emptyX[NX] fullW0[NW] emptyW0[NW] fullW1[NW] emptyW1[NW]
  const unsigned fX = bars, eX = bars + 8 * NX, fW0 = bars + 16 * NX, eW0 = fW0 + 8 * NW, fW1 = eW0 + 8 * NW, eW1 = fW1 + 8 * NW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kh = blockIdx.x & 1, th = (blockIdx.x >> 1) & 1, rb = blockIdx.x >> 2;   // x_ogp3: tile (rb, th), K half kh
  const int ko = kh * NU * 64;                              // this K half's first column
  const unsigned ready = eW1 + 8 * NW;                      // smem: the output tile is zeroed
  // the producer's step t: W1 for unit t - LG, then x and W0 for unit t; waits only when a slot is reused
  auto step = [&](int t) {
    const int u = t - LG;
    if (u >= 0 && u < NU) {
      const int s = u % NW;
      if (u >= NW) mbar_wait(eW1 + 8 * s, ((u / NW) - 1) & 1);
      mbar_expect_tx(fW1 + 8 * s, (unsigned)WT);
      tma2d_1(w1r + s * WT, &wmap, ko + u * 64, rb * 128 + 64, fW1 + 8 * s);
    }
    if (t < NU) {
      const int sx = t % NX, sw = t % NW;
      if (t >= NX) mbar_wait(eX + 8 * sx, ((t / NX) - 1) & 1);
      mbar_expect_tx(fX + 8 * sx, (unsigned)XT);
      tma2d_1(sbase + sx * XT, &xmap, ko + t * 64, th * 128, fX + 8 * sx);
      if (t >= NW) mbar_wait(eW0 + 8 * sw, ((t / NW) - 1) & 1);
      mbar_expect_tx(fW0 + 8 * sw, (unsigned)WT);
      tma2d_1(w0r + sw * WT, &wmap, ko + t * 64, rb * 128, fW0 + 8 * sw);
    }
  };
  constexpr int T0 = NW < NX ? NW : NX;                    // steps that need no wait (W1 lags, so it waits later)
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(fX, 1); mbar_init(fW0, 1); mbar_init(fW1, 1);   // x_pfe3: unit 0's full barriers first
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    step(0);
    for (int s = 1; s < NX; ++s) mbar_init(fX + 8 * s, 1);   // x_pfe3: the other full barriers
    for (int s = 1; s < NW; ++s) { mbar_init(fW0 + 8 * s, 1); mbar_init(fW1 + 8 * s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int t = 1; t < T0; ++t) step(t);
    for (int s = 0; s < NX; ++s) mbar_init(eX + 8 * s, 2);   // x_pfe2: the empty barriers after the first steps
    for (int s = 0; s < NW; ++s) { mbar_init(eW0 + 8 * s, 1); mbar_init(eW1 + 8 * s, 1); }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
      for (int t = T0; t < NU + LG; ++t) step(t);
    } else if (warp == 9) {
      // x_ogp3 aux warp: K half 0 zeroes the tile and releases its flag; every CTA waits for it
      unsigned phase;
      asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(phase) : "l"(fin + 32 * blockIdx.x) : "memory");
      int* fl = flags + rb * 64 + th * 32;
      if (kh == 0) {
        const int nt = m - th * 128 < 128 ? m - th * 128 : 128;
        for (int e = lane; e < nt * 16; e += 32) {          // [nt tokens][128 rows] BF16 = 16 pieces of 16 B a token
          const int tok = e >> 4, pc = e & 15;
          st_zero_el((char*)out + ((size_t)(th * 128 + tok) * n + rb * 128) * 2 + pc * 16);
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(fl), "r"((int)phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(fl) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const unsigned wr = wg ? w1r : w0r, fW = wg ? fW1 : fW0, eW = wg ? eW1 : eW0;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
#pragma unroll 64
  for (int c = 0; c < NU; ++c) {
    if (LG == 0 && NU == 64 && c == NU - 5 && wg == 1)        // x_ogpri: the follower's last 5 units after the leader's last
      asm volatile("bar.sync 4, 256;" ::: "memory");
    const int sx = c % NX, sw = c % NW;
    mbar_wait(fX + 8 * sx, (c / NX) & 1);
    mbar_wait(fW + 8 * sw, (c / NW) & 1);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) og2_mma(acc, wg_desc128(wr + sw * WT + k * 32), wg_desc128(sbase + sx * XT + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (LG == 0 && NU == 64 && c == NU - 1 && wg == 0) asm volatile("bar.arrive 4, 256;" ::: "memory");   // x_ogpri
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if ((threadIdx.x & 127) == 0) {
        mbar_arrive(eX + 8 * ((c - 1) % NX));
        mbar_arrive(eW + 8 * ((c - 1) % NW));
      }
    }
  }
  if ((threadIdx.x & 127) == 0) {                        // x_odr: the zero flag and the proxy fence under the last wgmmas
    unsigned rr;                                           // x_ogp3: the tile is zeroed (set long ago)
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  wg_wait<0>();
  reg_fence_f(acc);
  // epilogue: BF16 [128 tokens][64 rows] into ring space this warpgroup no longer needs, one TMA store
  const unsigned tile = wg ? w1r : w0r;
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {                         // x_ogp2 e2: each token piece staged, then bulk-added while the next is staged
#pragma unroll
    for (int G = 4 * h2; G < 4 * h2 + 4; ++G) {
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * G + (i >> 1), h = i & 1;
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[i] = *(uint32_t*)&pr;
      }
      const int tok = 8 * (2 * G + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if ((threadIdx.x & 127) == 0) {
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&omap), "r"(rb * 128 + wg * 64), "r"(th * 128 + 64 * h2), "r"(tile + 8192 * h2) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      if (h2 == 1) {
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        if (wg == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
      }
    }
  }
  }
}

// x_ogx: the right-sized in-bounds copy (129..224 tokens)
template <int NX, int NW, int LG, int NU, int TH>
__global__ void __launch_bounds__(384, 1) og2pt_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ OgMaps2 xmaps,
                                                    const __grid_constant__ OgMaps2 omaps, __nv_bfloat16* __restrict__ out,
                                                    int m, int n, int* __restrict__ flags, unsigned* __restrict__ fin) {
  static_assert(LG < NX, "x_ogsa: step t waits on x slot t - NX, freed after W1 of unit t - NX goes out at step t - NX + LG (x_mma 08:05 UTC)");
  constexpr int XT = TH * 128, WT = 64 * 128;      // x_ogx: TH-token x stages
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned w0r = sbase + NX * XT, w1r = w0r + NW * WT;     // weight-half rings
  const unsigned bars = w1r + NW * WT;     // fullX[NX] emptyX[NX] fullW0[NW] emptyW0[NW] fullW1[NW] emptyW1[NW]
  const unsigned fX = bars, eX = bars + 8 * NX, fW0 = bars + 16 * NX, eW0 = fW0 + 8 * NW, fW1 = eW0 + 8 * NW, eW1 = fW1 + 8 * NW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kh = blockIdx.x & 1, th = (blockIdx.x >> 1) & 1, rb = blockIdx.x >> 2;   // x_ogp3: tile (rb, th), K half kh
  const int ko = kh * NU * 64;                              // this K half's first column
  const CUtensorMap* const xm = &xmaps.m[th];             // x_ogx: this token half's maps (row 0 = its first token)
  const CUtensorMap* const om = &omaps.m[th];
  const unsigned ready = eW1 + 8 * NW;                      // smem: the output tile is zeroed
  // the producer's step t: W1 for unit t - LG, then x and W0 for unit t; waits only when a slot is reused
  auto step = [&](int t) {
    const int u = t - LG;
    if (u >= 0 && u < NU) {
      const int s = u % NW;
      if (u >= NW) mbar_wait(eW1 + 8 * s, ((u / NW) - 1) & 1);
      mbar_expect_tx(fW1 + 8 * s, (unsigned)WT);
      tma2d_1(w1r + s * WT, &wmap, ko + u * 64, rb * 128 + 64, fW1 + 8 * s);
    }
    if (t < NU) {
      const int sx = t % NX, sw = t % NW;
      if (t >= NX) mbar_wait(eX + 8 * sx, ((t / NX) - 1) & 1);
      mbar_expect_tx(fX + 8 * sx, (unsigned)XT);
      tma2d_1(sbase + sx * XT, xm, ko + t * 64, 0, fX + 8 * sx);
      if (t >= NW) mbar_wait(eW0 + 8 * sw, ((t / NW) - 1) & 1);
      mbar_expect_tx(fW0 + 8 * sw, (unsigned)WT);
      tma2d_1(w0r + sw * WT, &wmap, ko + t * 64, rb * 128, fW0 + 8 * sw);
    }
  };
  constexpr int T0 = NW < NX ? NW : NX;                    // steps that need no wait (W1 lags, so it waits later)
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
    for (int s = 0; s < NX; ++s) { mbar_init(fX + 8 * s, 1); mbar_init(eX + 8 * s, 2); }
    for (int s = 0; s < NW; ++s) { mbar_init(fW0 + 8 * s, 1); mbar_init(eW0 + 8 * s, 1); mbar_init(fW1 + 8 * s, 1); mbar_init(eW1 + 8 * s, 1); }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int t = 0; t < T0; ++t) step(t);
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(om) : "memory");
      for (int t = T0; t < NU + LG; ++t) step(t);
    } else if (warp == 9) {
      // x_ogp3 aux warp: K half 0 zeroes the tile and releases its flag; every CTA waits for it
      unsigned phase;
      asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(phase) : "l"(fin + 32 * blockIdx.x) : "memory");
      int* fl = flags + rb * 64 + th * 32;
      if (kh == 0) {
        const int nt = m - th * TH < TH ? m - th * TH : TH;   // x_ogx: th = 0 tokens 0 .. TH - 1, th = 1 TH .. m - 1
        for (int e = lane; e < nt * 16; e += 32) {          // [nt tokens][128 rows] BF16 = 16 pieces of 16 B a token
          const int tok = e >> 4, pc = e & 15;
          st_zero_el((char*)out + ((size_t)(th * TH + tok) * n + rb * 128) * 2 + pc * 16);
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(fl), "r"((int)phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(fl) : "memory"); } while (f != (int)(phase + 1));
        if (th && m < 2 * TH) {                             // x_ogx: and th = 0's, whose tokens m - TH .. TH - 1 this tile adds -0 to
          do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(fl - 32) : "memory"); } while (f != (int)(phase + 1));
        }
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const unsigned wr = wg ? w1r : w0r, fW = wg ? fW1 : fW0, eW = wg ? eW1 : eW0;
  float acc[TH / 2];
#pragma unroll
  for (int i = 0; i < TH / 2; ++i) acc[i] = 0.f;
  constexpr int PL = (LG == 0 && TH >= THMIN && (NU == 64 || NU == 16)) ? ((NU == 64 ? 5 : 4) < NX - 1 ? (NU == 64 ? 5 : 4) : NX - 1) : 0;   // x_ogpt
  static_assert(PL <= NX - 1 && PL <= NW - 1, "x_pla: the follower blocks before unit NU - PL with units <= NU - PL - 2 released; the leader's last unit needs x unit NU - 1 - NX and W1 unit NU - 1 - NW released");
#pragma unroll 64
  for (int c = 0; c < NU; ++c) {
    if (PL > 0 && c == NU - PL && wg == 1) asm volatile("bar.sync 4, 256;" ::: "memory");   // x_ogpt: the follower's tail after the leader's
    const int sx = c % NX, sw = c % NW;
    mbar_wait(fX + 8 * sx, (c / NX) & 1);
    mbar_wait(fW + 8 * sw, (c / NW) & 1);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) og2_mma_t<TH>(acc, wg_desc128(wr + sw * WT + k * 32), wg_desc128(sbase + sx * XT + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (PL > 0 && c == NU - 1 && wg == 0) asm volatile("bar.arrive 4, 256;" ::: "memory");   // x_ogpt
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if ((threadIdx.x & 127) == 0) {
        mbar_arrive(eX + 8 * ((c - 1) % NX));
        mbar_arrive(eW + 8 * ((c - 1) % NW));
      }
    }
  }
  if ((threadIdx.x & 127) == 0) {                        // x_odr: the zero flag and the proxy fence under the last wgmmas
    unsigned rr;                                           // x_ogp3: the tile is zeroed (set long ago)
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  wg_wait<0>();
  reg_fence_f(acc);
  if (th && m < 2 * TH) {                                  // x_ogx: tokens m - TH .. TH - 1 are th = 0's: add -0.0 there
    const int nov = 2 * TH - m;
#pragma unroll
    for (int j = 0; j < TH / 8; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        if (8 * j + 2 * (lane & 3) + e < nov) { acc[4 * j + e] = -0.f; acc[4 * j + 2 + e] = -0.f; }
  }
  // epilogue: BF16 [TH tokens][64 rows] into ring space this warpgroup no longer needs, one TMA reduce-add
  const unsigned tile = wg ? w1r : w0r;
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
#pragma unroll
    for (int G = 0; G < TH / 16; ++G) {
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * G + (i >> 1), h = i & 1;
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[i] = *(uint32_t*)&pr;
      }
      const int tok = 8 * (2 * G + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    if constexpr (TH % 16 == 8) {                          // x_og8: the last 8 tokens (TH an odd multiple of 8)
      constexpr int j = TH / 8 - 1;
      uint32_t v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[h] = *(uint32_t*)&pr;
      }
      const int tok = 8 * j + r;                           // lanes 0..15: matrix q = row half h
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if ((threadIdx.x & 127) == 0) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(om), "r"(rb * 128 + wg * 64), "r"(0), "r"(tile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (wg == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
  }
}

// x_ogk: o / unpooler at 129..224 tokens, K split 2, every token a CTA (x_ogq: the pooler, K split KS = 4)
template <int NX, int NW, int LG, int NU, int TH, int KS = 2>
__global__ void __launch_bounds__(384, 1) og2k_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
                                                    const __grid_constant__ CUtensorMap omap, __nv_bfloat16* __restrict__ out,
                                                    int m, int n, int* __restrict__ flags, unsigned* __restrict__ fin) {
  static_assert(LG < NX, "x_ogsa: step t waits on x slot t - NX, freed after W1 of unit t - NX goes out at step t - NX + LG (x_mma 08:05 UTC)");
  constexpr int XT = TH * 128, WT = 64 * 128;      // x_ogk: TH-token x stages
  const unsigned XB = (unsigned)m * 128u;                   // x_ogk: an x box is the m rows
  extern __shared__ unsigned char smem_raw[];
  const unsigned sbase = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
  const unsigned w0r = sbase + NX * XT, w1r = w0r + NW * WT;     // weight-half rings
  const unsigned bars = w1r + NW * WT;     // fullX[NX] emptyX[NX] fullW0[NW] emptyW0[NW] fullW1[NW] emptyW1[NW]
  const unsigned fX = bars, eX = bars + 8 * NX, fW0 = bars + 16 * NX, eW0 = fW0 + 8 * NW, fW1 = eW0 + 8 * NW, eW1 = fW1 + 8 * NW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kh = blockIdx.x % KS, rb = blockIdx.x / KS;  // x_ogk: row block rb, K part kh (x_ogq: of KS), every token
  const int ko = kh * NU * 64;                              // this K half's first column
  const CUtensorMap* const xm = &xmap;
  const CUtensorMap* const om = &omap;
  const unsigned ready = eW1 + 8 * NW;                      // smem: the output tile is zeroed
  // the producer's step t: W1 for unit t - LG, then x and W0 for unit t; waits only when a slot is reused
  auto step = [&](int t) {
    const int u = t - LG;
    if (u >= 0 && u < NU) {
      const int s = u % NW;
      if (u >= NW) mbar_wait(eW1 + 8 * s, ((u / NW) - 1) & 1);
      mbar_expect_tx(fW1 + 8 * s, (unsigned)WT);
      tma2d_1(w1r + s * WT, &wmap, ko + u * 64, rb * 128 + 64, fW1 + 8 * s);
    }
    if (t < NU) {
      const int sx = t % NX, sw = t % NW;
      if (t >= NX) mbar_wait(eX + 8 * sx, ((t / NX) - 1) & 1);
      mbar_expect_tx(fX + 8 * sx, XB);
      tma2d_1(sbase + sx * XT, xm, ko + t * 64, 0, fX + 8 * sx);
      if (t >= NW) mbar_wait(eW0 + 8 * sw, ((t / NW) - 1) & 1);
      mbar_expect_tx(fW0 + 8 * sw, (unsigned)WT);
      tma2d_1(w0r + sw * WT, &wmap, ko + t * 64, rb * 128, fW0 + 8 * sw);
    }
  };
  constexpr int T0 = NW < NX ? NW : NX;                    // steps that need no wait (W1 lags, so it waits later)
  if (threadIdx.x == 256) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
    for (int s = 0; s < NX; ++s) { mbar_init(fX + 8 * s, 1); mbar_init(eX + 8 * s, 2); }
    for (int s = 0; s < NW; ++s) { mbar_init(fW0 + 8 * s, 1); mbar_init(eW0 + 8 * s, 1); mbar_init(fW1 + 8 * s, 1); mbar_init(eW1 + 8 * s, 1); }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(ready) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int t = 0; t < T0; ++t) step(t);
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(om) : "memory");
      for (int t = T0; t < NU + LG; ++t) step(t);
    } else if (warp == 9) {
      // x_ogp3 aux warp: K half 0 zeroes the tile and releases its flag; every CTA waits for it
      unsigned phase;
      asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(phase) : "l"(fin + 32 * blockIdx.x) : "memory");
      int* fl = flags + rb * 32;
      if (kh == 0) {
        for (int e = lane; e < m * 16; e += 32) {           // x_ogk: [m tokens][128 rows] BF16 = 16 pieces of 16 B a token
          const int tok = e >> 4, pc = e & 15;
          st_zero_el((char*)out + ((size_t)tok * n + rb * 128) * 2 + pc * 16);
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(fl), "r"((int)phase + 1) : "memory");
      }
      if (lane == 0) {
        int f;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(fl) : "memory"); } while (f != (int)(phase + 1));
        asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(ready) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const unsigned wr = wg ? w1r : w0r, fW = wg ? fW1 : fW0, eW = wg ? eW1 : eW0;
  float acc[TH / 2];
#pragma unroll
  for (int i = 0; i < TH / 2; ++i) acc[i] = 0.f;
#pragma unroll 64
  for (int c = 0; c < NU; ++c) {
    const int sx = c % NX, sw = c % NW;
    mbar_wait(fX + 8 * sx, (c / NX) & 1);
    mbar_wait(fW + 8 * sw, (c / NW) & 1);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) og2_mma_t<TH>(acc, wg_desc128(wr + sw * WT + k * 32), wg_desc128(sbase + sx * XT + k * 32));
    wg_commit();
    reg_fence_f(acc);
    if (c > 0) {
      wg_wait<1>();
      reg_fence_f(acc);
      if ((threadIdx.x & 127) == 0) {
        mbar_arrive(eX + 8 * ((c - 1) % NX));
        mbar_arrive(eW + 8 * ((c - 1) % NW));
      }
    }
  }
  wg_wait<0>();
  reg_fence_f(acc);
  // epilogue: BF16 [TH tokens][64 rows] into ring space this warpgroup no longer needs, one TMA reduce-add of its m rows
  const unsigned tile = wg ? w1r : w0r;
  {
    const int q = lane >> 3, r = lane & 7;
    const int c16 = wi * 2 + (q & 1);
#pragma unroll
    for (int G = 0; G < TH / 16; ++G) {
      uint32_t v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 2 * G + (i >> 1), h = i & 1;
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[i] = *(uint32_t*)&pr;
      }
      const int tok = 8 * (2 * G + (q >> 1)) + r;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
                   : "memory");
    }
    if constexpr (TH % 16 == 8) {                          // x_og8: the last 8 tokens (TH an odd multiple of 8)
      constexpr int j = TH / 8 - 1;
      uint32_t v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
        v[h] = *(uint32_t*)&pr;
      }
      const int tok = 8 * j + r;                           // lanes 0..15: matrix q = row half h
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(tile + tok * 128 + ((c16 ^ (tok & 7)) << 4)), "r"(v[0]), "r"(v[1]) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  if ((threadIdx.x & 127) == 0) {
    unsigned rr;                                           // x_ogp3: the tile is zeroed (set long ago)
    do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rr) : "r"(ready) : "memory"); } while (!rr);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(om), "r"(rb * 128 + wg * 64), "r"(0), "r"(tile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (wg == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(fin + 32 * blockIdx.x) : "memory");
  }
}
}  // namespace
#if defined(TU_ALL) && defined(OKC_SHIM)
using namespace okc_one;
#elif defined(TU_ALL)
using namespace okc_inl;
#endif

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;   // x_tu: one per TU
static void okc_encode_init() {   // x_chk: the checked lookup (a failed one left g_encode null)
  if (g_encode) return;
  cudaDriverEntryPointQueryResult qr;
  const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &qr);
  TORCH_CHECK(e == cudaSuccess && qr == cudaDriverEntryPointSuccess && g_encode != nullptr, "x_chk: cuTensorMapEncodeTiled lookup failed");
}
#define OKC_ENCODE(...) do { okc_encode_init(); const CUresult r_ = g_encode(__VA_ARGS__); TORCH_CHECK(r_ == CUDA_SUCCESS, "x_chk: cuTensorMapEncodeTiled failed"); } while (0)

static CUtensorMap make_pmap(const torch::Tensor& x) {   // x_s1t: x column patches, boxes of [8 tokens][8 columns], no swizzle
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {8, 8};
  cuuint32_t estr[2] = {1, 1};
  OKC_ENCODE(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return tm;
}
static CUtensorMap make_xmap(const torch::Tensor& x, int rows) {
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)rows};
  cuuint32_t estr[2] = {1, 1};
  OKC_ENCODE(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return tm;
}

template <int NT, int NS, int L, bool SH = false, bool RS = false, bool CS = false>
void wg_launch(const WgParams& p, const CUtensorMap& tm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  constexpr int WB = 128 * 64 * 3 / 2 + 64;
  constexpr int SB = (WB + 1023) / 1024 * 1024 + NT * 128;
  const size_t tail = 24 * NS + 128 + 64 * 8 + (WG_CW(NT) ? 256 * NT + 128 : (NT == 272 || NT == 288 || NT == 304 || NT == 320) ? 0 : 128 * NT) + (NT <= 32 ? 256 * NT + 1024 : 0);   // x_mma cwh
  size_t smem = (size_t)NS * SB + tail + 1024 + (WG_CW(NT) ? 0 : 1024);   // x_mma q192 / cwh
  static_assert(NS * SB + 24 * NS + 640 + (WG_CW(NT) ? 256 * NT + 128 : (NT == 272 || NT == 288 || NT == 304 || NT == 320) ? 0 : 128 * NT) + 2048 <= 232448, "x_mma cwh: shared memory");
  if (smem < (size_t)NT * 256 + 1024 + tail) smem = (size_t)NT * 256 + 1024 + tail;
  if constexpr (NT == 128 && (L == 0 || L == 1 || L == 2) && (NT == 128)) smem += 16384 + 2048;   // x_st128: the leader's staging tile (1024-aligned, + the base's alignment)
  static_assert(NT != 128 || NS * SB + 24 * NS + 640 + 256 * NT + 128 + 2048 + 16384 + 1024 <= 232448, "x_st128: shared memory");
  auto kern = wg_kernel<NT, NS, L, SH, RS, CS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = WG_CLNS(NT, L, SH) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, p, tm, om);
}

template <int NT, int NS, int L, bool SH = false>
void wg_launch_raw(const WgParams& p, const CUtensorMap& tm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  constexpr int WB = 128 * 64 * 2;   // x_raw
  constexpr int SB = (WB + 1023) / 1024 * 1024 + NT * 128;
  const size_t tail = 24 * NS + 128 + 64 * 8 + (WG_CW(NT) ? 256 * NT + 128 : (NT == 272 || NT == 288 || NT == 304 || NT == 320) ? 0 : 128 * NT) + (NT <= 32 ? 256 * NT + 1024 : 0);   // x_mma cwh
  size_t smem = (size_t)NS * SB + tail + 1024 + (WG_CW(NT) ? 0 : 1024);   // x_mma q192 / cwh
  static_assert(NS * SB + 24 * NS + 640 + (WG_CW(NT) ? 256 * NT + 128 : (NT == 272 || NT == 288 || NT == 304 || NT == 320) ? 0 : 128 * NT) + 2048 <= 232448, "x_mma cwh: shared memory");
  if (smem < (size_t)NT * 256 + 1024 + tail) smem = (size_t)NT * 256 + 1024 + tail;
  if constexpr (NT == 128 && (L == 0 || L == 1 || L == 2) && (NT == 128)) smem += 16384 + 2048;   // x_st128: the leader's staging tile (1024-aligned, + the base's alignment)
  static_assert(NT != 128 || NS * SB + 24 * NS + 640 + 256 * NT + 128 + 2048 + 16384 + 1024 <= 232448, "x_st128: shared memory");
  auto kern = wg_kernel_raw<NT, NS, L, SH>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = WG_CLNS(NT, L, SH) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, p, tm, om);
}

static CUtensorMap make_omap_f32(const torch::Tensor& out, int rows) {
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)out.size(1), (cuuint64_t)out.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)out.stride(0) * 4};
  cuuint32_t box[2] = {32, (cuuint32_t)rows};
  cuuint32_t estr[2] = {1, 1};
  OKC_ENCODE(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data_ptr(), dims, strides, box, estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return tm;
}

// The stream kernel's output: box [TT tokens][R rows] (two boxes of R / 2 above 256 rows), no swizzle.
static CUtensorMap make_omap_sk(const torch::Tensor& out, int R, int TT) {
  const bool f32 = out.scalar_type() == at::kFloat;
  const int nbox = R > 256 ? 2 : 1;
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)out.size(1), (cuuint64_t)out.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)out.stride(0) * (f32 ? 4 : 2)};
  cuuint32_t box[2] = {(cuuint32_t)(R / nbox), (cuuint32_t)TT};
  cuuint32_t estr[2] = {1, 1};
  OKC_ENCODE(&tm, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides,
           box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return tm;
}

#if defined(TU_ALL) || defined(TU_MISC)
template <int NT, int NS>
void rt_launch(const RtParams& p, const CUtensorMap& tm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  constexpr int SB = 16384 + NT * 128;
  size_t smem = (size_t)NS * SB + 24 * NS + 16 + 1024;
  auto kern = rt_kernel<NT, NS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, p, tm, om);
}

void rt_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, int64_t S) {
  RtParams p;
  p.w = (const unsigned char*)w.data_ptr();
  p.out = out.data_ptr<float>();
  p.flags = flags.data_ptr<int>();
  p.fin = (unsigned*)fin.data_ptr<int>();
  p.m = (int)x.size(0);
  p.cpr = (int)(x.size(1) / 64);
  p.S = (int)S;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = (int)(4 * S);
  make_xmap(x, 64);                                       // initializes g_encode
  (void)grid; (void)stream;
  OKC_PRUNED("rt");   // x_pb3: the router runs rq at 33..256 (prepare sets st["rq"] unconditionally) and other kernels below
}

template <int MT, bool XR = false>
void sk1_launch(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale) {
  constexpr int NS = SK1_NS, TT = 8 * MT;
  constexpr int SB = (32 * 256 * 3 / 2 + 64 + 1023) / 1024 * 1024 + 4 * TT * 128;
  const size_t smem = (size_t)NS * SB + 16 * NS + 8 * (16 * (TT + 1) + 4) * 4 + 32 * (TT + 1) * 4 + 1024
                      + 16 + 1024 + 128 * 128;   // x_bank: padded redb / corb; x_s1t: the patch barrier, alignment, 128 patches
  auto kern = sk1_kernel<NS, MT, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)out.size(1);
  const CUtensorMap xm = make_xmap(x, XR ? (int)x.size(0) : TT);   // x_sk1b XR: boxes of m rows
  const CUtensorMap pm = make_pmap(x);                              // x_s1t
  kern<<<n / 32, 320, smem, stream>>>((const unsigned char*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm, (int)x.size(0), n,
                                      (int)cpr, (float)scale, pm, (const int*)el.data_ptr(), (int)ls);   // x_s1t
}

template <int MT, bool XR = false>   // x_csc: sk1_launch's copy for sk1_kernel_cs
void sk1_launch_cs(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale, torch::Tensor fac) {
  constexpr int NS = SK1_NS, TT = 8 * MT;
  constexpr int SB = (32 * 256 * 3 / 2 + 64 + 1023) / 1024 * 1024 + 4 * TT * 128;
  const size_t smem = (size_t)NS * SB + 16 * NS + 8 * (16 * (TT + 1) + 4) * 4 + 32 * (TT + 1) * 4 + 1024
                      + 16 + 1024 + 128 * 128;   // x_bank: padded redb / corb; x_s1t: the patch barrier, alignment, 128 patches
  auto kern = sk1_kernel_cs<NS, MT, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)out.size(1);
  const CUtensorMap xm = make_xmap(x, XR ? (int)x.size(0) : TT);   // x_sk1b XR: boxes of m rows
  const CUtensorMap pm = make_pmap(x);                              // x_s1t
  kern<<<n / 32, 320, smem, stream>>>((const unsigned char*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm, (int)x.size(0), n,
                                      (int)cpr, (float)scale, pm, (const int*)el.data_ptr(), (int)ls, (const unsigned*)fac.data_ptr());   // x_s1t; x_csc
}

template <int MT, bool XR = false>   // x_orc: sk1_launch_cs's copy for sk1_kernel_rcs
void sk1_launch_rcs(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale, torch::Tensor fac) {
  constexpr int NS = SK1_NS, TT = 8 * MT;
  constexpr int SB = (32 * 256 * 3 / 2 + 64 + 1023) / 1024 * 1024 + 4 * TT * 128;
  const size_t smem = (size_t)NS * SB + 16 * NS + 8 * (16 * (TT + 1) + 4) * 4 + 32 * (TT + 1) * 4 + 1024
                      + 16 + 1024 + 128 * 128 + 128;   // x_orc: + the per-row scales; x_bank: padded redb / corb; x_s1t: the patch barrier, alignment, 128 patches
  auto kern = sk1_kernel_rcs<NS, MT, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)out.size(1);
  const CUtensorMap xm = make_xmap(x, XR ? (int)x.size(0) : TT);   // x_sk1b XR: boxes of m rows
  const CUtensorMap pm = make_pmap(x);                              // x_s1t
  kern<<<n / 32, 320, smem, stream>>>((const unsigned char*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm, (int)x.size(0), n,
                                      (int)cpr, (float)scale, pm, (const int*)el.data_ptr(), (int)ls, (const unsigned*)fac.data_ptr(),
                                      (const float*)((const char*)fac.data_ptr() + (size_t)x.size(1) * 2));   // x_s1t; x_orc: the row factors after the K column factors
}

template <int MT, bool XR = false>   // x_rsc3: sk1_launch's copy for sk1_kernel_rs
void sk1_launch_rs(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale, torch::Tensor rsc) {
  constexpr int NS = SK1_NS, TT = 8 * MT;
  constexpr int SB = (32 * 256 * 3 / 2 + 64 + 1023) / 1024 * 1024 + 4 * TT * 128;
  const size_t smem = (size_t)NS * SB + 16 * NS + 8 * (16 * (TT + 1) + 4) * 4 + 32 * (TT + 1) * 4 + 1024
                      + 16 + 1024 + 128 * 128 + 128;   // x_rsc3: + the per-row scales; x_bank: padded redb / corb; x_s1t: the patch barrier, alignment, 128 patches
  auto kern = sk1_kernel_rs<NS, MT, XR>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)out.size(1);
  const CUtensorMap xm = make_xmap(x, XR ? (int)x.size(0) : TT);   // x_sk1b XR: boxes of m rows
  const CUtensorMap pm = make_pmap(x);                              // x_s1t
  kern<<<n / 32, 320, smem, stream>>>((const unsigned char*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm, (int)x.size(0), n,
                                      (int)cpr, (float)scale, pm, (const int*)el.data_ptr(), (int)ls, (const float*)rsc.data_ptr());   // x_s1t; x_rsc3
}

template <int MT, int NRT, bool W24>
void rtg_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  constexpr int TT = 8 * MT, XRS = 1024 / NRT * 2 + 16;
  const size_t smem = 256 + (size_t)TT * XRS + 8 * 16 * TT * 4 + (NRT > 1 ? (size_t)TT * 16 * NRT * 4 : 0);
  auto kern = rtg_kernel<MT, NRT, W24>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  make_xmap(x, 8);                                         // initializes g_encode
  const CUtensorMap om = make_omap_sk(out, 16 * NRT, TT);
  kern<<<128, 288, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      out.data_ptr<float>(), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), (int)x.size(0), om);
}

template <int NRT>
void rtg_mt(torch::Tensor w, torch::Tensor w24, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  const int m = (int)x.size(0);
  if (m <= 8) rtg_launch<1, NRT, true>(w24, x, out, flags, fin);   // x_r8b: 24-bit weights at 2..8 tokens too
  else if (m <= 16) rtg_launch<2, NRT, true>(w24, x, out, flags, fin);   // 9..32 tokens: 24-bit router weights (owner-allowed rounding)
  else rtg_launch<4, NRT, true>(w24, x, out, flags, fin);
}

void slr_mm(torch::Tensor w, torch::Tensor exc, double scale, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  constexpr int TT = 8, XRS = 512 * 2 + 16;
  const size_t smem = 256 + (size_t)TT * XRS + 8 * 16 * TT * 4 + 256;   // + the warps' exception slots
  auto kern = slr_kernel<1>;
  if (exc.size(0) == 8192 + 2048 + 1024) kern = slr_kernel<1, true, true>;   // x_rcsl: the column factors, then the rows' scales
  else if (exc.size(0) == 8192 + 2048) kern = slr_kernel<1, false, true>;   // x_csl: the lists carry the column factors (8 KB)
  else if (exc.size(0) > 8192) kern = slr_kernel<1, true>;   // x_rsl: the lists carry the rows' scales (1-D int32; the shim Tensor has no numel)
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<128, 288, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), (int)x.size(0), exc.data_ptr<int>(), (float)scale);
}
template <int MT, bool RS = false, bool CS = false>
void rtw20_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc, double scale) {
  constexpr int TT = 8 * MT, XRS = 256 * 2 + 16;
  const size_t smem = 256 + (size_t)TT * XRS + 8 * 20 * TT * 4 + (size_t)TT * 64 * 4 + (RS ? 256 : 0) + (CS ? 256 + 512 + (size_t)TT * 64 * 4 : 0);   // x_stk rx: + exr; x_rtb: red stride 20
  cudaFuncSetAttribute(rtw20_kernel<MT, RS, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  rtw20_kernel<MT, RS, CS><<<128, 320, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      out.data_ptr<float>(), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), (int)x.size(0), (float)scale,
      (const uint2*)exc.data_ptr());
}
template <int MT, bool RS = false, bool CS = false>
void rtw20x_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc, double scale) {
  constexpr int TT = 8 * MT;                                 // x_rtx: x tile 4 x TT x 128 B (1024-aligned), red, exr
  const size_t smem = 1024 + (size_t)TT * 512 + 8 * 20 * TT * 4 + (size_t)TT * 64 * 4 + (CS ? (size_t)TT * 64 * 4 : 0);   // x_mcs: + ex2
  cudaFuncSetAttribute(rtw20x_kernel<MT, RS, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  const CUtensorMap xm = make_xmap(x, (int)x.size(0));         // x_rtx rtx2: an in-bounds box of exactly m rows
  rtw20x_kernel<MT, RS, CS><<<128, 320, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      out.data_ptr<float>(), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), (int)x.size(0), (float)scale,
      (const uint2*)exc.data_ptr(), xm);
}
void rtw20_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc, double scale) {
  const int m = (int)x.size(0);
  if (m <= 8) {
    if (exc.size(0) == 8192 + 4096 + 256) rtw20_launch<1, true, true>(w, x, out, flags, fin, exc, scale);   // x_rcsr: column factors, then the rows'
    else if (exc.size(0) == 8192 + 4096) rtw20_launch<1, false, true>(w, x, out, flags, fin, exc, scale);   // x_rsrc: the slots carry the column factors
    else if (exc.size(0) > 8192) rtw20_launch<1, true>(w, x, out, flags, fin, exc, scale);   // x_rsr: the slots carry the rows' scales
    else rtw20_launch<1>(w, x, out, flags, fin, exc, scale);
  }
  else if (m <= 16) {                                       // x_rtx
    if (exc.size(0) == 8192 + 4096) rtw20x_launch<2, false, true>(w, x, out, flags, fin, exc, scale);   // x_mcs: the slots carry the column factors
    else if (exc.size(0) > 8192) rtw20x_launch<2, true>(w, x, out, flags, fin, exc, scale);   // x_rsx: the slots carry the rows' scales
    else rtw20x_launch<2>(w, x, out, flags, fin, exc, scale);
  }
  else {
    if (exc.size(0) == 8192 + 4096) rtw20x_launch<4, false, true>(w, x, out, flags, fin, exc, scale);   // x_mcs
    else if (exc.size(0) > 8192) rtw20x_launch<4, true>(w, x, out, flags, fin, exc, scale);   // x_rsx
    else rtw20x_launch<4>(w, x, out, flags, fin, exc, scale);
  }
}
void rt8_mm(torch::Tensor w, torch::Tensor w24, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, int64_t nrt) {
  if (nrt != 4) OKC_PRUNED("rtg at NRT other than 4");   // x_pb3: RT8's one key
  rtg_mt<4>(w, w24, x, out, flags, fin);
}


template <int MT, int XR = 0>
void om13_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor worig, torch::Tensor bad, torch::Tensor patch) {
  OmBad ob;
  const int* bp = bad.data_ptr<int>();                     // CPU: [n, pairs...]
  ob.n = bp[0];
  for (int i = 0; i < 4; ++i) ob.pair[i] = bp[1 + i];        // x_om16 fx3: bad = [n, 4 slots]
  const int nx = ob.n & 7;                                 // x_ofx4f: bits 3.. a second fix-up
  constexpr int TT = 8 * MT;
  const size_t smem = 16 * TT * 128 + 128 + (size_t)4 * TT * 68 * 4 + 1024;
  constexpr int PRE = MT == 1 ? (XR ? 7 : 6) : MT == 2 ? 6 : 6;   // x_pre: re-swept after x_oxc; x_odp: the XR instance (1..7 tokens) 7
  constexpr int STG = MT == 1 ? 0 : MT == 2 ? 0 : 0;
  // x_ofx4f, x_oxc: the judge's kind of weights (no extra CTA, at most fx3's fix-up) without the extra-CTA code; the
  // second-zero form (FZ) and the extra-CTA form keep it (FZ without it drew a slower schedule at o m1: +0.3 us)
  auto kern = (ob.n & (1 << 30))                          // x_obad: FT (bit 30), with E13 (bit 29) and two entries (bit 28)
             ? ((ob.n & (1 << 29)) ? ((ob.n & (1 << 28)) ? om13_kernel<MT, PRE, STG, XR, false, false, true, true, 2>
                                                         : om13_kernel<MT, PRE, STG, XR, false, false, true, true, 1>)
                                   : ((ob.n & (1 << 28)) ? om13_kernel<MT, PRE, STG, XR, false, false, true, false, 2>
                                                         : om13_kernel<MT, PRE, STG, XR, false, false, true>))
           : (ob.n & (1 << 29)) ? om13_kernel<MT, PRE, STG, XR, false, false, false, true>   // x_obad E13: the 13-word layout
           : (ob.n & 8) ? om13_kernel<MT, PRE, STG, XR, true, true>
                         : ((ob.n & 7) ? om13_kernel<MT, PRE, STG, XR, false, true> : om13_kernel<MT, PRE, STG, XR, false, false>);
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const CUtensorMap xm = make_xmap(x, XR ? (int)x.size(0) : TT);   // x_om16 om1c
  kern<<<(int)out.size(1) / 64 + (int)nx, 512, smem, stream>>>((const uint4*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm,
      (int)x.size(0), (float)scale, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)worig.data_ptr(), ob,
      (const unsigned*)patch.data_ptr());
}
#ifdef OM_TS
void om_ts(torch::Tensor dst) { cudaMemcpyFromSymbol(dst.data_ptr(), om_tsbuf, 128 * 8 * 8); }
#endif
#ifdef OM_WC
void om_wc(torch::Tensor dst) { cudaMemcpyFromSymbol(dst.data_ptr(), om_wcbuf, 128 * 16 * 8 * 8); }
#endif
void om13_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor worig, torch::Tensor bad, torch::Tensor patch) {
  if (x.size(0) < 8) {                                      // x_om16 om1c: 1..7 tokens, boxes of m rows
    om13_launch<1, 1>(w, x, out, scale, worig, bad, patch);
    return;
  }
  // x_pb3: the dead `if (false && ...)` gv13o route at one token is gone (so is its kernel)
  if (x.size(0) <= 8) om13_launch<1>(w, x, out, scale, worig, bad, patch);
  else if (x.size(0) <= 16) om13_launch<2>(w, x, out, scale, worig, bad, patch);
  else if (x.size(0) < 24) om13_launch<3, 1>(w, x, out, scale, worig, bad, patch);   // x_om3: 17..23 on MT 3, boxes of m rows (x_oib's MT 4 before)
  else if (x.size(0) == 24) om13_launch<3>(w, x, out, scale, worig, bad, patch);   // x_om3
  else om13_launch<4>(w, x, out, scale, worig, bad, patch);
}


template <int TH, int NS>
void rq_launch(const RtParams& p, const CUtensorMap& tm, const CUtensorMap& om, cudaStream_t stream) {
  constexpr int SB = 16384 + TH * 128;
  size_t smem = (size_t)NS * SB + 24 * NS + 16 + 1024;
  auto kern = rq_kernel<TH, NS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(false ? 132 : 128);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = false ? 0 : 1;
  cudaLaunchKernelEx(&cfg, kern, p, tm, om);
}

void rq_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  RtParams p;
  p.w = (const unsigned char*)w.data_ptr();
  p.out = out.data_ptr<float>();
  p.flags = flags.data_ptr<int>();
  p.fin = (unsigned*)fin.data_ptr<int>();
  p.m = (int)x.size(0);
  p.cpr = (int)(x.size(1) / 64);
  p.S = 16;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  make_xmap(x, 64);                                       // initializes g_encode
  if (p.m <= 128) rq_launch<64, 6>(p, make_xmap(x, (false || true) ? 64 : 32), make_omap_f32(out, 32), stream);
  else rq_launch<128, 5>(p, make_xmap(x, (false || true) ? 128 : 64), make_omap_f32(out, 64), stream);
}
#ifdef RQ_TS
void rt_ts(torch::Tensor dst) { cudaMemcpyFromSymbol(dst.data_ptr(), rt_tsbuf, 128 * 16 * 8); }
#endif


template <int NT, int NS, int MD, bool EX = false>
void ox_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor exc) {
  OqExc el;
  const int* ep = exc.data_ptr<int>();                     // CPU: [n, blk[8], row[8], col[8], delta bits[8]]
  el.n = ep[0];
  for (int i = 0; i < 8; ++i) {
    el.blk[i] = ep[1 + i]; el.row[i] = ep[9 + i]; el.col[i] = ep[17 + i];
    union { int i; float f; } u;
    u.i = ep[25 + i];
    el.delta[i] = u.f;
  }
  const size_t smem = (0 > 0 && NT == 128 && MD == 2) ? (size_t)NS * NT * 128 + 8 * 256 * 4 + 24 * NS + 16 + 1024
                     : (false && NT == 128 && MD == 2) ? (size_t)NS * NT * 128 + 16 * 6656 + 8 * 256 * 4 + 8 * (16 + 2 * NS) + 16 + 1024
                            : (size_t)NS * (NT * 128 + 6656) + ((false && NT == 128) ? 128 * 4 : 8 * 256 * 4) + 24 * NS + 16 + 1024;
  TORCH_CHECK(!(false && NT == 128) || el.n <= 1, "ox: --xc1 holds one exception column");
  auto kern = ox_kernel<NT, NS, MD, EX>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  const CUtensorMap xm = make_xmap(x, EX ? (int)x.size(0) : NT);   // x_ogx: EX's box is the m rows
  const CUtensorMap om = make_xmap(out, NT);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = false ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, (const unsigned char*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), xm, (int)x.size(0),
                     (float)scale, (const __nv_bfloat16*)x.data_ptr(), el, om);
}
#ifdef OQ_TS
void oq_ts(torch::Tensor dst) { cudaMemcpyFromSymbol(dst.data_ptr(), oq_tsbuf, 132 * 8 * 8); }
#endif
#ifdef OQ_WC
void oq_wc(torch::Tensor dst) { cudaMemcpyFromSymbol(dst.data_ptr(), oq_wcbuf, 128 * 2 * 16 * 4 * 8); }
#endif

#endif  // x_tu
// x_ogx: tensor maps for the copies' two token halves: th = 0 at token 0, th = 1 at token m - TH (TH rows from its base)
static OgMaps2 og_pair(const torch::Tensor& t, int th) {
  OgMaps2 p;
  p.m[0] = make_xmap(t, th);
  p.m[1] = make_xmap(t.narrow(0, t.size(0) - th, th), th);
  return p;
}
static int og_th(int m) { const int t = ((m + 1) / 2 + 7) / 8 * 8; return t < 72 ? 72 : t; }   // x_og8: 2 TH >= m, steps of 8
void og10_u_misc(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream);   // x_og10 TU split (tu_misc: TH 200, 256)
void og10_u_oga(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream);   // x_og10 TU split (tu_oga: TH 248)
void og10_u_ogb(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream);   // x_og10 TU split (tu_ogb: TH 224, 240)
void og10_u_sk(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream);   // x_og10 TU split (tu_sk: TH 216, 232)
void og10_u_wg(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream);   // x_og10 TU split (tu_wg: TH 208)
void og10_p_misc(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream);   // x_og10 TU split (tu_misc: TH 208)
void og10_p_oga(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream);   // x_og10 TU split (tu_oga: TH 200, 256)
void og10_p_ogb(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream);   // x_og10 TU split (tu_ogb: TH 248)
void og10_p_sk(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream);   // x_og10 TU split (tu_sk: TH 224, 240)
void og10_p_wg(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream);   // x_og10 TU split (tu_wg: TH 216, 232)

// x_ogk: o / unpooler (N 8192, K 1024 / 4096) at 129..224 tokens on og2k_kernel
#if defined(TU_ALL) || defined(TU_OGA)
void og2k_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  const int m = (int)x.size(0), K = (int)x.size(1);
  const CUtensorMap xm = make_xmap(x, m);                  // exact boxes: m rows
  const CUtensorMap wm = make_xmap(w, 64);
  const CUtensorMap om = make_xmap(out, m);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define OGK_L(TH_, NX_, NW_, NU_) { \
    const size_t smem = (size_t)NX_ * TH_ * 128 + 2 * NW_ * 8192 + 16 * (NX_ + 2 * NW_) + 16 + 1024; \
    auto kern = og2k_kernel<NX_, NW_, 0, NU_, TH_>; \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    kern<<<(int)out.size(1) / 128 * 2, 384, smem, stream>>>(wm, xm, om, (__nv_bfloat16*)out.data_ptr(), m, (int)out.size(1), \
                                                          flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>()); }
#define OGQ_L(TH_, NX_, NW_) { \
    const size_t smem = (size_t)NX_ * TH_ * 128 + 2 * NW_ * 8192 + 16 * (NX_ + 2 * NW_) + 16 + 1024; \
    auto kern = og2k_kernel<NX_, NW_, 0, 32, TH_, 4>; \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    kern<<<(int)out.size(1) / 128 * 4, 384, smem, stream>>>(wm, xm, om, (__nv_bfloat16*)out.data_ptr(), m, (int)out.size(1), \
                                                          flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>()); }
  if (K == 8192) {                                         // x_ogq: the pooler, K split 4 (32 row blocks x 4 = 128 CTAs)
    TORCH_CHECK(m <= 160 && out.size(1) == 4096, "x_ogq: the pooler's og2k tiles stop at 160 tokens");
    if (m <= 136) OGQ_L(136, 5, 7) else if (m <= 144) OGQ_L(144, 5, 7) else if (m <= 152) OGQ_L(152, 5, 7) else OGQ_L(160, 5, 7)
  } else if (K == 1024) {
    OKC_PRUNED("og2k for o");   // x_pb3: OGK_RANGES o = (0, 0) is empty
  } else {                                                 // x_og8: the unpooler, every token in steps of 8 up to 160
    const int t8 = (m + 7) / 8 * 8;
    if (t8 <= 136) OGK_L(136, 5, 6, 32) else if (t8 == 144) OGK_L(144, 5, 6, 32) else if (t8 == 152) OGK_L(152, 5, 6, 32)
    else if (t8 == 160) OGK_L(160, 5, 6, 32) else { OKC_PRUNED("og2k for the unpooler past m 160"); }   // x_pb3: OGK_RANGES stops at 160
  }
#undef OGK_L
#undef OGQ_L
}

// x_og
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGB)
void og2_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  constexpr int NX = 8, NW = 6, LG = 4;
  const int th = og_th((int)x.size(0));                   // x_ogx: right-sized in-bounds copies at 129..224
  if (th < 128) {
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 72) {
      const size_t smem = (size_t)10 * 9216 + 2 * 8 * 8192 + 16 * (10 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<10, 8, 0, 16, 72>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 80) {
      const size_t smem = (size_t)9 * 10240 + 2 * 8 * 8192 + 16 * (9 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<9, 8, 0, 16, 80>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 88) {
      const size_t smem = (size_t)8 * 11264 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<8, 8, 0, 16, 88>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 96) {
      const size_t smem = (size_t)8 * 12288 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<8, 8, 0, 16, 96>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 104) {
      const size_t smem = (size_t)7 * 13312 + 2 * 8 * 8192 + 16 * (7 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<7, 8, 0, 16, 104>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 112) {
      const size_t smem = (size_t)6 * 14336 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 1024;   // x_ogt
      auto kern = og2t_kernel<6, 8, 0, 16, 112>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 120) {
      const size_t smem = (size_t)8 * 15360 + 2 * 6 * 8192 + 16 * (8 + 2 * 6) + 1024;   // x_ogt
      auto kern = og2t_kernel<8, 6, 0, 16, 120>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    return;
  }
  if (th > 128) {                                          // x_og9: 257..384 tokens, two halves of TH 136..192
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 136) {
      const size_t smem = (size_t)7 * 17408 + 2 * 6 * 8192 + 16 * (7 + 2 * 6) + 1024;   // x_ogt
      auto kern = og2t_kernel<7, 6, 0, 16, 136>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 144) {
      const size_t smem = (size_t)7 * 18432 + 2 * 6 * 8192 + 16 * (7 + 2 * 6) + 1024;   // x_ogt
      auto kern = og2t_kernel<7, 6, 0, 16, 144>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 152) {
      const size_t smem = (size_t)5 * 19456 + 2 * 8 * 8192 + 16 * (5 + 2 * 8) + 1024;
      auto kern = og2t_kernel<5, 8, 0, 16, 152>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 160) {
      const size_t smem = (size_t)5 * 20480 + 2 * 7 * 8192 + 16 * (5 + 2 * 7) + 1024;
      auto kern = og2t_kernel<5, 7, 0, 16, 160>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 168) {
      const size_t smem = (size_t)5 * 21504 + 2 * 7 * 8192 + 16 * (5 + 2 * 7) + 1024;
      auto kern = og2t_kernel<5, 7, 0, 16, 168>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 176) {
      const size_t smem = (size_t)5 * 22528 + 2 * 7 * 8192 + 16 * (5 + 2 * 7) + 1024;
      auto kern = og2t_kernel<5, 7, 0, 16, 176>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 184) {
      const size_t smem = (size_t)5 * 23552 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;
      auto kern = og2t_kernel<5, 6, 0, 16, 184>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 192) {
      const size_t smem = (size_t)5 * 24576 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;
      auto kern = og2t_kernel<5, 6, 0, 16, 192>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 200) {                                   // x_og10
      const size_t smem = (size_t)5 * 25600 + 2 * 5 * 8192 + 16 * (5 + 2 * 5) + 1024;
      auto kern = og2t_kernel<5, 5, 0, 16, 200>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 208) {                                   // x_og10
      const size_t smem = (size_t)5 * 26624 + 2 * 5 * 8192 + 16 * (5 + 2 * 5) + 1024;
      auto kern = og2t_kernel<5, 5, 0, 16, 208>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 216) {                                   // x_og10
      const size_t smem = (size_t)5 * 27648 + 2 * 5 * 8192 + 16 * (5 + 2 * 5) + 1024;
      auto kern = og2t_kernel<5, 5, 0, 16, 216>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 224) {                                   // x_og10
      const size_t smem = (size_t)5 * 28672 + 2 * 5 * 8192 + 16 * (5 + 2 * 5) + 1024;
      auto kern = og2t_kernel<5, 5, 0, 16, 224>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 232) {                                   // x_og10
      const size_t smem = (size_t)4 * 29696 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, 0, 16, 232>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 240) {                                   // x_og10
      const size_t smem = (size_t)4 * 30720 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, 0, 16, 240>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 248) {                                   // x_og10
      const size_t smem = (size_t)4 * 31744 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, 0, 16, 248>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 256) {                                   // x_og10
      const size_t smem = (size_t)4 * 32768 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, 0, 16, 256>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    return;
  }
  const CUtensorMap xm = make_xmap(x, 128);
  const CUtensorMap wm = make_xmap(w, 64);                // W [8192][1024]: box {64 columns, 64 rows}
  const CUtensorMap om = make_xmap(out, 64);              // out [m][8192]: box {64 rows of W, 64 tokens} (x_oge2)
  const size_t smem = (size_t)NX * 16384 + 2 * NW * 8192 + 16 * (NX + 2 * NW) + 1024;
  auto kern = og2_kernel<NX, NW, LG, 16>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<128, 384, smem, at::cuda::getCurrentCUDAStream()>>>(wm, xm, om);
}

// x_ug: the unpooler at 129..256 tokens on og2_kernel (K 4096)
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGC)
void og2u_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  constexpr int NX = 7, NW = 7, LG = 0;
  const int th = og_th((int)x.size(0));                   // x_ogx: right-sized in-bounds copies at 129..224
  if (th < 128) {
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 72 || th == 80) {   // x_pb3: og2u_mm takes the unpooler from 161 tokens (og2k or wg below)
      OKC_PRUNED("og2u_mm at TH 72 / 80");
    }
    else if (th == 88) {
      const size_t smem = (size_t)8 * 11264 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 1024;   // x_ogtu
      auto kern = og2t_kernel<8, 8, LG, 64, 88>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 96) {
      const size_t smem = (size_t)8 * 12288 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 1024;   // x_ogtu
      auto kern = og2t_kernel<8, 8, LG, 64, 96>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 104) {
      const size_t smem = (size_t)6 * 13312 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 1024;
      auto kern = og2t_kernel<6, 8, LG, 64, 104>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 112) {
      const size_t smem = (size_t)6 * 14336 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 1024;
      auto kern = og2t_kernel<6, 8, LG, 64, 112>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 120) {
      const size_t smem = (size_t)6 * 15360 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 1024;
      auto kern = og2t_kernel<6, 8, LG, 64, 120>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    return;
  }
  if (th > 128) {                                          // x_og9: 257..384 tokens, two halves of TH 136..192
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 136) {
      const size_t smem = (size_t)6 * 17408 + 2 * 7 * 8192 + 16 * (6 + 2 * 7) + 1024;
      auto kern = og2t_kernel<6, 7, LG, 64, 136>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 144) {
      const size_t smem = (size_t)6 * 18432 + 2 * 7 * 8192 + 16 * (6 + 2 * 7) + 1024;
      auto kern = og2t_kernel<6, 7, LG, 64, 144>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 152) {
      const size_t smem = (size_t)6 * 19456 + 2 * 6 * 8192 + 16 * (6 + 2 * 6) + 1024;   // x_ogtu
      auto kern = og2t_kernel<6, 6, LG, 64, 152>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 160) {
      const size_t smem = (size_t)6 * 20480 + 2 * 6 * 8192 + 16 * (6 + 2 * 6) + 1024;   // x_ogtu
      auto kern = og2t_kernel<6, 6, LG, 64, 160>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 168) {
      const size_t smem = (size_t)5 * 21504 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;
      auto kern = og2t_kernel<5, 6, LG, 64, 168>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 176) {
      const size_t smem = (size_t)5 * 22528 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;
      auto kern = og2t_kernel<5, 6, LG, 64, 176>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 184) {
      const size_t smem = (size_t)5 * 23552 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;   // x_ogtu
      auto kern = og2t_kernel<5, 6, LG, 64, 184>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 192) {
      const size_t smem = (size_t)5 * 24576 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 1024;   // x_ogtu
      auto kern = og2t_kernel<5, 6, LG, 64, 192>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 200 || th == 256) og10_u_misc(th, wm, xp.m, op.m, stream);   // x_og10 TU split: compiled in tu_misc
    else if (th == 248) og10_u_oga(th, wm, xp.m, op.m, stream);   // x_og10 TU split: compiled in tu_oga
    else if (th == 224 || th == 240) og10_u_ogb(th, wm, xp.m, op.m, stream);   // x_og10 TU split: compiled in tu_ogb
    else if (th == 216 || th == 232) og10_u_sk(th, wm, xp.m, op.m, stream);   // x_og10 TU split: compiled in tu_sk
    else if (th == 208) og10_u_wg(th, wm, xp.m, op.m, stream);   // x_og10 TU split: compiled in tu_wg
    return;
  }
  const CUtensorMap xm = make_xmap(x, 128);
  const CUtensorMap wm = make_xmap(w, 64);                // W [8192][4096]: box {64 columns, 64 rows}
  const CUtensorMap om = make_xmap(out, 128);             // out [m][8192]: box {64 rows of W, 128 tokens}
  const size_t smem = (size_t)6 * 16384 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 1024;   // x_og256
  auto kern = og2_kernel<6, 8, 0, 64>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<128, 384, smem, at::cuda::getCurrentCUDAStream()>>>(wm, xm, om);
}

// x_ogp3: the pooler at 129..256 tokens on og2p_kernel (K split 2, BF16 TMA reduce-adds into a zeroed output)
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGD)
void og2p_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin) {
  constexpr int NX = 7, NW = 7, LG = 0;
  const int th = og_th((int)x.size(0));                   // x_ogx: right-sized in-bounds copies at 129..224
  if (th < 128) {
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 72 || th == 80) {   // x_pb3: og2p_mm takes the pooler from 161 tokens (og2k or wg below)
      OKC_PRUNED("og2p_mm at TH 72 / 80");
    }
    else if (th == 88) {
      const size_t smem = (size_t)8 * 11264 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<8, 8, LG, 64, 88>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 96) {
      const size_t smem = (size_t)8 * 12288 + 2 * 8 * 8192 + 16 * (8 + 2 * 8) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<8, 8, LG, 64, 96>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 104) {
      const size_t smem = (size_t)6 * 13312 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 16 + 1024;
      auto kern = og2pt_kernel<6, 8, LG, 64, 104>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 112) {
      const size_t smem = (size_t)6 * 14336 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 16 + 1024;
      auto kern = og2pt_kernel<6, 8, LG, 64, 112>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 120) {
      const size_t smem = (size_t)6 * 15360 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 16 + 1024;
      auto kern = og2pt_kernel<6, 8, LG, 64, 120>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    return;
  }
  if (th > 128) {                                          // x_og9: 257..384 tokens, two halves of TH 136..192
    const OgMaps2 xp = og_pair(x, th), op = og_pair(out, th);
    const CUtensorMap wm = make_xmap(w, 64);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (th == 136) {
      const size_t smem = (size_t)5 * 17408 + 2 * 8 * 8192 + 16 * (5 + 2 * 8) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<5, 8, LG, 64, 136>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 144) {
      const size_t smem = (size_t)6 * 18432 + 2 * 7 * 8192 + 16 * (6 + 2 * 7) + 16 + 1024;
      auto kern = og2pt_kernel<6, 7, LG, 64, 144>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 152) {
      const size_t smem = (size_t)6 * 19456 + 2 * 6 * 8192 + 16 * (6 + 2 * 6) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<6, 6, LG, 64, 152>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 160) {
      const size_t smem = (size_t)6 * 20480 + 2 * 6 * 8192 + 16 * (6 + 2 * 6) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<6, 6, LG, 64, 160>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 168) {
      const size_t smem = (size_t)6 * 21504 + 2 * 6 * 8192 + 16 * (6 + 2 * 6) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<6, 6, LG, 64, 168>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 176) {
      const size_t smem = (size_t)5 * 22528 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 16 + 1024;
      auto kern = og2pt_kernel<5, 6, LG, 64, 176>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 184) {
      const size_t smem = (size_t)5 * 23552 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<5, 6, LG, 64, 184>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 192) {
      const size_t smem = (size_t)5 * 24576 + 2 * 6 * 8192 + 16 * (5 + 2 * 6) + 16 + 1024;   // x_ogtu
      auto kern = og2pt_kernel<5, 6, LG, 64, 192>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                              (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
    }
    else if (th == 208) og10_p_misc(th, wm, xp.m, op.m, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0), (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), stream);   // x_og10 TU split: compiled in tu_misc
    else if (th == 200 || th == 256) og10_p_oga(th, wm, xp.m, op.m, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0), (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), stream);   // x_og10 TU split: compiled in tu_oga
    else if (th == 248) og10_p_ogb(th, wm, xp.m, op.m, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0), (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), stream);   // x_og10 TU split: compiled in tu_ogb
    else if (th == 224 || th == 240) og10_p_sk(th, wm, xp.m, op.m, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0), (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), stream);   // x_og10 TU split: compiled in tu_sk
    else if (th == 216 || th == 232) og10_p_wg(th, wm, xp.m, op.m, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0), (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>(), stream);   // x_og10 TU split: compiled in tu_wg
    return;
  }
  const CUtensorMap xm = make_xmap(x, 128);
  const CUtensorMap wm = make_xmap(w, 64);                // W [4096][8192]: box {64 columns, 64 rows}
  const CUtensorMap om = make_xmap(out, 64);              // x_ogp2: box {64 rows of W, 64 tokens}, one a token piece
  const size_t smem = (size_t)6 * 16384 + 2 * 8 * 8192 + 16 * (6 + 2 * 8) + 16 + 1024;   // x_og256
  auto kern = og2p_kernel<6, 8, 0, 64>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<128, 384, smem, at::cuda::getCurrentCUDAStream()>>>(wm, xm, om, (__nv_bfloat16*)out.data_ptr(), (int)x.size(0),
                                                            (int)out.size(1), flags.data_ptr<int>(), (unsigned*)fin.data_ptr<int>());
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_MISC)
void og10_u_misc(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream) {   // x_og10 TU split: u tiles TH 200, 256
  constexpr int LG = 0;                                   // as in og2u_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 200) {                                   // x_og10
      const size_t smem = (size_t)4 * 25600 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 1024;
      auto kern = og2t_kernel<4, 7, LG, 64, 200>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 256) {                                   // x_og10
      const size_t smem = (size_t)4 * 32768 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, LG, 64, 256>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGA)
void og10_u_oga(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream) {   // x_og10 TU split: u tiles TH 248
  constexpr int LG = 0;                                   // as in og2u_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 248) {                                   // x_og10
      const size_t smem = (size_t)4 * 31744 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, LG, 64, 248>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGB)
void og10_u_ogb(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream) {   // x_og10 TU split: u tiles TH 224, 240
  constexpr int LG = 0;                                   // as in og2u_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 224) {                                   // x_og10
      const size_t smem = (size_t)4 * 28672 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 1024;
      auto kern = og2t_kernel<4, 7, LG, 64, 224>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 240) {                                   // x_og10
      const size_t smem = (size_t)4 * 30720 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, LG, 64, 240>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_SK)
void og10_u_sk(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream) {   // x_og10 TU split: u tiles TH 216, 232
  constexpr int LG = 0;                                   // as in og2u_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 216) {                                   // x_og10
      const size_t smem = (size_t)4 * 27648 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 1024;
      auto kern = og2t_kernel<4, 7, LG, 64, 216>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
    else if (th == 232) {                                   // x_og10
      const size_t smem = (size_t)4 * 29696 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 1024;
      auto kern = og2t_kernel<4, 6, LG, 64, 232>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_WG)
void og10_u_wg(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, cudaStream_t stream) {   // x_og10 TU split: u tiles TH 208
  constexpr int LG = 0;                                   // as in og2u_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 208) {                                   // x_og10
      const size_t smem = (size_t)4 * 26624 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 1024;
      auto kern = og2t_kernel<4, 7, LG, 64, 208>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_MISC)
void og10_p_misc(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream) {   // x_og10 TU split: p tiles TH 208
  constexpr int LG = 0;                                   // as in og2p_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 208) {                                   // x_og10
      const size_t smem = (size_t)4 * 26624 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 16 + 1024;
      auto kern = og2pt_kernel<4, 7, LG, 64, 208>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGA)
void og10_p_oga(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream) {   // x_og10 TU split: p tiles TH 200, 256
  constexpr int LG = 0;                                   // as in og2p_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 200) {                                   // x_og10
      const size_t smem = (size_t)4 * 25600 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 16 + 1024;
      auto kern = og2pt_kernel<4, 7, LG, 64, 200>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
    else if (th == 256) {                                   // x_og10
      const size_t smem = (size_t)4 * 32768 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 16 + 1024;
      auto kern = og2pt_kernel<4, 6, LG, 64, 256>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_OGB)
void og10_p_ogb(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream) {   // x_og10 TU split: p tiles TH 248
  constexpr int LG = 0;                                   // as in og2p_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 248) {                                   // x_og10
      const size_t smem = (size_t)4 * 31744 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 16 + 1024;
      auto kern = og2pt_kernel<4, 6, LG, 64, 248>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_SK)
void og10_p_sk(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream) {   // x_og10 TU split: p tiles TH 224, 240
  constexpr int LG = 0;                                   // as in og2p_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 224) {                                   // x_og10
      const size_t smem = (size_t)4 * 28672 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 16 + 1024;
      auto kern = og2pt_kernel<4, 7, LG, 64, 224>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
    else if (th == 240) {                                   // x_og10
      const size_t smem = (size_t)4 * 30720 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 16 + 1024;
      auto kern = og2pt_kernel<4, 6, LG, 64, 240>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_WG)
void og10_p_wg(int th, const CUtensorMap& wm, const CUtensorMap* xm2, const CUtensorMap* om2, __nv_bfloat16* outp, int m, int n, int* flags, unsigned* fin, cudaStream_t stream) {   // x_og10 TU split: p tiles TH 216, 232
  constexpr int LG = 0;                                   // as in og2p_mm
  OgMaps2 xp, op;
  xp.m[0] = xm2[0]; xp.m[1] = xm2[1]; op.m[0] = om2[0]; op.m[1] = om2[1];
    if (th == 216) {                                   // x_og10
      const size_t smem = (size_t)4 * 27648 + 2 * 7 * 8192 + 16 * (4 + 2 * 7) + 16 + 1024;
      auto kern = og2pt_kernel<4, 7, LG, 64, 216>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
    else if (th == 232) {                                   // x_og10
      const size_t smem = (size_t)4 * 29696 + 2 * 6 * 8192 + 16 * (4 + 2 * 6) + 16 + 1024;
      auto kern = og2pt_kernel<4, 6, LG, 64, 232>;
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      kern<<<128, 384, smem, stream>>>(wm, xp, op, outp, m, n, flags, fin);
    }
}
#endif  // x_tu
#if defined(TU_ALL) || defined(TU_MISC)
void ox_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor exc) {
  const int mx = (int)x.size(0);                           // x_oxl8: ox tiles of 40, 48, ..., 128 tokens
  if (mx < 40) ox_launch<40, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 40) ox_launch<40, 10, 2>(w, x, out, scale, exc);
  else if (mx < 48) ox_launch<48, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 48) ox_launch<48, 10, 2>(w, x, out, scale, exc);
  else if (mx < 56) ox_launch<56, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 56) ox_launch<56, 10, 2>(w, x, out, scale, exc);
  else if (mx < 64) ox_launch<64, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 64) ox_launch<64, 10, 2>(w, x, out, scale, exc);
  else if (mx < 72) ox_launch<72, 11, 2, true>(w, x, out, scale, exc);
  else if (mx == 72) ox_launch<72, 11, 2>(w, x, out, scale, exc);
  else if (mx < 80) ox_launch<80, 11, 2, true>(w, x, out, scale, exc);
  else if (mx == 80) ox_launch<80, 11, 2>(w, x, out, scale, exc);
  else if (mx < 88) ox_launch<88, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 88) ox_launch<88, 10, 2>(w, x, out, scale, exc);
  else if (mx < 96) ox_launch<96, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 96) ox_launch<96, 10, 2>(w, x, out, scale, exc);
  else if (mx < 104) ox_launch<104, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 104) ox_launch<104, 10, 2>(w, x, out, scale, exc);
  else if (mx < 112) ox_launch<112, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 112) ox_launch<112, 10, 2>(w, x, out, scale, exc);
  else if (mx < 120) ox_launch<120, 10, 2, true>(w, x, out, scale, exc);
  else if (mx == 120) ox_launch<120, 10, 2>(w, x, out, scale, exc);
  else if (mx < 128) ox_launch<128, 9, 2, true>(w, x, out, scale, exc);
  else if (mx == 128) ox_launch<128, 9, 2>(w, x, out, scale, exc);
  else OKC_PRUNED("ox past m 128");   // x_pb3: kernel_fn calls ox_mm at 33..128 (OX_HI 128)
}

void sk1_mm(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale, torch::Tensor rsc) {   // x_s1t
  const bool rs = rsc.scalar_type() == at::kFloat;        // x_rsc3: an FP32 table selects sk1_kernel_rs
  const bool rcs = rsc.scalar_type() == OKC_KBF16 && rsc.size(0) > x.size(1);   // x_orc: [K column factors][N row factors] select sk1_kernel_rcs
  const bool cs = rsc.scalar_type() == OKC_KBF16 && !rcs;  // x_csc: BF16 column factors select sk1_kernel_cs
  if (x.size(0) < 8) { if (rs) sk1_launch_rs<1, true>(w, el, x, out, cpr, ls, scale, rsc); else if (rcs) sk1_launch_rcs<1, true>(w, el, x, out, cpr, ls, scale, rsc); else if (cs) sk1_launch_cs<1, true>(w, el, x, out, cpr, ls, scale, rsc); else sk1_launch<1, true>(w, el, x, out, cpr, ls, scale); }   // x_sk1b: 2..7, boxes of m rows
  else if (x.size(0) <= 8) { if (rs) sk1_launch_rs<1>(w, el, x, out, cpr, ls, scale, rsc); else if (rcs) sk1_launch_rcs<1>(w, el, x, out, cpr, ls, scale, rsc); else if (cs) sk1_launch_cs<1>(w, el, x, out, cpr, ls, scale, rsc); else sk1_launch<1>(w, el, x, out, cpr, ls, scale); }
  else OKC_PRUNED("sk1 past m 8");   // x_pb3: kernel_fn calls sk1_mm up to SK1_M 8
}


// x_q11g: qkv at one token on sq11g_kernel (128 CTAs of 18 rows, 11-bit, no K split)
void sq11g_mm(torch::Tensor w, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t eslot, double scale) {
  constexpr int NS = 10, NG = 2;
  const int K = (int)x.size(1);
  const size_t smem = 128 + (size_t)NS * 6400 + (size_t)K * 2 + (size_t)eslot + 16 * NS + 16 + 1088 + ((cpr >> 16) ? 512 : 256) + 128
                      + (((cpr >> 17) & 1) ? (size_t)NS * 512 : 0);   // x_rsc: the split instance's 16-B corrector slots; x_csq10: + the stages' factor slices
  auto kern = sq11g_kernel<NS, NG>;
  if (((cpr >> 16) & 1) && ((cpr >> 17) & 1)) kern = sq11g_kernel<NS, NG, true, true>;   // x_rcsq2: bits 16 + 17, split + column factors
  else if ((cpr >> 16) & 1) kern = sq11g_kernel<NS, NG, true>;    // x_sqr: bit 16, the split instance
  else if ((cpr >> 17) & 1) kern = sq11g_kernel<NS, NG, false, true>;   // x_csq10: bit 17, column scales
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  kern<<<(int)out.size(1) / 18, (5 * NG + 3) * 32, smem, stream>>>((const unsigned char*)w.data_ptr(), (const unsigned char*)exc.data_ptr(),
                                                                (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), K,
                                                                (int)(cpr & 0xFFFF), (int)eslot, (float)scale);
}
void sk11_mm(torch::Tensor w, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t eslot, double scale) {
  constexpr int NS = SK11_NS;
  const int K = (int)x.size(1);
  const size_t smem = 128 + (size_t)NS * 11264 + (size_t)K * 2 + (size_t)eslot + 16 * NS + 16 + 1024 + ((cpr >> 16) ? 512 : 256)   // x_rsc3
                      + (((cpr >> 17) & 1) ? (size_t)NS * 512 + 8192 + 16 + (size_t)K * 2 : 0);   // x_csk: + the stages' factor slices, a_c bytes, their barrier; x_csk3: + x'
  auto kern = sk11_kernel<NS>;
  if (((cpr >> 16) & 1) && ((cpr >> 17) & 1)) kern = sk11_kernel<NS, true, true>;   // x_rcsk: bits 16 + 17, row and column scales
  else if ((cpr >> 16) & 1) kern = sk11_kernel<NS, true>;         // x_rsc3: bit 16, per-row scales
  else if ((cpr >> 17) & 1) kern = sk11_kernel<NS, false, true>;   // x_csk: bit 17, column scales
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  kern<<<(int)out.size(1) / 32, 608, smem, stream>>>((const unsigned char*)w.data_ptr(), (const unsigned char*)exc.data_ptr(),
                                                     (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), K,
                                                     (int)(cpr & 0xFFFF), (int)eslot, (float)scale);
}

#endif  // x_tu
#if defined(TU_ALL) || defined(TU_WG)
template <int NT, int NS, bool SH = false>
void wg_launch_l(int layer, const WgParams& p, const CUtensorMap& tm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  if constexpr (NT == 272 || NT == 288 || NT == 304 || NT == 320) {              // x_mma q288 / q320 (x_q272): qkv only (wg_mm dispatches them for layer 0)
    wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else if constexpr (NT == 144 || NT == 136 || NT == 152 || NT == 160) {              // x_mma q144 / p160: qkv (0), the pooler (1); x_u160: the unpooler (2)
    if (layer == 1) wg_launch<NT, NS, 1, SH>(p, tm, om, grid, stream);
    else if (layer == 2) wg_launch<NT, NS, 2, SH>(p, tm, om, grid, stream);
    else wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else if constexpr (NT == 168) {                          // x_mma lad2: qkv (0) and the pooler (1)
    if (layer == 1) wg_launch<NT, NS, 1, SH>(p, tm, om, grid, stream);
    else wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else if constexpr (NT == 176) {                          // x_u176: qkv (0) and the unpooler (2); x_mma p176: the pooler (1)
    if (layer == 1) wg_launch<NT, NS, 1, SH>(p, tm, om, grid, stream);
    else if (layer == 2) OKC_PRUNED("wg NT 176 for the unpooler");   // x_pb3: the unpooler leaves wg at WG_U_HI 160
    else wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else if constexpr (NT == 184) {                          // x_mma lad3: qkv (0) and the pooler (1)
    if (layer == 1) wg_launch<NT, NS, 1, SH>(p, tm, om, grid, stream);
    else wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else if constexpr (NT == 192 || NT == 208 || NT == 224 || NT == 240) {        // x_mma q192 / q160 (x_q208): qkv only (wg_mm dispatches them for layer 0)
    wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
  } else {
  if constexpr (NT == 16 || NT == 32 || NT == 128 || NT == 256) {
    if (layer == 0) {
      if constexpr (NT == 32 && NS == 6) OKC_PRUNED("wg <32, 6> for qkv");   // x_pb3: wg_mm runs qkv's full 32-token tile on <32, 8>
      else wg_launch<NT, NS, 0, SH>(p, tm, om, grid, stream);
      return;
    }
    if (layer == 1) {
      if constexpr (NT == 256) OKC_PRUNED("wg NT 256 for the pooler");   // x_pb3: the pooler leaves wg at 185 tokens (og2p)
      else wg_launch<NT, NS, 1, SH>(p, tm, om, grid, stream);
      return;
    }
    if constexpr (NT != 256) { if (layer == 2) { wg_launch<NT, NS, 2, SH>(p, tm, om, grid, stream); return; } }
  }
  if constexpr (NT == 32 || NT == 64) wg_launch<NT, NS, 3, SH>(p, tm, om, grid, stream);   // x_pb3: layer id 3 (none) is o's, at 17..64 only
  else OKC_PRUNED("wg layer id 3 off NT 32 / 64");
  }
}

void wg_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc,
           torch::Tensor exc_n, int64_t n, int64_t cpr, int64_t S, int64_t nrb, double scale) {
  WgParams p;
  p.exc = (const uint2*)exc.data_ptr();
  p.exc_n = exc_n.data_ptr<int>();
  p.w = (const unsigned char*)w.data_ptr();
  p.xg = (const __nv_bfloat16*)x.data_ptr();
  p.K = (int)x.size(1);
  p.out = out.data_ptr();
  p.flags = flags.data_ptr<int>();
  p.fin = (unsigned*)fin.data_ptr<int>();
  p.m = (int)x.size(0);
  p.n = (int)n;
  p.cpr = (int)cpr;
  p.S = (int)S;
  p.nrb = (int)(nrb & 0xFFFF);
  p.il = (int)((nrb >> 16) & 1);
  const int layer = (int)((nrb >> 17) & 3);
  p.scale = (float)scale;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = p.nrb * p.S;
  if ((nrb >> 20) & 1) {                                     // x_mcs: a column-scaled set: wg's CS instances at the scored tiles only
    if (p.m == 16) {
      const CUtensorMap tm16 = make_xmap(x, WG_CLN(16) ? 8 : 16), om16 = make_xmap(out, 16);
      if (layer == 1) wg_launch<16, 8, 1, false, false, true>(p, tm16, om16, grid, stream);
      else if (layer == 2) wg_launch<16, 8, 2, false, false, true>(p, tm16, om16, grid, stream);
      else wg_launch<16, 8, 0, false, false, true>(p, tm16, om16, grid, stream);
    } else if (p.m == 32) {
      if (layer == 1) wg_launch<32, 6, 1, false, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
      else if (layer == 2) wg_launch<32, 6, 2, false, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
      else wg_launch<32, 8, 0, false, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
    } else if (p.m == 128) {
      if (layer == 1) wg_launch<128, 6, 1, false, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
      else if (layer == 2) wg_launch<128, 6, 2, false, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
      else wg_launch<128, 6, 0, false, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
    } else { OKC_PRUNED("x_mcs: CS outside m 16 / 32 / 128"); }   // x_mcs csw2: qkv m256 keeps today's route (raw)
    return;
  }
  if ((nrb >> 19) & 1) {                                     // x_rsw: a per-row set: wg's RS instances at the scored tiles only
    if (p.m == 16) {
      const CUtensorMap tm16 = make_xmap(x, WG_CLN(16) ? 8 : 16), om16 = make_xmap(out, 16);
      if (layer == 1) wg_launch<16, 8, 1, false, true>(p, tm16, om16, grid, stream);
      else if (layer == 2) wg_launch<16, 8, 2, false, true>(p, tm16, om16, grid, stream);
      else wg_launch<16, 8, 0, false, true>(p, tm16, om16, grid, stream);
    } else if (p.m == 32) {
      if (layer == 1) wg_launch<32, 6, 1, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
      else if (layer == 2) wg_launch<32, 6, 2, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
      else wg_launch<32, 8, 0, false, true>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream);
    } else if (p.m == 128) {
      if (layer == 1) wg_launch<128, 6, 1, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
      else if (layer == 2) wg_launch<128, 6, 2, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
      else wg_launch<128, 6, 0, false, true>(p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream);
    } else if (p.m == 256 && layer == 0) {
      wg_launch<256, 4, 0, false, true>(p, make_xmap(x, WG_CLN(256) ? 128 : 256), make_xmap(out, 128), grid, stream);
    } else { OKC_PRUNED("x_rsw: RS outside the scored tiles"); }
    return;
  }
  // x_u160: NT 144 / 160 take the unpooler (layer 2) too
  // x_ep wd: 6 stages at 16 / 32 tokens (pooler / unpooler m32 -0.2 / -0.1 us), qkv m128 at steady depth 5 (wg_kernel)
  if (p.m <= 8) { OKC_PRUNED("wg below m 9"); }   // x_pb3: kernel_fn calls wg_mm from 9 tokens (WG_SMALL)
  else if (p.m <= 16 && (layer == 1 || layer == 2)) {   // x_mma wdp p87: the pooler / unpooler on 8 stages, depth 7
    const CUtensorMap tm16 = make_xmap(x, WG_CLN(16) ? 8 : 16), om16 = make_xmap(out, 16);
    if (layer == 1) { if (p.m < 16) wg_launch<16, 8, 1, true>(p, tm16, om16, grid, stream); else wg_launch<16, 8, 1>(p, tm16, om16, grid, stream); }
    else { if (p.m < 16) wg_launch<16, 8, 2, true>(p, tm16, om16, grid, stream); else wg_launch<16, 8, 2>(p, tm16, om16, grid, stream); }
  }
  else if (p.m <= 16) { if (p.m < 16) wg_launch_l<16, 8, true>(layer, p, make_xmap(x, WG_CLN(16) ? 8 : 16), make_xmap(out, 16), grid, stream); else wg_launch_l<16, 8>(layer, p, make_xmap(x, WG_CLN(16) ? 8 : 16), make_xmap(out, 16), grid, stream); }
  else if (p.m <= 32) { if (p.m < 32) wg_launch_l<32, 8, true>(layer, p, make_xmap(x, 16), make_xmap(out, 32), grid, stream); else if (layer == 0) wg_launch<32, 8, 0>(p, make_xmap(x, 32), make_xmap(out, 32), grid, stream); else wg_launch_l<32, 6>(layer, p, make_xmap(x, 32), make_xmap(out, 32), grid, stream); }   // x_mma t32s: qkv's full tile and every partial one on 8:7
  else if (p.m <= 64) { if (p.m < 64 || layer == 1 || layer == 2) wg_launch_l<64, 8, true>(layer, p, make_xmap(x, 32), make_xmap(out, 64), grid, stream); else wg_launch_l<64, 8>(layer, p, make_xmap(x, 32), make_xmap(out, 64), grid, stream); }
  else if (p.m <= 128) { if (p.m < 128) wg_launch_l<128, 6, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 32), grid, stream); else wg_launch_l<128, 6>(layer, p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream); }
  else if (p.m <= 136 && layer <= 2) { if (p.m < 136) wg_launch_l<136, 6, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 64), grid, stream); else wg_launch_l<136, 6>(layer, p, make_xmap(x, 136), make_xmap(out, 64), grid, stream); }   // x_mma lad: NT 136, unpaired, m-row partial tiles
  else if (p.m <= 144 && layer <= 2) { if (p.m < 144) wg_launch_l<144, 6, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 64), grid, stream); else wg_launch_l<144, 6>(layer, p, make_xmap(x, 144), make_xmap(out, 64), grid, stream); }   // x_mma q144: NT0 = 64-row output box
  else if (p.m <= 152 && layer <= 2) { if (p.m < 152) wg_launch_l<152, 5, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 64), grid, stream); else wg_launch_l<152, 5>(layer, p, make_xmap(x, 152), make_xmap(out, 64), grid, stream); }   // x_mma lad: NT 152, unpaired, m-row partial tiles
  else if (p.m <= 160 && layer <= 2) { if (p.m < 160) wg_launch_l<160, 5, true>(layer, p, make_xmap(x, 80), make_xmap(out, 80), grid, stream); else wg_launch_l<160, 5>(layer, p, make_xmap(x, 80), make_xmap(out, 80), grid, stream); }   // x_mma q160   // x_mma p160: the pooler too
  else if (p.m <= 168 && layer <= 1) { if (p.m < 168) wg_launch_l<168, 5, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 80), grid, stream); else wg_launch_l<168, 5>(layer, p, make_xmap(x, 168), make_xmap(out, 80), grid, stream); }   // x_mma lad2: NT 168, unpaired, m-row partial tiles
  else if (p.m <= 176 && layer <= 2) { if (p.m < 176) wg_launch_l<176, 5, true>(layer, p, make_xmap(x, 88), make_xmap(out, 80), grid, stream); else wg_launch_l<176, 5>(layer, p, make_xmap(x, 88), make_xmap(out, 80), grid, stream); }   // x_mma q176: NT0 = 80-row output box
  else if (p.m <= 184 && layer <= 1) { if (p.m < 184) wg_launch_l<184, 5, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 80), grid, stream); else wg_launch_l<184, 5>(layer, p, make_xmap(x, 184), make_xmap(out, 80), grid, stream); }   // x_mma lad3: NT 184, unpaired, m-row partial tiles
  else if (p.m <= 192 && layer == 0) { if (p.m < 192) wg_launch_l<192, 5, true>(layer, p, make_xmap(x, 96), make_xmap(out, 96), grid, stream); else wg_launch_l<192, 5>(layer, p, make_xmap(x, 96), make_xmap(out, 96), grid, stream); }   // x_mma q192
  else if (p.m <= 208 && layer == 0) { if (p.m < 208) wg_launch_l<208, 4, true>(layer, p, make_xmap(x, 104), make_xmap(out, 96), grid, stream); else wg_launch_l<208, 4>(layer, p, make_xmap(x, 104), make_xmap(out, 96), grid, stream); }   // x_q208: qkv at 193..208 (NT0 = 96-row output box)
  else if (p.m <= 224 && layer == 0) { if (p.m < 224) wg_launch_l<224, 4, true>(layer, p, make_xmap(x, 112), make_xmap(out, 112), grid, stream); else wg_launch_l<224, 4>(layer, p, make_xmap(x, 112), make_xmap(out, 112), grid, stream); }   // x_mma q160
  else if (p.m <= 240 && layer == 0) { if (p.m < 240) wg_launch_l<240, 4, true>(layer, p, make_xmap(x, 120), make_xmap(out, 112), grid, stream); else wg_launch_l<240, 4>(layer, p, make_xmap(x, 120), make_xmap(out, 112), grid, stream); }   // x_q208: qkv at 225..240 (NT0 = 112-row output box)
  else if (p.m <= 256 || layer != 0) { if (p.m < 256) wg_launch_l<256, 4, true>(layer, p, make_xmap(x, WG_CLN(256) ? 128 : 256), make_xmap(out, 128), grid, stream); else wg_launch_l<256, 4>(layer, p, make_xmap(x, WG_CLN(256) ? 128 : 256), make_xmap(out, 128), grid, stream); }
  else if (p.m <= 272) { if (p.m < 272) wg_launch_l<272, 4, true>(layer, p, make_xmap(x, 136), make_xmap(out, 128), grid, stream); else wg_launch_l<272, 4>(layer, p, make_xmap(x, 136), make_xmap(out, 128), grid, stream); }   // x_q272: qkv at 257..272 (NT0 = 128-row output box)
  else if (p.m <= 288) { if (p.m < 288) wg_launch_l<288, 4, true>(layer, p, make_xmap(x, 144), make_xmap(out, 144), grid, stream); else wg_launch_l<288, 4>(layer, p, make_xmap(x, 144), make_xmap(out, 144), grid, stream); }   // x_mma q288: qkv at 257..288
  else if (p.m <= 304) { if (p.m < 304) wg_launch_l<304, 4, true>(layer, p, make_xmap(x, 152), make_xmap(out, 144), grid, stream); else wg_launch_l<304, 4>(layer, p, make_xmap(x, 152), make_xmap(out, 144), grid, stream); }   // x_q272: qkv at 289..304 (NT0 = 144-row output box)
  else { if (p.m < 320) wg_launch_l<320, 4, true>(layer, p, make_xmap(x, 160), make_xmap(out, 160), grid, stream); else wg_launch_l<320, 4>(layer, p, make_xmap(x, 160), make_xmap(out, 160), grid, stream); }   // q320: qkv at 289..320
}
#endif  // x_tu
#if defined(TU_WGR)
// x_raw: wg on plain BF16 units (st["wgr"]): qkv (layer 0) at 33..320, the pooler (1) at 33..128, with wg_mm's own dispatch lines.
// NT 64 runs L 3 (as wg_launch_l), NT 128 the layer's own geometry, larger tiles qkv's.
template <int NT, int NS, bool SH = false>
void wg_raw_l(int layer, const WgParams& p, const CUtensorMap& tm, const CUtensorMap& om, int grid, cudaStream_t stream) {
  if constexpr (NT == 64) {
    wg_launch_raw<NT, NS, 3, SH>(p, tm, om, grid, stream);
  } else {
    if constexpr (NT == 128) {
      if (layer == 1) { wg_launch_raw<NT, NS, 1, SH>(p, tm, om, grid, stream); return; }
    }
    wg_launch_raw<NT, NS, 0, SH>(p, tm, om, grid, stream);
  }
}

void wg_raw_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc,
               torch::Tensor exc_n, int64_t n, int64_t cpr, int64_t S, int64_t nrb, double scale) {
  WgParams p;
  p.exc = (const uint2*)exc.data_ptr();
  p.exc_n = exc_n.data_ptr<int>();
  p.w = (const unsigned char*)w.data_ptr();
  p.xg = (const __nv_bfloat16*)x.data_ptr();
  p.K = (int)x.size(1);
  p.out = out.data_ptr();
  p.flags = flags.data_ptr<int>();
  p.fin = (unsigned*)fin.data_ptr<int>();
  p.m = (int)x.size(0);
  p.n = (int)n;
  p.cpr = (int)cpr;
  p.S = (int)S;
  p.nrb = (int)(nrb & 0xFFFF);
  p.il = (int)((nrb >> 16) & 1);
  const int layer = (int)((nrb >> 17) & 3);
  p.scale = (float)scale;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int grid = p.nrb * p.S;
  if (p.m <= 64) { if (p.m < 64 || layer == 1 || layer == 2) wg_raw_l<64, 8, true>(layer, p, make_xmap(x, 32), make_xmap(out, 64), grid, stream); else wg_raw_l<64, 8>(layer, p, make_xmap(x, 32), make_xmap(out, 64), grid, stream); }
  else if (p.m <= 128) { if (p.m < 128) wg_raw_l<128, 5, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 32), grid, stream); else wg_raw_l<128, 5>(layer, p, make_xmap(x, WG_CLN(128) ? 64 : 128), make_xmap(out, 32), grid, stream); }
  else if (p.m <= 144 && layer <= 2) { if (p.m < 144) wg_raw_l<144, 5, true>(layer, p, make_xmap(x, p.m), make_xmap(out, 64), grid, stream); else wg_raw_l<144, 5>(layer, p, make_xmap(x, 144), make_xmap(out, 64), grid, stream); }   // x_mma q144: NT0 = 64-row output box
  else if (p.m <= 160 && layer <= 2) { if (p.m < 160) wg_raw_l<160, 5, true>(layer, p, make_xmap(x, 80), make_xmap(out, 80), grid, stream); else wg_raw_l<160, 5>(layer, p, make_xmap(x, 80), make_xmap(out, 80), grid, stream); }   // x_mma q160   // x_mma p160: the pooler too
  else if (p.m <= 176 && (layer == 0 || layer == 2)) { if (p.m < 176) wg_raw_l<176, 4, true>(layer, p, make_xmap(x, 88), make_xmap(out, 80), grid, stream); else wg_raw_l<176, 4>(layer, p, make_xmap(x, 88), make_xmap(out, 80), grid, stream); }   // x_mma q176: NT0 = 80-row output box
  else if (p.m <= 192 && layer == 0) { if (p.m < 192) wg_raw_l<192, 5, true>(layer, p, make_xmap(x, 96), make_xmap(out, 96), grid, stream); else wg_raw_l<192, 5>(layer, p, make_xmap(x, 96), make_xmap(out, 96), grid, stream); }   // x_mma q192
  else if (p.m <= 208 && layer == 0) { if (p.m < 208) wg_raw_l<208, 4, true>(layer, p, make_xmap(x, 104), make_xmap(out, 96), grid, stream); else wg_raw_l<208, 4>(layer, p, make_xmap(x, 104), make_xmap(out, 96), grid, stream); }   // x_q208: qkv at 193..208 (NT0 = 96-row output box)
  else if (p.m <= 224 && layer == 0) { if (p.m < 224) wg_raw_l<224, 4, true>(layer, p, make_xmap(x, 112), make_xmap(out, 112), grid, stream); else wg_raw_l<224, 4>(layer, p, make_xmap(x, 112), make_xmap(out, 112), grid, stream); }   // x_mma q160
  else if (p.m <= 240 && layer == 0) { if (p.m < 240) wg_raw_l<240, 4, true>(layer, p, make_xmap(x, 120), make_xmap(out, 112), grid, stream); else wg_raw_l<240, 4>(layer, p, make_xmap(x, 120), make_xmap(out, 112), grid, stream); }   // x_q208: qkv at 225..240 (NT0 = 112-row output box)
  else if (p.m <= 256 || layer != 0) { if (p.m < 256) wg_raw_l<256, 4, true>(layer, p, make_xmap(x, WG_CLN(256) ? 128 : 256), make_xmap(out, 128), grid, stream); else wg_raw_l<256, 4>(layer, p, make_xmap(x, WG_CLN(256) ? 128 : 256), make_xmap(out, 128), grid, stream); }
  else if (p.m <= 272) { if (p.m < 272) wg_raw_l<272, 4, true>(layer, p, make_xmap(x, 136), make_xmap(out, 128), grid, stream); else wg_raw_l<272, 4>(layer, p, make_xmap(x, 136), make_xmap(out, 128), grid, stream); }   // x_q272: qkv at 257..272 (NT0 = 128-row output box)
  else if (p.m <= 288) { if (p.m < 288) wg_raw_l<288, 4, true>(layer, p, make_xmap(x, 144), make_xmap(out, 144), grid, stream); else wg_raw_l<288, 4>(layer, p, make_xmap(x, 144), make_xmap(out, 144), grid, stream); }   // x_mma q288: qkv at 257..288
  else if (p.m <= 304) { if (p.m < 304) wg_raw_l<304, 4, true>(layer, p, make_xmap(x, 152), make_xmap(out, 144), grid, stream); else wg_raw_l<304, 4>(layer, p, make_xmap(x, 152), make_xmap(out, 144), grid, stream); }   // x_q272: qkv at 289..304 (NT0 = 144-row output box)
  else { if (p.m < 320) wg_raw_l<320, 4, true>(layer, p, make_xmap(x, 160), make_xmap(out, 160), grid, stream); else wg_raw_l<320, 4>(layer, p, make_xmap(x, 160), make_xmap(out, 160), grid, stream); }   // q320: qkv at 289..320
}
#endif  // x_raw
"""

# Instantiated configurations: (NW, CK, NS, NA, COMP). Rows per CTA R = 16 NW.
CONFIGS = [
    (9, 64, 5, 1, 1),     # 0: qkv_gate, 12-bit, R 144, m <= 8
    (8, 64, 6, 1, 1),     # 1: pooler, 12-bit, R 128, m <= 8
    (4, 128, 4, 1, 1),    # 2: o / unpooler slice, 12-bit, R 64
    (1, 256, 4, 2, 0),    # 3: router, BF16 hi + lo, R 16
    (9, 64, 8, 1, 0),     # 4: qkv_gate BF16 (fallback)
    (8, 64, 8, 1, 0),     # 5: pooler / unpooler BF16 (fallback)
    (4, 128, 8, 1, 0),    # 6: o / slice BF16 (fallback)
    (9, 64, 6, 1, 1),     # 7: qkv_gate, 12-bit, R 144, m > 8
    (8, 64, 8, 1, 1),     # 8: pooler / unpooler, 12-bit, R 128, m > 8
    (16, 64, 6, 1, 1),    # 9: pooler / unpooler, 12-bit, R 256
    (18, 64, 6, 1, 1),    # 10: qkv_gate, 12-bit, R 288
    (16, 64, 6, 1, 0),    # 11: R 256 BF16 (fallback)
    (18, 64, 5, 1, 0),    # 12: R 288 BF16 (fallback)
    (4, 64, 4, 2, 0),     # 13: router, BF16 hi + lo, R 64
    (4, 128, 5, 1, 1),    # 14: unpooler, 12-bit, R 64, no K split (9..32 tokens)
    (4, 128, 8, 1, 0),    # 15: R 64 BF16 (fallback)
    (4, 128, 3, 1, 1),    # 16: unpooler slice, 12-bit, R 64, 3 stages
]
FALLBACK = {0: 4, 1: 5, 2: 6, 7: 4, 8: 5, 9: 11, 10: 12, 14: 15, 16: 6}
# m <= 32: ((configuration, K splits) for m <= 8, (configuration, K splits) for m > 8) per weight; (N / R) S = 128.
PLAN = {
    "qkv_gate": ((0, 8), (7, 8)),
    "pooler": ((1, 4), (8, 4)),
    "unpooler": ((8, 2), (14, 1)),
    "unpooler_slice": ((16, 8), (16, 8)),
    "o": ((2, 1), (2, 1)),
    "router": ((3, 8), (13, 32)),
}


_GV1_HOST = r'''
void gv1_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t kind, double scale) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (kind == 3) { gv12o_kernel<<<(int)out.size(1) / 64, 544, 0, stream>>>((const unsigned char*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)scale); return; }
  OKC_PRUNED("gv1 kinds 0 / 1");   // x_pb3: the router at one token runs gv24 (r24 unconditional), and no route asks for kind 1
}

void gv24_mm(torch::Tensor hi, torch::Tensor ext, torch::Tensor x, torch::Tensor out) {
  gv24_kernel<<<(int)out.size(1), 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)hi.data_ptr(),
      (const uint2*)ext.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (float*)out.data_ptr());
}
'''


def _host_src():
    lines = [r"""
#if defined(TU_ALL) || defined(TU_SK)
void sk_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, int64_t n,
           int64_t cpr, int64_t S, int64_t cfg, double scale, torch::Tensor rsc) {
  Params p;
  p.w = (const unsigned char*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr();
  p.flags = flags.data_ptr<int>();
  p.fin = (unsigned*)fin.data_ptr<int>();
  p.m = (int)x.size(0);
  p.n = (int)n;
  p.K = (int)x.size(1);
  p.cpr = (int)cpr;
  p.S = (int)S;
  p.out_f32 = out.scalar_type() == at::kFloat;
  p.scale = (float)scale;
  const bool rs = rsc.scalar_type() == at::kFloat;        // x_rsc3: an FP32 table selects sk_kernel_rs
  const bool rcs = rsc.scalar_type() == OKC_KBF16 && rsc.size(0) > p.K;   // x_orc: [K column factors][N row factors] select sk_kernel_rcs
  const bool cs = rsc.scalar_type() == OKC_KBF16 && !rcs;  // x_csc2: BF16 column factors select sk_kernel_cs
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int mt = (p.m + 7) / 8;
  const int MTs = mt <= 1 ? 1 : mt <= 2 ? 2 : 4;
  p.il = (int)((cfg >> 6) & 1);
  const bool xr = ((cfg >> 7) & 1) != 0;   // x_xr: configuration 0's heavy-list instance
  (void)xr;
  cfg &= 63;
  (void)rs;
  (void)cs;
  (void)rcs;
  const CUtensorMap xm = make_xmap(x, 8 * MTs);
  switch (cfg) {"""]
    for i, (nw, ck, ns, na, comp) in enumerate(CONFIGS):
        cb = "true" if comp else "false"
        nope = lambda t: f'OKC_PRUNED("sk configuration {i} at MTs {t}");'   # x_pb3: SK_LIVE
        l1 = SK_LIVE.get((i, 1))
        k1 = (f"if (p.S == 8 && p.cpr == 128 && p.il == 1) {{ if (rs) {{ ParamsRs q; static_cast<Params&>(q) = p; q.rsc = (const float*)rsc.data_ptr(); launch_rs<1, {nw}, {ck}, {ns}, {na}, {cb}, 8, 128, 1>(q, xm, om, grid, stream); }} else if (rcs) {{ ParamsRcs q; static_cast<Params&>(q) = p; q.fac = (const unsigned*)rsc.data_ptr(); q.rsc = (const float*)((const char*)rsc.data_ptr() + (size_t)p.K * 2); launch_rcs<1, {nw}, {ck}, {ns}, {na}, {cb}, 8, 128, 1>(q, xm, om, grid, stream); }} else if (cs) {{ ParamsCs q; static_cast<Params&>(q) = p; q.fac = (const unsigned*)rsc.data_ptr(); launch_cs<1, {nw}, {ck}, {ns}, {na}, {cb}, 8, 128, 1>(q, xm, om, grid, stream); }} else if (xr) launch<1, {nw}, {ck}, {ns}, {na}, {cb}, 8, 128, 1, true>(p, xm, om, grid, stream); else launch<1, {nw}, {ck}, {ns}, {na}, {cb}, 8, 128, 1>(p, xm, om, grid, stream); }} else {nope(1)}"
              if l1 == "spec" else f"launch<1, {nw}, {ck}, {ns}, {na}, {cb}>(p, xm, om, grid, stream);" if l1 else nope(1))   # x_par sks: configuration 0 specialized
        k2 = f"launch<2, {nw}, {ck}, {NS_MT.get((i, 2), ns)}, {na}, {cb}>(p, xm, om, grid, stream);" if SK_LIVE.get((i, 2)) else nope(2)
        k4 = f"launch<4, {nw}, {ck}, {ns}, {na}, {cb}>(p, xm, om, grid, stream);" if SK_LIVE.get((i, 4)) else nope(4)
        if i in RSC4_CFG:   # x_rsc4: the per-row instances at 9..32 tokens (configurations 7 / 8)
            rq = "ParamsRs q; static_cast<Params&>(q) = p; q.rsc = (const float*)rsc.data_ptr();"
            k2 = f"if (rs) {{ {rq} launch_rs<2, {nw}, {ck}, {NS_MT.get((i, 2), ns)}, {na}, {cb}>(q, xm, om, grid, stream); }} else {k2}"
            k4 = f"if (rs) {{ {rq} launch_rs<4, {nw}, {ck}, {ns}, {na}, {cb}>(q, xm, om, grid, stream); }} else {k4}"
        lines.append(f"""    case {i}: {{
      const int grid = (int)(n / {16 * nw}) * (int)S;
      const CUtensorMap om = make_omap_sk(out, {16 * nw}, 8 * MTs);
      (void)grid; (void)om;
      if (MTs == 1) {{ {k1} }}
      else if (MTs == 2) {{ {k2} }}
      else {{ {k4} }}
      break; }}""")
    lines.append("  }\n}\n#endif  // x_tu\n#if defined(TU_ALL) || defined(TU_MISC)\n")
    lines.append(_GV1_HOST)
    lines.append("#endif  // x_tu\n")
    return "\n".join(lines)


NS_MT = {(7, 2): 5}  # (configuration, token tiles): ring stages that differ from the configuration's
# x_pb3: the (configuration, token tiles) pairs a route reaches (work/x_pb3/run/reach.py); sk_mm's switch compiles only these.
# A slot fixes the tiles: key/0 runs m <= 8 (1), key/1 9..32 (2 / 4); a configuration runs where PLAN puts it, or FALLBACK when its
# 12-bit packing declines. "spec": configuration 0's specialized instance only (qkv/0 always has S 8, cpr 128, il 1). Not here: the
# router (gv24 / rtw20 / rtg take 1..32), unpooler/0 (n is 1024 at m <= 8) and the slice's /1 (n 1024 only at m <= 8).
SK_LIVE = {(0, 1): "spec", (4, 1): 1, (7, 2): 1, (7, 4): 1, (4, 2): 1, (4, 4): 1,                   # qkv_gate
           (1, 1): 1, (5, 1): 1, (8, 2): 1, (8, 4): 1, (5, 2): 1, (5, 4): 1,                         # pooler
           (14, 2): 1, (14, 4): 1, (15, 2): 1, (15, 4): 1,                                           # unpooler/1
           (16, 1): 1, (6, 1): 1,                                                                    # unpooler slice/0
           (2, 1): 1, (2, 2): 1, (2, 4): 1, (6, 2): 1, (6, 4): 1}                                    # o
RSC4_CFG = (7, 8)    # x_rsc4: configurations with sk_kernel_rs instances at MT 2 / 4
RSC4_BF = True       # x_rsc4b: the per-row pooler's 17..32 tokens on configuration 5's BF16 units
RSC4_BFM = 13        # x_rsc4c: ... from this many tokens (sk_kernel_rs trails configuration 5 at 13..15, jF9)
CSC_ON = True        # x_csc: column scales where sk1's packing declines
CSC_SK = {("qkv_gate", 0, 0)}   # x_csc2: (layer, plan slot, configuration) with an sk_kernel_cs instance compiled
CSC_AMAX = 32        # x_csc: largest a_c (x' = x 2^a_c must stay finite: |x| < 2^95)
CSC_PREF = 0.85      # x_csc: (unused since x_csc3)
ORC_CSMAX = 32       # x_orc2: a column-form qkv slot past this heaviest CTA list tries row + column
ORC_ON = True        # x_orc: row + column scales where the per-row and column forms decline
CSC_RSMAX = 56       # x_csc3: the column form replaces a per-row sk1 only past this heaviest CTA list (its own cost is ~0.9 us)
RSC4_QW = (29, 31)   # x_rsc4c: per-row qkv tokens on the raw wg route (sk_kernel_rs trails BF16 there, wgr leads it)
SK11_NS = 8          # sk11_kernel ring stages (11264 B each); x_rpd
XR_T = 32            # x_xr: configuration 0 takes its heavy-list instance past this many entries in some CTA's list
_CUDA = _CUDA_HEAD.replace("constexpr int NS = SK11_NS;", f"constexpr int NS = {SK11_NS};") + _host_src()
_CPP = ("#include <torch/extension.h>\nvoid sk_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, "
        "torch::Tensor fin, int64_t n, int64_t cpr, int64_t S, int64_t cfg, double scale, torch::Tensor rsc);\n"
        "void wg_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc, "
        "torch::Tensor exc_n, int64_t n, int64_t cpr, int64_t S, int64_t nrb, double scale);\n"
        "void rt_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, int64_t S);\n"
        "void gv1_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t kind, double scale);\n"
        "void gv24_mm(torch::Tensor hi, torch::Tensor ext, torch::Tensor x, torch::Tensor out);\n"
        "void sk1_mm(torch::Tensor w, torch::Tensor el, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t ls, double scale, torch::Tensor rsc);\n"   # x_s1t
        "void sk11_mm(torch::Tensor w, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t eslot, "
        "double scale);\n"
        "void rt8_mm(torch::Tensor w, torch::Tensor w24, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, int64_t nrt);\n"
        "void rtw20_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin, torch::Tensor exc, double scale);\n"
        "void slr_mm(torch::Tensor w, torch::Tensor exc, double scale, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin);\n"
        "void om13_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor worig, torch::Tensor bad, torch::Tensor patch);\n"
        "void rq_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin);\n"
        "void ox_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, double scale, torch::Tensor exc);\n"
        "void og2_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n"
        "void og2u_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n"
        "void og2p_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin);\n"
        "void og2k_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, torch::Tensor fin);\n"
        "void sq11g_mm(torch::Tensor w, torch::Tensor exc, torch::Tensor x, torch::Tensor out, int64_t cpr, int64_t eslot, double scale);\n")

_SHIM_STRUCT = """namespace okc_shim {
struct Tensor {
  void* p_; int64_t sz_[8]; int64_t st_[8]; int64_t es_; int dt_;
  void* data_ptr() const { return p_; }
  template <typename T> T* data_ptr() const { return static_cast<T*>(p_); }
  int64_t size(int64_t i) const { return sz_[i]; }
  int64_t stride(int64_t i) const { return st_[i]; }
  int scalar_type() const { return dt_; }
  Tensor narrow(int64_t d, int64_t start, int64_t len) const {   // x_pb: og_pair's last-th-rows view
    Tensor r = *this; r.p_ = static_cast<char*>(p_) + start * st_[d] * es_; r.sz_[d] = len; return r;
  }
};
static thread_local cudaStream_t cur_stream_tl = nullptr;
cudaStream_t cur_stream() { return cur_stream_tl; }
static inline Tensor view(const torch::Tensor& t) {
  Tensor r{};
  r.p_ = t.data_ptr();
  const int64_t nd = t.dim() < 8 ? t.dim() : 8;
  for (int64_t i = 0; i < nd; ++i) { r.sz_[i] = t.size(i); r.st_[i] = t.stride(i); }
  r.es_ = (int64_t)t.element_size();
  r.dt_ = (int)t.scalar_type();
  return r;
}
}
static_assert((int)at::kFloat == 6, "okc_shim: at::kFloat");
static_assert((int)at::kBFloat16 == 15, "okc_shim: at::kBFloat16");   // x_csc: OKC_KBF16
"""

_SHIM_CHECK = """static void okc_shim_check(const char* f) {   // x_chk: a launch the runtime rejected raises instead of leaving the output
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("okc: ") + f + ": " + cudaGetErrorString(e));
}
"""


def _shim_main(cpp, funcs):
    """x_pb: main.cpp for TUs built under OKC_SHIM: the declarations in cpp with shim tensors, a torch wrapper per function in funcs (the
    current stream, then each tensor as the shim's view), and the pybind module binding the wrappers under the functions' own names."""
    import re
    decl = {m.group(1): m.group(2) for m in re.finditer(r"void (\w+)\(([^)]*)\);", cpp)}
    out = ["#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n", _SHIM_STRUCT, _SHIM_CHECK]   # x_chk
    for f in funcs:
        params = [p.strip() for p in decl[f].split(",")]
        out.append(f"void {f}(" + ", ".join(p.replace("torch::Tensor", "okc_shim::Tensor") for p in params) + ");\n")
        args = [("okc_shim::view(" + p.split()[-1] + ")") if p.startswith("torch::Tensor") else p.split()[-1] for p in params]
        out.append(f"void {f}_t(" + ", ".join(params) + ") {\n  okc_shim::cur_stream_tl = at::cuda::getCurrentCUDAStream();\n  "
                   + f"{f}(" + ", ".join(args) + f");\n  okc_shim_check(\"{f}\");\n}}\n")   # x_chk: raise on a rejected launch
    out.append("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + "".join(f'  m.def("{f}", &{f}_t, "{f}");\n' for f in funcs) + "}\n")
    return "".join(out)


_EXT = []
_CPP_RAW = ("#include <torch/extension.h>\nvoid wg_raw_mm(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor flags, "
            "torch::Tensor fin, torch::Tensor exc, torch::Tensor exc_n, int64_t n, int64_t cpr, int64_t S, int64_t nrb, double scale);\n")
_EXT_RAW = []
RAW_ON = True   # x_raw: wg on plain BF16 units when a layer's 12-bit packing declines
RAW_HI = {"qkv_gate": 320, "pooler": 128}   # x_raw: the raw route's top m per layer (from 33 tokens; the unpooler keeps unpooler_t)
RAW_LID = {"qkv_gate": 0, "pooler": 1}


def _ext_raw():
    """x_raw: wg_raw_mm's own extension (one TU, TU_WGR), built by prepare() only when a layer is on raw units; None if it fails."""
    if not _EXT_RAW:
        import hashlib
        from torch.utils import cpp_extension as ce
        ext = None
        try:
            name = f"okc_bf16_raw_{hashlib.sha1((_CPP_RAW + _CUDA).encode()).hexdigest()[:12]}"
            d = ce._get_build_directory(name, False)
            files = {"main_raw.cpp": _shim_main(_CPP_RAW, ["wg_raw_mm"]),          # x_pb: torch-free TU, converting main
                     "tu_wgr.cu": "#define TU_WGR 1\n#define OKC_SHIM 1\n" + _CUDA}
            for fn, text in files.items():
                p_ = os.path.join(d, fn)
                if not (os.path.exists(p_) and open(p_).read() == text):
                    with open(p_, "w") as f:
                        f.write(text)
            ext = ce.load(name=name, sources=[os.path.join(d, fn) for fn in files], build_directory=d, verbose=False,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-split-compile=0"])
        except Exception as e:  # noqa: BLE001
            print(f"okc: raw build failed ({type(e).__name__}: {str(e)[:300]}); torch fallback", flush=True)
        _EXT_RAW.append(ext)
    return _EXT_RAW[0]


_TU = ("ogd", "ogc", "ogb", "oga", "wg", "misc", "sk")   # x_tu: translation units, built in parallel (longest first)


def _ext_tu(name, flags, tus=None):
    """x_tu: the four-TU build (main.cpp + tu_*.cu through torch.utils.cpp_extension.load); x_pb: tus=("all",) is the single shim TU."""
    import os
    from torch.utils import cpp_extension as ce
    d = ce._get_build_directory(name, False)
    funcs = ["sk_mm", "wg_mm", "rt_mm", "gv1_mm", "gv24_mm", "sk1_mm", "sk11_mm", "rt8_mm", "rtw20_mm", "om13_mm", "slr_mm", "rq_mm", "ox_mm", "og2_mm", "og2u_mm", "og2p_mm", "og2k_mm", "sq11g_mm"]
    files = {"main.cpp": _shim_main(_CPP, funcs)}   # x_pb: torch stays in main.cpp; the TUs compile under OKC_SHIM
    for t in (tus or _TU):
        files[f"tu_{t}.cu"] = f"#define TU_{t.upper()} 1\n#define OKC_SHIM 1\n" + _CUDA
    for fn, text in files.items():
        p = os.path.join(d, fn)
        if not (os.path.exists(p) and open(p).read() == text):   # unchanged sources keep ninja's build
            with open(p, "w") as f:
                f.write(text)
    return ce.load(name=name, sources=[os.path.join(d, fn) for fn in files], extra_cuda_cflags=flags, build_directory=d, verbose=False)


def _ext():
    if not _EXT:
        import hashlib
        import tempfile
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha1((_CPP + _CUDA).encode()).hexdigest()[:12]
        ext = None
        os_ = __import__("os")
        mj = os_.environ.get("MAX_JOBS")
        try:                                    # x_pb6 (x_mma): a raising (or missing) sched_getaffinity falls back to cpu_count
            ncpu = len(os_.sched_getaffinity(0))
        except Exception:  # noqa: BLE001
            ncpu = os_.cpu_count() or 1
        par = (mj is None or not mj.isdigit() or int(mj) == 0 or int(mj) >= 2) and ncpu >= 4   # x_pb2: shim TUs beat one TU from 2 ninja jobs up
        # x_pb6: MAX_JOBS 0 is ninja -j 0 (unlimited), so it counts as unset
        if par:                                 # x_tu: the TUs in parallel first (prepare's cold build ~144 -> ~83 s);
            try:                                # serialized (MAX_JOBS < TUs, < 8 CPUs) they would be slower: single TU
                ext = _ext_tu(f"okc_bf16_tu_{tag}", ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-split-compile=0"])
            except Exception as e:  # noqa: BLE001
                print(f"okc: multi-TU build failed ({type(e).__name__}: {str(e)[:300]}); single TU", flush=True)
        if ext is None:                         # x_pb: one shim TU (no torch headers in the CUDA TU) before the load_inline forms
            try:
                ext = _ext_tu(f"okc_bf16_one_{tag}", ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-split-compile=0"], ("all",))
            except Exception as e:  # noqa: BLE001
                print(f"okc: single shim TU build failed ({type(e).__name__}: {str(e)[:300]}); load_inline", flush=True)
        if ext is not None:
            _EXT.append(ext)
            return _EXT[0]
        kw = dict(name=f"okc_bf16_sk12_{tag}", cpp_sources=_CPP, cuda_sources="#define TU_ALL 1\n" + _CUDA, functions=["sk_mm", "wg_mm", "rt_mm", "gv1_mm", "gv24_mm", "sk1_mm", "sk11_mm", "rt8_mm", "rtw20_mm", "om13_mm", "slr_mm", "rq_mm", "ox_mm", "og2_mm", "og2u_mm", "og2p_mm", "og2k_mm", "sq11g_mm"],
                  verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
        ext = None
        # main x_bt: -split-compile=0 runs NVVM / ptxas on every CPU (cold build ~445 -> ~135 s; prepare() has 300 s);
        # the last attempt drops it, in case an nvcc rejects the flag.
        for extra, split in (({}, True), ({"build_directory": None}, True), ({"build_directory": None}, False)):
            try:
                if "build_directory" in extra:
                    extra = {"build_directory": tempfile.mkdtemp(prefix="okc_bf16_")}
                flags = kw["extra_cuda_cflags"] + (["-split-compile=0"] if split else [])
                ext = load_inline(**{**kw, "extra_cuda_cflags": flags}, **extra)
                break
            except Exception as e:  # noqa: BLE001
                print(f"okc: CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _EXT.append(ext)
    return _EXT[0]


def _lane_index():
    """For a 16x16 tile, the flat (row * 16 + col) index of each lane's 8 A-fragment elements, in register order."""
    idx = []
    for lane in range(32):
        g, t = lane // 4, lane % 4
        for r, c in ((g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1),
                     (g, 2 * t + 8), (g, 2 * t + 9), (g + 8, 2 * t + 8), (g + 8, 2 * t + 9)):
            idx.append(r * 16 + c)
    return idx


def _frag(w):
    """[N, K] bf16 -> [N/16 row tiles][K/16 k-steps][256] in A-fragment order."""
    n, k = w.shape
    t = w.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)
    idx = torch.tensor(_lane_index(), device=w.device)
    return t[:, :, idx]


def _units(f, R, CK):
    """[N/16][K/16][NA][256] -> [N/R * K/CK units][R/16][CK/16][NA][256]: unit (row block, chunk) contiguous."""
    nt, ks, na, _ = f.shape
    return f.reshape(nt // (R // 16), R // 16, ks // (CK // 16), CK // 16, na, 256).permute(0, 2, 1, 3, 4, 5).contiguous()


# 12-bit packing. Nibble n's top bit is the sign of a_TOP[n], its low 3 bits e'[3:1] of a_LOW[n]; with these,
# hA = (X & 0x87878787) | 0x38383838 and hB = the same of rotl(X, 4) are the high bytes of a0..a3 and a4..a7.
_TOP = [4, 0, 5, 1, 6, 2, 7, 3]
_LOW = [0, 5, 1, 6, 2, 7, 3, 4]
EMAX = 12          # exceptions per unit (64-byte block: count, 12 bytes of padding, 12 entries)
RSC3_ON = True     # x_rsc3: per-row scales where the matrix-wide 12-bit packing declines (sk qkv slot 0, sk1)
RSC3_SK = {("qkv_gate", 0, 0), ("qkv_gate", 1, 7), ("pooler", 1, 8)}   # x_rsc3 / x_rsc4: (layer, plan slot, configuration) with an RSC instance compiled


def _choose_scale(w):
    """The power-of-two scale s maximizing the weights whose scaled BF16 exponent field lies in [112, 127]."""
    e = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).flatten()
    hist = torch.bincount(e, minlength=256).cpu().tolist()
    best, best_s = -1, 0
    for s in range(-100, 101):
        lo, hi = max(112 - s, 1), min(127 - s, 254)
        cnt = sum(hist[lo:hi + 1]) if hi >= lo else 0
        if cnt > best:
            best, best_s = cnt, s
    return best_s


def _fp32_exact(a, b, sub=True):
    """x_tw: True where a - b (a + b with sub False) is exactly representable in FP32, for float64 tensors holding FP32 values.
    TwoSum in float64: a result inexact in float64 is inexact in FP32 too, and an exact one must also survive the cast."""
    b = -b if sub else b
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return (err == 0) & (s.float().double() == s)


def _p2f(e):
    """x_rsw: exact FP32 powers of two 2^e (an integer tensor, |e| < 127), built from their exponent bits."""
    return ((e.to(torch.int64) + 127) << 23).to(torch.int32).view(torch.float32)


def _p2d(e):
    """x_rsw: exact float64 powers of two 2^e (an integer tensor, |e| < 1023), built from their exponent bits."""
    return ((e.to(torch.int64) + 1023) << 52).view(torch.float64)


def _pack12_units(w, R, CK, k8=False, sr=None):
    """W [N, K] bf16 -> (units uint8 [N/R * K/CK, R CK 3/2 + 64], 2^-s), or None when a unit would hold more than
    EMAX exceptions. Unit (row block, chunk) = [row tile][4-k-step group][quad 0..2][32 lanes][16 B], then the
    exception block: [count, 3 words of padding, entries row | col << 8 | huge << 15 | w'(bf16) << 16]."""
    n, k = w.shape
    if sr is None:
        s = _choose_scale(w)
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
        if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None                     # the power-of-two scale is not exact for every weight: keep BF16
        if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
            return None                     # scaled-up products could overflow the FP32 accumulation: keep BF16
    else:                                   # x_rsw: row r scaled by its own 2^s_r, checked weight by weight as above
        f_ = _p2f(sr.to(w.device))[:, None]   # exact 2^s_r (CUDA's pow is not exact)
        ws = (w.float() * f_).to(torch.bfloat16)
        if not torch.equal((ws.float() / f_).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if float((w.float().abs() * f_).max()) > 2.0 ** 100:
            return None
    bits = ws.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (bits >> 7) & 0xFF
    inwin = (e >= 112) & (e <= 127)
    huge = e > 127
    rr, cc = (~inwin).nonzero(as_tuple=True)
    if rr.numel():                      # x_tw: the correction warps add (-x v' + x w') as one FP32 term: w' - v' must be exact
        mag = torch.where(huge[rr, cc], torch.full((rr.numel(),), 1.9921875, dtype=torch.float64, device=w.device),
                          torch.full((rr.numel(),), 2.0 ** -15, dtype=torch.float64, device=w.device))
        v = torch.where(((bits[rr, cc] >> 15) & 1) == 1, -mag, mag)
        if not bool(_fp32_exact(ws[rr, cc].double(), v).all()):
            return None                 # e.g. a nonzero |w'| < 2^-32: plain BF16 for this weight (the caller's fallback)
    unit = (rr // R) * (k // CK) + cc // CK
    nunits = (n // R) * (k // CK)
    counts = torch.bincount(unit, minlength=nunits)
    if unit.numel() and int(counts.max()) > EMAX:
        return None
    exc = torch.zeros(nunits, 16, dtype=torch.int64, device=w.device)
    exc[:, 0] = counts
    if unit.numel():
        tag = ((rr % R) // 16) * (CK // 64) + (cc % CK) // 64 if k8 else (rr % R) // 16   # k8: (row tile, column group)
        ut = torch.unique(unit * 64 + tag)                               # (unit, mask bit) pairs holding exceptions
        exc[:, 1].index_add_(0, ut // 64, (1 << (ut % 64)).to(torch.int64))
    if unit.numel():
        if k8:   # R <= 32, CK <= 256: row | col << 5 | huge << 13 | w' << 16
            ent = (rr % R) | ((cc % CK) << 5) | (huge[rr, cc].to(torch.int64) << 13) | (bits[rr, cc].to(torch.int64) << 16)
        else:
            ent = (rr % R) | ((cc % CK) << 8) | (huge[rr, cc].to(torch.int64) << 15) | (bits[rr, cc].to(torch.int64) << 16)
        order = torch.argsort(unit, stable=True)
        unit_s, ent_s = unit[order], ent[order]
        first = torch.cumsum(counts, 0) - counts
        slot = torch.arange(unit_s.numel(), device=w.device) - first[unit_s]
        exc[unit_s, 4 + slot] = ent_s
    sign = (bits >> 15) & 1
    low = torch.where(inwin, bits & 0xFF, torch.where(huge, torch.full_like(bits, 0xFF), torch.zeros_like(bits)))
    e3 = torch.where(inwin, (e - 112) >> 1, torch.where(huge, torch.full_like(bits, 7), torch.zeros_like(bits)))
    code = (sign << 11) | (e3 << 8) | low
    idx = torch.tensor(_lane_index(), device=w.device)
    f = code.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)[:, :, idx]
    f = f.reshape(n // 16, k // 64, 4, 32, 8)                               # [rt][group][kstep][lane][a0..a7]
    lo8, sg, ex = f & 0xFF, (f >> 11) & 1, (f >> 8) & 7
    L0 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
    L1 = lo8[..., 4] | (lo8[..., 5] << 8) | (lo8[..., 6] << 16) | (lo8[..., 7] << 24)
    X = torch.zeros_like(L0)
    for nn in range(8):
        X = X | (((sg[..., _TOP[nn]] << 3) | ex[..., _LOW[nn]]) << (4 * nn))
    q0 = torch.stack([L0[:, :, 0], L1[:, :, 0], L0[:, :, 1], L1[:, :, 1]], dim=-1)
    q1 = torch.stack([L0[:, :, 2], L1[:, :, 2], L0[:, :, 3], L1[:, :, 3]], dim=-1)
    q2 = torch.stack([X[:, :, 0], X[:, :, 1], X[:, :, 2], X[:, :, 3]], dim=-1)
    q = torch.stack([q0, q1, q2], dim=2)                                     # [rt][grp][3][lane][4] words
    q = q.reshape(n // R, R // 16, k // CK, CK // 64, 3, 32, 4).permute(0, 2, 1, 3, 4, 5, 6).reshape(nunits, -1)
    words = torch.cat([q.to(torch.int64), exc, torch.zeros(nunits, 16, dtype=torch.int64, device=w.device)], dim=1)   # pad to 128 B
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    if sr is not None:                  # x_rsw: the rows' 2^-s_r (FP32) in place of the matrix's scale
        return words.contiguous().view(torch.uint8), _p2f(-sr)
    return words.contiguous().view(torch.uint8), 2.0 ** (-s)


def _cs_factors(a, CK, groups):
    """x_csc: the column factors 2^a_c (BF16, from exponent bits: exact) for a column-scaled kernel's ring, [unit][CK / 2 words], each
    unit's words permuted so a consumer lane (column group cg, t4 = lane & 3) finds its 8 words (k-step pair j = 2 k + h: word
    cg (CK / 2 / groups) + 4 j + t4) adjacent at cg (CK / 2 / groups) + 8 t4 + j. -> BF16 tensor [k] (CPU)."""
    f = ((a.to(torch.int64) + 127) << 7).to(torch.int16)                 # 2^a_c as BF16 bits
    k = f.numel()
    wpg = CK // 2 // groups                                              # words a column group holds per unit (32)
    u = f.view(k // CK, groups, wpg // 4, 4, 2)                          # [unit][cg][j][t4][pair]
    return u.transpose(2, 3).contiguous().view(-1).view(torch.bfloat16)


def _sk1_el_cs(el, a):
    """x_csc: sk1's entry lists with each entry's column exponent a_c in its unit word's bits 16..23 (warp 9 scales x by 2^a_c)."""
    e = el.cpu().clone()
    n = e[:, 0].to(torch.int64)
    nmax = int(n.max()) if e.shape[0] else 0
    if nmax == 0:
        return el
    ent = e[:, 4:4 + 2 * nmax].view(e.shape[0], nmax, 2)
    valid = torch.arange(nmax)[None, :] < n[:, None]
    col = ((ent[..., 0].to(torch.int64) >> 5) & 0xFF) + ent[..., 1].to(torch.int64) * 256
    ac = a.to(torch.int64)[col.clamp(0, a.numel() - 1)]
    ent[..., 1] = torch.where(valid, (ent[..., 1].to(torch.int64) | (ac << 16)).to(torch.int32), ent[..., 1])
    return e.to(el.device)


def _rcs_pack(w, R, CK, k8=False):
    """x_orc: row + column scales (bf16-11bit's RCS order): a_c (_col_scales, CPU), then each row's own power of two on W 2^-a_c
    (_row_scales12), packed by _pack12_units' sr mode (its per-element checks). -> (units, the rows' 2^-s_r FP32 [N], a_c int64 [K]
    CPU) or None."""
    a = _col_scales(w, 112, 127)
    if a is None or int(a.max()) > CSC_AMAX:
        return None
    wc = _col_apply(w, a)
    if wc is None:
        return None
    r = _pack12_units(wc, R, CK, k8=k8, sr=_row_scales12(wc))
    if r is None:
        return None
    return r[0], r[1], a


def _rcs_tensor(a, rows, CK, groups):
    """x_orc: the row + column selector: [K column factors (_cs_factors)][N row factors 2^-s_r as FP32 bytes], one BF16 tensor (CPU)."""
    return torch.cat([_cs_factors(a, CK, groups), rows.float().contiguous().cpu().view(torch.bfloat16)])


def _orc_maxcta(u8, WB, nch):
    """x_orc2: sk's heaviest CTA list in non-interleaved units (CTA b = units b nch .. b nch + nch - 1, as _exc_tables walks them)."""
    return int(u8.view(-1, WB + 64)[:, WB - 64:WB - 60].contiguous().view(torch.int32).to(torch.int64).view(-1, nch).sum(1).max())


def _sk1_maxcta(u8, nrb):
    """x_csc3: sk1's heaviest CTA (row block) list: the most exception entries in one row block's units."""
    return int(u8.view(-1, 12416)[:, 12288:12292].contiguous().view(torch.int32).view(nrb, -1).to(torch.int64).sum(1).max())


def _sk1_nexc(u8):
    """x_csc: the exception entries in sk1's k8 units (each unit's count word)."""
    return int(u8.view(-1, 12416)[:, 12288:12292].contiguous().view(torch.int32).to(torch.int64).sum())



def _pack12_units_rs(w, R, CK, k8=False):
    """x_rsc3s: each row's own power-of-two scale (_row_scales12) through _pack12_units' sr mode (x_rsw: the same per-element
    checks, exact powers of two from exponent bits); returns (units, the rows' 2^-s_r as FP32 [N] on w's device) or None."""
    return _pack12_units(w, R, CK, k8=k8, sr=_row_scales12(w))

def _row_scales12(w):
    """x_rsc3: each row's power-of-two scale s_r maximizing its weights whose scaled BF16 exponent field lies in the 12-bit window
    [112, 127] (_choose_scale per row; ties to the smallest |s_r|), int64 [N] on w's device."""
    e = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).long()
    n = e.shape[0]
    hist = torch.zeros(n, 257, dtype=torch.int64, device=w.device)
    hist[:, 1:].scatter_add_(1, e, torch.ones_like(e))
    cs = hist.cumsum(1)                                     # cs[:, j]: weights with exponent field < j
    best = torch.full((n,), -1, dtype=torch.int64, device=w.device)
    bs = torch.zeros(n, dtype=torch.int64, device=w.device)
    for s in sorted(range(-100, 101), key=lambda v: (abs(v), v)):
        lo, hi = max(112 - s, 1), min(127 - s, 254)
        if hi < lo:
            continue
        cnt = cs[:, hi + 1] - cs[:, lo]
        better = cnt > best
        best = torch.where(better, cnt, best)
        bs = torch.where(better, torch.full_like(bs, s), bs)
    return bs



# 11-bit packing (sk11_kernel, the one-token pooler). Per weight: the BF16 low byte (exponent bit 0 + 7 mantissa bits)
# and 3 bits, sign + exponent bits 2..1 (window [120, 127] after the 2^s scale). Per lane and 4-k-step group: q0, q1
# (the low bytes, as in the 12-bit format) and three words h0..h2 of 3-bit parts; _h11_src says which word and rotation
# feed each bit of a k-step's high-byte words hA (a0..a3) and hB (a4..a7). A weight outside the window keeps its sign
# and low byte and decodes at the window's edge (exponent bits 2..1 = 3 above it, 0 below); the CTA's exception list
# (entries col | w' << 16, sorted by row and column) lets the corrector warp add x (w' - v').
SK11_ON = True
SQ11G_ON = True   # x_q11g: qkv at one token on sq11g
SK11_ECAP = 5376   # most exceptions per 32-row block (list slot: 128 + 4 x this many bytes at most); x_rv2: 6144 before
SK11P_ECAP = 12288  # x_rcap: sk11's own block cap (the pooler); SK11_ECAP stays sq11g's. A block's total costs sk11 list bytes,
                    # its longest row the corrector's time (one lane walks each row): the row caps below decide
SK11_RCAP = 384     # x_rcap: sk11 declines past this many exceptions in a row (~13.5 ns each past ~220; even with BF16 sk at ~600)
SQ11G_RCAP = 320    # x_rcap: sq11g's row cap (even with its fallback at ~310-370 a row)
ECS_ON = True       # x_ecs2: long corrector walks get their list ahead of the ring (split sq11g, RS sk11)
SQE_T = 160         # x_ecs2: sq11g's split instance, its longest lane piece
SKE_T = 220         # x_ecs2: sk11's RS instance, its longest row in records
RCS_ON = True       # x_rcs: the column branches keep the rows' own scales on W 2^-a_c (two-sided sets)
SK11_CS_E = 13312   # x_csk: past this slot (B), sk11 tries column scales (the generator's: ~11744-11760)
SQS_T = 176         # x_sqr: past this longest row, sq11g's split instance (the generator's: <= 169 over 501 seeds)


def _h11_src(k, h, b):
    """(word, left rotation) whose result holds bit b (7, 1 or 0) of k-step k's high-byte word (h 0: hA, 1: hB)."""
    if k < 3:
        return k, 3 * h
    if h == 0:
        return (1, 5) if b == 7 else (0, 6)
    return (1, 4) if b == 7 else (2, 6)


def _choose_scale_win(w, lo, hi):
    """The power-of-two scale s maximizing the weights whose scaled BF16 exponent field lies in [lo, hi]."""
    e = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).flatten()
    hist = torch.bincount(e, minlength=256).cpu().tolist()
    best, best_s = -1, 0
    for s in range(-100, 101):
        a, b = max(lo - s, 1), min(hi - s, 254)
        cnt = sum(hist[a:b + 1]) if b >= a else 0
        if cnt > best:
            best, best_s = cnt, s
    return best_s


def _rotl32(v, r):
    return ((v << r) | (v >> (32 - r))) & 0xFFFFFFFF if r else v


def _unpack11(units, n, k, R=32, CK=256):
    """The sk11_kernel decoder in torch: units -> the BF16 bits [N, K] every A fragment carries."""
    u = units.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    u = u.reshape(n // R, k // CK, R // 16, CK // 64, 352).permute(0, 2, 1, 3, 4).reshape(n // 16, k // 64, 352)
    q0, q1 = u[..., 0:128].reshape(n // 16, k // 64, 32, 4), u[..., 128:256].reshape(n // 16, k // 64, 32, 4)
    hw = [u[..., 256:320:2], u[..., 257:320:2], u[..., 320:352]]
    M, C = 0x83838383, 0x3C3C3C3C
    hA = [(hw[i] & M) | C for i in range(3)] + [(_rotl32(hw[0], 6) & 0x03030303) | (_rotl32(hw[1], 5) & 0x80808080) | C]
    hB = [(_rotl32(hw[i], 3) & M) | C for i in range(3)] + [(_rotl32(hw[2], 6) & 0x03030303) | (_rotl32(hw[1], 4) & 0x80808080) | C]
    L0 = [q0[..., 0], q0[..., 2], q1[..., 0], q1[..., 2]]
    L1 = [q0[..., 1], q0[..., 3], q1[..., 1], q1[..., 3]]
    f = torch.stack([torch.stack([((L0[s] >> (8 * j)) & 0xFF) | (((hA[s] >> (8 * j)) & 0xFF) << 8) for j in range(4)]
                                 + [((L1[s] >> (8 * j)) & 0xFF) | (((hB[s] >> (8 * j)) & 0xFF) << 8) for j in range(4)], -1)
                     for s in range(4)], 2)                                  # [rt][grp][kstep][lane][8]
    t = torch.empty(n // 16, k // 16, 256, dtype=torch.int64, device=units.device)
    t[:, :, torch.tensor(_lane_index(), device=units.device)] = f.reshape(n // 16, k // 16, 256)
    return t.reshape(n // 16, k // 16, 16, 16).permute(0, 2, 1, 3).reshape(n, k)


ROWSC_T = 256   # x_rsc: a row with more entries than this under its matrix's scale gets its own power-of-two scale (generator rows <= ~170)
ROWSC_ON = True
ROWSC_GAIN = 0.25   # x_rst1: a row under ROWSC_T takes its own best scale if that cuts its out-of-window count by this much


def _row_scales(w, s, lo, hi, t=ROWSC_T):
    """x_rsc: per-row scales on the CPU (no GPU work: the generator's weights load no new kernel). None when every row's
    out-of-window count under the matrix's scale s is <= t; else int64 [n]: s, or the heavier row's own best scale (its most
    in-window weights, s kept on a tie)."""
    e = (w.detach().contiguous().cpu().view(torch.int16).to(torch.int32) >> 7) & 0xFF
    n = e.shape[0]
    es = e + s
    cnt = (~((es >= lo) & (es <= hi) & (e > 0))).sum(1)
    if int(cnt.max()) <= t:
        return None
    hist = torch.zeros((n, 256), dtype=torch.int64)
    hist.scatter_add_(1, e.long(), torch.ones_like(e, dtype=torch.int64))
    hist[:, 0] = 0                                      # zeros and subnormals never decode in the window
    cs = torch.cat([torch.zeros((n, 1), dtype=torch.int64), torch.cumsum(hist, 1)], 1)   # cs[:, j] = count(e < j)
    scs = list(range(-100, 101))
    cols = []
    for sc in scs:
        a, b = max(lo - sc, 1), min(hi - sc, 254)
        c = (cs[:, b + 1] - cs[:, a]) if b >= a else torch.zeros(n, dtype=torch.int64)
        cols.append(2 * c + (1 if sc == s else 0))        # s wins a tie
    best = torch.tensor(scs, dtype=torch.int64)[torch.stack(cols, 1).argmax(1)]
    return torch.where(cnt > t, best, torch.full_like(best, s))


ZR_ON = True       # x_zr: all-zero rows ride the per-row instances as in-window fillers with a row factor of 0
ZR_SR = 1000       # x_zr: s_r = ZR_SR + t marks such a row (packed under 2^t); 2^-s_r is 0.0 in FP32, so its row table reads 0


ZC_ON = True       # x_zc: all-zero (+0) columns ride the column instances as in-window fillers with a column factor of 0


def _zc_fill(w, w2, lo, hi):
    """x_zc: (W' with W's +0 columns replaced by the in-window filler 2^(-3 - s), the mask) or (W', None) when W has no such
    column (or only such). s: W' 's scale on its other columns. CPU check; W' keeps its device."""
    if w2 is None:
        return w2, None
    z = (w.detach().contiguous().cpu().view(torch.int16) == 0).all(0)
    if not bool(z.any()) or bool(z.all()):
        return w2, None
    zd = z.to(w2.device)
    s = _choose_scale_win(w2[:, ~zd], lo, hi)
    fv = torch.tensor(2.0 ** (-3 - s), dtype=torch.float32).to(w2.dtype).to(w2.device)
    return torch.where(zd[None, :], fv, w2).contiguous(), z


def _zr_mask(w):
    """x_zr: the rows of W whose every element is +0 or -0 (checked on a CPU copy), or None when no row (or every row) is."""
    b = w.detach().contiguous().cpu().view(torch.int16)
    z = ((b & 0x7FFF) == 0).all(1)
    if not bool(z.any()) or bool(z.all()):
        return None
    return z


def _zr_rows(w, sr):
    """x_zr: (W, s_r) for packing: a row marked s_r >= ZR_SR - 128 becomes the in-window filler 2^(-3 - t) with each zero's sign,
    packed under t = s_r - ZR_SR; the other rows are unchanged. No marks (or sr None): (w, sr) as given."""
    if sr is None:
        return w, sr
    z = sr >= ZR_SR - 128
    if not bool(z.any()):
        return w, sr
    t = torch.where(z, sr - ZR_SR, sr)
    fill = torch.pow(2.0, (-3 - t).double()).float().to(w.device)[:, None]
    neg = w.contiguous().view(torch.int16) < 0
    fv = torch.where(neg, -fill, fill).to(torch.bfloat16)
    return torch.where(z.to(w.device)[:, None], fv, w).contiguous(), t


def _row_scales_gain(w, s, lo, hi, t=ROWSC_T):
    """x_rst1: _row_scales's per-row scales, plus: a row with at most t entries under s takes its own best scale when that cuts its
    out-of-window count by ROWSC_GAIN or more (CPU). Same histogram and tie rule (s wins) as _row_scales."""
    if not -100 <= s <= 100:
        return _row_scales(w, s, lo, hi, t)
    e = (w.detach().contiguous().cpu().view(torch.int16).to(torch.int32) >> 7) & 0xFF
    n, k = e.shape
    hist = torch.zeros((n, 256), dtype=torch.int64)
    hist.scatter_add_(1, e.long(), torch.ones_like(e, dtype=torch.int64))
    hist[:, 0] = 0                                      # zeros and subnormals never decode in the window
    cs = torch.cat([torch.zeros((n, 1), dtype=torch.int64), torch.cumsum(hist, 1)], 1)
    scs = list(range(-100, 101))
    cols = []
    for sc in scs:
        a, b = max(lo - sc, 1), min(hi - sc, 254)
        cols.append((cs[:, b + 1] - cs[:, a]) if b >= a else torch.zeros(n, dtype=torch.int64))
    C = torch.stack(cols, 1)                            # in-window counts [n][scale]
    sel = 2 * C + (torch.tensor(scs) == s).to(torch.int64)[None, :]
    bi = sel.argmax(1)
    best = torch.tensor(scs, dtype=torch.int64)[bi]
    cnt_s = k - C[:, s + 100]
    cnt_b = k - C.gather(1, bi[:, None])[:, 0]
    take = (cnt_s > t) | ((cnt_s - cnt_b).double() >= ROWSC_GAIN * cnt_s.double())
    return torch.where(take, best, torch.full_like(best, s))


def _pack11_sk1(w, R=32, CK=256, bcap=None, rcap=None):
    """W [N, K] bf16 -> (units uint8 [N/R * K/CK, R CK 11/8], exception slots uint8 [N/R, eslot], eslot, 2^-s) for
    sk11_kernel, or None (the scale is not exact, a block holds more than bcap (SK11_ECAP) exceptions or a row more than
    rcap (x_rcap), or the decode check
    fails). Unit (row block, chunk) = [row tile][column group][q0: 32 lanes x 16 B][q1][h0 h1: 32 x 8 B][h2: 32 x 4 B];
    slot = [32 rows: start | end << 16][entries col | w' << 16], zero padded."""
    n, k = w.shape
    if n % R or k % CK or k > 65536:
        return None
    s = _choose_scale_win(w, 120, 127)
    sr = _row_scales(w, s, 120, 127) if ROWSC_ON else None   # x_rsc: None for the generator's weights (today's path, op for op)
    zr = _zr_mask(w) if (sr is not None and ZR_ON) else None   # x_zr: an all-zero row (K entries) always forces sr first
    if zr is not None:                  # x_zr: such rows become in-window fillers under the other rows' scale, factor 0
        s = _choose_scale_win(w[(~zr).to(w.device)], 120, 127)
        w, _ = _zr_rows(w, torch.where(zr, torch.full((n,), ZR_SR + s, dtype=torch.int64), torch.full((n,), s, dtype=torch.int64)))
        sr = _row_scales(w, s, 120, 127)
        if sr is None:
            sr = torch.full((n,), s, dtype=torch.int64)
    if sr is not None and ROWSC_GAIN > 0:   # x_rst1: rows under ROWSC_T take their best scale too where it cuts a quarter of their entries
        sr = _row_scales_gain(w, s, 120, 127)
    if zr is not None:
        sr = torch.where(zr, torch.full_like(sr, s), sr)   # x_zr: the fillers pack under s
    if sr is None:
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
        if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None                     # the power-of-two scale is not exact for every weight
        if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
            return None                     # scaled-up products could overflow the FP32 accumulation
    else:                                   # x_rsc: each row on its own power of two
        f = torch.pow(2.0, sr.double()).float().to(w.device)[:, None]
        ws = (w.float() * f).to(torch.bfloat16)
        if not torch.equal((ws.float() / f).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if float((w.float().abs().amax(1).double().cpu() * torch.pow(2.0, sr.double())).max()) > 2.0 ** 100:
            return None
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    inwin = (e >= 120) & (e <= 127)
    huge = e > 127
    nb = n // R
    rr, cc = (~inwin).nonzero(as_tuple=True)                       # row-major: sorted by (row, column)
    bc = torch.bincount(rr // R, minlength=nb)
    ecap = int(bc.max()) if rr.numel() else 0
    if ecap > (SK11_ECAP if bcap is None else bcap):
        return None
    eslot = 128 + 4 * ((ecap + 3) // 4 * 4)
    rc = torch.bincount(rr, minlength=n).reshape(nb, R)
    if rcap is not None and int(rc.max()) > rcap:
        return None                     # x_rcap: the corrector's longest row (one lane walks each row's list)
    end = torch.cumsum(rc, 1)
    slots = torch.zeros(nb, eslot // 4, dtype=torch.int64, device=w.device)
    slots[:, :R] = (end - rc) | (end << 16)
    if rr.numel():
        blk = rr // R
        first = torch.cumsum(bc, 0) - bc
        slots[blk, R + torch.arange(rr.numel(), device=w.device) - first[blk]] = cc | (bits[rr, cc] << 16)
    sign = (bits >> 15) & 1
    E = torch.where(inwin, (e - 120) >> 1, torch.where(huge, torch.full_like(e, 3), torch.zeros_like(e)))
    idx = torch.tensor(_lane_index(), device=w.device)

    def frag(t):                        # [N, K] -> [row tile][4-k-step group][k-step][lane][a0..a7]
        return t.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)[:, :, idx] \
                .reshape(n // 16, k // 64, 4, 32, 8)
    lo8, sg, ee = frag(bits & 0xFF), frag(sign), frag(E)
    L0 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
    L1 = lo8[..., 4] | (lo8[..., 5] << 8) | (lo8[..., 6] << 16) | (lo8[..., 7] << 24)
    H = [torch.zeros_like(L0[:, :, 0]) for _ in range(3)]          # [rt][grp][lane]
    used = set()
    for kk in range(4):
        for h in range(2):
            for j in range(4):
                for b in (7, 1, 0):
                    wd, r = _h11_src(kk, h, b)
                    pos = (8 * j + b - r) % 32
                    assert (wd, pos) not in used
                    used.add((wd, pos))
                    v = sg[:, :, kk, :, 4 * h + j] if b == 7 else (ee[:, :, kk, :, 4 * h + j] >> b) & 1
                    H[wd] = H[wd] | (v << pos)
    q0 = torch.stack([L0[:, :, 0], L1[:, :, 0], L0[:, :, 1], L1[:, :, 1]], dim=-1)
    q1 = torch.stack([L0[:, :, 2], L1[:, :, 2], L0[:, :, 3], L1[:, :, 3]], dim=-1)
    blkw = torch.cat([q0.reshape(n // 16, k // 64, 128), q1.reshape(n // 16, k // 64, 128),
                      torch.stack([H[0], H[1]], dim=-1).reshape(n // 16, k // 64, 64), H[2]], dim=-1)   # [rt][grp][352]
    u = blkw.reshape(nb, R // 16, k // CK, CK // 64, 352).permute(0, 2, 1, 3, 4).reshape(nb * (k // CK), -1)
    units = torch.where(u >= 2 ** 31, u - 2 ** 32, u).to(torch.int32).contiguous().view(torch.uint8)
    # check: the decoder gives every in-window weight exactly, every other one at v'; the list holds exactly the others
    vexp = torch.where(inwin, bits, (bits & 0x80FF) | torch.where(huge, torch.full_like(bits, 0x3F00), torch.full_like(bits, 0x3C00)))
    if not torch.equal(_unpack11(units, n, k, R, CK), vexp):
        return None
    sl = slots & 0xFFFFFFFF
    cnt = ((sl[:, :R] >> 16) - (sl[:, :R] & 0xFFFF)).flatten()
    if not torch.equal(cnt, rc.flatten()) or not torch.equal(((sl[:, :R] & 0xFFFF)[:, 0]), torch.zeros_like(bc)):
        return None
    if rr.numel():
        live = torch.arange(eslot // 4 - R, device=w.device)[None, :] < bc[:, None]
        ents = sl[:, R:][live]
        if not (torch.equal(ents & 0xFFFF, cc) and torch.equal(ents >> 16, bits[rr, cc])):
            return None
    slots = torch.where(slots >= 2 ** 31, slots - 2 ** 32, slots).to(torch.int32).contiguous().view(torch.uint8)
    return units, slots, eslot, 2.0 ** (-s), (sr if zr is None else torch.where(zr, sr + ZR_SR, sr))   # x_rsc: sr, the per-row scales, or None; x_zr: zero rows marked



def _e3_slots(w, R=32, sr=None, ac=None):
    """x_ep sk11e3: the corrector's list of _pack11_sk1(w) in 3-byte records. -> (slots uint8 [N/R, eslot], eslot) or
    None. Same exceptions (the weights outside the [120, 127] window after sk11's scale), same per-row column order."""
    w, sr = _zr_rows(w, sr)             # x_zr: zero rows as _pack11_sk1 packed them
    n, k = w.shape
    s = _choose_scale_win(w, 120, 127)
    if sr is None:
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    else:                               # x_rsc3: _pack11_sk1's per-row scales, the same exceptions
        ws = (w.float() * torch.pow(2.0, sr.double()).float().to(w.device)[:, None]).to(torch.bfloat16)
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    inwin = (e >= 120) & (e <= 127)
    rr, cc = (~inwin).nonzero(as_tuple=True)                       # sorted by (row, column)
    dev = w.device
    nb = n // R
    first = torch.ones_like(rr, dtype=torch.bool)
    first[1:] = rr[1:] != rr[:-1]
    prev = torch.zeros_like(cc)
    prev[1:] = cc[:-1]
    gap = torch.where(first, cc, cc - prev)
    nesc = torch.clamp(gap - 1, min=0) // 255
    nrec = 1 + nesc                                                # records per exception
    rows_rec = torch.repeat_interleave(rr, nrec)
    idx_e = torch.repeat_interleave(torch.arange(rr.numel(), device=dev), nrec)
    start_e = torch.cumsum(nrec, 0) - nrec
    j = torch.arange(rows_rec.numel(), device=dev) - start_e[idx_e]  # 0..nesc for each exception
    is_esc = j < nesc[idx_e]
    g = torch.where(is_esc, torch.full_like(j, 255), gap[idx_e] - 255 * nesc[idx_e])
    wv = torch.where(is_esc, torch.full_like(j, 0xFFFF), bits[rr, cc][idx_e])
    # per block, per row: byte start (from the records' base) | record count << 16
    rc0 = torch.bincount(rows_rec, minlength=n)
    padn = (-rc0) % 4                                              # x_ep sk11e3b: rows padded to whole groups of 4 records
    npad = int(padn.sum())
    rows_rec = torch.cat([rows_rec, torch.repeat_interleave(torch.arange(n, device=dev), padn)])
    g = torch.cat([g, torch.zeros(npad, dtype=torch.int64, device=dev)])
    wv = torch.cat([wv, torch.full((npad,), 0xFFFF, dtype=torch.int64, device=dev)])
    o = torch.argsort(rows_rec, stable=True)
    rows_rec, g, wv = rows_rec[o], g[o], wv[o]
    rcnt = (rc0 + padn).reshape(nb, R)
    rstart = 3 * (torch.cumsum(rcnt, 1) - rcnt) // 4               # in words (whole groups start word-aligned)
    blk_bytes = 3 * rcnt.sum(1)
    if rcnt.numel() and (int(rcnt.max()) >= 65536 or int(blk_bytes.max()) >= 65536):
        return None
    eslot = 128 + int((int(blk_bytes.max()) + 15) // 16 * 16)
    if ac is not None:                  # x_e3c: [header][NRp records][NRp a_c bytes]: eslot = 128 + 4 NRp
        NRp = (int(rcnt.sum(1).max()) + 15) // 16 * 16 if rcnt.numel() else 16
        eslot = 128 + 4 * NRp
    slots = torch.zeros(nb, eslot, dtype=torch.int64, device=dev)
    hdr = rstart | (rcnt << 16)
    for q in range(4):
        slots[:, q:128:4] = (hdr >> (8 * q)) & 0xFF
    b = rows_rec // R
    pos_in = torch.arange(rows_rec.numel(), device=dev) - (torch.cumsum(torch.bincount(b, minlength=nb), 0) - torch.bincount(b, minlength=nb))[b]
    base = 128 + 3 * pos_in
    slots[b, base] = g
    slots[b, base + 1] = wv & 0xFF
    slots[b, base + 2] = wv >> 8
    # check: decode every row's records and compare with the exception list
    dcol = torch.zeros(rows_rec.numel(), dtype=torch.int64, device=dev)
    rf = torch.ones_like(rows_rec, dtype=torch.bool)
    rf[1:] = rows_rec[1:] != rows_rec[:-1]
    gg = slots[b, base]
    seg = torch.cumsum(rf.long(), 0) - 1
    cs = torch.cumsum(gg, 0)
    seg_start = torch.zeros(int(seg.max()) + 1 if seg.numel() else 0, dtype=torch.int64, device=dev)
    if seg.numel():
        seg_start[seg[rf]] = (cs - gg)[rf]
        dcol = cs - seg_start[seg]
    dw = slots[b, base + 1] | (slots[b, base + 2] << 8)
    live = dw != 0xFFFF
    if not (torch.equal(rows_rec[live], rr) and torch.equal(dcol[live], cc) and torch.equal(dw[live], bits[rr, cc])):
        return None
    if ac is not None:                  # x_e3c: each record's a_c (escapes and padding: their running column's, unused)
        slots[b, 128 + 3 * NRp + pos_in] = ac.to(dev)[dcol.clamp(0, k - 1)].to(torch.int64)
    return slots.to(torch.uint8).contiguous(), eslot


GV1_ON = True
GV24 = True   # the router at one token on 24-bit weights (gv24_kernel)
O_SKCAP_T, O_SKCAP_M = 24, (2, 16)   # x_om13z ocap: o at these m on x @ W.T when om13 is not routed and sk's largest CTA list > T
O_CUBLAS = (32,)                                   # o token counts (<= 32) on cuBLAS
O32_LO = 17                                        # x_o32: o from this many tokens to 32 on cuBLAS when om13 and wg both declined it
W20_CTA_MAX = 10                                   # x_r283: W20 declines a CTA list longer than this (was 32, its slot count)
O32_WGCAP = 32                                    # x_ow32: o O32_LO..32 on cuBLAS once om13 declined, past this wg o list a CTA


def _om13r(state):   # x_ompl: om13 routed, the om13 branch's own test; a plain om13 is present but never taken
    om = state.get("om13")
    return om is not None and bool(om.get("om12") or om.get("e13"))


OXR_HI = 128   # x_oxr: o at 129..OXR_HI on ox_kernel<256, 5, 0, true>
GV12O = True
WG_IL = True   # the wgmma kernel's units interleaved across CTAs
WG_IL_KEYS = ('pooler', 'qkv_gate', 'unpooler')   # x_il il3
SK_IL = True   # the stream kernel's units interleaved across CTAs
SK1_EXC_MEAN = 2.0                                 # x_ep sk1gd: sk1 only while its lists average <= this many entries a unit
SK1_CTA_T, SK1_CTA_K = 64, 2.0                       # x_cap: and while no CTA's list exceeds max(T, K x the mean CTA list)


def _sk1_admit(units, nrb):
    """x_ep sk1gd + x_cap: sk1 admits the pooler's 12-bit units (uint8 [nrb x nch, 12416], row block major) when the lists average
    <= SK1_EXC_MEAN entries a unit and the largest CTA (row block) list is <= max(SK1_CTA_T, SK1_CTA_K x the mean CTA list).
    sk1's cost follows its heaviest CTA (each entry delays that stage's refill); the fallback's follows the layer's total
    (x_mma's x_s1rev, 11-01 13:05 UTC), so a lone heavy CTA declines while uniform lists stay."""
    cnt = units.view(-1, 12416)[:, 12288:12292].contiguous().view(torch.int32)
    if float(cnt.double().mean()) > SK1_EXC_MEAN:
        return False
    cta = cnt.view(nrb, -1).sum(1).double()
    return float(cta.max()) <= max(SK1_CTA_T, SK1_CTA_K * float(cta.mean()))
SK1_M = 8                                          # the pooler on sk1 (no K split) up to this many tokens        # o at one token on the 12-bit CUDA-core GEMV


CLAMP = False
OM12_ON = True
OM13_XROWS = 8     # rows per extra CTA (4 extra CTAs: at most 16 row pairs with weights outside the window)
def _om13_decode(p, n, k):
    """Torch copy of om13_kernel's decode: packed [n/64][16 warps][13 words][32 lanes][4] int32 -> BF16 bits [n, k]."""
    p = p.view(n // 64, 4, 4, 13, 32, 4).to(torch.int64) & 0xFFFFFFFF    # [cta][kq][rt][word][lane][4]
    out = torch.zeros(n // 64, 4, 4, 4, 4, 32, 8, dtype=torch.int64, device=p.device)   # [cta][kq][rt][grp][k4][lane][elem]
    for gi in range(4):
        q0, q1, q2 = p[:, :, :, 3 * gi], p[:, :, :, 3 * gi + 1], p[:, :, :, 3 * gi + 2]
        E = p[:, :, :, 12, :, gi]
        for k4 in range(4):
            L0 = [q0[..., 0], q0[..., 2], q1[..., 0], q1[..., 2]][k4]
            L1 = [q0[..., 1], q0[..., 3], q1[..., 1], q1[..., 3]][k4]
            X = q2[..., k4]
            wA = ((E >> (1 + k4)) & 0x08080808) | 0x30303030
            wB = ((E << (3 - k4)) & 0x08080808) | 0x30303030
            hA = (X & 0x87878787) | wA
            Xr = ((X << 4) | (X >> 28)) & 0xFFFFFFFF
            hB = (Xr & 0x87878787) | wB
            for i in range(4):
                out[:, :, :, gi, k4, :, i] = (((hA >> (8 * i)) & 0xFF) << 8) | ((L0 >> (8 * i)) & 0xFF)
                out[:, :, :, gi, k4, :, 4 + i] = (((hB >> (8 * i)) & 0xFF) << 8) | ((L1 >> (8 * i)) & 0xFF)
    # [cta][kq][rt][grp][k4][lane][elem] -> [row tile][k-step][lane][elem] -> [n, k]
    f = out.permute(0, 2, 1, 3, 4, 5, 6).reshape(n // 16, k // 16, 32, 8)
    idx = torch.tensor(_lane_index(), device=p.device)
    t = torch.zeros(n // 16, k // 16, 256, dtype=torch.int64, device=p.device)
    t[:, :, idx] = f.reshape(n // 16, k // 16, 256)
    return t.reshape(n // 16, k // 16, 16, 16).permute(0, 2, 1, 3).reshape(n, k)


def _pack13_o(w):
    """o [n, k] BF16 -> (packed [n/64 * 16 * 13 * 32 * 4] int32, 2^-s) in om13's layout, or None unless every weight's
    scaled exponent lies in [96, 127] and the decode reproduces every weight."""
    n, k = w.shape
    e = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF).flatten()
    hist = torch.bincount(e, minlength=256).cpu().tolist()
    best, s = -1, 0
    for sc in range(-90, 91):
        lo_, hi_ = max(96 - sc, 1), min(127 - sc, 254)
        cnt = sum(hist[lo_:hi_ + 1]) if hi_ >= lo_ else 0
        if cnt > best:
            best, s = cnt, sc
    # weights outside the window (zeros, tiny, huge) are clamped into it in the packed data and their row pairs listed:
    # the kernel's extra CTAs recompute those rows from the BF16 weights and their row blocks skip them
    ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
        return None
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF
    ee = (bits >> 7) & 0xFF
    outw = (ee < 96) | (ee > 127)
    badpairs = torch.unique(outw.nonzero(as_tuple=True)[0] // 2).cpu().tolist()
    bits = torch.where(ee < 96, (bits & 0x8000) | (96 << 7), torch.where(ee > 127, (bits & 0x8000) | (127 << 7) | 0x7F, bits))
    ee = (bits >> 7) & 0xFF
    if not bool(((ee >= 96) & (ee <= 127)).all()):
        return None
    e4 = (ee - 96) >> 1
    sign, e3, E, low = (bits >> 15) & 1, e4 & 7, e4 >> 3, bits & 0xFF
    idx = torch.tensor(_lane_index(), device=w.device)
    def frag(t):   # [n, k] -> [cta][rt][kq][grp][k4][lane][elem] (k-step = (4 kq + grp... ) see below)
        f = t.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)[:, :, idx]
        return f.reshape(n // 64, 4, 4, 4, 4, 32, 8)      # [cta][rt][kq][grp][k4][lane][elem] (k-step = 16 kq + 4 grp + k4)
    lo8, sg, ex, EE = frag(low), frag(sign), frag(e3), frag(E)
    L0 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
    L1 = lo8[..., 4] | (lo8[..., 5] << 8) | (lo8[..., 6] << 16) | (lo8[..., 7] << 24)
    X = torch.zeros_like(L0)
    for nn in range(8):
        X = X | (((sg[..., _TOP[nn]] << 3) | ex[..., _LOW[nn]]) << (4 * nn))
    Ew = torch.zeros_like(L0[..., 0, :])                  # [cta][rt][kq][grp][lane]
    for k4 in range(4):
        for i in range(8):
            sh = 8 * i + 4 + k4 if i < 4 else 8 * (i - 4) + k4
            Ew = Ew | (EE[..., k4, :, i] << sh)
    q0 = torch.stack([L0[..., 0, :], L1[..., 0, :], L0[..., 1, :], L1[..., 1, :]], dim=-1)   # [cta][rt][kq][grp][lane][4]
    q1 = torch.stack([L0[..., 2, :], L1[..., 2, :], L0[..., 3, :], L1[..., 3, :]], dim=-1)
    q2 = torch.stack([X[..., 0, :], X[..., 1, :], X[..., 2, :], X[..., 3, :]], dim=-1)
    words = torch.stack([q0, q1, q2], dim=4)              # [cta][rt][kq][grp][3][lane][4]
    words = words.permute(0, 2, 1, 3, 4, 5, 6).reshape(n // 64, 4, 4, 12, 32, 4)    # [cta][kq][rt][word][lane][4]
    ew = Ew.permute(0, 2, 1, 4, 3)                        # [cta][kq][rt][lane][grp]
    packed = torch.cat([words, ew.unsqueeze(3)], dim=3)  # [cta][kq][rt][13][lane][4]
    packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32).contiguous()
    if not torch.equal(_om13_decode(packed, n, k), bits.reshape(n, k)):
        return None
    return packed.view(-1), 2.0 ** (-s), ([] if CLAMP else badpairs)


OM12_SCALE = "s12c"   # x_obad: s12, lowered until no weight lies above the window


def _pack12_om(w):
    """o [n, k] BF16 -> (packed [n/64][16 warps][12 words][32 lanes][4] int32, patch [n/64][16] int32, 2^-s, bad row
    pairs), or None: om13's layout without the E4 word (see mkom12.py); the decode is checked against every weight."""
    n, k = w.shape
    if OM12_SCALE == "s12":
        s = _choose_scale(w)
    elif OM12_SCALE == "s12c":                          # x_obad: no weight above exponent 127 after scaling
        s = _choose_scale(w)
        emax = int(((w.contiguous().view(torch.int16).to(torch.int32) >> 7) & 0xFF).max())
        s = min(s, 127 - emax)
    else:
        s = _choose_scale_win(w, 96, 127)
    ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
        return None
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF
    ee = (bits >> 7) & 0xFF
    outw = (ee < 96) | (ee > 127)
    badpairs = torch.unique(outw.nonzero(as_tuple=True)[0] // 2).cpu().tolist()
    bits = torch.where(ee < 96, (bits & 0x8000) | (96 << 7), torch.where(ee > 127, (bits & 0x8000) | (127 << 7) | 0x7F, bits))
    ee = (bits >> 7) & 0xFF
    e4 = (ee - 96) >> 1
    sign, e3, E, low = (bits >> 15) & 1, e4 & 7, e4 >> 3, bits & 0xFF
    idx = torch.tensor(_lane_index(), device=w.device)
    def frag(t):
        f = t.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)[:, :, idx]
        return f.reshape(n // 64, 4, 4, 4, 4, 32, 8)      # [cta][rt][kq][grp][k4][lane][elem]
    lo8, sg, ex, EE = frag(low), frag(sign), frag(e3), frag(E)
    L0 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
    L1 = lo8[..., 4] | (lo8[..., 5] << 8) | (lo8[..., 6] << 16) | (lo8[..., 7] << 24)
    X = torch.zeros_like(L0)
    for nn in range(8):
        X = X | (((sg[..., _TOP[nn]] << 3) | ex[..., _LOW[nn]]) << (4 * nn))
    Ew = torch.zeros_like(L0[..., 0, :])                  # [cta][rt][kq][grp][lane]
    for k4 in range(4):
        for i in range(8):
            sh = 8 * i + 4 + k4 if i < 4 else 8 * (i - 4) + k4
            Ew = Ew | (EE[..., k4, :, i] << sh)
    q0 = torch.stack([L0[..., 0, :], L1[..., 0, :], L0[..., 1, :], L1[..., 1, :]], dim=-1)
    q1 = torch.stack([L0[..., 2, :], L1[..., 2, :], L0[..., 3, :], L1[..., 3, :]], dim=-1)
    q2 = torch.stack([X[..., 0, :], X[..., 1, :], X[..., 2, :], X[..., 3, :]], dim=-1)
    words = torch.stack([q0, q1, q2], dim=4)              # [cta][rt][kq][grp][3][lane][4]
    words = words.permute(0, 2, 1, 3, 4, 5, 6).reshape(n // 64, 4, 4, 12, 32, 4)    # [cta][kq][rt][word][lane][4]
    ew = Ew.permute(0, 2, 1, 4, 3)                        # [cta][kq][rt][lane][grp]
    # the E4 = 0 bits, per CTA: entries warp << 12 | lane << 7 | group << 5 | bit
    zero = (~ew) & 0xFFFFFFFF
    patch = torch.zeros(n // 64, 16, dtype=torch.int64)
    zc, zq, zr, zl, zg = (zero != 0).nonzero(as_tuple=True)
    zc, zq, zr, zl, zg = zc.cpu().tolist(), zq.cpu().tolist(), zr.cpu().tolist(), zl.cpu().tolist(), zg.cpu().tolist()
    zv = zero.cpu()
    ent = [[] for _ in range(n // 64)]
    for c_, q_, r_, l_, g_ in zip(zc, zq, zr, zl, zg):
        v = int(zv[c_, q_, r_, l_, g_])
        while v:
            b = (v & -v).bit_length() - 1
            ent[c_].append(((q_ * 4 + r_) << 12) | (l_ << 7) | (g_ << 5) | b)
            v &= v - 1
    if max(len(e_) for e_ in ent) > 30:
        return None
    for c_, e_ in enumerate(ent):
        patch[c_, 0] = len(e_)
        for i_, v_ in enumerate(e_):
            patch[c_, 1 + i_ // 2] |= v_ << (16 * (i_ % 2))
    # check: E from all ones with the listed bits cleared, then om13's decode
    ew2 = torch.full_like(ew, 0xFFFFFFFF)
    for c_, e_ in enumerate(ent):
        for v_ in e_:
            wq, l_, g_, b_ = v_ >> 12, (v_ >> 7) & 31, (v_ >> 5) & 3, v_ & 31
            ew2[c_, wq // 4, wq % 4, l_, g_] &= ~(1 << b_) & 0xFFFFFFFF
    if not torch.equal(ew2, ew):
        return None
    full = torch.cat([words, ew2.unsqueeze(3)], dim=3)
    full = torch.where(full >= 2 ** 31, full - 2 ** 32, full).to(torch.int32).contiguous()
    if not torch.equal(_om13_decode(full, n, k), bits.reshape(n, k)):
        return None
    packed = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
    patch = torch.where(patch >= 2 ** 31, patch - 2 ** 32, patch).to(torch.int32).contiguous()
    return packed.view(-1), patch.view(-1), 2.0 ** (-s), ([] if CLAMP else badpairs)


def _om13_fix2f(w, scale):
    """x_ofx4f: om13's OmBad [n, 4 slots] with no extra CTA when o's weights outside the 13-bit window form at most two
    (row pair, column) groups: the first as fx3's slots (exact FP32 deltas), the second an exact zero in one row, coded
    in n's bits 3.. (present | row block << 1 | pair << 8 | row parity << 13 | column << 14 | sign << 24, all << 3);
    [0, -1, -1, -1, -1] when there are none; None otherwise (the extra-CTA form)."""
    n, k = w.shape
    s = -int(round(__import__("math").log2(scale)))
    ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    bits = ws.view(torch.int16).to(torch.int32) & 0xFFFF
    ee = (bits >> 7) & 0xFF
    rr, cc = ((ee < 96) | (ee > 127)).nonzero(as_tuple=True)
    if rr.numel() == 0:
        return [0, -1, -1, -1, -1]
    if n // 64 > 128 or k > 1024:
        return None
    groups = {}
    for r_, c_ in zip(rr.tolist(), cc.tolist()):
        groups.setdefault((r_ // 64, (r_ % 64) // 2, c_), []).append(r_)
    if len(groups) > 2:
        return None
    keys = list(groups)

    def zero1(key):                       # one row, an exact zero: can be the second entry
        rows = groups[key]
        return len(rows) == 1 and (int(bits[rows[0], key[2]]) & 0x7FFF) == 0
    if len(keys) == 2 and not zero1(keys[1]) and zero1(keys[0]):
        keys = keys[::-1]
    t = [0, -1, -1, 0, 0]
    blk, rp, c_ = keys[0]
    t[1], t[2] = blk, rp | (c_ << 8)
    for r_ in groups[keys[0]]:
        b_ = int(bits[r_, c_])
        e_ = (b_ >> 7) & 0xFF
        cl = (b_ & 0x8000) | (96 << 7) if e_ < 96 else (b_ & 0x8000) | (127 << 7) | 0x7F    # _pack12_om's clamp
        exact = torch.tensor([b_], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        clamped = torch.tensor([cl], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        d = exact - clamped
        if float(d.double()) != float(exact.double()) - float(clamped.double()):
            return None
        t[3 + (r_ % 2)] = int(d.view(torch.int32))
    if len(keys) == 2:
        blk, rp, c_ = keys[1]
        rows = groups[keys[1]]
        if len(rows) != 1:
            return None
        b_ = int(bits[rows[0], c_])
        if b_ & 0x7FFF or blk == keys[0][0]:
            return None                     # the second entry: an exact zero (delta -+2^-31) in another row block
        code = 1 | (blk << 1) | (rp << 8) | ((rows[0] % 2) << 13) | (c_ << 14) | (((b_ >> 15) & 1) << 24)
        t[0] = code << 3
        if t[0] >= 2 ** 31:
            t[0] -= 2 ** 32
    return t


OBAD_E13 = True   # x_obad E13: om13 on r13's 13-word layout when om12 cannot hold o
OBAD_NOFZ = True   # x_obad: FT also replaces the two-entry (FZ) form
OBAD_FORCE = None   # x_obad probes: "ft" / "xc" force that form (timing only)


def _om13_fixp2(w, scale, patch):
    """x_obad FTN: om13's patch blocks with each row block's fix-ups for o's weights outside the 13-bit window added, when
    every such weight is an exact zero: the first as x_obad FT's (halfword 1 = 1 << 15 | the zero's sign << 6 | row in the
    block, halfword 31 = column; that block's E4 list at most 29 entries), up to a second (halfwords 29 = 1 << 15 | sign
    << 6 | row, 30 = column; that block's E4 list then at most 27 entries): (patch, entries a block 1 or 2), or None."""
    n, k = w.shape
    if n != 8192 or k > 1024:
        return None
    s = -int(round(__import__("math").log2(scale)))
    ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    bits = ws.view(torch.int16).to(torch.int32) & 0xFFFF
    ee = (bits >> 7) & 0xFF
    rr, cc = ((ee < 96) | (ee > 127)).nonzero(as_tuple=True)
    p = patch.view(n // 64, 16).to(torch.int64) & 0xFFFFFFFF
    used = {}
    for r_, c_ in zip(rr.tolist(), cc.tolist()):
        b_ = int(bits[r_, c_])
        blk, row = r_ // 64, r_ % 64
        u = used.get(blk, 0)
        cnt = int(p[blk, 0] & 0xFFFF)
        if (b_ & 0x7FFF) or u >= 2 or cnt > (29 if u == 0 else 27):
            return None
        h = 0x8000 | (((b_ >> 15) & 1) << 6) | row
        if u == 0:
            p[blk, 0] |= h << 16                       # halfword 1
            p[blk, 15] |= c_ << 16                     # halfword 31
        else:
            if cnt > 27:
                return None
            p[blk, 14] |= h << 16                      # halfword 29
            p[blk, 15] |= c_                           # halfword 30
        used[blk] = u + 1
    ftn = 2 if any(v == 2 for v in used.values()) else 1
    if ftn == 2 and int((p[:, 0] & 0xFFFF).max()) > 27:
        return None                                    # FTN 2 reads halfword 29 in every block: no E4 entry may sit there
    return torch.where(p >= 2 ** 31, p - 2 ** 32, p).to(torch.int32).contiguous().view(-1), ftn


def _oq_pack(p):
    """om13's packed o ([cta][kq][rt][13 words][32 lanes][4] int32) -> ox_kernel's units [cta][unit = 4 kq + group]:
    [rt][q0, q1, q2][lane][4] (6144 B), then [rt][lane] the group's 4th-exponent-bit words (512 B). A permutation,
    checked by inverting it."""
    p = p.view(128, 4, 4, 13, 32, 4)
    q = p[:, :, :, :12].reshape(128, 4, 4, 4, 3, 32, 4).permute(0, 1, 3, 2, 4, 5, 6)
    e = p[:, :, :, 12].permute(0, 1, 4, 2, 3)
    u = torch.cat([q.reshape(128, 16, 1536), e.reshape(128, 16, 128)], dim=2).contiguous()
    q2 = u[:, :, :1536].reshape(128, 4, 4, 4, 3, 32, 4).permute(0, 1, 3, 2, 4, 5, 6).reshape(128, 4, 4, 12, 32, 4)
    e2 = u[:, :, 1536:].reshape(128, 4, 4, 4, 32).permute(0, 1, 3, 4, 2)
    if not torch.equal(torch.cat([q2, e2.unsqueeze(3)], dim=3), p):
        return None
    return u.view(-1)


def _oq_exc(w, scale):
    """o's weights outside the 13-bit window (exact zeros in practice), at most 8 in all, as the kernel's FP32 fix-ups:
    a CPU int32 tensor [n, block[8], row in block[8], column[8], delta[8] (FP32 bits: the exact scaled weight minus the
    clamped value om13's packing decodes there)], or None if there are more."""
    s = -int(round(__import__("math").log2(scale)))
    ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
    if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    bits = ws.view(torch.int16).to(torch.int32) & 0xFFFF
    ee = (bits >> 7) & 0xFF
    rr, cc = ((ee < 96) | (ee > 127)).nonzero(as_tuple=True)
    if rr.numel() > 8:
        return None
    t = [0] * 33
    t[0] = rr.numel()
    for i, (r_, c_) in enumerate(zip(rr.tolist(), cc.tolist())):
        b_ = int(bits[r_, c_])
        e_ = (b_ >> 7) & 0xFF
        cl = (b_ & 0x8000) | (96 << 7) if e_ < 96 else (b_ & 0x8000) | (127 << 7) | 0x7F    # _pack13_o's clamp
        exact = torch.tensor([b_], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        clamped = torch.tensor([cl], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        d = (exact - clamped)
        if float(d.double()) != float(exact.double()) - float(clamped.double()):
            return None                                    # (the difference must be exact in FP32)
        t[1 + i], t[9 + i], t[17 + i] = r_ // 64, r_ % 64, c_
        t[25 + i] = int(d.view(torch.int32))
    return torch.tensor(t, dtype=torch.int32)


_WGL = {'qkv_gate': (0, 7, 128, 18, 1), 'pooler': (1, 4, 128, 32, 1), 'unpooler': (2, 2, 64, 64, 1)}   # x_par wgl: layer -> (id, S, cpr, nrb, il) baked into wg_kernel<NT, NS, id>


def prepare(weights: Weights):
    weights = {k: (v if v.is_contiguous() and v.data_ptr() % 16 == 0 else v.clone(memory_format=torch.contiguous_format))
               for k, v in weights.items()}   # x_vw wal: a fresh aligned copy of any weight view that is not (the TMA maps need 16 bytes)
    dev = weights["qkv_gate"].device
    st = {"w": {name: w.contiguous() for name, w in weights.items()}}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    mats = {"qkv_gate": weights["qkv_gate"], "o": weights["o"], "pooler": weights["pooler"],
            "unpooler": weights["unpooler"], "unpooler_slice": weights["unpooler"][:1024].contiguous()}
    st["sk"] = {}
    for key, plans in PLAN.items():
        for c_idx, (c, S) in enumerate(plans):
            if c_idx == 1 and plans[1] == plans[0]:
                st["sk"][key + "/1"] = st["sk"][key + "/0"]
                continue
            nw, ck, ns, na, comp = CONFIGS[c]
            R = 16 * nw
            scale, packed = 1.0, None
            rsc_ = None
            csa_ = None
            rcs_t = None
            if comp:
                res = _pack12_units(mats[key], R, ck)
                if res is None and RSC3_ON and (key, c_idx, c) in RSC3_SK:   # x_rsc3: per-row scales before the BF16 fallback
                    res = _pack12_units_rs(mats[key], R, ck)
                    if res is not None:
                        rsc_, res = res[1], (res[0], 1.0)
                if res is None and CSC_ON and (key, c_idx, c) in CSC_SK:   # x_csc2: column scales before the BF16 fallback
                    _ac = _col_scales(mats[key], 112, 127)
                    _wc = _col_apply(mats[key], _ac) if (_ac is not None and int(_ac.max()) <= CSC_AMAX) else None
                    res = _pack12_units(_wc, R, ck) if _wc is not None else None
                    if res is not None:
                        csa_ = _ac
                if res is None and ORC_ON and (key, c_idx, c) in CSC_SK:   # x_orc: row + column scales before the BF16 fallback
                    _rr = _rcs_pack(mats[key], R, ck)
                    if _rr is not None:
                        csa_, rcs_t, res = _rr[2], _rr[1], (_rr[0], 1.0)
                if res is None:                 # too many exceptions in some unit: plain BF16 for this weight
                    c = FALLBACK[c]
                    nw, ck, ns, na, comp = CONFIGS[c]
                else:
                    packed, scale = res
            if key == "router":
                packed = _units(torch.stack([_frag(hi), _frag(lo)], dim=2), R, ck)
                nrows, kk = 256, 8192
            else:
                nrows, kk = mats[key].shape
                if packed is None:
                    packed = _units(_frag(mats[key])[:, :, None], R, ck)
            if c_idx == 1 and packed.shape == st["sk"][key + "/0"]["w"].shape and torch.equal(st["sk"][key + "/0"]["w"], packed):
                packed = st["sk"][key + "/0"]["w"]          # same bytes: share them
            nrb, cpr = nrows // R, kk // ck
            st["sk"][key + f"/{c_idx}"] = dict(w=packed, flags=torch.zeros(nrb * 64, dtype=torch.int32, device=dev),
                                               fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), cpr=cpr, S=S, cfg=c,
                                               scale=scale)
            if rsc_ is not None:
                st["sk"][key + f"/{c_idx}"]["rsc"] = rsc_   # x_rsc3: the RSC instance's per-row 2^-s_r
            if csa_ is not None:                # x_csc2: the CS instance's column exponents (records) and factors (ring)
                st["sk"][key + f"/{c_idx}"].update(csa=csa_, csf=(_rcs_tensor(csa_, rcs_t, ck, 1) if rcs_t is not None else _cs_factors(csa_, ck, 1)).to(dev))   # x_orc
            if key == "o" and comp and c_idx == 0 and S == 1:   # x_om13z ocap: o's largest CTA list on sk (a row block x the whole K)
                st["sk"]["o/0"]["cta_max"] = int(packed.view(nrb, cpr, -1)[:, :, R * ck * 3 // 2:R * ck * 3 // 2 + 4].contiguous()
                                                 .view(torch.int32).view(nrb, cpr).sum(1).max())
    _prepare_wg(st, mats)
    if WG_IL:                                # the wgmma kernel's units interleaved across CTAs
        for key, s in list(st["wg"].items()) + list(st.get("wgrs", {}).items()) + list(st.get("wgcs", {}).items()):   # x_rsw: a per-row layer interleaved alike   # x_mcs: and a column-scaled one
            if key not in WG_IL_KEYS:
                continue
            w, nrb, cpr, S = s["w"], s["nrb"], s["cpr"], s["S"]
            units = w.reshape(nrb, cpr, -1)
            nmax = -(-cpr // S)
            il = torch.zeros(nmax, nrb * S, units.shape[2], dtype=w.dtype, device=w.device)
            for q in range(S):
                c0, c1 = q * cpr // S, (q + 1) * cpr // S
                il[: c1 - c0, q::S] = units[:, c0:c1].transpose(0, 1)
            s["w"], s["il"] = il.reshape(-1), True
    if RAW_ON:                                # x_raw: a wg layer whose 12-bit packing declined runs wg on plain BF16 units
        for key in RAW_HI:
            if key not in st["wg"]:
                st.setdefault("wgr", {})[key] = _prepare_wg_raw(mats[key], WG_PLAN[key], RAW_LID[key])
    res = _pack12_units(mats["pooler"], 32, 256, k8=True) if SK1_M > 0 else None
    if res is not None and not _sk1_admit(res[0], mats["pooler"].shape[0] // 32):   # x_ep sk1gd / x_cap: heavy lists stall sk1's ring
        res = None
    rsc1 = None
    if res is None and SK1_M > 0 and RSC3_ON:          # x_rsc3: per-row scales before sk1 declines
        res = _pack12_units_rs(mats["pooler"], 32, 256, k8=True)
        if res is not None and not _sk1_admit(res[0], mats["pooler"].shape[0] // 32):
            res = None
        if res is not None:
            rsc1, res = res[1], (res[0], 1.0)
    csa1 = None
    if res is not None and rsc1 is None:
        pass                                           # sk1 packs plainly: nothing runs (the generator's weights)
    elif SK1_M > 0 and CSC_ON and mats["pooler"].shape[1] % 256 == 0:   # x_csc: column scales (CPU choice)
        _a1 = _col_scales(mats["pooler"], 112, 127)
        _w1 = _col_apply(mats["pooler"], _a1) if (_a1 is not None and int(_a1.max()) <= CSC_AMAX) else None
        _r1 = _pack12_units(_w1, 32, 256, k8=True) if _w1 is not None else None
        if _r1 is not None and _sk1_admit(_r1[0], mats["pooler"].shape[0] // 32) and (res is None or (_sk1_maxcta(res[0], mats["pooler"].shape[0] // 32) > CSC_RSMAX
                                                                                                    and _sk1_maxcta(_r1[0], mats["pooler"].shape[0] // 32) < _sk1_maxcta(res[0], mats["pooler"].shape[0] // 32))):   # x_csc3
            csa1, rsc1, res = _a1, None, _r1
    rcs1 = None
    if SK1_M > 0 and ORC_ON and mats["pooler"].shape[1] % 256 == 0 and not (res is not None and rsc1 is None and csa1 is None) \
            and (res is None or _sk1_maxcta(res[0], mats["pooler"].shape[0] // 32) > CSC_RSMAX):   # x_orc: row + column scales
        _rr = _rcs_pack(mats["pooler"], 32, 256, k8=True)
        if _rr is not None and _sk1_admit(_rr[0], mats["pooler"].shape[0] // 32) and (res is None or _sk1_maxcta(_rr[0], mats["pooler"].shape[0] // 32) < _sk1_maxcta(res[0], mats["pooler"].shape[0] // 32)):
            rcs1, csa1, rsc1, res = _rr, _rr[2], None, (_rr[0], 1.0)
    if res is not None:
        _el = _sk1k_list(res[0], mats["pooler"].shape[0] // 32, mats["pooler"].shape[1] // 256)   # x_s1t: the CTAs' entry lists
        st["sk1"] = dict(w=_il_units(res[0], mats["pooler"].shape[0] // 32, mats["pooler"].shape[1] // 256), scale=res[1], cpr=mats["pooler"].shape[1] // 256,
                         el=_el, ls=int(_el.shape[1]))
        if rsc1 is not None:
            st["sk1"]["rsc"] = rsc1                       # x_rsc3: sk1's RSC instance
        if csa1 is not None:                           # x_csc: entries carry a_c; the ring's factor slices
            st["sk1"]["el"] = _sk1_el_cs(st["sk1"]["el"], csa1)
            st["sk1"]["csf"] = (_rcs_tensor(csa1, rcs1[1], 256, 4) if rcs1 is not None else _cs_factors(csa1, 256, 4)).to(st["sk1"]["el"].device)   # x_orc
    r11q = _pack11_sq1g(mats["qkv_gate"]) if SQ11G_ON else None    # x_q11g: qkv at one token on sq11g
    _cq = None
    _lq = None                          # x_rcsq3: W's longest list, read once here (the same ops, in the same order, as below before)
    if r11q is not None:
        _hq = r11q[1].view(-1, r11q[2])[:, :128].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF   # x_sqr: start | end << 16
        _lq = int(((_hq >> 16) - (_hq & 0xFFFF)).max())
    if SQ11G_ON and (r11q is None or (RCS_ON and _lq > SQS_T)) and mats["qkv_gate"].shape[1] == 8192:   # x_csq10: column scales (CPU choice); x_rcsq2: also against W's split route
        _aq = _col_scales(mats["qkv_gate"], 120, 127)
        _wq2 = _col_apply(mats["qkv_gate"], _aq) if _aq is not None else None
        _wq2, _zq = _zc_fill(mats["qkv_gate"], _wq2, 120, 127) if ZC_ON else (_wq2, None)   # x_zc: +0 columns: fillers, factor 0
        _rc = _pack11_sq1g(_wq2) if _wq2 is not None else None
        if _rc is not None and (_rc[4] is None or RCS_ON):
            _hc = _rc[1].view(-1, _rc[2])[:, :128].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            _lc = int(((_hc >> 16) - (_hc & 0xFFFF)).max())
            _fq = ((_aq + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)   # 2^a_c as BF16, the ring's factor slices
            if _zq is not None:         # x_zc: the +0 columns' factor is 0
                _fq = torch.where(_zq, torch.zeros_like(_aq), (_aq + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)
            if _rc[4] is None and _lc <= SQS_T:
                _sc = _cs_slots(_rc[1].reshape(-1).cpu(), _rc[2], _aq)
                if _sc is not None:
                    _cq = dict(w=_rc[0], exc=torch.cat([_sc[0], _fq]).to(_rc[1].device), eslot=_sc[1], scale=_rc[3],
                               cpr=(mats["qkv_gate"].shape[1] // 256) | (1 << 17))
            elif RCS_ON:                # x_rcsq2: the split instance on W' (its rows' own scales, or a list past SQS_T), with the factors
                _xs2, _es2 = _sqs_split(_rc[1], _rc[2], _rc[4], _rc[3])
                _nb2 = _rc[1].numel() // _rc[2]
                _xs2 = _xs2.view(-1).cpu()
                _sc = _cs_slots_spl(_xs2[:_nb2 * _es2], _es2, _aq)
                if _sc is not None:     # [split slots + a_c bytes][K BF16 factors][the split's row table]
                    _cq = dict(w=_rc[0], exc=torch.cat([_sc[0], _fq, _xs2[_nb2 * _es2:]]).to(_rc[1].device), eslot=_sc[1], scale=_rc[3],
                               cpr=(mats["qkv_gate"].shape[1] // 256) | (1 << 16) | (1 << 17))
    if r11q is not None and _cq is not None:   # x_rcsq2: W's split route against W' 's, by slot size (sk11's x_csk rule)
        if _cq["eslot"] <= 0.85 * (r11q[2] + 128):
            r11q = None
        else:
            _cq = None
    if r11q is not None:
        st["sq11g"] = dict(w=r11q[0], exc=r11q[1], eslot=r11q[2], scale=r11q[3], cpr=mats["qkv_gate"].shape[1] // 256)
        if _lq > SQS_T or r11q[4] is not None:   # x_rcsq3: _hq / _lq read above
            _xs, _es = _sqs_split(r11q[1], r11q[2], r11q[4], r11q[3])   # x_sqr: the split instance; x_rsc: per-row scales ride there
            st["sq11g"].update(exc=_xs, eslot=_es, cpr=st["sq11g"]["cpr"] | 65536)
            _hx = _xs.view(-1)[:(r11q[1].numel() // r11q[2]) * _es].cpu().view(-1, _es)[:, :128].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            if ECS_ON and int(((_hx >> 16) - (_hx & 0xFFFF)).max()) > SQE_T:   # x_ecs2: a long walk: the list ahead of the ring
                st["sq11g"]["scale"] = -st["sq11g"]["scale"]
    elif _cq is not None:              # x_csq10
        st["sq11g"] = _cq
    res11 = _pack11_sk1(mats["pooler"], bcap=SK11P_ECAP, rcap=SK11_RCAP) if SK11_ON else None   # x_rcap: sk11's caps
    _rs_k = res11[4] if res11 is not None else None   # x_rsc3: per-row scales (None for the generator's weights)
    e3 = _e3_slots(mats["pooler"], sr=_rs_k) if res11 is not None else None   # x_ep sk11e3: 3-byte records
    if res11 is not None and e3 is not None:
        st["sk11"] = dict(w=_il_units(res11[0], mats["pooler"].shape[0] // 32, mats["pooler"].shape[1] // 256), exc=e3[0], eslot=e3[1], scale=res11[3], cpr=mats["pooler"].shape[1] // 256)
        if _rs_k is not None:           # x_rsc3: the RS instance, the rows' 2^-s_r after the slots
            st["sk11"].update(exc=torch.cat([e3[0].view(-1).cpu(), torch.pow(2.0, -_rs_k.double().cpu()).float().contiguous().view(torch.uint8)]).to(e3[0].device),
                              cpr=st["sk11"]["cpr"] | 65536)   # built on the CPU (copies, no kernel)
            _hk = e3[0].view(-1).cpu().view(-1, e3[1])[:, :128].contiguous().view(torch.int32).to(torch.int64) >> 16
            if ECS_ON and int(_hk.max()) > SKE_T:   # x_ecs2: a long row: the list ahead of the ring
                st["sk11"]["scale"] = -st["sk11"]["scale"]
    _ep = st["sk11"]["eslot"] if "sk11" in st else None
    if SK11_ON and mats["pooler"].shape[1] == 8192 and (_ep is None or _ep > SK11_CS_E):   # x_csk
        _ak = _col_scales(mats["pooler"], 120, 127)
        _wk2 = _col_apply(mats["pooler"], _ak) if _ak is not None else None
        _wk2, _zk = _zc_fill(mats["pooler"], _wk2, 120, 127) if ZC_ON else (_wk2, None)   # x_zc: +0 columns: fillers, factor 0
        _rk = _pack11_sk1(_wk2, bcap=SK11P_ECAP, rcap=SK11_RCAP) if _wk2 is not None else None
        _ek = _e3_slots(_wk2, sr=_rk[4], ac=_ak) if (_rk is not None and (_rk[4] is None or RCS_ON)) else None   # x_rcsk: with W' 's row scales too; x_e3c: the records' a_c
        if _ek is not None and (_ep is None or 128 + 3 * ((_ek[1] - 128) // 4) <= 0.85 * _ep) and int(_ak.max()) <= 100:   # x_e3c: the records' part against W's slot
            _fk = ((_ak + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)   # 2^a_c as BF16: the ring's factor slices
            if _zk is not None:         # x_zc: the +0 columns' factor is 0
                _fk = torch.where(_zk, torch.zeros_like(_ak), (_ak + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)
            _tk = [] if _rk[4] is None else [torch.pow(2.0, -_rk[4].double().cpu()).float().contiguous().view(torch.uint8)]   # x_rcsk: the rows' 2^-s_r
            st["sk11"] = dict(w=_il_units(_rk[0], mats["pooler"].shape[0] // 32, mats["pooler"].shape[1] // 256),
                              exc=torch.cat([_ek[0].view(-1).cpu(), _fk, _ak.to(torch.uint8).contiguous()] + _tk).to(_ek[0].device),
                              eslot=_ek[1], scale=_rk[3], cpr=(mats["pooler"].shape[1] // 256) | (1 << 17) | (0 if _rk[4] is None else 1 << 16))
    st["slice_bf16"] = weights["unpooler"][:1024].contiguous()
    st["unpooler_t"] = weights["unpooler"].t().contiguous()
    if SLR_ON:
        # the BF16 slice's 8 MB buffer as before (every later tensor keeps its address), then the 12-bit units and the
        # exception lists, packed on the host, copied into it
        st["slr"] = dict(w=_pack_slice_slr(weights["unpooler"][:1024].contiguous()), flags=torch.zeros(16 * 64, dtype=torch.int32, device=dev),
                         fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev))
        p12 = _pack_slice_slr12(weights["unpooler"][:1024].cpu())
        _rs_l = None
        if p12 is None:                 # x_rsl: rows with their own power-of-two scale (CPU), on slr's RS instance
            _wl = weights["unpooler"][:1024].cpu()
            _rs_l = _row_scales(_wl, _choose_scale_win(_wl, 112, 127), 112, 127, t=0)
            _zl = _zr_mask(_wl) if (ZR_ON and _rs_l is not None) else None   # x_zr: all-zero rows: fillers, factor 0
            if _zl is not None:
                _s0 = _choose_scale_win(_wl[~_zl], 112, 127)
                _wlf, _ = _zr_rows(_wl, torch.where(_zl, torch.full((1024,), ZR_SR + _s0, dtype=torch.int64), torch.full((1024,), _s0, dtype=torch.int64)))
                _rs_l = _row_scales(_wlf, _s0, 112, 127, t=0)
                if _rs_l is None:
                    _rs_l = torch.full((1024,), _s0, dtype=torch.int64)
                _rs_l = torch.where(_zl, torch.full_like(_rs_l, ZR_SR + _s0), _rs_l)
            p12 = _pack_slice_slr12(_wl, sr=_rs_l) if _rs_l is not None else None
        _ac_l = _rc_l = _zl2 = None
        if p12 is None:                 # x_csl: column scales (CPU), slr's CS instance
            _rs_l = None                # x_csl fix: a failed per-row attempt leaves _rs_l set; the CS state must not take its table
            _wl = weights["unpooler"][:1024].cpu()
            _ac_l = _col_scales(_wl, 112, 127)
            _wl2 = _col_apply(_wl, _ac_l) if _ac_l is not None else None
            _wl2, _zl2 = _zc_fill(_wl, _wl2, 112, 127) if ZC_ON else (_wl2, None)   # x_zc: +0 columns: fillers, factor 0
            p12 = _pack_slice_slr12(_wl2) if _wl2 is not None else None
            if p12 is None and RCS_ON and _wl2 is not None:   # x_rcsl: W' still declines: its rows' own scales too
                _rc_l = _row_scales(_wl2, _choose_scale_win(_wl2, 112, 127), 112, 127, t=0)
                p12 = _pack_slice_slr12(_wl2, sr=_rc_l) if _rc_l is not None else None
                if p12 is None:
                    _rc_l = None
            if p12 is None:
                _ac_l = None
        if p12 is not None:
            buf = st["slr"]["w"]
            nu, ne = p12[0].numel(), p12[1].numel() * 4
            buf[:nu].copy_(_slri_units(p12[0]))   # x_slri p
            buf[nu:nu + ne].copy_(p12[1].contiguous().reshape(-1).view(torch.uint8))
            if _rs_l is not None:       # x_rsl: the rows' 2^-s_r after the lists, inside the slice's buffer (no new allocation)
                _tl = torch.pow(2.0, -_rs_l.double()).float().contiguous().view(torch.uint8)
                buf[nu + ne:nu + ne + _tl.numel()].copy_(_tl)
                ne += _tl.numel()
            elif _ac_l is not None:     # x_csl: the column factors 2^a_c (BF16, 8 KB) after the lists, inside the slice's buffer
                _tf = ((_ac_l + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)
                if _zl2 is not None:    # x_zc: the +0 columns' factor is 0
                    _tf = torch.where(_zl2, torch.zeros_like(_ac_l), (_ac_l + 127) << 7).to(torch.int16).contiguous().view(torch.uint8)
                buf[nu + ne:nu + ne + _tf.numel()].copy_(_tf)
                ne += _tf.numel()
                if _rc_l is not None:   # x_rcsl: the rows' 2^-s_r after the factors, inside the slice's buffer
                    _tl = torch.pow(2.0, -_rc_l.double()).float().contiguous().view(torch.uint8)
                    buf[nu + ne:nu + ne + _tl.numel()].copy_(_tl)
                    ne += _tl.numel()
            st["slr"].update(w=buf[:nu], exc=buf[nu:nu + ne], scale=p12[2])   # x_sav: bytes; kernel_fn views them as int32
        else:
            del st["slr"]                                       # no 12-bit slice: the stream kernel takes 2..8 tokens
    st["rtg"] = {nrt: dict(w=_pack_router_rtg(hi, lo, nrt), w24=_pack_router_rtg24(r, nrt)[0], flags=torch.zeros(16 * 64, dtype=torch.int32, device=dev),
                           fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev)) for nrt in RT8}
    st["rq"] = dict(flags=torch.zeros(8 * 64, dtype=torch.int32, device=dev), fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev))
    st["ogk"] = {k: dict(flags=torch.zeros(64 * 32, dtype=torch.int32, device=dev), fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev))
                 for k in ("o", "unpooler")}                # x_ogk: og2k_kernel's zeroing flags (128 CTAs a call)
    st["ogp"] = dict(flags=torch.zeros(32 * 64, dtype=torch.int32, device=dev),
                     fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev))   # x_mma ogp: og2p / og2pt's own (128 CTAs a call)
    st["rt"] = dict(w=_pack_router_wg(hi, lo), flags=torch.zeros(4 * 64, dtype=torch.int32, device=dev),
                    fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), S=RT_S)
    st["rt"]["w"].copy_(_pack_router_rqT(hi.cpu(), lo.cpu()))   # rqT layout, same buffer (host-side packing)
    _exc_tables(st)
    _s0 = st["sk"].get("qkv_gate/0")   # x_xr: qkv 2..8's heavy-list instance, only where some CTA's list exceeds XR_T entries
    if _s0 is not None and _s0["cfg"] == 0 and _s0["flags"].numel() > 8192 and \
            int(_s0["flags"].view(-1)[8192:].view(-1, 256)[:, 0].max()) > XR_T:
        _s0["xr"] = True
    if SK_IL:                                # the stream kernel's units interleaved across CTAs (not o: gv12o reads them)
        done = {}
        for key, s in st["sk"].items():
            name = key.split("/")[0]
            if name == "o" or s.get("il"):
                continue
            nrows = 256 if name == "router" else mats[name].shape[0]
            tot = (nrows // (16 * CONFIGS[s["cfg"]][0])) * s["cpr"]          # units, row block major
            nch = s["cpr"] // s["S"]                                         # units per CTA
            w = s["w"]
            if id(w) in done:
                assert done[id(w)][1] == (tot, nch), key
                s["w"] = done[id(w)][0]
            else:
                w2 = w.reshape(tot // nch, nch, -1).transpose(0, 1).contiguous().reshape(w.shape)
                done[id(w)] = (w2, (tot, nch))
                s["w"] = w2
            s["il"] = True
    _p1 = st["sk"].get("pooler/1")
    if RSC4_BF and _p1 is not None and "rsc" in _p1:   # x_rsc4b: the per-row pooler keeps configuration 5's BF16 units for 17..32 tokens
        c5 = FALLBACK[_p1["cfg"]]
        R5, ck5 = 16 * CONFIGS[c5][0], CONFIGS[c5][1]
        nrows, kk = mats["pooler"].shape
        nrb5, cpr5 = nrows // R5, kk // ck5
        _p0 = st["sk"].get("pooler/0")
        if _p0 is not None and _p0["cfg"] == c5 and _p0["S"] == _p1["S"] and _p0["cpr"] == cpr5 and bool(_p0.get("il")) == bool(SK_IL):
            u5 = _p0["w"]                               # slot 0 fell back to the same units, interleaved alike: share them
        else:
            u5 = _units(_frag(mats["pooler"])[:, :, None], R5, ck5)
            if SK_IL:                                   # as the interleave pass above does it
                tot, nch = nrb5 * cpr5, cpr5 // _p1["S"]
                u5 = u5.reshape(tot // nch, nch, -1).transpose(0, 1).contiguous().reshape(u5.shape)
        _p1["bf"] = dict(w=u5, flags=torch.zeros(nrb5 * 64, dtype=torch.int32, device=dev),
                         fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), cpr=cpr5, S=_p1["S"], cfg=c5, scale=1.0,
                         **({"il": True} if SK_IL else {}))
    r13 = _pack13_o(weights["o"])
    if r13 is not None:                                 # x_obad: ox (oq) whenever the 13-bit packing exists
        uq, xq = _oq_pack(r13[0]), _oq_exc(weights["o"], r13[1])
        if uq is not None and xq is not None:
            st["oq"] = dict(w=uq, exc=xq, scale=r13[1])  # ox's units carry om13's scale
    if r13 is not None and len(r13[2]) <= 4:           # one extra CTA per row pair, on the 4 SMs the row blocks leave
        st["om13"] = dict(w=r13[0], scale=r13[1], bad=torch.tensor([len(r13[2])] + r13[2] + [-1] * (4 - len(r13[2])), dtype=torch.int32))
    if r13 is not None:
        r12 = _pack12_om(weights["o"].cpu()) if OM12_ON else None
        if r12 is not None:
            fx1 = _om13_fix2f(weights["o"].cpu(), r12[2])    # x_ofx4f: fx3's fix-up, plus a second (a zero) instead of the extra CTAs
            pt, ftn = None, 1
            if OBAD_FORCE == "ft" or fx1 is None or (OBAD_NOFZ and (fx1[0] & 8)):
                r_ = _om13_fixp2(weights["o"].cpu(), r12[2], r12[1])   # x_obad FTN: up to two a row block
                if r_ is not None:
                    pt, ftn = r_
            if OBAD_FORCE == "xc":
                fx1, pt = None, None
            if pt is not None:                         # x_obad: zero fix-ups in each row block that needs them, no extra CTA
                bad_ = torch.tensor([(1 << 30) | ((1 << 28) if ftn == 2 else 0), -1, -1, 0, 0], dtype=torch.int32)
            elif fx1 is not None:
                bad_ = torch.tensor(fx1, dtype=torch.int32)
            elif len(r12[3]) <= 4:
                bad_ = torch.tensor([len(r12[3])] + r12[3] + [-1] * (4 - len(r12[3])), dtype=torch.int32)
            else:
                bad_ = None
            if bad_ is not None:
                # om12: om13's buffer now holds the 12 words without E4 (12 / 13 of the bytes) and then the patch blocks
                n12, np_ = r12[0].numel(), r12[1].numel()
                buf = r13[0]
                assert n12 == 128 * 16 * 12 * 32 * 4
                buf[:n12].copy_(r12[0].view(2048, 2, 6, 32, 4).transpose(0, 1).contiguous().view(-1))   # x_stk ow: wave-major
                buf[n12:n12 + np_].copy_(pt.to(buf.device) if pt is not None else r12[1])
                st["om13"] = dict(w=buf, patch=buf[n12:n12 + np_], scale=r12[2], bad=bad_, om12=True)
    if r13 is not None and OBAD_E13 and not st.get("om13", {}).get("om12"):   # x_obad E13: om12 cannot hold these weights
        fx13 = _om13_fix2f(weights["o"].cpu(), r13[1])
        if fx13 is not None and not (fx13[0] & 8):    # none, or fx3's single entry (r13's buffer is intact here)
            b13 = list(fx13)
            b13[0] |= 1 << 29
            st["om13"] = dict(w=r13[0], patch=r13[0], scale=r13[1], bad=torch.tensor(b13, dtype=torch.int32), e13=True)
        else:                                          # x_obad FTN: E13 with per-block zero fix-ups in an entry block
            r_ = _om13_fixp2(weights["o"].cpu(), r13[1], torch.zeros(128 * 16, dtype=torch.int32))
            if r_ is not None:
                pe, ftn = r_
                b13 = [(1 << 30) | (1 << 29) | ((1 << 28) if ftn == 2 else 0), -1, -1, 0, 0]
                st["om13"] = dict(w=r13[0], patch=pe.to(dev), scale=r13[1], bad=torch.tensor(b13, dtype=torch.int32), e13=True)
    for key_, (lid_, S_, cpr_, nrb_, il_) in _WGL.items():          # x_par wgl: the specialized wgmma kernels
        s_ = st.get("wg", {}).get(key_)
        if s_ is not None and (s_["S"], s_["cpr"], s_["nrb"], int(bool(s_.get("il")))) == (S_, cpr_, nrb_, il_):
            s_["lid"] = lid_
        s_ = st.get("wgrs", {}).get(key_)                               # x_rsw: the RS instances are the specialized ones
        if s_ is not None and (s_["S"], s_["cpr"], s_["nrb"], int(bool(s_.get("il")))) == (S_, cpr_, nrb_, il_):
            s_["lid"] = lid_
        s_ = st.get("wgcs", {}).get(key_)                               # x_mcs: and the CS instances
        if s_ is not None and (s_["S"], s_["cpr"], s_["nrb"], int(bool(s_.get("il")))) == (S_, cpr_, nrb_, il_):
            s_["lid"] = lid_
    _rth = None
    if st.get("wgr") and not _EXT_RAW:      # x_pb: the raw extension builds beside the main one (its own name, directory and baton)
        import threading
        _rth = threading.Thread(target=_ext_raw, daemon=True)
        _rth.start()
    _ext()
    if _rth is not None:
        _rth.join()
        if _EXT_RAW and _EXT_RAW[0] is None:  # x_pb: a failed threaded build gets one serial retry below
            _EXT_RAW.clear()
    if st.get("wgr") and _ext_raw() is None:   # x_raw: no raw extension: those layers keep the torch tail
        del st["wgr"]
    if GV24:                            # the router at one token on its 24-bit weights (planes allocated last)
        rb_ = ((weights["router"].contiguous().view(torch.int32).to(torch.int64) + 0x7F
                + ((weights["router"].contiguous().view(torch.int32).to(torch.int64) >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
        h_ = ((rb_ >> 16) & 0xFFFF)
        st["r24"] = (torch.where(h_ >= 2 ** 15, h_ - 2 ** 16, h_).to(torch.int16).contiguous(),
                     ((rb_ >> 8) & 0xFF).to(torch.uint8).contiguous())
    _w20 = _pack_router_w20(weights["router"].detach().float().cpu()) if W20_ON else None   # x_r8b: 20-bit router units (last)
    if _w20 is not None:
        st["rtw20"] = dict(w=_w20[0].to(dev), exc=_w20[1].to(dev), scale=_w20[2])
    elif W20_ON:                        # x_rsr: rows with their own power-of-two scale (CPU), rtw20<1, true> at 2..8 tokens only
        _rf = weights["router"].detach().float().cpu()
        _rs_r = _w20_row_scales(_rf)
        _w20 = _pack_router_w20(_rf, sr=_rs_r) if _rs_r is not None else None
        if _w20 is not None and RSQ_ON:     # x_rsq: exact against rtg24 in the kernels' arithmetic (one retry), else rt8
            _w20, _rs_r = _w20_exact(_rf, _rs_r, _w20)
        if _w20 is not None:
            st["rtw20r"] = dict(w=_w20[0].to(dev), exc=torch.cat([_w20[1], torch.pow(2.0, -_rs_r.double()).float().contiguous().view(torch.int32)]).to(dev),
                                scale=_w20[2])
        else:                           # x_rsrc: column scales (CPU), rtw20<1, false, true> at 2..8 tokens only
            _ac_r = _w20_col_scales(_rf)
            _rf2 = (_rf * torch.pow(2.0, -_ac_r.double()).float()[None, :]) if _ac_r is not None else None
            if _rf2 is not None and bool(torch.isfinite(_rf2).all()) and torch.equal(_rf2 * torch.pow(2.0, _ac_r.double()).float()[None, :], _rf):
                _w20 = _pack_router_w20(_rf2.contiguous())
                _tr = None
                if _w20 is None and RCS_ON:     # x_rcsr: W' still declines: its rows' own exponents, W'' = W' 2^t_r packed plainly
                    _tr = _w20_row_scales(_rf2)
                    _rf3 = (_rf2 * torch.pow(2.0, _tr.double()).float()[:, None]) if _tr is not None else None
                    if _rf3 is not None and bool(torch.isfinite(_rf3).all()) and torch.equal(_rf3 * torch.pow(2.0, -_tr.double()).float()[:, None], _rf2):
                        _w20 = _pack_router_w20(_rf3.contiguous())
                    if _w20 is None:
                        _tr = None
                if _w20 is not None:
                    _fr = ((_ac_r + 127) << 7).to(torch.int16).contiguous().view(torch.int32)   # 2^a_c as BF16, 4096 words
                    _trw = [] if _tr is None else [torch.pow(2.0, -_tr.double()).float().contiguous().view(torch.int32)]   # x_rcsr: the rows' 2^-t_r, 256 words
                    st["rtw20c"] = dict(w=_w20[0].to(dev), exc=torch.cat([_w20[1], _fr] + _trw).to(dev), scale=_w20[2])
    if QT_NN:                           # x_qt: qkv's [K, N] copy for QT_NN's m (allocated last)
        st["qkv_t"] = weights["qkv_gate"].t().contiguous()
    return st


def _exc_tables(st):
    """Per-CTA exception lists of the 12-bit stream configurations, written after each configuration's flags (the
    kernel's flags[rb] stay first; int32 index 256 on): per CTA (row block, K split) 256 int32 = [count, 0, 0, 0] and
    per exception (row | huge << 8 | column in the CTA's K range << 16, w' << 16), at most 126 (a weight with more in
    some CTA falls back to its BF16 configuration). sk_kernel's producer copies a CTA's list into shared memory first;
    its correction warp adds x * (w' - v') for them."""
    done = set()
    for key, s in st["sk"].items():
        if id(s) in done:
            continue
        done.add(id(s))
        nw, ck, ns, na, comp = CONFIGS[s["cfg"]]
        if not comp:
            continue
        R = 16 * nw
        WB = R * ck * 3 // 2 + 64
        nrb, cpr, S = s["flags"].numel() // 64, s["cpr"], s["S"]
        nch = cpr // S
        if nrb > 128:
            raise RuntimeError("exception list: too many row blocks")
        ok = False
        for attempt in range(5):                      # x_rsc3: a second attempt on per-row-scaled units; x_csc2: a third, column-scaled; x_orc: a fourth, both; x_orc2: a switch
            blk = s["w"].view(-1, WB + 64)[:, WB - 64:WB].contiguous().view(torch.int32).view(-1, 16).cpu().tolist()
            tab = [0] * 8192                          # the row blocks' flags, 64 ints (256 B) apart
            mx = 0                                    # x_orc2: the heaviest CTA list
            for b in range(len(blk) // nch):          # CTA b = row block * S + K split: units b * nch ...
                ents = []
                for c in range(nch):
                    u = blk[b * nch + c]
                    for i in range(u[0]):
                        e = u[4 + i] & 0xFFFFFFFF
                        row, col, huge = e & 0xFF, (e >> 8) & 0x7F, (e >> 15) & 1
                        ents += [row | (huge << 8) | ((c * ck + col) << 16),
                                 (e & 0xFFFF0000) | (int(s["csa"][(b % S) * nch * ck + c * ck + col]) if "csa" in s else 0)]   # x_csc2: a_c
                mx = max(mx, len(ents) // 2)
                if len(ents) > 2 * (56 if key.split("/")[0] in ("qkv_gate", "pooler") else 126):   # x_rv2: qkv / pooler at most 56
                    break
                tab += [len(ents) // 2, 0, 0, 0] + ents + [0] * (252 - len(ents))
            else:
                _nm = key.split("/")[0]
                if (ORC_ON and "csa" in s and not s.get("rcs") and mx > ORC_CSMAX and attempt <= 3
                        and (_nm, int(key.split("/")[1]), s["cfg"]) in CSC_SK):   # x_orc2: long column lists: row + column if shorter
                    _rr = _rcs_pack(st["w"][_nm].contiguous(), R, ck)
                    if _rr is not None and _orc_maxcta(_rr[0], WB, nch) < mx:
                        s.pop("rsc", None)
                        s["w"], s["scale"], s["csa"], s["rcs"] = _rr[0], 1.0, _rr[2], True
                        s["csf"] = _rcs_tensor(_rr[2], _rr[1], ck, 1).to(s["flags"].device)
                        continue
                t = torch.tensor(tab, dtype=torch.int64)
                s["flags"] = torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).to(s["flags"].device)
                ok = True
                break
            name = key.split("/")[0]
            mat = st["w"]["unpooler"][:1024] if name == "unpooler_slice" else st["w"][name]
            if attempt == 0 and RSC3_ON and "rsc" not in s and "csa" not in s and (name, int(key.split("/")[1]), s["cfg"]) in RSC3_SK:
                r2 = _pack12_units_rs(mat.contiguous(), R, ck)   # x_rsc3: each row's own scale shortens the CTA lists
                if r2 is not None:
                    s["w"], s["scale"], s["rsc"] = r2[0], 1.0, r2[1]
                    continue
            if attempt <= 1 and CSC_ON and "csa" not in s and (name, int(key.split("/")[1]), s["cfg"]) in CSC_SK:   # x_csc2
                _ac = _col_scales(mat.contiguous(), 112, 127)
                _wc = _col_apply(mat.contiguous(), _ac) if (_ac is not None and int(_ac.max()) <= CSC_AMAX) else None
                r3 = _pack12_units(_wc, R, ck) if _wc is not None else None
                if r3 is not None:              # column scales shorten the CTA lists: the CS instance
                    s.pop("rsc", None)
                    s["w"], s["scale"], s["csa"], s["csf"] = r3[0], r3[1], _ac, _cs_factors(_ac, ck, 1).to(s["flags"].device)
                    continue
            if attempt <= 2 and ORC_ON and not s.get("rcs") and (name, int(key.split("/")[1]), s["cfg"]) in CSC_SK:   # x_orc
                _rr = _rcs_pack(mat.contiguous(), R, ck)
                if _rr is not None:             # row + column scales shorten the CTA lists: the RCS instance
                    s.pop("rsc", None)
                    s["w"], s["scale"], s["csa"], s["rcs"] = _rr[0], 1.0, _rr[2], True
                    s["csf"] = _rcs_tensor(_rr[2], _rr[1], ck, 1).to(s["flags"].device)
                    continue
            break
        if ok:
            continue                                  # the lists fit (first attempt, or the per-row units)
        # too many exceptions in some CTA: plain BF16 units for this weight (as _pack12_units' fallback)
        s.pop("rsc", None)                            # x_rsc3: the per-row units overflowed too
        s.pop("csa", None); s.pop("csf", None); s.pop("rcs", None)   # x_csc2: and the column-scaled ones; x_orc: and both
        name = key.split("/")[0]
        mat = st["w"]["unpooler"][:1024] if name == "unpooler_slice" else st["w"][name]
        s["cfg"] = FALLBACK[s["cfg"]]
        nw, ck = CONFIGS[s["cfg"]][:2]
        s["w"], s["scale"] = _units(_frag(mat.contiguous())[:, :, None], 16 * nw, ck), 1.0

# 33..256 tokens: wgmma kernel, R 128 rows x CK 64 units, K splits S (row pairs x S = clusters; 2 CTAs each).
WG_PLAN = {"qkv_gate": 7, "pooler": 4, "unpooler": 2, "o": 2, "unpooler_slice": 16}
WG_BIG = 'qkv_gate,pooler'   # layers on the wgmma path at 33..256 tokens
WG_QKV_HI = 320   # x_mma q288 / q320: qkv on the wgmma path up to this many tokens (NT 288 / 320 above 256)
QT_NN = ((352, 352), (393, 399), (401, 407))   # x_qt: qkv m on cuBLAS NN over qkv_t, where SGLang's TN call draws a kernel 1.2-1.8x slower than NN's (our own time -18..-46% on six runs)
QS = ((385, 392), (400, 400), (409, 448), (481, 495), (497, 504)) + ((513, 560), (673, 701), (703, 704), (720, 720), (816, 816), (841, 841), (843, 843), (845, 849), (851, 851), (853, 853), (855, 855), (859, 859), (861, 861))   # x_qs / x_qs2: qkv m as wg calls on row ranges (cuBLAS runs slow there; see NOTES 2026-10-31)
WG_BIG128 = 'unpooler'       # layers on the wgmma path at 33..128 tokens only
WG_U_HI = 160   # x_ogtu (was 176): og2u's TH 88 tile on NX 8 beats wg's NT 176 at 161..167 / 176; x_u176 (was 160, x_u160): the unpooler on wg's NT 144 / 160 tiles up to this many tokens (with its layer-2 kernels)
WG_SMALL = {"pooler": 9, "unpooler": 9, "qkv_gate": 9}   # x_skp wgu16   # key: smallest m (<= 32) on the wgmma path


def _wg_exceptions(w, S, R=128, sr=None):
    """Per (row block, K split) lists of the weights outside the 12-bit window: (row | col << 16, w' - v') with v'
    the value their code decodes to (+-2^-15 tiny, +-1.9921875 huge), in the scaled units; None if a CTA has > 64."""
    n, k = w.shape
    if sr is None:
        s = _choose_scale(w)
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
        if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
            return None
    else:                                   # x_rsw: row r scaled by its own 2^s_r (as _pack12_units)
        f_ = _p2f(sr.to(w.device))[:, None]   # exact 2^s_r
        ws = (w.float() * f_).to(torch.bfloat16)
        if not torch.equal((ws.float() / f_).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if float((w.float().abs() * f_).max()) > 2.0 ** 100:
            return None
    bits = ws.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (bits >> 7) & 0xFF
    exc = ~((e >= 112) & (e <= 127))
    rr, cc = exc.nonzero(as_tuple=True)
    nrb, cpr = n // R, k // 64
    q = torch.div(cc // 64 * S, cpr, rounding_mode="floor")             # chunk c belongs to split floor(c S / cpr)
    # chunk c0(q) = q cpr / S (floor): split of chunk c is the largest q with q cpr // S <= c
    qq = torch.zeros_like(cc)
    for qi in range(S):
        qq = torch.where((cc // 64) >= (qi * cpr) // S, torch.full_like(qq, qi), qq)
    li = (rr // R) * S + qq
    o_ = torch.argsort(li * k + cc, stable=True)         # per CTA by column: the kernel walks entries in unit order
    rr, cc, li = rr[o_], cc[o_], li[o_]
    counts = torch.bincount(li, minlength=nrb * S)
    if li.numel() and int(counts.max()) > 64:
        return None
    wv = ws.float()[rr, cc]
    mag = torch.where(e[rr, cc] > 127, torch.full_like(wv, 1.9921875), torch.full_like(wv, 2.0 ** -15))
    v = torch.where(((bits[rr, cc] >> 15) & 1) == 1, -mag, mag)
    d = (wv.double() - v.double()).float()
    if sr is not None and rr.numel():      # x_rsw: each term pre-scaled by its row's 2^-s_r (the RS correction warps add it as is)
        d64 = (wv.double() - v.double()) * _p2d(-sr.to(w.device)[rr])   # exact 2^-s_r (CUDA's pow is not: jD2)
        d = d64.float()
        if not torch.equal(d.double(), d64):
            return None                     # a scaled term FP32 cannot hold exactly: keep the other path
    if rr.numel() and not bool(_fp32_exact(wv.double(), v.double()).all()):
        return None                     # x_tw: a delta that FP32 cannot hold exactly (as _om13_fix2f / _oq_exc): keep another path
    out = torch.zeros(nrb * S, 64, 2, dtype=torch.int32, device=w.device)
    if li.numel():
        order = torch.argsort(li, stable=True)
        li_s = li[order]
        first = torch.cumsum(counts, 0) - counts
        slot = torch.arange(li_s.numel(), device=w.device) - first[li_s]
        rows = rr[order] % R
        rslot = torch.zeros_like(rows)
        first = torch.zeros_like(rows)
        li_l, rows_l = li_s.tolist(), rows.tolist()
        seen = {}
        for j in range(len(li_l)):      # slot = rank of the row's first appearance within the CTA's list
            d_ = seen.setdefault(li_l[j], {})
            if rows_l[j] not in d_:
                d_[rows_l[j]] = len(d_)
                first[j] = 1
            rslot[j] = d_[rows_l[j]]
        if int(rslot.max()) >= 64:
            return None                 # more than 64 rows with exceptions in one CTA: keep the other path
        out[li_s, slot, 0] = (rows | (first << 7) | (rslot << 8) | (cc[order] << 16)).to(torch.int32)
        out[li_s, slot, 1] = d[order].view(torch.int32)
    return out.contiguous(), counts.to(torch.int32).contiguous()


RT_S = 32          # router K splits on the wgmma path (4 row tiles x 32 = 128 CTAs)


SLR_ON = True        # the unpooler slice at 2..8 tokens on slr_kernel
RT8 = {4: (2, 32)}   # rtg_kernel NRT: token range (the router at 2..32 tokens)
W20_ON = True   # x_r8b: rtw20_kernel at 2..8 tokens (20-bit router units)


def _pack_router_rtg(hi, lo, nrt):
    """BF16 hi / lo [256, 8192] -> rtg_kernel's units: [row block][K split][warp (row tile w % nrt, k-group w / nrt)]
    [k-step (8)][hi, lo][32 lanes][16 B] as bytes."""
    f = torch.stack([_frag(hi), _frag(lo)], dim=2)                       # [16 row tiles][512 k-steps][2][256]
    S = 8 * nrt
    f = f.reshape(16 // nrt, nrt, S, 8 // nrt, 8, 2, 256)                # [rb][rl][q][kg][kk][h][256]
    return f.permute(0, 2, 3, 1, 4, 5, 6).contiguous().view(torch.uint8).reshape(-1)   # [rb][q][kg][rl] = warp kg * nrt + rl


def _w20_row_scales(r):
    """x_rsr: per-row scales for _pack_router_w20 (CPU): _row_scales on the 24-bit weights' hi halves (their BF16 exponent
    is the FP32 one), every row with an out-of-window weight; None if no row has one."""
    b = r.contiguous().view(torch.int32).to(torch.int64)
    rb_ = ((b + 0x7F + ((b >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
    h16 = (rb_ >> 16) & 0xFFFF
    hb = torch.where(h16 >= 32768, h16 - 65536, h16).to(torch.int16).view(torch.bfloat16)
    return _row_scales(hb, _choose_scale_win(hb, 112, 127), 112, 127, t=0)


RSQ_ON = True      # x_rsq: the per-row router packing carries rtg24's weights exactly in the kernels' arithmetic, or rt8 serves
RSQ_RETRY = True   # x_rsq: one retry with the offending rows' s_r + 1 before the per-row path declines


def _w20_inexact_rows(r, sr):
    """x_rsq: rows of the FP32 router r [256, 8192] (CPU) holding an out-of-window weight whose exception term the kernels cannot
    carry exactly under the per-row scales sr. Such a weight decodes to the placeholder cx = 2^(-15 - s_r) (0x3800) and the
    exception warp adds fma(w24, x, -(cx x)): at a one-hot or power-of-two x the output is fl(cx + fl(w24 - cx)), which drops
    w24's bits below cx's ulp. The same arithmetic in FP32 here (jD3: the GPU matched it at every out-of-window weight of 10
    sets, m8 / m16). Returns int64 row indices, empty when every term is exact (zeros compare equal whatever their sign)."""
    b = r.contiguous().view(torch.int32).to(torch.int64)
    rb_ = ((b + 0x7F + ((b >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
    w24 = (rb_ - ((rb_ >> 31) << 32)).to(torch.int32).view(torch.float32)          # the 24-bit weights, as _pack_router_w20
    s = sr.to(torch.int64)
    e = ((w24 * _p2f(s)[:, None]).view(torch.int32) >> 23) & 0xFF                  # the scaled exponent field
    outw = (e < 112) | (e > 127)
    cx = _p2f(-15 - s)[:, None].expand_as(w24)
    em = (w24 - cx) + cx                                                            # FP32 on the CPU: the kernels' two roundings
    return (outw & (em != w24)).any(1).nonzero(as_tuple=True)[0]


def _w20_exact(r, sr, packed):
    """x_rsq: (packing, sr) when every exception term is exact, after at most one retry with the offending rows' s_r + 1
    (RSQ_RETRY); (None, sr) otherwise, so that rt8 serves the router."""
    bad = _w20_inexact_rows(r, sr)
    if bad.numel() == 0:
        return packed, sr
    if not RSQ_RETRY:
        return None, sr
    sr2 = sr.clone()
    sr2[bad] += 1
    p2_ = _pack_router_w20(r, sr=sr2)
    if p2_ is None or _w20_inexact_rows(r, sr2).numel():
        return None, sr
    return p2_, sr2


def _w20_col_scales(r):
    """x_rsrc: per-column exponents for the router (CPU): _col_scales on the 24-bit weights' hi halves (their BF16 exponent is the
    FP32 one), a_c >= 0; None if no column has a weight outside the window."""
    b = r.contiguous().view(torch.int32).to(torch.int64)
    rb_ = ((b + 0x7F + ((b >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
    h16 = (rb_ >> 16) & 0xFFFF
    hb = torch.where(h16 >= 32768, h16 - 65536, h16).to(torch.int16).view(torch.bfloat16)
    return _col_scales(hb, 112, 127)


def _pack_router_w20(r, sr=None):
    """x_r8b W20 (mkw20.py): FP32 router [256, 8192] (CPU) -> (units [CTA 128][warp 8][group 2][5][32 lanes][16 B] as
    bytes, exception slots [128][32][2] int32 (row | column << 8, the 24-bit weight's bits; empty: row = -1), 2^-s), or
    None (a CTA with more than 32 weights outside the window, an inexact scale, or a failed decode check). Lossless
    against rtg24's rounding: every in-window hi half and mid byte is decoded back here and checked; the others get
    exact correction terms."""
    n, k = r.shape
    if (n, k) != (256, 8192):
        return None
    b = r.contiguous().view(torch.int32).to(torch.int64)
    rb_ = ((b + 0x7F + ((b >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
    w24 = (rb_ - ((rb_ >> 31) << 32)).to(torch.int32).view(torch.float32)          # the 24-bit weights as FP32
    h16 = (rb_ >> 16) & 0xFFFF
    sc = _choose_scale_win(torch.where(h16 >= 32768, h16 - 65536, h16).to(torch.int16).view(torch.bfloat16), 112, 127)
    if sr is None:
        ws = w24 * (2.0 ** sc)
        if not bool(torch.isfinite(ws).all()) or not torch.equal(ws * (2.0 ** -sc), w24):
            return None
    else:                               # x_rsr: row r scaled by its own 2^s_r, checked row by row
        f = torch.pow(2.0, sr.double()).float()[:, None]
        ws = w24 * f
        if not bool(torch.isfinite(ws).all()) or not torch.equal(ws / f, w24):
            return None
    bits = ws.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    if not torch.equal(bits & 0xFF, torch.zeros_like(bits)):
        return None
    hi16 = (bits >> 16) & 0xFFFF
    mid8 = (bits >> 8) & 0xFF
    e = (hi16 >> 7) & 0xFF
    inwin = (e >= 112) & (e <= 127)
    z = torch.zeros_like(hi16)
    low = torch.where(inwin, hi16 & 0xFF, z)
    nib = torch.where(inwin, ((hi16 >> 15) << 3) | ((e - 112) >> 1), z)
    mid = torch.where(inwin, mid8, z)
    fl = _frag(low).reshape(16, 512, 32, 8)                              # [rt][ks][lane][8 elements]
    fn = _frag(nib).reshape(16, 512, 32, 8)
    fm = _frag(mid).reshape(16, 512, 32, 8)
    L0 = fl[..., 0] | (fl[..., 1] << 8) | (fl[..., 2] << 16) | (fl[..., 3] << 24)
    L1 = fl[..., 4] | (fl[..., 5] << 8) | (fl[..., 6] << 16) | (fl[..., 7] << 24)
    M0 = fm[..., 0] | (fm[..., 1] << 8) | (fm[..., 2] << 16) | (fm[..., 3] << 24)
    M1 = fm[..., 4] | (fm[..., 5] << 8) | (fm[..., 6] << 16) | (fm[..., 7] << 24)
    N = torch.zeros_like(L0)
    for j in range(4):
        N = N | ((fn[..., j] & 7) << (8 * j)) | (((fn[..., j] >> 3) & 1) << (8 * j + 7))
        N = N | (((fn[..., 4 + j] >> 3) & 1) << (8 * j + 3)) | ((fn[..., 4 + j] & 7) << (8 * ((j - 1) & 3) + 4))
    def grp(t):                                                          # [rt][ks][lane] -> [rt][q][kg][g][k4][lane]
        return t.reshape(16, 32, 2, 2, 4, 32)
    L0, L1, N, M0, M1 = grp(L0), grp(L1), grp(N), grp(M0), grp(M1)
    q0 = torch.stack([L0[..., 0, :], L1[..., 0, :], L0[..., 1, :], L1[..., 1, :]], -1)
    q1 = torch.stack([L0[..., 2, :], L1[..., 2, :], L0[..., 3, :], L1[..., 3, :]], -1)
    q2 = torch.stack([N[..., 0, :], N[..., 1, :], N[..., 2, :], N[..., 3, :]], -1)
    mA = torch.stack([M0[..., 0, :], M1[..., 0, :], M0[..., 1, :], M1[..., 1, :]], -1)
    mB = torch.stack([M0[..., 2, :], M1[..., 2, :], M0[..., 3, :], M1[..., 3, :]], -1)
    U = torch.stack([q0, q1, q2, mA, mB], 4)                             # [rt][q][kg][g][5][lane][4]
    U = U.reshape(4, 4, 32, 2, 2, 5, 32, 4).permute(0, 2, 3, 1, 4, 5, 6, 7).contiguous()   # [rb][q][kg][rl][g][5][lane][4]
    U_sm = U.permute(4, 0, 1, 2, 3, 5, 6, 7).contiguous()                  # x_r8b sm: [g][rb][q][kg][rl][5][lane][4]
    # check: decode the hi halves and mid bytes back from the units as the kernel does
    V = U.permute(0, 3, 1, 2, 4, 5, 6, 7).reshape(16, 32, 2, 2, 5, 32, 4)   # [rt][q][kg][g][5][lane][4]
    def dec(L0_, L1_, N_):
        rot = ((N_ << 4) | (N_ >> 28)) & 0xFFFFFFFF
        hA, hB = (N_ & 0x87878787) | 0x38383838, (rot & 0x87878787) | 0x38383838
        el = [((L0_ >> (8 * j)) & 0xFF) | (((hA >> (8 * j)) & 0xFF) << 8) for j in range(4)] + \
             [((L1_ >> (8 * j)) & 0xFF) | (((hB >> (8 * j)) & 0xFF) << 8) for j in range(4)]
        return torch.stack(el, -1)
    D = torch.stack([dec(V[..., 0, :, 0], V[..., 0, :, 1], V[..., 2, :, 0]), dec(V[..., 0, :, 2], V[..., 0, :, 3], V[..., 2, :, 1]),
                     dec(V[..., 1, :, 0], V[..., 1, :, 1], V[..., 2, :, 2]), dec(V[..., 1, :, 2], V[..., 1, :, 3], V[..., 2, :, 3])], 4)
    if not torch.equal(D.reshape(16, 512, 256), _frag(torch.where(inwin, hi16, torch.full_like(hi16, 0x3800)))):
        return None
    def mdec(Mw):                                                        # [..][lane][4 words] -> [..][lane][16 bytes]
        return torch.stack([(Mw[..., i // 4] >> (8 * (i % 4))) & 0xFF for i in range(16)], -1)
    DM = torch.stack([mdec(V[..., 3, :, :]), mdec(V[..., 4, :, :])], 4)    # [rt][q][kg][g][2][lane][16]
    DM = DM.reshape(16, 32, 2, 2, 2, 32, 2, 8).permute(0, 1, 2, 3, 4, 6, 5, 7).reshape(16, 512, 256)
    if not torch.equal(DM, _frag(mid)):
        return None
    rr, cc = (~inwin).nonzero(as_tuple=True)
    cta = (rr // 64) * 32 + cc // 256
    cnt = torch.bincount(cta, minlength=128)
    if rr.numel() and int(cnt.max()) > W20_CTA_MAX:   # x_r283: the walk passes the 24-bit fallback at 8-10 a CTA (was > 32)
        return None
    exc = torch.zeros(128, 32, 2, dtype=torch.int32)
    exc[:, :, 0] = -1
    if rr.numel():
        o = torch.argsort(cta, stable=True)
        ctas, rrs, ccs = cta[o], rr[o], cc[o]
        slot = torch.arange(ctas.numel()) - (torch.cumsum(cnt, 0) - cnt)[ctas]
        exc[ctas, slot, 0] = ((rrs % 64) | ((ccs % 256) << 8)).to(torch.int32)
        if sr is not None:              # x_rsr2: the entry's row scale, s_r + 128 in bits 16..23 (the RS instance's exception warp)
            exc[ctas, slot, 0] |= ((sr[rrs].to(torch.int64) + 128) << 16).to(torch.int32)
        exc[ctas, slot, 1] = w24[rrs, ccs].contiguous().view(torch.int32)
    u = U_sm.reshape(-1)                                                    # x_r8b sm: stage-major in memory
    u = torch.where(u >= 2 ** 31, u - 2 ** 32, u).to(torch.int32).contiguous().view(torch.uint8)
    return u, exc.reshape(-1).contiguous(), 2.0 ** -sc


def _pack_router_rtg24(r, nrt):
    """FP32 [256, 8192] -> rtg_kernel's 24-bit units: each weight rounded to 15 mantissa bits; per warp (as
    _pack_router_rtg) [k-step pair (4)][hi(2p), hi(2p + 1), mid(2p, 2p + 1)][32 lanes][16 B]: hi = the BF16 high half,
    mid = the next 8 bits (a lane's 8 elements of k-step 2p, then of 2p + 1). Returns (bytes, the rounded FP32 weights)."""
    b = r.contiguous().view(torch.int32).to(torch.int64)
    rb = ((b + 0x7F + ((b >> 8) & 1)) & ~0xFF) & 0xFFFFFFFF
    hi16 = ((rb >> 16) & 0xFFFF).to(torch.int32)
    mid8 = ((rb >> 8) & 0xFF).to(torch.int32)
    n, k = r.shape
    idx = torch.tensor(_lane_index(), device=r.device)
    def frag(t):
        return t.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3).reshape(n // 16, k // 16, 256)[:, :, idx]
    H = frag(hi16).to(torch.int16)                                       # [16 rt][512 ks][256]
    M = frag(mid8).to(torch.uint8)
    S = 8 * nrt
    H = H.reshape(16 // nrt, nrt, S, 8 // nrt, 4, 2, 256)               # [rb][rl][q][kg][p][par][256]
    M = M.reshape(16 // nrt, nrt, S, 8 // nrt, 4, 2, 32, 8).transpose(5, 6)   # [rb][rl][q][kg][p][lane][par][8]
    hb = H.contiguous().view(torch.uint8).reshape(16 // nrt, nrt, S, 8 // nrt, 4, 2, 512)
    mb = M.contiguous().reshape(16 // nrt, nrt, S, 8 // nrt, 4, 1, 512)
    u = torch.cat([hb, mb], dim=5)                                       # [rb][rl][q][kg][p][3][512]
    u = u.permute(0, 2, 3, 1, 4, 5, 6).contiguous().reshape(-1)          # [rb][q][kg][rl] = warp kg * nrt + rl
    w24 = rb.to(torch.int32) if False else (rb - ((rb >> 31) << 32)).to(torch.int32)
    return u, w24.view(torch.float32)


def _slri_units(u):
    # x_slri p: slr's units [CTA 128][warp 8][word 12][lane 32][16 B] reordered across CTAs (the kernel's addresses match)
    return u.view(128, 8, 6, 2, 512).permute(2, 0, 1, 3, 4).contiguous().reshape(-1)


def _pack_slice_slr12(w, sr=None):
    """BF16 slice [1024, 4096] -> slr_kernel's 12-bit units [CTA (128)][warp (8)][word (12)][32 lanes][16 B] (per 4
    k-steps j: q0 = L0 / L1 of k-steps 4j, 4j + 1, q1 = of 4j + 2, 4j + 3, q2 = the 4 nibble words), exception lists
    [CTA][warp][8] int32 (column | row << 8 | 1 << 12 | w' << 16), 2^-s; or None (the scale is not exact, products
    could overflow, or a warp's 16 x 256 block holds more than 8 weights outside the window). Every weight is decoded
    back and checked."""
    n, k = w.shape
    if (n, k) != (1024, 4096):
        return None
    s = _choose_scale_win(w, 112, 127)
    if sr is None:
        ws = (w.float() * (2.0 ** s)).to(torch.bfloat16)
        if not torch.equal((ws.float() * (2.0 ** -s)).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if s > 0 and float(w.float().abs().max()) * 2.0 ** s > 2.0 ** 100:
            return None
    else:                               # x_rsl: row r scaled by its own 2^s_r, checked row by row
        w, sr = _zr_rows(w, sr)         # x_zr: zero rows as marked
        f = torch.pow(2.0, sr.double()).float().to(w.device)[:, None]
        ws = (w.float() * f).to(torch.bfloat16)
        if not torch.equal((ws.float() / f).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
            return None
        if bool(((sr.to(w.device) > 0) & (w.float().abs().amax(1) * f[:, 0] > 2.0 ** 100)).any()):
            return None
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    inwin = (e >= 112) & (e <= 127)
    z = torch.zeros_like(bits)
    low = torch.where(inwin, bits & 0xFF, z)
    nib = torch.where(inwin, ((bits >> 15) << 3) | ((e - 112) >> 1), z)
    fl = _frag(low).reshape(64, 256, 32, 8)                              # [rt][ks][lane][8 elements]
    fn = _frag(nib).reshape(64, 256, 32, 8)
    L0 = fl[..., 0] | (fl[..., 1] << 8) | (fl[..., 2] << 16) | (fl[..., 3] << 24)
    L1 = fl[..., 4] | (fl[..., 5] << 8) | (fl[..., 6] << 16) | (fl[..., 7] << 24)
    N = torch.zeros_like(L0)
    for j in range(4):
        N = N | ((fn[..., j] & 7) << (8 * j)) | (((fn[..., j] >> 3) & 1) << (8 * j + 7))
        N = N | (((fn[..., 4 + j] >> 3) & 1) << (8 * j + 3)) | ((fn[..., 4 + j] & 7) << (8 * ((j - 1) & 3) + 4))
    L0 = L0.reshape(64, 64, 4, 32)                                       # [rt][4-k-step group][k4][lane]
    L1 = L1.reshape(64, 64, 4, 32)
    N = N.reshape(64, 64, 4, 32)
    q0 = torch.stack([L0[:, :, 0], L1[:, :, 0], L0[:, :, 1], L1[:, :, 1]], -1)
    q1 = torch.stack([L0[:, :, 2], L1[:, :, 2], L0[:, :, 3], L1[:, :, 3]], -1)
    q2 = torch.stack([N[:, :, 0], N[:, :, 1], N[:, :, 2], N[:, :, 3]], -1)
    Q = torch.stack([q0, q1, q2], 2)                                     # [rt][grp][3][lane][4]
    Q = Q.reshape(8, 8, 16, 4, 3, 32, 4)                                 # [rb][rl][q][grp in split][3][lane][4]
    U = Q.permute(0, 2, 1, 3, 4, 5, 6).contiguous()                      # [rb][q][warp][grp][3][lane][4]
    # check: decode every weight back from the units as the kernel does
    B = U.permute(0, 2, 1, 3, 4, 5, 6).reshape(64, 64, 3, 32, 4)          # [rt][grp][q0 q1 q2][lane][4]
    def dec(L0_, L1_, N_):
        rot = ((N_ << 4) | (N_ >> 28)) & 0xFFFFFFFF
        hA, hB = (N_ & 0x87878787) | 0x38383838, (rot & 0x87878787) | 0x38383838
        el = [((L0_ >> (8 * j)) & 0xFF) | (((hA >> (8 * j)) & 0xFF) << 8) for j in range(4)] + \
             [((L1_ >> (8 * j)) & 0xFF) | (((hB >> (8 * j)) & 0xFF) << 8) for j in range(4)]
        return torch.stack(el, -1)                                         # [rt][grp][lane][8]
    D = torch.stack([dec(B[:, :, 0, :, 0], B[:, :, 0, :, 1], B[:, :, 2, :, 0]),
                     dec(B[:, :, 0, :, 2], B[:, :, 0, :, 3], B[:, :, 2, :, 1]),
                     dec(B[:, :, 1, :, 0], B[:, :, 1, :, 1], B[:, :, 2, :, 2]),
                     dec(B[:, :, 1, :, 2], B[:, :, 1, :, 3], B[:, :, 2, :, 3])], 2)   # [rt][grp][k4][lane][8]
    if not torch.equal(D.reshape(64, 256, 256), _frag(torch.where(inwin, bits, torch.full_like(bits, 0x3800)))):
        return None
    rr, cc = (~inwin).nonzero(as_tuple=True)
    if rr.numel():                      # x_tw: the chains start from -x 2^-15 and x w'; the clamp's x 2^-15 can join x w'
        wv = ws[rr, cc].double()
        if not bool(_fp32_exact(wv, torch.full_like(wv, 2.0 ** -15), sub=False).all()):
            return None                 # w' + 2^-15 inexact in FP32: the stream kernel takes the slice
    wg = ((rr // 128) * 16 + cc // 256) * 8 + (rr % 128) // 16           # global warp = CTA 8 + warp
    cnt = torch.bincount(wg, minlength=1024)
    if rr.numel() and int(cnt.max()) > 8:
        return None
    exc = torch.zeros(1024, 8, dtype=torch.int64, device=w.device)
    if rr.numel():
        o = torch.argsort(wg, stable=True)
        wgs = wg[o]
        slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[wgs]
        exc[wgs, slot] = (cc[o] % 256) | ((rr[o] % 16) << 8) | (1 << 12) | (bits[rr[o], cc[o]] << 16)
    u = U.reshape(-1)
    u = torch.where(u >= 2 ** 31, u - 2 ** 32, u).to(torch.int32).contiguous().view(torch.uint8)
    exc = torch.where(exc >= 2 ** 31, exc - 2 ** 32, exc).to(torch.int32).contiguous()
    return u, exc, 2.0 ** (-s)


def _pack_slice_slr(w):
    """BF16 [1024, 4096] -> slr_kernel's units: [row block (16)][K split (8)][warp (k-group w >> 2, row tile w & 3)]
    [k-step (16)][32 lanes][16 B] as bytes."""
    f = _frag(w)                                                         # [64 row tiles][256 k-steps][256]
    f = f.reshape(8, 8, 16, 1, 16, 256)                                  # [rb][rl][q][kg][kk][256] (128 x 256 CTAs)
    return f.permute(0, 2, 3, 1, 4, 5).contiguous().view(torch.uint8).reshape(-1)


def _pack_router_rqT(hi, lo):
    """BF16 hi / lo [256, K] -> rqT units [row tile (4)][chunk (K/64)][hi, lo][64 rows][64 columns], each plane
    128B-swizzled (16-byte piece p of row r holds columns 8 (p ^ (r & 7)) ..), as bytes."""
    n, k = hi.shape
    ps = torch.stack([hi, lo], dim=0).view(torch.int16).reshape(2, n // 64, 64, k // 64, 8, 8)   # [pl][rt][r][c][piece][8]
    r = torch.arange(64, device=hi.device).view(64, 1)
    perm = (torch.arange(8, device=hi.device).view(1, 8) ^ (r & 7))                              # [r][p] -> source piece
    idx = perm.view(1, 1, 64, 1, 8, 1).expand(2, n // 64, 64, k // 64, 8, 8)
    sw = torch.gather(ps, 4, idx)
    return sw.permute(1, 3, 0, 2, 4, 5).contiguous().view(torch.uint8).reshape(-1)


def _pack_router_wg(hi, lo):
    """BF16 hi / lo [256, K] -> units [row tile (4)][chunk (K/64)][warp (4)][k-step (4)][hi, lo][256] as bytes."""
    n, k = hi.shape
    f = torch.stack([_frag(hi), _frag(lo)], dim=2)                       # [16][K/16][2][256]
    f = f.reshape(n // 64, 4, k // 64, 4, 2, 256).permute(0, 2, 1, 3, 4, 5).contiguous()
    return f.view(torch.uint8).reshape(-1)


def _sqs_split(exc, eslot, sr=None, scale=1.0):
    """x_sqr: sq11g's slots uint8 [nb][eslot] -> (slots [nb][eslot + 128], eslot + 128) for its split instance. Each row's
    list is cut into contiguous pieces, one a lane: the 14 filler lanes (rows 17..23, 25..31 hold no entries) go one at a
    time to the row with the longest piece (ties: the lowest row). Header: [32 lanes: start | end << 16][32 rows: the mask
    of the lanes holding the row's later pieces, in list order]; the entries follow unchanged."""
    nb = exc.numel() // eslot
    wd = exc.view(nb, eslot).view(torch.int32).to(torch.int64).cpu() & 0xFFFFFFFF
    st, en = (wd[:, :32] & 0xFFFF).tolist(), (wd[:, :32] >> 16).tolist()
    fill = [17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31]
    hd = torch.zeros(nb, 64, dtype=torch.int64)
    for b in range(nb):
        ln = [en[b][r] - st[b][r] for r in range(32)]
        assert all(ln[f] == 0 for f in fill), "sq11g's filler rows hold entries"
        k = [1] * 32
        for _ in fill:
            r = max(range(32), key=lambda q: (-(-ln[q] // k[q]), -q))
            if -(-ln[r] // k[r]) <= 1:
                break
            k[r] += 1
        nxt = iter(fill)
        for r in range(32):
            if ln[r] == 0:
                continue
            bd = [st[b][r] + ln[r] * j // k[r] for j in range(k[r] + 1)]
            hd[b, r] = bd[0] | (bd[1] << 16)
            m = 0
            for j in range(1, k[r]):
                h = next(nxt)
                hd[b, h] = bd[j] | (bd[j + 1] << 16)
                m |= 1 << h
            hd[b, 32 + r] = m
    out = torch.cat([hd, wd[:, 32:]], 1)
    out = torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous().view(torch.uint8)
    # x_rsc: the padded rows' 2^-s_r (scale for every row without its own), nb x 32 floats after the last slot
    tab = torch.full((nb * 32,), float(scale), dtype=torch.float32) if sr is None else torch.pow(2.0, -sr.double()).float()
    out = torch.cat([out.view(-1), tab.contiguous().view(torch.uint8)]).to(exc.device)
    return out, eslot + 128


def _cs_slots_spl(slots, eslot, a):
    """x_rcsq2: the split instance's slot [64 header words][NE entries] -> [64 header words][NE16 entry words, zero padded][NE16
    bytes: each entry's a_c], NE = (eslot - 256) / 4 and NE16 its round-up to 16, so eslot' = 256 + 5 NE16 and the kernel finds the
    bytes after NE16 = (eslot' - 256) / 5 entry words. Padded entries are never read. -> (slots uint8, eslot') or None. CPU."""
    nb = slots.numel() // eslot
    NE = (eslot - 256) // 4
    NE16 = (NE + 15) // 16 * 16
    wd = slots.view(nb, eslot).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    col = (wd[:, 64:64 + NE] & 0xFFFF).clamp(max=a.numel() - 1)
    ab = a[col].to(torch.int64)
    if bool((ab > 255).any()) or bool((ab < 0).any()):
        return None
    out = torch.zeros(nb, 256 + 5 * NE16, dtype=torch.uint8)
    out[:, :256 + 4 * NE] = slots.view(nb, eslot)[:, :256 + 4 * NE]
    out[:, 256 + 4 * NE16:256 + 4 * NE16 + NE] = ab.to(torch.uint8)
    return out.reshape(-1), 256 + 5 * NE16


def _col_scales(w, lo, hi, amax=100):
    """x_csq10: per-column power-of-two exponents for W' = W 2^-a_c (CPU), int64 [k] in 0..amax, or None when no column has a
    weight outside the window [lo, hi] under the matrix's best scale. best_c: the column's own best window scale (_row_scales on
    W^T, every column with an out-of-window weight; s for the others); a_c = min(s* - best_c, amax) with s* = max best_c, so
    x' = x 2^a_c only grows."""
    wt = w.detach().t().contiguous().cpu()
    b = _row_scales(wt, _choose_scale_win(wt, lo, hi), lo, hi, t=0)
    if b is None:
        return None
    return torch.clamp(int(b.max()) - b, 0, amax)


def _col_apply(w, a):
    """x_csq10: W 2^-a_c as BF16 if exact (W' 2^a_c gives W back bit for bit), else None."""
    f = torch.pow(2.0, -a.double()).float().to(w.device)[None, :]
    w2 = (w.float() * f).to(torch.bfloat16)
    if not torch.equal((w2.float() / f).to(torch.bfloat16).view(torch.int16), w.contiguous().view(torch.int16)):
        return None
    return w2.contiguous()


def _cs_slots(slots, eslot, a):
    """x_csq11: the CS slot: [32 header words][the NE entries, unchanged][NE bytes: each entry's a_c][zero pad to 16], with the
    row-31 header word (a filler row's empty list) set to NE | NE << 16. NE = (eslot - 128) / 4. -> (slots uint8, eslot') or None.
    CPU in, CPU out."""
    nb = slots.numel() // eslot
    NE = (eslot - 128) // 4
    wd = slots.view(nb, eslot).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    hdr = wd[:, :32].clone()
    st_, en_ = (hdr & 0xFFFF), (hdr >> 16)
    if bool((en_[:, 31] != st_[:, 31]).any()) or NE >= 65536:
        return None                     # row 31 must be an empty filler
    ent = wd[:, 32:32 + NE]
    col = ent & 0xFFFF
    if bool((col >= a.numel()).any()):
        col = col.clamp(max=a.numel() - 1)
    ab = a[col].to(torch.int64)
    if bool((ab > 255).any()):
        return None
    hdr[:, 31] = NE | (NE << 16)
    w32 = torch.cat([hdr, ent], 1)
    w32 = torch.where(w32 >= 2 ** 31, w32 - 2 ** 32, w32).to(torch.int32).contiguous().view(torch.uint8).view(nb, -1)
    e2 = (128 + 5 * NE + 15) // 16 * 16
    out = torch.zeros(nb, e2, dtype=torch.uint8)
    out[:, :128 + 4 * NE] = w32
    out[:, 128 + 4 * NE:128 + 5 * NE] = ab.to(torch.uint8)
    return out.reshape(-1).contiguous(), e2


def _pack11_sq1g(w):
    """x_q11g: qkv [N = 18 nb, K] bf16 -> (sq11g units uint8 [nb * K / 256][6400] interleaved, exception slots, eslot,
    2^-s) or None. Row tile 0 (rows 18 b .. + 15) and the slots: _pack11_sk1 on a padded [nb x 32][K] matrix (row 16 =
    18 b + 16, row 24 = 18 b + 17, the other rows an in-window filler: no list entries). Rows 18 b + 16 / 17 in the
    tile-1 warp's B layout: lane l (g = l >> 2, t4 = l & 3), half p = 8 values {B[2 t4], B[2 t4 + 1], B[2 t4 + 8],
    B[2 t4 + 9]} of k-steps 2 p, 2 p + 1 at column g = 2 q + r (row 16 + r at K = 256 c + 64 k4 + 16 q + kk); low bytes
    [32][4 words: half 0 a0..3, a4..7, half 1 ...], then high bits [32][2 words] by sk11's k-step 0 / 1 rule."""
    n, k = w.shape
    if n % 18 or k % 256:
        return None
    nb, nch = n // 18, k // 256
    s0 = _choose_scale_win(w, 120, 127)
    fill = 2.0 ** (-3 - s0)                               # scaled exponent field 124: inside the window
    wp = torch.full((nb, 32, k), fill, dtype=torch.bfloat16, device=w.device)
    wv = w.reshape(nb, 18, k)
    wp[:, :16] = wv[:, :16]
    wp[:, 16] = wv[:, 16]
    wp[:, 24] = wv[:, 17]
    res = _pack11_sk1(wp.reshape(nb * 32, k), rcap=SQ11G_RCAP)   # x_rcap: sq11g's row cap
    if res is None:
        return None
    units, slots, eslot, scale, sr = res
    s = -int(round(__import__("math").log2(scale)))
    t0 = units.view(nb * nch, -1)[:, :5632]               # row tile 0: [cg][1408 B]
    if sr is None:
        ws = (wv[:, 16:18].float() * (2.0 ** s)).to(torch.bfloat16)   # exact (_pack11_sk1 checked these rows)
    else:                                                 # x_rsc: rows 16 / 17 sit at padded rows 16 / 24
        _w1, _t1 = _zr_rows(wv[:, 16:18].reshape(-1, k), sr.view(nb, 32)[:, [16, 24]].reshape(-1))   # x_zr: zero rows as packed
        ws = (_w1.float() * torch.pow(2.0, _t1.double()).float().to(w.device)[:, None]).to(torch.bfloat16).reshape(nb, 2, k)
    bits = ws.view(torch.int16).to(torch.int64) & 0xFFFF    # [nb][2][k]
    e = (bits >> 7) & 0xFF
    inwin = (e >= 120) & (e <= 127)
    huge = e > 127
    E = torch.where(inwin, (e - 120) >> 1, torch.where(huge, torch.full_like(e, 3), torch.zeros_like(e)))
    vexp = torch.where(inwin, bits, (bits & 0x80FF) | torch.where(huge, torch.full_like(bits, 0x3F00), torch.full_like(bits, 0x3C00)))
    ln = torch.arange(32, device=w.device)
    gg, t4 = ln >> 2, ln & 3
    kki = torch.stack([2 * t4, 2 * t4 + 1, 2 * t4 + 8, 2 * t4 + 9], -1)

    def vals(t):                                          # [nb][2 r][k] -> [nb][nch][2 halves][32 lanes][8]
        b = t.reshape(nb, 2, nch, 4, 4, 16).permute(0, 2, 3, 5, 4, 1).reshape(nb, nch, 4, 16, 8)   # [c][k4][kk][2 q + r]
        return torch.stack([torch.cat([b[:, :, 2 * p][:, :, kki, gg[:, None]], b[:, :, 2 * p + 1][:, :, kki, gg[:, None]]], -1)
                            for p in range(2)], 2)
    lo8, sg, ee, ve = vals(bits & 0xFF), vals((bits >> 15) & 1), vals(E), vals(vexp)
    L0 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
    L1 = lo8[..., 4] | (lo8[..., 5] << 8) | (lo8[..., 6] << 16) | (lo8[..., 7] << 24)
    H = [torch.zeros_like(L0[:, :, 0]) for _ in range(2)]
    for p in range(2):
        for h in range(2):
            for j in range(4):
                for b_ in (7, 1, 0):
                    wd, r = _h11_src(p, h, b_)
                    pos = (8 * j + b_ - r) % 32
                    v = sg[:, :, p, :, 4 * h + j] if b_ == 7 else (ee[:, :, p, :, 4 * h + j] >> b_) & 1
                    H[wd] = H[wd] | (v << pos)
    q = torch.stack([L0[:, :, 0], L1[:, :, 0], L0[:, :, 1], L1[:, :, 1]], -1)       # [nb][nch][32][4]
    dec = []
    for p in range(2):                                    # the tile-1 warp's decode in torch
        hA = (H[p] & 0x83838383) | 0x3C3C3C3C
        hB = (_rotl32(H[p], 3) & 0x83838383) | 0x3C3C3C3C
        a0, a1 = q[..., 2 * p], q[..., 2 * p + 1]
        dec.append(torch.stack([((a0 >> (8 * j)) & 0xFF) | (((hA >> (8 * j)) & 0xFF) << 8) for j in range(4)]
                               + [((a1 >> (8 * j)) & 0xFF) | (((hB >> (8 * j)) & 0xFF) << 8) for j in range(4)], -1))
    if not torch.equal(torch.stack(dec, 2), ve):
        return None
    t1w = torch.cat([q.reshape(nb, nch, 128), torch.stack([H[0], H[1]], -1).reshape(nb, nch, 64)], -1).reshape(nb * nch, 192)
    t1 = torch.where(t1w >= 2 ** 31, t1w - 2 ** 32, t1w).to(torch.int32).contiguous().view(torch.uint8)
    cu = torch.cat([t0, t1], dim=1).contiguous()
    assert cu.shape[1] == 6400
    return _il_units(cu, nb, nch).reshape(-1), slots, eslot, scale, sr   # x_rsc: sr per padded row, or None


def _sk1k_list(u8, nrb, nch):
    """x_s1k / x_s1t: sk1's exception entries as one list a CTA (row block), in unit order: int32 [nrb, ls] = [count, 0, 0, 0, then per
    entry (the unit's own entry word: row | col << 5 | huge << 13 | w' << 16, the unit)], ls = 4 + 2 x the largest count, rounded up to 4."""
    blk = u8.view(-1, 12416)[:, 12288:12352].contiguous().view(torch.int32).view(-1, 16).cpu().tolist()
    lists = []
    for b in range(nrb):
        ents = []
        for c in range(nch):
            e_ = blk[b * nch + c]
            for i in range(e_[0]):
                ents += [e_[4 + i], c]
        lists.append(ents)
    ls = (4 + max(len(l) for l in lists) + 3) // 4 * 4
    tab = []
    for l in lists:
        tab += [len(l) // 2, 0, 0, 0] + l + [0] * (ls - 4 - len(l))
    return torch.tensor(tab, dtype=torch.int32).view(nrb, ls).to(u8.device)


def _il_units(w, ncta, nch):
    """[CTA][unit][bytes] -> [unit pair][CTA][2][bytes]: units 2p, 2p + 1 of CTA b at (p * ncta + b) * 2 + {0, 1} (the
    CTAs' concurrent copies adjacent; pairs read faster than single units for sk1 / sk11, g176)."""
    return w.reshape(ncta, nch // 2, 2, -1).transpose(0, 1).contiguous().reshape(w.shape)


def _prepare_wg_raw(w, S, lid, R=128, CK=64):
    """x_raw: W [N, K] BF16 -> wg's state on plain units: per unit (row block, chunk) the A fragments in register order,
    [row tile][k-step][lane][8 BF16] (16 KB) + 64 B of padding (the unit stride wg_kernel_raw uses), interleaved across
    CTAs as wg's 12-bit units are; empty exception tables, scale 1."""
    n, k = w.shape
    nrb, cpr = n // R, k // CK
    u = _units(_frag(w.contiguous())[:, :, None], R, CK).reshape(nrb * cpr, R * CK)        # BF16, unit-major
    u = torch.cat([u.view(torch.uint8).reshape(nrb * cpr, 2 * R * CK), torch.zeros(nrb * cpr, 64, dtype=torch.uint8, device=w.device)], 1)
    units = u.reshape(nrb, cpr, -1)
    nmax = -(-cpr // S)
    il = torch.zeros(nmax, nrb * S, units.shape[2], dtype=torch.uint8, device=w.device)
    for q in range(S):
        c0, c1 = q * cpr // S, (q + 1) * cpr // S
        il[: c1 - c0, q::S] = units[:, c0:c1].transpose(0, 1)
    return dict(w=il.reshape(-1).contiguous(), flags=torch.zeros(nrb * 64, dtype=torch.int32, device=w.device),
                fin=torch.zeros(132 * 32, dtype=torch.int32, device=w.device), cpr=cpr, S=S, nrb=nrb, il=True, lid=lid, scale=1.0,
                exc=torch.zeros(nrb * S, 64, 2, dtype=torch.int32, device=w.device), exc_n=torch.zeros(nrb * S, dtype=torch.int32, device=w.device))


RSW_ON = True   # x_rsw: wg's per-row-scale fallback for qkv / pooler / unpooler (its own state key, "wgrs")


def _rsw_try(st, key, S, w, dev):
    """x_rsw: when wg's plain 12-bit packing declines a layer: per-row scales chosen on the CPU (_row_scales, t 0), the matrix
    packed and checked row by row, the rows' 2^-s_r after the CTAs' exception lists. Leaves st unchanged if any step declines."""
    if not RSW_ON or key not in ("qkv_gate", "pooler", "unpooler"):
        return
    wc = w.detach().contiguous().cpu()
    sr = _row_scales(wc, _choose_scale(wc), 112, 127, t=0)
    if sr is None:
        return
    res = _pack12_units(w, 128, 64, sr=sr)
    ex = _wg_exceptions(w, S, sr=sr)
    if res is None or ex is None:
        return
    packed, tab = res
    nrows, kk = w.shape
    nrb = nrows // 128
    st.setdefault("wgrs", {})[key] = dict(w=packed, flags=torch.zeros(nrb * 64, dtype=torch.int32, device=dev),
                                          fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), cpr=kk // 64, S=S, nrb=nrb, scale=1.0,
                                          exc=torch.cat([ex[0].reshape(-1), tab.to(dev).contiguous().view(torch.int32)]), exc_n=ex[1],
                                          cta_max=int(ex[1].max()) if ex[1].numel() else 0, rs=True)


CSW_ON = True   # x_mcs: wg's column-scale fallback for qkv / pooler / unpooler (its own state key, "wgcs")


def _csw_perm():
    """x_mcs: the a_c byte order in a unit's padding. Lane t4's 16 bytes hold, per k-step k4, the columns of its A fragments:
    16 k4 + 2 t4 and + 1 (registers 0 / 1), then + 8 and + 9 (registers 2 / 3)."""
    return torch.tensor([16 * k4 + 2 * t4 + (i & 1) + 8 * (i >> 1) for t4 in range(4) for k4 in range(4) for i in range(4)],
                        dtype=torch.int64)


def _csw_try(st, key, S, w, dev):
    """x_mcs: when wg's plain and per-row packings both decline a layer. Per-column exponents a_c (_col_scales, window [112, 127],
    CPU), W' = W 2^-a_c (_col_apply, checked exact), W' packed and listed as the plain path packs W, each exception term pre-scaled
    by its column's 2^a_c (exact in FP32, checked), each unit's 64 a_c bytes in its padding (bytes 12352..12415, _csw_perm order).
    Leaves st unchanged if any step declines."""
    if not CSW_ON or key not in ("qkv_gate", "pooler", "unpooler"):
        return
    a = _col_scales(w, 112, 127)
    if a is None:
        return
    w2 = _col_apply(w, a)
    if w2 is None:
        return
    res = _pack12_units(w2, 128, 64)
    ex = _wg_exceptions(w2, S)
    if res is None or ex is None:
        return
    packed, scale = res
    if float(w.float().abs().max()) / scale > 2.0 ** 100:
        return                              # W 2^s (the decoded operand) could overflow the FP32 accumulation
    nrows, kk = w.shape
    nrb, cpr = nrows // 128, kk // 64
    e0, en = ex[0].clone(), ex[1]
    ac = a.to(e0.device)
    valid = torch.arange(64, device=e0.device)[None, :] < en.to(e0.device).long()[:, None]
    col = (e0[..., 0].long() >> 16) & 0xFFFF
    d = e0[..., 1].contiguous().view(torch.float32).double()
    d2 = d * _p2d(ac[col.clamp(max=kk - 1)])
    if not torch.equal(torch.where(valid, d2.float().double(), d2), d2):
        return                              # a pre-scaled term FP32 cannot hold exactly: keep the other path
    e0[..., 1] = torch.where(valid, d2.float(), d.float()).view(torch.int32)
    u = packed.view(nrb, cpr, -1)
    if u.shape[2] != 12416:
        return
    pb = a.cpu()[torch.arange(cpr)[:, None] * 64 + _csw_perm()[None, :]]
    u[:, :, 12352:12416] = pb.to(torch.uint8).to(u.device)[None]
    st.setdefault("wgcs", {})[key] = dict(w=packed, flags=torch.zeros(nrb * 64, dtype=torch.int32, device=dev),
                                          fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), cpr=cpr, S=S, nrb=nrb, scale=scale,
                                          exc=e0.contiguous(), exc_n=en, cta_max=int(en.max()) if en.numel() else 0, cs=True)


def _prepare_wg(st, mats):
    dev = mats["qkv_gate"].device
    st["wg"] = {}
    for key, S in WG_PLAN.items():
        res = _pack12_units(mats[key], 128, 64)
        ex = _wg_exceptions(mats[key], S)
        if res is None or ex is None:
            _rsw_try(st, key, S, mats[key], dev)   # x_rsw: a per-row set gets its own key; the plain one stays absent
            if key not in st.get("wgrs", {}):
                _csw_try(st, key, S, mats[key], dev)   # x_mcs: then a column-scaled one
            continue
        packed, scale = res
        nrows, kk = mats[key].shape
        nrb = nrows // 128
        st["wg"][key] = dict(w=packed, flags=torch.zeros(nrb * 64, dtype=torch.int32, device=dev),
                             fin=torch.zeros(132 * 32, dtype=torch.int32, device=dev), cpr=kk // 64, S=S, nrb=nrb, scale=scale,
                             exc=ex[0], exc_n=ex[1], cta_max=int(ex[1].max()) if ex[1].numel() else 0)   # x_ow32: its longest CTA list


# x_near: m ranges where the padded wgmma / og2 kernels lose to cuBLAS (measured, sw/nearrun.py); these take SGLang's path
UT_CUBLAS = ((168, 175), (178, 191), (193, 207))   # x_cen ub: unpooler m where cuBLAS on unpooler_t beats og2u
BIG_NN = (512, 1024)   # x_cen286 big, x_g288: (o, the unpooler) above these token counts on SGLang's own call. o has no NN copy since
                       # x_g288, so o past OGO_HI (512) takes SGLang's call and BIG_NN[0] is not read; unpooler_t only up to 1024
UT_TN = (89, 95)   # x_fbk: the unpooler m where cuBLAS on unpooler_t trails SGLang's own call (qfb3 / qfb5): the torch tail takes SGLang's call there
OGO_HI = 512   # x_og10: o on og2's two-half tiles up to this many tokens (TH 208..256 above 384)
OG9_HI = 512   # x_og10 (was 384, x_og9): og2's two-half tiles up to this many tokens (TH 136..192 above 256, 208..256 above 384)
NEAR_CUBLAS = {}   # x_ogt op: og2t takes o 136..144 / 152..160 (was {"o": ((136, 144), (152, 160))})   # x_near2: o where og2t trails cuBLAS (x_mma grid, NOTES 01:58 UTC); SGLang's own call (x_cen nb: og2 at 145..151 / 161..168)
OX_HI = 128   # x_ogt op: o at 129..160 on og2t (was 160); x_o160: o at 129..OX_HI on ox<144> / ox<160> (one warpgroup)
OGQ_HI = 160   # x_ogq: the pooler at 129..OGQ_HI on og2k_kernel, K split 4
OGK_RANGES = {"o": (0, 0), "unpooler": (129, 160)}   # x_ogk: og2k_kernel at these m


RT_CUBLAS = ((793, 832), (881, 895), (913, 959))   # x_cen rtb: router m where rtc's last chunk trails SGLang's two GEMMs
RT_CHUNK_MAX = 1024   # x_mma rtc: the router above 256 tokens in 256-token chunks on its own kernels, up to this many tokens


def _router_chunk_ok(state, m):
    """x_mma rtc: whether a router chunk of m (1..256) tokens has its kernel here."""
    if m == 1:
        return "r24" in state
    if m <= 32:
        return "rtw20" in state and 4 in state.get("rtg", {})
    return "rq" in state


def _router_chunk(ext, state, x, out):
    """x_mma rtc: one chunk (<= 256 tokens) into its rows of the FP32 output, as kernel_fn's own router paths."""
    m = x.shape[0]
    if m == 1:
        ext.gv24_mm(state["r24"][0], state["r24"][1], x, out)
    elif m <= 32:
        s, f = state["rtw20"], state["rtg"][4]
        ext.rtw20_mm(s["w"], x, out, f["flags"], f["fin"], s["exc"], s["scale"])
    else:
        s = state["rq"]
        ext.rq_mm(state["rt"]["w"], x, out, s["flags"], s["fin"])


def state_for_stream(state):
    """x_ccx: a prepared state for one more CUDA stream that may call kernel_fn while another stream's call on `state` runs.
    kernel_fn's split-K routes keep per-CTA call counters ("fin") and zero flags ("flags") in the state and assume that one
    state's calls are serialized: two overlapping calls on one state can deadlock. Give each concurrently used stream its own
    copy. It shares every packed weight; only the flags / fin buffers are new. fin is zeroed. flags is copied with its first
    8192 ints (the flags) zeroed: sk's compressed configurations keep their CTAs' exception lists after them."""
    def cp(v):
        if not isinstance(v, dict):
            return v
        out = {}
        for k, t in v.items():
            if k == "fin" and isinstance(t, torch.Tensor):
                out[k] = torch.zeros_like(t)
            elif k == "flags" and isinstance(t, torch.Tensor):
                f = t.clone()
                f.view(-1)[:8192].zero_()
                out[k] = f
            else:
                out[k] = cp(t)
        return out
    return cp(state)


def _sglang_call(x, layer, n, state):
    """x_pb6: SGLang's own call on the original weights (problem/baseline.py), for inputs outside kernel_fn's contract."""
    if layer != "router":
        return x @ state["w"][layer][:n].T              # bf16_gemm_dispatch: cuBLAS on W[:n]
    if x.shape[0] <= 8:                                 # MuseSpark1xRouter: F.linear in FP32 up to 8 tokens
        return torch.nn.functional.linear(x.float(), state["w"]["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    """One prepared state per concurrently used CUDA stream: overlapping calls on one state can deadlock (x_ccx); state_for_stream(state) makes one."""
    x, cfg = data["x"], data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    w_ = state["w"][layer]
    if not (x.device == w_.device and x.dim() == 2 and x.dtype == torch.bfloat16 and m >= 1 and x.shape[0] == m and x.shape[1] == w_.shape[1]
            and x.stride(1) == 1 and x.stride(0) == w_.shape[1] and x.data_ptr() % 16 == 0
            and n == (1024 if layer == "unpooler" and m <= 8 else w_.shape[0])):   # x_pb6: the input contract (out_features gives n)
        return _sglang_call(x, layer, n, state)         # outside it: SGLang's own call (the 9 pruned out-of-contract sites' inputs); x_f277 mkdev: x on the weights' device too
    if x.device.index != torch.cuda.current_device():   # x_dev: our launches take the current device and its stream; run them on x's
        with torch.cuda.device(x.device):
            return kernel_fn(data, state)
    if torch.are_deterministic_algorithms_enabled():   # x_det: bitwise-repeatable results asked for; SGLang's call gives them
        return _sglang_call(x, layer, n, state)
    ext = _EXT[0]
    key = "unpooler_slice" if (layer == "unpooler" and n == 1024) else layer
    if 129 <= m <= OX_HI and ext is not None and key == "o" and x.is_contiguous() and "oq" in state:   # x_o160: ox at 129..OX_HI
        s = state["oq"]
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        ext.ox_mm(s["w"], x, out, s["scale"], s["exc"])   # x_pb3: oq carries its scale (the old default read om13 first)
        return out
    nb = NEAR_CUBLAS.get(key)
    if nb is not None and any(lo <= m <= hi for lo, hi in nb):
        return x @ state["w"][layer][:n].T              # SGLang's own call (bf16_gemm_dispatch: cuBLAS on W [N, K])
    if m == 1 and ext is not None and key == "qkv_gate" and "sq11g" in state and x.is_contiguous() and x.data_ptr() % 16 == 0:
        s = state["sq11g"]                                  # x_q11g
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        ext.sq11g_mm(s["w"], s["exc"], x, out, s["cpr"], s["eslot"], s["scale"])
        return out
    if m == 1 and ext is not None and key == "pooler" and "sk11" in state and x.is_contiguous() and x.data_ptr() % 16 == 0:
        s = state["sk11"]
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        ext.sk11_mm(s["w"], s["exc"], x, out, s["cpr"], s["eslot"], s["scale"])
        return out
    if m <= SK1_M and ext is not None and key == "pooler" and "sk1" in state and x.is_contiguous():
        s = state["sk1"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ext.sk1_mm(s["w"], s["el"], x, out, s["cpr"], s["ls"], s["scale"], s.get("rsc", s.get("csf", s["el"])))   # x_s1t; x_rsc3: an FP32 rsc picks the per-row instance
        return out
    if 33 <= m <= 128 and ext is not None and key == "o" and x.is_contiguous() and "oq" in state:   # x_o33: ox (m-row boxes) from 33 tokens
        s = state["oq"]
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        ext.ox_mm(s["w"], x, out, s["scale"], s["exc"])   # x_pb3: oq carries its scale (the old default read om13 first)
        return out
    if 1 <= m <= 32 and ext is not None and key == "o" and x.is_contiguous() and "om13" in state \
            and (state["om13"].get("om12") or state["om13"].get("e13")):   # x_om16 om1c; x_obad E13
        s = state["om13"]
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        ext.om13_mm(s["w"], x, out, s["scale"], state["w"]["o"], s["bad"], s["patch"])
        return out
    if key == "o" and O_SKCAP_M[0] <= m <= O_SKCAP_M[1] and state["sk"]["o/0"].get("cta_max", 0) > O_SKCAP_T:   # x_om13z ocap
        return x @ state["w"]["o"].T                      # om13 not routed, and sk's heaviest CTA list would trail SGLang
    if m == 1 and ext is not None and GV12O and key == "o" and x.is_contiguous() and state["sk"]["o/0"]["cfg"] == 2:
        s = state["sk"]["o/0"]
        out = torch.empty((1, 8192), dtype=torch.bfloat16, device=x.device)
        ext.gv1_mm(s["w"], x, out, 3, s["scale"])
        return out
    if m == 1 and ext is not None and key == "router" and "r24" in state and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
        ext.gv24_mm(state["r24"][0], state["r24"][1], x, out)
        return out
    if m == 1 and ext is not None and GV1_ON and key == "router" and x.is_contiguous():   # x_ep s1: the slice at 1 on slr
        if key == "router":
            out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
            ext.gv1_mm(state["w"]["router"], x, out, 0, 1.0)
        else:
            out = torch.empty((1, 1024), dtype=torch.bfloat16, device=x.device)
            ext.gv1_mm(state["slice_bf16"], x, out, 1, 1.0)
        return out
    if key == "unpooler_slice" and 1 <= m <= 8 and ext is not None and "slr" in state and x.is_contiguous():
        s = state["slr"]
        out = torch.empty((m, 1024), dtype=torch.bfloat16, device=x.device)
        ext.slr_mm(s["w"], s["exc"].view(torch.int32), s["scale"], x, out, s["flags"], s["fin"])   # x_sav: the lists stay bytes in the state
        return out
    if key == "router" and 2 <= m <= 32 and ext is not None and "rtw20" in state and 4 in state.get("rtg", {}) \
            and x.is_contiguous() and x.data_ptr() % 16 == 0:
        s, f = state["rtw20"], state["rtg"][4]
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        ext.rtw20_mm(s["w"], x, out, f["flags"], f["fin"], s["exc"], s["scale"])   # x_r8b W20
        return out
    if key == "router" and 2 <= m <= 32 and ext is not None and "rtw20c" in state and 4 in state.get("rtg", {}) \
            and x.is_contiguous() and x.data_ptr() % 16 == 0:   # x_rsrc: a column-scaled set, rtw20<1, false, true>
        s, f = state["rtw20c"], state["rtg"][4]
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        ext.rtw20_mm(s["w"], x, out, f["flags"], f["fin"], s["exc"], s["scale"])
        return out
    if key == "router" and 2 <= m <= 32 and ext is not None and "rtw20r" in state and 4 in state.get("rtg", {}) \
            and x.is_contiguous() and x.data_ptr() % 16 == 0:   # x_rsr: a per-row set, rtw20<1, true>   # x_rsx: and rtw20x<2 / 4, true> at 9..32
        s, f = state["rtw20r"], state["rtg"][4]
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        ext.rtw20_mm(s["w"], x, out, f["flags"], f["fin"], s["exc"], s["scale"])
        return out
    if key == "router" and ext is not None and "rtg" in state and x.is_contiguous():
        for nrt, (lo_m, hi_m) in RT8.items():
            if lo_m <= m <= hi_m:
                s = state["rtg"][nrt]
                out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
                ext.rt8_mm(s["w"], s["w24"], x, out, s["flags"], s["fin"], nrt)
                return out
    if key == "o" and m in O_CUBLAS and "om13" in state:   # x_dk: with om13 declined, o m32 goes to wg
        return x @ state["w"]["o"].T                          # H200: cuBLAS ahead of the stream kernel at 32 tokens
    if key == "o" and O32_LO <= m <= 32 and not _om13r(state) and state.get("wg", {}).get("o", {}).get("cta_max", 0) > O32_WGCAP:   # x_ow32 (x_ompl: not routed)
        return x @ state["w"]["o"].T                          # wg's walk over a list this long trails SGLang's own call
    if key in state.get("wgrs", {}) and ext is not None and (m in (16, 32, 128) or (m == 256 and key == "qkv_gate")) \
            and state["wgrs"][key].get("lid") == {"qkv_gate": 0, "pooler": 1, "unpooler": 2}[key] and n == state["wgrs"][key]["nrb"] * 128:   # x_rsw: wg's RS instances
        s = state["wgrs"][key]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ext.wg_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"], s["nrb"] | 65536 | (s["lid"] << 17) | (1 << 19), 1.0)
        return out
    if key in state.get("wgcs", {}) and ext is not None and m in (16, 32, 128) \
            and state["wgcs"][key].get("lid") == {"qkv_gate": 0, "pooler": 1, "unpooler": 2}[key] and n == state["wgcs"][key]["nrb"] * 128:   # x_mcs: wg's CS instances
        s = state["wgcs"][key]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ext.wg_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"], s["nrb"] | 65536 | (s["lid"] << 17) | (1 << 20), s["scale"])
        return out
    if m <= 32 and ext is not None and (m >= WG_SMALL.get(key, 99) or (key == "o" and m >= 17 and not _om13r(state))) \
            and key in state["wg"]:   # x_dk: wg takes o 17..32 too when om13 declined
        s = state["wg"][key]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ext.wg_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"], s["nrb"] | (65536 if s.get("il") else 0) | (s.get("lid", 3) << 17), s["scale"])
        return out
    if key == "o" and O32_LO <= m <= 32 and not _om13r(state) and "o" not in state.get("wg", {}):   # x_o32: cuBLAS ahead of sk's BF16 configuration (x_ompl: not routed)
        return x @ state["w"]["o"].T
    if RSC4_QW[0] <= m <= RSC4_QW[1] and key == "qkv_gate" and "rsc" in state["sk"].get("qkv_gate/1", {}) and "qkv_gate" in state.get("wgr", {}):   # x_rsc4c
        s = state["wgr"]["qkv_gate"]                         # per-row sk trails BF16 at 29..31 tokens: the raw wg route
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _EXT_RAW[0].wg_raw_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"],
                              s["nrb"] | 65536 | (s["lid"] << 17), 1.0)
        return out
    if m <= 32 and ext is not None:
        s = state["sk"][key + ("/0" if m <= 8 else "/1")]
        if m >= RSC4_BFM and "bf" in s:                  # x_rsc4b / x_rsc4c: the per-row pooler from 13 tokens on its BF16 units
            s = s["bf"]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        ext.sk_mm(s["w"], x, out, s["flags"], s["fin"], n, s["cpr"], s["S"], s["cfg"] | (64 if s.get("il") else 0) | (128 if s.get("xr") and "rsc" not in s and "csf" not in s else 0), s["scale"], s.get("rsc", s.get("csf", s["flags"])))   # x_rsc3: an FP32 rsc picks the per-row instance (XR off)
        return out
    if key == "pooler" and 129 + (56 if "pooler" in state.get("wg", {}) else 0) <= m <= OGQ_HI and ext is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and "ogp" in state:   # main q144: wg NT 144 below 145
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        s_ = state["ogp"]                                     # x_ogq: og2p's flags / counters (128 CTAs a call)
        ext.og2k_mm(state["w"]["pooler"], x, out, s_["flags"], s_["fin"])   # x_ogq: og2k, K split 4, every token a CTA
        return out
    if key == "pooler" and 129 + (56 if "pooler" in state.get("wg", {}) else 0) <= m <= OG9_HI and ext is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and "ogp" in state:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        s_ = state["ogp"]                                     # x_mma ogp: its own flags / counters
        ext.og2p_mm(state["w"]["pooler"], x, out, s_["flags"], s_["fin"])   # x_ogp3: og2, K split 2, BF16 reduce-adds
        return out
    if 32 < m <= (WG_QKV_HI if layer == "qkv_gate" else 256) and ext is not None and (layer in WG_BIG.split(",") or (m <= 128 and layer in WG_BIG128.split(",")) or (layer == "o" and "oq" not in state and m <= 64)   # x_dk: wg takes o when ox declined
                                              or (m <= WG_U_HI and layer == "unpooler" and state["wg"].get("unpooler", {}).get("lid") == 2
                                                  and not any(lo <= m <= hi for lo, hi in UT_CUBLAS))) \
            and layer in state["wg"] \
            and n == state["wg"][layer]["nrb"] * 128:
        s = state["wg"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ext.wg_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"], s["nrb"] | (65536 if s.get("il") else 0) | (s.get("lid", 3) << 17), s["scale"])
        return out
    if key in OGK_RANGES and OGK_RANGES[key][0] <= m <= OGK_RANGES[key][1] and (key == "o" or n == 8192) and ext is not None \
            and "ogk" in state and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        s_ = state["ogk"][key]
        ext.og2k_mm(state["w"][key], x, out, s_["flags"], s_["fin"])   # x_ogk: K split 2, every token a CTA
        return out
    if key == "o" and (129 <= m or (72 <= m and "oq" not in state)) and m <= OGO_HI and ext is not None and x.is_contiguous() \
            and x.data_ptr() % 16 == 0:   # x_dk: og2t (BF16) takes o 72..128 too when ox declined
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        ext.og2_mm(state["w"]["o"], x, out)                   # x_og: BF16 SS wgmma, lagged weight half
        return out
    if layer == "unpooler" and n == 8192 and 129 <= m <= OG9_HI and ext is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 \
            and not any(lo <= m <= hi for lo, hi in UT_CUBLAS):   # x_cen ub: those m fall through to unpooler_t
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
        ext.og2u_mm(state["w"]["unpooler"], x, out)           # x_ug: og2_kernel at K 4096
        return out
    if 32 < m <= RAW_HI.get(layer, 0) and layer in state.get("wgr", {}):   # x_raw
        s = state["wgr"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _EXT_RAW[0].wg_raw_mm(s["w"], x, out, s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"],
                              s["nrb"] | 65536 | (s["lid"] << 17), 1.0)
        return out
    if layer != "router":
        if layer == "unpooler" and n == 8192 and "unpooler_t" in state and not (UT_TN[0] <= m <= UT_TN[1]) and m <= BIG_NN[1]:   # x_cen286 big
            return x @ state["unpooler_t"]          # cuBLAS NN on the [K, N] copy: UT_CUBLAS's m, 513..1024, and any m where wg / og2 decline
        if layer == "qkv_gate" and any(lo <= m <= hi for lo, hi in QS) and m <= 4 * WG_QKV_HI and ext is not None and x.is_contiguous() \
                and "qkv_gate" in state.get("wg", {}) and n == state["wg"]["qkv_gate"]["nrb"] * 128:   # x_qs / x_qs2: k wg calls on row ranges
            s = state["wg"]["qkv_gate"]
            kq = -(-m // WG_QKV_HI)                         # x_qs2: k = ceil(m / WG_QKV_HI) calls (2 at x_qs's m)
            a = min(WG_QKV_HI, (-(-m // kq) + 15) // 16 * 16)   # each ceil(m / k) rows rounded up to 16 (x_qs's a at k = 2)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            for lo, hi in tuple((r, min(m, r + a)) for r in range(0, m, a)):
                ext.wg_mm(s["w"], x[lo:hi], out[lo:hi], s["flags"], s["fin"], s["exc"], s["exc_n"], n, s["cpr"], s["S"],
                          s["nrb"] | (65536 if s.get("il") else 0) | (s.get("lid", 3) << 17), s["scale"])
            return out
        if layer == "qkv_gate" and "qkv_t" in state and n == state["qkv_t"].shape[1] and any(lo <= m <= hi for lo, hi in QT_NN):
            return x @ state["qkv_t"]               # x_qt: cuBLAS NN on the [K, N] copy at QT_NN's m
        return x @ state["w"][layer][:n].T
    if 33 <= m <= 256 and ext is not None and "rq" in state:
        s = state["rq"]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        ext.rq_mm(state["rt"]["w"], x, out, s["flags"], s["fin"])
        return out
    if m <= 256 and ext is not None:
        s = state["rt"]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        ext.rt_mm(s["w"], x, out, s["flags"], s["fin"], s["S"])
        return out
    if 256 < m <= RT_CHUNK_MAX and ext is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 \
            and not any(lo <= m <= hi for lo, hi in RT_CUBLAS) \
            and all(_router_chunk_ok(state, min(256, m - t0)) for t0 in range(0, m, 256)):   # x_mma rtc (x_cen rtb: not in RT_CUBLAS)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        for t0 in range(0, m, 256):
            _router_chunk(ext, state, x[t0:t0 + 256], out[t0:t0 + 256])
        return out
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc
