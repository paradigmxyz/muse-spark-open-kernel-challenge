# okc: problem=muse_moe_w4a16
"""Two persistent NVFP4 W4A16 MoE kernels (routed experts, top-8 of 256, 32 local experts), dispatched by batch size.

Astra-19 v2: reuse the token-tile count while an expert key is unchanged (astra-16),
use the one-tile kernel through batch 24, and specialize its five-stage pipeline and the
compressed two-tile kernel's four-stage pipeline. Uncompressed two-tile kernels retain
runtime depth selection. M=1 and the large-batch CUDA kernels retain gem-2 v37.

- M <= M4_MAX_M: moe-4's v14 kernel: 8 split-K consumer warps (in-register FP4->BF16 dequant + mma.sync), a TMA
  producer warp with per-expert dynamic claims, 2 epilogue warps; GEMM1 -> SwiGLU act (bf16) -> GEMM2 -> y*(1+w) and
  per-pair sum of squares -> grid barrier -> RMS-norm weighted combine. With moe-1's consumer fixes (per-unit
  accumulator specialization, fused scale pairs, 7-ALU-op decode, mbarrier consumer<->epilogue handoff), moe-2's early
  producer (static weight TMAs before the routing tables) and L2 store hints, and moe-4's activation-row L2 prefetch.
- M >  M4_MAX_M: moe-5's hx2: v14-style cold path for experts with <= 8 tokens plus a hot-expert phase with moe-3's
  pipelined wgmma row-blocks (A = dequantized FP4 from registers, activations from 128B-swizzled smem).

prepare() builds both kernels' lossless repacks of the 32 local experts (pure permutations / re-encodings of the NVFP4
codes and E4M3 scales; values unchanged). Each kernel is its own load_inline module.

moe-2 additions (zspx): the M=1 split-K GEMM2 path (zk1: transposed-W2 units with epoch-tagged act chunks, red.v4
accumulators, last-arriver combine with post_norm_w in smem + per-expert barriers + lean combine compute), and
compile-time 'seq' (M=1: always, two-tile kernel: never) + compile-time M in the M=1 instantiation (dead paths drop out).

moe-2 addition (zb): work-weighted CTA balance in the M<=56 two-tile kernel: units of virtual experts with > 8
tokens carry 2 token tiles (cost 5 vs 4), so home-CTA shares and the steal scan use work instead of unit counts
(cumulative work kept in VEnt.pad, no extra shared memory).
M>56 (zh = moe-5 zg2 + moe-2 hx start): moe-4's czg2 hx (cold mbarrier handoff, batched hot-row gather) + moe-3's cz15
work-proportional cold steal pick + hot-CTA cost scale 0.8; cold CTAs issue their statically owned first unit's TMA
right after the routing and consume the first claim atomic only after the start barrier.
"""
import torch

M4_MAX_M = 56

# ===================== moe-4 v14 =====================


from typing import TypedDict

import torch

M4_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

namespace moe4 {

constexpr int H = 4096, I = 4096, NLOC = 32;
constexpr int NCW = 8;                  // consumer warps (0..7); warp 8 = producer; warps 9,10 = epilogue (alternating units)
constexpr int NTHR = (NCW + 3) * 32;
constexpr int UNITG5 = 35456;           // 5-bit per-unit compressed unit: 32768 codes + 2048 lo + 512 hi + 128 base/pad
constexpr int UNITG6 = 35840;           // 6-bit global-base compressed unit: 32768 codes + 2048 lo + 1024 hi
constexpr int UNIT = 36864;             // 16 rows x 4096 k: 32768 B codes + 4096 B scales
constexpr int U1 = 512, U2 = 256;
constexpr int QN = 32;                  // issue queue length (> NS + 2)
constexpr int BAR_START = 5, BAR_ROUTE = 6;
constexpr int NSTAT = 3;                // static (claim-free) weight units per CTA issued straight from the ids

struct Params {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* w2; const float* gsall; const float* normw;
  __nv_bfloat16* act; float* yhat; float* ss; __nv_bfloat16* out;
  int* p1done; int* bar; int* claims;
  int M; int local_start; int nstages; int evict_first; int seq_max_m; int last_cta_max_m;
  const uint8_t* w2t; unsigned long long* actg; float* yacc; int* bark;   // (moe-2 zk1) M=1 split-K GEMM2
  const __nv_bfloat16* pnw;               // (moe-2 NWS) post_norm_w, bf16
  const uint8_t* w13g; const uint8_t* w2g; uint32_t csb4;   // (moe-7 CSG)
};
// 5-bit per-unit decode (CS == 1)
__device__ __forceinline__ uint2 cs5_half(const uint8_t* st, int cw, int L, int hh, uint32_t base4) {
  const uint32_t lo = *reinterpret_cast<const uint32_t*>(st + 32768 + (cw * 32 + L) * 8 + hh * 4);
  const uint32_t h8 = (uint32_t)*reinterpret_cast<const uint16_t*>(st + 34816 + (cw * 32 + L) * 2) >> (8 * hh);
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | (((h8 & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((((h8 >> 4) & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  return r;
}
__device__ __forceinline__ uint32_t cs5_s2(uint2 lo, uint32_t hp, uint32_t bias2, int jj) {
  if (jj == 0) return (lo.x & 0x001F001Fu) * 16u + bias2;
  if (jj == 1) return ((lo.x >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 2) return ((lo.x >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 3) return (lo.y & 0x001F001Fu) * 16u + bias2;
  if (jj == 4) return ((lo.y >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 5) return ((lo.y >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 6) return (((hp & 0x000F000Fu) | ((lo.x >> 11) & 0x00100010u)) * 16u) + bias2;
  return ((hp & 0x00F000F0u) | ((lo.y >> 7) & 0x01000100u)) + bias2;
}
__device__ __forceinline__ uint4 cs5_full(const uint8_t* st, int cw, int L) {
  const uint32_t b4 = (uint32_t)st[35328] * 0x01010101u;
  const uint2 h0 = cs5_half(st, cw, L, 0, b4), h1 = cs5_half(st, cw, L, 1, b4);
  return make_uint4(h0.x, h0.y, h1.x, h1.y);
}
// 6-bit global-base decode (CS == 2)
__device__ __forceinline__ uint2 csg_dec8(uint32_t lo, uint32_t hi, int hh, uint32_t base4) {
  hi >>= 4 * hh;
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((hi << 2) & 0x30303030u)) + base4;
  return r;
}
__device__ __forceinline__ uint2 csg_half(const uint8_t* st, int cw, int L, int hh, uint32_t base4) {
  return csg_dec8(*reinterpret_cast<const uint32_t*>(st + 32768 + (cw * 32 + L) * 8 + hh * 4),
                  *reinterpret_cast<const uint32_t*>(st + 34816 + (cw * 32 + L) * 4), hh, base4);
}
__device__ __forceinline__ uint4 csg_full(const uint8_t* st, int cw, int L, uint32_t base4) {
  const uint2 lo = *reinterpret_cast<const uint2*>(st + 32768 + (cw * 32 + L) * 8);
  const uint32_t hi = *reinterpret_cast<const uint32_t*>(st + 34816 + (cw * 32 + L) * 4);
  const uint2 a = csg_dec8(lo.x, hi, 0, base4), b = csg_dec8(lo.y, hi, 1, base4);
  return make_uint4(a.x, a.y, b.x, b.y);
}
constexpr int SI_PIECE = 9216, PSC = 8960;
constexpr int UNITC = 35456, SI_PIECEC = 8832, M1C_HDR = 35328;   // UNITC: 128-B multiple   // (moe-2 M1C) compressed unit, GEMM2 slice, header offset          // (1024-row block, 16-column slice) piece of the transposed W2: 8 KB codes + 1 KB scales

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
DEV uint64_t make_policy(int evict_first) {
  uint64_t p;
  if (evict_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEV void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}
DEV void tma_load_1d_nohint(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
DEV uint64_t policy_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void st_bf16_last(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(pol) : "memory"); }
DEV void st_f32_last(float* a, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(pol) : "memory"); }
DEV int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// poison-marked activations: whole bf16x2 words (single-copy atomic), 0xFFFFFFFF = not written yet
DEV void st_act2_last(void* a, uint32_t v, uint64_t pol) {
  asm volatile("st.relaxed.gpu.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(v), "l"(pol) : "memory"); }
DEV uint4 ld_poll16(const void* a) {   // no memory clobber: independent loads may issue back to back
  uint4 r; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a)); return r; }
DEV bool has_poison2(const uint4 a, const uint4 b) {
  return (a.x == 0xFFFFFFFFu) | (a.y == 0xFFFFFFFFu) | (a.z == 0xFFFFFFFFu) | (a.w == 0xFFFFFFFFu) |
         (b.x == 0xFFFFFFFFu) | (b.y == 0xFFFFFFFFu) | (b.z == 0xFFFFFFFFu) | (b.w == 0xFFFFFFFFu);
}
DEV void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2u(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// 8 FP4 codes -> 4 bf16x2 A-fragment registers (value * 2^-126 * scale)
DEV void dequant(uint32_t w, uint32_t Sg, uint32_t Sg8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  uint32_t t = __funnelshift_l(w, w, 28) & 0x00400040u;
  uint32_t o3 = (__funnelshift_l(w, w, 4) & 0x81808180u) | t;
  a0 = hmul2u(o0, Sg); a1 = hmul2u(o1, Sg8); a2 = hmul2u(o2, Sg); a3 = hmul2u(o3, Sg8);
}
DEV uint32_t scale_pair(uint32_t w, uint32_t byte) { return __byte_perm(w, 0u, 0x4040u | byte | (byte << 8)) * 16u + 0x70007000u; }
// both row scales of a block pair in one bf16x2 register S = (S_g, S_g8); HMUL2 broadcasts the half it needs
DEV uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV void dequant2(uint32_t w, uint32_t S, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  uint32_t o3 = ((w << 4) ^ (w >> 4)) & MK;   // moe-3 XOR decode: slot-3 source bits re-encoded in prepare()
  a0 = hmul2_lo(o0, S); a1 = hmul2_hi(o1, S); a2 = hmul2_lo(o2, S); a3 = hmul2_hi(o3, S);
}
// (S_g, S_g8) for block pair byte offset bs (bytes bs, bs+1 of w): one PRMT + one IMAD
DEV uint32_t scale_pair2(uint32_t w, uint32_t bs) { return __byte_perm(w, 0u, 0x4040u | bs | ((bs + 1) << 8)) * 16u + 0x70007000u; }
DEV float silu(float g) { return g / (1.f + __expf(-g)); }

struct VEnt { int e, pstart, ntok, pad; };

DEV void dequant_raw(uint32_t w, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {   // codes * 2^-126, unscaled
  const uint32_t MK = 0x81C081C0u;
  o0 = w & MK; o1 = (w << 6) & MK; o2 = __funnelshift_l(w, w, 26) & MK; o3 = ((w << 4) ^ (w >> 4)) & MK;
}
// (moe-2 pin) same decode, left shifts as IMADs by opaque multipliers m64 = 64, m16 = 16 (FMA pipe in every build)
DEV void dequant_rawm(uint32_t w, uint32_t m64, uint32_t m16, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  const uint32_t MK = 0x81C081C0u;
  o0 = w & MK; o1 = (w * m64) & MK; o2 = __funnelshift_l(w, w, 26) & MK; o3 = ((w * m16) ^ (w >> 4)) & MK;
}
constexpr uint32_t X2_100 = 0x71807180u;  // bf16x2 (2^100, 2^100)

DEV void m1c_dec16(uint2 a, uint32_t bw, uint32_t B0, float* v) {   // (moe-2 M1C) 16 block scales * 2^26 (fp32)
  #pragma unroll
  for (int f = 0; f < 4; ++f) {
    v[f] = __uint_as_float((a.x & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
    v[6 + f] = __uint_as_float((a.y & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
  }
  v[4] = __uint_as_float((a.x & 0x01F00000u) + B0);
  v[10] = __uint_as_float((a.y & 0x01F00000u) + B0);
  v[5] = __uint_as_float(((a.x >> 5) & 0x01F00000u) + B0);
  v[11] = __uint_as_float(((a.y >> 5) & 0x01F00000u) + B0);
  #pragma unroll
  for (int f = 0; f < 3; ++f) v[12 + f] = __uint_as_float((bw & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
  v[15] = __uint_as_float((((a.x >> 10) & 0x00300000u) | ((a.y >> 8) & 0x00C00000u)) + ((bw & 0x8000u) * 512u + B0));
}
template <int NTMAX, bool M1, int SQ = 0, bool W1C = false, int W2C = 0, int CS = 0>     // M1: one-token instantiation (M == 1); SQ: 1 = seq walk, 2 = never, 0 = runtime; W1C/W2C: M=1 compressed scales
__global__ void __launch_bounds__(NTHR, 1) moe_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = M1 ? 1 : p.M, MW = (M + 31) >> 5;   // (moe-2) compile-time M in the M=1 instantiation
  const int NS = M1 ? p.nstages : (NTMAX == 1 ? 5 : (CS != 0 ? 4 : p.nstages));
  const int G = gridDim.x, b = blockIdx.x;
  constexpr int TG = 8 * NTMAX;

  // ---- smem carve-up
  uint8_t* ring = smem;
  constexpr int USZ = (CS == 1 || CS == 3) ? UNITG5 : ((CS == 2) ? UNITG6 : UNIT);   // (moe-7 CSG) ring slot bytes
  size_t off = (size_t)NS * USZ;
  float* red = reinterpret_cast<float*>(smem + off); off += 2 * NCW * 2 * 128 * 4;
  uint4* bsm = reinterpret_cast<uint4*>(smem + off); if (NTMAX > 1) off += NCW * 8 * 2 * 32 * 16;
  float* gss = reinterpret_cast<float*>(smem + off); off += 64 * 4;
  uint64_t* fullb = reinterpret_cast<uint64_t*>(smem + off); off += NS * 8;
  uint64_t* emptyb = reinterpret_cast<uint64_t*>(smem + off); off += NS * 8;
  uint64_t* auxb = reinterpret_cast<uint64_t*>(smem + off); off += 8;
  uint64_t* redfull = reinterpret_cast<uint64_t*>(smem + off); off += 16;    // partial buffer b written by all consumers
  uint64_t* redempty = reinterpret_cast<uint64_t*>(smem + off); off += 16;   // partial buffer b consumed by its epilogue warp
  int* slot_unit = reinterpret_cast<int*>(smem + off); off += 8 * 4;      // one entry per ring slot (NS <= 5)
  int* qunit = reinterpret_cast<int*>(smem + off); off += QN * 4;
  volatile int* qissued = reinterpret_cast<volatile int*>(smem + off); off += 16;
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + off); off += NLOC * MW * 4;
  int* wpre = reinterpret_cast<int*>(smem + off); off += NLOC * MW * 4;
  int* cnt = reinterpret_cast<int*>(smem + off); off += 36 * 4;      // per local expert (32) / prefix + total (33)
  int* offs = reinterpret_cast<int*>(smem + off); off += 36 * 4;
  int* vstart = reinterpret_cast<int*>(smem + off); off += 36 * 4;
  VEnt* vtab = reinterpret_cast<VEnt*>(smem + off); off += (NLOC + (8 * M + TG - 1) / TG + 1) * 16;
  int* pcnt = reinterpret_cast<int*>(smem + off); off += 32 * 4;
  uint32_t* s_ep = reinterpret_cast<uint32_t*>(smem + off); off += 16;   // this call's parity (bar[0] / G & 1)
  uint16_t* toklist = reinterpret_cast<uint16_t*>(smem + off);
  // (moe-2 zk1) M=1 split-K GEMM2 extras
  size_t offk = (off + (size_t)8 * M * 2 + 127) & ~(size_t)127;
  float* kstg = reinterpret_cast<float*>(smem + offk); if (M1) offk += NCW * 2 * 128 * 4;               // bulk-reduce stages
  unsigned long long* actr = reinterpret_cast<unsigned long long*>(smem + offk); if (M1) offk += (size_t)NS * 512;  // act per slot
  uint64_t* cmbb = reinterpret_cast<uint64_t*>(smem + offk); if (M1) offk += 9 * 8;                    // (NWS) per-expert combine data + [8] normw
  int* kmisc = reinterpret_cast<int*>(smem + offk); if (M1) offk += 16;                               // parity, epoch, last
  float* kvtw = reinterpret_cast<float*>(smem + offk); if (M1) offk += 32;
  float* kred = reinterpret_cast<float*>(smem + offk); if (M1) offk += (NCW + 3) * 8 * 4;
  float* krs = reinterpret_cast<float*>(smem + offk); if (M1) offk += 32;
  offk = (offk + 127) & ~(size_t)127;
  const __nv_bfloat16* knw = reinterpret_cast<const __nv_bfloat16*>(smem + offk); if (M1) offk += (size_t)H * 2;   // (NWS) post_norm_w

  // small M: all CTAs walk the experts in order (GEMM2 of early experts overlaps). (moe-2) compile-time where the
  // launcher's fixed seq_max_m (4) decides it: M=1 always, the two-tile kernel (M >= 9) never -> dead paths drop out
  const bool seq = M1 ? true : (NTMAX > 1 ? false : (SQ == 1 ? true : (SQ == 2 ? false : M <= p.seq_max_m)));
  // producer state, set up early by the producer warp (before the routing tables exist) and used by its main loop
  int cphase = 0, cv = 0, nst = 0, pend0 = 0, pend1 = 0, npend = 0, issued = 0, nse = 0, my_static = 0, home = 0;
  int s_eh = 0, s_nh = 1, nfirst = 0;     // deferred static TMAs (issued after the consumers' first activation loads)
  uint64_t pol = 0;
  uint32_t B[8][8];                       // consumer B fragments (x / act rows of the current key)
  const bool early_x = (!M1 && NTMAX == 1 && SQ == 0) ? (M == 1) : M1;   // one token: every GEMM1 key's B is x row 0 -> load it first (M1 <=> M == 1; the runtime form kept in the M=2..4 kernel: its codegen was 1.5..5% faster at bs2)
  if (warp < NCW && early_x) {
    const int g = lane >> 2, q = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int k0 = warp * 512 + jj * 64 + q * 16;
      uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
      if (g == (M1 ? q + 4 * (jj >> 2) : 0)) { L0 = __ldg(reinterpret_cast<const uint4*>(p.x + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(p.x + k0 + 8)); }
      B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w;
      B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
    }
  }
  if (warp == NCW) {
    // ---- early producer: barrier init, warp-level mini routing from the ids, static weight TMAs + first claims
    int raw1 = -1;
    if constexpr (M1) raw1 = lane < 8 ? __ldg(p.ids + lane) : -1;   // one token: load the ids before the init
    int4 pid0 = make_int4(-1, -1, -1, -1), pid1 = make_int4(-1, -1, -1, -1);
    if constexpr (!M1) {
      const int n4 = M * 2;
      if (lane < n4) pid0 = __ldg(reinterpret_cast<const int4*>(p.ids) + lane);
      if (lane + 32 < n4) pid1 = __ldg(reinterpret_cast<const int4*>(p.ids) + lane + 32);
    }
    int kep = 0;
    float ktw = 0.f;
    if constexpr (M1) {                  // (zk1) call epoch (act tags, yacc parity) + routing weights, with the ids
      if (lane == 0) kep = ld_relaxed(p.bark + 1);
      if (lane < 8) ktw = __ldg(p.tw + lane);
    }
    int braw = 0;
    if constexpr (!M1) braw = lane == 31 ? __ldcg(p.bar) : (lane == 30 ? __ldcg(p.bar + 2) : 0);
    if (lane == 0) {
      for (int i = 0; i < NS; ++i) { mbar_init(&fullb[i], 1); mbar_init(&emptyb[i], NCW); }
      mbar_init(auxb, 1);
      if (M1) { for (int i = 0; i < 9; ++i) mbar_init(&cmbb[i], 1); }
      for (int i = 0; i < 2; ++i) { mbar_init(&redfull[i], NCW); mbar_init(&redempty[i], 1); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      *qissued = 0;
    }
    pol = make_policy(p.evict_first);
    int c, ng, vs, V0;
    if constexpr (M1) {
      // one token: expert e has one token iff some id maps to it; VEs are the experts in order
      int nse1 = min(NSTAT, min(NS, U1 / G));
      if (lane == 0) { for (int i = 0; i < nse1; ++i) { qunit[i] = b + i * G; slot_unit[i] = b + i * G; } }
      asm volatile("" : "+r"(nse1));
      int e1;
      asm volatile("sub.s32 %0, %1, %2;" : "=r"(e1) : "r"(raw1), "r"(p.local_start));   // after the init (volatile order)
      const unsigned bits = __reduce_or_sync(0xffffffffu, (raw1 >= 0 && e1 >= 0 && e1 < NLOC) ? (1u << e1) : 0u);
      if (lane == 0 && bits != 0u) {
        constexpr int UB1 = W1C ? UNITC : UNIT;
        const uint8_t* src0 = p.w13 + ((size_t)(__ffs(bits) - 1) * U1 + b) * UB1;
        #pragma unroll
        for (int i = 0; i < NSTAT; ++i)
          if (i < nse1) { mbar_expect_tx(&fullb[i], UB1); tma_load_1d(ring + (size_t)i * USZ, src0 + (size_t)i * G * UB1, UB1, &fullb[i], pol); }
        asm volatile("atom.global.add.s32 %0, [%1], 1;" : "=r"(pend0) : "l"(&p.claims[0]) : "memory");
        asm volatile("atom.global.add.s32 %0, [%1], 1;" : "=r"(pend1) : "l"(&p.claims[0]) : "memory");
      }
      if (lane == 0) { kmisc[0] = kep & 1; kmisc[1] = kep; }
      c = (bits >> lane) & 1u; ng = c; vs = __popc(bits & ((1u << lane) - 1u)); V0 = __popc(bits);
      if (raw1 >= 0 && e1 >= 0 && e1 < NLOC) kvtw[__popc(bits & ((1u << e1) - 1u))] = ktw;   // (zk1) weight of VE rank(e)
    } else {
      pcnt[lane] = 0;
      __syncwarp();
      {
        const int ev[8] = {pid0.x, pid0.y, pid0.z, pid0.w, pid1.x, pid1.y, pid1.z, pid1.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = ev[k] - p.local_start;
          if (ev[k] >= 0 && e >= 0 && e < NLOC) atomicAdd(&pcnt[e], 1);
        }
        for (int i = 256 + lane; i < M * 8; i += 32) {
          const int e = p.ids[i] - p.local_start;
          if (e >= 0 && e < NLOC) atomicAdd(&pcnt[e], 1);
        }
      }
      __syncwarp();
      c = pcnt[lane];
      ng = (c + TG - 1) / TG;
      int ig = ng;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, ig, o); if (lane >= o) ig += y; }
      vs = ig - ng;
      V0 = __shfl_sync(0xffffffffu, ig, 31);       // same virtual-expert count / order as the full routing below
    }
    if (V0 > 0) {
      int fb, fb1, nmax, eh;
      if constexpr (NTMAX == 1) {
        home = seq ? 0 : (int)((unsigned)(b * V0) / (unsigned)G);
        fb = (int)((unsigned)(home * G + V0 - 1) / (unsigned)V0); fb1 = (int)((unsigned)((home + 1) * G + V0 - 1) / (unsigned)V0);
        if (seq) { fb = 0; fb1 = G; }
        nmax = seq ? G : (G + V0 - 1) / V0;                        // max CTAs per VE (identical in every CTA)
        const unsigned own = __ballot_sync(0xffffffffu, ng > 0 && vs <= home && home < vs + ng);
        eh = __ffs(own) - 1;                                       // expert of the home VE
      } else {
        // work-weighted home VE: a unit with 2 token tiles (VE with > 8 tokens) costs 5, else 4
        const int cf = 5, cl = (c - (ng - 1) * TG > 8) ? 5 : 4;
        const int ce = ng > 0 ? (ng - 1) * cf + cl : 0;
        int iw = ce;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, iw, o); if (lane >= o) iw += y; }
        const int we = iw - ce, Wt = __shfl_sync(0xffffffffu, iw, 31);
        int hv = -1, hf0 = 0, hf1 = 0;
        if (!seq) {
          int hw0 = 0, hw1 = 0;
          for (int g = 0; g < ng; ++g) {
            const int w0 = we + g * cf, w1 = w0 + (g == ng - 1 ? cl : cf);
            // ceil(w0*G/Wt) <= b < ceil(w1*G/Wt)  <=>  w0*G <= b*Wt < w1*G
            if (w0 * G <= b * Wt && b * Wt < w1 * G) { hv = vs + g; hw0 = w0; hw1 = w1; }
          }
          if (hv >= 0) { hf0 = (int)((unsigned)(hw0 * G + Wt - 1) / (unsigned)Wt); hf1 = (int)((unsigned)(hw1 * G + Wt - 1) / (unsigned)Wt); }
        }
        const unsigned own = seq ? __ballot_sync(0xffffffffu, ng > 0 && vs == 0) : __ballot_sync(0xffffffffu, hv >= 0);
        eh = __ffs(own) - 1;                                       // expert of the home VE
        home = seq ? 0 : __shfl_sync(0xffffffffu, hv, eh);
        fb = seq ? 0 : __shfl_sync(0xffffffffu, hf0, eh); fb1 = seq ? G : __shfl_sync(0xffffffffu, hf1, eh);
        nmax = seq ? G : (int)((unsigned)(5 * G + Wt - 1) / (unsigned)Wt) + 1;   // >= max CTAs per VE (identical in every CTA)
      }
      const int nh = fb1 - fb;                                     // CTAs statically sharing the home VE
      nse = min(NSTAT, min(NS, U1 / nmax));                        // static rounds (identical for all CTAs / VEs)
      my_static = b - fb;
      cv = home; nst = nse * nh;
      s_eh = eh; s_nh = nh; nfirst = M1 ? nse : 1;   // (moe-5) all static units at once: the two-tile deferral costs ~1.5% at bs16/32 with 2-unit claims
      if (lane == 0) {
        if constexpr (!M1)
        for (int i = 0; i < nse; ++i) {
          const int rb = my_static + i * nh;
          const int u = home * U1 + rb;
          qunit[i] = u; slot_unit[i] = u;
          if (i < nfirst) {
            constexpr int UB1 = (M1 && W1C) ? UNITC : UNIT;   // (moe-2 M1C)
            mbar_expect_tx(&fullb[i], CS ? USZ : UB1);
            tma_load_1d(ring + (size_t)i * USZ, (CS ? p.w13g : p.w13) + ((size_t)eh * U1 + rb) * (CS ? USZ : UB1), CS ? USZ : UB1, &fullb[i], pol);
          }
        }
        __threadfence_block();
        *qissued = nse;
        if constexpr (!M1) {
          asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(pend0) : "l"(&p.claims[cv]), "r"(seq ? 1 : 2) : "memory");
          asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(pend1) : "l"(&p.claims[cv]), "r"(seq ? 1 : 2) : "memory");
        }
      }
      npend = 2; issued = nse;
    }
    if (lane == 0) {
      mbar_expect_tx(auxb, 64 * 4);
      tma_load_1d_nohint(gss, p.gsall, 64 * 4, auxb);
      if (M1) { mbar_expect_tx(&cmbb[8], H * 2); tma_load_1d_nohint((void*)knw, p.pnw, H * 2, &cmbb[8]); }   // (NWS)
    }
    if constexpr (!M1) {
      if (lane == 31) s_ep[0] = ((unsigned)braw / (unsigned)G) & 1u;
      if (lane == 30) s_ep[1] = (uint32_t)braw;
    }
    __syncwarp();
  } else {
    // ---- routing prep (identical in every CTA) by the 10 non-producer warps
    if constexpr (M1) {
      if (warp == 0) {
        const int raw = lane < 8 ? __ldg(p.ids + lane) : -1;
        const int e1 = raw - p.local_start;
        const unsigned bits = __reduce_or_sync(0xffffffffu, (raw >= 0 && e1 >= 0 && e1 < NLOC) ? (1u << e1) : 0u);
        const int has = (bits >> lane) & 1u, rank = __popc(bits & ((1u << lane) - 1u));
        mask[lane] = has ? 1u : 0u; wpre[lane] = 0; cnt[lane] = has; offs[lane] = rank; vstart[lane] = rank;
        if (has) { VEnt v; v.e = lane; v.pstart = rank; v.ntok = 1; v.pad = 0; vtab[rank] = v; toklist[rank] = 0; }
        if (lane == 31) { offs[32] = __popc(bits); vstart[32] = __popc(bits); }
      }
    } else {
    const int rtid = warp < NCW ? tid : tid - 32;
    constexpr int RN = NTHR - 32;
    const int e0 = (rtid < M * 8) ? (__ldg(p.ids + rtid) - p.local_start) : -1;
    const int e1 = (rtid + RN < M * 8) ? (__ldg(p.ids + rtid + RN) - p.local_start) : -1;
    for (int i = rtid; i < NLOC * MW; i += RN) mask[i] = 0u;
    bar_sync(BAR_ROUTE, RN);
    if (e0 >= 0 && e0 < NLOC) { const int t = rtid >> 3; atomicOr(&mask[e0 * MW + (t >> 5)], 1u << (t & 31)); }
    if (e1 >= 0 && e1 < NLOC) { const int t = (rtid + RN) >> 3; atomicOr(&mask[e1 * MW + (t >> 5)], 1u << (t & 31)); }
    bar_sync(BAR_ROUTE, RN);
    if (warp == 0) {
      int c = 0;
      for (int w = 0; w < MW; ++w) { const int pc = __popc(mask[lane * MW + w]); wpre[lane * MW + w] = c; c += pc; }
      cnt[lane] = c;
      int ng = (c + TG - 1) / TG;
      int ic = c, ig = ng;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, ic, o), z = __shfl_up_sync(0xffffffffu, ig, o);
        if (lane >= o) { ic += y; ig += z; }
      }
      offs[lane] = ic - c; vstart[lane] = ig - ng;
      if (lane == 31) { offs[32] = ic; vstart[32] = ig; }
      for (int g = 0; g < ng; ++g) {
        VEnt v; v.e = lane; v.pstart = ic - c + g * TG; v.ntok = min(TG, c - g * TG); v.pad = 0;
        vtab[ig - ng + g] = v;
      }
      if constexpr (NTMAX > 1) {
        const int cf = 5, cl = (c - (ng - 1) * TG > 8) ? 5 : 4;
        const int ce = ng > 0 ? (ng - 1) * cf + cl : 0;
        int iw = ce;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, iw, o); if (lane >= o) iw += y; }
        for (int g = 0; g < ng; ++g) vtab[ig - ng + g].pad = iw - ce + g * cf;
        if (lane == 31) vstart[35] = iw;
      }
      __syncwarp();
    }
    bar_sync(BAR_ROUTE, RN);
    if (e0 >= 0 && e0 < NLOC) {
      const int t = rtid >> 3, w = t >> 5;
      toklist[offs[e0] + wpre[e0 * MW + w] + __popc(mask[e0 * MW + w] & ((1u << (t & 31)) - 1u))] = t;
    }
    if (e1 >= 0 && e1 < NLOC) {
      const int t = (rtid + RN) >> 3, w = t >> 5;
      toklist[offs[e1] + wpre[e1 * MW + w] + __popc(mask[e1 * MW + w] & ((1u << (t & 31)) - 1u))] = t;
    }
    }
  }
  __syncthreads();
  const int V = vstart[32];
  const uint32_t par = s_ep[0];
  __nv_bfloat16* const actc = p.act + (size_t)par * (8 * 56 * I);   // this call's act half
  float* const ssc = p.ss + par * 512;                  // this call's ss half (zeroed by the previous call)
  const int N1 = V * U1;
  const int Wt = (NTMAX > 1 && V > 0) ? vstart[35] : 1;
  auto first_b = [&](int v) {
    if constexpr (NTMAX == 1) return (int)((unsigned)(v * G + V - 1) / (unsigned)V);
    else return (int)((unsigned)((v < V ? vtab[v].pad : Wt) * G + Wt - 1) / (unsigned)Wt);
  };
  if (!seq && V > 0 && warp != NCW) {
    if constexpr (NTMAX == 1) home = (int)((unsigned)(b * V) / (unsigned)G);
    else {
      // largest v with first_b(v) <= b: first_b is nondecreasing and first_b(v) <= b <=> pad_v * G <= b * Wt
      int h = 0;
      for (int v0 = 1; v0 < V; v0 += 32) {
        const int v = v0 + lane;
        h += __popc(__ballot_sync(0xffffffffu, v < V && vtab[v].pad * G <= b * Wt));
      }
      home = h;
    }
  }

  if (warp == NCW) {
    // ================= producer warp: claims (2-deep prefetch) + TMA =================
    auto nstat1 = [&](int v) { return seq ? (v == 0 ? G : 0) : first_b(v + 1) - first_b(v); };   // statically owned units / round
    auto nstat = [&](int v) { return cphase ? nstat1(v) : nse * nstat1(v); };                      // phase 0: nse static rounds
    bool ended = false;
    constexpr int M1KST = 15;   // (moe-2) M=1: claim-free static GEMM1 rounds 3->8->15
    int sidx = nse;
    if (M1 && M1KST > nse) nst = M1KST * G;
    if (lane == 0) { pend0 += nst; pend1 += nst; }
    if (!early_x) bar_sync(BAR_START, NCW * 32 + 32);    // keep the consumers' x loads ahead of all but the first static TMAs
    if (lane == 0) {
      for (int i = nfirst; i < nse; ++i) {
        constexpr int UB1 = (M1 && W1C) ? UNITC : UNIT;   // (moe-2 M1C)
        mbar_expect_tx(&fullb[i], CS ? USZ : UB1);
        tma_load_1d(ring + (size_t)i * USZ, (CS ? p.w13g : p.w13) + ((size_t)s_eh * U1 + my_static + i * s_nh) * (CS ? USZ : UB1), CS ? USZ : UB1, &fullb[i], pol);
      }
    }
    int cstep = seq ? 1 : 2;          // units per claim atomic (non-seq: 2, the second served from 'spare')
    auto issue_claim = [&]() { int r = 0; if (lane == 0) r = nst + atomicAdd(&p.claims[cphase * 1024 + cv], cstep); return r; };
    int spare = -1;
    bool m1eg = false;                     // (moe-1 M1ENDG) GEMM2 pool nearly exhausted -> shallow claiming
    constexpr int M1KEND = 3, M1THR = 3;
    auto next_claim = [&]() -> int {
      if (seq && M <= 2) {
        if (M1 && cphase == 0 && sidx < M1KST) {
          const int gs = b + sidx * G; ++sidx;
          if (gs < V * U1) return gs;
          sidx = M1KST;
        }
        while (true) {
          const int limit = cphase ? U2 : U1;
          if (npend == 0) { pend0 = issue_claim(); npend = 1; }
          const int gi = __shfl_sync(0xffffffffu, pend0, 0);
          pend0 = pend1; --npend;
          if (gi < V * limit) {
            if (M1 && cphase == 1 && gi >= V * limit - M1THR * G) m1eg = true;
            if (npend < (M1 ? 1 : 2) && !(M1 && m1eg)) { if (npend == 0) pend0 = issue_claim(); else pend1 = issue_claim(); ++npend; }   // (moe-2) M=1: claim prefetch depth 1
            return cphase ? N1 + gi : gi;
          }
          if (cphase == 0) {
            cphase = 1; cv = 0; nst = G;
            pend0 = (lane == 0) ? my_static : 0; pend1 = issue_claim(); npend = 2;
            continue;
          }
          return -1;
        }
      }
      if (spare >= 0) { const int r = spare; spare = -1; return r; }
      while (true) {
        const int limit = cphase ? U2 : U1;
        if (npend == 0) { pend0 = issue_claim(); npend = 1; }
        const int rb = __shfl_sync(0xffffffffu, pend0, 0);
        pend0 = pend1; --npend;
        if (rb < limit) {
          const bool was_c2 = (cstep == 2);
          if (cphase == 1 && npend == 0 && rb >= limit - 8 * s_nh) cstep = 1;
          if (npend < 1 && !(cphase == 1 && cstep == 1)) { pend0 = issue_claim(); ++npend; }   // (moe-6) claim prefetch depth 1
          if (was_c2 && rb + 1 < limit && rb >= nst) spare = cphase ? N1 + cv * U2 + rb + 1 : cv * U1 + rb + 1;
          return cphase ? N1 + cv * U2 + rb : cv * U1 + rb;
        }
        npend = 0;   // this expert is exhausted (any prefetched claim is beyond its end too)
        int best = -1, bestrem = 0;
        for (int base = 0; base < V; base += 32) {
          const int vv = base + lane;
          int rem = 0;
          if (vv < V) { rem = limit - (nstat(vv) + ld_relaxed(&p.claims[cphase * 1024 + vv])); if (NTMAX > 1 && rem > 0) rem *= (vtab[vv].ntok > 8 ? 5 : 4); }
          int mx = rem;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const unsigned m = __ballot_sync(0xffffffffu, rem == mx && mx > 0);
          if (mx > bestrem && m) { bestrem = mx; best = base + __ffs(m) - 1; }
        }
        if (bestrem <= 0) {
          if (cphase == 0) {
            cphase = 1; cv = home; nst = nstat1(home);
            cstep = seq ? 1 : 2;
            pend0 = (lane == 0) ? my_static : 0; pend1 = issue_claim(); npend = 2;
            continue;
          }
          return -1;
        }
        cv = best; nst = nstat(cv);
        if (cphase == 1) cstep = 1;
        pend0 = issue_claim(); npend = 1;   // (moe-6)
      }
    };
    int pkey = -1;
    int pslot = issued % NS; uint32_t pph = (uint32_t)((issued / NS) + 1) & 1u;   // (moe-2 m4prec) slot / wait parity by recurrence
    while (!ended) {
      const int slot = pslot;
      if (issued >= NS) mbar_wait(&emptyb[slot], pph);
      if (M1 && m1eg && issued >= M1KEND) { const int j = issued - M1KEND; mbar_wait(&emptyb[j % NS], (uint32_t)(j / NS) & 1u); }   // (moe-1 M1ENDG)
      const int u = (V == 0) ? -1 : next_claim();
      if (u >= 0) {
        const int pass = u >= N1;
        const int uu = pass ? u - N1 : u;
        const int v = pass ? uu / U2 : uu / U1;
        const int key = v * 2 + pass;
        (void)key; (void)pkey;      // (moe-4) no activation-row L2 prefetch at key changes: it queued ahead of claims/polls on the H200
      }
      if (lane == 0) {
        qunit[issued % QN] = u;
        slot_unit[slot] = u;
        if (u >= 0) {
          const int pass = u >= N1;
          const int uu = pass ? u - N1 : u;
          const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
          if (M1 && pass) {   // (zk1) rows 1024*(rb&3).. x columns 64*(rb>>2).. of the transposed W2 + the chunk's tagged act
            if constexpr (W2C > 0) {
              constexpr int UW2 = (W2C == 1) ? UNITC : UNITG6;
              const uint8_t* srcc = p.w2t + (((size_t)vtab[v].e * 4 + (rb & 3)) * 64 + (rb >> 2)) * UW2;
              mbar_expect_tx(&fullb[slot], UW2 + 256);
              tma_load_1d(ring + (size_t)slot * UNIT, srcc, UW2, &fullb[slot], pol);
            } else {
            const uint8_t* srct = p.w2t + (((size_t)vtab[v].e * 4 + (rb & 3)) * 256 + 4 * (rb >> 2)) * SI_PIECE;
            mbar_expect_tx(&fullb[slot], UNIT + 256);
            tma_load_1d(ring + (size_t)slot * UNIT, srct, UNIT, &fullb[slot], pol);
            }
            tma_load_1d_nohint(actr + (size_t)slot * 64, p.actg + ((((size_t)v * I) >> 1) + 32 * (rb >> 2)), 256, &fullb[slot]);   // (PACK)
          } else {
          if constexpr (M1 && W1C) {   // (moe-2 M1C) M=1 GEMM1 units from the compressed copy
            const uint8_t* srcc = p.w13 + ((size_t)vtab[v].e * U1 + rb) * UNITC;
            mbar_expect_tx(&fullb[slot], UNITC);
            tma_load_1d(ring + (size_t)slot * UNIT, srcc, UNITC, &fullb[slot], pol);
          } else {
          const uint8_t* src = pass ? (CS ? p.w2g : p.w2) + ((size_t)vtab[v].e * U2 + rb) * USZ : (CS ? p.w13g : p.w13) + ((size_t)vtab[v].e * U1 + rb) * USZ;
          mbar_expect_tx(&fullb[slot], USZ);
          tma_load_1d(ring + (size_t)slot * USZ, src, USZ, &fullb[slot], pol);
          }
          }
        } else {
          mbar_arrive(&fullb[slot]);
          qunit[(issued + 1) % QN] = -1;      // second end marker for the other epilogue warp
        }
        __threadfence_block();
        *qissued = issued + 1 + (u < 0 ? 1 : 0);
      }
      if (u < 0) ended = true;
      ++issued;
      if (++pslot == NS) { pslot = 0; pph ^= 1u; }
      __syncwarp();
    }
    __syncwarp();
  } else if (warp > NCW) {
    // ================= epilogue warps: unit k handled by warp NCW+1+(k&1) =================
    const int ew = warp - NCW - 1;          // 0 or 1
    const int buf = ew;
    if (lane == 0) mbar_arrive(&redempty[buf]);     // partial buffer starts free (phase 0)
    if constexpr (!M1) {
      uint4* a4 = reinterpret_cast<uint4*>(p.act + (size_t)(par ^ 1u) * (8 * 56 * I));
      const int n4 = (int)s_ep[1] * (I / 8);
      for (int i = b * 64 + ew * 32 + lane; i < n4; i += G * 64) a4[i] = make_uint4(~0u, ~0u, ~0u, ~0u);
    }
    mbar_wait(auxb, 0);
    const int g = lane >> 2, q = lane & 3;
    const uint64_t polL = policy_last();
    if constexpr (M1) {
      // (zk1) GEMM2 units bypass the epilogue: GEMM1 unit number g1i (in issue order) goes to warp g1i & 1
      const unsigned long long eptag = (unsigned long long)(unsigned)kmisc[1] << 32;
      if (b < H / 32) {                  // zero rows [32b, 32b+32) of the other parity's 8 accumulators (next call's)
        const int t = ew * 32 + lane;
        *reinterpret_cast<float4*>(p.yacc + ((size_t)(kmisc[0] ^ 1) * 8 + (t >> 3)) * H + b * 32 + (t & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      int g1i = 0;
      for (int k = 0; ; ++k) {
        while (*qissued <= k) { }
        const int u = qunit[k % QN];
        if (u < 0) break;
        if (u >= N1) continue;
        const int jq = g1i >> 1, mine = (g1i & 1) == ew;
        ++g1i;
        if (!mine) continue;
        const int v = u / U1, rb = u % U1;
        const float gs = gss[vtab[v].e];
        mbar_wait(&redfull[buf], jq & 1);
        const float* rbuf = red + buf * (NCW * 2 * 128);
        float sx = 0.f, sz = 0.f;
        #pragma unroll
        for (int w = 0; w < NCW; ++w) { const float4 t4 = *reinterpret_cast<const float4*>(rbuf + (w * 2) * 128 + lane * 4); sx += t4.x; sz += t4.z; }
        __syncwarp();
        if (lane == 0) mbar_arrive(&redempty[buf]);
        sx += __shfl_xor_sync(0xffffffffu, sx, 1); sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        sz += __shfl_xor_sync(0xffffffffu, sz, 1); sz += __shfl_xor_sync(0xffffffffu, sz, 2);
        {                                   // (moe-2 PACK) columns g, g+1 -> one tagged word {epoch, bf16 pair}
          const unsigned ab = __bfloat16_as_ushort(__float2bfloat16(silu(sx * gs) * (sz * gs)));
          const unsigned nb = __shfl_down_sync(0xffffffffu, ab, 4);   // lane + 4 = column g + 1
          if (q == 0 && !(g & 1)) p.actg[(((size_t)v * I + rb * 8 + g) >> 1)] = eptag | ((unsigned long long)nb << 16) | ab;
        }
      }
    } else
    for (int k = ew; ; k += 2) {
      while (*qissued <= k) { }
      const int u = qunit[k % QN];
      if (u < 0) break;
      const int pass = u >= N1;
      const int uu = pass ? u - N1 : u;
      const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
      const VEnt ve = vtab[v];
      const int ntw = (ve.ntok + 7) >> 3;
      const float gs = gss[pass * 32 + ve.e];
      float w0 = 0.f, w1 = 0.f;
      if (pass) { w0 = __ldg(p.normw + rb * 16 + g); w1 = __ldg(p.normw + rb * 16 + g + 8); }
      mbar_wait(&redfull[buf], (k >> 1) & 1);
      const float* rbuf = red + buf * (NCW * 2 * 128);
      float4 s4[NTMAX];
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        s4[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nt < ntw) {
          #pragma unroll
          for (int w = 0; w < NCW; ++w) {
            const float4 t4 = *reinterpret_cast<const float4*>(rbuf + (w * 2 + nt) * 128 + lane * 4);
            s4[nt].x += t4.x; s4[nt].y += t4.y; s4[nt].z += t4.z; s4[nt].w += t4.w;
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&redempty[buf]);
      if constexpr (M1) {   // consumers left per-lane (column-pair) partials: sum the 4 lanes of each row
        s4[0].x += __shfl_xor_sync(0xffffffffu, s4[0].x, 1); s4[0].x += __shfl_xor_sync(0xffffffffu, s4[0].x, 2);
        s4[0].z += __shfl_xor_sync(0xffffffffu, s4[0].z, 1); s4[0].z += __shfl_xor_sync(0xffffffffu, s4[0].z, 2);
      }
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt >= ntw) break;
        const int n0 = nt * 8 + 2 * q, n1 = n0 + 1;
        if (!pass) {
          const int col = rb * 8 + g;
          const __nv_bfloat16 b0 = __float2bfloat16(silu(s4[nt].x * gs) * (s4[nt].z * gs));
          const __nv_bfloat16 b1 = __float2bfloat16(silu(s4[nt].y * gs) * (s4[nt].w * gs));
          const uint32_t h0 = *reinterpret_cast<const unsigned short*>(&b0), h1 = *reinterpret_cast<const unsigned short*>(&b1);
          const uint32_t recv = __shfl_xor_sync(0xffffffffu, (g & 1) ? h0 : h1, 4);
          // even g: token n0, columns (col, col+1) = (h0, recv); odd g: token n1, columns (col-1, col) = (recv, h1)
          const int nn = (g & 1) ? n1 : n0;
          const uint32_t wv = (g & 1) ? (recv | (h1 << 16)) : (h0 | (recv << 16));
          if (nn < ve.ntok) st_act2_last(actc + (size_t)(ve.pstart + nn) * I + (col & ~1), wv, polL);
        } else {
          const int c0 = rb * 16 + g, c1 = c0 + 8;
          const float w0g = w0 * gs, w1g = w1 * gs;
          const float y00 = s4[nt].x * w0g, y01 = s4[nt].y * w0g, y10 = s4[nt].z * w1g, y11 = s4[nt].w * w1g;
          if (n0 < ve.ntok) { st_f32_last(p.yhat + (size_t)(ve.pstart + n0) * H + c0, y00, polL); st_f32_last(p.yhat + (size_t)(ve.pstart + n0) * H + c1, y10, polL); }
          if (n1 < ve.ntok) { st_f32_last(p.yhat + (size_t)(ve.pstart + n1) * H + c0, y01, polL); st_f32_last(p.yhat + (size_t)(ve.pstart + n1) * H + c1, y11, polL); }
          float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
          #pragma unroll
          for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xffffffffu, q0, o); q1 += __shfl_xor_sync(0xffffffffu, q1, o); }
          if (g == 0) {
            if (n0 < ve.ntok) atomicAdd(&ssc[ve.pstart + n0], q0);
            if (n1 < ve.ntok) atomicAdd(&ssc[ve.pstart + n1], q1);
          }
        }
      }
    }
    __syncwarp();
  } else {
    // ================= consumers =================
    const int cw = warp, g = lane >> 2, q = lane & 3;
    int slot = 0; uint32_t ph = 0; int buf = 0; int ucount = 0;
    int cur = -1;
    int cur_ntw = 1;
    auto loadB = [&](int pass, const VEnt& ve) {
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt > 0 && ve.ntok <= 8) break;
        const int n = nt * 8 + g;
        const bool valid = n < ve.ntok;
        const __nv_bfloat16* rowp = nullptr;
        if (valid) rowp = pass ? (p.act + (size_t)(ve.pstart + n) * I) : (p.x + (size_t)toklist[ve.pstart + n] * H);
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int k0 = cw * 512 + jj * 64 + q * 16;
          uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
          if (valid) {
            if (pass) { L0 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
            else { L0 = __ldg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
          }
          if (nt == 0) {
            B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w;
            B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
          } else {
            bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = L0;
            bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = L1;
          }
        }
      }
    };
    // GEMM2: act rows into B / bsm; blocks (jj) holding a poison word are reloaded until complete. 'need' is a
    // snapshot per attempt, so the 16 loads of an attempt do not depend on each other's checks.
    auto loadB2 = [&](const VEnt& ve) {
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt > 0 && ve.ntok <= 8) break;
        const int n = nt * 8 + g;
        const bool valid = n < ve.ntok;
        const __nv_bfloat16* rowp = actc + (size_t)(ve.pstart + (valid ? n : 0)) * I + cw * 512 + q * 16;
        uint32_t okm = valid ? 0u : 0xffu;
        if (!valid) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            if (nt == 0) {
              #pragma unroll
              for (int i = 0; i < 8; ++i) B[jj][i] = 0u;
            } else {
              bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = make_uint4(0, 0, 0, 0);
              bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = make_uint4(0, 0, 0, 0);
            }
          }
        }
        while (true) {
          const uint32_t need = ~okm;
          uint32_t nok = 0;
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            if ((need >> jj) & 1u) {
              const uint4 L0 = ld_poll16(rowp + jj * 64), L1 = ld_poll16(rowp + jj * 64 + 8);
              const bool bad = has_poison2(L0, L1);
              if (nt == 0) {
                B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w; B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
              } else if (!bad) {
                bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = L0;
                bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = L1;
              }
              if (!bad) nok |= 1u << jj;
            }
          }
          okm |= nok;
          if (__all_sync(0xffffffffu, okm == 0xffu)) break;
        }
      }
    };
    auto loadB12 = [&](const VEnt& ve) {   // M=1 GEMM2: column layout like loadB1; the 2^100 factor after completion
      const __nv_bfloat16* rowp = actc + (size_t)ve.pstart * I + cw * 512 + q * 16;
      const uint32_t mine = (g == q) ? 0x0fu : (g == q + 4 ? 0xf0u : 0u);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        #pragma unroll
        for (int i = 0; i < 8; ++i) B[jj][i] = 0u;
      uint32_t okm = ~mine & 0xffu;
      while (true) {
        const uint32_t need = ~okm;
        uint32_t nok = 0;
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          if ((need >> jj) & 1u) {
            const uint4 L0 = ld_poll16(rowp + jj * 64), L1 = ld_poll16(rowp + jj * 64 + 8);
            B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w; B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
            if (!has_poison2(L0, L1)) nok |= 1u << jj;
          }
        }
        okm |= nok;
        if (__all_sync(0xffffffffu, okm == 0xffu)) break;
      }
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        #pragma unroll
        for (int i = 0; i < 8; ++i) B[jj][i] = hmul2u(B[jj][i], X2_100);
    };
    // M=1: token row's block (jj, q) only in column q + 4*(jj/4), times 2^100
    auto loadB1 = [&](int pass, const VEnt& ve) {
      const __nv_bfloat16* rowp = pass ? (p.act + (size_t)ve.pstart * I) : (p.x + (size_t)toklist[ve.pstart] * H);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int k0 = cw * 512 + jj * 64 + q * 16;
        uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
        if (g == q + 4 * (jj >> 2)) {
          if (pass) { L0 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
          else { L0 = __ldg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
        }
        B[jj][0] = hmul2u(L0.x, X2_100); B[jj][1] = hmul2u(L0.y, X2_100); B[jj][2] = hmul2u(L0.z, X2_100); B[jj][3] = hmul2u(L0.w, X2_100);
        B[jj][4] = hmul2u(L1.x, X2_100); B[jj][5] = hmul2u(L1.y, X2_100); B[jj][6] = hmul2u(L1.z, X2_100); B[jj][7] = hmul2u(L1.w, X2_100);
      }
    };
    if constexpr (M1) {
      if (early_x) {
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          #pragma unroll
          for (int i = 0; i < 8; ++i) B[jj][i] = hmul2u(B[jj][i], X2_100);
      }
    }
    if (V > 0) { if (!early_x) { if constexpr (M1) loadB1(0, vtab[home]); else loadB(0, vtab[home]); } cur = home * 2; if constexpr (NTMAX > 1) cur_ntw = (vtab[home].ntok + 7) >> 3; }
    if (!early_x) bar_arrive(BAR_START, NCW * 32 + 32);   // first activation loads issued -> producer may flood TMAs
    bool f2 = false, f4 = false;
    // (zk1) M=1 split-K GEMM2 unit: 4 slices x 8 m-tiles per warp, act of slice j in mma column 2j (lanes g == 2j)
    int gk = 0;
    const unsigned kep = M1 ? (unsigned)kmisc[1] : 0u;
    float* const kya = p.yacc + (size_t)(M1 ? kmisc[0] : 0) * 8 * H;
    uint32_t kM64 = 64u, kM16 = 16u;
    asm volatile("" : "+r"(kM64), "+r"(kM16));
    auto k1_unit = [&](int v, int rb) {
      const uint8_t* st = ring + (size_t)slot * UNIT;
      const unsigned long long* aw = actr + (size_t)slot * 64;
      uint32_t bj0 = 0u, bj1 = 0u;
      bool ok = true;
      const bool bl = g < 8 && !(g & 1);
      if (bl) {                                  // (PACK) slice g/2, k = 4q..4q+3 = packed words 4g+2q, 4g+2q+1
        const ulonglong2 w = *reinterpret_cast<const ulonglong2*>(aw + 4 * g + 2 * q);
        ok = (unsigned)(w.x >> 32) == kep && (unsigned)(w.y >> 32) == kep;
        bj0 = (uint32_t)w.x; bj1 = (uint32_t)w.y;
      }
      if (!__all_sync(0xffffffffu, ok)) {        // the TMA read the act copy before its writes landed: poll it
        if (bl) {
          const unsigned long long* ag = p.actg + ((((size_t)v * I) >> 1) + 32 * (rb >> 2)) + 4 * g + 2 * q;   // (PACK)
          unsigned long long x0, x1;
          do {                                 // relaxed (no acquire/CCTL): every 64-bit word carries its own epoch tag;
            // with ld.acquire polls the V=1 case (every GEMM2 chunk still being written at TMA time) was +8% slower
            asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(x0), "=l"(x1) : "l"(ag));
          }
          while ((unsigned)(x0 >> 32) != kep || (unsigned)(x1 >> 32) != kep);
          bj0 = (uint32_t)x0; bj1 = (uint32_t)x1;
        }
        __syncwarp();
      }
      bj0 = hmul2u(bj0, X2_100); bj1 = hmul2u(bj1, X2_100);
      // (moe-2) block scales decoded before the mma loop (their INT work overlaps it; only FMULs follow the drain)
      auto sfk = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
      float sfv[8][2];
      if constexpr (W2C == 1) {   // (moe-2 M1C) slice q, lane group (cw, g): 16 deltas [i][h] + the unit base
        const uint2 ca = *reinterpret_cast<const uint2*>(st + q * SI_PIECEC + 8192 + (cw * 8 + g) * 8);
        const uint32_t cbw = *reinterpret_cast<const uint16_t*>(st + q * SI_PIECEC + 8704 + (cw * 8 + g) * 2);
        const uint32_t cB0 = (((uint32_t)*reinterpret_cast<const uint16_t*>(st + M1C_HDR + (cw * 8 + g) * 2)) << 16);
        float sv[16]; m1c_dec16(ca, cbw, cB0, sv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { sfv[i][0] = sv[2 * i]; sfv[i][1] = sv[2 * i + 1]; }
      } else {
        uint4 sc;
        if constexpr (W2C == 2) {
          const uint2 lo = *reinterpret_cast<const uint2*>(st + q * PSC + 8192 + (cw * 8 + g) * 8);
          const uint32_t hi = *reinterpret_cast<const uint32_t*>(st + q * PSC + 8704 + (cw * 8 + g) * 4);
          const uint2 a = csg_dec8(lo.x, hi, 0, p.csb4), b2 = csg_dec8(lo.y, hi, 1, p.csb4);
          sc = make_uint4(a.x, a.y, b2.x, b2.y);
        } else {
          sc = *reinterpret_cast<const uint4*>(st + q * SI_PIECE + 8192 + cw * 128 + g * 16);
        }
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) { sfv[i][0] = sfk(scw[i >> 1], (i & 1) * 2); sfv[i][1] = sfk(scw[i >> 1], (i & 1) * 2 + 1); }
      }
      float acc[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (g == 2 * j) ? bj0 : 0u, b1 = (g == 2 * j) ? bj1 : 0u;
        const uint8_t* pj = st + j * ((W2C == 1) ? SI_PIECEC : ((W2C == 2) ? PSC : SI_PIECE));
        const uint4 w0 = *reinterpret_cast<const uint4*>(pj + (cw * 2 + 0) * 512 + lane * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pj + (cw * 2 + 1) * 512 + lane * 16);
        const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t a0, a1, a2, a3;
          dequant_rawm(ws[i], kM64, kM16, a0, a1, a2, a3);
          mma_bf16(acc[i], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&emptyb[slot]);
      if (++slot == NS) { slot = 0; ph ^= 1; }
      float y[8][2];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { y[i][0] = acc[i][0] * sfv[i][0]; y[i][1] = acc[i][2] * sfv[i][1]; }
      // reduce-scatter over the 4 slice lanes: lane q ends with m-tiles 2q, 2q+1
      const bool q0 = q & 1, q1 = (q >> 1) & 1;
      float z[4][2];
      #pragma unroll
      for (int i2 = 0; i2 < 2; ++i2)
        #pragma unroll
        for (int i0 = 0; i0 < 2; ++i0)
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float keep = q0 ? y[4 * i2 + 2 + i0][h] : y[4 * i2 + i0][h];
            const float send = q0 ? y[4 * i2 + i0][h] : y[4 * i2 + 2 + i0][h];
            z[2 * i2 + i0][h] = keep + __shfl_xor_sync(0xffffffffu, send, 1);
          }
      float* sbuf = kstg + cw * 2 * 128;               // generic-proxy stage, then one red.add.v4.f32 per lane
      #pragma unroll
      for (int i0 = 0; i0 < 2; ++i0)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float keep = q1 ? z[2 + i0][h] : z[i0][h];
          const float send = q1 ? z[i0][h] : z[2 + i0][h];
          sbuf[16 * (2 * q + i0) + 8 * h + g] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }
      __syncwarp();
      const float4 r4 = reinterpret_cast<const float4*>(sbuf)[lane];      // rows 4*lane .. 4*lane+3 of this warp's 128
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(kya + (size_t)v * H + (rb & 3) * 1024 + cw * 128 + 4 * lane), "f"(r4.x), "f"(r4.y), "f"(r4.z), "f"(r4.w) : "memory");
      __syncwarp();
      ++gk;
    };
    if constexpr (M1) {
      // (moe-2) two-phase consumer: GEMM1 units first (B live), then GEMM2 units (B dead)
      while (true) {
        mbar_wait(&fullb[slot], ph);
        const int u = slot_unit[slot];
        if (u < 0 || u >= N1) break;           // end, or the first GEMM2 unit (left for the second loop)
        const uint8_t* st0 = ring + (size_t)slot * UNIT;
        {
            float acc4[4][4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) { acc4[s][0] = acc4[s][1] = acc4[s][2] = acc4[s][3] = 0.f; }
            const uint8_t* st = st0;
            // scales of this lane's columns 2q, 2q+1 (blocks of sibling lanes (g, 2q&3), (g, (2q&3)+1), chunks jj = 4*(q>>1)+a)
            const int qs = (2 * q) & 3, hh = q >> 1;
            uint2 sc0, sc1, ca; uint32_t cbw = 0u, cB0 = 0u;
            if constexpr (W1C) {   // (moe-2 M1C) this lane's 16 deltas (10 B) + the unit base
              ca = *reinterpret_cast<const uint2*>(st + 32768 + cw * 320 + lane * 8);
              cbw = *reinterpret_cast<const uint16_t*>(st + 32768 + cw * 320 + 256 + lane * 2);
              cB0 = (((uint32_t)*reinterpret_cast<const uint16_t*>(st + M1C_HDR + (cw * 8 + g) * 2)) << 16);
              (void)qs; (void)hh; sc0 = sc1 = make_uint2(0u, 0u);
            } else {
              sc0 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs) * 16 + hh * 8);
              sc1 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs + 1) * 16 + hh * 8);
              ca = make_uint2(0u, 0u);
            }
            #pragma unroll
            for (int j0 = 0; j0 < 8; j0 += 4) {        // (moe-1 ILV) 4 chunks' words first, then round-robin over acc sets
              uint32_t ws[4][4];
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint4 a = *reinterpret_cast<const uint4*>(st + (cw * 8 + j0 + j) * 512 + lane * 16);
                ws[j][0] = a.x; ws[j][1] = a.y; ws[j][2] = a.z; ws[j][3] = a.w;
              }
              #pragma unroll
              for (int s = 0; s < 4; ++s)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                  uint32_t a0, a1, a2, a3;
                  dequant_rawm(ws[j][s], kM64, kM16, a0, a1, a2, a3);
                  mma_bf16(acc4[j], a0, a1, a2, a3, B[j0 + j][2 * s], B[j0 + j][2 * s + 1]);
                }
            }
            // block scale (bf16 c*16+0x7000 = scale*2^126) as fp32 times 2^-100 (B carried 2^100): bits (c << 20) + 0x3E000000
            auto sf = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
            float yg0 = 0.f, yg1 = 0.f, yh0 = 0.f, yh1 = 0.f;
            if constexpr (W1C) {
              float sv[16]; m1c_dec16(ca, cbw, cB0, sv);
              #pragma unroll
              for (int aa = 0; aa < 4; ++aa) {
                const int bi = (aa < 2 ? 0 : 4) + (aa & 1) * 2;
                yg0 = fmaf(acc4[aa][0], sv[bi], yg0); yg1 = fmaf(acc4[aa][1], sv[8 + bi], yg1);
                yh0 = fmaf(acc4[aa][2], sv[bi + 1], yh0); yh1 = fmaf(acc4[aa][3], sv[8 + bi + 1], yh1);
              }
            } else {
            #pragma unroll
            for (int aa = 0; aa < 4; ++aa) {
              const uint32_t w0s = aa < 2 ? sc0.x : sc0.y, w1s = aa < 2 ? sc1.x : sc1.y;
              const int bg = (aa & 1) * 2;
              yg0 = fmaf(acc4[aa][0], sf(w0s, bg), yg0); yg1 = fmaf(acc4[aa][1], sf(w1s, bg), yg1);
              yh0 = fmaf(acc4[aa][2], sf(w0s, bg + 1), yh0); yh1 = fmaf(acc4[aa][3], sf(w1s, bg + 1), yh1);
            }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(&emptyb[slot]);
            if (++slot == NS) { slot = 0; ph ^= 1; }
            mbar_wait(&redempty[buf], (ucount >> 1) & 1);
            *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2) * 128 + lane * 4) = make_float4(yg0 + yg1, 0.f, yh0 + yh1, 0.f);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&redfull[buf]);
        buf ^= 1; ++ucount;
      }
      while (true) {
        mbar_wait(&fullb[slot], ph);
        const int u = slot_unit[slot];
        if (u < 0) break;
        const int uu = u - N1;
        k1_unit(uu / U2, uu % U2);
      }
    } else {
      while (true) {
        mbar_wait(&fullb[slot], ph);
        // moe-3: slot-only loads first, so their latency overlaps the slot_unit / key logic below (two-tile kernel only:
        // in the one-tile kernel the extra live registers across the key switch cost more than they save)
        const uint8_t* st0 = ring + (size_t)slot * USZ;
        uint4 sc_pre = make_uint4(0, 0, 0, 0), a_pre = make_uint4(0, 0, 0, 0);
        uint2 lo_pre = make_uint2(0, 0);
        uint32_t hp_pre = 0u, bias2_pre = 0x70007000u;
        if constexpr (CS == 1 || CS == 3) {
          lo_pre = *reinterpret_cast<const uint2*>(st0 + 32768 + (cw * 32 + lane) * 8);
          hp_pre = __byte_perm((uint32_t)*reinterpret_cast<const uint16_t*>(st0 + 34816 + (cw * 32 + lane) * 2), 0u, 0x4140u);
          bias2_pre = *reinterpret_cast<const uint32_t*>(st0 + 35328 + (CS == 3 ? ((cw * 32 + lane) >> 3) * 4 : 0));
        }
        if constexpr (NTMAX > 1) {
          if constexpr (CS == 2) sc_pre = csg_full(st0, cw, lane, p.csb4);
          else if constexpr (CS == 0) sc_pre = *reinterpret_cast<const uint4*>(st0 + 32768 + cw * 512 + lane * 16);
        }
        if constexpr (NTMAX > 1 || CS == 1 || CS == 3) {
          a_pre = *reinterpret_cast<const uint4*>(st0 + (cw * 8) * 512 + lane * 16);
        }
        const int u = slot_unit[slot];
        if (u < 0) break;
        const int pass = u >= N1;
        const int uu = pass ? u - N1 : u;
        const int v = pass ? uu / U2 : uu / U1;
        const int key = v * 2 + pass;
        if (!M1 && key != cur) {
          const VEnt ve = vtab[v];
          if constexpr (NTMAX > 1) cur_ntw = (ve.ntok + 7) >> 3;                  // (moe-2) M=1: B never changes (one token; GEMM2 act comes with the unit)
          bool same = false;
          if (!pass && cur >= 0 && (cur & 1) == 0) {
            const VEnt vo = vtab[cur >> 1];
            same = vo.ntok == ve.ntok && __all_sync(0xffffffffu, lane >= ve.ntok || toklist[vo.pstart + lane] == toklist[ve.pstart + lane]);
          }
          cur = key;
          if (pass) { if constexpr (!M1) loadB2(ve); }    // (zk1) the M=1 split-K GEMM2 takes act from its ring slot
          else if (!same) { if constexpr (M1) loadB1(0, ve); else loadB(0, ve); }
        }
        // per-unit specialization: 1 token tile -> 4 independent accumulators (breaks the HMMA dependency chain);
        // 2 token tiles (NTMAX=2 kernel only) -> 2 accumulators per tile
        auto run_unit = [&](auto NTUc, auto ACCc) {
          constexpr int NTU = decltype(NTUc)::value;
          constexpr int AC = decltype(ACCc)::value;
          float acc4[AC][NTU][4];
          #pragma unroll
          for (int s = 0; s < AC; ++s)
            #pragma unroll
            for (int nt = 0; nt < NTU; ++nt) { acc4[s][nt][0] = acc4[s][nt][1] = acc4[s][nt][2] = acc4[s][nt][3] = 0.f; }
          const uint8_t* st = st0;
          uint4 sc = make_uint4(0, 0, 0, 0);
          uint2 lo = make_uint2(0, 0);
          uint32_t hp = 0u, bias2 = 0x70007000u;
          if constexpr (CS == 1 || CS == 3) { lo = lo_pre; hp = hp_pre; bias2 = bias2_pre; }
          else if constexpr (NTMAX > 1) { sc = sc_pre; }
          else if constexpr (CS == 2) sc = csg_full(st, cw, lane, p.csb4);
          else sc = *reinterpret_cast<const uint4*>(st + 32768 + cw * 512 + lane * 16);
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const uint4 a = ((NTMAX > 1 || CS == 1 || CS == 3) && jj == 0) ? a_pre : *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
            uint32_t S2;
            if constexpr (CS == 1 || CS == 3) S2 = cs5_s2(lo, hp, bias2, jj);
            else {
              const uint32_t scw = jj < 2 ? sc.x : (jj < 4 ? sc.y : (jj < 6 ? sc.z : sc.w));
              S2 = scale_pair2(scw, (jj & 1) * 2);
            }
            const uint32_t ws[4] = {a.x, a.y, a.z, a.w};
            uint32_t B1[8];
            if constexpr (NTU > 1) {
              const uint4 q0 = bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane], q1 = bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane];
              B1[0] = q0.x; B1[1] = q0.y; B1[2] = q0.z; B1[3] = q0.w; B1[4] = q1.x; B1[5] = q1.y; B1[6] = q1.z; B1[7] = q1.w;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
              uint32_t a0, a1, a2, a3;
              dequant2(ws[s], S2, a0, a1, a2, a3);
              mma_bf16(acc4[s % AC][0], a0, a1, a2, a3, B[jj][2 * s], B[jj][2 * s + 1]);
              if constexpr (NTU > 1) mma_bf16(acc4[s % AC][1], a0, a1, a2, a3, B1[2 * s], B1[2 * s + 1]);
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&emptyb[slot]);
          if (++slot == NS) { slot = 0; ph ^= 1; }
          float4 out4[NTU];
          #pragma unroll
          for (int nt = 0; nt < NTU; ++nt) {
            float a4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              if constexpr (AC == 4) a4[i] = (acc4[0][nt][i] + acc4[1][nt][i]) + (acc4[2][nt][i] + acc4[3][nt][i]);
              else {
                float t = acc4[0][nt][i];
                #pragma unroll
                for (int s = 1; s < AC; ++s) t += acc4[s][nt][i];
                a4[i] = t;
              }
            }
            out4[nt] = make_float4(a4[0], a4[1], a4[2], a4[3]);
          }
          mbar_wait(&redempty[buf], (ucount >> 1) & 1);
          #pragma unroll
          for (int nt = 0; nt < NTU; ++nt) {
            *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2 + nt) * 128 + lane * 4) = out4[nt];
          }
        };
        auto run_unit1 = [&]() {
          float acc4[4][4];
          #pragma unroll
          for (int s = 0; s < 4; ++s) { acc4[s][0] = acc4[s][1] = acc4[s][2] = acc4[s][3] = 0.f; }
          const uint8_t* st = st0;
          // scales of this lane's columns 2q, 2q+1 (blocks of sibling lanes (g, 2q&3), (g, (2q&3)+1), chunks jj = 4*(q>>1)+a)
          const int qs = (2 * q) & 3, hh = q >> 1;
          uint2 sc0, sc1;
          if constexpr (CS == 1) { const uint32_t b4 = (uint32_t)st[35328] * 0x01010101u; sc0 = cs5_half(st, cw, 4 * g + qs, hh, b4); sc1 = cs5_half(st, cw, 4 * g + qs + 1, hh, b4); }
          else if constexpr (CS == 2) { sc0 = csg_half(st, cw, 4 * g + qs, hh, p.csb4); sc1 = csg_half(st, cw, 4 * g + qs + 1, hh, p.csb4); }
          else {
            sc0 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs) * 16 + hh * 8);
            sc1 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs + 1) * 16 + hh * 8);
          }
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const uint4 a = *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
            const uint32_t ws[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
              uint32_t a0, a1, a2, a3;
              dequant_raw(ws[s], a0, a1, a2, a3);
              mma_bf16(acc4[jj & 3], a0, a1, a2, a3, B[jj][2 * s], B[jj][2 * s + 1]);
            }
          }
          // block scale (bf16 c*16+0x7000 = scale*2^126) as fp32 times 2^-100 (B carried 2^100): bits (c << 20) + 0x3E000000
          auto sf = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
          float yg0 = 0.f, yg1 = 0.f, yh0 = 0.f, yh1 = 0.f;
          #pragma unroll
          for (int aa = 0; aa < 4; ++aa) {
            const uint32_t w0s = aa < 2 ? sc0.x : sc0.y, w1s = aa < 2 ? sc1.x : sc1.y;
            const int bg = (aa & 1) * 2;
            yg0 = fmaf(acc4[aa][0], sf(w0s, bg), yg0); yg1 = fmaf(acc4[aa][1], sf(w1s, bg), yg1);
            yh0 = fmaf(acc4[aa][2], sf(w0s, bg + 1), yh0); yh1 = fmaf(acc4[aa][3], sf(w1s, bg + 1), yh1);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&emptyb[slot]);
          if (++slot == NS) { slot = 0; ph ^= 1; }
          mbar_wait(&redempty[buf], (ucount >> 1) & 1);
          *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2) * 128 + lane * 4) = make_float4(yg0 + yg1, 0.f, yh0 + yh1, 0.f);
        };
        if constexpr (M1) {
          if (pass) { k1_unit(v, uu % U2); continue; }    // (zk1) split-K GEMM2: no partial-buffer handoff
          run_unit1();
        }
        else if (NTMAX == 1 || cur_ntw <= 1) run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else run_unit(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, std::integral_constant<int, 2>{});
        __syncwarp();
        if (lane == 0) mbar_arrive(&redfull[buf]);
        buf ^= 1; ++ucount;
      }
    }
    __syncwarp();
  }


  if constexpr (M1) {
    const int ct = tid;
    __syncthreads();
    if (tid == 0) {
      unsigned arrived;
      asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(&p.bark[0]) : "memory");
      const int last = arrived == (unsigned)(G - 1);
      kmisc[2] = last;
      if (last) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        for (int v = 0; v < V; ++v) {
          mbar_expect_tx(&cmbb[v], H * 4);
          tma_load_1d_nohint(ring + (size_t)v * (H * 4), p.yacc + ((size_t)kmisc[0] * 8 + v) * H, H * 4, &cmbb[v]);
        }
      }
    }
    __syncthreads();
    if (!kmisc[2]) return;
    if (ct == 256) {
      p.bark[0] = 0;
      for (int i = 0; i < V; ++i) { p.claims[i] = 0; p.claims[1024 + i] = 0; }
      atomicAdd(&p.bark[1], 1);
      return;
    }
    if (ct >= 256) return;
    mbar_wait(&cmbb[8], 0);
    const float4* y4s = reinterpret_cast<const float4*>(ring);
    float4 nw[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 w2 = reinterpret_cast<const uint2*>(knw)[ct + 256 * k];
      nw[k] = make_float4(1.f + __uint_as_float(w2.x << 16), 1.f + __uint_as_float(w2.x & 0xFFFF0000u),
                          1.f + __uint_as_float(w2.y << 16), 1.f + __uint_as_float(w2.y & 0xFFFF0000u));
    }
    #pragma unroll 1
    for (int v = 0; v < V; ++v) {
      mbar_wait(&cmbb[v], 0);
      float a[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 y4 = y4s[v * (H / 4) + ct + 256 * k];
        const float y0 = y4.x * nw[k].x, y1 = y4.y * nw[k].y, y2 = y4.z * nw[k].z, y3 = y4.w * nw[k].w;
        a[k] = (y0 * y0 + y1 * y1) + (y2 * y2 + y3 * y3);
      }
      float s = (a[0] + a[1]) + (a[2] + a[3]);
      #pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o2);
      if (lane == 0) red[v * 8 + warp] = s;
    }
    bar_sync(9, 256);
    float4 o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int v = 0; v < V; ++v) {
      const float4 p0 = reinterpret_cast<const float4*>(red + v * 8)[0];
      const float4 p1 = reinterpret_cast<const float4*>(red + v * 8)[1];
      const float a = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
      const float g2 = gss[32 + vtab[v].e];
      const float f = kvtw[v] * g2 * rsqrtf(a * g2 * g2 * (1.f / H) + 1e-8f);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 y4 = y4s[v * (H / 4) + ct + 256 * k];
        o[k].x += f * y4.x; o[k].y += f * y4.y; o[k].z += f * y4.z; o[k].w += f * y4.w;
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 h0 = __floats2bfloat162_rn(o[k].x * nw[k].x, o[k].y * nw[k].y), h1 = __floats2bfloat162_rn(o[k].z * nw[k].z, o[k].w * nw[k].w);
      uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&h0); ov.y = *reinterpret_cast<uint32_t*>(&h1);
      reinterpret_cast<uint2*>(p.out)[ct + 256 * k] = ov;
    }
    return;
  }
  // ---- completion: grid barrier (monotonic counter: never reset) then distributed combine.
  // Each thread prepares its first combine item (pair indices, routing weights) before the barrier.
  const int items = M * (H / 8);
  int it0 = ((warp * G + b) << 5) + lane;   // (moe-6) 32-item warp blocks interleaved over all CTAs
  int pps[8]; float gws[8];
  auto prep = [&](int it) {
    const int t = it >> 9, w = t >> 5;
    const uint32_t mbit = (1u << (t & 31)) - 1u;
    const int4 id0 = __ldg(reinterpret_cast<const int4*>(p.ids + t * 8));
    const int4 id1 = __ldg(reinterpret_cast<const int4*>(p.ids + t * 8 + 4));
    const int ev[8] = {id0.x, id0.y, id0.z, id0.w, id1.x, id1.y, id1.z, id1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = ev[k] - p.local_start;
      pps[k] = -1; gws[k] = 0.f;
      if (ev[k] >= 0 && e >= 0 && e < NLOC) {
        pps[k] = offs[e] + wpre[e * MW + w] + __popc(mask[e * MW + w] & mbit);
        gws[k] = __ldg(p.tw + t * 8 + k);
      }
    }
  };
  // pass 0: producer warp only (its claim loop is done; the consumers are still draining the ring): one dry combine
  // item, every load / store predicated off -> the combine code is in the instruction cache for pass 1
  for (int pass = (warp == NCW) ? 0 : 1; pass < 2; ++pass) {
    const bool dry = pass == 0;
    if (dry) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) { pps[k] = -1; gws[k] = 0.f; }
    } else {
      __syncthreads();
      unsigned target = 0;
      if (tid == 0) {                    // arrive first: release atomic overlaps with prep(it0) below
        unsigned arrived;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(&p.bar[0]) : "memory");
        target = (arrived / (unsigned)G + 1u) * (unsigned)G;
      }
      if (it0 < items) prep(it0);
      if (tid == 0) { while ((unsigned)ld_acquire(&p.bar[0]) - target > 0x7fffffffu) { } }   // no trailing fence
      __syncthreads();


    }
    // ---- combine: out[t] = sum_k g_k * rsqrt(mean(yhat^2)+eps) * yhat
    for (int it = dry ? 0 : it0; it < (dry ? 1 : items); it += G * NTHR) {
      if (!dry && it != it0) prep(it);
      const int c = it & 511, t = it >> 9;
      float sk[8];
      float4 y0[8], y1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (pps[k] >= 0) {
          sk[k] = __ldcg(ssc + pps[k]);
          y0[k] = __ldcg(reinterpret_cast<const float4*>(p.yhat + (size_t)pps[k] * H + c * 8));
          y1[k] = __ldcg(reinterpret_cast<const float4*>(p.yhat + (size_t)pps[k] * H + c * 8 + 4));
        }
      }
      float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (pps[k] >= 0) {
          const float gw = gws[k] * rsqrtf(sk[k] * (1.f / H) + 1e-8f);
          a8[0] += gw * y0[k].x; a8[1] += gw * y0[k].y; a8[2] += gw * y0[k].z; a8[3] += gw * y0[k].w;
          a8[4] += gw * y1[k].x; a8[5] += gw * y1[k].y; a8[6] += gw * y1[k].z; a8[7] += gw * y1[k].w;
        }
      }
      uint4 o;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(a8[0], a8[1]), h1 = __floats2bfloat162_rn(a8[2], a8[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[4], a8[5]), h3 = __floats2bfloat162_rn(a8[6], a8[7]);
      o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
      o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
      if (!dry) *reinterpret_cast<uint4*>(p.out + (size_t)t * H + c * 8) = o;
    }
    if (!dry && b == G - 1) {
      for (int i = tid; i < V; i += NTHR) { p.claims[i] = 0; p.claims[1024 + i] = 0; }
      float* ssn = p.ss + (par ^ 1u) * 512;
      for (int i = tid; i < 512; i += NTHR) ssn[i] = 0.f;
      if (tid == 0) p.bar[2] = offs[32];
    }
  }
}

size_t smem_bytes(int M, int ns, int tg, int usz = UNIT) {
  int MW = (M + 31) / 32;
  size_t s = (size_t)ns * usz + 2 * NCW * 2 * 128 * 4 + (tg > 8 ? NCW * 8 * 2 * 32 * 16 : 0) + 64 * 4
           + ns * 16 + 8 + 32 + 8 * 4 + QN * 4 + 16 + NLOC * MW * 8 + 3 * 36 * 4
           + (NLOC + (8 * M + tg - 1) / tg + 1) * 16 + 32 * 4 + 16 + (size_t)8 * M * 2 + (M == 1 ? 20736 : 0);
  return s + 128;
}

}  // namespace moe4

void moe_launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor gsall, torch::Tensor normw, torch::Tensor act, torch::Tensor yhat,
                torch::Tensor ss, torch::Tensor out, torch::Tensor p1done, torch::Tensor bar, torch::Tensor claims,
                torch::Tensor w2t, torch::Tensor actg, torch::Tensor yacc, torch::Tensor bark, torch::Tensor pnw,
                int64_t local_start, int64_t grid, int64_t nstages, int64_t evict_first, int64_t ntmax_override,
                int64_t seq_max_m, int64_t last_cta_max_m, int64_t m1c, torch::Tensor w13g, torch::Tensor w2g, int64_t csg, int64_t csbase) {
  using namespace moe4;
  Params p; p.seq_max_m = (int)seq_max_m; p.last_cta_max_m = (int)last_cta_max_m;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>(); p.gsall = gsall.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.yhat = yhat.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.p1done = p1done.data_ptr<int>(); p.bar = bar.data_ptr<int>(); p.claims = claims.data_ptr<int>();
  p.w2t = w2t.data_ptr<uint8_t>(); p.actg = reinterpret_cast<unsigned long long*>(actg.data_ptr());
  p.yacc = yacc.data_ptr<float>(); p.bark = bark.data_ptr<int>();
  p.pnw = reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr());
  p.w13g = csg ? w13g.data_ptr<uint8_t>() : nullptr; p.w2g = csg ? w2g.data_ptr<uint8_t>() : nullptr;   // (moe-7 CSG)
  p.csb4 = (uint32_t)csbase * 0x01010101u;
  p.M = (int)x.size(0); p.local_start = (int)local_start; p.evict_first = (int)evict_first;
  TORCH_CHECK(seq_max_m >= 1 && seq_max_m < 9, "seq_max_m: the kernels hardcode seq for M=1 and M>=9");
  int ntmax = p.M <= 16 ? 1 : 2;   // (moe-4 nt16) the leaner one-tile kernel up to bs16 (rare >8-token experts split)
  if (ntmax_override > 0) ntmax = (int)ntmax_override;
  const int tg = 8 * ntmax;
  int ns = (int)nstages;
  const int usz = (p.M > 1 && (csg == 1 || csg == 3)) ? UNITG5 : ((p.M > 1 && csg == 2) ? UNITG6 : UNIT);
  while (ns > 2 && smem_bytes(p.M, ns, tg, usz) > 227 * 1024) --ns;
  p.nstages = ns;
  size_t smem = smem_bytes(p.M, ns, tg, usz);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (ntmax == 1 && p.M == 1 && m1c == 3) {   // both matrices 5-bit compressed
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 1><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1 && m1c == 5) {   // w13 5-bit, w2t 6-bit compressed
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 2><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1 && m1c == 1) {
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 0><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1) {
    cudaFuncSetAttribute(moe_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1) {
    if (p.M <= p.seq_max_m) {
      if (csg == 1) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                      moe_kernel<1, false, 0, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 0, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 0, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
      else { cudaFuncSetAttribute(moe_kernel<1, false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
             moe_kernel<1, false, 0><<<(int)grid, NTHR, smem, stream>>>(p); }
    } else {
      if (csg == 1) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                      moe_kernel<1, false, 2, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 2, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 2, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
      else { cudaFuncSetAttribute(moe_kernel<1, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
             moe_kernel<1, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
    }
  } else {
    if (csg == 1) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    moe_kernel<2, false, 0, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
    else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                         moe_kernel<2, false, 0, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
    else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                         moe_kernel<2, false, 0, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
    else { cudaFuncSetAttribute(moe_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
           moe_kernel<2, false><<<(int)grid, NTHR, smem, stream>>>(p); }
  }
}
"""
# (moe-5 L2NLO) the RL0 module (5 <= M <= 32 only) carries moe-1/moe-2 lean L2N + the lottery-picked unroll
M4_CUDA_SRC_LO = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

namespace moe4 {

constexpr int H = 4096, I = 4096, NLOC = 32;
constexpr int NCW = 8;                  // consumer warps (0..7); warp 8 = producer; warps 9,10 = epilogue (alternating units)
constexpr int NTHR = (NCW + 3) * 32;
constexpr int UNITG5 = 35456;           // 5-bit per-unit compressed unit: 32768 codes + 2048 lo + 512 hi + 128 base/pad
constexpr int UNITG6 = 35840;           // 6-bit global-base compressed unit: 32768 codes + 2048 lo + 1024 hi
constexpr int UNIT = 36864;             // 16 rows x 4096 k: 32768 B codes + 4096 B scales
constexpr int U1 = 512, U2 = 256;
constexpr int QN = 32;                  // issue queue length (> NS + 2)
constexpr int BAR_START = 5, BAR_ROUTE = 6;
constexpr int NSTAT = 3;                // static (claim-free) weight units per CTA issued straight from the ids

struct Params {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* w2; const float* gsall; const float* normw;
  __nv_bfloat16* act; float* yhat; float* ss; __nv_bfloat16* out;
  int* p1done; int* bar; int* claims;
  int M; int local_start; int nstages; int evict_first; int seq_max_m; int last_cta_max_m;
  const uint8_t* w2t; unsigned long long* actg; float* yacc; int* bark;   // (moe-2 zk1) M=1 split-K GEMM2
  const __nv_bfloat16* pnw;               // (moe-2 NWS) post_norm_w, bf16
  const uint8_t* w13g; const uint8_t* w2g; uint32_t csb4;   // (moe-7 CSG)
};
// 5-bit per-unit decode (CS == 1)
__device__ __forceinline__ uint2 cs5_half(const uint8_t* st, int cw, int L, int hh, uint32_t base4) {
  const uint32_t lo = *reinterpret_cast<const uint32_t*>(st + 32768 + (cw * 32 + L) * 8 + hh * 4);
  const uint32_t h8 = (uint32_t)*reinterpret_cast<const uint16_t*>(st + 34816 + (cw * 32 + L) * 2) >> (8 * hh);
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | (((h8 & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((((h8 >> 4) & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  return r;
}
__device__ __forceinline__ uint32_t cs5_s2(uint2 lo, uint32_t hp, uint32_t bias2, int jj) {
  if (jj == 0) return (lo.x & 0x001F001Fu) * 16u + bias2;
  if (jj == 1) return ((lo.x >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 2) return ((lo.x >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 3) return (lo.y & 0x001F001Fu) * 16u + bias2;
  if (jj == 4) return ((lo.y >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 5) return ((lo.y >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 6) return (((hp & 0x000F000Fu) | ((lo.x >> 11) & 0x00100010u)) * 16u) + bias2;
  return ((hp & 0x00F000F0u) | ((lo.y >> 7) & 0x01000100u)) + bias2;
}
__device__ __forceinline__ uint4 cs5_full(const uint8_t* st, int cw, int L) {
  const uint32_t b4 = (uint32_t)st[35328] * 0x01010101u;
  const uint2 h0 = cs5_half(st, cw, L, 0, b4), h1 = cs5_half(st, cw, L, 1, b4);
  return make_uint4(h0.x, h0.y, h1.x, h1.y);
}
// 6-bit global-base decode (CS == 2)
__device__ __forceinline__ uint2 csg_dec8(uint32_t lo, uint32_t hi, int hh, uint32_t base4) {
  hi >>= 4 * hh;
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((hi << 2) & 0x30303030u)) + base4;
  return r;
}
__device__ __forceinline__ uint2 csg_half(const uint8_t* st, int cw, int L, int hh, uint32_t base4) {
  return csg_dec8(*reinterpret_cast<const uint32_t*>(st + 32768 + (cw * 32 + L) * 8 + hh * 4),
                  *reinterpret_cast<const uint32_t*>(st + 34816 + (cw * 32 + L) * 4), hh, base4);
}
__device__ __forceinline__ uint4 csg_full(const uint8_t* st, int cw, int L, uint32_t base4) {
  const uint2 lo = *reinterpret_cast<const uint2*>(st + 32768 + (cw * 32 + L) * 8);
  const uint32_t hi = *reinterpret_cast<const uint32_t*>(st + 34816 + (cw * 32 + L) * 4);
  const uint2 a = csg_dec8(lo.x, hi, 0, base4), b = csg_dec8(lo.y, hi, 1, base4);
  return make_uint4(a.x, a.y, b.x, b.y);
}
constexpr int SI_PIECE = 9216, PSC = 8960;
constexpr int UNITC = 35456, SI_PIECEC = 8832, M1C_HDR = 35328;   // UNITC: 128-B multiple   // (moe-2 M1C) compressed unit, GEMM2 slice, header offset          // (1024-row block, 16-column slice) piece of the transposed W2: 8 KB codes + 1 KB scales

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
DEV uint64_t make_policy(int evict_first) {
  uint64_t p;
  if (evict_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEV void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}
DEV void tma_load_1d_nohint(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
DEV uint64_t policy_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void st_bf16_last(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(pol) : "memory"); }
DEV void st_f32_last(float* a, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(pol) : "memory"); }
DEV int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEV int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// poison-marked activations: whole bf16x2 words (single-copy atomic), 0xFFFFFFFF = not written yet
DEV void st_act2_last(void* a, uint32_t v, uint64_t pol) {
  asm volatile("st.relaxed.gpu.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(v), "l"(pol) : "memory"); }
DEV uint4 ld_poll16(const void* a) {   // no memory clobber: independent loads may issue back to back
  uint4 r; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a)); return r; }
DEV bool has_poison2(const uint4 a, const uint4 b) {
  return (a.x == 0xFFFFFFFFu) | (a.y == 0xFFFFFFFFu) | (a.z == 0xFFFFFFFFu) | (a.w == 0xFFFFFFFFu) |
         (b.x == 0xFFFFFFFFu) | (b.y == 0xFFFFFFFFu) | (b.z == 0xFFFFFFFFu) | (b.w == 0xFFFFFFFFu);
}
DEV void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2u(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// 8 FP4 codes -> 4 bf16x2 A-fragment registers (value * 2^-126 * scale)
DEV void dequant(uint32_t w, uint32_t Sg, uint32_t Sg8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  uint32_t t = __funnelshift_l(w, w, 28) & 0x00400040u;
  uint32_t o3 = (__funnelshift_l(w, w, 4) & 0x81808180u) | t;
  a0 = hmul2u(o0, Sg); a1 = hmul2u(o1, Sg8); a2 = hmul2u(o2, Sg); a3 = hmul2u(o3, Sg8);
}
DEV uint32_t scale_pair(uint32_t w, uint32_t byte) { return __byte_perm(w, 0u, 0x4040u | byte | (byte << 8)) * 16u + 0x70007000u; }
// both row scales of a block pair in one bf16x2 register S = (S_g, S_g8); HMUL2 broadcasts the half it needs
DEV uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV void dequant2(uint32_t w, uint32_t S, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  uint32_t o3 = ((w << 4) ^ (w >> 4)) & MK;   // moe-3 XOR decode: slot-3 source bits re-encoded in prepare()
  a0 = hmul2_lo(o0, S); a1 = hmul2_hi(o1, S); a2 = hmul2_lo(o2, S); a3 = hmul2_hi(o3, S);
}
// (S_g, S_g8) for block pair byte offset bs (bytes bs, bs+1 of w): one PRMT + one IMAD
DEV uint32_t scale_pair2(uint32_t w, uint32_t bs) { return __byte_perm(w, 0u, 0x4040u | bs | ((bs + 1) << 8)) * 16u + 0x70007000u; }
DEV float silu(float g) { return g / (1.f + __expf(-g)); }

struct VEnt { int e, pstart, ntok, pad; };

DEV void dequant_raw(uint32_t w, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {   // codes * 2^-126, unscaled
  const uint32_t MK = 0x81C081C0u;
  o0 = w & MK; o1 = (w << 6) & MK; o2 = __funnelshift_l(w, w, 26) & MK; o3 = ((w << 4) ^ (w >> 4)) & MK;
}
// (moe-2 pin) same decode, left shifts as IMADs by opaque multipliers m64 = 64, m16 = 16 (FMA pipe in every build)
DEV void dequant_rawm(uint32_t w, uint32_t m64, uint32_t m16, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  const uint32_t MK = 0x81C081C0u;
  o0 = w & MK; o1 = (w * m64) & MK; o2 = __funnelshift_l(w, w, 26) & MK; o3 = ((w * m16) ^ (w >> 4)) & MK;
}
constexpr uint32_t X2_100 = 0x71807180u;  // bf16x2 (2^100, 2^100)

DEV void m1c_dec16(uint2 a, uint32_t bw, uint32_t B0, float* v) {   // (moe-2 M1C) 16 block scales * 2^26 (fp32)
  #pragma unroll
  for (int f = 0; f < 4; ++f) {
    v[f] = __uint_as_float((a.x & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
    v[6 + f] = __uint_as_float((a.y & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
  }
  v[4] = __uint_as_float((a.x & 0x01F00000u) + B0);
  v[10] = __uint_as_float((a.y & 0x01F00000u) + B0);
  v[5] = __uint_as_float(((a.x >> 5) & 0x01F00000u) + B0);
  v[11] = __uint_as_float(((a.y >> 5) & 0x01F00000u) + B0);
  #pragma unroll
  for (int f = 0; f < 3; ++f) v[12 + f] = __uint_as_float((bw & (31u << (5 * f))) * (1u << (20 - 5 * f)) + B0);
  v[15] = __uint_as_float((((a.x >> 10) & 0x00300000u) | ((a.y >> 8) & 0x00C00000u)) + ((bw & 0x8000u) * 512u + B0));
}
template <int NTMAX, bool M1, int SQ = 0, bool W1C = false, int W2C = 0, int CS = 0>     // M1: one-token instantiation (M == 1); SQ: 1 = seq walk, 2 = never, 0 = runtime; W1C/W2C: M=1 compressed scales
__global__ void __launch_bounds__(NTHR, 1) moe_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = M1 ? 1 : p.M, MW = (M + 31) >> 5;   // (moe-2) compile-time M in the M=1 instantiation
  const int NS = M1 ? p.nstages : (NTMAX == 1 ? 5 : (CS != 0 ? 4 : p.nstages));
  const int G = gridDim.x, b = blockIdx.x;
  constexpr int TG = 8 * NTMAX;

  // ---- smem carve-up
  uint8_t* ring = smem;
  constexpr int USZ = (CS == 1 || CS == 3) ? UNITG5 : ((CS == 2) ? UNITG6 : UNIT);   // (moe-7 CSG) ring slot bytes
  size_t off = (size_t)NS * USZ;
  float* red = reinterpret_cast<float*>(smem + off); off += 2 * NCW * 2 * 128 * 4;
  uint4* bsm = reinterpret_cast<uint4*>(smem + off); if (NTMAX > 1) off += NCW * 8 * 2 * 32 * 16;
  float* gss = reinterpret_cast<float*>(smem + off); off += 64 * 4;
  uint64_t* fullb = reinterpret_cast<uint64_t*>(smem + off); off += NS * 8;
  uint64_t* emptyb = reinterpret_cast<uint64_t*>(smem + off); off += NS * 8;
  uint64_t* auxb = reinterpret_cast<uint64_t*>(smem + off); off += 8;
  uint64_t* redfull = reinterpret_cast<uint64_t*>(smem + off); off += 16;    // partial buffer b written by all consumers
  uint64_t* redempty = reinterpret_cast<uint64_t*>(smem + off); off += 16;   // partial buffer b consumed by its epilogue warp
  int* slot_unit = reinterpret_cast<int*>(smem + off); off += 8 * 4;      // one entry per ring slot (NS <= 5)
  int* qunit = reinterpret_cast<int*>(smem + off); off += QN * 4;
  volatile int* qissued = reinterpret_cast<volatile int*>(smem + off); off += 16;
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + off); off += NLOC * MW * 4;
  int* wpre = reinterpret_cast<int*>(smem + off); off += NLOC * MW * 4;
  int* cnt = reinterpret_cast<int*>(smem + off); off += 36 * 4;      // per local expert (32) / prefix + total (33)
  int* offs = reinterpret_cast<int*>(smem + off); off += 36 * 4;
  int* vstart = reinterpret_cast<int*>(smem + off); off += 36 * 4;
  VEnt* vtab = reinterpret_cast<VEnt*>(smem + off); off += (NLOC + (8 * M + TG - 1) / TG + 1) * 16;
  int* pcnt = reinterpret_cast<int*>(smem + off); off += 32 * 4;
  uint32_t* s_ep = reinterpret_cast<uint32_t*>(smem + off); off += 16;   // this call's parity (bar[0] / G & 1)
  uint16_t* toklist = reinterpret_cast<uint16_t*>(smem + off);
  // (moe-2 zk1) M=1 split-K GEMM2 extras
  size_t offk = (off + (size_t)8 * M * 2 + 127) & ~(size_t)127;
  float* kstg = reinterpret_cast<float*>(smem + offk); if (M1) offk += NCW * 2 * 128 * 4;               // bulk-reduce stages
  unsigned long long* actr = reinterpret_cast<unsigned long long*>(smem + offk); if (M1) offk += (size_t)NS * 512;  // act per slot
  uint64_t* cmbb = reinterpret_cast<uint64_t*>(smem + offk); if (M1) offk += 9 * 8;                    // (NWS) per-expert combine data + [8] normw
  int* kmisc = reinterpret_cast<int*>(smem + offk); if (M1) offk += 16;                               // parity, epoch, last
  float* kvtw = reinterpret_cast<float*>(smem + offk); if (M1) offk += 32;
  float* kred = reinterpret_cast<float*>(smem + offk); if (M1) offk += (NCW + 3) * 8 * 4;
  float* krs = reinterpret_cast<float*>(smem + offk); if (M1) offk += 32;
  offk = (offk + 127) & ~(size_t)127;
  const __nv_bfloat16* knw = reinterpret_cast<const __nv_bfloat16*>(smem + offk); if (M1) offk += (size_t)H * 2;   // (NWS) post_norm_w

  // small M: all CTAs walk the experts in order (GEMM2 of early experts overlaps). (moe-2) compile-time where the
  // launcher's fixed seq_max_m (4) decides it: M=1 always, the two-tile kernel (M >= 9) never -> dead paths drop out
  const bool seq = M1 ? true : (NTMAX > 1 ? false : (SQ == 1 ? true : (SQ == 2 ? false : M <= p.seq_max_m)));
  // producer state, set up early by the producer warp (before the routing tables exist) and used by its main loop
  int cphase = 0, cv = 0, nst = 0, pend0 = 0, pend1 = 0, npend = 0, issued = 0, nse = 0, my_static = 0, home = 0;
  int s_eh = 0, s_nh = 1, nfirst = 0;     // deferred static TMAs (issued after the consumers' first activation loads)
  uint64_t pol = 0;
  uint32_t B[8][8];                       // consumer B fragments (x / act rows of the current key)
  const bool early_x = (!M1 && NTMAX == 1 && SQ == 0) ? (M == 1) : M1;   // one token: every GEMM1 key's B is x row 0 -> load it first (M1 <=> M == 1; the runtime form kept in the M=2..4 kernel: its codegen was 1.5..5% faster at bs2)
  if (warp < NCW && early_x) {
    const int g = lane >> 2, q = lane & 3;
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int k0 = warp * 512 + jj * 64 + q * 16;
      uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
      if (g == (M1 ? q + 4 * (jj >> 2) : 0)) { L0 = __ldg(reinterpret_cast<const uint4*>(p.x + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(p.x + k0 + 8)); }
      B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w;
      B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
    }
  }
  if (warp == NCW) {
    // ---- early producer: barrier init, warp-level mini routing from the ids, static weight TMAs + first claims
    int raw1 = -1;
    if constexpr (M1) raw1 = lane < 8 ? __ldg(p.ids + lane) : -1;   // one token: load the ids before the init
    int4 pid0 = make_int4(-1, -1, -1, -1), pid1 = make_int4(-1, -1, -1, -1);
    if constexpr (!M1) {
      const int n4 = M * 2;
      if (lane < n4) pid0 = __ldg(reinterpret_cast<const int4*>(p.ids) + lane);
      if (lane + 32 < n4) pid1 = __ldg(reinterpret_cast<const int4*>(p.ids) + lane + 32);
    }
    int kep = 0;
    float ktw = 0.f;
    if constexpr (M1) {                  // (zk1) call epoch (act tags, yacc parity) + routing weights, with the ids
      if (lane == 0) kep = ld_relaxed(p.bark + 1);
      if (lane < 8) ktw = __ldg(p.tw + lane);
    }
    int braw = 0;
    if constexpr (!M1) braw = lane == 31 ? __ldcg(p.bar) : (lane == 30 ? __ldcg(p.bar + 2) : 0);
    if (lane == 0) {
      for (int i = 0; i < NS; ++i) { mbar_init(&fullb[i], 1); mbar_init(&emptyb[i], NCW); }
      mbar_init(auxb, 1);
      if (M1) { for (int i = 0; i < 9; ++i) mbar_init(&cmbb[i], 1); }
      for (int i = 0; i < 2; ++i) { mbar_init(&redfull[i], NCW); mbar_init(&redempty[i], 1); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      *qissued = 0;
    }
    pol = make_policy(p.evict_first);
    int c, ng, vs, V0;
    if constexpr (M1) {
      // one token: expert e has one token iff some id maps to it; VEs are the experts in order
      int nse1 = min(NSTAT, min(NS, U1 / G));
      if (lane == 0) { for (int i = 0; i < nse1; ++i) { qunit[i] = b + i * G; slot_unit[i] = b + i * G; } }
      asm volatile("" : "+r"(nse1));
      int e1;
      asm volatile("sub.s32 %0, %1, %2;" : "=r"(e1) : "r"(raw1), "r"(p.local_start));   // after the init (volatile order)
      const unsigned bits = __reduce_or_sync(0xffffffffu, (raw1 >= 0 && e1 >= 0 && e1 < NLOC) ? (1u << e1) : 0u);
      if (lane == 0 && bits != 0u) {
        constexpr int UB1 = W1C ? UNITC : UNIT;
        const uint8_t* src0 = p.w13 + ((size_t)(__ffs(bits) - 1) * U1 + b) * UB1;
        #pragma unroll
        for (int i = 0; i < NSTAT; ++i)
          if (i < nse1) { mbar_expect_tx(&fullb[i], UB1); tma_load_1d(ring + (size_t)i * USZ, src0 + (size_t)i * G * UB1, UB1, &fullb[i], pol); }
        asm volatile("atom.global.add.s32 %0, [%1], 1;" : "=r"(pend0) : "l"(&p.claims[0]) : "memory");
        asm volatile("atom.global.add.s32 %0, [%1], 1;" : "=r"(pend1) : "l"(&p.claims[0]) : "memory");
      }
      if (lane == 0) { kmisc[0] = kep & 1; kmisc[1] = kep; }
      c = (bits >> lane) & 1u; ng = c; vs = __popc(bits & ((1u << lane) - 1u)); V0 = __popc(bits);
      if (raw1 >= 0 && e1 >= 0 && e1 < NLOC) kvtw[__popc(bits & ((1u << e1) - 1u))] = ktw;   // (zk1) weight of VE rank(e)
    } else {
      pcnt[lane] = 0;
      __syncwarp();
      {
        const int ev[8] = {pid0.x, pid0.y, pid0.z, pid0.w, pid1.x, pid1.y, pid1.z, pid1.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = ev[k] - p.local_start;
          if (ev[k] >= 0 && e >= 0 && e < NLOC) atomicAdd(&pcnt[e], 1);
        }
        for (int i = 256 + lane; i < M * 8; i += 32) {
          const int e = p.ids[i] - p.local_start;
          if (e >= 0 && e < NLOC) atomicAdd(&pcnt[e], 1);
        }
      }
      __syncwarp();
      c = pcnt[lane];
      ng = (c + TG - 1) / TG;
      int ig = ng;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, ig, o); if (lane >= o) ig += y; }
      vs = ig - ng;
      V0 = __shfl_sync(0xffffffffu, ig, 31);       // same virtual-expert count / order as the full routing below
    }
    if (V0 > 0) {
      int fb, fb1, nmax, eh;
      if constexpr (NTMAX == 1) {
        home = seq ? 0 : (int)((unsigned)(b * V0) / (unsigned)G);
        fb = (int)((unsigned)(home * G + V0 - 1) / (unsigned)V0); fb1 = (int)((unsigned)((home + 1) * G + V0 - 1) / (unsigned)V0);
        if (seq) { fb = 0; fb1 = G; }
        nmax = seq ? G : (G + V0 - 1) / V0;                        // max CTAs per VE (identical in every CTA)
        const unsigned own = __ballot_sync(0xffffffffu, ng > 0 && vs <= home && home < vs + ng);
        eh = __ffs(own) - 1;                                       // expert of the home VE
      } else {
        // work-weighted home VE: a unit with 2 token tiles (VE with > 8 tokens) costs 5, else 4
        const int cf = 5, cl = (c - (ng - 1) * TG > 8) ? 5 : 4;
        const int ce = ng > 0 ? (ng - 1) * cf + cl : 0;
        int iw = ce;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, iw, o); if (lane >= o) iw += y; }
        const int we = iw - ce, Wt = __shfl_sync(0xffffffffu, iw, 31);
        int hv = -1, hf0 = 0, hf1 = 0;
        if (!seq) {
          int hw0 = 0, hw1 = 0;
          for (int g = 0; g < ng; ++g) {
            const int w0 = we + g * cf, w1 = w0 + (g == ng - 1 ? cl : cf);
            // ceil(w0*G/Wt) <= b < ceil(w1*G/Wt)  <=>  w0*G <= b*Wt < w1*G
            if (w0 * G <= b * Wt && b * Wt < w1 * G) { hv = vs + g; hw0 = w0; hw1 = w1; }
          }
          if (hv >= 0) { hf0 = (int)((unsigned)(hw0 * G + Wt - 1) / (unsigned)Wt); hf1 = (int)((unsigned)(hw1 * G + Wt - 1) / (unsigned)Wt); }
        }
        const unsigned own = seq ? __ballot_sync(0xffffffffu, ng > 0 && vs == 0) : __ballot_sync(0xffffffffu, hv >= 0);
        eh = __ffs(own) - 1;                                       // expert of the home VE
        home = seq ? 0 : __shfl_sync(0xffffffffu, hv, eh);
        fb = seq ? 0 : __shfl_sync(0xffffffffu, hf0, eh); fb1 = seq ? G : __shfl_sync(0xffffffffu, hf1, eh);
        nmax = seq ? G : (int)((unsigned)(5 * G + Wt - 1) / (unsigned)Wt) + 1;   // >= max CTAs per VE (identical in every CTA)
      }
      const int nh = fb1 - fb;                                     // CTAs statically sharing the home VE
      nse = min(NSTAT, min(NS, U1 / nmax));                        // static rounds (identical for all CTAs / VEs)
      my_static = b - fb;
      cv = home; nst = nse * nh;
      s_eh = eh; s_nh = nh; nfirst = M1 ? nse : 1;   // (moe-5) all static units at once: the two-tile deferral costs ~1.5% at bs16/32 with 2-unit claims
      if (lane == 0) {
        if constexpr (!M1)
        for (int i = 0; i < nse; ++i) {
          const int rb = my_static + i * nh;
          const int u = home * U1 + rb;
          qunit[i] = u; slot_unit[i] = u;
          if (i < nfirst) {
            constexpr int UB1 = (M1 && W1C) ? UNITC : UNIT;   // (moe-2 M1C)
            mbar_expect_tx(&fullb[i], CS ? USZ : UB1);
            tma_load_1d(ring + (size_t)i * USZ, (CS ? p.w13g : p.w13) + ((size_t)eh * U1 + rb) * (CS ? USZ : UB1), CS ? USZ : UB1, &fullb[i], pol);
          }
        }
        __threadfence_block();
        *qissued = nse;
        if constexpr (!M1) {
          asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(pend0) : "l"(&p.claims[cv]), "r"(seq ? 1 : 2) : "memory");
          asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(pend1) : "l"(&p.claims[cv]), "r"(seq ? 1 : 2) : "memory");
        }
      }
      npend = 2; issued = nse;
    }
    if (lane == 0) {
      mbar_expect_tx(auxb, 64 * 4);
      tma_load_1d_nohint(gss, p.gsall, 64 * 4, auxb);
      if (M1) { mbar_expect_tx(&cmbb[8], H * 2); tma_load_1d_nohint((void*)knw, p.pnw, H * 2, &cmbb[8]); }   // (NWS)
    }
    if constexpr (!M1) {
      if (lane == 31) s_ep[0] = ((unsigned)braw / (unsigned)G) & 1u;
      if (lane == 30) s_ep[1] = (uint32_t)braw;
    }
    __syncwarp();
  } else {
    // ---- routing prep (identical in every CTA) by the 10 non-producer warps
    if constexpr (M1) {
      if (warp == 0) {
        const int raw = lane < 8 ? __ldg(p.ids + lane) : -1;
        const int e1 = raw - p.local_start;
        const unsigned bits = __reduce_or_sync(0xffffffffu, (raw >= 0 && e1 >= 0 && e1 < NLOC) ? (1u << e1) : 0u);
        const int has = (bits >> lane) & 1u, rank = __popc(bits & ((1u << lane) - 1u));
        mask[lane] = has ? 1u : 0u; wpre[lane] = 0; cnt[lane] = has; offs[lane] = rank; vstart[lane] = rank;
        if (has) { VEnt v; v.e = lane; v.pstart = rank; v.ntok = 1; v.pad = 0; vtab[rank] = v; toklist[rank] = 0; }
        if (lane == 31) { offs[32] = __popc(bits); vstart[32] = __popc(bits); }
      }
    } else {
    const int rtid = warp < NCW ? tid : tid - 32;
    constexpr int RN = NTHR - 32;
    const int e0 = (rtid < M * 8) ? (__ldg(p.ids + rtid) - p.local_start) : -1;
    const int e1 = (rtid + RN < M * 8) ? (__ldg(p.ids + rtid + RN) - p.local_start) : -1;
    for (int i = rtid; i < NLOC * MW; i += RN) mask[i] = 0u;
    bar_sync(BAR_ROUTE, RN);
    if (e0 >= 0 && e0 < NLOC) { const int t = rtid >> 3; atomicOr(&mask[e0 * MW + (t >> 5)], 1u << (t & 31)); }
    if (e1 >= 0 && e1 < NLOC) { const int t = (rtid + RN) >> 3; atomicOr(&mask[e1 * MW + (t >> 5)], 1u << (t & 31)); }
    bar_sync(BAR_ROUTE, RN);
    if (warp == 0) {
      int c = 0;
      for (int w = 0; w < MW; ++w) { const int pc = __popc(mask[lane * MW + w]); wpre[lane * MW + w] = c; c += pc; }
      cnt[lane] = c;
      int ng = (c + TG - 1) / TG;
      int ic = c, ig = ng;
      #pragma unroll 1
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, ic, o), z = __shfl_up_sync(0xffffffffu, ig, o);
        if (lane >= o) { ic += y; ig += z; }
      }
      offs[lane] = ic - c; vstart[lane] = ig - ng;
      if (lane == 31) { offs[32] = ic; vstart[32] = ig; }
      for (int g = 0; g < ng; ++g) {
        VEnt v; v.e = lane; v.pstart = ic - c + g * TG; v.ntok = min(TG, c - g * TG); v.pad = 0;
        vtab[ig - ng + g] = v;
      }
      if constexpr (NTMAX > 1) {
        const int cf = 5, cl = (c - (ng - 1) * TG > 8) ? 5 : 4;
        const int ce = ng > 0 ? (ng - 1) * cf + cl : 0;
        int iw = ce;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, iw, o); if (lane >= o) iw += y; }
        for (int g = 0; g < ng; ++g) vtab[ig - ng + g].pad = iw - ce + g * cf;
        if (lane == 31) vstart[35] = iw;
      }
      __syncwarp();
    }
    bar_sync(BAR_ROUTE, RN);
    if (e0 >= 0 && e0 < NLOC) {
      const int t = rtid >> 3, w = t >> 5;
      toklist[offs[e0] + wpre[e0 * MW + w] + __popc(mask[e0 * MW + w] & ((1u << (t & 31)) - 1u))] = t;
    }
    if (e1 >= 0 && e1 < NLOC) {
      const int t = (rtid + RN) >> 3, w = t >> 5;
      toklist[offs[e1] + wpre[e1 * MW + w] + __popc(mask[e1 * MW + w] & ((1u << (t & 31)) - 1u))] = t;
    }
    }
  }
  __syncthreads();
  const int V = vstart[32];
  const uint32_t par = s_ep[0];
  __nv_bfloat16* const actc = p.act + (size_t)par * (8 * 56 * I);   // this call's act half
  float* const ssc = p.ss + par * 512;                  // this call's ss half (zeroed by the previous call)
  const int N1 = V * U1;
  const int Wt = (NTMAX > 1 && V > 0) ? vstart[35] : 1;
  auto first_b = [&](int v) {
    if constexpr (NTMAX == 1) return (int)((unsigned)(v * G + V - 1) / (unsigned)V);
    else return (int)((unsigned)((v < V ? vtab[v].pad : Wt) * G + Wt - 1) / (unsigned)Wt);
  };
  if (!seq && V > 0 && warp != NCW) {
    if constexpr (NTMAX == 1) home = (int)((unsigned)(b * V) / (unsigned)G);
    else {
      // largest v with first_b(v) <= b: first_b is nondecreasing and first_b(v) <= b <=> pad_v * G <= b * Wt
      int h = 0;
      for (int v0 = 1; v0 < V; v0 += 32) {
        const int v = v0 + lane;
        h += __popc(__ballot_sync(0xffffffffu, v < V && vtab[v].pad * G <= b * Wt));
      }
      home = h;
    }
  }

  if (warp == NCW) {
    // ================= producer warp: claims (2-deep prefetch) + TMA =================
    auto nstat1 = [&](int v) { return seq ? (v == 0 ? G : 0) : first_b(v + 1) - first_b(v); };   // statically owned units / round
    auto nstat = [&](int v) { return cphase ? nstat1(v) : nse * nstat1(v); };                      // phase 0: nse static rounds
    bool ended = false;
    constexpr int M1KST = 15;   // (moe-2) M=1: claim-free static GEMM1 rounds 3->8->15
    int sidx = nse;
    if (M1 && M1KST > nse) nst = M1KST * G;
    if (lane == 0) { pend0 += nst; pend1 += nst; }
    if (!early_x) bar_sync(BAR_START, NCW * 32 + 32);    // keep the consumers' x loads ahead of all but the first static TMAs
    if (lane == 0) {
      for (int i = nfirst; i < nse; ++i) {
        constexpr int UB1 = (M1 && W1C) ? UNITC : UNIT;   // (moe-2 M1C)
        mbar_expect_tx(&fullb[i], CS ? USZ : UB1);
        tma_load_1d(ring + (size_t)i * USZ, (CS ? p.w13g : p.w13) + ((size_t)s_eh * U1 + my_static + i * s_nh) * (CS ? USZ : UB1), CS ? USZ : UB1, &fullb[i], pol);
      }
    }
    int cstep = seq ? 1 : 2;          // units per claim atomic (non-seq: 2, the second served from 'spare')
    auto issue_claim = [&]() { int r = 0; if (lane == 0) r = nst + atomicAdd(&p.claims[cphase * 1024 + cv], cstep); return r; };
    int spare = -1;
    bool m1eg = false;                     // (moe-1 M1ENDG) GEMM2 pool nearly exhausted -> shallow claiming
    constexpr int M1KEND = 3, M1THR = 3;
    auto next_claim = [&]() -> int {
      if (seq && M <= 2) {
        if (M1 && cphase == 0 && sidx < M1KST) {
          const int gs = b + sidx * G; ++sidx;
          if (gs < V * U1) return gs;
          sidx = M1KST;
        }
        while (true) {
          const int limit = cphase ? U2 : U1;
          if (npend == 0) { pend0 = issue_claim(); npend = 1; }
          const int gi = __shfl_sync(0xffffffffu, pend0, 0);
          pend0 = pend1; --npend;
          if (gi < V * limit) {
            if (M1 && cphase == 1 && gi >= V * limit - M1THR * G) m1eg = true;
            if (npend < (M1 ? 1 : 2) && !(M1 && m1eg)) { if (npend == 0) pend0 = issue_claim(); else pend1 = issue_claim(); ++npend; }   // (moe-2) M=1: claim prefetch depth 1
            return cphase ? N1 + gi : gi;
          }
          if (cphase == 0) {
            cphase = 1; cv = 0; nst = G;
            pend0 = (lane == 0) ? my_static : 0; pend1 = issue_claim(); npend = 2;
            continue;
          }
          return -1;
        }
      }
      if (spare >= 0) { const int r = spare; spare = -1; return r; }
      while (true) {
        const int limit = cphase ? U2 : U1;
        if (npend == 0) { pend0 = issue_claim(); npend = 1; }
        const int rb = __shfl_sync(0xffffffffu, pend0, 0);
        pend0 = pend1; --npend;
        if (rb < limit) {
          const bool was_c2 = (cstep == 2);
          if (cphase == 1 && npend == 0 && rb >= limit - 8 * s_nh) cstep = 1;
          if (npend < 1 && !(cphase == 1 && cstep == 1)) { pend0 = issue_claim(); ++npend; }   // (moe-6) claim prefetch depth 1
          if (was_c2 && rb + 1 < limit && rb >= nst) spare = cphase ? N1 + cv * U2 + rb + 1 : cv * U1 + rb + 1;
          return cphase ? N1 + cv * U2 + rb : cv * U1 + rb;
        }
        npend = 0;   // this expert is exhausted (any prefetched claim is beyond its end too)
        int best = -1, bestrem = 0;
        for (int base = 0; base < V; base += 32) {
          const int vv = base + lane;
          int rem = 0;
          if (vv < V) { rem = limit - (nstat(vv) + ld_relaxed(&p.claims[cphase * 1024 + vv])); if (NTMAX > 1 && rem > 0) rem *= (vtab[vv].ntok > 8 ? 5 : 4); }
          int mx = rem;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const unsigned m = __ballot_sync(0xffffffffu, rem == mx && mx > 0);
          if (mx > bestrem && m) { bestrem = mx; best = base + __ffs(m) - 1; }
        }
        if (bestrem <= 0) {
          if (cphase == 0) {
            cphase = 1; cv = home; nst = nstat1(home);
            cstep = seq ? 1 : 2;
            pend0 = (lane == 0) ? my_static : 0; pend1 = issue_claim(); npend = 2;
            continue;
          }
          return -1;
        }
        cv = best; nst = nstat(cv);
        if (cphase == 1) cstep = 1;
        pend0 = issue_claim(); npend = 1;   // (moe-6)
      }
    };
    int pkey = -1;
    int pslot = issued % NS; uint32_t pph = (uint32_t)((issued / NS) + 1) & 1u;   // (moe-2 m4prec) slot / wait parity by recurrence
    while (!ended) {
      const int slot = pslot;
      if (issued >= NS) mbar_wait(&emptyb[slot], pph);
      if (M1 && m1eg && issued >= M1KEND) { const int j = issued - M1KEND; mbar_wait(&emptyb[j % NS], (uint32_t)(j / NS) & 1u); }   // (moe-1 M1ENDG)
      const int u = (V == 0) ? -1 : next_claim();
      if (u >= 0) {
        const int pass = u >= N1;
        const int uu = pass ? u - N1 : u;
        const int v = pass ? uu / U2 : uu / U1;
        const int key = v * 2 + pass;
        (void)key; (void)pkey;      // (moe-4) no activation-row L2 prefetch at key changes: it queued ahead of claims/polls on the H200
      }
      if (lane == 0) {
        qunit[issued % QN] = u;
        slot_unit[slot] = u;
        if (u >= 0) {
          const int pass = u >= N1;
          const int uu = pass ? u - N1 : u;
          const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
          if (M1 && pass) {   // (zk1) rows 1024*(rb&3).. x columns 64*(rb>>2).. of the transposed W2 + the chunk's tagged act
            if constexpr (W2C > 0) {
              constexpr int UW2 = (W2C == 1) ? UNITC : UNITG6;
              const uint8_t* srcc = p.w2t + (((size_t)vtab[v].e * 4 + (rb & 3)) * 64 + (rb >> 2)) * UW2;
              mbar_expect_tx(&fullb[slot], UW2 + 256);
              tma_load_1d(ring + (size_t)slot * UNIT, srcc, UW2, &fullb[slot], pol);
            } else {
            const uint8_t* srct = p.w2t + (((size_t)vtab[v].e * 4 + (rb & 3)) * 256 + 4 * (rb >> 2)) * SI_PIECE;
            mbar_expect_tx(&fullb[slot], UNIT + 256);
            tma_load_1d(ring + (size_t)slot * UNIT, srct, UNIT, &fullb[slot], pol);
            }
            tma_load_1d_nohint(actr + (size_t)slot * 64, p.actg + ((((size_t)v * I) >> 1) + 32 * (rb >> 2)), 256, &fullb[slot]);   // (PACK)
          } else {
          if constexpr (M1 && W1C) {   // (moe-2 M1C) M=1 GEMM1 units from the compressed copy
            const uint8_t* srcc = p.w13 + ((size_t)vtab[v].e * U1 + rb) * UNITC;
            mbar_expect_tx(&fullb[slot], UNITC);
            tma_load_1d(ring + (size_t)slot * UNIT, srcc, UNITC, &fullb[slot], pol);
          } else {
          const uint8_t* src = pass ? (CS ? p.w2g : p.w2) + ((size_t)vtab[v].e * U2 + rb) * USZ : (CS ? p.w13g : p.w13) + ((size_t)vtab[v].e * U1 + rb) * USZ;
          mbar_expect_tx(&fullb[slot], USZ);
          if (!M1 && cnt[vtab[v].e] > TG) tma_load_1d(ring + (size_t)slot * USZ, src, USZ, &fullb[slot], make_policy(0));   // (moe-2 lean L2N)
          else tma_load_1d(ring + (size_t)slot * USZ, src, USZ, &fullb[slot], pol);
          }
          }
        } else {
          mbar_arrive(&fullb[slot]);
          qunit[(issued + 1) % QN] = -1;      // second end marker for the other epilogue warp
        }
        __threadfence_block();
        *qissued = issued + 1 + (u < 0 ? 1 : 0);
      }
      if (u < 0) ended = true;
      ++issued;
      if (++pslot == NS) { pslot = 0; pph ^= 1u; }
      __syncwarp();
    }
    __syncwarp();
  } else if (warp > NCW) {
    // ================= epilogue warps: unit k handled by warp NCW+1+(k&1) =================
    const int ew = warp - NCW - 1;          // 0 or 1
    const int buf = ew;
    if (lane == 0) mbar_arrive(&redempty[buf]);     // partial buffer starts free (phase 0)
    if constexpr (!M1) {
      uint4* a4 = reinterpret_cast<uint4*>(p.act + (size_t)(par ^ 1u) * (8 * 56 * I));
      const int n4 = (int)s_ep[1] * (I / 8);
      for (int i = b * 64 + ew * 32 + lane; i < n4; i += G * 64) a4[i] = make_uint4(~0u, ~0u, ~0u, ~0u);
    }
    mbar_wait(auxb, 0);
    const int g = lane >> 2, q = lane & 3;
    const uint64_t polL = policy_last();
    if constexpr (M1) {
      // (zk1) GEMM2 units bypass the epilogue: GEMM1 unit number g1i (in issue order) goes to warp g1i & 1
      const unsigned long long eptag = (unsigned long long)(unsigned)kmisc[1] << 32;
      if (b < H / 32) {                  // zero rows [32b, 32b+32) of the other parity's 8 accumulators (next call's)
        const int t = ew * 32 + lane;
        *reinterpret_cast<float4*>(p.yacc + ((size_t)(kmisc[0] ^ 1) * 8 + (t >> 3)) * H + b * 32 + (t & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      int g1i = 0;
      for (int k = 0; ; ++k) {
        while (*qissued <= k) { }
        const int u = qunit[k % QN];
        if (u < 0) break;
        if (u >= N1) continue;
        const int jq = g1i >> 1, mine = (g1i & 1) == ew;
        ++g1i;
        if (!mine) continue;
        const int v = u / U1, rb = u % U1;
        const float gs = gss[vtab[v].e];
        mbar_wait(&redfull[buf], jq & 1);
        const float* rbuf = red + buf * (NCW * 2 * 128);
        float sx = 0.f, sz = 0.f;
        #pragma unroll
        for (int w = 0; w < NCW; ++w) { const float4 t4 = *reinterpret_cast<const float4*>(rbuf + (w * 2) * 128 + lane * 4); sx += t4.x; sz += t4.z; }
        __syncwarp();
        if (lane == 0) mbar_arrive(&redempty[buf]);
        sx += __shfl_xor_sync(0xffffffffu, sx, 1); sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        sz += __shfl_xor_sync(0xffffffffu, sz, 1); sz += __shfl_xor_sync(0xffffffffu, sz, 2);
        {                                   // (moe-2 PACK) columns g, g+1 -> one tagged word {epoch, bf16 pair}
          const unsigned ab = __bfloat16_as_ushort(__float2bfloat16(silu(sx * gs) * (sz * gs)));
          const unsigned nb = __shfl_down_sync(0xffffffffu, ab, 4);   // lane + 4 = column g + 1
          if (q == 0 && !(g & 1)) p.actg[(((size_t)v * I + rb * 8 + g) >> 1)] = eptag | ((unsigned long long)nb << 16) | ab;
        }
      }
    } else
    for (int k = ew; ; k += 2) {
      while (*qissued <= k) { }
      const int u = qunit[k % QN];
      if (u < 0) break;
      const int pass = u >= N1;
      const int uu = pass ? u - N1 : u;
      const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
      const VEnt ve = vtab[v];
      const int ntw = (ve.ntok + 7) >> 3;
      const float gs = gss[pass * 32 + ve.e];
      float w0 = 0.f, w1 = 0.f;
      if (pass) { w0 = __ldg(p.normw + rb * 16 + g); w1 = __ldg(p.normw + rb * 16 + g + 8); }
      mbar_wait(&redfull[buf], (k >> 1) & 1);
      const float* rbuf = red + buf * (NCW * 2 * 128);
      float4 s4[NTMAX];
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        s4[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nt < ntw) {
          #pragma unroll
          for (int w = 0; w < NCW; ++w) {
            const float4 t4 = *reinterpret_cast<const float4*>(rbuf + (w * 2 + nt) * 128 + lane * 4);
            s4[nt].x += t4.x; s4[nt].y += t4.y; s4[nt].z += t4.z; s4[nt].w += t4.w;
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&redempty[buf]);
      if constexpr (M1) {   // consumers left per-lane (column-pair) partials: sum the 4 lanes of each row
        s4[0].x += __shfl_xor_sync(0xffffffffu, s4[0].x, 1); s4[0].x += __shfl_xor_sync(0xffffffffu, s4[0].x, 2);
        s4[0].z += __shfl_xor_sync(0xffffffffu, s4[0].z, 1); s4[0].z += __shfl_xor_sync(0xffffffffu, s4[0].z, 2);
      }
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt >= ntw) break;
        const int n0 = nt * 8 + 2 * q, n1 = n0 + 1;
        if (!pass) {
          const int col = rb * 8 + g;
          const __nv_bfloat16 b0 = __float2bfloat16(silu(s4[nt].x * gs) * (s4[nt].z * gs));
          const __nv_bfloat16 b1 = __float2bfloat16(silu(s4[nt].y * gs) * (s4[nt].w * gs));
          const uint32_t h0 = *reinterpret_cast<const unsigned short*>(&b0), h1 = *reinterpret_cast<const unsigned short*>(&b1);
          const uint32_t recv = __shfl_xor_sync(0xffffffffu, (g & 1) ? h0 : h1, 4);
          // even g: token n0, columns (col, col+1) = (h0, recv); odd g: token n1, columns (col-1, col) = (recv, h1)
          const int nn = (g & 1) ? n1 : n0;
          const uint32_t wv = (g & 1) ? (recv | (h1 << 16)) : (h0 | (recv << 16));
          if (nn < ve.ntok) st_act2_last(actc + (size_t)(ve.pstart + nn) * I + (col & ~1), wv, polL);
        } else {
          const int c0 = rb * 16 + g, c1 = c0 + 8;
          const float w0g = w0 * gs, w1g = w1 * gs;
          const float y00 = s4[nt].x * w0g, y01 = s4[nt].y * w0g, y10 = s4[nt].z * w1g, y11 = s4[nt].w * w1g;
          if (n0 < ve.ntok) { st_f32_last(p.yhat + (size_t)(ve.pstart + n0) * H + c0, y00, polL); st_f32_last(p.yhat + (size_t)(ve.pstart + n0) * H + c1, y10, polL); }
          if (n1 < ve.ntok) { st_f32_last(p.yhat + (size_t)(ve.pstart + n1) * H + c0, y01, polL); st_f32_last(p.yhat + (size_t)(ve.pstart + n1) * H + c1, y11, polL); }
          float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
          #pragma unroll
          for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xffffffffu, q0, o); q1 += __shfl_xor_sync(0xffffffffu, q1, o); }
          if (g == 0) {
            if (n0 < ve.ntok) atomicAdd(&ssc[ve.pstart + n0], q0);
            if (n1 < ve.ntok) atomicAdd(&ssc[ve.pstart + n1], q1);
          }
        }
      }
    }
    __syncwarp();
  } else {
    // ================= consumers =================
    const int cw = warp, g = lane >> 2, q = lane & 3;
    int slot = 0; uint32_t ph = 0; int buf = 0; int ucount = 0;
    int cur = -1;
    int cur_ntw = 1;
    auto loadB = [&](int pass, const VEnt& ve) {
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt > 0 && ve.ntok <= 8) break;
        const int n = nt * 8 + g;
        const bool valid = n < ve.ntok;
        const __nv_bfloat16* rowp = nullptr;
        if (valid) rowp = pass ? (p.act + (size_t)(ve.pstart + n) * I) : (p.x + (size_t)toklist[ve.pstart + n] * H);
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int k0 = cw * 512 + jj * 64 + q * 16;
          uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
          if (valid) {
            if (pass) { L0 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
            else { L0 = __ldg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
          }
          if (nt == 0) {
            B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w;
            B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
          } else {
            bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = L0;
            bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = L1;
          }
        }
      }
    };
    // GEMM2: act rows into B / bsm; blocks (jj) holding a poison word are reloaded until complete. 'need' is a
    // snapshot per attempt, so the 16 loads of an attempt do not depend on each other's checks.
    auto loadB2 = [&](const VEnt& ve) {
      #pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt > 0 && ve.ntok <= 8) break;
        const int n = nt * 8 + g;
        const bool valid = n < ve.ntok;
        const __nv_bfloat16* rowp = actc + (size_t)(ve.pstart + (valid ? n : 0)) * I + cw * 512 + q * 16;
        uint32_t okm = valid ? 0u : 0xffu;
        if (!valid) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            if (nt == 0) {
              #pragma unroll
              for (int i = 0; i < 8; ++i) B[jj][i] = 0u;
            } else {
              bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = make_uint4(0, 0, 0, 0);
              bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = make_uint4(0, 0, 0, 0);
            }
          }
        }
        while (true) {
          const uint32_t need = ~okm;
          uint32_t nok = 0;
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            if ((need >> jj) & 1u) {
              const uint4 L0 = ld_poll16(rowp + jj * 64), L1 = ld_poll16(rowp + jj * 64 + 8);
              const bool bad = has_poison2(L0, L1);
              if (nt == 0) {
                B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w; B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
              } else if (!bad) {
                bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane] = L0;
                bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane] = L1;
              }
              if (!bad) nok |= 1u << jj;
            }
          }
          okm |= nok;
          if (__all_sync(0xffffffffu, okm == 0xffu)) break;
        }
      }
    };
    auto loadB12 = [&](const VEnt& ve) {   // M=1 GEMM2: column layout like loadB1; the 2^100 factor after completion
      const __nv_bfloat16* rowp = actc + (size_t)ve.pstart * I + cw * 512 + q * 16;
      const uint32_t mine = (g == q) ? 0x0fu : (g == q + 4 ? 0xf0u : 0u);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        #pragma unroll
        for (int i = 0; i < 8; ++i) B[jj][i] = 0u;
      uint32_t okm = ~mine & 0xffu;
      while (true) {
        const uint32_t need = ~okm;
        uint32_t nok = 0;
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          if ((need >> jj) & 1u) {
            const uint4 L0 = ld_poll16(rowp + jj * 64), L1 = ld_poll16(rowp + jj * 64 + 8);
            B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w; B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
            if (!has_poison2(L0, L1)) nok |= 1u << jj;
          }
        }
        okm |= nok;
        if (__all_sync(0xffffffffu, okm == 0xffu)) break;
      }
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        #pragma unroll
        for (int i = 0; i < 8; ++i) B[jj][i] = hmul2u(B[jj][i], X2_100);
    };
    // M=1: token row's block (jj, q) only in column q + 4*(jj/4), times 2^100
    auto loadB1 = [&](int pass, const VEnt& ve) {
      const __nv_bfloat16* rowp = pass ? (p.act + (size_t)ve.pstart * I) : (p.x + (size_t)toklist[ve.pstart] * H);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int k0 = cw * 512 + jj * 64 + q * 16;
        uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
        if (g == q + 4 * (jj >> 2)) {
          if (pass) { L0 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
          else { L0 = __ldg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
        }
        B[jj][0] = hmul2u(L0.x, X2_100); B[jj][1] = hmul2u(L0.y, X2_100); B[jj][2] = hmul2u(L0.z, X2_100); B[jj][3] = hmul2u(L0.w, X2_100);
        B[jj][4] = hmul2u(L1.x, X2_100); B[jj][5] = hmul2u(L1.y, X2_100); B[jj][6] = hmul2u(L1.z, X2_100); B[jj][7] = hmul2u(L1.w, X2_100);
      }
    };
    if constexpr (M1) {
      if (early_x) {
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj)
          #pragma unroll
          for (int i = 0; i < 8; ++i) B[jj][i] = hmul2u(B[jj][i], X2_100);
      }
    }
    if (V > 0) { if (!early_x) { if constexpr (M1) loadB1(0, vtab[home]); else loadB(0, vtab[home]); } cur = home * 2; if constexpr (NTMAX > 1) cur_ntw = (vtab[home].ntok + 7) >> 3; }
    if (!early_x) bar_arrive(BAR_START, NCW * 32 + 32);   // first activation loads issued -> producer may flood TMAs
    bool f2 = false, f4 = false;
    // (zk1) M=1 split-K GEMM2 unit: 4 slices x 8 m-tiles per warp, act of slice j in mma column 2j (lanes g == 2j)
    int gk = 0;
    const unsigned kep = M1 ? (unsigned)kmisc[1] : 0u;
    float* const kya = p.yacc + (size_t)(M1 ? kmisc[0] : 0) * 8 * H;
    uint32_t kM64 = 64u, kM16 = 16u;
    asm volatile("" : "+r"(kM64), "+r"(kM16));
    auto k1_unit = [&](int v, int rb) {
      const uint8_t* st = ring + (size_t)slot * UNIT;
      const unsigned long long* aw = actr + (size_t)slot * 64;
      uint32_t bj0 = 0u, bj1 = 0u;
      bool ok = true;
      const bool bl = g < 8 && !(g & 1);
      if (bl) {                                  // (PACK) slice g/2, k = 4q..4q+3 = packed words 4g+2q, 4g+2q+1
        const ulonglong2 w = *reinterpret_cast<const ulonglong2*>(aw + 4 * g + 2 * q);
        ok = (unsigned)(w.x >> 32) == kep && (unsigned)(w.y >> 32) == kep;
        bj0 = (uint32_t)w.x; bj1 = (uint32_t)w.y;
      }
      if (!__all_sync(0xffffffffu, ok)) {        // the TMA read the act copy before its writes landed: poll it
        if (bl) {
          const unsigned long long* ag = p.actg + ((((size_t)v * I) >> 1) + 32 * (rb >> 2)) + 4 * g + 2 * q;   // (PACK)
          unsigned long long x0, x1;
          do {                                 // relaxed (no acquire/CCTL): every 64-bit word carries its own epoch tag;
            // with ld.acquire polls the V=1 case (every GEMM2 chunk still being written at TMA time) was +8% slower
            asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(x0), "=l"(x1) : "l"(ag));
          }
          while ((unsigned)(x0 >> 32) != kep || (unsigned)(x1 >> 32) != kep);
          bj0 = (uint32_t)x0; bj1 = (uint32_t)x1;
        }
        __syncwarp();
      }
      bj0 = hmul2u(bj0, X2_100); bj1 = hmul2u(bj1, X2_100);
      // (moe-2) block scales decoded before the mma loop (their INT work overlaps it; only FMULs follow the drain)
      auto sfk = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
      float sfv[8][2];
      if constexpr (W2C == 1) {   // (moe-2 M1C) slice q, lane group (cw, g): 16 deltas [i][h] + the unit base
        const uint2 ca = *reinterpret_cast<const uint2*>(st + q * SI_PIECEC + 8192 + (cw * 8 + g) * 8);
        const uint32_t cbw = *reinterpret_cast<const uint16_t*>(st + q * SI_PIECEC + 8704 + (cw * 8 + g) * 2);
        const uint32_t cB0 = (((uint32_t)*reinterpret_cast<const uint16_t*>(st + M1C_HDR + (cw * 8 + g) * 2)) << 16);
        float sv[16]; m1c_dec16(ca, cbw, cB0, sv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { sfv[i][0] = sv[2 * i]; sfv[i][1] = sv[2 * i + 1]; }
      } else {
        uint4 sc;
        if constexpr (W2C == 2) {
          const uint2 lo = *reinterpret_cast<const uint2*>(st + q * PSC + 8192 + (cw * 8 + g) * 8);
          const uint32_t hi = *reinterpret_cast<const uint32_t*>(st + q * PSC + 8704 + (cw * 8 + g) * 4);
          const uint2 a = csg_dec8(lo.x, hi, 0, p.csb4), b2 = csg_dec8(lo.y, hi, 1, p.csb4);
          sc = make_uint4(a.x, a.y, b2.x, b2.y);
        } else {
          sc = *reinterpret_cast<const uint4*>(st + q * SI_PIECE + 8192 + cw * 128 + g * 16);
        }
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) { sfv[i][0] = sfk(scw[i >> 1], (i & 1) * 2); sfv[i][1] = sfk(scw[i >> 1], (i & 1) * 2 + 1); }
      }
      float acc[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = (g == 2 * j) ? bj0 : 0u, b1 = (g == 2 * j) ? bj1 : 0u;
        const uint8_t* pj = st + j * ((W2C == 1) ? SI_PIECEC : ((W2C == 2) ? PSC : SI_PIECE));
        const uint4 w0 = *reinterpret_cast<const uint4*>(pj + (cw * 2 + 0) * 512 + lane * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pj + (cw * 2 + 1) * 512 + lane * 16);
        const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t a0, a1, a2, a3;
          dequant_rawm(ws[i], kM64, kM16, a0, a1, a2, a3);
          mma_bf16(acc[i], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&emptyb[slot]);
      if (++slot == NS) { slot = 0; ph ^= 1; }
      float y[8][2];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { y[i][0] = acc[i][0] * sfv[i][0]; y[i][1] = acc[i][2] * sfv[i][1]; }
      // reduce-scatter over the 4 slice lanes: lane q ends with m-tiles 2q, 2q+1
      const bool q0 = q & 1, q1 = (q >> 1) & 1;
      float z[4][2];
      #pragma unroll
      for (int i2 = 0; i2 < 2; ++i2)
        #pragma unroll
        for (int i0 = 0; i0 < 2; ++i0)
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float keep = q0 ? y[4 * i2 + 2 + i0][h] : y[4 * i2 + i0][h];
            const float send = q0 ? y[4 * i2 + i0][h] : y[4 * i2 + 2 + i0][h];
            z[2 * i2 + i0][h] = keep + __shfl_xor_sync(0xffffffffu, send, 1);
          }
      float* sbuf = kstg + cw * 2 * 128;               // generic-proxy stage, then one red.add.v4.f32 per lane
      #pragma unroll
      for (int i0 = 0; i0 < 2; ++i0)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float keep = q1 ? z[2 + i0][h] : z[i0][h];
          const float send = q1 ? z[i0][h] : z[2 + i0][h];
          sbuf[16 * (2 * q + i0) + 8 * h + g] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }
      __syncwarp();
      const float4 r4 = reinterpret_cast<const float4*>(sbuf)[lane];      // rows 4*lane .. 4*lane+3 of this warp's 128
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(kya + (size_t)v * H + (rb & 3) * 1024 + cw * 128 + 4 * lane), "f"(r4.x), "f"(r4.y), "f"(r4.z), "f"(r4.w) : "memory");
      __syncwarp();
      ++gk;
    };
    if constexpr (M1) {
      // (moe-2) two-phase consumer: GEMM1 units first (B live), then GEMM2 units (B dead)
      while (true) {
        mbar_wait(&fullb[slot], ph);
        const int u = slot_unit[slot];
        if (u < 0 || u >= N1) break;           // end, or the first GEMM2 unit (left for the second loop)
        const uint8_t* st0 = ring + (size_t)slot * UNIT;
        {
            float acc4[4][4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) { acc4[s][0] = acc4[s][1] = acc4[s][2] = acc4[s][3] = 0.f; }
            const uint8_t* st = st0;
            // scales of this lane's columns 2q, 2q+1 (blocks of sibling lanes (g, 2q&3), (g, (2q&3)+1), chunks jj = 4*(q>>1)+a)
            const int qs = (2 * q) & 3, hh = q >> 1;
            uint2 sc0, sc1, ca; uint32_t cbw = 0u, cB0 = 0u;
            if constexpr (W1C) {   // (moe-2 M1C) this lane's 16 deltas (10 B) + the unit base
              ca = *reinterpret_cast<const uint2*>(st + 32768 + cw * 320 + lane * 8);
              cbw = *reinterpret_cast<const uint16_t*>(st + 32768 + cw * 320 + 256 + lane * 2);
              cB0 = (((uint32_t)*reinterpret_cast<const uint16_t*>(st + M1C_HDR + (cw * 8 + g) * 2)) << 16);
              (void)qs; (void)hh; sc0 = sc1 = make_uint2(0u, 0u);
            } else {
              sc0 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs) * 16 + hh * 8);
              sc1 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs + 1) * 16 + hh * 8);
              ca = make_uint2(0u, 0u);
            }
            #pragma unroll
            for (int j0 = 0; j0 < 8; j0 += 4) {        // (moe-1 ILV) 4 chunks' words first, then round-robin over acc sets
              uint32_t ws[4][4];
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint4 a = *reinterpret_cast<const uint4*>(st + (cw * 8 + j0 + j) * 512 + lane * 16);
                ws[j][0] = a.x; ws[j][1] = a.y; ws[j][2] = a.z; ws[j][3] = a.w;
              }
              #pragma unroll
              for (int s = 0; s < 4; ++s)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                  uint32_t a0, a1, a2, a3;
                  dequant_rawm(ws[j][s], kM64, kM16, a0, a1, a2, a3);
                  mma_bf16(acc4[j], a0, a1, a2, a3, B[j0 + j][2 * s], B[j0 + j][2 * s + 1]);
                }
            }
            // block scale (bf16 c*16+0x7000 = scale*2^126) as fp32 times 2^-100 (B carried 2^100): bits (c << 20) + 0x3E000000
            auto sf = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
            float yg0 = 0.f, yg1 = 0.f, yh0 = 0.f, yh1 = 0.f;
            if constexpr (W1C) {
              float sv[16]; m1c_dec16(ca, cbw, cB0, sv);
              #pragma unroll
              for (int aa = 0; aa < 4; ++aa) {
                const int bi = (aa < 2 ? 0 : 4) + (aa & 1) * 2;
                yg0 = fmaf(acc4[aa][0], sv[bi], yg0); yg1 = fmaf(acc4[aa][1], sv[8 + bi], yg1);
                yh0 = fmaf(acc4[aa][2], sv[bi + 1], yh0); yh1 = fmaf(acc4[aa][3], sv[8 + bi + 1], yh1);
              }
            } else {
            #pragma unroll
            for (int aa = 0; aa < 4; ++aa) {
              const uint32_t w0s = aa < 2 ? sc0.x : sc0.y, w1s = aa < 2 ? sc1.x : sc1.y;
              const int bg = (aa & 1) * 2;
              yg0 = fmaf(acc4[aa][0], sf(w0s, bg), yg0); yg1 = fmaf(acc4[aa][1], sf(w1s, bg), yg1);
              yh0 = fmaf(acc4[aa][2], sf(w0s, bg + 1), yh0); yh1 = fmaf(acc4[aa][3], sf(w1s, bg + 1), yh1);
            }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(&emptyb[slot]);
            if (++slot == NS) { slot = 0; ph ^= 1; }
            mbar_wait(&redempty[buf], (ucount >> 1) & 1);
            *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2) * 128 + lane * 4) = make_float4(yg0 + yg1, 0.f, yh0 + yh1, 0.f);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&redfull[buf]);
        buf ^= 1; ++ucount;
      }
      while (true) {
        mbar_wait(&fullb[slot], ph);
        const int u = slot_unit[slot];
        if (u < 0) break;
        const int uu = u - N1;
        k1_unit(uu / U2, uu % U2);
      }
    } else {
      while (true) {
        mbar_wait(&fullb[slot], ph);
        // moe-3: slot-only loads first, so their latency overlaps the slot_unit / key logic below (two-tile kernel only:
        // in the one-tile kernel the extra live registers across the key switch cost more than they save)
        const uint8_t* st0 = ring + (size_t)slot * USZ;
        uint4 sc_pre = make_uint4(0, 0, 0, 0), a_pre = make_uint4(0, 0, 0, 0);
        uint2 lo_pre = make_uint2(0, 0);
        uint32_t hp_pre = 0u, bias2_pre = 0x70007000u;
        if constexpr (CS == 1 || CS == 3) {
          lo_pre = *reinterpret_cast<const uint2*>(st0 + 32768 + (cw * 32 + lane) * 8);
          hp_pre = __byte_perm((uint32_t)*reinterpret_cast<const uint16_t*>(st0 + 34816 + (cw * 32 + lane) * 2), 0u, 0x4140u);
          bias2_pre = *reinterpret_cast<const uint32_t*>(st0 + 35328 + (CS == 3 ? ((cw * 32 + lane) >> 3) * 4 : 0));
        }
        if constexpr (NTMAX > 1) {
          if constexpr (CS == 2) sc_pre = csg_full(st0, cw, lane, p.csb4);
          else if constexpr (CS == 0) sc_pre = *reinterpret_cast<const uint4*>(st0 + 32768 + cw * 512 + lane * 16);
        }
        if constexpr (NTMAX > 1 || CS == 1 || CS == 3) {
          a_pre = *reinterpret_cast<const uint4*>(st0 + (cw * 8) * 512 + lane * 16);
        }
        const int u = slot_unit[slot];
        if (u < 0) break;
        const int pass = u >= N1;
        const int uu = pass ? u - N1 : u;
        const int v = pass ? uu / U2 : uu / U1;
        const int key = v * 2 + pass;
        if (!M1 && key != cur) {
          const VEnt ve = vtab[v];
          if constexpr (NTMAX > 1) cur_ntw = (ve.ntok + 7) >> 3;                  // (moe-2) M=1: B never changes (one token; GEMM2 act comes with the unit)
          bool same = false;
          if (!pass && cur >= 0 && (cur & 1) == 0) {
            const VEnt vo = vtab[cur >> 1];
            same = vo.ntok == ve.ntok && __all_sync(0xffffffffu, lane >= ve.ntok || toklist[vo.pstart + lane] == toklist[ve.pstart + lane]);
          }
          cur = key;
          if (pass) { if constexpr (!M1) loadB2(ve); }    // (zk1) the M=1 split-K GEMM2 takes act from its ring slot
          else if (!same) { if constexpr (M1) loadB1(0, ve); else loadB(0, ve); }
        }
        // per-unit specialization: 1 token tile -> 4 independent accumulators (breaks the HMMA dependency chain);
        // 2 token tiles (NTMAX=2 kernel only) -> 2 accumulators per tile
        auto run_unit = [&](auto NTUc, auto ACCc) {
          constexpr int NTU = decltype(NTUc)::value;
          constexpr int AC = decltype(ACCc)::value;
          float acc4[AC][NTU][4];
          #pragma unroll
          for (int s = 0; s < AC; ++s)
            #pragma unroll
            for (int nt = 0; nt < NTU; ++nt) { acc4[s][nt][0] = acc4[s][nt][1] = acc4[s][nt][2] = acc4[s][nt][3] = 0.f; }
          const uint8_t* st = st0;
          uint4 sc = make_uint4(0, 0, 0, 0);
          uint2 lo = make_uint2(0, 0);
          uint32_t hp = 0u, bias2 = 0x70007000u;
          if constexpr (CS == 1 || CS == 3) { lo = lo_pre; hp = hp_pre; bias2 = bias2_pre; }
          else if constexpr (NTMAX > 1) { sc = sc_pre; }
          else if constexpr (CS == 2) sc = csg_full(st, cw, lane, p.csb4);
          else sc = *reinterpret_cast<const uint4*>(st + 32768 + cw * 512 + lane * 16);
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const uint4 a = ((NTMAX > 1 || CS == 1 || CS == 3) && jj == 0) ? a_pre : *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
            uint32_t S2;
            if constexpr (CS == 1 || CS == 3) S2 = cs5_s2(lo, hp, bias2, jj);
            else {
              const uint32_t scw = jj < 2 ? sc.x : (jj < 4 ? sc.y : (jj < 6 ? sc.z : sc.w));
              S2 = scale_pair2(scw, (jj & 1) * 2);
            }
            const uint32_t ws[4] = {a.x, a.y, a.z, a.w};
            uint32_t B1[8];
            if constexpr (NTU > 1) {
              const uint4 q0 = bsm[((cw * 8 + jj) * 2 + 0) * 32 + lane], q1 = bsm[((cw * 8 + jj) * 2 + 1) * 32 + lane];
              B1[0] = q0.x; B1[1] = q0.y; B1[2] = q0.z; B1[3] = q0.w; B1[4] = q1.x; B1[5] = q1.y; B1[6] = q1.z; B1[7] = q1.w;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
              uint32_t a0, a1, a2, a3;
              dequant2(ws[s], S2, a0, a1, a2, a3);
              mma_bf16(acc4[s % AC][0], a0, a1, a2, a3, B[jj][2 * s], B[jj][2 * s + 1]);
              if constexpr (NTU > 1) mma_bf16(acc4[s % AC][1], a0, a1, a2, a3, B1[2 * s], B1[2 * s + 1]);
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&emptyb[slot]);
          if (++slot == NS) { slot = 0; ph ^= 1; }
          float4 out4[NTU];
          #pragma unroll
          for (int nt = 0; nt < NTU; ++nt) {
            float a4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              if constexpr (AC == 4) a4[i] = (acc4[0][nt][i] + acc4[1][nt][i]) + (acc4[2][nt][i] + acc4[3][nt][i]);
              else {
                float t = acc4[0][nt][i];
                #pragma unroll
                for (int s = 1; s < AC; ++s) t += acc4[s][nt][i];
                a4[i] = t;
              }
            }
            out4[nt] = make_float4(a4[0], a4[1], a4[2], a4[3]);
          }
          mbar_wait(&redempty[buf], (ucount >> 1) & 1);
          #pragma unroll
          for (int nt = 0; nt < NTU; ++nt) {
            *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2 + nt) * 128 + lane * 4) = out4[nt];
          }
        };
        auto run_unit1 = [&]() {
          float acc4[4][4];
          #pragma unroll
          for (int s = 0; s < 4; ++s) { acc4[s][0] = acc4[s][1] = acc4[s][2] = acc4[s][3] = 0.f; }
          const uint8_t* st = st0;
          // scales of this lane's columns 2q, 2q+1 (blocks of sibling lanes (g, 2q&3), (g, (2q&3)+1), chunks jj = 4*(q>>1)+a)
          const int qs = (2 * q) & 3, hh = q >> 1;
          uint2 sc0, sc1;
          if constexpr (CS == 1) { const uint32_t b4 = (uint32_t)st[35328] * 0x01010101u; sc0 = cs5_half(st, cw, 4 * g + qs, hh, b4); sc1 = cs5_half(st, cw, 4 * g + qs + 1, hh, b4); }
          else if constexpr (CS == 2) { sc0 = csg_half(st, cw, 4 * g + qs, hh, p.csb4); sc1 = csg_half(st, cw, 4 * g + qs + 1, hh, p.csb4); }
          else {
            sc0 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs) * 16 + hh * 8);
            sc1 = *reinterpret_cast<const uint2*>(st + 32768 + cw * 512 + (4 * g + qs + 1) * 16 + hh * 8);
          }
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const uint4 a = *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
            const uint32_t ws[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
              uint32_t a0, a1, a2, a3;
              dequant_raw(ws[s], a0, a1, a2, a3);
              mma_bf16(acc4[jj & 3], a0, a1, a2, a3, B[jj][2 * s], B[jj][2 * s + 1]);
            }
          }
          // block scale (bf16 c*16+0x7000 = scale*2^126) as fp32 times 2^-100 (B carried 2^100): bits (c << 20) + 0x3E000000
          auto sf = [](uint32_t w, int byte) { return __uint_as_float(((w >> (8 * byte)) & 0xFFu) * (1u << 20) + 0x3E000000u); };
          float yg0 = 0.f, yg1 = 0.f, yh0 = 0.f, yh1 = 0.f;
          #pragma unroll
          for (int aa = 0; aa < 4; ++aa) {
            const uint32_t w0s = aa < 2 ? sc0.x : sc0.y, w1s = aa < 2 ? sc1.x : sc1.y;
            const int bg = (aa & 1) * 2;
            yg0 = fmaf(acc4[aa][0], sf(w0s, bg), yg0); yg1 = fmaf(acc4[aa][1], sf(w1s, bg), yg1);
            yh0 = fmaf(acc4[aa][2], sf(w0s, bg + 1), yh0); yh1 = fmaf(acc4[aa][3], sf(w1s, bg + 1), yh1);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&emptyb[slot]);
          if (++slot == NS) { slot = 0; ph ^= 1; }
          mbar_wait(&redempty[buf], (ucount >> 1) & 1);
          *reinterpret_cast<float4*>(red + buf * (NCW * 2 * 128) + (cw * 2) * 128 + lane * 4) = make_float4(yg0 + yg1, 0.f, yh0 + yh1, 0.f);
        };
        if constexpr (M1) {
          if (pass) { k1_unit(v, uu % U2); continue; }    // (zk1) split-K GEMM2: no partial-buffer handoff
          run_unit1();
        }
        else if (NTMAX == 1 || cur_ntw <= 1) run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else run_unit(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, std::integral_constant<int, 2>{});
        __syncwarp();
        if (lane == 0) mbar_arrive(&redfull[buf]);
        buf ^= 1; ++ucount;
      }
    }
    __syncwarp();
  }


  if constexpr (M1) {
    const int ct = tid;
    __syncthreads();
    if (tid == 0) {
      unsigned arrived;
      asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(&p.bark[0]) : "memory");
      const int last = arrived == (unsigned)(G - 1);
      kmisc[2] = last;
      if (last) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        for (int v = 0; v < V; ++v) {
          mbar_expect_tx(&cmbb[v], H * 4);
          tma_load_1d_nohint(ring + (size_t)v * (H * 4), p.yacc + ((size_t)kmisc[0] * 8 + v) * H, H * 4, &cmbb[v]);
        }
      }
    }
    __syncthreads();
    if (!kmisc[2]) return;
    if (ct == 256) {
      p.bark[0] = 0;
      for (int i = 0; i < V; ++i) { p.claims[i] = 0; p.claims[1024 + i] = 0; }
      atomicAdd(&p.bark[1], 1);
      return;
    }
    if (ct >= 256) return;
    mbar_wait(&cmbb[8], 0);
    const float4* y4s = reinterpret_cast<const float4*>(ring);
    float4 nw[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 w2 = reinterpret_cast<const uint2*>(knw)[ct + 256 * k];
      nw[k] = make_float4(1.f + __uint_as_float(w2.x << 16), 1.f + __uint_as_float(w2.x & 0xFFFF0000u),
                          1.f + __uint_as_float(w2.y << 16), 1.f + __uint_as_float(w2.y & 0xFFFF0000u));
    }
    #pragma unroll 1
    for (int v = 0; v < V; ++v) {
      mbar_wait(&cmbb[v], 0);
      float a[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 y4 = y4s[v * (H / 4) + ct + 256 * k];
        const float y0 = y4.x * nw[k].x, y1 = y4.y * nw[k].y, y2 = y4.z * nw[k].z, y3 = y4.w * nw[k].w;
        a[k] = (y0 * y0 + y1 * y1) + (y2 * y2 + y3 * y3);
      }
      float s = (a[0] + a[1]) + (a[2] + a[3]);
      #pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o2);
      if (lane == 0) red[v * 8 + warp] = s;
    }
    bar_sync(9, 256);
    float4 o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int v = 0; v < V; ++v) {
      const float4 p0 = reinterpret_cast<const float4*>(red + v * 8)[0];
      const float4 p1 = reinterpret_cast<const float4*>(red + v * 8)[1];
      const float a = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
      const float g2 = gss[32 + vtab[v].e];
      const float f = kvtw[v] * g2 * rsqrtf(a * g2 * g2 * (1.f / H) + 1e-8f);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 y4 = y4s[v * (H / 4) + ct + 256 * k];
        o[k].x += f * y4.x; o[k].y += f * y4.y; o[k].z += f * y4.z; o[k].w += f * y4.w;
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 h0 = __floats2bfloat162_rn(o[k].x * nw[k].x, o[k].y * nw[k].y), h1 = __floats2bfloat162_rn(o[k].z * nw[k].z, o[k].w * nw[k].w);
      uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&h0); ov.y = *reinterpret_cast<uint32_t*>(&h1);
      reinterpret_cast<uint2*>(p.out)[ct + 256 * k] = ov;
    }
    return;
  }
  // ---- completion: grid barrier (monotonic counter: never reset) then distributed combine.
  // Each thread prepares its first combine item (pair indices, routing weights) before the barrier.
  const int items = M * (H / 8);
  int it0 = ((warp * G + b) << 5) + lane;   // (moe-6) 32-item warp blocks interleaved over all CTAs
  int pps[8]; float gws[8];
  auto prep = [&](int it) {
    const int t = it >> 9, w = t >> 5;
    const uint32_t mbit = (1u << (t & 31)) - 1u;
    const int4 id0 = __ldg(reinterpret_cast<const int4*>(p.ids + t * 8));
    const int4 id1 = __ldg(reinterpret_cast<const int4*>(p.ids + t * 8 + 4));
    const int ev[8] = {id0.x, id0.y, id0.z, id0.w, id1.x, id1.y, id1.z, id1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = ev[k] - p.local_start;
      pps[k] = -1; gws[k] = 0.f;
      if (ev[k] >= 0 && e >= 0 && e < NLOC) {
        pps[k] = offs[e] + wpre[e * MW + w] + __popc(mask[e * MW + w] & mbit);
        gws[k] = __ldg(p.tw + t * 8 + k);
      }
    }
  };
  // pass 0: producer warp only (its claim loop is done; the consumers are still draining the ring): one dry combine
  // item, every load / store predicated off -> the combine code is in the instruction cache for pass 1
  for (int pass = (warp == NCW) ? 0 : 1; pass < 2; ++pass) {
    const bool dry = pass == 0;
    if (dry) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) { pps[k] = -1; gws[k] = 0.f; }
    } else {
      __syncthreads();
      unsigned target = 0;
      if (tid == 0) {                    // arrive first: release atomic overlaps with prep(it0) below
        unsigned arrived;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(&p.bar[0]) : "memory");
        target = (arrived / (unsigned)G + 1u) * (unsigned)G;
      }
      if (it0 < items) prep(it0);
      if (tid == 0) { while ((unsigned)ld_acquire(&p.bar[0]) - target > 0x7fffffffu) { } }   // no trailing fence
      __syncthreads();


    }
    // ---- combine: out[t] = sum_k g_k * rsqrt(mean(yhat^2)+eps) * yhat
    for (int it = dry ? 0 : it0; it < (dry ? 1 : items); it += G * NTHR) {
      if (!dry && it != it0) prep(it);
      const int c = it & 511, t = it >> 9;
      float sk[8];
      float4 y0[8], y1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (pps[k] >= 0) {
          sk[k] = __ldcg(ssc + pps[k]);
          y0[k] = __ldcg(reinterpret_cast<const float4*>(p.yhat + (size_t)pps[k] * H + c * 8));
          y1[k] = __ldcg(reinterpret_cast<const float4*>(p.yhat + (size_t)pps[k] * H + c * 8 + 4));
        }
      }
      float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (pps[k] >= 0) {
          const float gw = gws[k] * rsqrtf(sk[k] * (1.f / H) + 1e-8f);
          a8[0] += gw * y0[k].x; a8[1] += gw * y0[k].y; a8[2] += gw * y0[k].z; a8[3] += gw * y0[k].w;
          a8[4] += gw * y1[k].x; a8[5] += gw * y1[k].y; a8[6] += gw * y1[k].z; a8[7] += gw * y1[k].w;
        }
      }
      uint4 o;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(a8[0], a8[1]), h1 = __floats2bfloat162_rn(a8[2], a8[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(a8[4], a8[5]), h3 = __floats2bfloat162_rn(a8[6], a8[7]);
      o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
      o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
      if (!dry) *reinterpret_cast<uint4*>(p.out + (size_t)t * H + c * 8) = o;
    }
    if (!dry && b == G - 1) {
      for (int i = tid; i < V; i += NTHR) { p.claims[i] = 0; p.claims[1024 + i] = 0; }
      float* ssn = p.ss + (par ^ 1u) * 512;
      for (int i = tid; i < 512; i += NTHR) ssn[i] = 0.f;
      if (tid == 0) p.bar[2] = offs[32];
    }
  }
}

size_t smem_bytes(int M, int ns, int tg, int usz = UNIT) {
  int MW = (M + 31) / 32;
  size_t s = (size_t)ns * usz + 2 * NCW * 2 * 128 * 4 + (tg > 8 ? NCW * 8 * 2 * 32 * 16 : 0) + 64 * 4
           + ns * 16 + 8 + 32 + 8 * 4 + QN * 4 + 16 + NLOC * MW * 8 + 3 * 36 * 4
           + (NLOC + (8 * M + tg - 1) / tg + 1) * 16 + 32 * 4 + 16 + (size_t)8 * M * 2 + (M == 1 ? 20736 : 0);
  return s + 128;
}

}  // namespace moe4

void moe_launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor gsall, torch::Tensor normw, torch::Tensor act, torch::Tensor yhat,
                torch::Tensor ss, torch::Tensor out, torch::Tensor p1done, torch::Tensor bar, torch::Tensor claims,
                torch::Tensor w2t, torch::Tensor actg, torch::Tensor yacc, torch::Tensor bark, torch::Tensor pnw,
                int64_t local_start, int64_t grid, int64_t nstages, int64_t evict_first, int64_t ntmax_override,
                int64_t seq_max_m, int64_t last_cta_max_m, int64_t m1c, torch::Tensor w13g, torch::Tensor w2g, int64_t csg, int64_t csbase) {
  using namespace moe4;
  Params p; p.seq_max_m = (int)seq_max_m; p.last_cta_max_m = (int)last_cta_max_m;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>(); p.gsall = gsall.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.yhat = yhat.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.p1done = p1done.data_ptr<int>(); p.bar = bar.data_ptr<int>(); p.claims = claims.data_ptr<int>();
  p.w2t = w2t.data_ptr<uint8_t>(); p.actg = reinterpret_cast<unsigned long long*>(actg.data_ptr());
  p.yacc = yacc.data_ptr<float>(); p.bark = bark.data_ptr<int>();
  p.pnw = reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr());
  p.w13g = csg ? w13g.data_ptr<uint8_t>() : nullptr; p.w2g = csg ? w2g.data_ptr<uint8_t>() : nullptr;   // (moe-7 CSG)
  p.csb4 = (uint32_t)csbase * 0x01010101u;
  p.M = (int)x.size(0); p.local_start = (int)local_start; p.evict_first = (int)evict_first;
  TORCH_CHECK(seq_max_m >= 1 && seq_max_m < 9, "seq_max_m: the kernels hardcode seq for M=1 and M>=9");
  int ntmax = p.M <= 16 ? 1 : 2;   // (moe-4 nt16) the leaner one-tile kernel up to bs16 (rare >8-token experts split)
  if (ntmax_override > 0) ntmax = (int)ntmax_override;
  const int tg = 8 * ntmax;
  int ns = (int)nstages;
  const int usz = (p.M > 1 && (csg == 1 || csg == 3)) ? UNITG5 : ((p.M > 1 && csg == 2) ? UNITG6 : UNIT);
  while (ns > 2 && smem_bytes(p.M, ns, tg, usz) > 227 * 1024) --ns;
  p.nstages = ns;
  size_t smem = smem_bytes(p.M, ns, tg, usz);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (ntmax == 1 && p.M == 1 && m1c == 3) {   // both matrices 5-bit compressed
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 1><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1 && m1c == 5) {   // w13 5-bit, w2t 6-bit compressed
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 2><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1 && m1c == 1) {
    cudaFuncSetAttribute(moe_kernel<1, true, 0, true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true, 0, true, 0><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1 && p.M == 1) {
    cudaFuncSetAttribute(moe_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    moe_kernel<1, true><<<(int)grid, NTHR, smem, stream>>>(p);
  } else if (ntmax == 1) {
    if (p.M <= p.seq_max_m) {
      if (csg == 1) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                      moe_kernel<1, false, 0, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 0, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<1, false, 0, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 0, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
      else { cudaFuncSetAttribute(moe_kernel<1, false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
             moe_kernel<1, false, 0><<<(int)grid, NTHR, smem, stream>>>(p); }
    } else {
      if (csg == 1) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                      moe_kernel<1, false, 2, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 2, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
      else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<1, false, 2, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                           moe_kernel<1, false, 2, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
      else { cudaFuncSetAttribute(moe_kernel<1, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
             moe_kernel<1, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
    }
  } else {
    if (csg == 1) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                    moe_kernel<2, false, 0, false, false, 1><<<(int)grid, NTHR, smem, stream>>>(p); }
    else if (csg == 3) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                         moe_kernel<2, false, 0, false, false, 3><<<(int)grid, NTHR, smem, stream>>>(p); }
    else if (csg == 2) { cudaFuncSetAttribute(moe_kernel<2, false, 0, false, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                         moe_kernel<2, false, 0, false, false, 2><<<(int)grid, NTHR, smem, stream>>>(p); }
    else { cudaFuncSetAttribute(moe_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
           moe_kernel<2, false><<<(int)grid, NTHR, smem, stream>>>(p); }
  }
}
"""


M4_CPP_SRC = r"""
#include <torch/extension.h>
void moe_launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor gsall, torch::Tensor normw, torch::Tensor act, torch::Tensor yhat,
                torch::Tensor ss, torch::Tensor out, torch::Tensor p1done, torch::Tensor bar, torch::Tensor claims,
                torch::Tensor w2t, torch::Tensor actg, torch::Tensor yacc, torch::Tensor bark, torch::Tensor pnw,
                int64_t local_start, int64_t grid, int64_t nstages, int64_t evict_first, int64_t ntmax_override,
                int64_t seq_max_m, int64_t last_cta_max_m, int64_t m1c, torch::Tensor w13g, torch::Tensor w2g, int64_t csg, int64_t csbase);
"""

_M4_EXT = None


def _m4_ext():
    global _M4_EXT
    if _M4_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _M4_EXT = load_inline(
            name="moe5_mxr_m4",
            cpp_sources=M4_CPP_SRC,
            cuda_sources=M4_CUDA_SRC,
            functions=["moe_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"],
            verbose=False,
        )
    return _M4_EXT


_M4_EXT_LO = None


def _m4_ext_lo():   # (moe-1 RL0) same source, ptxas --register-usage-level=0
    global _M4_EXT_LO
    if _M4_EXT_LO is None:
        from torch.utils.cpp_extension import load_inline
        _M4_EXT_LO = load_inline(
            name="moe5_l2nlo_m4lo",
            cpp_sources=M4_CPP_SRC,
            cuda_sources=M4_CUDA_SRC_LO,
            functions=["moe_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math", "-Xptxas", "--register-usage-level=0"],
            verbose=False,
        )
    return _M4_EXT_LO


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


# Bit positions (m, e0, e1, sign) of the lo/hi code of each of the 4 output slots in a 32-bit word.
_M4_POS = [
    ((6, 7, 8, 15), (22, 23, 24, 31)),     # slot 0: w & M
    ((0, 1, 2, 9), (16, 17, 18, 25)),      # slot 1: (w << 6) & M
    ((12, 13, 14, 21), (28, 29, 30, 5)),   # slot 2: rotl(w, 26) & M
    ((10, 3, 4, 11), (26, 19, 20, 27)),    # slot 3: (rotl(w,4) & M') | (rotl(w,28) & bit6)
]


def _m4_encode_scales(sf):
    """e4m3 (any sign) -> (byte code c with bf16(0x7000 | c<<4) == |sf| * 2^106, neg mask, zero mask)."""
    a = sf.float()
    neg = a < 0
    a = a.abs()
    zero = a == 0
    safe = torch.where(zero, torch.ones_like(a), a)
    e = torch.floor(torch.log2(safe))
    m = safe / torch.exp2(e) - 1.0
    m3 = torch.round(m * 8.0)
    c = (e + 9.0) * 8.0 + m3
    c = torch.where(zero, torch.zeros_like(c), c)
    assert bool(((c >= 0) & (c <= 247)).all())
    c = c.to(torch.int32)
    # exactness check: decode
    dec = torch.exp2((c >> 3).float() - 9.0) * (1.0 + (c & 7).float() / 8.0)
    assert bool(torch.where(zero, True, dec == a).all()), "scale re-encoding not exact"
    return c.to(torch.uint8), neg, zero


def _xor_recode(word):
    """moe-3: lossless GF(2) re-encoding of slot 3's source bits so that the decode can use
    o3 = ((w << 4) ^ (w >> 4)) & 0x81C081C0 (bit p of o3 = w[p-4] ^ w[p+4]); slots 0-2 read other bits, unchanged."""
    b = lambda i: (word >> i) & 1
    n19 = b(19) ^ b(27)
    n11 = b(11) ^ n19
    n3 = b(3) ^ n11
    n10 = b(10) ^ b(2)
    n4 = b(4) ^ b(12)
    n26 = b(26) ^ b(18)
    n20 = b(20) ^ b(28)
    keep = ~((1 << 3) | (1 << 4) | (1 << 10) | (1 << 11) | (1 << 19) | (1 << 20) | (1 << 26))
    return (word & keep) | (n3 << 3) | (n4 << 4) | (n10 << 10) | (n11 << 11) | (n19 << 19) | (n20 << 20) | (n26 << 26)


def _m4_pack_rows(codes, cb):
    """codes uint8 [U, 16, 4096] (values 0..15), cb uint8 [U, 16, 256] -> uint8 [U, 36864]."""
    U = codes.shape[0]
    # k = 64J + 16q + 4s + t ; rows r = 8h + g
    c = codes.view(U, 2, 8, 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).to(torch.int64)  # [U, J, g, q, s, h, t]
    word = torch.zeros(c.shape[:5], dtype=torch.int64, device=codes.device)
    # (h, t) -> (slot, lohi)
    hts = {(0, 0): (0, 0), (0, 1): (0, 1), (1, 0): (1, 0), (1, 1): (1, 1),
           (0, 2): (2, 0), (0, 3): (2, 1), (1, 2): (3, 0), (1, 3): (3, 1)}
    for (h, t), (slot, lh) in hts.items():
        code = c[..., h, t]
        for bit in range(4):
            word |= ((code >> bit) & 1) << _M4_POS[slot][lh][bit]
    word = _xor_recode(word)
    word = word.to(torch.int64)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    fp4 = word.reshape(U, -1).view(torch.uint8)  # [U, 32768]
    # scales: [U, w(8), g(8), q(4), jj(8), h(2)] from cb[u, 8h+g, 4J+q], J = 8w+jj
    s = cb.view(U, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(U, 4096)
    return torch.cat([fp4, s], dim=1).contiguous()


def _si_pack_w2t(codes, cb):
    """(moe-2 zk1) transposed W2: codes uint8 [4096 rows, 4096 k] (0..15, signs/zeros folded), cb uint8 [4096, 256] ->
    uint8 [4 row blocks, 256 slices, 9216]: per (rb, slice) 1024 rows x 16 k in mma A-fragment words
    (row r = 1024rb + 128cw + 16(4i1+w) + 8h + g, k = 16s + 4q + t; word [cw][i1][lane=4g+q][w] holds (h, t)),
    then the 1024 block scales as [cw][g][i][h]."""
    c = codes.view(4, 8, 2, 4, 2, 8, 256, 4, 4).to(torch.int64).permute(0, 6, 1, 2, 5, 7, 3, 4, 8)  # [rb,s,cw,i1,g,q,w,h,t]
    word = torch.zeros(c.shape[:7], dtype=torch.int64, device=codes.device)
    hts = {(0, 0): (0, 0), (0, 1): (0, 1), (1, 0): (1, 0), (1, 1): (1, 1),
           (0, 2): (2, 0), (0, 3): (2, 1), (1, 2): (3, 0), (1, 3): (3, 1)}
    for (h, t), (slot, lh) in hts.items():
        code = c[..., h, t]
        for bit in range(4):
            word |= ((code >> bit) & 1) << _M4_POS[slot][lh][bit]
    word = _xor_recode(word)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    fp4 = word.reshape(4, 256, -1).view(torch.uint8)                                          # [4, 256, 8192]
    sc = cb.view(4, 8, 8, 2, 8, 256).permute(0, 5, 1, 4, 2, 3).reshape(4, 256, 1024)          # [rb, s, cw, g, i, h]
    return torch.cat([fp4, sc], dim=2).contiguous()


def _si_repack_w2(wq, sf):
    R = wq.shape[0]
    codes = torch.stack((wq & 0xF, wq >> 4), dim=-1).reshape(R, 4096)
    cb, neg, zero = _m4_encode_scales(sf)
    codes = codes.view(R, 256, 16)
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    return _si_pack_w2t(codes.view(R, 4096), cb)


def _cs5_unit(packed):
    """[U, 36864] M4 units -> [U, 35456] with direct-S2 5-bit per-(unit, h) scale deltas (CS=1, G=2048)."""
    U = packed.shape[0]
    codes = packed[:, :32768]
    s = packed[:, 32768:].to(torch.int32).view(U, 2048, 2)
    nz = s > 0
    big = torch.full_like(s, 1 << 20)
    base = torch.where(nz, s, big).amin(dim=1, keepdim=True)
    top = torch.where(nz, s, torch.full_like(s, -1)).amax(dim=1, keepdim=True)
    allz = top < 0
    base = torch.where(allz, torch.zeros_like(base), base)
    if not bool(((top - base) <= 31).logical_or(allz).all()):
        return None
    d = torch.where(nz, s - base, torch.zeros_like(s)).clamp(0, 31).view(U, 8, 32, 8, 2).to(torch.int64)
    p = d[..., 0] | (d[..., 1] << 16)
    lo_x = p[..., 0] | (p[..., 1] << 5) | (p[..., 2] << 10) | ((p[..., 6] & 0x00100010) << 11)
    lo_y = p[..., 3] | (p[..., 4] << 5) | (p[..., 5] << 10) | ((p[..., 7] & 0x00100010) << 11)
    lo = torch.stack([lo_x, lo_y], dim=-1)
    hi = (d[..., 6, 0] & 0xF) | ((d[..., 7, 0] & 0xF) << 4) | ((d[..., 6, 1] & 0xF) << 8) | ((d[..., 7, 1] & 0xF) << 12)
    lo32 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).view(torch.uint8).reshape(U, 2048)
    hi16 = torch.where(hi >= 2**15, hi - 2**16, hi).to(torch.int16).view(torch.uint8).reshape(U, 512)
    tail_i32 = torch.zeros((U, 32), dtype=torch.int32, device=packed.device)
    b0 = base[:, 0, 0].to(torch.int32)
    b1 = base[:, 0, 1].to(torch.int32)
    tail_i32[:, 0] = (b0 * 16 + 0x7000) | ((b1 * 16 + 0x7000) << 16)
    tail = tail_i32.view(torch.uint8)
    return torch.cat([codes, lo32, hi16, tail], dim=1).contiguous()


def _cs5_g64_unit(packed):
    """[U, 36864] M4 units -> [U, 35456] with direct-S2 5-bit per-(cw, lane>>3, h) 64-scale deltas (CS=3, G=64)."""
    U = packed.shape[0]
    codes = packed[:, :32768]
    s = packed[:, 32768:].to(torch.int32).view(U, 32, 64, 2)
    nz = s > 0
    big = torch.full_like(s, 1 << 20)
    base = torch.where(nz, s, big).amin(dim=2, keepdim=True)
    top = torch.where(nz, s, torch.full_like(s, -1)).amax(dim=2, keepdim=True)
    allz = top < 0
    base = torch.where(allz, torch.zeros_like(base), base)
    if not bool(((top - base) <= 31).logical_or(allz).all()):
        return None
    d = torch.where(nz, s - base, torch.zeros_like(s)).clamp(0, 31).view(U, 8, 32, 8, 2).to(torch.int64)
    p = d[..., 0] | (d[..., 1] << 16)
    lo_x = p[..., 0] | (p[..., 1] << 5) | (p[..., 2] << 10) | ((p[..., 6] & 0x00100010) << 11)
    lo_y = p[..., 3] | (p[..., 4] << 5) | (p[..., 5] << 10) | ((p[..., 7] & 0x00100010) << 11)
    lo = torch.stack([lo_x, lo_y], dim=-1)
    hi = (d[..., 6, 0] & 0xF) | ((d[..., 7, 0] & 0xF) << 4) | ((d[..., 6, 1] & 0xF) << 8) | ((d[..., 7, 1] & 0xF) << 12)
    lo32 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).view(torch.uint8).reshape(U, 2048)
    hi16 = torch.where(hi >= 2**15, hi - 2**16, hi).to(torch.int16).view(torch.uint8).reshape(U, 512)
    b0 = base[:, :, 0, 0].to(torch.int32)
    b1 = base[:, :, 0, 1].to(torch.int32)
    tail_i32 = (b0 * 16 + 0x7000) | ((b1 * 16 + 0x7000) << 16)
    tail = tail_i32.contiguous().view(torch.uint8).reshape(U, 128)
    return torch.cat([codes, lo32, hi16, tail], dim=1).contiguous()


def _csg_unit(packed, base):
    U = packed.shape[0]
    s = packed[:, 32768:].view(U, 256, 16).to(torch.int64)
    d = torch.where(s > 0, s - base, torch.zeros_like(s)).clamp(0, 63)
    lo = torch.zeros((U, 256, 2), dtype=torch.int64, device=packed.device)
    for hh in range(2):
        for j in range(8):
            lo[..., hh] |= (d[..., 8 * hh + (j >> 1) + 4 * (j & 1)] & 0xF) << (4 * j)
    hi = torch.zeros((U, 256), dtype=torch.int64, device=packed.device)
    for sidx in range(16):
        hi |= ((d[..., sidx] >> 4) & 3) << (8 * (sidx & 3) + 2 * (sidx >> 2))
    lo8 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).view(torch.uint8).reshape(U, 2048)
    hi8 = torch.where(hi >= 2**31, hi - 2**32, hi).to(torch.int32).view(torch.uint8).reshape(U, 1024)
    return torch.cat([packed[:, :32768], lo8, hi8], dim=1).contiguous()


def _m4_repack_expert(wq, sf, gated):
    R = wq.shape[0]
    codes = torch.stack((wq & 0xF, wq >> 4), dim=-1).reshape(R, 4096)
    cb, neg, zero = _m4_encode_scales(sf)
    codes = codes.view(R, 256, 16)
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    codes = codes.view(R, 4096)
    if gated:
        half = R // 2
        rows = torch.cat([codes[:half].view(half // 8, 8, 4096), codes[half:].view(half // 8, 8, 4096)], dim=1)
        srows = torch.cat([cb[:half].view(half // 8, 8, 256), cb[half:].view(half // 8, 8, 256)], dim=1)
    else:
        rows = codes.view(R // 16, 16, 4096)
        srows = cb.view(R // 16, 16, 256)
    return _m4_pack_rows(rows, srows)


def _m1c_pack16(vals):
    """vals int64 [..., 16] (5-bit deltas) -> uint8 [..., 10]: A = 2 words (v0-5 | v15 bits0-1 << 30, v6-11 | v15 bits2-3 << 30),
    B = u16 (v12-14 | v15 bit4 << 15). Returned as (A [..., 8] uint8, B [..., 2] uint8)."""
    v = vals.to(torch.int64)
    w0 = torch.zeros(v.shape[:-1], dtype=torch.int64, device=v.device); w1 = torch.zeros_like(w0); w2 = torch.zeros_like(w0)
    for f in range(6):
        w0 |= v[..., f] << (5 * f); w1 |= v[..., 6 + f] << (5 * f)
    for f in range(3):
        w2 |= v[..., 12 + f] << (5 * f)
    v15 = v[..., 15]
    w0 |= (v15 & 3) << 30; w1 |= ((v15 >> 2) & 3) << 30; w2 |= ((v15 >> 4) & 1) << 15
    A = torch.stack([w0, w1], dim=-1)
    A = torch.where(A >= 2**31, A - 2**32, A).to(torch.int32).contiguous().view(torch.uint8)    # [..., 8]
    B = w2.to(torch.int16).contiguous().view(torch.uint8).reshape(*w2.shape, 2)
    return A, B


def _m1c_deltas(sc, z):
    """sc int [N, 64, 64] scale codes of N units x 64 (cw, g) groups of 64 scales -> (deltas [N, 64, 64], base [N, 64], fits)."""
    big = torch.full_like(sc, 1 << 20)
    base = torch.where(z, big, sc).amin(dim=-1)
    top = torch.where(z, torch.full_like(sc, -1), sc).amax(dim=-1)
    allz = top < 0
    base = torch.where(allz, torch.zeros_like(base), base)
    fits = bool(((top - base) <= 31).logical_or(allz).all())
    d = torch.where(z, torch.zeros_like(sc), sc - base[..., None]).clamp(0, 31)
    return d, base, fits


def _m1c_header(base):
    h16 = ((base.to(torch.int32) << 4) + 0x3E00).to(torch.int16).contiguous()
    return h16.view(torch.uint8).reshape(base.shape[0], 128)


def _m1c_w13(w13_e, sf):
    """M=1 GEMM1 units [512, 36864] -> compressed [512, 35456] with per-(cw, g) 64-scale bases."""
    R = sf.shape[0]
    cb, neg, zero = _m4_encode_scales(sf)
    half = R // 2
    zr = torch.cat([zero[:half].view(half // 8, 8, 256), zero[half:].view(half // 8, 8, 256)], dim=1)   # [512, 16, 256]
    zs = zr.reshape(512, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(512, 8, 8, 4, 2, 4, 2)
    sc = w13_e[:, 32768:].to(torch.int64).view(512, 8, 8, 4, 2, 4, 2)
    lanes_sc, lanes_z = [], []
    for q in range(4):
        qs, hh = (2 * q) & 3, q >> 1
        lanes_sc.append(torch.cat([sc[:, :, :, qs, hh].reshape(512, 8, 8, 8), sc[:, :, :, qs + 1, hh].reshape(512, 8, 8, 8)], dim=-1))
        lanes_z.append(torch.cat([zs[:, :, :, qs, hh].reshape(512, 8, 8, 8), zs[:, :, :, qs + 1, hh].reshape(512, 8, 8, 8)], dim=-1))
    V_sc = torch.stack(lanes_sc, dim=3).reshape(512, 64, 64)
    V_z = torch.stack(lanes_z, dim=3).reshape(512, 64, 64)
    d, base, fits = _m1c_deltas(V_sc, V_z)
    A, B = _m1c_pack16(d.view(512, 8, 32, 16))
    sfield = torch.cat([A.reshape(512, 8, 256), B.reshape(512, 8, 64)], dim=2).reshape(512, 2560)
    return torch.cat([w13_e[:, :32768], sfield, _m1c_header(base)], dim=1).contiguous(), fits


def _m1c_w2t(w2t_e, sf):
    """M=1 GEMM2 units from w2t_e [4 rb, 256 slices, 9216] -> compressed [4, 64, 35456] with per-(cw, g) 64-scale bases."""
    cb, neg, zero = _m4_encode_scales(sf)
    zs = zero.view(4, 8, 8, 2, 8, 256).permute(0, 5, 1, 4, 2, 3).reshape(256, 4, 64, 16).permute(0, 2, 1, 3).reshape(256, 64, 64)
    sc = w2t_e[:, :, 8192:].to(torch.int64).view(256, 4, 64, 16).permute(0, 2, 1, 3).reshape(256, 64, 64)
    d, base, fits = _m1c_deltas(sc, zs)
    d_q = d.view(4, 64, 64, 4, 16).permute(0, 1, 3, 2, 4).reshape(4, 64, 4, 8, 8, 16)
    A, B = _m1c_pack16(d_q)
    codes = w2t_e[:, :, :8192].reshape(4, 64, 4, 8192)
    sl = torch.cat([codes, A.reshape(4, 64, 4, 512), B.reshape(4, 64, 4, 128)], dim=3).reshape(4, 64, 4 * 8832)
    return torch.cat([sl, _m1c_header(base).view(4, 64, 128)], dim=2).contiguous(), fits


def _m4_prepare(weights):
    dev = weights["w13"].device
    nloc = 32
    w13 = torch.empty((nloc, 512, 36864), dtype=torch.uint8, device=dev)
    w2 = torch.empty((nloc, 256, 36864), dtype=torch.uint8, device=dev)
    w2t = torch.empty((nloc, 4, 256, 9216), dtype=torch.uint8, device=dev)
    for e in range(nloc):
        w13[e] = _m4_repack_expert(weights["w13"][e], weights["w13_sf"][e], True)
        w2[e] = _m4_repack_expert(weights["w2"][e], weights["w2_sf"][e], False)
        w2t[e] = _si_repack_w2(weights["w2"][e], weights["w2_sf"][e])
    # (moe-2 M1C) M=1 copies with compressed block scales (lossless; per matrix only if every unit fits)
    w13c = torch.empty((nloc, 512, 35456), dtype=torch.uint8, device=dev)
    w2tc = torch.empty((nloc, 4, 64, 35456), dtype=torch.uint8, device=dev)
    fit13 = fit2 = True
    for e in range(nloc):
        w13c[e], f1 = _m1c_w13(w13[e], weights["w13_sf"][e]); fit13 = fit13 and f1
        w2tc[e], f2 = _m1c_w2t(w2t[e], weights["w2_sf"][e]); fit2 = fit2 and f2
    m1c = (1 if fit13 else 0) | (2 if (fit2 and fit13) else 0)   # (W2C only together with W1C: no instantiation for 2)
    if not fit13: w13c = None
    if not (fit2 and fit13): w2tc = None
    # Try 5-bit per-unit CS (csg = 1, 35456 B) first; fallback to 6-bit global-base CS (csg = 2, 35840 B), else csg = 0
    w13g = torch.empty((nloc, 512, 35456), dtype=torch.uint8, device=dev)
    w2g = torch.empty((nloc, 256, 35456), dtype=torch.uint8, device=dev)
    csg_mode = 1
    lo_c = 0
    for e in range(nloc):
        a5 = _cs5_unit(w13[e]); b5 = _cs5_unit(w2[e])
        if a5 is None or b5 is None:
            csg_mode = 0
            break
        w13g[e] = a5; w2g[e] = b5
    s13 = w13[:, :, 32768:]; s2 = w2[:, :, 32768:]
    sct = w2t.view(nloc, 4, 256, 9216)[..., 8192:]
    lo_c = min(int(torch.where(s13 > 0, s13, torch.full_like(s13, 255)).min()),
               int(torch.where(s2 > 0, s2, torch.full_like(s2, 255)).min()),
               int(torch.where(sct > 0, sct, torch.full_like(sct, 255)).min()))
    hi_c = max(int(s13.max()), int(s2.max()), int(sct.max()))
    if lo_c > hi_c: lo_c = 0
    if fit13 and not fit2 and (hi_c - lo_c) <= 63:
        w2tc = torch.empty((nloc, 4, 64, 35840), dtype=torch.uint8, device=dev)
        for e in range(nloc):
            p = w2t[e].view(4, 256, 9216)
            s = p[..., 8192:].reshape(4, 256, 64, 16).to(torch.int64)
            d = torch.where(s > 0, s - lo_c, torch.zeros_like(s)).clamp(0, 63)
            lo = torch.zeros((4, 256, 64, 2), dtype=torch.int64, device=dev)
            for hh in range(2):
                for j in range(8):
                    lo[..., hh] |= (d[..., 8 * hh + (j >> 1) + 4 * (j & 1)] & 0xF) << (4 * j)
            hi = torch.zeros((4, 256, 64), dtype=torch.int64, device=dev)
            for sidx in range(16):
                hi |= ((d[..., sidx] >> 4) & 3) << (8 * (sidx & 3) + 2 * (sidx >> 2))
            lo8 = torch.where(lo >= 2**31, lo - 2**32, lo).to(torch.int32).view(torch.uint8).reshape(4, 256, 512)
            hi8 = torch.where(hi >= 2**31, hi - 2**32, hi).to(torch.int32).view(torch.uint8).reshape(4, 256, 256)
            w2tc[e] = torch.cat([p[..., :8192], lo8, hi8], dim=2).reshape(4, 64, 35840).contiguous()
        m1c = 5
    if csg_mode == 0:
        csg_mode = 3
        for e in range(nloc):
            a5 = _cs5_g64_unit(w13[e]); b5 = _cs5_g64_unit(w2[e])
            if a5 is None or b5 is None:
                csg_mode = 0
                break
            w13g[e] = a5; w2g[e] = b5
    if csg_mode == 0:
        if (hi_c - lo_c) <= 63:
            csg_mode = 2
            w13g = torch.empty((nloc, 512, 35840), dtype=torch.uint8, device=dev)
            w2g = torch.empty((nloc, 256, 35840), dtype=torch.uint8, device=dev)
            for e in range(nloc):
                w13g[e] = _csg_unit(w13[e], lo_c); w2g[e] = _csg_unit(w2[e], lo_c)
        else:
            w13g = w2g = torch.empty(0, dtype=torch.uint8, device=dev); lo_c = 0
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(dev)
    gsall = torch.cat([weights["w13_gs"][:nloc].float(), weights["w2_gs"][:nloc].float()]) * 2.0**20
    state = {
        "w13": w13, "w2": w2, "w2t": w2t, "w13g": w13g, "w2g": w2g, "csg": csg_mode, "csgbase": lo_c, "w13c": w13c, "w2tc": w2tc, "m1c": m1c,
        "actg": torch.full((8 * 4096,), -(1 << 32), dtype=torch.int64, device=dev),   # tag 0xFFFFFFFF: never a valid epoch
        "yacc": torch.zeros((2, 8, 4096), dtype=torch.float32, device=dev),
        "bark": torch.zeros(4, dtype=torch.int32, device=dev),
        "pnw": weights["post_norm_w"].to(device=dev, dtype=torch.bfloat16).contiguous(),
        "gsall": gsall.contiguous(),
        "normw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "p1done": torch.zeros(65536, dtype=torch.int32, device=dev),
        "bar": torch.zeros(4, dtype=torch.int32, device=dev),
        "claims": torch.zeros(2048, dtype=torch.int32, device=dev),
        "actp": torch.full((2, 8 * 56, 4096), -1, dtype=torch.int16, device=dev),   # act halves by call parity, 0xFFFF = not written
        "ss2": torch.zeros(1024, dtype=torch.float32, device=dev),               # ss halves by call parity
        "grid": props.multi_processor_count,
    }
    _m4_ext()
    _m4_ext_lo()   # (moe-1 RL0)
    return state


def _m4_kernel_fn(data, state):
    cfg = data["config"]
    assert cfg["local_count"] == 32 and cfg["local_start"] == 0
    x = data["hidden_states"]
    M = x.shape[0]
    dev = x.device
    P = 8 * M
    act = state["actp"]
    yhat = torch.empty((P, 4096), dtype=torch.float32, device=dev)
    ss = state["ss2"]
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    (_m4_ext_lo() if 5 <= M <= 32 else _m4_ext()).moe_launch(x.contiguous(),   # (moe-1 RL0) one-tile SQ=2 kernels from the level-0 build
                       data["topk_ids"].to(torch.int32).contiguous(),
                      data["topk_weights"].to(torch.float32).contiguous(),
                      state["w13c"] if (M == 1 and state["m1c"] & 1) else state["w13"], state["w2"], state["gsall"], state["normw"],
                      act, yhat, ss, out, state["p1done"], state["bar"], state["claims"],
                      state["w2tc"] if (M == 1 and (state["m1c"] & 6)) else state["w2t"], state["actg"], state["yacc"], state["bark"], state["pnw"], cfg["local_start"],
                      state["grid"], 5, 1, (1 if M <= 32 else 0), 4, 4, state["m1c"] if M == 1 else 0, state["w13g"], state["w2g"], state["csg"], state["csgbase"])
    return out


# ===================== moe5_hx (M > M4_MAX_M) =====================

from typing import TypedDict

import torch

HX_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define HX_NSMALL 24          // wgmma width for hot virtual experts with <= HX_NSMALL tokens (the other width is 64)
#define DEV __device__ __forceinline__

namespace moe4 {

constexpr int H = 4096, I = 4096, NLOC = 32;
constexpr int NCW = 8;                  // consumer warps (0..7); warp 8 = producer; warps 9,10 = epilogue
constexpr int NTHR = (NCW + 3) * 32;
constexpr int BAR_N = (NCW + 1) * 32;   // named barrier participants: consumers + one epilogue warp
constexpr int UNIT = 36864;             // 16 rows x 4096 k
constexpr int UNITG5 = 35456;           // 5-bit per-unit compressed unit
constexpr int UNITG6 = 35840;           // 6-bit global-base compressed unit
constexpr int CHUNK = 576;              // 16 rows x 64 k: 512 B codes + 64 B scales
__device__ __forceinline__ uint2 cs5_half(const uint8_t* st, int cw, int L, int hh, uint32_t base4) {
  const uint32_t lo = *reinterpret_cast<const uint32_t*>(st + 32768 + (cw * 32 + L) * 8 + hh * 4);
  const uint32_t h8 = (uint32_t)*reinterpret_cast<const uint16_t*>(st + 34816 + (cw * 32 + L) * 2) >> (8 * hh);
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | (((h8 & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((((h8 >> 4) & 0xFu) * 0x02040810u) & 0x10101010u)) + base4;
  return r;
}
__device__ __forceinline__ uint32_t cs5_s2(uint2 lo, uint32_t hp, uint32_t bias2, int jj) {
  if (jj == 0) return (lo.x & 0x001F001Fu) * 16u + bias2;
  if (jj == 1) return ((lo.x >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 2) return ((lo.x >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 3) return (lo.y & 0x001F001Fu) * 16u + bias2;
  if (jj == 4) return ((lo.y >> 5) & 0x001F001Fu) * 16u + bias2;
  if (jj == 5) return ((lo.y >> 10) & 0x001F001Fu) * 16u + bias2;
  if (jj == 6) return (((hp & 0x000F000Fu) | ((lo.x >> 11) & 0x00100010u)) * 16u) + bias2;
  return ((hp & 0x00F000F0u) | ((lo.y >> 7) & 0x01000100u)) + bias2;
}
__device__ __forceinline__ uint2 csg_dec8(uint32_t lo, uint32_t hi, int hh, uint32_t base4) {
  hi >>= 4 * hh;
  uint2 r;
  r.x = ((lo & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u)) + base4;
  r.y = (((lo >> 4) & 0x0F0F0F0Fu) | ((hi << 2) & 0x30303030u)) + base4;
  return r;
}
__device__ __forceinline__ uint4 csg_full(const uint8_t* st, int cw, int L, uint32_t base4) {
  const uint2 lo = *reinterpret_cast<const uint2*>(st + 32768 + (cw * 32 + L) * 8);
  const uint32_t hi = *reinterpret_cast<const uint32_t*>(st + 34816 + (cw * 32 + L) * 4);
  const uint2 a = csg_dec8(lo.x, hi, 0, base4), b = csg_dec8(lo.y, hi, 1, base4);
  return make_uint4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint32_t scale_pair2(uint32_t w, uint32_t bs) { return __byte_perm(w, 0u, 0x4040u | bs | ((bs + 1) << 8)) * 16u + 0x70007000u; }
constexpr int U1 = 512, U2 = 256;       // units per expert in GEMM1 / GEMM2
constexpr int QN = 32;                  // cold issue queue length (> NS + 2)
constexpr int BAR_FULL0 = 1, BAR_FREE0 = 3, BAR_START = 5, BAR_CONS = 6;
constexpr int CMAX = 8;                 // cold experts: <= 8 tokens
constexpr int HMAX = 64;                // hot virtual experts: <= 64 tokens (8 n-tiles)
constexpr int HW_BYTES = 8 * 4 * CHUNK; // hot stage weights: 8 units x 4 chunks (256 k)
constexpr int WG_HSLOT = 51200;         // wgmma hot slot: weights (18432 B) + acts [4 q][64 rows][128 B] (32768 B)
constexpr int WG_NSH = 4;               // hot slots (divides the 16 stages of a row-block -> compile-time slot index)
__host__ __device__ inline size_t ring_bytes(int ns) {
  const size_t c = (size_t)ns * (UNIT + NCW * 512), h = (size_t)WG_NSH * WG_HSLOT;   // (moe-3 SLOTRED) + per-slot partials
  return c > h ? c : h;
}
constexpr int MAXHS = 8;
constexpr int MAXV = 1024;              // claim counter slots per phase
#define HOT_FLOOR 0.9f
#define HOT_SCALE 0.80f        // re-calibrated after the hot-stage speedups (interleaved A/B, H100 and TMA-off)
#define HOT_GRAN_NV 3
#define HOT_GRAN_F 0.8f

struct Params {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* w2; const float* gsall; const float* normw;
  __nv_bfloat16* act; float* yhat; float* ss; __nv_bfloat16* out; __nv_bfloat16* xg;
  int* p1done; int* bar; int* claims; int* hq; int* gctr; int* hdone;
  int M; int local_start; int nstages; int evict_first; int seq_max_m;
  const uint8_t* w13c; const uint8_t* w2c; uint32_t csb4;
};

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory"); }
DEV void mbar_inval(uint64_t* b) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV uint32_t mbar_test(uint64_t* b, uint32_t parity) {   // (moe-3) non-blocking: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return r;
}
DEV void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
DEV uint64_t make_policy(int evict_first) {
  uint64_t p;
  if (evict_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEV void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}
DEV void tma_load_1d_nohint(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
DEV void tma_load_3d(void* dst, const CUtensorMap* tm, int c0, int c1, int c2, uint64_t* b) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(b)) : "memory");
}
DEV void tma_load_3d_hint(void* dst, const CUtensorMap* tm, int c0, int c1, int c2, uint64_t* b, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(b)), "l"(pol) : "memory");
}
// moe-2: GEMM1 outputs (act) and GEMM2 outputs (yhat) are re-read soon (GEMM2 B rows / combine) -> keep them in L2
// while the weight stream is marked evict_first
DEV uint64_t policy_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void st_bf16_last(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(pol) : "memory"); }
DEV void st_b32_last(void* a, uint32_t v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(v), "l"(pol) : "memory"); }
DEV void st_f32_last(float* a, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(pol) : "memory"); }
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEV void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2u(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// 8 FP4 codes -> 4 bf16x2 A-fragment registers (value * 2^-126 * scale)
DEV void dequant(uint32_t w, uint32_t Sg, uint32_t Sg8, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  uint32_t t = __funnelshift_l(w, w, 28) & 0x00400040u;
  uint32_t o3 = (__funnelshift_l(w, w, 4) & 0x81808180u) | t;
  a0 = hmul2u(o0, Sg); a1 = hmul2u(o1, Sg8); a2 = hmul2u(o2, Sg); a3 = hmul2u(o3, Sg8);
}
// 2 scale bytes (row g, row g+8) -> two broadcast bf16x2 scales
DEV void scale_pairs(uint32_t sv, uint32_t& Sg, uint32_t& Sg8) {
  Sg = (sv & 0xFFu) * 0x00100010u + 0x70007000u;
  Sg8 = ((sv >> 8) & 0xFFu) * 0x00100010u + 0x70007000u;
}
DEV float silu(float g) { return g / (1.f + __expf(-g)); }
DEV float silu_t(float g) {   // (moe-3) one MUFU: g * sigmoid(g) = 0.5 g (1 + tanh(g / 2)), tanh.approx rel. err ~2^-11
  float t; const float h = 0.5f * g;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h);
}
// moe-1: both row scales of a block pair in one bf16x2 register S = (S_g, S_g8); HMUL2 broadcasts the half it needs
DEV uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV void dequant2(uint32_t w, uint32_t S, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t MK = 0x81C081C0u;
  uint32_t o0 = w & MK;
  uint32_t o1 = (w << 6) & MK;
  uint32_t o2 = __funnelshift_l(w, w, 26) & MK;
  // moe-1: rotl(w,4) and rotl(w,28) never wrap under these masks -> plain shifts (ptxas can put the left shifts on
  // the IMAD pipe): 5 LOP3 + 2 SHF on the ALU pipe per word
  uint32_t o3 = ((w << 4) ^ (w >> 4)) & MK;   // moe-3 XOR decode: slot-3 source bits re-encoded in prepare()
  a0 = hmul2_lo(o0, S); a1 = hmul2_hi(o1, S); a2 = hmul2_lo(o2, S); a3 = hmul2_hi(o3, S);
}
// 2 scale bytes (row g, row g+8) -> (S_g, S_g8) in one register
DEV uint32_t scale_pair_u16(uint32_t sv) { return __byte_perm(sv, 0u, 0x4140u) * 16u + 0x70007000u; }

// ---- wgmma (moe-3)
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> DEV void pin_u32(uint32_t* r) {
  #pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
template <int N> DEV void pin_f32(float* r) {
  #pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
// SW128 K-major smem matrix descriptor: start >> 4, LBO 0, SBO 1024 B, layout type 1 (128B swizzle)
DEV uint64_t gmma_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wgmma_n32(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEV void wgmma_n24(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEV void wgmma_n64(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// column permutation (within each 64-k block) of the hot activation copies (xg, hot rows of act): makes wgmma's natural
// k16 order match the weights' per-lane k order (MMA step j <-> k = 64c + 16q + 4j + i)
DEV int perm_col(int j) {
  const int l = j & 63;
  return (j & ~63) | (((l >> 2) & 3) << 4) | (((l >> 1) & 1) << 3) | ((l >> 4) << 1) | (l & 1);
}
DEV void gather_row_perm(uint32_t* dst, const uint32_t* src, int t0, int nt) {
  for (int idx = t0; idx < 2048; idx += nt) {
    const int L = idx & 31;
    dst[(idx & ~31) + 8 * ((L >> 1) & 3) + 4 * (L & 1) + (L >> 3)] = __ldg(src + idx);
  }
}

struct VEnt { int e, pstart, ntok, pad; };

// largest i with start[i] <= v
DEV int owner_of(const int* start, int n, int v) {
  int lo = 0, hi = n - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (start[mid] <= v) lo = mid; else hi = mid - 1; }
  return lo;
}

// One hot row-block (128 rows = 2 warpgroups x 64, 16 stages of 256 k) with wgmma m64nNk16, A = dequantized registers
// (moe-3). Slots are fixed (WG_NSH x WG_HSLOT) and a row-block starts at a stage index divisible by WG_NSH, so stage sl of
// each group of four uses slot sl: the smem descriptors are compile-time offsets (uniform registers), which keeps ptxas
// from serializing the wgmma chain. One commit group per 64-k chunk (4 wgmma), A double-buffered.
template <int N>
DEV void hot_rowblock(uint8_t* ring, uint64_t* fullb, uint64_t* emptyb, int it, int warp, int lane, float* d) {
  uint32_t A[2][16];
  #pragma unroll
  for (int b = 0; b < 2; ++b)
    #pragma unroll
    for (int i = 0; i < 16; ++i) A[b][i] = 0u;
  uint32_t nready = 0;                       // (moe-3 HET) this stage's full barrier already seen complete
  #pragma unroll 1
  for (int cg = 0; cg < 4; ++cg) {
    #pragma unroll
    for (int sl = 0; sl < WG_NSH; ++sl) {
      if (!nready) mbar_wait(&fullb[sl], ((it >> 2) + cg) & 1);
      const uint8_t* wu = ring + sl * WG_HSLOT + warp * (4 * CHUNK);
      const uint64_t dbase = gmma_desc(smem_u32(ring + sl * WG_HSLOT + HW_BYTES));
      uint4 cw_n = *reinterpret_cast<const uint4*>(wu + lane * 16);              // (moe-3 HPF) one chunk ahead
      uint32_t sv_n = *reinterpret_cast<const uint16_t*>(wu + 512 + lane * 2);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 cw = cw_n;
        const uint32_t sv = sv_n;
        if (q < 3) {
          cw_n = *reinterpret_cast<const uint4*>(wu + (q + 1) * CHUNK + lane * 16);
          sv_n = *reinterpret_cast<const uint16_t*>(wu + (q + 1) * CHUNK + 512 + lane * 2);
        }
        const uint32_t S2 = scale_pair_u16(sv);
        uint32_t* Ab = A[q & 1];
        if (cg > 0 || sl > 0 || q >= 2) wgmma_wait<1>();            // group that last used this buffer has retired
        if (q == 1 && (cg > 0 || sl > 0)) {                          // ... and so has the previous stage's last group
          __syncwarp();
          if (lane == 0) mbar_arrive(&emptyb[(sl + WG_NSH - 1) % WG_NSH]);
        }
        pin_u32<16>(Ab);
        dequant2(cw.x, S2, Ab[0], Ab[1], Ab[2], Ab[3]);
        dequant2(cw.y, S2, Ab[4], Ab[5], Ab[6], Ab[7]);
        dequant2(cw.z, S2, Ab[8], Ab[9], Ab[10], Ab[11]);
        dequant2(cw.w, S2, Ab[12], Ab[13], Ab[14], Ab[15]);
        if (q == 3) {                                                // moe-3: this stage's codes are in registers ->
          __syncwarp();                                              // its weight area may be refilled already
          if (lane == 0) mbar_arrive(&emptyb[WG_NSH + sl]);
          if (sl < WG_NSH - 1) nready = mbar_test(&fullb[sl + 1], ((it >> 2) + cg) & 1);   // (moe-3 HET) next stage
          else nready = cg < 3 ? mbar_test(&fullb[0], ((it >> 2) + cg + 1) & 1) : 0u;
        }
        wgmma_fence();
        pin_u32<16>(Ab);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t dk = dbase + (uint64_t)((q * N * 128 + kk * 32) >> 4);
          if constexpr (N == 24) wgmma_n24(d, Ab + 4 * kk, dk);
          else if constexpr (N == 32) wgmma_n32(d, Ab + 4 * kk, dk);
          else wgmma_n64(d, Ab + 4 * kk, dk);
        }
        wgmma_commit();
        pin_u32<16>(Ab);
      }
    }
  }
  wgmma_wait<0>();
  pin_f32<N / 2>(d);
  pin_u32<16>(A[0]); pin_u32<16>(A[1]);
  __syncwarp();
  if (lane == 0) mbar_arrive(&emptyb[WG_NSH - 1]);
}

// hot row-block epilogue (moe-3), straight-line so the MUFU/SHFL latencies of the (n-tile, token) pairs overlap: all
// values, then all shuffles, then the masked stores (the per-pair branchy chain compiled to a fully serial sequence)
template <int N>
DEV void hot_epi(const Params& p, const float* d, int ph, int u, int g, int t4, int Mv, int po, float gs, float w0, float w1,
                 uint64_t polL) {
  constexpr int NTT = N / 8;
  if (ph == 0) {
    float v[NTT][2], w[NTT][2];
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      #pragma unroll
      for (int jj = 0; jj < 2; ++jj) v[nt][jj] = silu_t(d[4 * nt + jj] * gs) * (d[4 * nt + 2 + jj] * gs);
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      #pragma unroll
      for (int jj = 0; jj < 2; ++jj) w[nt][jj] = __shfl_xor_sync(0xffffffffu, v[nt][jj], 4);   // row g ^ 1
    if (!(g & 1)) {
      __nv_bfloat16* base = p.act + (size_t)po * I + perm_col(8 * u + g);   // j = 8u+g and j+1 adjacent after the perm
      #pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int tok = nt * 8 + 2 * t4 + jj;
          if (tok < Mv) {
            const __nv_bfloat162 pr = __floats2bfloat162_rn(v[nt][jj], w[nt][jj]);
            *reinterpret_cast<__nv_bfloat162*>(base + (size_t)tok * I) = pr;
          }
        }
    }
    if (u == 0 && g == 0) {
      #pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) { const int tok = nt * 8 + 2 * t4 + jj; if (tok < Mv) p.ss[(po + tok) * 32] = 0.f; }
    }
  } else {
    float y0[NTT][2], y1[NTT][2], q[NTT][2];
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      #pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        y0[nt][jj] = d[4 * nt + jj] * w0; y1[nt][jj] = d[4 * nt + 2 + jj] * w1;
        q[nt][jj] = y0[nt][jj] * y0[nt][jj] + y1[nt][jj] * y1[nt][jj];
      }
    // (moe-4) reduce-scatter over g (lanes xor 4, 8, 16): V values (padded to a power of two >= 8) -> V/8 per lane
    constexpr int V = (2 * NTT) <= 8 ? 8 : 16;
    float r1[V / 2], r2[V / 4], r3[V / 8];
    {
      float qa[V];
      #pragma unroll
      for (int i = 0; i < V; ++i) qa[i] = (i < 2 * NTT) ? q[i >> 1][i & 1] : 0.f;
      const bool b1 = (g & 1) != 0, b2 = (g & 2) != 0, b4 = (g & 4) != 0;
      #pragma unroll
      for (int i = 0; i < V / 2; ++i) {
        const float snd = b1 ? qa[i] : qa[i + V / 2], kp = b1 ? qa[i + V / 2] : qa[i];
        r1[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 4);
      }
      #pragma unroll
      for (int i = 0; i < V / 4; ++i) {
        const float snd = b2 ? r1[i] : r1[i + V / 4], kp = b2 ? r1[i + V / 4] : r1[i];
        r2[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 8);
      }
      #pragma unroll
      for (int i = 0; i < V / 8; ++i) {
        const float snd = b4 ? r2[i] : r2[i + V / 8], kp = b4 ? r2[i + V / 8] : r2[i];
        r3[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 16);
      }
    }
    float* yb = p.yhat + (size_t)po * H + 16 * u + g;
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      #pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int tok = nt * 8 + 2 * t4 + jj;
        if (tok < Mv) {
          yb[(size_t)tok * H] = y0[nt][jj]; yb[(size_t)tok * H + 8] = y1[nt][jj];
        }
      }
    {
      const int vb = ((g & 1) ? V / 2 : 0) + ((g & 2) ? V / 4 : 0) + ((g & 4) ? V / 8 : 0);
      #pragma unroll
      for (int i = 0; i < V / 8; ++i) {
        const int vi = vb + i, tok = (vi >> 1) * 8 + 2 * t4 + (vi & 1);
        if (vi < 2 * NTT && tok < Mv) atomicAdd(&p.ss[(po + tok) * 32], r3[i]);
      }
    }
  }
}

template <bool HOT, int CS = 0>
__global__ void __launch_bounds__(NTHR, 1) moe_kernel(Params p, const __grid_constant__ CUtensorMap tm_w13,
                                                      const __grid_constant__ CUtensorMap tm_w2,
                                                      const __grid_constant__ CUtensorMap tm_xg,
                                                      const __grid_constant__ CUtensorMap tm_act,
                                                      const __grid_constant__ CUtensorMap tm_xg64,
                                                      const __grid_constant__ CUtensorMap tm_act64) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = p.M, MW = (M + 31) >> 5;
  const int NS = p.nstages;
  const int G = gridDim.x, b = blockIdx.x;

  // ---- smem carve-up
  uint8_t* ring = smem;
  size_t off = ring_bytes(NS);
  float* red = reinterpret_cast<float*>(smem + off); off += NCW * 128 * 4;
  float* gss = reinterpret_cast<float*>(smem + off); off += 64 * 4;
  uint64_t* fullb = reinterpret_cast<uint64_t*>(smem + off); off += MAXHS * 8;
  uint64_t* emptyb = reinterpret_cast<uint64_t*>(smem + off); off += MAXHS * 8;
  uint64_t* cfb = reinterpret_cast<uint64_t*>(smem + off); off += MAXHS * 8;     // (moe-5) cold-phase barriers
  uint64_t* ceb = reinterpret_cast<uint64_t*>(smem + off); off += MAXHS * 8;
  uint64_t* crf = reinterpret_cast<uint64_t*>(smem + off); off += MAXHS * 8;     // (moe-3 SLOTRED) slot partials stored
  uint64_t* auxb = reinterpret_cast<uint64_t*>(smem + off); off += 8;
  uint64_t* rbd = reinterpret_cast<uint64_t*>(smem + off); off += 4 * 8;   // hot row-block done: consumers -> signal warp
  uint64_t* redfull = reinterpret_cast<uint64_t*>(smem + off); off += 16;   // cold partial buffer b written by all consumers
  uint64_t* redempty = reinterpret_cast<uint64_t*>(smem + off); off += 16;  // cold partial buffer b read by its epilogue warp
  int* slot_unit = reinterpret_cast<int*>(smem + off); off += 16 * 4;
  int* qunit = reinterpret_cast<int*>(smem + off); off += QN * 4;
  volatile int* qissued = reinterpret_cast<volatile int*>(smem + off); off += 16;
  int* misc = reinterpret_cast<int*>(smem + off); off += 16 * 4;
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + off); off += NLOC * MW * 4;
  int* wpre = reinterpret_cast<int*>(smem + off); off += NLOC * MW * 4;
  int* cnt = reinterpret_cast<int*>(smem + off); off += 64 * 4;
  int* offs = reinterpret_cast<int*>(smem + off); off += 64 * 4;
  int* hstart = reinterpret_cast<int*>(smem + off); off += 64 * 4;   // first hot virtual expert of each expert
  VEnt* vtab = reinterpret_cast<VEnt*>(smem + off); off += 33 * 16;   // cold virtual experts (one per cold expert)
  VEnt* htab = reinterpret_cast<VEnt*>(smem + off); off += (M / 8 + 33) * 16;  // hot virtual experts (<= sum ceil(c/64))
  uint16_t* toklist = reinterpret_cast<uint16_t*>(smem + off);

  // ---- routing prep (identical in every CTA); (moe-6 HXPRO) id loads issued before the barrier inits
  // (moe-3) all topk_ids loads in flight at once: int4 groups (token i4 >> 1, slots 4 * (i4 & 1) ..), kept in registers
  // for the toklist pass; the per-element loop below serialized one DRAM/L2 round trip per iteration in both passes
  const int n4 = M * 2;
  const bool idreg = n4 <= 2 * NTHR && (reinterpret_cast<uintptr_t>(p.ids) & 15) == 0;
  int4 idv[2];
  if (idreg) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i4 = tid + j * NTHR;
      idv[j] = i4 < n4 ? __ldg(reinterpret_cast<const int4*>(p.ids) + i4) : make_int4(-1, -1, -1, -1);
    }
  }
  if (tid == 0) {
    for (int i = 0; i < MAXHS; ++i) { mbar_init(&fullb[i], i < WG_NSH ? 2 : 1); mbar_init(&emptyb[i], NCW); }   // moe-7: 2 hot producers
    for (int i = 0; i < MAXHS; ++i) { mbar_init(&cfb[i], 1); mbar_init(&ceb[i], NCW + 1); mbar_init(&crf[i], NCW); }
    for (int i = 0; i < 4; ++i) mbar_init(&rbd[i], NCW);
    for (int i = 0; i < 2; ++i) { mbar_init(&redfull[i], NCW); mbar_init(&redempty[i], 1); }
    mbar_init(auxb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(auxb, 64 * 4);
    tma_load_1d_nohint(gss, p.gsall, 64 * 4, auxb);
  }
  for (int i = tid; i < NLOC * MW; i += NTHR) mask[i] = 0u;
  if (tid == 0) *qissued = 0;
  __syncthreads();
  if (idreg) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = (tid + j * NTHR) >> 1;
      const int ev[4] = {idv[j].x, idv[j].y, idv[j].z, idv[j].w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = ev[k] - p.local_start;
        if (ev[k] >= 0 && e >= 0 && e < NLOC) atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31));
      }
    }
  } else {
    for (int i = tid; i < M * 8; i += NTHR) {
      int e = p.ids[i] - p.local_start;
      if (e >= 0 && e < NLOC) { int t = i >> 3; atomicOr(&mask[e * MW + (t >> 5)], 1u << (t & 31)); }
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;                                // (moe-3) lane = expert: counts + exclusive word prefixes from the mask
    for (int w = 0; w < MW; ++w) { const int pc = __popc(mask[lane * MW + w]); wpre[lane * MW + w] = c; c += pc; }
    cnt[lane] = c;
    const int nc = (c >= 1 && c <= CMAX) ? 1 : 0;
    const int nh = (c > CMAX) ? (c + HMAX - 1) / HMAX : 0;
    // hot work estimate in cold-unit equivalents: 96 row-blocks x 16 stages x stage cost (wgmma N=32 / N=64 stage
    // relative to a 36 KB cold unit, measured on H100: ~0.8-1.0 / ~1.1-1.2; on H200 hot stages are relatively cheaper,
    // so this over-provisions hot CTAs there, which is harmless: they join the cold work when done)
    auto scost_of = [&](int ntk) { const int ntv = (ntk + 7) >> 3;   // moe-2's stage model with a floor (and scale)
                                   return HOT_SCALE * fmaxf(HOT_FLOOR, (432.f + 121.6f * (float)ntv) / 864.f); };
    // experts with > HMAX tokens: full 64-token VEs plus one remainder VE (instead of equal chunks), so a small
    // remainder runs at the narrow wgmma width instead of making every chunk run at width 64 (same weight passes)
    const int rem = nh ? c - (nh - 1) * HMAX : 0;
    float wh = nh ? ((float)(nh - 1) * scost_of(HMAX) + scost_of(rem)) * 96.f * 16.f : 0.f;
    const int nh_big = (c > HX_NSMALL) ? nh : 0;
    const int nh_sml = (c > CMAX && c <= HX_NSMALL) ? nh : 0;
    int a = c, bb = nc, d2 = nh, db = nh_big, ds = nh_sml;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int ua = __shfl_up_sync(0xffffffffu, a, o), ub = __shfl_up_sync(0xffffffffu, bb, o), uc = __shfl_up_sync(0xffffffffu, d2, o);
      const int udb = __shfl_up_sync(0xffffffffu, db, o), uds = __shfl_up_sync(0xffffffffu, ds, o);
      if (lane >= o) { a += ua; bb += ub; d2 += uc; db += udb; ds += uds; }
    }
    const int tot_big = __shfl_sync(0xffffffffu, db, 31);
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) wh += __shfl_xor_sync(0xffffffffu, wh, o);
    const int hpos = (c > HX_NSMALL) ? (db - nh_big) : (tot_big + ds - nh_sml);
    offs[lane] = a - c; hstart[lane] = hpos;
    if (nc) { VEnt v; v.e = lane; v.pstart = a - c; v.ntok = c; v.pad = 0; vtab[bb - 1] = v; }
    for (int g = 0; g < nh; ++g) {
      VEnt v; v.e = lane; v.pstart = a - c + g * HMAX; v.ntok = (g < nh - 1) ? HMAX : rem; v.pad = nh;
      htab[hpos + g] = v;
    }
    if (lane == 31) {
      offs[32] = a; hstart[32] = d2;
      misc[0] = bb; misc[1] = d2;     // V (cold virtual experts), NVh (hot virtual experts)
      int Hc = 0;
      if (d2 > 0) {
        const float wc = (float)bb * 768.f;
        Hc = (int)(G * wh / (wh + wc) + 0.5f);
        Hc = max(Hc, 1); if (bb > 0) Hc = min(Hc, G - 1); else Hc = G;
        if (bb > 0 && d2 <= HOT_GRAN_NV) {
          const float T = (wh + wc) / (float)G, rbc = wh / (float)(96 * d2);
          while (Hc < G - 1) {
            const int R = (64 * d2 + Hc - 1) / Hc + (32 * d2 + Hc - 1) / Hc;
            if ((float)R * rbc <= HOT_GRAN_F * T) break;
            ++Hc;
          }
        }
      }
      misc[2] = Hc;
    }
    __syncwarp();
  }
  __syncthreads();
  if (idreg) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = (tid + j * NTHR) >> 1, w = t >> 5;
      const int ev[4] = {idv[j].x, idv[j].y, idv[j].z, idv[j].w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = ev[k] - p.local_start;
        if (ev[k] >= 0 && e >= 0 && e < NLOC) {
          const int r = wpre[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
          toklist[offs[e] + r] = t;
        }
      }
    }
  } else {
    for (int i = tid; i < M * 8; i += NTHR) {
      int e = p.ids[i] - p.local_start;
      if (e >= 0 && e < NLOC) {
        int t = i >> 3, w = t >> 5;
        int r = wpre[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
        toklist[offs[e] + r] = t;
      }
    }
  }
  __syncthreads();
  const int V = misc[0], NVh = misc[1], HC = misc[2];
  const int N1 = V * U1;
  const bool hot_cta = b < HC;
  const int Gc = G - HC;                           // CTAs that start with cold work
  constexpr bool seq = false;                       // (moe-1) hx runs only for M > 56 > seq_max_m: the seq walk is dead code
  const int home = (V > 0 && !hot_cta && !seq) ? (int)((unsigned)((b - HC) * V) / (unsigned)Gc) : 0;
  // cold CTAs: the statically owned first unit needs no claim -> its TMA goes out right here, while this code is in the
  // instruction cache (the cold-phase code is fetched from memory the first time a warp reaches it after the L2 flush)
  constexpr int USZ = (CS == 1 || CS == 3) ? UNITG5 : ((CS == 2) ? UNITG6 : UNIT);
  if (!hot_cta && V > 0 && warp == NCW && lane == 0) {
    uint64_t* const fullb = cfb;   // (moe-5) cold barrier set
    const int ms = seq ? b : (b - HC) - (int)((unsigned)(home * Gc + V - 1) / (unsigned)V);
    const int u0 = home * U1 + ms;
    qunit[0] = u0; slot_unit[0] = u0;
    mbar_expect_tx(&fullb[0], USZ);
    tma_load_1d(ring, (CS ? p.w13c : p.w13) + ((size_t)vtab[home].e * U1 + ms) * USZ, USZ, &fullb[0], make_policy(1));
    __threadfence_block();
    *qissued = 1;
  }

  // ============================ hot-row gather (all CTAs, consumer warps) ============================
  // rows indexed by pair, columns permuted within each 64-k block (wgmma B order, see perm_col)
  if (HOT && NVh > 0 && warp < NCW) {
    // This CTA's rows (pairs p with p % G == b inside hot VEs; at most one per VE since a hot VE has <= 64 tokens),
    // gathered with all rows' 16-byte loads in flight at once (the per-row loop serialized ~1us DRAM latencies).
    int* grow = reinterpret_cast<int*>(red);          // cold partial buffer: idle until the cold phase
    int* gcnt = grow + 1020;
    if (tid == 0) *gcnt = 0;
    bar_sync(BAR_CONS, NCW * 32);
    for (int h = tid; h < NVh; h += NCW * 32) {
      const VEnt hv = htab[h];
      for (int r = (b + G - (hv.pstart % G)) % G; r < hv.ntok; r += G) grow[atomicAdd(gcnt, 1)] = hv.pstart + r;
    }
    bar_sync(BAR_CONS, NCW * 32);
    const int nr = *gcnt;
    constexpr int RB = 4;
    for (int base = 0; base < nr; base += RB) {
      uint4 v[RB][2];
      #pragma unroll
      for (int i = 0; i < RB; ++i) {
        if (base + i < nr) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)toklist[grow[base + i]] * H);
          v[i][0] = __ldg(src + tid); v[i][1] = __ldg(src + tid + NCW * 32);
        }
      }
      #pragma unroll
      for (int i = 0; i < RB; ++i) {
        if (base + i < nr) {
          uint32_t* dst = reinterpret_cast<uint32_t*>(p.xg + (size_t)grow[base + i] * H);
          #pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = tid + j * NCW * 32;               // uint4 index in the row (512 per row)
            const uint32_t w4[4] = {v[i][j].x, v[i][j].y, v[i][j].z, v[i][j].w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int idx = 4 * c + e, L = idx & 31;
              dst[(idx & ~31) + 8 * ((L >> 1) & 3) + 4 * (L & 1) + (L >> 3)] = w4[e];
            }
          }
        }
      }
    }
    bar_sync(BAR_CONS, NCW * 32);
    if (tid == 0) red_release_add(p.gctr, 1);
  }

  // ============================ HOT PHASE (hot CTAs only) ============================
  if (HOT && hot_cta) {
    volatile int* rbc = misc + 12;           // [4] row-block ids for the signal warp
    if (warp == NCW) {
      // ---------------- hot weight producer (moe-7 dual producer: claims + weight TMAs) ----------------
      if (lane == 0) {
        const uint64_t polW = make_policy(1);
        int it = 0, nq = 0, nxt1 = -1;
        for (int ph = 0; ph < 2; ++ph) {
          const int BPV = ph ? 32 : 64;
          const int NB = NVh * BPV;
          int nxt = (ph == 1 && nxt1 >= 0) ? nxt1 : atomicAdd(&p.hq[ph], 1);
          while (nxt < NB) {
            const int blk = nxt;
            const int h0 = blk / BPV, e0 = htab[h0].e, g0 = hstart[e0], ng = htab[h0].pad;   // (moe-1) siblings
            const int li = blk - g0 * BPV, rb = li / ng, h = g0 + (li - rb * ng);                 // interleaved
            const VEnt hv = htab[h];
            const bool big = hv.ntok > HX_NSMALL;
            // row-block queue entry for the act producer (entry nq & 3; the act producer is never > 1 row-block behind)
            slot_unit[8 + 2 * (nq & 3)] = (ph << 30) | ((big ? 1 : 0) << 29) | h;
            slot_unit[9 + 2 * (nq & 3)] = hv.pstart;
            mbar_arrive(&fullb[WG_NSH + (nq & 3)]);
            ++nq;
            for (int c = 0; c < 16; ++c, ++it) {
              const int s = it % WG_NSH; const uint32_t par = (it / WG_NSH) & 1;
              mbar_wait(&emptyb[WG_NSH + s], par ^ 1);      // moe-3: weight area of slot s free
              slot_unit[s] = (ph << 30) | (h << 18) | (rb << 4) | c;
              uint8_t* sb = ring + (size_t)s * WG_HSLOT;
              constexpr bool skipw = false;
              mbar_expect_tx(&fullb[s], skipw ? 0 : HW_BYTES);
              // 8 units' 256-k slices (8 x 2304 B) in one 3D box
              if (!skipw) tma_load_3d_hint(sb, ph ? &tm_w2 : &tm_w13, 0, 9 * c, (ph ? hv.e * U2 : hv.e * U1) + rb * 8, &fullb[s], polW);
              if (c == 13) {
                nxt = atomicAdd(&p.hq[ph], 1);
                if (nxt >= NB && ph == 0) nxt1 = atomicAdd(&p.hq[1], 1);
              }
            }
          }
        }
        slot_unit[8 + 2 * (nq & 3)] = -1;                 // end marker for the act producer
        mbar_arrive(&fullb[WG_NSH + (nq & 3)]);
        const int s = it % WG_NSH; const uint32_t par = (it / WG_NSH) & 1;
        mbar_wait(&emptyb[s], par ^ 1);
        slot_unit[s] = -2;
        mbar_arrive(&fullb[s]);
      }
      __syncwarp();
      // (moe-4) pre-claim this CTA's first cold unit while the consumers finish the last hot row-blocks: one scan of
      // both phases' claim counters + one claim atomic now, instead of 3 loaded round trips after the switch
      if (V > 0) {
        auto first_b = [&](int v) { return (int)((unsigned)(v * Gc + V - 1) / (unsigned)V); };   // (moe-4) 32-bit: v*Gc <= 32*132
        auto nstat = [&](int v) { return seq ? (v == 0 ? G : 0) : first_b(v + 1) - first_b(v); };
        int r0 = 0, r1 = 0, ns = 0;
        if (lane < V) { r0 = ld_relaxed(&p.claims[lane]); r1 = ld_relaxed(&p.claims[MAXV + lane]); ns = nstat(lane); }
        int rem = (lane < V) ? max(0, U1 - (ns + r0)) : 0;
        int pc = 0;
        int tot = rem;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (tot == 0) {
          pc = 1; rem = (lane < V) ? max(0, U2 - (ns + r1)) : 0; tot = rem;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        }
        int best = -1;
        if (tot > 0) {
          int incl = rem;
          #pragma unroll
          for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
          const int pt = (int)(((unsigned)b * 2654435761u) % (unsigned)tot);
          const unsigned m = __ballot_sync(0xffffffffu, rem > 0 && pt < incl && pt >= incl - rem);
          best = __ffs(m) - 1;
        }
        if (lane == 0) {
          int r = 0;
          if (best >= 0) r = nstat(best) + atomicAdd(&p.claims[pc * MAXV + best], 1);
          misc[4] = (best >= 0) ? pc : -1; misc[5] = best; misc[6] = r;
        }
        __syncwarp();
      }
    } else if (warp == NCW + 1) {
      // ---------------- signal warp: publishes GEMM1 row-block done counters off the consumers' critical path ----------------
      if (lane == 0) {
        for (int k = 0;; ++k) {
          mbar_wait(&rbd[k & 3], (k >> 2) & 1);
          const int ci = rbc[k & 3];
          if (ci < 0) break;
          if (ci < 4096) red_release_add(&p.hdone[ci], 8);
        }
      }
      __syncwarp();
    } else if (warp == NCW + 2) {
      // ---------------- hot act producer (moe-7): act TMAs + GEMM2 hdone spin ----------------
      if (lane == 0) {
        const uint64_t polA = policy_last();
        constexpr bool skipa = false;
        while (ld_acquire(p.gctr) < G) { }
        fence_proxy_async();
        int it = 0;
        for (int nq = 0;; ++nq) {
          mbar_wait(&fullb[WG_NSH + (nq & 3)], (nq >> 2) & 1);
          const int e0 = slot_unit[8 + 2 * (nq & 3)], pst = slot_unit[9 + 2 * (nq & 3)];
          if (e0 < 0) break;
          const int ph = (e0 >> 30) & 1, h = e0 & 0xFFFF;
          const bool big = ((e0 >> 29) & 1) != 0;
          if (ph == 1) { while (ld_acquire(&p.hdone[h]) < U1) { } fence_proxy_async(); }
          const CUtensorMap* tm = ph ? (big ? &tm_act64 : &tm_act) : (big ? &tm_xg64 : &tm_xg);
          const uint32_t abytes = big ? 32768 : HX_NSMALL * 512;
          for (int c = 0; c < 16; ++c, ++it) {
            const int s = it % WG_NSH; const uint32_t par = (it / WG_NSH) & 1;
            uint8_t* sb = ring + (size_t)s * WG_HSLOT;
            mbar_wait(&emptyb[s], par ^ 1);               // activation area free (wgmmas retired)
            mbar_expect_tx(&fullb[s], skipa ? 0 : abytes);
            // one 3D box of 32 or 64 rows landing as [4 k-blocks][rows][128 B] (128B swizzle) = wgmma's K-major SW128 B layout
            if (!skipa) tma_load_3d_hint(sb + HW_BYTES, tm, 0, pst, 4 * c, &fullb[s], polA);
          }
        }
        const int s = it % WG_NSH; const uint32_t par = (it / WG_NSH) & 1;
        mbar_wait(&emptyb[s], par ^ 1);
        mbar_arrive(&fullb[s]);
      }
      __syncwarp();
    } else if (warp < NCW) {
      // ---------------- hot consumers ----------------
      mbar_wait(auxb, 0);
      const int g = lane >> 2, t4 = lane & 3;
      const uint64_t polL = policy_last();
      int it = 0, nrb = 0;
      while (true) {
        mbar_wait(&fullb[0], (it >> 2) & 1);
        const int item = slot_unit[0];
        if (item == -2) {                         // tell the signal warp there is nothing more to publish
          __syncwarp();
          if (lane == 0) { if (warp == 0) rbc[nrb & 3] = -1; mbar_arrive(&rbd[nrb & 3]); }
          break;
        }
        const int ph = (item >> 30) & 1, h = (item >> 18) & 0xFFF, rb = (item >> 4) & 0x3FFF;
        const VEnt hv = htab[h];
        const int Mv = hv.ntok, po = hv.pstart, NT = (Mv + 7) >> 3;
        const int u = rb * 8 + warp;
        const float gs = gss[ph * 32 + hv.e];
        float w0 = 0.f, w1 = 0.f;
        if (ph == 1) { w0 = __ldg(p.normw + 16 * u + g); w1 = __ldg(p.normw + 16 * u + g + 8); }   // (moe-3) x gs at the epilogue
        float d[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) d[i] = 0.f;
        if (Mv <= HX_NSMALL) { pin_f32<HX_NSMALL / 2>(d); hot_rowblock<HX_NSMALL>(ring, fullb, emptyb, it, warp, lane, d); hot_epi<HX_NSMALL>(p, d, ph, u, g, t4, Mv, po, gs, w0 * gs, w1 * gs, polL); }
        else { pin_f32<32>(d); hot_rowblock<64>(ring, fullb, emptyb, it, warp, lane, d); hot_epi<64>(p, d, ph, u, g, t4, Mv, po, gs, w0 * gs, w1 * gs, polL); }
        it += 16;
        if (ph == 1) continue;                    // GEMM2 row-blocks publish nothing (no notification, no release wait)
        __syncwarp();
        if (lane == 0) {                          // the signal warp publishes the done counter (GPU-scope release)
          if (warp == 0) rbc[nrb & 3] = h;
          mbar_arrive(&rbd[nrb & 3]);
        }
        ++nrb;
      }
    }
    // switch this CTA to cold mode: all hot stages consumed and all TMAs landed (the ring smem is reused; the cold
    // barrier set was initialized at entry -> no re-init here, moe-5)
    __syncthreads();
  }

  // ============================ COLD PHASE ============================
  fullb = cfb; emptyb = ceb;   // (moe-5) cold barrier set from here on
  if (warp == NCW) {
    // ================= producer warp: claims (2-deep prefetch) + TMA =================
    const uint64_t pol = make_policy(1);
    auto first_b = [&](int v) { return (int)((unsigned)(v * Gc + V - 1) / (unsigned)V); };   // (moe-4) 32-bit: v*Gc <= 32*132
    auto nstat = [&](int v) { return seq ? (v == 0 ? G : 0) : first_b(v + 1) - first_b(v); };   // statically owned first units
    const int my_static = seq ? b : (b - HC) - first_b(home);
    int cphase = 0, cv = home, nst = 0, pend0 = 0, pend1 = 0, npend = 0; bool ended = false;
    int issued_claims = 0;
    int cstep = (hot_cta ? 1 : 2);               // cold units per claim atomic (the second served from 'spare')
    auto issue_claim = [&]() { int r = 0; if (lane == 0) r = nst + atomicAdd(&p.claims[cphase * MAXV + cv], cstep); return r; };
    int spare = -1;
    if (V > 0) {
      nst = nstat(home);
      if (hot_cta) {                                // (moe-4) start from the unit pre-claimed before the switch
        const int pc0 = misc[4];
        if (pc0 >= 0) { cphase = pc0; cv = misc[5]; nst = nstat(cv); pend0 = misc[6]; npend = 1; }
        else { pend0 = U1; npend = 1; }             // nothing left at pre-claim time: force a scan
      }
      else {                                        // first claim: result consumed only after BAR_START
        if (lane == 0) asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(pend1) : "l"(&p.claims[cphase * MAXV + cv]), "r"(cstep) : "memory");
        pend0 = my_static; npend = 2;
      }
    }
    auto next_claim = [&]() -> int {
      if (spare >= 0) { const int r = spare; spare = -1; return r; }
      while (true) {
        const int limit = cphase ? U2 : U1;
        if (npend == 0) { pend0 = issue_claim(); npend = 1; }
        const int rb = __shfl_sync(0xffffffffu, pend0, 0);
        pend0 = pend1; --npend;
        if (rb < limit) {
          const bool was_c2 = (cstep == 2);
          if (cphase == 1 && npend == 0 && rb >= U2 - 16 * max(1, nst)) cstep = 1;
          if (npend < 1) { pend0 = issue_claim(); npend = 1; }   // moe-7: claim prefetch depth 1
          ++issued_claims;
          if (was_c2 && rb + 1 < limit && rb >= nst) spare = cphase ? N1 + cv * U2 + rb + 1 : cv * U1 + rb + 1;
          return cphase ? N1 + cv * U2 + rb : cv * U1 + rb;
        }
        npend = 0;   // this expert is exhausted (any prefetched claim is beyond its end too)
        int best = -1, bestrem = 0;
        if (V <= 32) {
          // moe-3: work-proportional pick (CTA-hashed point in the prefix sum of remaining units): CTAs that start
          // stealing at the same time (hot CTAs entering the cold phase) spread over the experts instead of all draining
          // the largest one and switching (B reload + p1done poll) again and again
          int rem = 0;
          if (lane < V) rem = max(0, limit - (nstat(lane) + ld_relaxed(&p.claims[cphase * MAXV + lane])));
          int incl = rem;
          #pragma unroll
          for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
          const int tot = __shfl_sync(0xffffffffu, incl, 31);
          if (tot > 0) {
            const int pt = (int)(((unsigned)b * 2654435761u + (unsigned)issued_claims * 40503u) % (unsigned)tot);
            const unsigned m = __ballot_sync(0xffffffffu, rem > 0 && pt < incl && pt >= incl - rem);
            best = __ffs(m) - 1; bestrem = __shfl_sync(0xffffffffu, rem, best);
          }
        } else {
        for (int base = 0; base < V; base += 32) {
          const int vv = base + lane;
          int rem = 0;
          if (vv < V) rem = limit - (nstat(vv) + ld_relaxed(&p.claims[cphase * MAXV + vv]));
          int mx = rem;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const unsigned m = __ballot_sync(0xffffffffu, rem == mx && mx > 0);
          if (mx > bestrem && m) { bestrem = mx; best = base + __ffs(m) - 1; }
        }
        }
        if (bestrem <= 0) {
          if (cphase == 0) {
            cphase = 1; cv = home; nst = nstat(home);
            if (hot_cta) { pend0 = U2; npend = 1; }
            else { pend0 = (lane == 0) ? my_static : 0; pend1 = issue_claim(); npend = 2; }
            continue;
          }
          return -1;
        }
        cv = best; nst = nstat(cv);
        if (cphase == 1) cstep = 1;
        pend0 = issue_claim(); npend = 1;                       // moe-7: one claim per steal
      }
    };
    int issued = 0;
    if (!hot_cta && V > 0) { pend0 = pend1; npend = 1; issued = 1; __syncwarp(); }   // static unit issued after routing
    // BAR_START removed: Cold CTAs already issued hot-row gather loads
    if (!hot_cta && V > 0 && lane == 0) pend0 += nst;   // the deferred first claim
    int pslot = issued; uint32_t pph = 1u;     // (moe-2) slot / wait parity by recurrence (issued starts at 0 or 1 < NS)
    while (!ended) {
      const int slot = pslot;
      // (moe-2 preclaim) claim + TMA source first (registers only), then wait for the slot
      const int u = (V == 0) ? -1 : next_claim();
      const uint8_t* src = nullptr;
      if (lane == 0 && u >= 0) {
        const int pass = u >= N1;
        const int uu = pass ? u - N1 : u;
        const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
        src = pass ? (CS ? p.w2c : p.w2) + ((size_t)vtab[v].e * U2 + rb) * USZ : (CS ? p.w13c : p.w13) + ((size_t)vtab[v].e * U1 + rb) * USZ;
      }
      if (issued >= NS) mbar_wait(&emptyb[slot], pph);
      if (lane == 0) {
        qunit[issued % QN] = u;
        slot_unit[slot] = u;
        if (u >= 0) {
          mbar_expect_tx(&fullb[slot], USZ);
          tma_load_1d(ring + (size_t)slot * USZ, src, USZ, &fullb[slot], pol);
        } else {
          mbar_arrive(&fullb[slot]);
          qunit[(issued + 1) % QN] = -1;      // second end marker for the other epilogue warp
        }
        __threadfence_block();
        *qissued = issued + 1 + (u < 0 ? 1 : 0);
      }
      if (u < 0) ended = true;
      ++issued;
      if (++pslot == NS) { pslot = 0; pph ^= 1u; }
      __syncwarp();
    }
    __syncwarp();
  } else if (warp > NCW) {
    // ================= epilogue warps: unit k handled by warp NCW+1+(k&1) =================
    const int ew = warp - NCW - 1;          // 0 or 1
    int eslot = ew; uint32_t eph = 0;       // (moe-3 SLOTRED) slot of unit k = k % NS, use parity (k / NS) & 1
    mbar_wait(auxb, 0);
    const int g = lane >> 2, q = lane & 3;
    const uint64_t polL = policy_last();
    int pend_v = -1, pend_n = 0;
    for (int k = ew; ; k += 2) {
      while (*qissued <= k) { }
      const int u = qunit[k % QN];
      if (u < 0) break;
      const int pass = u >= N1;
      const int uu = pass ? u - N1 : u;
      const int v = pass ? uu / U2 : uu / U1, rb = pass ? uu % U2 : uu % U1;
      const VEnt ve = vtab[v];
      const float gs = gss[pass * 32 + ve.e];
      float w0 = 0.f, w1 = 0.f;
      if (pass) { w0 = __ldg(p.normw + rb * 16 + g); w1 = __ldg(p.normw + rb * 16 + g + 8); }
      mbar_wait(&crf[eslot], eph);                   // all consumers stored their partials of this unit
      const float* rbuf = reinterpret_cast<const float*>(ring + (size_t)NS * UNIT + (size_t)eslot * (NCW * 512));
      float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int w = 0; w < NCW; ++w) {
        const float4 t4 = *reinterpret_cast<const float4*>(rbuf + w * 128 + lane * 4);
        s4.x += t4.x; s4.y += t4.y; s4.z += t4.z; s4.w += t4.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&emptyb[eslot]);   // last arrival: weights consumed and partials read
      eslot += 2; if (eslot >= NS) { eslot -= NS; eph ^= 1; }
      const int n0 = 2 * q, n1 = n0 + 1;
      if (!pass) {
        const int col = rb * 8 + g;
        (void)polL;
        if (n0 < ve.ntok) p.act[(size_t)(ve.pstart + n0) * I + col] = __float2bfloat16(silu(s4.x * gs) * (s4.z * gs));
        if (n1 < ve.ntok) p.act[(size_t)(ve.pstart + n1) * I + col] = __float2bfloat16(silu(s4.y * gs) * (s4.w * gs));
        if (rb == 0 && g == 0) {
          if (n0 < ve.ntok) p.ss[(ve.pstart + n0) * 32] = 0.f;
          if (n1 < ve.ntok) p.ss[(ve.pstart + n1) * 32] = 0.f;
        }
      } else {
        const int c0 = rb * 16 + g, c1 = c0 + 8;
        w0 *= gs; w1 *= gs;
        const float y00 = s4.x * w0, y01 = s4.y * w0, y10 = s4.z * w1, y11 = s4.w * w1;
        if (n0 < ve.ntok) { p.yhat[(size_t)(ve.pstart + n0) * H + c0] = y00; p.yhat[(size_t)(ve.pstart + n0) * H + c1] = y10; }
        if (n1 < ve.ntok) { p.yhat[(size_t)(ve.pstart + n1) * H + c0] = y01; p.yhat[(size_t)(ve.pstart + n1) * H + c1] = y11; }
        float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xffffffffu, q0, o); q1 += __shfl_xor_sync(0xffffffffu, q1, o); }
        if (g == 0) {
          if (n0 < ve.ntok) atomicAdd(&p.ss[(ve.pstart + n0) * 32], q0);
          if (n1 < ve.ntok) atomicAdd(&p.ss[(ve.pstart + n1) * 32], q1);
        }
      }
      if (!pass) {
        pend_v = v; ++pend_n;
        // flush when this warp's next unit (k+2) is not GEMM1 of the same expert
        while (*qissued <= k + 2) { }
        const int un = qunit[(k + 2) % QN];
        const bool same = (un >= 0) && (un < N1) && (un / U1 == v);
        if (!same) {
          __syncwarp();
          if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(&p.p1done[pend_v]), "r"(pend_n) : "memory");   // (moe-2)
          pend_n = 0;
        }
      }
    }
    __syncwarp();
  } else {
    // ================= consumers =================
    const int cw = warp, g = lane >> 2, q = lane & 3;
    int slot = 0; uint32_t ph = 0; int buf = 0;
    uint32_t B[8][8];
    int cur = -1;
    auto loadB = [&](int pass, const VEnt& ve) {
      const int n = g;
      const bool valid = n < ve.ntok;
      const __nv_bfloat16* rowp = nullptr;
      if (valid) rowp = pass ? (p.act + (size_t)(ve.pstart + n) * I) : (p.x + (size_t)toklist[ve.pstart + n] * H);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const int k0 = cw * 512 + jj * 64 + q * 16;
        uint4 L0 = make_uint4(0, 0, 0, 0), L1 = make_uint4(0, 0, 0, 0);
        if (valid) {
          if (pass) { L0 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldcg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
          else { L0 = __ldg(reinterpret_cast<const uint4*>(rowp + k0)); L1 = __ldg(reinterpret_cast<const uint4*>(rowp + k0 + 8)); }
        }
        B[jj][0] = L0.x; B[jj][1] = L0.y; B[jj][2] = L0.z; B[jj][3] = L0.w;
        B[jj][4] = L1.x; B[jj][5] = L1.y; B[jj][6] = L1.z; B[jj][7] = L1.w;
      }
    };
    if (V > 0 && !hot_cta) { loadB(0, vtab[home]); cur = home * 2; }
    else if (V > 0 && HOT && hot_cta && misc[4] >= 0) {
      const int pass0 = misc[4], v0 = misc[5], r0 = misc[6];
      if (r0 < (pass0 ? U2 : U1)) {
        if (pass0) { while (ld_acquire(&p.p1done[v0]) < U1) { } }
        loadB(pass0, vtab[v0]);
        cur = v0 * 2 + pass0;
      }
    }
    // BAR_START removed
    int ucount = 0;
    while (true) {
      mbar_wait(&fullb[slot], ph);
      // moe-3: slot-only loads first (scales + first code chunk), overlapping the slot_unit / key logic
      const uint8_t* st0 = ring + (size_t)slot * USZ;
      const uint4 a_pre = *reinterpret_cast<const uint4*>(st0 + (cw * 8) * (CS ? 512 : CHUNK) + lane * 16);
      uint32_t sv_pre = 0;
      if constexpr (!CS) sv_pre = *reinterpret_cast<const uint16_t*>(st0 + (cw * 8) * CHUNK + 512 + lane * 2);
      const int u = slot_unit[slot];
      if (u < 0) break;
      const int pass = u >= N1;
      const int uu = pass ? u - N1 : u;
      const int v = pass ? uu / U2 : uu / U1;
      const VEnt ve = vtab[v];
      const int key = v * 2 + pass;
      if (key != cur) {
        bool same = false;
        if (!pass && cur >= 0 && (cur & 1) == 0) {
          const VEnt vo = vtab[cur >> 1];
          same = vo.ntok == ve.ntok && __all_sync(0xffffffffu, lane >= ve.ntok || toklist[vo.pstart + lane] == toklist[ve.pstart + lane]);
        }
        cur = key;
        if (pass) { while (ld_acquire(&p.p1done[v]) < U1) { } }
        if (!same) loadB(pass, ve);
      }
      float acc4[4][4];
      #pragma unroll
      for (int s = 0; s < 4; ++s) { acc4[s][0] = acc4[s][1] = acc4[s][2] = acc4[s][3] = 0.f; }
      const uint8_t* st = st0;
      uint4 sc_cs = make_uint4(0, 0, 0, 0);
      uint2 lo_cs = make_uint2(0, 0);
      uint32_t hp_cs = 0u, bias2_cs = 0x70007000u;
      if constexpr (CS == 1 || CS == 3) {
        lo_cs = *reinterpret_cast<const uint2*>(st + 32768 + (cw * 32 + lane) * 8);
        hp_cs = __byte_perm((uint32_t)*reinterpret_cast<const uint16_t*>(st + 34816 + (cw * 32 + lane) * 2), 0u, 0x4140u);
        if constexpr (CS == 3) {
        uint32_t s_b = smem_u32(st + 35328);
        asm("" : "+r"(s_b));
        asm("ld.shared.u32 %0, [%1];" : "=r"(bias2_cs) : "r"(s_b + ((cw * 32 + lane) >> 3) * 4));
      } else {
        bias2_cs = *reinterpret_cast<const uint32_t*>(st + 35328);
      }
      }
      else if constexpr (CS == 2) sc_cs = csg_full(st, cw, lane, p.csb4);
      #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        uint4 a;
        uint32_t S2;
        if constexpr (CS == 1 || CS == 3) {
          a = jj == 0 ? a_pre : *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
          S2 = cs5_s2(lo_cs, hp_cs, bias2_cs, jj);
        } else if constexpr (CS == 2) {
          a = jj == 0 ? a_pre : *reinterpret_cast<const uint4*>(st + (cw * 8 + jj) * 512 + lane * 16);
          const uint32_t scw = jj < 2 ? sc_cs.x : (jj < 4 ? sc_cs.y : (jj < 6 ? sc_cs.z : sc_cs.w));
          S2 = scale_pair2(scw, (jj & 1) * 2);
        } else {
          const uint8_t* ch = st + (cw * 8 + jj) * CHUNK;
          a = jj == 0 ? a_pre : *reinterpret_cast<const uint4*>(ch + lane * 16);
          const uint32_t sv = jj == 0 ? sv_pre : (uint32_t)*reinterpret_cast<const uint16_t*>(ch + 512 + lane * 2);
          S2 = scale_pair_u16(sv);
        }
        const uint32_t ws[4] = {a.x, a.y, a.z, a.w};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a0, a1, a2, a3;
          dequant2(ws[s], S2, a0, a1, a2, a3);
          mma_bf16(acc4[s], a0, a1, a2, a3, B[jj][2 * s], B[jj][2 * s + 1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&emptyb[slot]);
      const float4 out4 = make_float4((acc4[0][0] + acc4[1][0]) + (acc4[2][0] + acc4[3][0]), (acc4[0][1] + acc4[1][1]) + (acc4[2][1] + acc4[3][1]),
                                      (acc4[0][2] + acc4[1][2]) + (acc4[2][2] + acc4[3][2]), (acc4[0][3] + acc4[1][3]) + (acc4[2][3] + acc4[3][3]));
      // (moe-3 SLOTRED) no wait: this slot's previous partials were read before the slot was refilled
      *reinterpret_cast<float4*>(ring + (size_t)NS * UNIT + (size_t)slot * (NCW * 512) + cw * 512 + lane * 16) = out4;
      __syncwarp();
      if (lane == 0) mbar_arrive(&crf[slot]);
      if (++slot == NS) { slot = 0; ph ^= 1; }
      ++ucount;
    }
    __syncwarp();
  }

  // ---- completion: grid barrier (monotonic counter: never reset) then distributed combine.
  // moe-7 (wide combine): warp-item = (token, 1024-column quarter); lane l covers columns qb*1024 + (i*32 + l)*4..+3
  const int witems = M * 4;
  const int gwarp = b * (NTHR / 32) + warp;
  int pps[8]; float gws[8];
  auto prep = [&](int wi) {
    const int t = wi >> 2;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = p.ids[t * 8 + k] - p.local_start;
      pps[k] = -1; gws[k] = 0.f;
      if (e >= 0 && e < NLOC) {
        const int w = t >> 5;
        pps[k] = offs[e] + wpre[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
        gws[k] = p.tw[t * 8 + k];
      }
    }
  };
  // moe-4 (warm combine): the producer warp runs one dry item early (stores off, no barrier)
  for (int pass = (warp == NCW) ? 0 : 1; pass < 2; ++pass) {
  const bool live = pass == 1;
  if (gwarp < witems) prep(gwarp);
  if (live) {
  __syncthreads();
  if (tid == 0) {
    unsigned arrived;                    // (moe-2) release atomic; the ld.acquire spin is the acquire (no trailing fence)
    asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(&p.bar[0]) : "memory");
    const unsigned target = (arrived / (unsigned)G + 1u) * (unsigned)G;
    while ((unsigned)ld_acquire(&p.bar[0]) - target > 0x7fffffffu) { }   // until counter >= target (wrap-safe)
  }
  __syncthreads();
  if (b == G - 1) {
    for (int i = tid; i < V; i += NTHR) { p.p1done[i] = 0; p.claims[i] = 0; p.claims[MAXV + i] = 0; }
    for (int i = tid; i < NVh; i += NTHR) p.hdone[i] = 0;
    if (tid == 0) { p.hq[0] = 0; p.hq[1] = 0; *p.gctr = 0; }
  }
  }

  // ---- combine: out[t] = sum_k g_k * rsqrt(mean(yhat^2)+eps) * yhat
  for (int wi = gwarp; wi < witems; wi += G * (NTHR / 32)) {
    if (wi != gwarp) prep(wi);
    const int t = wi >> 2, qb = wi & 3;
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (pps[k] >= 0) {
        const float sk = __ldcg(p.ss + (size_t)pps[k] * 32);
        const float4* yrow = reinterpret_cast<const float4*>(p.yhat + (size_t)pps[k] * H + qb * 1024) + lane;
        float4 y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __ldcg(yrow + i * 32);
        const float gw = gws[k] * rsqrtf(sk * (1.f / H) + 1e-8f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i][0] += gw * y[i].x; acc[i][1] += gw * y[i].y; acc[i][2] += gw * y[i].z; acc[i][3] += gw * y[i].w; }
      }
    }
    if (!live) break;                       // dry pass: one item, no store
    uint2* orow = reinterpret_cast<uint2*>(p.out + (size_t)t * H + qb * 1024) + lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[i][0], acc[i][1]), h1 = __floats2bfloat162_rn(acc[i][2], acc[i][3]);
      uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
      orow[i * 32] = o;
    }
  }
  }
}

size_t smem_bytes(int M, int ns) {
  int MW = (M + 31) / 32;
  size_t s = ring_bytes(ns) + NCW * 128 * 4 + 64 * 4 + MAXHS * 40 + 8 + 4 * 8 + 32 + 16 * 4 + QN * 4 + 16 + 16 * 4
           + NLOC * MW * 8 + 3 * 64 * 4 + 33 * 16 + (M / 8 + 33) * 16 + (size_t)8 * M * 2;
  return s + 128;
}

typedef CUresult (*PFN_encodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                     const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                     CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PFN_encodeTiled get_encode() {
  static PFN_encodeTiled fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q);
    fn = (PFN_encodeTiled)ptr;
  }
  return fn;
}
// weights: uint64 view {32 (256 B), 144 rows of 256 B per unit, units}; box {32, 9, 8} = 8 units x one 256-k slice (2304 B)
static CUtensorMap make_wmap(void* base, int units) {
  CUtensorMap tm;
  cuuint64_t dims[3] = {32, 144, (cuuint64_t)units};
  cuuint64_t strides[2] = {256, (cuuint64_t)UNIT};
  cuuint32_t box[3] = {32, 9, 8};
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (weights) failed ", (int)r);
  return tm;
}
// activations: 3D view of [rows x 4096] bf16 = (64 cols, rows [8192 B], 64 k-blocks [128 B]); box (64, 32, 4) lands in
// smem as [4 k-blocks][32 rows][128 B] with the 128B swizzle (granule ^= row & 7)
static CUtensorMap make_amap(void* base, int rows, int boxrows) {
  CUtensorMap tm;
  cuuint64_t dims[3] = {64, (cuuint64_t)rows, 64};
  cuuint64_t strides[2] = {4096 * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)boxrows, 4};
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (acts) failed ", (int)r);
  return tm;
}

}  // namespace moe4

void moe_launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor gsall, torch::Tensor normw, torch::Tensor act, torch::Tensor yhat,
                torch::Tensor ss, torch::Tensor out, torch::Tensor xg, torch::Tensor counters,
                int64_t local_start, int64_t grid, int64_t nstages, int64_t evict_first, int64_t seq_max_m,
                torch::Tensor w13c, torch::Tensor w2c, int64_t cs, int64_t csbase) {
  using namespace moe4;
  static CUtensorMap tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64;
  static void* c_w13 = nullptr; static void* c_w2 = nullptr; static void* c_xg = nullptr; static void* c_act = nullptr;
  if (c_w13 != w13.data_ptr() || c_w2 != w2.data_ptr() || c_xg != xg.data_ptr() || c_act != act.data_ptr()) {
    tm_w13 = make_wmap(w13.data_ptr(), (int)(w13.size(0) * w13.size(1)));
    tm_w2 = make_wmap(w2.data_ptr(), (int)(w2.size(0) * w2.size(1)));
    tm_xg = make_amap(xg.data_ptr(), (int)xg.size(0), HX_NSMALL);
    tm_act = make_amap(act.data_ptr(), (int)act.size(0), HX_NSMALL);
    tm_xg64 = make_amap(xg.data_ptr(), (int)xg.size(0), 64);
    tm_act64 = make_amap(act.data_ptr(), (int)act.size(0), 64);
    c_w13 = w13.data_ptr(); c_w2 = w2.data_ptr(); c_xg = xg.data_ptr(); c_act = act.data_ptr();
  }
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>(); p.gsall = gsall.data_ptr<float>();
  p.normw = normw.data_ptr<float>();
  p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.yhat = yhat.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()); p.xg = reinterpret_cast<__nv_bfloat16*>(xg.data_ptr());
  int* cn = counters.data_ptr<int>();
  p.p1done = cn; p.claims = cn + 2048; p.hdone = cn + 4096; p.hq = cn + 6144; p.gctr = cn + 6152; p.bar = cn + 6160;
  p.M = (int)x.size(0); p.local_start = (int)local_start; p.evict_first = (int)evict_first; p.seq_max_m = (int)seq_max_m;
  int ns = (int)nstages;
  while (ns > 2 && smem_bytes(p.M, ns) > 227 * 1024) --ns;
  p.nstages = ns;
  size_t smem = smem_bytes(p.M, ns);
  auto stream = at::cuda::getCurrentCUDAStream();
  p.w13c = cs ? w13c.data_ptr<uint8_t>() : nullptr; p.w2c = cs ? w2c.data_ptr<uint8_t>() : nullptr;
  p.csb4 = (uint32_t)(csbase & 0xFF) * 0x01010101u;
  if (p.M > CMAX) {
    if (cs == 1) {
      cudaFuncSetAttribute(moe_kernel<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<true, 1><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else if (cs == 3) {
      cudaFuncSetAttribute(moe_kernel<true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<true, 3><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else if (cs == 2) {
      cudaFuncSetAttribute(moe_kernel<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<true, 2><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else {
      cudaFuncSetAttribute(moe_kernel<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<true, 0><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    }
  } else {   // M <= 8: no expert can have more than 8 tokens -> no hot path in the code at all
    if (cs == 1) {
      cudaFuncSetAttribute(moe_kernel<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<false, 1><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else if (cs == 3) {
      cudaFuncSetAttribute(moe_kernel<false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<false, 3><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else if (cs == 2) {
      cudaFuncSetAttribute(moe_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<false, 2><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    } else {
      cudaFuncSetAttribute(moe_kernel<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      moe_kernel<false, 0><<<(int)grid, NTHR, smem, stream>>>(p, tm_w13, tm_w2, tm_xg, tm_act, tm_xg64, tm_act64);
    }
  }
}
"""

HX_CPP_SRC = r"""
#include <torch/extension.h>
void moe_launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor gsall, torch::Tensor normw, torch::Tensor act, torch::Tensor yhat,
                torch::Tensor ss, torch::Tensor out, torch::Tensor xg, torch::Tensor counters,
                int64_t local_start, int64_t grid, int64_t nstages, int64_t evict_first, int64_t seq_max_m,
                torch::Tensor w13c, torch::Tensor w2c, int64_t cs, int64_t csbase);
"""

_HX_EXT = None
_FLAGS = []
HX_MAX_M = 512          # tokens per launch (larger batches are processed in chunks)


def _hx_ext():
    global _HX_EXT
    if _HX_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _HX_EXT = load_inline(
            name="moe5_mxr_hx",
            cpp_sources=HX_CPP_SRC,
            cuda_sources=HX_CUDA_SRC,
            functions=["moe_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"],
            verbose=False,
        )
    return _HX_EXT








# Bit positions (m, e0, e1, sign) of the lo/hi code of each of the 4 output slots in a 32-bit word.
_HX_POS = [
    ((6, 7, 8, 15), (22, 23, 24, 31)),     # slot 0: w & M
    ((0, 1, 2, 9), (16, 17, 18, 25)),      # slot 1: (w << 6) & M
    ((12, 13, 14, 21), (28, 29, 30, 5)),   # slot 2: rotl(w, 26) & M
    ((10, 3, 4, 11), (26, 19, 20, 27)),    # slot 3: (rotl(w,4) & M') | (rotl(w,28) & bit6)
]


def _hx_encode_scales(sf):
    """e4m3 (any sign) -> (byte code c with bf16(0x7000 | c<<4) == |sf| * 2^106, neg mask, zero mask)."""
    a = sf.float()
    neg = a < 0
    a = a.abs()
    zero = a == 0
    safe = torch.where(zero, torch.ones_like(a), a)
    e = torch.floor(torch.log2(safe))
    m = safe / torch.exp2(e) - 1.0
    m3 = torch.round(m * 8.0)
    c = (e + 9.0) * 8.0 + m3
    c = torch.where(zero, torch.zeros_like(c), c)
    assert bool(((c >= 0) & (c <= 247)).all())
    c = c.to(torch.int32)
    dec = torch.exp2((c >> 3).float() - 9.0) * (1.0 + (c & 7).float() / 8.0)
    assert bool(torch.where(zero, True, dec == a).all()), "scale re-encoding not exact"
    return c.to(torch.uint8), neg, zero


def _hx_pack_rows(codes, cb):
    """codes uint8 [U, 16, 4096] (values 0..15), cb uint8 [U, 16, 256] -> uint8 [U, 36864].
    Unit = 64 chunks (J) of 576 B: codes [lane=4g+q][s] words (k = 64J + 16q + 4s + t, rows 8h + g) then
    scales [lane][h] bytes (block 4J + q, rows g / g+8)."""
    U = codes.shape[0]
    c = codes.view(U, 2, 8, 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).to(torch.int64)  # [U, J, g, q, s, h, t]
    word = torch.zeros(c.shape[:5], dtype=torch.int64, device=codes.device)
    hts = {(0, 0): (0, 0), (0, 1): (0, 1), (1, 0): (1, 0), (1, 1): (1, 1),
           (0, 2): (2, 0), (0, 3): (2, 1), (1, 2): (3, 0), (1, 3): (3, 1)}
    for (h, t), (slot, lh) in hts.items():
        code = c[..., h, t]
        for bit in range(4):
            word |= ((code >> bit) & 1) << _HX_POS[slot][lh][bit]
    word = _xor_recode(word)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    fp4 = word.reshape(U, 64, 128).view(torch.uint8)                          # [U, J, 512]
    s = cb.view(U, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(U, 64, 64)    # [U, J, (g, q, h)]
    return torch.cat([fp4, s], dim=2).reshape(U, 36864).contiguous()


def _hx_repack_expert(wq, sf, gated):
    R = wq.shape[0]
    codes = torch.stack((wq & 0xF, wq >> 4), dim=-1).reshape(R, 4096)
    cb, neg, zero = _hx_encode_scales(sf)
    codes = codes.view(R, 256, 16)
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    codes = codes.view(R, 4096)
    if gated:
        half = R // 2
        rows = torch.cat([codes[:half].view(half // 8, 8, 4096), codes[half:].view(half // 8, 8, 4096)], dim=1)
        srows = torch.cat([cb[:half].view(half // 8, 8, 256), cb[half:].view(half // 8, 8, 256)], dim=1)
    else:
        rows = codes.view(R // 16, 16, 4096)
        srows = cb.view(R // 16, 16, 256)
    return _hx_pack_rows(rows, srows)


def _hx_prepare(weights):
    dev = weights["w13"].device
    nloc = 32
    w13 = torch.empty((nloc, 512, 36864), dtype=torch.uint8, device=dev)
    w2 = torch.empty((nloc, 256, 36864), dtype=torch.uint8, device=dev)
    for e in range(nloc):
        w13[e] = _hx_repack_expert(weights["w13"][e], weights["w13_sf"][e], True)
        w2[e] = _hx_repack_expert(weights["w2"][e], weights["w2_sf"][e], False)
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(dev)
    gsall = torch.cat([weights["w13_gs"][:nloc].float(), weights["w2_gs"][:nloc].float()]) * 2.0**20
    maxp = HX_MAX_M * 8
    state = {
        "w13": w13, "w2": w2,
        "gsall": gsall.contiguous(),
        "normw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "counters": torch.zeros(8192, dtype=torch.int32, device=dev),
        # per-call scratch (fully rewritten before being read in every call)
        "act": torch.empty((maxp, 4096), dtype=torch.bfloat16, device=dev),
        "yhat": torch.empty((maxp, 4096), dtype=torch.float32, device=dev),
        "ss": torch.empty((maxp * 32,), dtype=torch.float32, device=dev),   # (moe-4) one 128-B line per pair
        "xg": torch.empty((maxp, 4096), dtype=torch.bfloat16, device=dev),
        "grid": props.multi_processor_count,
        "nstages": 5,
    }
    _hx_ext()
    return state


def _hx_kernel_fn(data, state):
    cfg = data["config"]
    assert cfg["local_count"] == 32 and cfg["local_start"] == 0
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    M = x.shape[0]
    dev = x.device
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    for m0 in range(0, M, HX_MAX_M):
        m1 = min(M, m0 + HX_MAX_M)
        if (m1 - m0) <= M4_MAX_M:
            out[m0:m1] = _m4_kernel_fn({"hidden_states": x[m0:m1], "topk_ids": ids[m0:m1], "topk_weights": tw[m0:m1], "config": cfg}, state["m4"])
        else:
            _hx_ext().moe_launch(x[m0:m1], ids[m0:m1], tw[m0:m1], state["w13"], state["w2"], state["gsall"], state["normw"],
                              state["act"], state["yhat"], state["ss"], out[m0:m1], state["xg"], state["counters"],
                              cfg["local_start"], state["grid"], state["nstages"], 1 if (m1 - m0) <= 8 else 0,
                              4, state["w13c"], state["w2c"], state["cs"], state["csbase"])
    return out


# ===================== generic fallback (configs other than this GPU = experts 0..31) =====================
_FB_GRID = {}


def _fb_dequant(packed, sf, gs):
    """NVFP4 -> float32 (two E2M1 codes per byte, low nibble first; E4M3 scale per 16; fp32 tensor scale)."""
    dev = packed.device
    if dev not in _FB_GRID:
        g = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=dev)
        _FB_GRID[dev] = torch.cat([g, -g])
    p = packed.view(torch.uint8)
    vals = _FB_GRID[dev][torch.stack([p & 0x0F, p >> 4], dim=-1).flatten(-2).long()]
    k = vals.shape[-1]
    return (vals.view(*vals.shape[:-1], k // 16, 16) * (sf.float() * gs).unsqueeze(-1)).view_as(vals)


def _fallback_kernel_fn(data, w):
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    de = cfg["d_expert"]
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        g = (data["topk_weights"].float() * (ids == e)).sum(-1)
        h = x @ _fb_dequant(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).to(torch.bfloat16).T
        inter = torch.nn.functional.silu(h[:, :de]) * h[:, de:]
        y = (inter @ _fb_dequant(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).to(torch.bfloat16).T).float()
        y = (y * (1.0 + w["post_norm_w"].float())).to(torch.bfloat16).float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += g[:, None] * y
    return out.to(torch.bfloat16)


def prepare(weights):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=3) as ex:   # (moe-5) the RL0 build as a third concurrent compile
        f1 = ex.submit(_m4_ext)
        f2 = ex.submit(_hx_ext)
        f3 = ex.submit(_m4_ext_lo)
        f1.result(); f2.result(); f3.result()
    s4 = _m4_prepare(weights)
    sh = _hx_prepare(weights)
    sh["m4"] = s4
    sh["w13c"] = s4["w13g"]
    sh["w2c"] = s4["w2g"]
    sh["cs"] = s4["csg"]
    sh["csbase"] = s4["csgbase"]
    dev = weights["w13"].device                     # (moe-5) fallback E2M1 table built here, not inside a capture
    if dev not in _FB_GRID:
        g = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=dev)
        _FB_GRID[dev] = torch.cat([g, -g])
    return {"m4": s4, "hx": sh, "orig": weights}    # orig: references only (generic fallback)


def kernel_fn(data, state):
    cfg = data["config"]
    if cfg["local_start"] != 0 or cfg["local_count"] != 32:

        return _fallback_kernel_fn(data, state["orig"])
    M = data["hidden_states"].shape[0]
    if M <= M4_MAX_M:
        return _m4_kernel_fn(data, state["m4"])
    return _hx_kernel_fn(data, state["hx"])






























