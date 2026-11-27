"""Gated attention kernels for Muse Spark sliding-window layers at DFlash verify (TP8 shapes, q_len 8).

Each call is one cluster launch of one of two NVRTC-compiled kernels:

* VSB (``_SRC``, batches 4-32): one cluster of CS CTAs per request. Each CTA has 256 threads = 2 warpgroups,
  one per KV head, and uses WGMMA. The CTAs split the window's cached keys; the last one also takes the 8 new keys.
* SBV (``_SRC1``, batches in ``_SBV_B``): 8 clusters of 16 CTAs per request, one cluster per query token, on
  mma.sync.

Either kernel does the layer's whole gated attention:

1. per-head RMSNorm and RoPE of the block's queries and new keys (BF16 materialized and cos/sin read from the
   model's RoPE table, as the existing QK-norm kernel);
2. E4M3 store of the new keys and values at cache_loc (slot 0, the graph padding slot, is skipped);
3. FP8 QK and P V products over the window (VSB: P = 2^(s - m + 8) in E4M3 with an exact running max, as FA3;
   SBV: P in FP16);
4. a cluster merge of per-CTA partials through distributed shared memory (FP32 partials, FP32 denominators);
5. BF16 rounding at FA3's output boundary, then RMSNorm x sigmoid(gate).

Device lengths are serving's cache_seqlens (the kernel subtracts the 8 new tokens). Launch shapes depend only on
the batch (the graph bucket), so a warmed signature is CUDA-graph capturable; prepare(cfg, device) compiles
outside capture.
"""
import ctypes

import torch

from cuda.bindings import driver as _cu
from cuda.bindings import nvrtc as _nvrtc

_SRC = r'''// VSB sliding-verify kernel; see the module docstring.
//
// _fn() prepends four defines taken from _CFG:
//   CS     cluster size: CTAs ("ranks") per request; gridDim.x = batch * CS, one cluster per request.
//   KPR    cached window keys per rank (ranks 1 .. CS-1; the last rank takes whatever remains).
//   FIRST  cached keys on rank 0 (FIRST == KPR: every rank gets KPR).
//   EXTRA  extra K/V rows of shared memory per rank beyond KPR.
// The last rank holds its remaining cached keys plus the 8 new keys; _CFG keeps that within the K/V space.
//
// Thread layout (256 threads, 2 warpgroups): warpgroup h = t >> 7 handles KV head h and its 8 query heads.
// Its 64 WGMMA rows are (query token, query head) pairs: with w the warp in the warpgroup, g = lane >> 2 and
// q = lane & 3, row 16*w + g + 8*i is query token 2*w + i of query head 8*h + g (i = 0, 1).
// For the merge, the 128 output rows (KV head, token, query head) are split RPR per rank; each rank sends its
// partial for every row to the row's owner, which combines the CS partials and writes the output.
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long long i64;
typedef unsigned long long u64;
#define MINB 2
#define NT 256
// K/V tiles of 64 keys per rank (one cp.async group each) and 16-key copy passes.
#define NTILE ((KPR + 63) / 64)
#define NPASS ((KPR + 15) / 16)
// Output rows owned by each rank in the merge.
#define RPR ((128 + CS - 1) / CS)
// Bytes of K (and of V): one 128-byte row per key (both KV heads, E4M3), rounded up to 1 KB (8 rows).
#define KBYTES ((((KPR+EXTRA) * 128) + 1023) & ~1023)
// Shared-memory layout (offsets from the 1024-byte aligned base):
//   OFF_K    K rows, 128-byte swizzled for WGMMA (16-byte chunk c of key k at chunk c ^ (k & 7)).
//            After the first QK product, the first 8 KB also hold the Q tile; a partial last V tile is
//            staged there zero-padded (Q is no longer needed by then).
//   OFF_V    V rows, same layout as K.
//   OFF_VF   8 KB tile: the Q tile (64 rows x 128 bytes, KV head h in bytes 64h..64h+63) for tile 0, then
//            each tile's V transposed to dim-major as the B operand of the P*V WGMMA.
//   OFF_RX   merge inbox: CS senders x RPR rows x 64 FP32 partial outputs (256 bytes).
//   OFF_RML  merge inbox: CS senders x RPR rows x (max m, denominator l), FP32.
//   OFF_BAR  merge mbarrier (8 bytes, 16 reserved).
// _fn() computes the same SMEM_BYTES for the launch.
#define OFF_K 0
#define OFF_V KBYTES
#define OFF_VF (2 * KBYTES)
#define OFF_RX (OFF_VF + 8192)
#define OFF_RML (OFF_RX + CS * RPR * 256)
#define OFF_BAR (OFF_RML + CS * RPR * 8)
#define SMEM_BYTES (OFF_BAR + 16)
#define NEG_INF (-__int_as_float(0x7f800000))

// ---- Global loads through the read-only (non-coherent) path ----
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ldg_nc(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ u32 ldg_nc32(const void* p) {
  u32 v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float ldg_ncf(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ i64 ldg_nc64(const i64* p) {
  i64 v;
  asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_nc2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ float2 ldg_ncf2(const float* p) {
  float2 v;
  asm volatile("ld.global.nc.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

// ---- cp.async 16-byte global->shared copies; groups are waited for by count of still-pending groups ----
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
// cp.async.wait_group needs an immediate, so dispatch the runtime count.
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}
// Orders generic-proxy shared-memory writes before later async-proxy (WGMMA) reads.
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// ---- Conversions and fast math ----
__device__ __forceinline__ u32 pack_f16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u16 to_e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcpf(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float bf2f(u32 bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float h2f_lo(u32 w) {
  float f;
  asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l;}" : "=f"(f) : "r"(w));
  return f;
}
__device__ __forceinline__ float h2f_hi(u32 w) {
  float f;
  asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h;}" : "=f"(f) : "r"(w));
  return f;
}
// Round FP32 to the nearest BF16 value (the BF16 materialization points of the stock path).
__device__ __forceinline__ float round_bf16(float x) {
  u16 b;
  asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
  return bf2f(b);
}
__device__ __forceinline__ void round_bf16_pair(float& x0, float& x1) {
  u32 b;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b) : "f"(x1), "f"(x0));
  x0 = bf2f(b & 0xffff);
  x1 = bf2f(b >> 16);
}

// ---- Cluster barrier, mbarrier and distributed shared memory ----
__device__ __forceinline__ u32 cl_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
// Map a local shared-memory address to the same offset in cluster rank rk's shared memory.
__device__ __forceinline__ u32 cl_map(u32 a, u32 rk) {
  u32 d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rk));
  return d;
}
__device__ __forceinline__ void mbar_init(u32 bar, u32 cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
// Arrive once and add tx expected transaction bytes to the current phase.
__device__ __forceinline__ void mbar_arrive_expect(u32 bar, u32 tx) {
  asm volatile("{.reg .b64 st_; mbarrier.arrive.expect_tx.shared::cta.b64 st_, [%0], %1;}"
               :: "r"(bar), "r"(tx) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
// 1 once the phase with the given parity has completed (acquire at cluster scope for the st.async data).
__device__ __forceinline__ u32 mbar_try(u32 bar, u32 par) {
  u32 ok;
  asm volatile("{.reg .pred p_; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_, [%1], %2; selp.u32 %0, 1, 0, p_;}"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok;
}
// Remote stores into another CTA's shared memory that complete their byte count on that CTA's mbarrier.
__device__ __forceinline__ void st_async4u(u32 a, u32 bar, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2,%3,%4,%5}, [%1];"
               :: "r"(a), "r"(bar), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, u32 bar, float x, float y) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%2,%3}, [%1];"
               :: "r"(a), "r"(bar), "f"(x), "f"(y) : "memory");
}

// ---- Local shared memory ----
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts32(u32 a, u32 v) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

// Interleaved RoPE of the pair (e, o) = dims (2p, 2p + 1) with c = cos[p], s = sin[p].
#define ROTE(e, o, c, s) ((e) * (c) - (o) * (s))
#define ROTO(e, o, c, s) ((e) * (s) + (o) * (c))

// ---- WGMMA ----
// Shared-memory matrix descriptor: start address >> 4, leading byte offset 16 B, stride byte offset 1024 B
// (8 rows x 128 B), 128-byte swizzle.
__device__ __forceinline__ unsigned long long desc(u32 a) {
  return ((unsigned long long)(a & 0x3ffffu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// The 32 FP32 accumulator operands of an m64n64 WGMMA.
#define D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define D32 D4(0), D4(4), D4(8), D4(12), D4(16), D4(20), D4(24), D4(28)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
// Commit the issued WGMMAs and wait for all of them.
__device__ __forceinline__ void wg_done() {
  asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
// Named barrier b over one warpgroup (128 threads).
__device__ __forceinline__ void wg_bar(int b) { asm volatile("bar.sync %0,128;" :: "r"(b) : "memory"); }
// ldmatrix / stmatrix of four 8x8 b16 matrices (ldsm4t transposes on load).
__device__ __forceinline__ void ldsm4t(u32 a,u32& r0,u32& r1,u32& r2,u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(a));
}
__device__ __forceinline__ void stsm4(u32 a,u32 r0,u32 r1,u32 r2,u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
    :: "r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3) : "memory");
}
// D (+)= A * B, m64n64k32 E4M3 with A (4 registers) from registers and B from shared memory (descriptor bd).
// sc == 0 overwrites D instead of accumulating.
__device__ __forceinline__ void wg_mma(float* d,u32 a0,u32 a1,u32 a2,u32 a3,unsigned long long bd,int sc) {
  asm volatile("{.reg .pred p;setp.ne.b32 p,%37,0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,p,1,1;}"
    : D32 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(bd),"r"(sc));
}

// Same with both A and B from shared memory.
__device__ __forceinline__ void wg_ss(float* d,u64 ad,u64 bd,int sc) {
  asm volatile("{.reg .pred p;setp.ne.b32 p,%34,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p,1,1;}"
   : D32 : "l"(ad),"l"(bd),"r"(sc));
}

// One cluster of CS CTAs per request b. qkv rows are [q (16 heads x 64) | k (2 x 64) at 1024 | v (2 x 64) at 1152 |
// gate (16 x 64) at 1280], BF16; cs rows are [cos (32) | sin (32)] per position; caches hold 2 heads x 64 E4M3
// bytes per slot; psh = log2(page size).
extern "C" __global__ void __launch_bounds__(NT, MINB)
vsb(const u16* __restrict__ qkv, int qstride, const int* __restrict__ seq_lens, const i64* __restrict__ cache_loc,
    const int* __restrict__ pt, int pstride, u8* kc, u8* vc,
    const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
    const float* __restrict__ cs, u16* __restrict__ out, int psh, int window, float qk_factor, float sm_scale)
{
  extern __shared__ __align__(1024) u8 smem[];
  const int t = threadIdx.x, lane = t & 31, W = t >> 5;
  const int b = blockIdx.x / CS;
  // Cached keys = cache_seqlens - 8 new tokens. The dependent chain (seq -> page table -> K/V) starts here.
  const int seq = max(ldg_nc(seq_lens + b) - 8, 0);
  const u32 sb = smem_u32(smem), bar = sb + OFF_BAR;
  const int rank = (int)cl_rank();
  const int nrows = max(min(RPR, 128 - rank * RPR), 0);  // output rows this rank owns
  // Merge mbarrier: one arrival (here) plus the bytes all CS ranks will send for the owned rows:
  // 256 bytes of FP32 partial + 8 bytes of (m, l) per row and sender. The cluster arrive publishes the
  // initialization; the matching cl_wait comes just before the first remote store.
  if (t == 0) {
    mbar_init(bar, 1);
    mbar_arrive_expect(bar, (u32)(nrows * CS * 264));
    fence_mbar_init();
  }
  cl_arrive_relaxed();
  // h: KV head (warpgroup); w: warp in the warpgroup; (g, q): MMA lane coordinates.
  const int h = t >> 7, w = (t >> 5) & 3, g = lane >> 2, q = lane & 3;
  // Merge/epilogue: thread (lr, kq) handles 8 values of the rank's output row lr.
  const int lr = t >> 3, kq = t & 7;
  // Rg: global output row (lr clamped to an owned row) = KV head gh, token gtok, query head 8*gh + ghg.
  const int Rg = min(rank * RPR + min(lr, max(nrows - 1, 0)), 127);
  const int gh = Rg >> 6, gtok = (Rg >> 3) & 7, ghg = Rg & 7;
  // New K/V (last rank): thread (nj, nhh, npc) handles new token nj, KV head nhh, dims 4*npc .. 4*npc+3.
  const int nj = t >> 5, nhh = (t >> 4) & 1, npc = t & 15;
  uint2 qr0[4], qr1[4];
  float ks, vs;
  u32 gw[4];
  uint2 nka = make_uint2(0u, 0u), nva = make_uint2(0u, 0u);
  float2 nfc = make_float2(1.f, 1.f), nfs = make_float2(0.f, 0.f);
  i64 nloc = 0;
// Global loads that do not depend on the page table, issued after the page-table loads so that their
// latency overlaps the K/V chain.
#define ISSUE_SIDE_LOADS() { \
  /* Queries: rows of token 2*w (qr0) and 2*w + 1 (qr1), query head 8*h + g, dims 16*G + 4*q .. +3. */ \
  const u16* q0p = qkv + (i64)(b * 8 + 2 * w) * qstride + (8 * h + g) * 64 + 4 * q; \
  _Pragma("unroll") for (int G = 0; G < 4; ++G) { \
    qr0[G] = ldg_nc2(q0p + 16 * G); \
    qr1[G] = ldg_nc2(q0p + qstride + 16 * G); \
  } \
  /* K and V dequantization scales. */ \
  ks = ldg_ncf(ks_ptr); \
  vs = ldg_ncf(vs_ptr); \
  /* The 8 gate values of output row Rg at the dims this thread writes in the epilogue. */ \
  const u16* gp = qkv + (i64)(b * 8 + gtok) * qstride + 1280 + (8 * gh + ghg) * 64 + 32 * (kq & 1) + 4 * (kq >> 1); \
  _Pragma("unroll") for (int jj = 0; jj < 4; ++jj) gw[jj] = ldg_nc32(gp + 16 * (jj >> 1) + 2 * (jj & 1)); \
  if (rank == CS - 1) { \
    /* Last rank: this thread's 4 new-K and 4 new-V values, their RoPE cos/sin and the cache slot. */ \
    const u16* np = qkv + (i64)(b * 8 + nj) * qstride + 1024 + nhh * 64 + 4 * npc; \
    nka = ldg_nc2(np); \
    nva = ldg_nc2(np + 128); \
    nfc = ldg_ncf2(cs + (i64)(seq + nj) * 64 + 2 * npc); \
    nfs = ldg_ncf2(cs + (i64)(seq + nj) * 64 + 32 + 2 * npc); \
    nloc = ldg_nc64(cache_loc + b * 8 + nj); \
  } \
}
  // Window [lo, seq) of n cached keys; this rank takes window keys [c0, c1).
  const int lo = max(seq - window + 1, 0), n = seq - lo;
#if FIRST == KPR
  const int c0 = min(rank * KPR, n);
  const int c1 = rank == CS - 1 ? n : min(c0 + KPR, n);
#else
  const int c0 = min(rank == 0 ? 0 : FIRST + (rank - 1) * KPR, n);
  const int c1 = rank == CS - 1 ? n : min(c0 + (rank == 0 ? FIRST : KPR), n);
#endif
  // ncr cached keys; nk keys in total (the last rank appends the 8 new keys after its cached ones).
  const int ncr = c1 - c0;
  const int nk = ncr + (rank == CS - 1 ? 8 : 0);
  const int pmask = (1 << psh) - 1, pbase = lo + c0;
  const int* ptb = pt + (i64)b * pstride;
  const int hi = lane >> 4;
  // Page-table entries first: lane l of warp W fetches the entry of key 16*(l >> 1) + 2*W + (l & 1)
  // (eb: that + 256), the key warp W copies in pass l >> 1 (eb: pass 16 + (l >> 1)).
  int ea = 0, eb = 0;
  {
    const int ka = 16 * (lane >> 1) + 2 * W + (lane & 1), kb = ka + 256;
    if (ka < ncr) ea = ldg_nc(ptb + ((pbase + ka) >> psh));
    if (NPASS > 16 && kb < ncr) eb = ldg_nc(ptb + ((pbase + kb) >> psh));
  }
  ISSUE_SIDE_LOADS()
  u32 qa[8];
// Query RMSNorm (weightless, eps 1e-5, over the quad's 64 dims) and RoPE, with BF16 rounding after the norm
// and after the rotation, then E4M3. qa[4*(G >> 1) + 2*(G & 1)] holds token 2*w, the next entry token 2*w + 1.
#define Q_PREP() { \
    float x0[16], x1[16]; \
    _Pragma("unroll") for (int G = 0; G < 4; ++G) { \
      x0[4 * G + 0] = bf2f(qr0[G].x & 0xffff); \
      x0[4 * G + 1] = bf2f(qr0[G].x >> 16); \
      x0[4 * G + 2] = bf2f(qr0[G].y & 0xffff); \
      x0[4 * G + 3] = bf2f(qr0[G].y >> 16); \
      x1[4 * G + 0] = bf2f(qr1[G].x & 0xffff); \
      x1[4 * G + 1] = bf2f(qr1[G].x >> 16); \
      x1[4 * G + 2] = bf2f(qr1[G].y & 0xffff); \
      x1[4 * G + 3] = bf2f(qr1[G].y >> 16); \
    } \
    /* Sum of squares over this thread's 16 dims, then over the quad (64 dims). */ \
    float s0 = 0.f, s1 = 0.f; \
    _Pragma("unroll") for (int e = 0; e < 16; ++e) { \
      s0 = fmaf(x0[e], x0[e], s0); \
      s1 = fmaf(x1[e], x1[e], s1); \
    } \
    s0 += __shfl_xor_sync(~0u, s0, 1); \
    s0 += __shfl_xor_sync(~0u, s0, 2); \
    s1 += __shfl_xor_sync(~0u, s1, 1); \
    s1 += __shfl_xor_sync(~0u, s1, 2); \
    const float sc0 = rsqrtf(s0 * (1.f / 64.f) + 1e-5f), sc1 = rsqrtf(s1 * (1.f / 64.f) + 1e-5f); \
    /* cos/sin rows of positions seq + 2*w and seq + 2*w + 1 (the next row, +64). */ \
    const float* cp0 = cs + (i64)(seq + 2 * w) * 64 + 2 * q; \
    _Pragma("unroll") for (int G = 0; G < 4; ++G) { \
      const float2 c0v = ldg_ncf2(cp0 + 8 * G), s0v = ldg_ncf2(cp0 + 32 + 8 * G); \
      const float2 c1v = ldg_ncf2(cp0 + 64 + 8 * G), s1v = ldg_ncf2(cp0 + 96 + 8 * G); \
      u32 f0 = 0, f1 = 0; \
      _Pragma("unroll") for (int z = 0; z < 2; ++z) { \
        { \
          float e = x0[4 * G + 2 * z] * sc0, o = x0[4 * G + 2 * z + 1] * sc0; \
          round_bf16_pair(e, o); \
          const float cn = z ? c0v.y : c0v.x, sn = z ? s0v.y : s0v.x; \
          float re = ROTE(e, o, cn, sn), ro = ROTO(e, o, cn, sn); \
          round_bf16_pair(re, ro); \
          f0 |= (u32)to_e4m3x2(re, ro) << (16 * z); \
        } \
        { \
          float e = x1[4 * G + 2 * z] * sc1, o = x1[4 * G + 2 * z + 1] * sc1; \
          round_bf16_pair(e, o); \
          const float cn = z ? c1v.y : c1v.x, sn = z ? s1v.y : s1v.x; \
          float re = ROTE(e, o, cn, sn), ro = ROTO(e, o, cn, sn); \
          round_bf16_pair(re, ro); \
          f1 |= (u32)to_e4m3x2(re, ro) << (16 * z); \
        } \
      } \
      qa[4 * (G >> 1) + 2 * (G & 1) + 0] = f0; \
      qa[4 * (G >> 1) + 2 * (G & 1) + 1] = f1; \
    } \
  }
  // Cached K/V: cp.async the rank's keys into OFF_K / OFF_V, 16 keys per pass (warp W: keys 2*W and 2*W + 1).
  // Lane: chunk ch = lane & 7 of the 128-byte row, K or V by bit 3, key by bit 4. One commit group per 4 passes
  // (one 64-key tile), so the tile loop can wait for tiles one at a time.
  {
    const int ch = lane & 7, isv = (lane >> 3) & 1;
    const u8* src0 = (isv ? vc : kc) + 16 * ch;
    const u32 dst0 = sb + (isv ? OFF_V : OFF_K);
    #pragma unroll 1
    for (int p = 0; p < NPASS; ++p) {
      const int key = 16 * p + 2 * W + hi;
      const int ent = __shfl_sync(~0u, p < 16 ? ea : eb, (2 * p + hi) & 31);
      if (key < ncr)
        cp16(dst0 + key * 128 + ((ch ^ (key & 7)) << 4), src0 + (i64)((ent << psh) | ((pbase + key) & pmask)) * 128);
      if ((p & 3) == 3 || p == NPASS - 1) cp_commit();
    }
  }
  // Query norm + RoPE while the copies are in flight.
  Q_PREP()
  // New keys and values (last rank): RMSNorm (over 16 lanes = 64 dims) and RoPE of K with BF16 rounding,
  // then K / k_scale and V / v_scale rounded to BF16 and stored as E4M3: into shared rows ncr + nj (swizzled
  // like the cached rows) and into the cache at slot nloc (slot 0 is the graph padding slot and is skipped).
  if (rank == CS - 1) {
    const u32 kw[2] = {nka.x, nka.y}, vw[2] = {nva.x, nva.y};
    const float fc[2] = {nfc.x, nfc.y}, fs[2] = {nfs.x, nfs.y};
    float ss = 0.f;
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
      const float e = bf2f(kw[z] & 0xffff), o = bf2f(kw[z] >> 16);
      ss = fmaf(e, e, fmaf(o, o, ss));
    }
    #pragma unroll
    for (int m = 1; m < 16; m *= 2) ss += __shfl_xor_sync(~0u, ss, m);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    u32 k8 = 0, v8 = 0;
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
      float e = bf2f(kw[z] & 0xffff) * sc, o = bf2f(kw[z] >> 16) * sc;
      round_bf16_pair(e, o);
      float ke = ROTE(e, o, fc[z], fs[z]), ko = ROTO(e, o, fc[z], fs[z]);
      round_bf16_pair(ke, ko);
      k8 |= (u32)to_e4m3x2(round_bf16(ke / ks), round_bf16(ko / ks)) << (16 * z);
      v8 |= (u32)to_e4m3x2(round_bf16(bf2f(vw[z] & 0xffff) / vs), round_bf16(bf2f(vw[z] >> 16) / vs)) << (16 * z);
    }
    const int i = ncr + nj;
    const u32 off = i * 128 + (((u32)((nhh << 2) | (npc >> 2)) ^ (u32)(i & 7)) << 4) + ((npc & 3) << 2);
    sts32(sb + OFF_K + off, k8);
    sts32(sb + OFF_V + off, v8);
    if (nloc != 0) {
      *(u32*)(kc + (nloc * 2 + nhh) * 64 + 4 * npc) = k8;
      *(u32*)(vc + (nloc * 2 + nhh) * 64 + 4 * npc) = v8;
    }
  }
  // Q tile into OFF_VF: row 16*w + g (token 2*w) and row + 8 (+1024 bytes, token 2*w + 1), KV head h's dims
  // in 16-byte chunks 4*h .. 4*h + 3, swizzled like K. Then make it visible to WGMMA.
  #pragma unroll
  for (int G = 0; G < 4; ++G) {
    int row = 16 * w + g;
    u32 off = row * 128 + 16 * ((4 * h + G) ^ (row & 7)) + 4 * q;
    sts32(sb + OFF_VF + off, qa[2 * G]);
    sts32(sb + OFF_VF + off + 1024, qa[2 * G + 1]);
  }
  fence_proxy_async();
  float o0[16], o1[16], l0 = 0.f, l1 = 0.f, m0 = 0.f, m1 = 0.f;
  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    o0[e] = 0.f;
    o1[e] = 0.f;
  }
  // sigmoid(gate) for the epilogue's 8 values.
  float sg[8];
  #pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    sg[2 * jj] = rcpf(1.f + __expf(-bf2f(gw[jj] & 0xffff)));
    sg[2 * jj + 1] = rcpf(1.f + __expf(-bf2f(gw[jj] >> 16)));
  }
  const int lrc = min(lr, RPR - 1);
  {
    {
      // Attention over the rank's keys, one 64-key tile at a time, with an online softmax in base 2.
      // Each warpgroup computes S = Q K^T (64 rows x 64 keys) and O += P V for its KV head.
      float oo[32];
      #pragma unroll
      for (int z = 0; z < 32; ++z) oo[z] = 0.f;
      m0 = m1 = NEG_INF;
      l0 = l1 = 0.f;
      // Softmax scale in base 2: qk_factor * sm_scale * k_scale * log2(e).
      const float sc = qk_factor * sm_scale * ks * 1.4426950408889634f;
      const int ntile = (nk + 63) / 64;
      #pragma unroll 1
      for (int tt = 0; tt < ntile; ++tt) {
        // Wait for tile tt's cp.async group (at most NTILE - 1 - tt later groups stay pending).
        cp_wait_n(NTILE - 1 - tt);
        fence_proxy_async();
        __syncthreads();
        // S = Q K^T over 64 dims as two k32 steps (bytes 64*h and 64*h + 32 of each row).
        // Q is in OFF_VF for tile 0 and in the first 8 KB of OFF_K afterwards.
        float ss[32];
        #pragma unroll
        for (int z = 0; z < 32; ++z) ss[z] = 0.f;
        const u32 kst = sb + OFF_K + tt * 8192 + 64 * h;
        const u32 qp = sb + (tt == 0 ? OFF_VF : OFF_K) + 64 * h;
        wg_fence();
        wg_ss(ss, desc(qp), desc(kst), 0);
        wg_ss(ss, desc(qp + 32), desc(kst + 32), 1);
        wg_done();
        // OFF_VF is about to hold transposed V: move Q over the consumed K tile 0 if more tiles follow.
        if (tt == 0 && ntile > 1) {
          __syncthreads();
          for (int i = t; i < 512; i += NT) {
            uint4 z = lds128(sb + OFF_VF + 16 * i);
            sts128(sb + 16 * i, z.x, z.y, z.z, z.w);
          }
          __syncthreads();
        }
        // Partial last tile: stage V zero-padded past nk in the first 8 KB of OFF_K, so unwritten rows
        // (possibly NaN bit patterns) cannot reach O through P = 0.
        u32 vsrc = sb + OFF_V + tt * 8192;
        if (tt * 64 + 64 > nk) {
          __syncthreads();
          for (int i = t; i < 512; i += NT) {
            const int row = i >> 3, chunk = i & 7;
            const u32 off = row * 128 + 16 * (chunk ^ (row & 7));
            uint4 z = make_uint4(0, 0, 0, 0);
            if (tt * 64 + row < nk) z = lds128(vsrc + off);
            sts128(sb + OFF_K + off, z.x, z.y, z.z, z.w);
          }
          __syncthreads();
          vsrc = sb + OFF_K;
        }
        // Transpose this tile's V for head h from key-major to dim-major into OFF_VF (FP8 WGMMA takes B
        // K-major only): ldmatrix.trans moves 16-bit pairs, byte_perm splits the pairs into bytes, stmatrix
        // stores the swizzled dim-major rows. Warp w handles keys 16*w .. 16*w + 15.
        const int i8 = lane >> 3, rr = lane & 7;
        #pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const int dc = 2 * pp + (i8 >> 1);
          const int key = 16 * w + 8 * (i8 & 1) + rr;
          u32 r0, r1, r2, r3;
          ldsm4t(vsrc + key * 128 + (((4 * h + dc) ^ rr) << 4), r0, r1, r2, r3);
          const u32 x0 = __byte_perm(r0, r1, 0x6420), y0 = __byte_perm(r0, r1, 0x7531);
          const u32 x1 = __byte_perm(r2, r3, 0x6420), y1 = __byte_perm(r2, r3, 0x7531);
          const int nr = 16 * dc + 8 * (i8 & 1) + rr;
          stsm4(sb + OFF_VF + nr * 128 + (((4 * h + w) ^ rr) << 4), x0, y0, x1, y1);
        }
        fence_proxy_async();
        wg_bar(1 + h);
        // Masking, only for tiles that need it: tiles with window keys 0..7 (whose lower bound depends on the
        // query token) and the rank's last tile (new keys, padding). Accumulator element 4*j + z is rank key
        // ki = 64*tt + 8*j + 2*q + (z & 1) for query token jt = 2*w + (z >> 1). Cached keys need the window
        // bound pos >= seq + jt - window + 1; new keys (last rank) need causal ki - ncr <= jt, the window bound
        // and ki < nk.
        if (c0 + 64 * tt < 8 || 64 * tt + 64 > ncr) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int z = 0; z < 4; ++z) {
              const int ki = 64 * tt + 8 * j + 2 * q + (z & 1), jt = 2 * w + (z >> 1);
              const bool cached = ki < ncr;
              const bool ok = cached ? (pbase + ki >= seq + jt - window + 1) :
                (rank == CS - 1 && ki - ncr <= jt && ki - ncr >= jt - window + 1 && ki < nk);
              if (!ok) ss[4 * j + z] = NEG_INF;
            }
          }
        }
        // Online softmax. Row max of each of the thread's two rows over its 16 columns and the quad, scaled;
        // rescale l and O by 2^(m_old - m_new) (1 while a row has no unmasked key).
        float mm[2] = {NEG_INF, NEG_INF};
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float z = NEG_INF;
          #pragma unroll
          for (int j = 0; j < 8; ++j) z = fmaxf(z, fmaxf(ss[4 * j + 2 * e], ss[4 * j + 2 * e + 1]));
          z = fmaxf(z, __shfl_xor_sync(~0u, z, 1));
          z = fmaxf(z, __shfl_xor_sync(~0u, z, 2));
          mm[e] = z * sc;
        }
        const float nm0 = fmaxf(m0, mm[0]), nm1 = fmaxf(m1, mm[1]);
        const float al0 = nm0 == NEG_INF ? 1.f : ex2(m0 - nm0), al1 = nm1 == NEG_INF ? 1.f : ex2(m1 - nm1);
        l0 *= al0;
        l1 *= al1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          oo[4 * j] *= al0;
          oo[4 * j + 1] *= al0;
          oo[4 * j + 2] *= al1;
          oo[4 * j + 3] *= al1;
        }
        m0 = nm0;
        m1 = nm1;
        // P = 2^(s * sc - m + 8) in (0, 256], within E4M3 range; the +8 exponent offset is FA3's FP8
        // max_offset. l sums the FP32 P before the E4M3 conversion. The E4M3 P are packed directly into the
        // register A fragments of the two k32 steps of the P*V WGMMA.
        const float mu0 = (m0 == NEG_INF ? 0.f : m0) - 8.f, mu1 = (m1 == NEG_INF ? 0.f : m1) - 8.f;
        u32 pa[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float pv[8];
          #pragma unroll
          for (int z = 0; z < 8; ++z) pv[z] = ex2(fmaf(ss[8 * j + z], sc, -(((z >> 1) & 1) ? mu1 : mu0)));
          l0 += (pv[0] + pv[1]) + (pv[4] + pv[5]);
          l1 += (pv[2] + pv[3]) + (pv[6] + pv[7]);
          pa[j >> 1][2 * (j & 1)] = (u32)to_e4m3x2(pv[0], pv[1]) | ((u32)to_e4m3x2(pv[4], pv[5]) << 16);
          pa[j >> 1][2 * (j & 1) + 1] = (u32)to_e4m3x2(pv[2], pv[3]) | ((u32)to_e4m3x2(pv[6], pv[7]) << 16);
        }
        // O += P V, B = the transposed V tile of head h in OFF_VF.
        wg_fence();
        wg_mma(oo, pa[0][0], pa[0][1], pa[0][2], pa[0][3], desc(sb + OFF_VF + 64 * h), 1);
        wg_mma(oo, pa[1][0], pa[1][1], pa[1][2], pa[1][3], desc(sb + OFF_VF + 64 * h + 32), 1);
        wg_done();
      }
      // Finish the row sums over the quad, and regroup the accumulators by row: o0 = token 2*w,
      // o1 = token 2*w + 1 (the column order follows the V transpose; the epilogue addressing matches it).
      l0 += __shfl_xor_sync(~0u, l0, 1);
      l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1);
      l1 += __shfl_xor_sync(~0u, l1, 2);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        o0[4 * j] = oo[8 * j];
        o0[4 * j + 1] = oo[8 * j + 4];
        o0[4 * j + 2] = oo[8 * j + 1];
        o0[4 * j + 3] = oo[8 * j + 5];
        o1[4 * j] = oo[8 * j + 2];
        o1[4 * j + 1] = oo[8 * j + 6];
        o1[4 * j + 2] = oo[8 * j + 3];
        o1[4 * j + 3] = oo[8 * j + 7];
      }

      cl_wait();   // every CTA's receive mbarrier is initialised (arrived at entry; returns at once)
    }
    // Cluster merge, send side. Output row R = (KV head h, token 2*w + i, query head 8*h + g) is owned by rank
    // R / RPR. Send the row's normalized FP32 partial O / l (16 floats per lane, 256 bytes per quad) to slot
    // (rank, R % RPR) of the owner's OFF_RX, and lane q == 0 sends (m, l) to OFF_RML. st.async completes the
    // bytes on the owner's mbarrier.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float* oi = i ? o1 : o0;
      const float li = i ? l1 : l0, mi = i ? m1 : m0;
      const int R = h * 64 + 16 * w + g + 8 * i, own = R / RPR, rl = R - own * RPR;
      const u32 rbar = cl_map(bar, own);
      const float inv = li > 0.f ? rcpf(li) : 0.f;
      const u32 dst = cl_map(sb + OFF_RX + (rank * RPR + rl) * 256 + q * 64, own);
      // Keep normalized attention partials in FP32, as FA3 does.
      st_async4u(dst + 0, rbar, __float_as_uint(oi[0] * inv), __float_as_uint(oi[1] * inv),
                 __float_as_uint(oi[2] * inv), __float_as_uint(oi[3] * inv));
      st_async4u(dst + 16, rbar, __float_as_uint(oi[4] * inv), __float_as_uint(oi[5] * inv),
                 __float_as_uint(oi[6] * inv), __float_as_uint(oi[7] * inv));
      st_async4u(dst + 32, rbar, __float_as_uint(oi[8] * inv), __float_as_uint(oi[9] * inv),
                 __float_as_uint(oi[10] * inv), __float_as_uint(oi[11] * inv));
      st_async4u(dst + 48, rbar, __float_as_uint(oi[12] * inv), __float_as_uint(oi[13] * inv),
                 __float_as_uint(oi[14] * inv), __float_as_uint(oi[15] * inv));
      if (q == 0) st_async2(cl_map(sb + OFF_RML + (rank * RPR + rl) * 8, own), rbar, mi, li);
    }
    // Receive side: phase 0 completes once all CS senders' bytes for the owned rows have landed.
    while (!mbar_try(bar, 0)) { }
    // Combine row lrc over the 8 lanes kq: lane kq reads (m, l) of senders kq and kq + 8. With the global max
    // Mu, sender s gets weight w_s = l_s * 2^(m_s - Mu); since the partials are O_s / l_s, the result is
    // sum_s w_s * (O_s / l_s) / sum_s w_s, then times the V dequantization scale.
    static_assert(CS <= 16, "eight lanes reduce two ranks each");
    float M = NEG_INF, own_l = 0.f;
    if (kq < CS) {
      const uint2 ml = lds64(sb + OFF_RML + (kq * RPR + lrc) * 8);
      M = __uint_as_float(ml.x);
      own_l = __uint_as_float(ml.y);
    }
    float M1 = NEG_INF, own_l1 = 0.f;
    if (kq + 8 < CS) {
      const uint2 ml = lds64(sb + OFF_RML + ((kq + 8) * RPR + lrc) * 8);
      M1 = __uint_as_float(ml.x);
      own_l1 = __uint_as_float(ml.y);
    }
    float Mu = fmaxf(M, M1);
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) Mu = fmaxf(Mu, __shfl_xor_sync(~0u, Mu, d));
    if (Mu == NEG_INF) Mu = 0.f;
    const float own_w = kq < CS ? own_l * ex2(M - Mu) : 0.f;
    const float own_w1 = kq + 8 < CS ? own_l1 * ex2(M1 - Mu) : 0.f;
    float Wt = own_w + own_w1;
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) Wt += __shfl_xor_sync(~0u, Wt, d);
    // Weighted sum of the CS partials; lane kq takes floats 8*kq .. 8*kq + 7 of the row.
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int s = 0; s < CS; ++s) {
      const float wgt = __shfl_sync(~0u, s < 8 ? own_w : own_w1, s & 7, 8);
      const u32 src = sb + OFF_RX + (s * RPR + lrc) * 256 + 32 * kq;
      const uint4 v0 = lds128(src), v1 = lds128(src + 16);
      a[0] = fmaf(wgt, __uint_as_float(v0.x), a[0]);
      a[1] = fmaf(wgt, __uint_as_float(v0.y), a[1]);
      a[2] = fmaf(wgt, __uint_as_float(v0.z), a[2]);
      a[3] = fmaf(wgt, __uint_as_float(v0.w), a[3]);
      a[4] = fmaf(wgt, __uint_as_float(v1.x), a[4]);
      a[5] = fmaf(wgt, __uint_as_float(v1.y), a[5]);
      a[6] = fmaf(wgt, __uint_as_float(v1.z), a[6]);
      a[7] = fmaf(wgt, __uint_as_float(v1.w), a[7]);
    }
    // Epilogue: BF16 rounding (FA3's output boundary), weightless RMSNorm over the row's 64 dims (8 lanes),
    // times sigmoid(gate), BF16 store. Threads with lr >= nrows duplicate a row and do not store.
    const float scl = vs * rcpf(Wt);
    float s2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e += 2) {
      a[e] *= scl;
      a[e + 1] *= scl;
      round_bf16_pair(a[e], a[e + 1]);
      s2 = fmaf(a[e], a[e], fmaf(a[e + 1], a[e + 1], s2));
    }
    s2 += __shfl_xor_sync(~0u, s2, 1);
    s2 += __shfl_xor_sync(~0u, s2, 2);
    s2 += __shfl_xor_sync(~0u, s2, 4);
    const float rs = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
    u16* op = out + (i64)(b * 8 + gtok) * 1024 + (8 * gh + ghg) * 64 + 32 * (kq & 1) + 4 * (kq >> 1);
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const u32 ov = pack_bf16(a[2 * jj] * rs * sg[2 * jj], a[2 * jj + 1] * rs * sg[2 * jj + 1]);
      if (lr < nrows) *(u32*)(op + 16 * (jj >> 1) + 2 * (jj & 1)) = ov;
    }
  }
}
'''
_SRC1 = r'''// SBV sliding-verify kernel for the smallest batches; see the module docstring.
//
// Launch (_fn1/_launch): gridDim.x = 128 * batch, clusters of CS = 16 CTAs, 256 threads, SMEM_BYTES (41616)
// of dynamic shared memory. Cluster c = blockIdx.x / 16 handles request bq = c / 8 and query token qj = c % 8.
// Its 16 ranks split that token's keys (n cached window keys, then new keys 0..qj) into ranges of cpr keys,
// cpr a multiple of 32 (at most 128 for the 2048-key window).
// Warp = 4 * h + qt: h is the KV head, qt one 32-key subtile of the rank's range. Lane (g, q) = (lane >> 2,
// lane & 3); g is query head 8 * h + g, the N dimension of the MMAs. Rank r finally owns query head r.
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long long i64;
typedef unsigned long long u64;
#define CS 16
#define NT 256
// Per-warp K tile: 32 keys x 64 bytes (its KV head, E4M3).
#define KT_BYTES 2048
// Per-warp V tile: 32 keys x VRS bytes (64 bytes + 16 padding).
#define VRS 80
#define VT_BYTES (32 * VRS)
// Shared-memory layout:
//   OFF_K    8 warp K tiles; after QK each warp reuses its tile for its unnormalized FP32 O
//            (8 query heads x 64 floats, 16-byte chunks swizzled).
//   OFF_V    8 warp V tiles.
//   OFF_ML   per warp and lane q: (m, m', l, l') of query heads 2*q and 2*q + 1 (16 bytes).
//   OFF_X    merge inbox: 16 senders x 64 FP32 unnormalized partial outputs (256 bytes).
//   OFF_XML  merge inbox: 16 senders x (max, denominator), FP32.
//   OFF_BAR  merge mbarrier.
// RX_BYTES: transaction bytes each rank's mbarrier expects (16 senders x (256 + 8)).
#define OFF_K 0
#define OFF_V (OFF_K + 8 * KT_BYTES)
#define OFF_ML (OFF_V + 8 * VT_BYTES)
#define OFF_X (OFF_ML + 8 * 64)
#define OFF_XML (OFF_X + 16 * 256)
#define OFF_BAR (OFF_XML + 16 * 8)
#define SMEM_BYTES (OFF_BAR + 16)
#define RX_BYTES (16 * 256 + 16 * 8)
#define NEG_INF (-__int_as_float(0x7f800000))

// ---- Global loads through the read-only (non-coherent) path ----
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ldg_nc(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ u32 ldg_nc32(const void* p) {
  u32 v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float ldg_ncf(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ i64 ldg_nc64(const i64* p) {
  i64 v;
  asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_nc4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// ---- cp.async ----
__device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// ---- mma.sync: m16n8k32 E4M3 (QK) and m16n8k16 FP16 (PV), FP32 accumulate in place ----
__device__ __forceinline__ void mma_fp8(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16f(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Transpose an 8x8 b16 matrix held one 32-bit pair per lane.
__device__ __forceinline__ u32 movt(u32 x) {
  u32 y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

// ---- Conversions and fast math ----
// Two E4M3 bytes (low or high half of w) to FP16x2.
__device__ __forceinline__ u32 unpack_lo(u32 w) {
  u32 r;
  asm("{.reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ u32 unpack_hi(u32 w) {
  u32 r;
  asm("{.reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, hi;}" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ u32 pack_f16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ u16 to_e4m3x2(float lo, float hi) {
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcpf(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float bf2f(u32 bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float round_bf16(float x) {
  u16 b;
  asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
  return bf2f(b);
}
__device__ __forceinline__ void round_bf16_pair(float& x0, float& x1) {
  u32 b;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b) : "f"(x1), "f"(x0));
  x0 = bf2f(b & 0xffff);
  x1 = bf2f(b >> 16);
}

// ---- Cluster barrier, named barriers, mbarrier and distributed shared memory ----
__device__ __forceinline__ u32 cl_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ u32 cl_map(u32 a, u32 rk) {
  u32 d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rk));
  return d;
}
__device__ __forceinline__ void mbar_init(u32 bar, u32 cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect(u32 bar, u32 tx) {
  asm volatile("{.reg .b64 st_; mbarrier.arrive.expect_tx.shared::cta.b64 st_, [%0], %1;}"
               :: "r"(bar), "r"(tx) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ u32 mbar_try(u32 bar, u32 par) {
  u32 ok;
  asm volatile("{.reg .pred p_; mbarrier.try_wait.parity.shared::cta.b64 p_, [%1], %2; selp.u32 %0, 1, 0, p_;}"
                       : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok;
}
__device__ __forceinline__ void st_async4(u32 a, u32 bar, float x, float y, float z, float w) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
               :: "r"(a), "r"(bar), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void st_async2(u32 a, u32 bar, float x, float y) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%2,%3}, [%1];"
               :: "r"(a), "r"(bar), "f"(x), "f"(y) : "memory");
}

// ---- Local shared memory ----
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts16(u32 a, u16 v) {
  asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory");
}
__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void sts128f(u32 a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
// Interleaved RoPE of the pair (e, o) = dims (2p, 2p + 1) with c = cos[p], s = sin[p].
#define ROTE(e, o, c, s) ((e) * (c) - (o) * (s))
#define ROTO(e, o, c, s) ((e) * (s) + (o) * (c))
// pq = p / page, pr = p % page via the reciprocal ipg = 1 / page, with a one-step correction.
__device__ __forceinline__ void pdiv(int p, int page, float ipg, int& pq, int& pr) {
  pq = __float2int_rz((float)p * ipg);
  pr = p - pq * page;
  if (pr < 0) {
    --pq;
    pr += page;
  } else if (pr >= page) {
    ++pq;
    pr -= page;
  }
}

// Arguments as for vsb, except that page is the page size itself.
extern "C" __global__ void __launch_bounds__(NT, 1)
sbv(const u16* __restrict__ qkv, int rowstride, const int* __restrict__ seq_lens, const i64* __restrict__ cache_loc,
    const int* __restrict__ pt, int pstride, u8* kc, u8* vc,
    const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
    const float* __restrict__ cs, u16* __restrict__ out, int page, int window, float qk_factor, float sm_scale)
{
  extern __shared__ __align__(128) u8 smem[];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, qj = (blockIdx.x / CS) & 7, bq = blockIdx.x / (8 * CS);
  const int seq = max(ldg_nc(seq_lens + bq) - 8, 0);
  const u32 sb = smem_u32(smem), bar = sb + OFF_BAR;
  // Merge mbarrier: one arrival plus RX_BYTES from the 16 senders; published by the cluster arrive,
  // matched by the cl_wait before the first remote store.
  if (t == 0) {
    mbar_init(bar, 1);
    mbar_arrive_expect(bar, RX_BYTES);
    fence_mbar_init();
  }
  cl_arrive_relaxed();
  const int rank = (int)cl_rank();
  const int h = warp >> 2, qt = warp & 3, g = lane >> 2, q = lane & 3;
  // Query of token qj, head 8*h + g, dims 16*q .. 16*q + 15; the K/V scales; gate dims 2*lane, 2*lane + 1 of
  // query head rank (used by warp 0).
  const uint4 qa = ldg_nc4(qkv + (bq * 8 + qj) * rowstride + (8 * h + g) * 64 + 16 * q),
              qb = ldg_nc4(qkv + (bq * 8 + qj) * rowstride + (8 * h + g) * 64 + 16 * q + 8);
  const float ks = ldg_ncf(ks_ptr), vs = ldg_ncf(vs_ptr);
  const u32 gw = ldg_nc32(qkv + (bq * 8 + qj) * rowstride + 1280 + 64 * rank + 2 * lane);
  // Token qj's window: n cached keys from lo, then new keys 0..qj (n + qj + 1 keys). This rank takes keys
  // [rank*cpr, rend); this warp the 32 keys from base, cnt of them valid.
  const int lo = max(seq + qj - window + 1, 0), n = seq - lo;
  const int cpr = ((((n + qj + 1 + CS - 1) / CS) + 31) >> 5) << 5;
  const int rend = min(rank * cpr + cpr, n + qj + 1), base = rank * cpr + 32 * qt;
  const int cnt = min(max(rend - base, 0), 32);
  // Lane i resolves cached key base + i to (page entry ent, offset pr).
  int ent = 0, pr = 0;
  {
    const int i = base + lane;
    if (lane < cnt && i < n) {
      int pq;
      pdiv(lo + i, page, rcpf((float)page), pq, pr);
      ent = ldg_nc(pt + (i64)bq * pstride + pq);
    }
  }
  // Query RMSNorm (weightless, eps 1e-5, over the quad) and interleaved RoPE with BF16 rounding after each,
  // then E4M3: qf holds the 16 dims as the B fragment of the QK MMA.
  u32 qf[4];
  {
    const u32 wv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const float* cq = cs + (i64)(seq + qj) * 64 + 8 * q;
    const uint4 ca = ldg_nc4(cq), cb = ldg_nc4(cq + 4), sa = ldg_nc4(cq + 32), sb4 = ldg_nc4(cq + 36);
    const float cv[8] = {__uint_as_float(ca.x), __uint_as_float(ca.y), __uint_as_float(ca.z), __uint_as_float(ca.w),
      __uint_as_float(cb.x), __uint_as_float(cb.y), __uint_as_float(cb.z), __uint_as_float(cb.w)};
    const float sv[8] = {__uint_as_float(sa.x), __uint_as_float(sa.y), __uint_as_float(sa.z), __uint_as_float(sa.w),
      __uint_as_float(sb4.x), __uint_as_float(sb4.y), __uint_as_float(sb4.z), __uint_as_float(sb4.w)};
    float ss0 = 0.f, ss1 = 0.f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float e = bf2f(wv[p] & 0xffff), o = bf2f(wv[p] >> 16);
      if (p & 1) ss1 = fmaf(e, e, fmaf(o, o, ss1));
      else ss0 = fmaf(e, e, fmaf(o, o, ss0));
    }
    float ss = ss0 + ss1;
    ss += __shfl_xor_sync(~0u, ss, 1);
    ss += __shfl_xor_sync(~0u, ss, 2);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      float e = bf2f(wv[p] & 0xffff) * sc, o = bf2f(wv[p] >> 16) * sc;
      round_bf16_pair(e, o);
      float re = ROTE(e, o, cv[p], sv[p]), ro = ROTO(e, o, cv[p], sv[p]);
      round_bf16_pair(re, ro);
      const u32 f = to_e4m3x2(re, ro);
      if (p & 1) qf[p >> 1] |= f << 16;
      else qf[p >> 1] = f;
    }
  }
  // Cached K/V of the warp's subtile: lane = (key 4*j + (lane >> 3), K/V by bit 2, 16-byte chunk lane & 3 of
  // head h). V rows without a key are zeroed (P is 0 there, but stale bytes could be NaN), except rows that
  // receive a new key below.
  const u32 sK = sb + OFF_K + warp * KT_BYTES, sV = sb + OFF_V + warp * VT_BYTES;
  {
    const int sl = ent * page + pr, half = (lane >> 2) & 1, pc = lane & 3;
    const u8* cb = (half ? vc : kc) + 64 * h + 16 * pc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int kj = 4 * j + (lane >> 3);
      const int sj = __shfl_sync(~0u, sl, kj);
      const int wi = base + kj;
      if (kj < cnt && wi < n) cp16(half ? sV + kj * VRS + 16 * pc : sK + kj * 64 + 16 * pc, cb + (i64)sj * 128);
      else if (half && !(kj < cnt && wi >= n)) sts128(sV + kj * VRS + 16 * pc, 0u, 0u, 0u, 0u);
    }
    cp_commit();
  }

  // New keys and values, when this rank's range contains some (CTA-uniform condition). The head's 4 warps
  // handle new token j = 2*qt + (lane >> 4), dims 4*pc .. 4*pc + 3: K RMSNorm (16 lanes) and RoPE with BF16
  // rounding, K / k_scale and V / v_scale rounded to BF16, E4M3. Causal keys j <= qj in the range go into the
  // owning warp's tiles; token qj itself is also stored to the cache at cache_loc (slot 0 skipped), so each
  // new token is stored once, by its own cluster. Named barrier 3 + h: the head's warps write each other's tiles.
  const int cbeg = rank * cpr;
  if (rend > n && cbeg < n + qj + 1) {
    const int j = 2 * qt + (lane >> 4), pc = lane & 15, wi = n + j;
    const u16* nkv = qkv + (bq * 8 + j) * rowstride;
    const u64 ka = (u64)ldg_nc64((const i64*)(nkv + 1024 + 64 * h + 4 * pc));
    const u64 va = (u64)ldg_nc64((const i64*)(nkv + 1152 + 64 * h + 4 * pc));
    const u64 fc = (u64)ldg_nc64((const i64*)(cs + (i64)(seq + j) * 64 + 2 * pc)),
              fs = (u64)ldg_nc64((const i64*)(cs + (i64)(seq + j) * 64 + 32 + 2 * pc));
    const u32 kw[2] = {(u32)ka, (u32)(ka >> 32)}, vw[2] = {(u32)va, (u32)(va >> 32)};
    const float fcv[2] = {__uint_as_float((u32)fc), __uint_as_float((u32)(fc >> 32))},
                fsv[2] = {__uint_as_float((u32)fs), __uint_as_float((u32)(fs >> 32))};
    float ss = 0.f;
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
      const float e = bf2f(kw[z] & 0xffff), o = bf2f(kw[z] >> 16);
      ss = fmaf(e, e, fmaf(o, o, ss));
    }
    #pragma unroll
    for (int m = 1; m < 16; m *= 2) ss += __shfl_xor_sync(~0u, ss, m);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    u32 k8 = 0, v8 = 0;
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
      float e = bf2f(kw[z] & 0xffff) * sc, o = bf2f(kw[z] >> 16) * sc;
      round_bf16_pair(e, o);
      float ke = ROTE(e, o, fcv[z], fsv[z]), ko = ROTO(e, o, fcv[z], fsv[z]);
      round_bf16_pair(ke, ko);
      k8 |= (u32)to_e4m3x2(round_bf16(ke / ks), round_bf16(ko / ks)) << (16 * z);
      v8 |= (u32)to_e4m3x2(round_bf16(bf2f(vw[z] & 0xffff) / vs), round_bf16(bf2f(vw[z] >> 16) / vs)) << (16 * z);
    }
    if (j <= qj && wi >= cbeg && wi < rend) {
      const int wkn = (wi - cbeg) >> 5, jn = (wi - cbeg) & 31, wt = 4 * h + wkn;
      *(u32*)(smem + OFF_K + wt * KT_BYTES + jn * 64 + 4 * pc) = k8;
      *(u32*)(smem + OFF_V + wt * VT_BYTES + jn * VRS + 4 * pc) = v8;
      if (j == qj) {
        const i64 loc = ldg_nc64(cache_loc + bq * 8 + j);
        if (loc != 0) {
          *(u32*)(kc + (loc * 2 + h) * 64 + 4 * pc) = k8;
          *(u32*)(vc + (loc * 2 + h) * 64 + 4 * pc) = v8;
        }
      }
    }
    bar_sync(3 + h, 128);
  }
  float sg0 = 0.f, sg1 = 0.f;
  if (warp == 0) {
    sg0 = rcpf(1.f + __expf(-bf2f(gw & 0xffff)));
    sg1 = rcpf(1.f + __expf(-bf2f(gw >> 16)));
  }
  // Softmax scale in base 2: sm_scale * qk_factor * k_scale * log2(e).
  const float scl = sm_scale * qk_factor * ks * 1.4426950408889634f;
  cp_wait<0>();
  __syncwarp();
  float o[4][4], ls[2], m0, m1;
  #pragma unroll
  for (int tt = 0; tt < 4; ++tt) o[tt][0] = o[tt][1] = o[tt][2] = o[tt][3] = 0.f;
  ls[0] = ls[1] = 0.f;
  {
    // S^T = K Q^T for the warp's 32 keys in two 16-key halves kt: A = 16 keys x 32 dims of K, B = Q, two k32
    // MMAs over the 64 dims (K and Q fragments use the same dim order). c[0..1]: key 16*kt + g, query heads
    // 2*q, 2*q + 1; c[2..3]: key + 8. The key range already applies the window and causal bounds, so only
    // keys past cnt are masked.
    float s[2][4];
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint4 k0 = lds128(sK + (16 * kt + g) * 64 + 16 * q), k1 = lds128(sK + (16 * kt + g + 8) * 64 + 16 * q);
      float c[4] = {0.f, 0.f, 0.f, 0.f};
      mma_fp8(c, k0.x, k1.x, k0.y, k1.y, qf[0], qf[1]);
      mma_fp8(c, k0.z, k1.z, k0.w, k1.w, qf[2], qf[3]);
      const int j0 = 16 * kt + g, j1 = j0 + 8;
      s[kt][0] = j0 < cnt ? c[0] * scl : NEG_INF;
      s[kt][1] = j0 < cnt ? c[1] * scl : NEG_INF;
      s[kt][2] = j1 < cnt ? c[2] * scl : NEG_INF;
      s[kt][3] = j1 < cnt ? c[3] * scl : NEG_INF;
    }
    // Softmax over the warp's 32 keys (one block, no rescaling): max per query head over the keys
    // (lanes g, XOR 4/8/16), then P = 2^(s - m + 15) <= 2^15, within FP16 range.
    m0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
    m1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
    #pragma unroll
    for (int m = 4; m < 32; m <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, m));
      m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, m));
    }
    const float b0 = (m0 == NEG_INF ? 0.f : m0) - 15.f, b1 = (m1 == NEG_INF ? 0.f : m1) - 15.f;
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const float p0 = ex2(s[kt][0] - b0), p1 = ex2(s[kt][1] - b1);
      const float p2 = ex2(s[kt][2] - b0), p3 = ex2(s[kt][3] - b1);
      // As in FA3's softmax, sum FP32 P before converting P for the PV product.
      ls[0] += p0 + p2;
      ls[1] += p1 + p3;
      // FP16 P, transposed from the S^T accumulator layout into the B fragment (keys x heads) of the PV MMA.
      const u32 pb0 = movt(pack_f16(p0, p1));
      const u32 pb1 = movt(pack_f16(p2, p3));
      // O^T += V^T P^T: A = V^T (16 dims x 16 keys) from E4M3 rows 2*q, 2*q + 1, +8, +9 (bytes 8*g .. 8*g + 7)
      // interleaved by byte_perm and widened to FP16. o[t] gets dims 8*g + 2*t (c[0..1]) and 8*g + 2*t + 1
      // (c[2..3]) for query heads 2*q, 2*q + 1.
      const u32 vu = sV + (16 * kt + 2 * q) * VRS + 8 * g;
      const uint2 A = lds64(vu), B = lds64(vu + VRS), C = lds64(vu + 8 * VRS), D = lds64(vu + 9 * VRS);
      #pragma unroll
      for (int hw = 0; hw < 2; ++hw) {
        const u32 wa = hw ? A.y : A.x, wb = hw ? B.y : B.x, wc = hw ? C.y : C.x, wd = hw ? D.y : D.x;
        const u32 x0 = __byte_perm(wa, wb, 0x5140), x1 = __byte_perm(wa, wb, 0x7362);
        const u32 y0 = __byte_perm(wc, wd, 0x5140), y1 = __byte_perm(wc, wd, 0x7362);
        mma_f16f(o[2 * hw], unpack_lo(x0), unpack_hi(x0), unpack_lo(y0), unpack_hi(y0), pb0, pb1);
        mma_f16f(o[2 * hw + 1], unpack_lo(x1), unpack_hi(x1), unpack_lo(y1), unpack_hi(y1), pb0, pb1);
      }
    }
    // g=lane>>2 owns four keys; XOR4/8/16 combines 32 keys per head.
    #pragma unroll
    for (int m = 4; m < 32; m <<= 1) {
      ls[0] += __shfl_xor_sync(~0u, ls[0], m);
      ls[1] += __shfl_xor_sync(~0u, ls[1], m);
    }
  }
  // Merge the head's 4 warps. Each warp writes its unnormalized FP32 O over its own K tile (row = query head,
  // 16-byte chunks swizzled by sw) and lane g == 0 writes (m0, m1, l0, l1) to OFF_ML.
  __syncwarp();
  {
    const int sw = (q & 1) | ((q & 2) << 1);
    const u32 p0 = sK + (2 * q) * 256, p1 = p0 + 256;
    sts128f(p0 + 16 * ((2 * g) ^ sw), o[0][0], o[0][2], o[1][0], o[1][2]);
    sts128f(p0 + 16 * ((2 * g + 1) ^ sw), o[2][0], o[2][2], o[3][0], o[3][2]);
    sts128f(p1 + 16 * ((2 * g) ^ sw), o[0][1], o[0][3], o[1][1], o[1][3]);
    sts128f(p1 + 16 * ((2 * g + 1) ^ sw), o[2][1], o[2][3], o[3][1], o[3][3]);
    if (g == 0) sts128f(sb + OFF_ML + warp * 64 + 16 * q, m0, m1, ls[0], ls[1]);
  }
  bar_sync(1 + h, 128);
  // Thread ii of the head's 128 threads combines query head hh (8*h + hh overall), dims 4*dq .. 4*dq + 3,
  // over the 4 warps with weights 2^(m_j - M): unnormalized O and denominator L.
  const int ii = 32 * qt + lane, hh = ii >> 4, dq = ii & 15;
  float M = NEG_INF, L = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  {
    const int swh = ((hh >> 1) & 1) | (((hh >> 1) & 2) << 1);
    float mj[4], lj[4];
    uint4 vj[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int wj = 4 * h + j;
      vj[j] = lds128(sb + OFF_K + wj * KT_BYTES + hh * 256 + 16 * (dq ^ swh));
      const uint4 ml = lds128(sb + OFF_ML + wj * 64 + 16 * (hh >> 1));
      mj[j] = __uint_as_float((hh & 1) ? ml.y : ml.x);
      lj[j] = __uint_as_float((hh & 1) ? ml.w : ml.z);
      M = fmaxf(M, mj[j]);
    }
    const float Mu = M == NEG_INF ? 0.f : M;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float w = ex2(mj[j] - Mu);
      L = fmaf(w, lj[j], L);
      a0 = fmaf(w, __uint_as_float(vj[j].x), a0);
      a1 = fmaf(w, __uint_as_float(vj[j].y), a1);
      a2 = fmaf(w, __uint_as_float(vj[j].z), a2);
      a3 = fmaf(w, __uint_as_float(vj[j].w), a3);
    }
  }
  cl_wait();   // every CTA's mbarrier is initialised (arrived at the start; returns at once)
  // Cluster merge, send side: the partial for query head R = 8*h + hh (FP32 O, max M, denominator L) goes to
  // rank R's OFF_X / OFF_XML slot for this rank, completing bytes on rank R's mbarrier.
  {
    const int R = 8 * h + hh;
    const u32 rb = cl_map(bar, R);
    st_async4(cl_map(sb + OFF_X + rank * 256 + 16 * dq, R), rb, a0, a1, a2, a3);
    if (dq == 0) st_async2(cl_map(sb + OFF_XML + rank * 8, R), rb, M, L);
  }
  // Receive side (warp 0): wait for all 16 senders, combine with weights 2^(m_z - max), divide by the summed
  // denominator and apply the V scale; lane holds dims 2*lane, 2*lane + 1 of query head rank. Then BF16
  // rounding, weightless RMSNorm over the 64 dims, times sigmoid(gate), BF16 store.
  if (warp == 0) {
    while (!mbar_try(bar, 0)) { }
    float mz = NEG_INF, lz = 0.f;
    if (lane < CS) {
      const uint2 ml = lds64(sb + OFF_XML + 8 * lane);
      mz = __uint_as_float(ml.x);
      lz = __uint_as_float(ml.y);
    }
    float mxm = mz;
    #pragma unroll
    for (int m = 16; m; m >>= 1) mxm = fmaxf(mxm, __shfl_xor_sync(~0u, mxm, m));
    const float mu = mxm == NEG_INF ? 0.f : mxm;
    const float wz = lane < CS ? ex2(mz - mu) : 0.f;
    float den = lz * wz;
    #pragma unroll
    for (int m = 16; m; m >>= 1) den += __shfl_xor_sync(~0u, den, m);
    float o0 = 0.f, o1 = 0.f;
    #pragma unroll
    for (int z = 0; z < CS; ++z) {
      const float w = __shfl_sync(~0u, wz, z);
      const uint2 x = lds64(sb + OFF_X + z * 256 + 8 * lane);
      o0 = fmaf(w, __uint_as_float(x.x), o0);
      o1 = fmaf(w, __uint_as_float(x.y), o1);
    }
    const float sc = vs * rcpf(den);
    o0 *= sc;
    o1 *= sc;
    round_bf16_pair(o0, o1);  // FA3 BF16 attention output into norm-gate
    float s2 = o0 * o0 + o1 * o1;
    #pragma unroll
    for (int m = 16; m; m >>= 1) s2 += __shfl_xor_sync(~0u, s2, m);
    const float rs = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
    ((u32*)out)[(bq * 8 + qj) * 512 + rank * 32 + lane] = pack_bf16(o0 * rs * sg0, o1 * rs * sg1);
  }
}
'''
# Largest batch of each VSB build -> (cluster size CS, keys per rank KPR, rank 0 keys FIRST, extra rows EXTRA).
# The ranks cover the 2047 cached keys of the window, the last rank also the 8 new tokens. Each build runs all
# b x CS clusters on 132 SMs. With FP32 partials the CS 7 build needs 122 KB of shared memory per CTA.
# Batches above 32 stay on FA3.
_CFG = {16: (12, 192, 128, 0), 32: (7, 320, 320, 0)}
_SBV_B = frozenset((1, 2, 3))  # batches on SBV (where its 8 x B clusters fit at once; VSB from 4)


def _cfg(b):
    """The _CFG entry of the smallest VSB build whose largest batch is at least b."""
    return _CFG[min(k for k in _CFG if k >= b)]


# Loaded modules and launch data, keyed by device index and build (see _fn and _fn1).
_MODS = {}


def _compile(src):
    """Compile CUDA source with NVRTC for sm_90a and return the cubin bytes."""
    err, prog = _nvrtc.nvrtcCreateProgram(src.encode(), b"muse_spark_sliding_attn.cu", 0, [], [])
    if err != _nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError("nvrtcCreateProgram failed: %s" % err)
    try:
        opts = [b"--std=c++17", b"-arch=sm_90a"]
        err, = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != _nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, n = _nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * n
            _nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("nvrtc: %s" % log.decode(errors="replace")[-2000:])
        err, n = _nvrtc.nvrtcGetCUBINSize(prog)
        if err != _nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError("nvrtcGetCUBINSize failed: %s" % err)
        cubin = b" " * n
        err, = _nvrtc.nvrtcGetCUBIN(prog, cubin)
        if err != _nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError("nvrtcGetCUBIN failed: %s" % err)
        return cubin
    finally:
        _nvrtc.nvrtcDestroyProgram(prog)


def _check(err, what):
    """Raise RuntimeError unless a CUDA driver call returned CUDA_SUCCESS."""
    if err != _cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError("%s failed: %s" % (what, err))


def _fn(dev_index, b):
    """Load (once per device and build) the VSB build for batch b; returns (module, function, CS, smem bytes)."""
    cs, kpr, first, extra = _cfg(b)
    key = (dev_index, cs, kpr, first, extra)
    f = _MODS.get(key)
    if f is None:
        torch.zeros(1, device=torch.device("cuda", dev_index))  # primary context current
        defs = "#define CS %d\n#define KPR %d\n#define FIRST %d\n#define EXTRA %d\n" % (cs, kpr, first, extra)
        err, mod = _cu.cuModuleLoadData(_compile(defs + _SRC))
        _check(err, "cuModuleLoadData")
        err, fn = _cu.cuModuleGetFunction(mod, b"vsb")
        _check(err, "cuModuleGetFunction")
        # SMEM_BYTES of _SRC: K and V (KBYTES each), the 8 KB Q/V^T tile, CS x RPR rows of 256 + 8 merge bytes,
        # and the mbarrier.
        kb = ((kpr + extra) * 128 + 1023) & ~1023
        smem = 2 * kb + 8192 + cs * ((128 + cs - 1) // cs) * 264 + 16
        A = _cu.CUfunction_attribute
        for attr, value in ((A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem),
                            (A.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)):
            err, = _cu.cuFuncSetAttribute(fn, attr, value)
            _check(err, "cuFuncSetAttribute")
        f = _MODS[key] = (mod, int(fn), cs, smem)
    return f


def _fn1(dev_index, b):
    """SBV launch data (module, function, 16, smem bytes) for batch b, or False if its clusters cannot all fit.

    SBV is used only when all 8 * b of its 16-CTA clusters can be resident at once; otherwise the batch runs on VSB.
    The result is cached per device and batch.
    """
    f = _MODS.get((dev_index, "sbv", b))
    if f is None:
        m = _MODS.get((dev_index, "sbv"))
        if m is None:
            torch.zeros(1, device=torch.device("cuda", dev_index))
            err, mod = _cu.cuModuleLoadData(_compile(_SRC1))
            _check(err, "cuModuleLoadData")
            err, fn = _cu.cuModuleGetFunction(mod, b"sbv")
            _check(err, "cuModuleGetFunction")
            A = _cu.CUfunction_attribute
            # 41616 = SMEM_BYTES of _SRC1.
            for attr, value in ((A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 41616),
                                (A.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)):
                err, = _cu.cuFuncSetAttribute(fn, attr, value)
                _check(err, "cuFuncSetAttribute")
            m = _MODS[(dev_index, "sbv")] = (mod, fn)
        # Ask the driver how many 16-CTA clusters of this launch shape can be co-resident.
        lc = _cu.CUlaunchConfig()
        lc.gridDimX, lc.gridDimY, lc.gridDimZ = 128 * b, 1, 1
        lc.blockDimX, lc.blockDimY, lc.blockDimZ = 256, 1, 1
        lc.sharedMemBytes = 41616
        at = _cu.CUlaunchAttribute()
        at.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = 16, 1, 1
        lc.attrs = [at]
        lc.numAttrs = 1
        err, active = _cu.cuOccupancyMaxActiveClusters(m[1], lc)
        ok = err == _cu.CUresult.CUDA_SUCCESS and int(active) >= 8 * b
        f = _MODS[(dev_index, "sbv", b)] = (m[0], int(m[1]), 16, 41616) if ok else False
    return f


def _sbv(cfg, index):
    """SBV launch data for cfg's batch if that batch runs on SBV, else a false value."""
    b = int(cfg["batch"])
    return b in _SBV_B and _fn1(index, b)


def _launch(fn, grid, cs, smem, stream, args, balance=False):
    """Launch fn with grid x 256 threads in clusters of cs CTAs and smem bytes of dynamic shared memory.

    Python floats are passed as float, ints as int and anything else (tensors) as its data pointer.
    """
    vals, types = [], []
    for a in args:
        if isinstance(a, float):
            vals.append(a); types.append(ctypes.c_float)
        elif isinstance(a, int):
            vals.append(a); types.append(ctypes.c_int)
        else:
            vals.append(a.data_ptr()); types.append(ctypes.c_void_p)
    lc = _cu.CUlaunchConfig()
    lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
    lc.blockDimX, lc.blockDimY, lc.blockDimZ = 256, 1, 1
    lc.sharedMemBytes = smem
    lc.hStream = _cu.CUstream(stream)
    at = _cu.CUlaunchAttribute()
    at.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cs, 1, 1
    lc.attrs = [at]
    if balance:  # SBV: spread the 8 clusters over the GPCs
        hint = _cu.CUlaunchAttribute()
        hint.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        hint.value.clusterSchedulingPolicyPreference = _cu.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        lc.attrs = [at, hint]
    lc.numAttrs = len(lc.attrs)
    err, = _cu.cuLaunchKernelEx(lc, _cu.CUfunction(fn), (tuple(vals), tuple(types)), 0)
    _check(err, "cuLaunchKernelEx")


def _contract(cfg):
    """True for the shapes both kernels are written for: 16 query / 2 KV heads of dim 64, page 1, window 2048."""
    return (int(cfg["q_len"]) == 8 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and cfg["page_size"] == 1 and cfg["window"] == 2048 and 1 <= cfg["batch"] <= 32)


def prepare(cfg, device):
    """Outside graph capture: compile and load the module of cfg's batch. Errors are raised as RuntimeError."""
    if not _contract(cfg):
        raise RuntimeError("muse_spark_sliding_attn_kernels: sliding verify blocks (q_len 8, page 1, window 2048) only")
    dev = torch.device(device)
    try:
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        if not _sbv(cfg, index):
            _fn(index, int(cfg["batch"]))
    except (ImportError, OSError, RuntimeError):
        raise
    except Exception as error:
        raise RuntimeError("muse_spark_sliding_attn_kernels.prepare: %r" % (error,)) from error


def kernel_fn(data):
    """Gated attention output [8B, 1024] (BF16) of one sliding layer's verify block; stores the block's K/V.

    Runs SBV when cfg's batch is in _SBV_B and its clusters fit, otherwise VSB. Call prepare() first.
    """
    cfg = data["config"]
    b = int(cfg["batch"])
    qkv = data["qkv"]
    dev = qkv.device
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    pt = data["page_table"]
    out = torch.empty((b * 8, 1024), device=dev, dtype=torch.bfloat16)
    f = _sbv(cfg, index)
    if f:
        _, fn, cs, smem = f
        # SBV takes the page size (1) where VSB takes its log2 (0); the window is 2048 for both.
        _launch(fn, 128 * b, cs, smem, torch.cuda.current_stream(dev).cuda_stream,
                (qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], pt, pt.stride(0), data["k_cache"], data["v_cache"],
                 data["k_scale"], data["v_scale"], data["cos_sin"], out, 1, 2048, float(cfg["qk_scale_factor"]),
                 float(cfg["sm_scale"])), balance=True)
        return out
    _, fn, cs, smem = _fn(index, b)
    _launch(fn, b * cs, cs, smem, torch.cuda.current_stream(dev).cuda_stream,
            (qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], pt, pt.stride(0), data["k_cache"],
             data["v_cache"], data["k_scale"], data["v_scale"], data["cos_sin"], out, 0, 2048,
             float(cfg["qk_scale_factor"]), float(cfg["sm_scale"])))
    return out
