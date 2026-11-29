// Muse Spark 8-token speculative-verify attention for SM90 (FP8 KV cache, head dim 64, 8 query heads per KV head).
// What the kernels fuse and which family (fv, vr) runs when: verify_attention.py.

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "sm90_ptx.cuh"

#include <type_traits>


struct P {
  const __nv_bfloat16* qkv; const long long* cloc; const float* invf;
  uint8_t* kc; uint8_t* vc; const int* pt; const int* kvlen;
  const float* ks; const float* vs; float* op; float* lp;
  int pt_stride, HQ, HKV, page, window, nsplit, L; float sl2, qsf;
  int B;
};
struct SP { __nv_bfloat16* out; unsigned* cnt; };   // fv's output and merge counters (kept out of P)
__device__ __forceinline__ float4 gate_sig(uint2 g) {
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
  return make_float4(__fdividef(1.f, 1.f + __expf(-g0.x)), __fdividef(1.f, 1.f + __expf(-g0.y)),
                     __fdividef(1.f, 1.f + __expf(-g1.x)), __fdividef(1.f, 1.f + __expf(-g1.y)));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
// no src-size operand: the zero-fill form issues markedly slower, so interior tiles use this one
__device__ __forceinline__ void cp16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void bf8(uint4 u, float* x) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
__device__ __forceinline__ float rnd16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// stock's cos_sin_cache, so RoPE matches stock bit for bit; set by bd_set_cst() before capture
__device__ const float* g_bd_cst = nullptr;
__device__ int g_bd_cst_rows = 0;
__device__ __forceinline__ void bd_rope(int pos, int i, float invf_t, float* sn, float* cs) {
  const float* t = g_bd_cst;
  if (t != nullptr && pos < g_bd_cst_rows) { *cs = __ldg(t + (size_t)pos * 64 + i); *sn = __ldg(t + (size_t)pos * 64 + 32 + i); }
  else sincosf((float)pos * invf_t, sn, cs);
}

// K smem row: 128B (both heads). phys chunk = chunk ^ ((key&1)<<2)
// V smem row: phys chunk = chunk ^ (((key>>1)&3)<<1)

__device__ __forceinline__ void wg_qks(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : ACC16(d, 0), ACC16(d, 16) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint64_t mkdesc64(uint32_t saddr) {  // SW64 K-major, SBO 512
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_pv72f8(float* d, const uint32_t* a, uint64_t desc, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : ACC16(d, 0), ACC16(d, 16), ACC4(d, 32) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void fence36(float* d) {
#pragma unroll
  for (int i = 0; i < 36; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence32(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// SW128 smem matrix descriptor (LBO unused, SBO = 1024 B between 8-row groups)
__device__ __forceinline__ uint2 ld8(const __nv_bfloat16* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void bf4(uint2 u, float* x) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]); x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}
__device__ __forceinline__ int swz(int key, int chunk) { return key * 128 + ((chunk ^ (key & 7)) << 4); }

__device__ __forceinline__ void mb_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }

// ---------------- fv: full-layer verify (q_len 8), flat key partition, 2 CTAs/SM ----------------
//   384 threads = 2 consumer warpgroups (one per KV head of the pair, M = 64 rows = 8 tokens x 8 heads) + 1 producer
//   warpgroup (setmaxnreg 32 / 104); grid = (2 CTAs/SM x SMs) / pairs, CTA c takes keys [cT/G, (c+1)T/G) of all requests'
//   keys laid end to end (segments = the requests it touches); producers gather whole 128-B K/V cache rows (cp.async,
//   SW128) into a 4-stage ring handed over with mbarriers (the ring continues across segments); consumers: e4m3 q in
//   smem (SS FP8 QK^T wgmma), V -> FP8 V^T (+ ones rows: the PV wgmma also gives the row sums), RS FP8 PV wgmma;
//   each segment's partial is red.added into the request's fp32 workspace rows at a fixed reference; the last CTA of a
//   request finishes rmsnorm * sigmoid(gate) and re-zeroes the rows.
#define FV_PREG 32
#define FV_CREG 104
#define FV_UNR 2
#define FV_SEGK 600
#define FV_NT 384
#define FV_ST 4
#define FV_MAXSEG 64
#define FV_OK 0
#define FV_OV (FV_ST * 8192)
#define FV_OVT (2 * FV_ST * 8192)
#define FV_OQ (FV_OVT + 4 * 4608)
#define FV_OSTK (FV_OQ + 8192)
#define FV_OSTV (FV_OSTK + 1024)
#define FV_OMB (FV_OSTV + 1024)
#define FV_OSEG (FV_OMB + 64)
#define FV_OCUM (FV_OSEG + FV_MAXSEG * 16)
#define FV_OMISC (FV_OCUM + (FV_MAXSEG + 2) * 4)
#define FV_SMEM (FV_OMISC + 64)

__device__ __forceinline__ void fv_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n FV_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra FV_W;\n}"
               :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void fv_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __noinline__ void fv_patch(uint8_t* smem, int t0, int seq, int e0, int wt, int h, int st) {
  const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
  if (wt < (nhi - nlo) * 8) {
    const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
    const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? FV_OSTV : FV_OSTK) + (pos - seq) * 128 + chh * 16);
    *reinterpret_cast<uint4*>(smem + (kv ? FV_OV : FV_OK) + st * 8192 + swz(rr, chh)) = v;
  }
}
// q of request b, head h: rmsnorm, e4m3 (unit-RMS; scores scaled after QK^T), SW64 K-major rows 8j + head (out of line)
__device__ __forceinline__ void fv_qbuild(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int mt, const int r, const int c) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int j = 2 * mt + hh;
      const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
      float x[16];
#pragma unroll
      for (int qq = 0; qq < 4; qq++) bf4(ld8(src + 16 * qq), x + 4 * qq);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const int row = 16 * mt + r + 8 * hh;
      uint8_t* qrow = smem + FV_OQ + h * 4096 + row * 64 + 4 * c;
#pragma unroll
      for (int qq = 0; qq < 4; qq++)
        *reinterpret_cast<uint32_t*>(qrow + ((qq ^ ((row >> 1) & 3)) << 4)) =
            fp8x4(x[4 * qq] * rinv, x[4 * qq + 1] * rinv, x[4 * qq + 2] * rinv, x[4 * qq + 3] * rinv);
    }
}
// the block's new keys / values of head h -> the stash (and, by the CTA holding the last key, the cache) (out of line)
__device__ __forceinline__ void fv_stash(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int wt, const bool wcache,
                                      const float ksc, const float vsc) {
  constexpr int L = 8;
  const int QS = (2 * p.HQ + 2 * p.HKV) * 64, HKV = p.HKV, ROWB = HKV * 64;
    if (wt < 64) {
      const int tok = wt >> 3, part = wt & 7;
      const long tb = (long)(b * L + tok) * QS;
      float x[8], y[8];
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * part), x);
      bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * part), y);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; i++) x[i] = rnd16(x[i] * rinv);  // stock rounds the normed row to bf16 before the FP8 cast
      const float ik = 1.f / ksc, iv = 1.f / vsc;
      uint2 nk, nv;
      nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
      nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
      *reinterpret_cast<uint2*>(smem + FV_OSTK + tok * 128 + h * 64 + 8 * part) = nk;
      *reinterpret_cast<uint2*>(smem + FV_OSTV + tok * 128 + h * 64 + 8 * part) = nv;
      if (wcache) {   // the CTA holding the request's last key writes the new rows to the cache (nobody reads them)
        const long off = (long)p.cloc[b * L + tok] * ROWB + kvh * 64 + 8 * part;
        *reinterpret_cast<uint2*>(p.kc + off) = nk;
        *reinterpret_cast<uint2*>(p.vc + off) = nv;
      }
    }
}
#define FV_GCNT 4000   // sp.cnt[4000 + 2 hp] arrivals, [4001 + 2 hp] epoch (the per-request tickets use cnt[grp], grp < 2048)
// cooperative finalize: once every CTA of KV pair hp has merged all its segments (a
// pair-wide barrier: arrival counter reset by the last arriver, which then bumps an epoch the others wait on; the grid
// is exactly the resident CTAs), each CTA finalizes its own slice of the pair's B * 128 rows (no per-request tickets)
__device__ __forceinline__ void fv_fin_coop(const P& p, const SP& sp, const int B, const int hp, const int tid, const int ep) {
  constexpr int L = 8, M = 64;
  const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64, pairs = HKV >> 1;
  const int G = gridDim.x, cta = blockIdx.x;
  int* gc = reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 2 * hp;
  fv_bar(3, 256);   // every consumer thread's reds issued
  if (tid == 0) {   // (no fence: bar.sync + the acq_rel arrival order the reds)
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
    if (old + 1 == G) {
      gc[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(gc + 1), "r"(ep + 1) : "memory");
    } else {
      int v;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(gc + 1) : "memory");
        if (v != ep) break;
        __nanosleep(32);
      }
    }
  }
  fv_bar(3, 256);
  const int rows = B * 2 * M, R = (rows + G - 1) / G;
  const int r_lo = cta * R, r_hi = min(rows, r_lo + R);
  const int d4 = tid & 15;
  for (int rb = r_lo; rb < r_hi; rb += 16) {   // (trip count uniform over the CTA: the shuffles below)
    const int rg = rb + (tid >> 4);
    const bool act = rg < r_hi;
    const int b = act ? rg >> 7 : 0, rr = rg & 127, grp = b * pairs + hp;
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
    const int h2 = rr >> 6, mm = rr & 63, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
    float4 a = act ? __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float lv = act ? __ldcg(lac + rr) : 0.f;
    const uint2 graw = act ? *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4) : make_uint2(0u, 0u);
    const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
    a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
    for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float4 sg2 = gate_sig(graw);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
    uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
    if (act) {
      *reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
      __stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
      if (d4 == 0) __stcg(lac + rr, 0.f);
    }
  }
}
template <bool PG1>
__global__ void __launch_bounds__(FV_NT, 2) fv_kernel(P p, SP sp) {
  extern __shared__ __align__(1024) uint8_t fv_smem_raw[];
  uint8_t* smem = fv_smem_raw + ((1024u - (su32(fv_smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = __shfl_sync(0xffffffffu, su32(smem), 0);
  const uint32_t mbf = sbase + FV_OMB, mbe = mbf + 8 * FV_ST;
  int* seg = reinterpret_cast<int*>(smem + FV_OSEG);
  int* cum = reinterpret_cast<int*>(smem + FV_OCUM);
  int* misc = reinterpret_cast<int*>(smem + FV_OMISC);
  const int tid = threadIdx.x, lane = tid & 31;
  const int wi = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wgi = wi >> 2;   // 0, 1: consumers (KV head h = wgi), 2: producers
  const int hp = blockIdx.z, G = gridDim.x, cta = blockIdx.x;
  const int B = p.B;
  constexpr int L = 8;
  const int HKV = p.HKV, ROWB = HKV * 64;

  // ---- prologue: barriers, ones rows of the V^T buffers, the CTA's segment list
  if (tid == 0) {
    for (int i = 0; i < FV_ST; i++) { mb_init(mbf + 8 * i, 128); mb_init(mbe + 8 * i, 256); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 4 * 128; i += FV_NT)   // 4 buffers x rows 64..71 (8 x 64 B = 128 words)
    reinterpret_cast<uint32_t*>(smem + FV_OVT + (i >> 7) * 4608 + 4096)[i & 127] = 0x38383838u;
  if (wi == 0) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      int n = b < B ? __ldg(p.kvlen + b) : 0;
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += t; }
      if (b < B) cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) cum[0] = 0;
    __syncwarp();
    // FV_SEGK: shares are cut in a virtual key space with FV_SEGK keys inserted before every
    // request after the first (a CTA that crosses a request boundary pays a whole extra segment: q staging, pipeline
    // turn, merge), then mapped back to real keys; virtual start of request b = cum[b] + b * SEGK
    const long long T = run + (long long)(B - 1) * FV_SEGK;
    const int Ge = (int)min((long long)G, T);
    // (exact floors of exact rationals via double: the quotients sit >= 1/T away from an integer, far above rounding)
    const double rG = (double)T / (double)Ge;
    int cs = cta < Ge ? (int)floor((double)cta * rG) : 0, ce = cta < Ge ? (int)floor((double)(cta + 1) * rG) : 0;
    {   // virtual -> real: lo = the last request whose virtual start is <= v; real = min(v - lo S, cum[lo + 1])
      int ns_ = 0, ne_ = 0;
      for (int b0 = 0; b0 < B; b0 += 32) {
        const int b = b0 + lane;
        const int vst = b < B ? cum[b] + b * FV_SEGK : 0x7fffffff;
        ns_ += __popc(__ballot_sync(0xffffffffu, vst <= cs));
        ne_ += __popc(__ballot_sync(0xffffffffu, vst <= ce));
      }
      cs = min(cs - (ns_ - 1) * FV_SEGK, cum[ns_]);
      ce = min(ce - (ne_ - 1) * FV_SEGK, cum[ne_]);
    }
    int ns = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + lane;
      const bool in = b < B && cum[b + 1] > cs && cum[b] < ce;
      const unsigned m = __ballot_sync(0xffffffffu, in);
      if (in) {
        const int k = ns + __popc(m & ((1u << lane) - 1u));
        if (k < FV_MAXSEG) {
          // contributors of request b: CTAs c with a non-empty range intersecting [cum[b], cum[b + 1])
          seg[4 * k] = b; seg[4 * k + 1] = max(cs, cum[b]) - cum[b]; seg[4 * k + 2] = min(ce, cum[b + 1]) - cum[b];
        }
      }
      ns += __popc(m);
    }
    ns = min(ns, FV_MAXSEG);
    __syncwarp();
    __syncwarp();
    for (int k = lane; k < ns; k += 32) {   // contributors of request b = the CTAs holding keys cum[b] .. cum[b + 1] - 1
      const int b = seg[4 * k];               // (every range non-empty): owner(X) = ceil((X + 1) Ge / T) - 1
      const double gT = (double)Ge / (double)T;   // (virtual positions: request b's keys sit at cum[b] + b SEGK ..)
      seg[4 * k + 3] = (int)ceil((double)(cum[b + 1] + b * FV_SEGK) * gT) - (int)ceil((double)(cum[b] + b * FV_SEGK + 1) * gT) + 1;
    }
    if (lane == 0) misc[0] = ns;
    if (lane == 0) misc[2] = *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 2 * hp + 1);
  }
  fence_async();
  __syncthreads();
  const int nseg = misc[0];

  if (wgi == 2) {
    // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(FV_PREG));
    const int q = tid - 256, ch = q & 7, r0 = q >> 3;   // 16-B chunk ch of rows r0 + 16k
    const int pshift = __ffs(p.page) - 1, pmask = p.page - 1;
    const uint8_t* kb = p.kc + hp * 128 + ch * 16;
    const uint8_t* vb = p.vc + hp * 128 + ch * 16;
    uint32_t so[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { const int r = r0 + 16 * k; so[k] = r * 128 + ((ch ^ (r & 7)) << 4); }
    int gt = 0;
    for (int sg = 0; sg < nseg; sg++) {
      const int b = seg[4 * sg], s0 = seg[4 * sg + 1], e0 = seg[4 * sg + 2];
      const int kvl = cum[b + 1] - cum[b], seq = kvl - L, cend = min(e0, seq);
      const int* ptb = p.pt + (long)b * p.pt_stride;
      const int ntl = (e0 - s0 + 63) >> 6;
      int pg[4];
      auto ldpg = [&](int x, int (&d)[4]) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int pos = s0 + 64 * x + r0 + 16 * k;
          d[k] = (x < ntl && pos < cend) ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : 0;
        }
      };
      ldpg(0, pg);
      for (int x = 0; x < ntl; x++, gt++) {
        int pn[4];
        ldpg(x + 1, pn);
        const int st = gt & (FV_ST - 1);
        if (gt >= FV_ST) fv_wait(mbe + 8 * st, ((gt / FV_ST) - 1) & 1);
        const uint32_t kd = sbase + FV_OK + st * 8192, vd = sbase + FV_OV + st * 8192;
        const int t0 = s0 + 64 * x;
        if (t0 + 64 <= cend) {
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const int pos = t0 + r0 + 16 * k;
            const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
            const size_t ro = (size_t)row * (unsigned)ROWB;
            cp16f(kd + so[k], kb + ro);
            cp16f(vd + so[k], vb + ro);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const int pos = t0 + r0 + 16 * k;
            if (pos < cend) {
              const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
              const size_t ro = (size_t)row * (unsigned)ROWB;
              cp16f(kd + so[k], kb + ro);
              cp16f(vd + so[k], vb + ro);
            } else if (pos >= e0) {   // past the segment: zeros (V must not hold NaN patterns; the scores are masked)
              cp16(kd + so[k], p.kc, 0);
              cp16(vd + so[k], p.vc, 0);
            }   // seq <= pos < e0: the block's new rows, patched in by the consumers
          }
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
#pragma unroll
        for (int k = 0; k < 4; k++) pg[k] = pn[k];
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }

  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(FV_CREG));
  const int h = wgi, mt = wi & 3, r = lane >> 2, c = lane & 3, wt = tid & 127;
  const int kvh = hp * 2 + h;
  const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
  const float scale = p.sl2 * p.qsf * ksc;
  const float Mref = 64.f * p.qsf * p.sl2;
  const int M = 64;
  // descriptor low words as lane-0 broadcasts (uniform registers); high words are constants
  const uint32_t qlo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OQ + h * 4096) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint32_t klo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OK + h * 64) & 0x3FFFF) >> 4) | 0x10000u, 0);
  const uint64_t dq0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo, dq1 = dq0 + 2;
  const uint64_t dk0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo, dk1 = dk0 + 2;
  int gt = 0;
  for (int sg = 0; sg < nseg; sg++) {
    // (lane-0 broadcasts: provably warp-uniform, so ptxas can keep them and their address math in uniform registers)
    const int b = __shfl_sync(0xffffffffu, seg[4 * sg], 0), s0 = __shfl_sync(0xffffffffu, seg[4 * sg + 1], 0), e0 = __shfl_sync(0xffffffffu, seg[4 * sg + 2], 0);
    const int kvl = __shfl_sync(0xffffffffu, cum[b + 1] - cum[b], 0), seq = kvl - L;
    const int ntl = (e0 - s0 + 63) >> 6;
    fv_bar(1 + h, 128);   // the previous segment's wgmmas / merge reads of this head are done
    fv_qbuild(p, smem, b, kvh, h, mt, r, c);
    if (e0 > seq) fv_stash(p, smem, b, kvh, h, wt, e0 == kvl, ksc, vsc);
    fence_async();
    fv_bar(1 + h, 128);
    float o[36];
#pragma unroll
    for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
    float off0 = -INFINITY, off1 = -INFINITY;
    const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
    uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr int FVU = FV_UNR;
#pragma unroll (FVU)
    for (int x = 0; x < ntl; x++, gt++) {
      const int st = gt & (FV_ST - 1);
      fv_wait(mbf + 8 * st, (gt / FV_ST) & 1);
      const int t0 = s0 + 64 * x;
      if (t0 + 64 > seq && t0 < e0) {   // this head's half of the block's new rows (rare: out of line)
        fv_patch(smem, t0, seq, e0, wt, h, st);
        fence_async();
        fv_bar(1 + h, 128);
      }
      float s[32];
      wg_fence();
      wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
      wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
      wg_commit();
      // this head's V (64 keys x 64 dims) -> V^T (72 rows: dims + ones, SW64, keys in P's A-register order); warp mt: keys 16mt..
      const int vbuf = gt & 1;
      {
        const int T = lane, ri = T & 7, mi = T >> 3;
        const uint32_t src = sbase + FV_OV + st * 8192, dst = sbase + FV_OVT + (vbuf * 2 + h) * 4608;
#pragma unroll
        for (int n2 = 0; n2 < 2; n2++) {
          const int n = 2 * mt + n2;
          const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, chv = 4 * h + 2 * (n & 1) + (mi >> 1);
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((chv ^ ri) << 4)) : "memory");
          const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
          const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
          const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), qd = n >> 1;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((qd ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
        }
      }
      wg_wait0();
      fence32(s);
      fence36(o);
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      mb_arrive(mbe + 8 * st);
      const bool interior = (t0 + 64 <= e0) && (t0 + 63 <= seq);
      if (!interior) {
#pragma unroll
        for (int i = 0; i < 32; i++) {
          const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
          const int qpos = hh ? qpos1 : qpos0;
          const int pos = t0 + nt * 8 + 2 * c + e;
          s[i] = (pos < e0 && pos <= qpos) ? s[i] : -INFINITY;
        }
      }
      // P = 2^(s' - off) in e4m3 with off = the running row max - 8, FA3's FP8 anchor (the max at 256, -inf: no key yet);
      // a tile whose row max grows moves off and rescales the state first, then P is packed once
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) { m0 = fmaxf(m0, fmaxf(s[4 * nt], s[4 * nt + 1])); m1 = fmaxf(m1, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
      m0 *= scale; m1 *= scale;
      if (__any_sync(0xffffffffu, m0 > off0 + 8.f || m1 > off1 + 8.f)) {
#pragma unroll
        for (int k = 1; k < 4; k <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, k)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, k)); }
        const float u0 = fmaxf(m0 - 8.f, off0), u1 = fmaxf(m1 - 8.f, off1);
        const float al0 = u0 > off0 ? ex2(off0 - u0) : 1.f, al1 = u1 > off1 ? ex2(off1 - u1) : 1.f;
#pragma unroll
        for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
        off0 = u0; off1 = u1;
      }
      const float ofs0 = off0 == -INFINITY ? 0.f : off0, ofs1 = off1 == -INFINITY ? 0.f : off1;
#pragma unroll
      for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
        for (int hi = 0; hi < 2; hi++)
#pragma unroll
          for (int hr = 0; hr < 2; hr++) {
            const int n0 = 4 * kb2 + 2 * hi; const float of = hr ? ofs1 : ofs0;
            pa[kb2][2 * hi + hr] = fp8x4(ex2(fmaf(s[4 * n0 + 2 * hr], scale, -of)), ex2(fmaf(s[4 * n0 + 2 * hr + 1], scale, -of)),
                                         ex2(fmaf(s[4 * (n0 + 1) + 2 * hr], scale, -of)), ex2(fmaf(s[4 * (n0 + 1) + 2 * hr + 1], scale, -of)));
          }
      fence_async();
      fv_bar(1 + h, 128);   // every warp's V^T of this tile written
      fence36(o);
      const uint64_t dv = mkdesc64(sbase + FV_OVT + (vbuf * 2 + h) * 4608);
      wg_fence();
      wg_pv72f8(o, pa[0], dv, 1);
      wg_pv72f8(o, pa[1], dv + 2, 1);
      wg_commit();
    }
    wg_wait0();   // the segment's last PV
    fence36(o);
#pragma unroll
    for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    // -- merge this segment's partial into request b's workspace rows (fixed reference 2^Mref)
    const int grp = b * (HKV >> 1) + hp;
    float* acc = p.op + (long)grp * (2 * M) * 64;
    float* lac = p.lp + (long)grp * (2 * M);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const float l = o[32 + 2 * hh];
      const int row = h * M + 16 * mt + r + 8 * hh;
      if (l > 0.f) {
        const float lse = (hh ? off1 : off0) + __log2f(l);
        const float w = ex2(lse - Mref), f = w * vsc / l;
        // 16-byte reds (half the L2 atomic operations): lane pairs (c, c ^ 1) swap halves so each lane holds 4
        // consecutive dims (even c: n-tiles nd even, odd c: nd odd)
        const bool odd = c & 1;
#pragma unroll
        for (int nd = 0; nd < 8; nd += 2) {
          const float a0 = o[4 * nd + 2 * hh] * f, a1 = o[4 * nd + 2 * hh + 1] * f;
          const float b0 = o[4 * nd + 4 + 2 * hh] * f, b1 = o[4 * nd + 4 + 2 * hh + 1] * f;
          const float x0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), x1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
          asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 8 * (nd + (odd ? 1 : 0)) + 4 * (c >> 1)),
                       "f"(odd ? x0 : a0), "f"(odd ? x1 : a1), "f"(odd ? b0 : x0), "f"(odd ? b1 : x1) : "memory");
        }
        if (c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
      }
    }
  }
  fv_fin_coop(p, sp, B, hp, tid, misc[2]);
}
template <bool PG1> static void setup_fv() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(fv_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, FV_SMEM + 1024); set = true; }
}
int fv_occupancy() {
  int n = 0; setup_fv<true>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fv_kernel<true>, FV_NT, FV_SMEM + 1024);
  return n;
}

// ---------------- vr: per-request q_len-8 split-KV kernel, FP8 wgmma, in-kernel cooperative finalize ----------------
//   grid (splits, requests, KV-head pairs), 256 threads = 2 warpgroups (one per KV head of the pair, M = 64 rows =
//   8 tokens x 8 heads), 2 CTAs/SM; each thread issues its own cp.async gathers of whole 128-B cache rows into a 3-stage
//   SW128 ring (page indices two tiles ahead, 6 slots); e4m3 queries (unit-RMS, RoPE) in an SW64 smem tile (SS QK^T
//   wgmma), V^T per tile by ldmatrix.trans / stmatrix into an SW64 buffer with 8 rows of e4m3 ones (the RS FP8 PV wgmma
//   m64n72k32 also yields the row sums), each PV half issued as soon as its P is packed; softmax offset at the running
//   row max - 8 as FA3's FP8 path (P <= 256); fp32 red.add (16-byte) of the partial at a fixed reference into nc workspace
//   copies; cooperative finalize (all splits of a request resident: a per-request arrival counter with per-launch parity,
//   every split normalizes a slice of the 128 rows and re-zeroes it). One request with page size 1: the context length
//   is speculated from the page-table width (checked before any use; a miss re-runs with the real length).
#define VR_NT 256
#define VR_ST 3
#define VR_IS 6
// shared memory layout (bytes from the 1024-aligned base)
#define VR_OK 0
#define VR_OV (VR_ST * 8192)
#define VR_OIDX (2 * VR_ST * 8192)
#define VR_OKVQ (VR_OIDX + 2048)            // q staging (bf16 128 x 64), then V^T: 2 buffers x 2 heads x 4608
#define VR_OQ8 (VR_OKVQ + 18432)            // e4m3 queries, 2 heads x 64 rows x 64 B (SW64)
#define VR_OKVST (VR_OQ8 + 8192)            // raw new k / v rows (bf16 32 x 64)
#define VR_OKN (VR_OKVST + 4096)            // new keys e4m3 [8][128]
#define VR_OVN (VR_OKN + 1024)
#define VR_OCS (VR_OVN + 1024)
#define VR_OSN (VR_OCS + 1024)
#define VR_OIF (VR_OSN + 1024)
#define VR_OSCL (VR_OIF + 128)
#define VR_OCLOC (VR_OSCL + 16)
#define VR_OSENSE (VR_OCLOC + 64)
#define VR_SMEM (VR_OSENSE + 16)
// counter workspace (int32): [0, 4096) and [4096, 8192) the two parity arrival counters, [8192, 12288) the epochs,
// [12288, 16384) the last-CTA tickets of non-cooperative launches (zero at entry and exit)
#define VR_CB 4096
#define VR_EP 8192
#define VR_TK 12288

struct VRP {
  const __nv_bfloat16* qkv; const int* seq; const long long* cloc;
  uint8_t* kc; uint8_t* vc; const int* pt; const float* ks; const float* vs; const float* invf;
  __nv_bfloat16* out; float* wacc; float* wl; int* cnt;
  int B, Hq, Hkv, lp, P, max_pages, ldq, lrb, window, rope, ns, nc;
  unsigned magic; float ssc, mref; int unused[2];
  int seq_off;   // p.seq is cache_seqlens (cached + L)
};

__device__ __forceinline__ void vr_cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_cp4(uint32_t d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> __device__ __forceinline__ void vr_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ void vr_wgbar(int h) { asm volatile("bar.sync %0, 128;" :: "r"(3 + h) : "memory"); }
__device__ __forceinline__ uint32_t vr_e4x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t vr_e4(float x) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ void vr_rf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void vr_ru(uint32_t& r) { asm volatile("" : "+r"(r)); }
__device__ __forceinline__ float vr_qmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float vr_qsum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
__device__ __forceinline__ float vr_osum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float vr_sig(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ void vr_red4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void vr_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }
__device__ __forceinline__ void vr_pv(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : ACC16(d, 0), ACC16(d, 16), ACC4(e, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __noinline__ void vr_trap() { __trap(); }

// one split of request b: returns false when the speculated length was wrong (nothing written; re-run)
// STM: partials stored per split (plain st.cg) and summed by the finalize; else fp32 reds into nc copies
template <bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vr_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
                                         const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
  constexpr int L = 8, NT = VR_NT, RPP = NT / 8;
  // (lane-0 broadcasts: warp-uniform values ptxas can keep in uniform registers)
  const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
  const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
  const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int tig = lane & 3, g = lane >> 2;
  const int bp = b * (p.Hkv >> 1) + pair;
  const int copy = split % p.nc;
  const int ntiles = (end - start + 63) >> 6;
  const uint32_t sb = su32(sm);
  int* idx = reinterpret_cast<int*>(sm + VR_OIDX);
  const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVQ);
  const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + VR_OKVST);
  float* cs = reinterpret_cast<float*>(sm + VR_OCS);
  float* sn = reinterpret_cast<float*>(sm + VR_OSN);
  const float* ifq = reinterpret_cast<const float*>(sm + VR_OIF);
  const float* scl = reinterpret_cast<const float*>(sm + VR_OSCL);
  const long long* clo = reinterpret_cast<const long long*>(sm + VR_OCLOC);
  const int* ptr = p.pt + b * p.max_pages;
  const int prow = tid >> 1, phalf = tid & 1, cch = tid & 7, crow = tid >> 3;
  // page indices of tile y (one thread per row: even threads of the first 128)
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < 64 && y < ntiles) {
      const int pos = start + y * 64 + prow;
      if (pos < end && pos < seq) vr_cp4(sb + VR_OIDX + ((y % VR_IS) * 64 + prow) * 4, ptr + (pos >> p.lp));
    }
  };
  // K / V rows of tile x into stage x % 3 (rows crow, crow + 32; 16-B chunk cch); with_new: the block's new rows from smem
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % VR_ST;
    const int* ix = idx + (x % VR_IS) * 64;
    const uint32_t kst = sb + VR_OK + st * 8192, vst = sb + VR_OV + st * 8192;
    const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
    if (with_new && p.lp == 0 && start + x * 64 + 64 <= min(end, seq)) {
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k;
        const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      }
      return;
    }
    bool gen = false;
#pragma unroll
    for (int k = 0; k < 64 / RPP; ++k) {
      const int r = crow + RPP * k;
      const int pos = start + x * 64 + r;
      const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
      if (pos < end && pos < seq) {
        const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
        vr_cp16(kst + so, p.kc + off);
        vr_cp16(vst + so, p.vc + off);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
          gen = true;
        }
      } else {
        *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = make_uint4(0, 0, 0, 0);
      }
    }
    if (gen) fence_async();
  };
  int tidL = tid;
  const bool has_new = end > seq;
  // ---- prologue: page indices of the first two tiles, q rows, new k / v rows, constants
#pragma unroll
  for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y);
  vr_commit();
  if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
  for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
    const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    vr_cp16(sb + VR_OKVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
  }
  if (has_new) {
    const int e = tidL, rr = e >> 3, ch = e & 7;   // 32 rows: k (2 heads x 8 tokens), then v
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
    vr_cp16(sb + VR_OKVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
  }
  if (tidL < 8) vr_cp16(sb + VR_OIF + tidL * 16, p.invf + tidL * 4);
  else if (tidL == 8) vr_cp4(sb + VR_OSCL, p.ks);
  else if (tidL == 9) vr_cp4(sb + VR_OSCL + 4, p.vs);
  else if (COOP && tidL == 10) vr_cp4(sb + VR_OSENSE, p.cnt + VR_EP + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + VR_OCLOC + jj * 8), "l"(p.cloc + b * L + jj));
  }
  vr_commit();
  if (split == 0 && tidL < L * 16) {   // the gate rows (read by the finalize) toward L2
    const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
  }
  vr_wait<1>();
  __syncthreads();
  if (SPEC && seq_real != seq) {   // speculated length missed: drain and re-run
    vr_wait<0>();
    __syncthreads();
    return false;
  }
  // first two tiles' K / V (new rows patched after the k pass), and the next two tiles' page indices
  issue_kv(0, false);
  issue_idx(2);
  vr_commit();
  if (1 < ntiles) issue_kv(1, false);
  issue_idx(3);
  vr_commit();
  vr_wait<2>();
  __syncthreads();
  if (p.rope) {
    const int j = tidL >> 5, i = tidL & 31;
    float sv, cv;
    bd_rope(seq + j, i, ifq[i], &sv, &cv);
    cs[tidL] = cv; sn[tidL] = sv;
  }
  __syncthreads();
  const float kscale = scl[0], vscale = scl[1];
  const float ssc = p.ssc * kscale;
  // q pass: unit-RMS (+RoPE) queries -> e4m3, SW64 rows (j * 8 + head) per KV head; 4 threads per row, 16 dims each
  {
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
        }
      }
      const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
      *reinterpret_cast<uint4*>(sm + VR_OQ8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
                     vr_e4x4(x[12], x[13], x[14], x[15]));
    }
  }
  fence_async();
  // the block's new keys / values: rmsnorm (+RoPE) keys, e4m3 at the cache scales; the split holding a row writes it to the cache
  if (has_new) {
    const int rr = tidL >> 3, part = tidL & 7;
    const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
    const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = vr_osum(ss);
    float sc;
    if (kind == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = rnd16(x[e] * r);  // stock's bf16 rounding of the normed row
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = part * 4 + e;
          const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = rnd16(a0 * c - a1 * s); x[2 * e + 1] = rnd16(a0 * s + a1 * c);
        }
      }
      sc = __fdividef(1.f, kscale);
    } else {
      sc = __fdividef(1.f, vscale);
    }
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
    *reinterpret_cast<uint2*>(sm + (kind == 0 ? VR_OKN : VR_OVN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end) {
      const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
      *reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
    }
  }
  __syncthreads();
  if (has_new) {   // the new rows of the two tiles already in flight
    for (int x = 0; x < VR_ST - 1 && x < ntiles; ++x) {
      const int st = x % VR_ST;
#pragma unroll
      for (int k = 0; k < 64 / RPP; ++k) {
        const int r = crow + RPP * k, pos = start + x * 64 + r;
        if (pos >= seq && pos < end) {
          const int so = r * 128 + ((cch ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(sm + VR_OK + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OKN + (pos - seq) * 128 + cch * 16);
          *reinterpret_cast<uint4*>(sm + VR_OV + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + VR_OVN + (pos - seq) * 128 + cch * 16);
        }
      }
    }
    fence_async();
  }
  // ---- main loop: warpgroup hk = KV head, warp wsub = tokens 2 wsub, 2 wsub + 1 (rows g / g + 8 of its m16 slice)
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  float cr0 = -INFINITY, cr1 = -INFINITY;   // softmax offsets: the running row max - 8 (-inf: no key yet)
#pragma unroll
  for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
  const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  // V^T (ldmatrix.trans of the stage, stmatrix into the SW64 72-row buffer, keys permuted to P's register order)
  const int vwq = warp & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OQ8 + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + VR_OK + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
  const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
  const uint32_t vsrc0 = sb + VR_OV;
  uint32_t vtb_c = sb + VR_OKVQ + hk * 4608;
  const uint32_t vtb_x = (sb + VR_OKVQ + hk * 4608) ^ (sb + VR_OKVQ + (2 + hk) * 4608);
  uint64_t vd_c = mkdesc64(sb + VR_OKVQ + hk * 4608);
  const uint64_t vd_x = vd_c ^ mkdesc64(sb + VR_OKVQ + (2 + hk) * 4608);
#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    vr_wait<VR_ST - 2>();
    __syncthreads();
    const int st = st_c;
    float s[32];
    wg_fence();
    {
      const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
      wg_qks(s, qd0, KHI | kl, 0);
      wg_qks(s, qd1, KHI | (kl + 2u), 1);
    }
    wg_commit();
    // the copies of tile i + 2 (stage i - 1, freed by the barrier above) and the page indices of tile i + 4
    if (i + VR_ST - 1 < ntiles) issue_kv(i + VR_ST - 1, true);
    issue_idx(i + 2 * VR_ST - 2);
    vr_commit();
    if (i == 0) {   // the ones rows (64..71) of this head's two V^T buffers
      const int wt = tid & 127;
      *reinterpret_cast<uint2*>(sm + VR_OKVQ + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
    }
    {
      const uint32_t vsrc = vsrc0 + st * 8192;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
                     "r"(prmt(r0, r1, vsel0)), "r"(prmt(r0, r1, vsel1)), "r"(prmt(r2, r3, vsel0)), "r"(prmt(r2, r3, vsel1)) : "memory");
      }
    }
    wg_wait0();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(s[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    const int t0 = start + i * 64;
    if (!((t0 >= lo_all) && (t0 + 63 <= hi_all))) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1])); mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
    mlo *= ssc; mhi *= ssc;
    if (__any_sync(0xffffffffu, mlo > cr0 + 8.f || mhi > cr1 + 8.f)) {   // a row max grew: move its offset, rescale
      mlo = vr_qmax(mlo); mhi = vr_qmax(mhi);
      const float nlo = fmaxf(mlo - 8.f, cr0), nhi = fmaxf(mhi - 8.f, cr1);
      const float alo = nlo > cr0 ? ex2(cr0 - nlo) : 1.f, ahi = nhi > cr1 ? ex2(cr1 - nhi) : 1.f;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
      lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
      cr0 = nlo; cr1 = nhi;
    }
    const float dlo = cr0 == -INFINITY ? 0.f : cr0, dhi = cr1 == -INFINITY ? 0.f : cr1;
    // P = 2^(s ssc - offset) in e4m3, each 32-key half's PV issued as soon as it is packed
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = vr_e4x4(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
      pa[kk][1] = vr_e4x4(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = vr_e4x4(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = vr_e4x4(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
      if (kk == 0) {   // every warp of this head has written its V^T rows
        fence_async();
        vr_wgbar(hk);
#pragma unroll
        for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
      wg_fence();
      vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
      wg_commit();
    }
    wg_wait0();
#pragma unroll
    for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
    if (++st_c == VR_ST) st_c = 0;
    vtb_c ^= vtb_x;
    vd_c ^= vd_x;
  }
  // ---- merge: the partial at the fixed reference 2^mref, 16-byte reds into workspace copy `copy`
  {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = 2 * wsub + hf, hh = hk * 8 + g;
      const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
      const float m = hf ? cr1 : cr0;   // f at the row max (offset + 8): ex2 flushes where it did; o, lsum carry P's 2^8
      const float f = (m == -INFINITY) ? 0.f : ex2(m + 8.f - p.mref);
      float* acc = p.wacc + (((STM ? bp * p.ns + split : bp * p.nc + copy) * L + j) * 16 + hh) * 64;
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[4 * t + 2 * hf] * f, a1 = o[4 * t + 2 * hf + 1] * f;
        const float b0 = o[4 * t + 4 + 2 * hf] * f, b1 = o[4 * t + 4 + 2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        if (STM) __stcg(reinterpret_cast<float4*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)), make_float4(odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1));
        else vr_red4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
      if (tig == 0) {
        if (STM) __stcg(p.wl + ((bp * p.ns + split) * L + j) * 16 + hh, lsum * f);
        else vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
      }
    }
  }
  // the split count and this split's slice of the 128 rows (before the wait)
  int nact = nact0;
  int R = (L * 16 + nact - 1) / nact;
  asm volatile("" : "+r"(nact), "+r"(R));
  // the gate rows of this split's first finalize pass, loaded before the wait (they do not depend on other splits)
  uint4 g0 = make_uint4(0, 0, 0, 0);
  if (COOP) {
    const int rr0 = split * R + (tid >> 3);
    if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < 32)
      g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
  }
  __syncthreads();
  int* flag = reinterpret_cast<int*>(sm + VR_OSENSE + 4);
  if (COOP) {
    // every split of the request: arrival counter (keys) with per-launch parity; the last arrival clears the other
    // parity's counter and advances the epoch; the others wait until all keys have arrived
    if (tid == 0) {
      const int ep = *reinterpret_cast<const int*>(sm + VR_OSENSE);
      int* c = p.cnt + ((ep & 1) ? VR_CB : 0) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      if (old + mine == nkeys) {
        p.cnt[((ep & 1) ? 0 : VR_CB) + bp] = 0;
        p.cnt[VR_EP + bp] = ep + 1;
      } else {
        int v;
        unsigned n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v >= nkeys) break;
          if (++n > (1u << 24)) vr_trap();
          __nanosleep(64);
        }
      }
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
      *flag = old + mine == nkeys;
      if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
    }
    __syncthreads();
    if (!*flag) return true;
    nact = STM ? nact0 : 1; R = L * 16;
  }
  // ---- finalize rows [r_lo, r_hi): sum the copies (re-zeroing them), rmsnorm(acc / l) * sigmoid(gate)
  const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  if constexpr (STM) {
  // the splits' stored partials: rows in passes of rpp; per row, ngrp thread groups take every ngrp-th split, then group 0
  // adds the groups' sums (smem) and finishes the row
  {
    const int rpp = min(R, 32), ngrp = 32 / rpp, sl = tid >> 3, rin = sl % rpp, grp = sl / rpp;
    float* xs = reinterpret_cast<float*>(sm + VR_OK);
    vr_wait<0>();
    for (int rb = r_lo; rb < r_hi; rb += rpp) {
      const int rr = rb + rin;
      const bool live = rr < r_hi, act = live && grp < ngrp;
      const int j = live ? rr >> 4 : 0, hh = live ? rr & 15 : 0;
      const uint4 graw = (COOP && rb == r_lo) ? g0 : (live && grp == 0) ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                                            : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (act) {
#pragma unroll 4
        for (int sp = grp; sp < nact; sp += ngrp) {
          const float* a = p.wacc + (((bp * p.ns + sp) * L + j) * 16 + hh) * 64 + part * 8;
          const float4 xa = __ldcg(reinterpret_cast<const float4*>(a)), xb = __ldcg(reinterpret_cast<const float4*>(a) + 1);
          lsum += __ldcg(p.wl + ((bp * p.ns + sp) * L + j) * 16 + hh);
          y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w; y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
        }
      }
      if (ngrp > 1) {
        float* mine = xs + tid * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = y[e];
        mine[8] = lsum;
        __syncthreads();
        if (grp == 0) {
          for (int gq = 1; gq < ngrp; ++gq) {
            const float* o2 = xs + ((gq * rpp + rin) * 8 + part) * 9;
#pragma unroll
            for (int e = 0; e < 8; ++e) y[e] += o2[e];
            lsum += o2[8];
          }
        }
        __syncthreads();
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
      ss = vr_osum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (live && grp == 0) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  } else {
  for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
    const int rr = rb + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    if (act) {
      if (p.nc == 8) {
        float4 xa[8], xb[8]; float lc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float* a = p.wacc + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          xa[c] = __ldcg(reinterpret_cast<const float4*>(a)); xb[c] = __ldcg(reinterpret_cast<const float4*>(a) + 1);
          lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
          y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
          lsum += lc[c];
          float* a = p.wacc + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
          reinterpret_cast<float4*>(a)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(a)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < p.nc; ++c) {
          float* a = p.wacc + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          const float4 xa = __ldcg(reinterpret_cast<const float4*>(a)), xb = __ldcg(reinterpret_cast<const float4*>(a) + 1);
          const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
          y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w; y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
          lsum += lc;
          reinterpret_cast<float4*>(a)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(a)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
    ss = vr_osum(ss);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  }
  __syncthreads();
  return true;
}

template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(VR_NT, 2) vr_kernel(const __grid_constant__ VRP p) {
  extern __shared__ __align__(1024) uint8_t vr_raw[];
  uint8_t* sm = vr_raw + ((1024u - (su32(vr_raw) & 1023u)) & 1023u);
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  constexpr int L = 8;
  const int seq_ld = __ldg(p.seq + b) - p.seq_off;
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int nkeys = seq + L - lo;
    // whole 64-key tiles per split: ceil(tiles / splits) via the host's magic multiplier ceil(2^32 / splits)
    const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
    const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
    int start = lo + split * chunk, end = min(seq + L, start + chunk);
    int nact = (nkeys + chunk - 1) / chunk;
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      return;   // no keys: not counted by the finalize (nact counts the splits with keys)
    }
    if (vr_split<SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
    seq = seq_ld;
  }
}

template <bool SPEC, bool COOP, bool STM> static void vr_setup() {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(vr_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, VR_SMEM + 1024); set = true; }
}
int vr_occupancy() {
  int n = 0; vr_setup<false, true, false>();
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, vr_kernel<false, true, false>, VR_NT, VR_SMEM + 1024);
  return n;
}
void vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl,
               long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc,
               double ssc, double mref, int spec, int coop, int stm, long stream) {
  VRP p = {};
  p.seq_off = 8;
  p.qkv = (const __nv_bfloat16*)qkv; p.seq = (const int*)seq; p.cloc = (const long long*)cloc;
  p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt; p.ks = (const float*)ks; p.vs = (const float*)vs;
  p.invf = (const float*)invf; p.out = (__nv_bfloat16*)out; p.wacc = (float*)wacc; p.wl = (float*)wl; p.cnt = (int*)cnt;
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.P = P; p.lp = 0; while ((1 << p.lp) < P) ++p.lp;
  p.lrb = 0; while ((1 << p.lrb) < Hkv * 64) ++p.lrb;
  p.max_pages = max_pages; p.ldq = ldq; p.window = window; p.rope = rope; p.ns = ns; p.nc = nc;
  p.magic = (ns >= 2 && ns <= 1024) ? (unsigned)(((1ull << 32) + (unsigned long long)ns - 1) / (unsigned long long)ns) : 0u;
  p.ssc = (float)ssc; p.mref = (float)mref;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(ns, B, Hkv / 2); lc.blockDim = dim3(VR_NT); lc.dynamicSmemBytes = VR_SMEM + 1024;
  lc.stream = (cudaStream_t)stream;
#define VR_L(S, C, M) do { vr_setup<S, C, M>(); cudaLaunchKernelEx(&lc, vr_kernel<S, C, M>, p); } while (0)
  if (stm) {   // (sliding windows: no SPEC instance)
    if (coop) VR_L(false, true, true); else VR_L(false, false, true);
  } else if (coop) { if (spec) VR_L(true, true, false); else VR_L(false, true, false); }
  else { if (spec) VR_L(true, false, false); else VR_L(false, false, false); }
#undef VR_L
}

void attn_launch(long qkv, long cloc, long invf, long kc, long vc, long pt, long kvlen, long ks, long vs, long op, long lp, long out,
                 long cnt, int pt_stride, int HQ, int HKV, int page, int window, int nsplit, double sl2, double qsf, int B,
                 long stream) {
  constexpr int L = 8;
  P p;
  p.B = B;
  SP sp; sp.out = (__nv_bfloat16*)out; sp.cnt = (unsigned*)cnt;
  p.qkv = (const __nv_bfloat16*)qkv; p.cloc = (const long long*)cloc; p.invf = (const float*)invf;
  p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt;
  p.kvlen = (const int*)kvlen; p.ks = (const float*)ks; p.vs = (const float*)vs; p.op = (float*)op; p.lp = (float*)lp;
  p.pt_stride = pt_stride; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.nsplit = nsplit; p.L = L;
  p.sl2 = (float)sl2; p.qsf = (float)qsf;
  cudaStream_t s = (cudaStream_t)stream;
  cudaLaunchConfig_t lc = {};
  lc.stream = s;
  // fv: full-layer verify, flat partition, in-kernel merge
  lc.gridDim = dim3(nsplit, 1, HKV / 2); lc.blockDim = dim3(FV_NT); lc.dynamicSmemBytes = FV_SMEM + 1024;
  if (page == 1) { setup_fv<true>(); cudaLaunchKernelEx(&lc, fv_kernel<true>, p, sp); }
  else { setup_fv<false>(); cudaLaunchKernelEx(&lc, fv_kernel<false>, p, sp); }
}

void bd_set_cst(long cst, int rows) {
  const float* p = (const float*)cst;
  cudaMemcpyToSymbol(g_bd_cst, &p, sizeof(p));
  cudaMemcpyToSymbol(g_bd_cst_rows, &rows, sizeof(rows));
}

// ---------------- pf: extend attention (any q_len per request), FP8 wgmma, FP32 accumulators ----------------
//   pf_gather: cache rows -> 128-key tiles per KV head (K SW64; V^T SW128, keys permuted to the P fragment order).
//   pf_kernel: CTA = 24 tokens x 8 heads of a KV head, 3 consumer warpgroups (exp turns passed by named barriers) + a
//   bulk-copy producer, 4-stage ring; P in E4M3 at 2^8 over the running max (as FA3); row sums by the PV GEMM (ones
//   rows of V^T); key split + combine.
#define PF_STAGE (2 * 8192 + 1024)   // K tile, V^T tile, V^T rows 64..71 (ones)
#define PF_SMEM (1024 + 192 * 64 + 4 * PF_STAGE + 64)
struct PFP {
  const uint8_t* q; const uint8_t* kg; const uint8_t* vt; const int* seqlens; const int* cu_q;
  __nv_bfloat16* out; float* opart; float* lse;
  int B, HQ, HKV, NT, MT, nsplit, win; float sl2;   // win 0: full, else keys p - win .. p
};
__device__ __forceinline__ void pf_fu16(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
// S[64 x 128] (+)= Q K^T (one m64n128: two n64 halves measured ~12% slower)
__device__ __forceinline__ void pf_qk(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}" : ACC16(d, 0), ACC16(d, 16), ACC16(d, 32), ACC16(d, 48) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void pf_wait(uint32_t a, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(a), "r"(ph) : "memory");
}
template <int R> __device__ __forceinline__ float pf_rowmax(const float* s) {
#define PM(j) fmaxf(s[4 * (j) + R], s[4 * (j) + R + 1])
#define QM(j) fmaxf(PM(j), PM((j) + 1))
#define OM(j) fmaxf(QM(j), QM((j) + 2))
  return fmaxf(fmaxf(OM(0), OM(4)), fmaxf(OM(8), OM(12)));
#undef PM
#undef QM
#undef OM
}
__global__ void __launch_bounds__(512, 1) pf_kernel(const PFP p) {
  extern __shared__ __align__(1024) uint8_t pf_smem_raw[];
  uint8_t* smem = pf_smem_raw + ((1024u - (su32(pf_smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = su32(smem), skv = sb + 192 * 64, mbf = skv + 4 * PF_STAGE, mbe = mbf + 32;
  const int tid = threadIdx.x, wg = tid >> 7;
  int item = blockIdx.x;
  const int sp = item % p.nsplit; item /= p.nsplit;
  const int mt = p.MT - 1 - item % p.MT; item /= p.MT;   // longest rows first
  const int h = item % p.HKV, b = p.B - 1 - item / p.HKV;   // riders (after the chunk) first
  const int qbase = p.cu_q[b], L = p.cu_q[b + 1] - qbase, t0 = mt * 24;
  if (t0 >= L) return;
  const int seqlen = p.seqlens[b], ctx = seqlen - L;
  const int ntiles = (min(seqlen, ctx + t0 + 24) + 127) >> 7;
  const int lo = p.win > 0 ? max(0, ctx + t0 - p.win) >> 7 : 0, span = ntiles - lo;
  const int n_begin = lo + (int)((long long)span * sp / p.nsplit), n_end = lo + (int)((long long)span * (sp + 1) / p.nsplit);
  if (tid == 0) {
    for (int s = 0; s < 4; ++s) { mb_init(mbf + 8 * s, 1); mb_init(mbe + 8 * s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {   // producer
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
    if (tid == 0) {
      const size_t base = (size_t)(b * p.HKV + h) * p.NT * 8192;
      for (int n = n_begin, s = 0, ph = 0; n < n_end; ++n) {
        pf_wait(mbe + 8 * s, ph ^ 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;" :: "r"(mbf + 8 * s) : "memory");
#pragma unroll
        for (int kv = 0; kv < 2; ++kv)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];"
                       :: "r"(skv + s * PF_STAGE + kv * 8192), "l"((kv ? p.vt : p.kg) + base + (size_t)n * 8192), "r"(mbf + 8 * s) : "memory");
        if (++s == 4) { s = 0; ph ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
  const int cw = wg - 1, ct = tid - 128 * wg, lane = ct & 31, q4 = lane & 3;
  const int r0 = cw * 64 + (ct >> 5) * 16 + (lane >> 2);
  for (int i = 0; i < 2; ++i) {   // Q rows (SW64), ones rows of every stage
    const int chunk = ct + i * 128, r = cw * 64 + chunk / 4, c = chunk % 4, tok = t0 + r / 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) v = *(const uint4*)(p.q + ((size_t)(qbase + tok) * p.HQ + h * 8 + r % 8) * 64 + c * 16);
    *(uint4*)(smem + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = v;
  }
  for (int i = ct; i < 4 * 64; i += 128)
    *(uint4*)(smem + 192 * 64 + (i / 64) * PF_STAGE + 16384 + (i % 64) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async();
  fv_bar(1 + cw, 128);
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f;
  const int tok0 = t0 + r0 / 8, lim0 = ctx + tok0, lim1 = lim0 + 1, lim_wg = ctx + t0 + cw * 8;
  const int lo0 = p.win > 0 ? lim0 - p.win : -1, lo1 = lo0 + 1, lo_wg = p.win > 0 ? lim_wg + 7 - p.win : -1;
  const uint64_t dQ = mkdesc64(sb + cw * 4096);
  const float sl2 = p.sl2;
  bool rescaled = true;
  auto softmax_tile = [&](float* s, uint32_t* pf, int n, float& al0, float& al1) {
    const int kb = n * 128;
    if (kb < lo_wg) {
#pragma unroll
      for (int i = 0; i < 64; ++i)
        if (kb + (i >> 2) * 8 + q4 * 2 + (i & 1) < ((i & 2) ? lo1 : lo0)) s[i] = -INFINITY;
    }
    if (kb + 127 > lim_wg) {
#pragma unroll
      for (int i = 0; i < 64; ++i)
        if (kb + (i >> 2) * 8 + q4 * 2 + (i & 1) > ((i & 2) ? lim1 : lim0)) s[i] = -INFINITY;
    }
    float x0 = pf_rowmax<0>(s) * sl2, x1 = pf_rowmax<2>(s) * sl2;
    al0 = 1.f; al1 = 1.f; rescaled = false;
    if (__any_sync(0xffffffffu, (x0 > m0) || (x1 > m1))) {   // the row max moved: rescale O and the row sums
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
      m0 = n0; m1 = n1; rescaled = true;
    }
    const float c0 = 8.f - m0, c1 = 8.f - m1;
    fv_bar(4 + cw, 256);   // this warpgroup's exp turn
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      s[i] = ex2(fmaf(s[i], sl2, (i & 2) ? c1 : c0));
      if (i == 39) {
        fence32(s); fence32(s + 8);
        if (!(cw == 2 && n == n_end - 1)) asm volatile("bar.arrive %0, 256;" :: "r"(4 + (cw + 1) % 3) : "memory");
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int j0 = 2 * j;
      pf[2 * j] = vr_e4x4(s[j0 * 4], s[j0 * 4 + 1], s[j0 * 4 + 4], s[j0 * 4 + 5]);
      pf[2 * j + 1] = vr_e4x4(s[j0 * 4 + 2], s[j0 * 4 + 3], s[j0 * 4 + 6], s[j0 * 4 + 7]);
    }
  };
  auto issue_qk = [&](float* s, int st) {
    const uint64_t dK = mkdesc64(skv + st * PF_STAGE);
    pf_qk(s, dQ, dK, 0); pf_qk(s, dQ + 2, dK + 2, 1);
  };
  auto issue_pv = [&](const uint32_t* pf, int st) {
    const uint32_t a = skv + st * PF_STAGE + 8192;
    const uint64_t dV = (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wg_pv72f8(o, pf + 4 * ks, dV + 2 * ks, 1);
  };
  if (cw == 2 && n_begin < n_end) asm volatile("bar.arrive 4, 256;" ::: "memory");   // consumer 0 takes the first turn
  int s = 0, ph = 0, n = n_begin;
  float sacc[64];
  uint32_t pA[16], pB[16];
  if (n < n_end) {
    pf_wait(mbf, 0);
    wg_fence(); issue_qk(sacc, 0); wg_commit(); wg_wait0();
    fence32(sacc); fence32(sacc + 32);
    float al0, al1;
    softmax_tile(sacc, pA, n, al0, al1);
    ++n;
  }
  // QK(n) and PV(n - 1) in flight during softmax(n); P double-buffered
  auto step = [&](auto BUF) {
    uint32_t* pPrev = decltype(BUF)::value ? pB : pA; uint32_t* pNext = decltype(BUF)::value ? pA : pB;
    const int s2 = s == 3 ? 0 : s + 1, ph2 = s == 3 ? ph ^ 1 : ph;
    pf_wait(mbf + 8 * s2, ph2);
    fence36(o); pf_fu16(pPrev);
    wg_fence();
    issue_qk(sacc, s2); wg_commit();
    issue_pv(pPrev, s); wg_commit();
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    fence32(sacc); fence32(sacc + 32);
    float al0, al1;
    softmax_tile(sacc, pNext, n, al0, al1);
    wg_wait0();
    fence36(o);
    if (ct == 0) mb_arrive(mbe + 8 * s);
    if (rescaled) {
#pragma unroll
      for (int j = 0; j < 36; ++j) o[j] *= (j & 2) ? al1 : al0;
    }
    s = s2; ph = ph2; ++n;
  };
  using B0 = std::integral_constant<int, 0>; using B1 = std::integral_constant<int, 1>;
  while (n_end - n >= 2) { step(B0{}); step(B1{}); }
  auto tail = [&](uint32_t* pf) {   // the last PV (separate call sites keep P in registers)
    fence36(o); pf_fu16(pf);
    wg_fence(); issue_pv(pf, s); wg_commit(); wg_wait0();
    fence36(o);
    if (ct == 0) mb_arrive(mbe + 8 * s);
  };
  if (n < n_end) { step(B0{}); tail(pB); }
  else if (n_begin < n_end) tail(pA);
  const float l0 = o[32], l1 = o[34];   // row sums from the ones rows of V^T
  const size_t rows = (size_t)p.cu_q[p.B] * p.HQ;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (tok0 + hf >= L) continue;
    const size_t row = (size_t)(qbase + tok0 + hf) * p.HQ + h * 8 + r0 % 8;
    const float l = hf ? l1 : l0, iv = l > 0.f ? 1.f / l : 0.f;
    if (p.nsplit == 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *(__nv_bfloat162*)(p.out + row * 64 + j * 8 + q4 * 2) = __floats2bfloat162_rn(o[j * 4 + 2 * hf] * iv, o[j * 4 + 2 * hf + 1] * iv);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *(float2*)(p.opart + (sp * rows + row) * 64 + j * 8 + q4 * 2) = make_float2(o[j * 4 + 2 * hf] * iv, o[j * 4 + 2 * hf + 1] * iv);
      if (q4 == 0) p.lse[sp * rows + row] = l > 0.f ? (hf ? m1 : m0) - 8.f + __log2f(l) : -INFINITY;
    }
  }
}
// split combine: one warp per output row
__global__ void __launch_bounds__(256) pf_combine(const float* __restrict__ opart, const float* __restrict__ lse,
                                                  __nv_bfloat16* out, int rows, int nsplit) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  float mx = -INFINITY, den = 0.f;
  for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, lse[(size_t)s * rows + row]);
  float2 acc = make_float2(0.f, 0.f);
  for (int s = 0; s < nsplit; ++s) {
    const float l = lse[(size_t)s * rows + row];
    if (l == -INFINITY) continue;
    const float w = ex2(l - mx);
    const float2 v = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + lane * 2);
    acc.x += w * v.x; acc.y += w * v.y; den += w;
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
  *(__nv_bfloat162*)(out + (size_t)row * 64 + lane * 2) = __floats2bfloat162_rn(acc.x * inv, acc.y * inv);
}
// gather: one block per (128-key tile, request, KV-head pair); cache rows HKV x 64 B, page size P
__global__ void __launch_bounds__(256) pf_gather(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, const int* __restrict__ pt,
                                                 const int* __restrict__ seqlens, const int* __restrict__ cu_q, uint8_t* kg, uint8_t* vt,
                                                 int NP, int P, int NT, int HKV, int win) {
  __shared__ __align__(16) uint8_t sraw[2][128][80];   // V rows (stride 80 B: conflict-free column reads)
  __shared__ __align__(16) uint8_t sv[2][64][128];     // V^T, slot-permuted
  __shared__ int srow[128];
  const int b = blockIdx.y, pair = blockIdx.z, tid = threadIdx.x, S = seqlens[b];
  const int t = blockIdx.x + (win > 0 ? max(0, S - (cu_q[b + 1] - cu_q[b]) - win) / 128 : 0);
  if (t * 128 >= S || t >= NT) return;
  if (tid < 128) {
    const int j = t * 128 + tid, pg = j < S ? pt[(size_t)b * NP + j / P] : -1;
    srow[tid] = pg >= 0 ? pg * P + j % P : -1;
  }
  __syncthreads();
  const size_t plane = (size_t)NT * 8192, off = ((size_t)(b * HKV + 2 * pair) * NT + t) * 8192;
  uint4 k[4], v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {   // 16-B chunk q -> key q >> 3, head (q >> 2) & 1, chunk q & 3
    const int q = tid + 256 * i, row = srow[q >> 3];
    k[i] = v[i] = make_uint4(0, 0, 0, 0);
    if (row >= 0) {
      const size_t a = (size_t)row * HKV * 64 + pair * 128 + (q & 7) * 16;
      k[i] = __ldg((const uint4*)(kc + a)); v[i] = __ldg((const uint4*)(vc + a));
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = tid + 256 * i, r = q >> 3, hh = (q >> 2) & 1, c = q & 3;
    *(uint4*)(kg + off + hh * plane + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) = k[i];
    *(uint4*)(&sraw[hh][r][c * 16]) = v[i];
  }
  __syncthreads();
  {   // transpose; slots 4q..4q+3 <- keys 2q, 2q+1, 2q+8, 2q+9 of 16-key group g
    const int hh = tid >> 7, dg = (tid >> 5) & 3, sg = tid & 31, g = sg >> 2, q = sg & 3;
    const int keys[4] = {g * 16 + 2 * q, g * 16 + 2 * q + 1, g * 16 + 2 * q + 8, g * 16 + 2 * q + 9};
    uint4 v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v4[i] = *(const uint4*)(&sraw[hh][keys[i]][dg * 16]);
    const uint32_t* w[4] = {&v4[0].x, &v4[1].x, &v4[2].x, &v4[3].x};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t lo01 = __byte_perm(w[0][c], w[1][c], 0x5140), hi01 = __byte_perm(w[0][c], w[1][c], 0x7362);
      const uint32_t lo23 = __byte_perm(w[2][c], w[3][c], 0x5140), hi23 = __byte_perm(w[2][c], w[3][c], 0x7362);
      uint32_t* d = (uint32_t*)&sv[hh][dg * 16 + c * 4][sg * 4];
      d[0] = __byte_perm(lo01, lo23, 0x5410); d[32] = __byte_perm(lo01, lo23, 0x7632);
      d[64] = __byte_perm(hi01, hi23, 0x5410); d[96] = __byte_perm(hi01, hi23, 0x7632);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {   // V^T: 2 heads x 64 rows x 8 chunks (SW128)
    const int idx = tid + i * 256, hh = idx >> 9, d = (idx >> 3) & 63, c = idx & 7;
    *(uint4*)(vt + off + hh * plane + d * 128 + ((c ^ (d & 7)) << 4)) = *(const uint4*)&sv[hh][d][c * 16];
  }
}
void pf_launch(long q, long kc, long vc, long pt, long seqlens, long cu_q, long kg, long vt, long out, long opart, long lse,
               int B, int HQ, int HKV, int NP, int page, int NT, int gtiles, int MT, int nsplit, int win, double sl2, int rows,
               long stream) {
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(pf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_SMEM); set = true; }
  cudaStream_t st = (cudaStream_t)stream;
  pf_gather<<<dim3(gtiles, B, HKV / 2), 256, 0, st>>>((const uint8_t*)kc, (const uint8_t*)vc, (const int*)pt, (const int*)seqlens,
                                                     (const int*)cu_q, (uint8_t*)kg, (uint8_t*)vt, NP, page, NT, HKV, win);
  const PFP p{(const uint8_t*)q, (const uint8_t*)kg, (const uint8_t*)vt, (const int*)seqlens, (const int*)cu_q, (__nv_bfloat16*)out,
              (float*)opart, (float*)lse, B, HQ, HKV, NT, MT, nsplit, win, (float)sl2};
  pf_kernel<<<B * HKV * MT * nsplit, 512, PF_SMEM, st>>>(p);
  if (nsplit > 1) pf_combine<<<(rows + 7) / 8, 256, 0, st>>>((const float*)opart, (const float*)lse, (__nv_bfloat16*)out, rows, nsplit);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  PY_DEF(attn_launch);
  PY_DEF(fv_occupancy);
  PY_DEF(vr_launch);
  PY_DEF(vr_occupancy);
  PY_DEF(bd_set_cst);
  PY_DEF(pf_launch);
}
