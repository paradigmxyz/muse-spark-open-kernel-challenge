// Speculative-verify attention over a paged FP8 (e4m3) KV cache on Hopper (SM90a).
//
// For every request b with cache length len (the draft block's L = 8 new rows already in the cache)
// and every query head hq (G = 8 query heads per KV head, head dim 64):
//   o[b, j, hq] = softmax(scale * k_descale * q[b, j, hq] . K[b, :p + 1]) @ V[b, :p + 1] * v_descale,
//   p = len - L + j (causal inside the block), keys limited to the last `win` positions for a sliding layer.
// q is e4m3 (as FlashAttention-3's FP8 path receives it), QK and PV run as FP8 wgmma with fp32
// accumulation, the softmax is fp32 (exp2 with the log2(e)-folded scale), and P enters PV as e4m3.
//
// Two launches. verify_attn_kernel: grid (G CTAs, KV head pairs); the keys of all requests are cut into
// G equal ranges (a flat split, so one long request is spread over many SMs). A CTA has 4 consumer
// warpgroups (KV head h of the pair x chunk parity) and 1 producer warpgroup: producer warps copy whole
// 128-byte cache rows (both heads of the pair) of 64-key chunks into an NS-stage ring with cp.async and
// hand stages over by mbarrier; consumers run S = Q K^T (SS wgmma m64n64k32), an online softmax whose
// offset only moves when a score passes it, P = 2^(s - offset + 8) in e4m3, and O += P V^T (RS wgmma
// m64n72k32; 8 extra V^T rows of ones accumulate the row sums of the e4m3 P). Each CTA red.adds its
// partial rows at the common reference 2^(offset - 64). verify_attn_finalize: o = acc / l * v_descale
// to bf16, and re-zeroes the workspace for the next call (so CUDA graphs need no memset node).

#include <sgl_kernel/tensor.h>  // For TensorMatcher
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang::fp8_verify_attention_sm90 {

typedef __nv_bfloat16 bf16;

constexpr int D = 64, L = 8, C8 = 64, MAXB = 120, NS = 5, NT = 640;
constexpr float LOG2E = 1.4426950408889634f, REF = 64.f;

struct Params {
  const uint8_t* q;  // e4m3 [B * L, HQ, D]
  const int* lens;   // cache length per request, including the block's L rows
  const int* pt;     // page table [B, pts]
  long pts;
  const uint8_t* kc;  // e4m3 cache rows [rows, HKV, D]
  const uint8_t* vc;
  const float* ksc;  // k / v descale (one value)
  const float* vsc;
  float* acc;   // [B, P, L * 16, D], zero on entry
  float* lsum;  // [B, P, L * 16], zero on entry
  bf16* out;    // [B * L, HQ, D]
  int B, HQ, P, G, win, xov;
  uint32_t pslog, psmask, rowlog;
  float qk;  // softmax scale
};

// shared memory per pair half "sub" (the two warpgroups h = 0, 1 that take the same chunks): NS stages of
// 64 whole cache rows (K 64 x 128 | V 64 x 128, sw128) | 2 heads x 2 V^T buffers | Q of both heads | mbarriers
struct Smem {
  static constexpr int STG = 16384;
  static constexpr int OFF_VT = NS * STG, OFF_Q = OFF_VT + 4 * 5120, OFF_BAR = OFF_Q + 2 * 4096;
  static constexpr int WB = (OFF_BAR + 16 * NS + 1023) / 1024 * 1024;
  static constexpr int OFF_WG = 1024, BYTES = OFF_WG + 2 * WB + 1024;
};

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t e4x2(float lo, float hi) {  // lo -> low byte
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float qmax(float x) {
  x = fmaxf(x, __shfl_xor_sync(~0u, x, 1));
  return fmaxf(x, __shfl_xor_sync(~0u, x, 2));
}
__device__ __forceinline__ uint32_t su32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void nbar(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void fence_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
// smem matrix descriptors: 64-byte and 128-byte swizzle, K-major
__device__ __forceinline__ uint64_t dsw64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
__device__ __forceinline__ uint64_t dsw128(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ int sw64(int row, int col) {
  return row * 64 + ((((col >> 4) ^ (row >> 1)) & 3) << 4) + (col & 15);
}
__device__ __forceinline__ void red2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ void mb_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t par) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok)
        : "r"(a), "r"(par)
        : "memory");
  }
}
template <int R>
__device__ __forceinline__ void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(R));
}
template <int R>
__device__ __forceinline__ void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R));
}

// S[64 x 64] (+)= A[64 x 32] B[64 x 32]^T, both from shared memory
__device__ __forceinline__ void wg_ss_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
      "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// O[64 x 72] (+)= P[64 x 32] (registers) V^T[72 x 32]^T (shared memory)
__device__ __forceinline__ void wg_rs_n72(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
      "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, "
      "%33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}

// position of a warpgroup in the CTA's key range: request b, key t of its chunk, segment end e
struct It {
  int b, t, e;
  bool ok;
};

template <bool WIN>
__global__ void __launch_bounds__(NT, 1) verify_attn_kernel(const Params prm) {
  using S = Smem;
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
  int* off = (int*)sm;                                // [MAXB + 1] key prefix sums (+ xov per request)
  volatile int* misc = (volatile int*)(sm + (MAXB + 2) * 4);
  int* a0s = (int*)(sm + (MAXB + 4) * 4);  // [MAXB] first key of the window
  const int tid = threadIdx.x, lane = tid & 31, w = __shfl_sync(~0u, tid >> 5, 0), g = lane >> 2, c = lane & 3;
  const int pair = blockIdx.y, B = prm.B;

  if (w == 0) {
    int carry = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      int v = b0 + lane < B ? prm.lens[b0 + lane] : 0;
      if (WIN) {
        const int eff = min(v, prm.win + L - 1);
        if (b0 + lane < B) a0s[b0 + lane] = v - eff;
        v = eff;
      }
      if (b0 + lane < B) v += prm.xov;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(~0u, v, o);
        if (lane >= o) v += y;
      }
      if (b0 + lane < B) off[b0 + lane + 1] = v + carry;
      carry += __shfl_sync(~0u, v, 31);
    }
    if (lane == 0) off[0] = 0;
  }
  __syncthreads();
  const long T = off[B];
  const int cs = (int)((long)blockIdx.x * T / prm.G), ce = (int)((long)(blockIdx.x + 1) * T / prm.G);
  if (cs >= ce) return;
  for (int i = tid; i < B; i += NT) {
    if (off[i] <= cs && cs < off[i + 1]) misc[0] = i;
    if (off[i] < ce && ce <= off[i + 1]) misc[1] = i;
  }
  for (int i = tid; i < 4 * 2 * 64; i += NT) {  // V^T rows 64-71 of every buffer: e4m3(1.0) -> row sums
    const int wg = i >> 7, bb = (i >> 6) & 1, k = i & 63;
    ((uint2*)(sm + S::OFF_WG + (wg >> 1) * S::WB + S::OFF_VT + ((wg & 1) * 2 + bb) * 5120 + 4096))[k] =
        make_uint2(0x38383838u, 0x38383838u);
  }
  if (tid < 2) {
    const uint32_t bar = su32(sm + S::OFF_WG + tid * S::WB + S::OFF_BAR);
    for (int s_ = 0; s_ < NS; s_++) {
      mb_init(bar + 8 * s_, 64);          // full: the 2 producer warps of the pair half (noinc, per lane)
      mb_init(bar + 8 * (NS + s_), 256);  // empty: every consumer thread of both warpgroups
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  fence_async();
  __syncthreads();
  const int bf = misc[0], bl = misc[1];

  // chunk iterator of the pair half sub: chunks sub, sub + 2, ... of 64 keys of every segment in [bf, bl]
  auto seg = [&](It& x, int sub) {
    while (true) {
      if (x.b > bl) {
        x.ok = false;
        return;
      }
      const int o = off[x.b] + prm.xov, ab = WIN ? a0s[x.b] : 0;
      x.e = min(ce, off[x.b + 1]) - o + ab;
      x.t = max(cs - o, 0) + sub * C8 + ab;
      if (x.t < x.e) {
        x.ok = true;
        return;
      }
      x.b++;
    }
  };
  auto adv = [&](It& x, int sub) {
    x.t += 2 * C8;
    if (x.t >= x.e) {
      x.b++;
      seg(x, sub);
    }
  };

  if (w >= 16) {
    // ---- producer warp pw: pair half sub = pw >> 1, keys 32 hf .. 32 hf + 31 of each chunk. A lane copies
    // 16 bytes of a 128-byte row (both heads of the pair; 8 lanes per row, full-line requests).
    setmaxnreg_dec<40>();
    const int pw = w - 16, sub = pw >> 1, hf = pw & 1;
    const int lr = lane >> 3, c8 = lane & 7;
    const uint32_t wbh_s = su32(sm + S::OFF_WG + sub * S::WB);
    const uint32_t bf0 = wbh_s + S::OFF_BAR;
    const uint8_t* kbase = prm.kc + pair * 128 + 16 * c8;
    const uint8_t* vbase = prm.vc + pair * 128 + 16 * c8;
    const uint32_t pslog = prm.pslog, psmask = prm.psmask, rowlog = prm.rowlog;
    It x;
    x.b = bf;
    seg(x, sub);
    It xi = x;  // page ids one chunk ahead
    int id0 = 0;
    auto load_ids = [&](int& r0) {
      r0 = 0;
      if (xi.ok) {
        const int p0 = xi.t + 32 * hf + lane;
        const int* row = prm.pt + (long)xi.b * prm.pts;
        if (p0 < xi.e) r0 = __ldg(row + (p0 >> pslog));
        adv(xi, sub);
      }
    };
    load_ids(id0);
    int n = 0;
    while (x.ok) {
      const int st = n % NS;
      if (n >= NS) mb_wait(bf0 + 8 * (NS + st), ((n / NS) - 1) & 1);  // stage free (chunk n - NS read)
      int nx0;
      load_ids(nx0);
      const uint32_t base = wbh_s + st * S::STG;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int tl = lr + 4 * k, tok = 32 * hf + tl, pos = x.t + tok;
        const int pid = __shfl_sync(~0u, id0, tl);
        const uint32_t ro = ((((uint32_t)pid << pslog) | ((uint32_t)pos & psmask)) << rowlog);
        const uint32_t n16 = pos < x.e ? 16 : 0;
        const uint32_t so = tok * 128 + ((c8 ^ (tok & 7)) << 4);
        cp16(base + so, kbase + (n16 ? ro : 0u), n16);
        cp16(base + 8192 + so, vbase + (n16 ? ro : 0u), n16);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bf0 + 8 * st) : "memory");
      id0 = nx0;
      adv(x, sub);
      n++;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    return;
  }

  // ---- consumers
  setmaxnreg_inc<104>();  // 4 x 128 x 104 + 128 x 40 must fit the launch allocation (640 x ptxas count)
  const int wgi = w >> 2, w4 = w & 3, h = wgi & 1, sub = wgi >> 1;
  uint8_t* wb = sm + S::OFF_WG + sub * S::WB;
  const uint32_t wb_s = su32(wb), bar0 = wb_s + S::OFF_BAR;
  uint8_t* Qs = wb + S::OFF_Q + h * 4096;
  const float sc = prm.qk * *prm.ksc * LOG2E;
  It cur;
  cur.b = bf;
  seg(cur, sub);
  int n = 0;  // chunk counter (stage n % NS, V^T buffer n & 1)
  const uint32_t vt_s = wb_s + S::OFF_VT + h * 2 * 5120;
  // V^T: warp w4 takes keys 16 w4 .. +15 by 2 ldmatrix.x4.trans from the sw128 V rows (16-byte chunk
  // 4h + 2u + (lane >> 4) at chunk ^ (key & 7)) + 4 prmt + 2 stmatrix.x4 into the sw64 V^T (P-register key order)
  const int lkey = 16 * w4 + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld0 = lkey * 128 + ((((4 * h) + (lane >> 4)) ^ (lkey & 7)) << 4);
  const uint32_t vst0 = sw64(16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1), 16 * w4);
  // o: fp32 running output. Hopper's FP8 wgmma accumulates with reduced precision, so each chunk's P V^T goes
  // into a fresh tile (sharing registers with the scores s, dead once P is packed) and is added into o here.
  float o[36], s[36];
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  const uint64_t dq0 = dsw64(su32(Qs)), dk0 = dsw128(wb_s) + 4 * h, dvt0 = dsw64(vt_s);
  const long qrow = (long)prm.HQ * D;
  for (int b = bf; b <= bl; b++) {
    if (!(cur.ok && cur.b == b)) continue;
    const int len = off[b + 1] - off[b] - prm.xov + (WIN ? a0s[b] : 0), newlo = len - L;
    {  // Q of (b, head h): rows r = 8 j + gg (the previous segment's wgmmas were all waited)
      const int qd = lane >> 2, sb = lane & 3;
#pragma unroll
      for (int pass = 0; pass < 2; pass++) {
        const int r = pass * 32 + w4 * 8 + qd, j = r >> 3, gg = r & 7;
        const uint8_t* src = prm.q + (long)(b * L + j) * qrow + (pair * 16 + h * 8 + gg) * D + 16 * sb;
        *(uint4*)(Qs + sw64(r, 16 * sb)) = *(const uint4*)src;
      }
      fence_async();
      nbar(1 + wgi, 128);
    }
#pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float d0 = -INFINITY, d1 = -INFINITY;  // per-row offsets (log2 units); P = 2^(s * sc - d + 8)
    bool first = true;
    while (cur.ok && cur.b == b) {
      const int st = n % NS;
      mb_wait(bar0 + 8 * st, (n / NS) & 1);  // K/V of chunk n landed
      const uint32_t so = st * (S::STG >> 4), vo = (n & 1) * (5120 >> 4);
      wg_fence();
      wg_ss_n64(s, dq0, dk0 + so, 0);
      wg_ss_n64(s, dq0 + 2, dk0 + so + 2, 1);
      wg_commit();
      {  // this warp's quarter of V^T for chunk n while QK runs (buffer n & 1: PV(n - 2) is complete)
        const uint32_t stV = wb_s + st * S::STG + 8192 + vld0, vt_c = vt_s + (n & 1) * 5120 + vst0;
#pragma unroll
        for (int u = 0; u < 2; u++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                       : "r"(stV ^ (32u * u))
                       : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(vt_c + 2048u * u),
                       "r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)), "r"(prmt(r2, r3, 0x6420)),
                       "r"(prmt(r2, r3, 0x7531))
                       : "memory");
        }
      }
      fence_async();
      wg_wait0();  // QK done
#pragma unroll
      for (int e = 0; e < 32; ++e) asm volatile("" : "+f"(s[e])::"memory");
      mb_arrive(bar0 + 8 * (NS + st));  // K/V stage read (QK waited, V^T quarter built)
      const int t = cur.t, e = cur.e;
      {
        const int cnt = e - t;
        if (cnt < C8 || t + C8 - 1 > newlo || (WIN && t < newlo + L - prm.win)) {
          // rows 16 w4 + g (block token 2 w4) and 16 w4 + 8 + g (token 2 w4 + 1)
          const int lim0 = newlo + 2 * w4 - t, lim1 = lim0 + 1;
          const int lo0 = WIN ? lim0 - prm.win + 1 : -1, lo1 = lo0 + 1;
#pragma unroll
          for (int jn = 0; jn < 8; jn++)
#pragma unroll
            for (int q = 0; q < 2; q++) {
              const int nn = jn * 8 + 2 * c + q;
              const bool ok = nn < cnt;
              if (!(ok && nn <= lim0 && nn >= lo0)) s[4 * jn + q] = -INFINITY;
              if (!(ok && nn <= lim1 && nn >= lo1)) s[4 * jn + 2 + q] = -INFINITY;
            }
        }
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int jn = 0; jn < 8; jn++) {
          x0 = fmaxf(x0, fmaxf(s[4 * jn], s[4 * jn + 1]));
          x1 = fmaxf(x1, fmaxf(s[4 * jn + 2], s[4 * jn + 3]));
        }
        x0 *= sc;
        x1 *= sc;
        // the offset moves only when a score passes it (the first chunk, or rarely later)
        if (__any_sync(~0u, first || x0 > d0 || x1 > d1)) {
          x0 = fmaxf(d0, qmax(x0));
          x1 = fmaxf(d1, qmax(x1));
          const float a0 = x0 == -INFINITY ? 1.f : ex2(d0 - x0), a1 = x1 == -INFINITY ? 1.f : ex2(d1 - x1);
#pragma unroll
          for (int i = 0; i < 36; i += 4) {
            o[i] *= a0;
            o[i + 1] *= a0;
            o[i + 2] *= a1;
            o[i + 3] *= a1;
          }
          d0 = x0;
          d1 = x1;
          first = false;
        }
        const float u0 = d0 == -INFINITY ? 0.f : 8.f - d0, u1 = d1 == -INFINITY ? 0.f : 8.f - d1;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          uint32_t v[8];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float* xx = s + 4 * (4 * ks + q);
            v[2 * q] = e4x2(ex2(fmaf(xx[0], sc, u0)), ex2(fmaf(xx[1], sc, u0)));
            v[2 * q + 1] = e4x2(ex2(fmaf(xx[2], sc, u1)), ex2(fmaf(xx[3], sc, u1)));
          }
          pa[ks][0] = v[0] | (v[2] << 16);
          pa[ks][1] = v[1] | (v[3] << 16);
          pa[ks][2] = v[4] | (v[6] << 16);
          pa[ks][3] = v[5] | (v[7] << 16);
        }
      }
      nbar(1 + wgi, 128);  // V^T complete
      wg_fence();
      wg_rs_n72(s, pa[0], dvt0 + vo, 0);
      wg_rs_n72(s, pa[1], dvt0 + vo + 2, 1);
      wg_commit();
      wg_wait0();
#pragma unroll
      for (int e = 0; e < 36; ++e) asm volatile("" : "+f"(s[e])::"memory");
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
#pragma unroll
      for (int e = 0; e < 36; ++e) o[e] += s[e];
      adv(cur, sub);
      n++;
    }
    {  // segment end: rows at 2^(d - REF) -> red.add (verify_attn_finalize normalizes)
      const long base = (long)(b * prm.P + pair) * L * 16;
      const float f0 = d0 == -INFINITY ? 0.f : ex2(d0 - REF), f1 = d1 == -INFINITY ? 0.f : ex2(d1 - REF);
      const long r0 = base + (2 * w4) * 16 + h * 8 + g, r1 = r0 + 16;
#pragma unroll
      for (int jn = 0; jn < 8; jn++) {
        const int dd = jn * 8 + 2 * c;
        red2(prm.acc + r0 * D + dd, o[4 * jn] * f0, o[4 * jn + 1] * f0);
        red2(prm.acc + r1 * D + dd, o[4 * jn + 2] * f1, o[4 * jn + 3] * f1);
      }
      if (c == 0) {
        atomicAdd(prm.lsum + r0, o[32] * f0);
        atomicAdd(prm.lsum + r1, o[34] * f1);
      }
    }
    nbar(1 + wgi, 128);  // every warp done with Qs before the next segment rewrites it
  }
}

// grid (B, P, L), one warp per output row: o = acc / l * v_descale -> bf16; the workspace is left zeroed
__global__ void __launch_bounds__(512) verify_attn_finalize(const Params prm) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // (a no-op without programmatic dependent launch)
  const int b = blockIdx.x, pair = blockIdx.y, lane = threadIdx.x & 31, u = blockIdx.z * 16 + (threadIdx.x >> 5);
  const long row = (long)(b * prm.P + pair) * L * 16 + u;
  const int j = u >> 4, hq = pair * 16 + (u & 15);
  const float2 a = __ldcg((const float2*)(prm.acc + row * D + 2 * lane));
  const float ls = __ldcg(prm.lsum + row);
  const float iv = ls > 0.f ? *prm.vsc / ls : 0.f;
  *(__nv_bfloat162*)(prm.out + ((long)(b * L + j) * prm.HQ + hq) * D + 2 * lane) =
      __floats2bfloat162_rn(a.x * iv, a.y * iv);
  *(float2*)(prm.acc + row * D + 2 * lane) = make_float2(0.f, 0.f);
  __syncwarp();
  if (lane == 0) prm.lsum[row] = 0.f;
}

template <bool WIN>
void launch_main(const Params& p, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    host::RuntimeCheck(
        cudaFuncSetAttribute(verify_attn_kernel<WIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem::BYTES) ==
            cudaSuccess,
        "fp8 verify attention: shared memory attribute");
    init = true;
  }
  verify_attn_kernel<WIN><<<dim3(p.G, p.P), NT, Smem::BYTES, st>>>(p);
}

// q e4m3 [B * 8, HQ, 64]; k_cache / v_cache e4m3 [rows, HKV, 64] (rows = pages * page_size);
// page_table int32 [B, >= max pages]; cache_seqlens int32 [B]; k_descale / v_descale fp32 [1];
// acc fp32 [>= B * HKV / 2 * 128 * 64] and lsum fp32 [>= B * HKV / 2 * 128], zero on entry, zero on exit;
// out bf16 [B * 8, HQ, 64]. window: number of keys a query sees (its own included), 0 = all.
void run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView cache_seqlens,
    tvm::ffi::TensorView k_descale,
    tvm::ffi::TensorView v_descale,
    tvm::ffi::TensorView acc,
    tvm::ffi::TensorView lsum,
    tvm::ffi::TensorView out,
    int64_t page_size,
    int64_t num_ctas,
    int64_t window,
    double softmax_scale) {
  using namespace host;
  const int B = static_cast<int>(cache_seqlens.shape()[0]);
  const int HQ = static_cast<int>(q.shape()[1]);
  const int HKV = static_cast<int>(k_cache.shape()[1]);
  RuntimeCheck(q.shape()[0] == B * L && q.shape()[2] == D && HQ == 8 * HKV && HKV % 2 == 0, "fp8 verify attention: bad q shape");
  RuntimeCheck(B >= 1 && B <= MAXB, "fp8 verify attention: batch out of range");
  RuntimeCheck((HKV & (HKV - 1)) == 0 && (page_size & (page_size - 1)) == 0, "fp8 verify attention: page size / heads");
  cudaStream_t st = LaunchKernel::resolve_device(q.device());
  Params p;
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.lens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.pt = static_cast<const int*>(page_table.data_ptr());
  p.pts = page_table.stride(0);
  p.kc = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.vc = static_cast<const uint8_t*>(v_cache.data_ptr());
  p.ksc = static_cast<const float*>(k_descale.data_ptr());
  p.vsc = static_cast<const float*>(v_descale.data_ptr());
  p.acc = static_cast<float*>(acc.data_ptr());
  p.lsum = static_cast<float*>(lsum.data_ptr());
  p.out = static_cast<bf16*>(out.data_ptr());
  p.B = B;
  p.HQ = HQ;
  p.P = HKV / 2;
  p.G = static_cast<int>(num_ctas);
  p.win = static_cast<int>(window);
  p.xov = 512;  // virtual keys charged per request start when the key range is split
  p.pslog = __builtin_ctz(static_cast<unsigned>(page_size));
  p.psmask = static_cast<uint32_t>(page_size - 1);
  p.rowlog = __builtin_ctz(static_cast<unsigned>(HKV * D));
  p.qk = static_cast<float>(softmax_scale);
  if (window > 0) {
    launch_main<true>(p, st);
  } else {
    launch_main<false>(p, st);
  }
  RuntimeCheck(cudaGetLastError() == cudaSuccess, "fp8 verify attention: kernel launch failed");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B, p.P, L);
  cfg.blockDim = dim3(512);
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  RuntimeCheck(cudaLaunchKernelEx(&cfg, verify_attn_finalize, p) == cudaSuccess, "fp8 verify attention: finalize launch failed");
}

}  // namespace sglang::fp8_verify_attention_sm90
