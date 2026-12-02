// Muse Spark's NVFP4 routed experts on SM90 (W4A16) for batches of 1 to 256 tokens: one cooperative persistent kernel, one CTA per SM, 11 warps.
// Shapes: hidden and expert intermediate size HID, top-k 8, at most 32 local experts; E2M1 weight codes with an E4M3 scale per 16 K and an FP32 global scale per expert and matrix.
// One launch does what the Marlin path does in five: route the pairs, W13 (gate and up rows), silu(gate) * up, W2, the post-expert RMSNorm and the weighted sum.
// At these batch sizes the time is the weight read, which one launch keeps going from routing to the combine; a W2 item waits only for the W13 tiles of its K chunk.
// Roles, by warp:
// - warps 0-9 route first: each CTA groups this rank's (token, slot) pairs by local expert, the same way in every CTA;
// - warps 0-7 (NCW) consume work items: they dequantize a weight stage into BF16 MMA fragments (dqf) and multiply it with the stage's token rows (mma.sync m16n8k16);
// - warp 8 claims work items from a global counter, queues them for the CTA and copies their weight stages into a shared-memory ring;
// - warp 9 fills the token ring: x rows for W13 items; for W2 items, the intermediate rows once the W13 tiles that write them have set their flags, or for FFG groups silu(gate) * up of the wsf sums;
// - warp 10 finishes the W13 tiles split over K, sets the tiles' flags and counts each token's finished W2 stages.
// Then warps 0-7 combine: one CTA per token, looping when tokens outnumber CTAs, or (CK > 1) CK CTAs per token, each writing HID / CK columns.
// Each token's combine waits for its own W2 stage count; there is no grid barrier.
// The module compiles this source with NVRTC, with NTMAX (most 8-token tiles per group) defined in front.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
typedef long long i64;

#define NCW 8  // consumer warps
#define NTHR 352  // threads per CTA: consumer warps 0-7, weight-load warp 8, token-load warp 9, fixup warp 10
#define WSTAGE 18432  // bytes of a weight stage: 2 row tiles of 8192 bytes of code words and 1024 of scale pairs
#define HID 4096  // hidden and expert intermediate size
#define NKC 32  // K stages of 128 per matrix row (HID / 128); make_items assumes 32 (log2 5)
#define QD 8  // work-queue entries per CTA
// The dequantized BF16 weights are 2^-14 times the weights (E2M1 codes times 2^-126, block scales times 2^112); the global scales make it up in FP32.
#define GS_GAIN 16384.0f
// A weight stage is 2 row tiles of 128 rows by 2 K chunks of 64: per row tile i, its code words at i * 8192, its scale pairs at
// WS_SCALES + i * 1024; within those, K chunk h at h * 4096 (h * 512), then row p at p * 32 (p * 4). Global memory holds the same
// blocks per (expert, row tile, K chunk), so a stage is 4 bulk copies (see repack_experts).
#define WS_SCALES 16384
// PROF enables debug counters and cycle measurements; the module uses PROF 0.
#ifndef PROF
#define PROF 0
#endif
#ifndef ATQ
#define ATQ 0  // weight stages of an item issued after its first, before the warp claims the next item
#endif
// Words of P.sync, each on its own 128-byte line: grid barrier arrivals, its generation, the work-item counter.
#define SY_BAR 0
#define SY_GEN 32
// A W13 item of a group of at most 2 tokens over half of K: its FP32 sums go to wsf, and warp 9 adds the two halves and applies silu(gate) * up straight into the token ring.
#define FFG(T, len) ((T) <= 2 && (len) == NKC / 2)
// Empty: warp 9's stores into the token ring and the consumers' ldmatrix reads are both generic-proxy accesses, ordered by the ring's mbarriers.
#define FF_FENCE
#define SY_CTR 64
#define SY_NS 96  // slots and tokens of the last call of each parity: [SY_NS + parity], [SY_NS + 2 + parity]

struct Params {
  const unsigned char* w13p; const unsigned char* w2p;  // code words of the local experts, [E][rows / 128][64][128][8] int32
  const unsigned char* w13s; const unsigned char* w2s;  // their scale pairs, [E][rows / 128][64][128][2] int16 of two E4M3 bytes
  const float* gs13; const float* gs2;
  const u16* x; const int* ids; const float* tw; const u16* nw;
  u16* inter; float* y; float* ws; int* wscnt; u32* flags; u32* sync; u16* out; u64* dbg;
  float* y2; u32* tcnt; float* wsf;  // y of odd calls; W2 stages done per token, [token][parity]
  // Experts lstart + [0, lcount) are local: ids are global, the weights and global scales hold the local experts only.
  int bs, lstart, lcount, twmax, dw, db, maxg, ntcap, c1, c2, ct, tail, ck, pfs, nif, n1, nq;
  float eps;  // of the post-expert RMSNorm
  int wfirst;  // its form: rms_norm(x * w) if set, else rms_norm(x) * w
  // nq: most items a CTA holds that its consumers have not finished (0: the queue depth); n1: W13 items wanted per CTA before C1 chunks are split further; nif: most weight stages in flight per CTA (0: all of the ring); pfs: weight stages of each CTA's first item prefetched into L2 during routing
};

struct Smem {
  u64 *fullW, *emptyW, *fullB, *emptyB, *fullQ, *emptyQ, *doneQ;
  int4* q;
  int *misc, *cnt, *estart, *egb, *eq8, *gslot0, *gtb, *ge, *gT;
  float *gsc13, *gsc2;  // per group, the expert's global scales times GS_GAIN
  short *pslot, *stok, *sltp;
  unsigned char *ringW, *ringB;
  int bslot, hoff;
};

__device__ __forceinline__ unsigned char* bump(unsigned char*& p, int bytes, int align) {
  size_t a = ((size_t)p + align - 1) & ~(size_t)(align - 1);
  p = (unsigned char*)(a + bytes);
  return (unsigned char*)a;
}

__device__ __forceinline__ Smem layout(unsigned char* base, const Params& P) {
  Smem S;
  unsigned char* p = base;
  S.fullW = (u64*)bump(p, 16 * 8, 8); S.emptyW = (u64*)bump(p, 16 * 8, 8);
  S.fullB = (u64*)bump(p, 16 * 8, 8); S.emptyB = (u64*)bump(p, 16 * 8, 8);
  S.fullQ = (u64*)bump(p, QD * 8, 8); S.emptyQ = (u64*)bump(p, QD * 8, 8); S.doneQ = (u64*)bump(p, QD * 8, 8);
  S.q = (int4*)bump(p, QD * 16, 16);
  S.misc = (int*)bump(p, 32 * 4, 16);
  S.cnt = (int*)bump(p, 256 * 4, 16);
  S.estart = (int*)bump(p, 256 * 4, 16);
  S.egb = (int*)bump(p, 256 * 4, 16);
  S.eq8 = (int*)bump(p, 256 * 4, 16);
  S.gslot0 = (int*)bump(p, P.maxg * 4, 16);
  S.gtb = (int*)bump(p, P.maxg * 4, 16);
  S.ge = (int*)bump(p, P.maxg * 4, 16);
  S.gT = (int*)bump(p, P.maxg * 4, 16);
  S.gsc13 = (float*)bump(p, P.maxg * 4, 16);
  S.gsc2 = (float*)bump(p, P.maxg * 4, 16);
  S.pslot = (short*)bump(p, P.bs * 8 * 2, 16);
  S.stok = (short*)bump(p, P.bs * 8 * 2, 16);
  S.sltp = (short*)bump(p, P.bs * 8 * 2, 16);
  S.ringW = bump(p, P.dw * WSTAGE, 128);
  S.bslot = P.twmax * 256;
  S.hoff = P.twmax * 128;
  S.ringB = bump(p, P.db * S.bslot, 1024);
  return S;
}

// With a dbg buffer, the global timer in ns into slot i (0-15) of the CTA's 32; the module passes no dbg buffer.
__device__ __forceinline__ void stamp(const Params& P, int i) {
  if (P.dbg) { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); P.dbg[blockIdx.x * 32 + i] = t; }
}
__device__ __forceinline__ u64 clk() { u64 t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
// With PROF and a dbg buffer, add v to the CTA's profiling slot i (16-31).
__device__ __forceinline__ void padd(const Params& P, int i, u64 v) { if (PROF && P.dbg) P.dbg[blockIdx.x * 32 + i] += v; }

__device__ __forceinline__ u32 su32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* b, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u64* b, u32 tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(u64* b, u32 par) {
  u32 ok;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su32(b)), "r"(par) : "memory");
  } while (!ok);
}
// Items of at most U2NT 8-token tiles wait for two stages at a time (run_item).
#define U2NT 2
// Both barriers tested in one round trip; a stage not yet complete falls back to the waits one by one.
__device__ __forceinline__ void mbar_wait2(u64* a, u32 pa, u64* b, u32 pb) {
  u32 ok;
  asm volatile("{\n .reg .pred p, q;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%3], %4;\n and.pred p, p, q;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(su32(a)), "r"(pa), "r"(su32(b)), "r"(pb) : "memory");
  if (!ok) { mbar_wait(a, pa); mbar_wait(b, pb); }
}
__device__ __forceinline__ void mbar_wait4(u64* a, u32 pa, u64* b, u32 pb, u64* c, u32 pc, u64* d, u32 pd) {
  u32 ok;
  asm volatile("{\n .reg .pred p, q, r, s;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%3], %4;\n"
               " mbarrier.try_wait.parity.shared::cta.b64 r, [%5], %6;\n mbarrier.try_wait.parity.shared::cta.b64 s, [%7], %8;\n"
               " and.pred p, p, q;\n and.pred r, r, s;\n and.pred p, p, r;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(su32(a)), "r"(pa), "r"(su32(b)), "r"(pb), "r"(su32(c)), "r"(pc), "r"(su32(d)), "r"(pd) : "memory");
  if (!ok) { mbar_wait(a, pa); mbar_wait(b, pb); mbar_wait(c, pc); mbar_wait(d, pd); }
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, u32 bytes, u64* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(b)) : "memory");
}
__device__ __forceinline__ void tma_load_hint(void* dst, const void* src, u32 bytes, u64* b, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(b)), "l"(pol) : "memory");
}
__device__ __forceinline__ u32 ld_acquire(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_release(u32* p, u32 v) { asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ u32 atom_add(u32* p, u32 v) { u32 r; asm volatile("atom.add.relaxed.gpu.global.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }
// atom_add for one thread with an operand that ptxas cannot prove warp-uniform, so it is not turned into a warp-aggregated atomic,
// whose shuffle of the result would stall the thread until the atomic returns.
__device__ __forceinline__ u32 atom_add1(u32* p, u32 v) { u32 r; asm volatile("atom.add.relaxed.gpu.global.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory"); return r; }
__device__ __forceinline__ void red_u32(u32* p, u32 v) { asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_arrive(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void red_v4(float* p, const float* v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void bar_route() { asm volatile("bar.sync 2, 320;" ::: "memory"); }
__device__ __forceinline__ u16 f2bf(float x) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r; }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ float bf16r(float x) { return __uint_as_float(((u32)f2bf(x)) << 16); }
__device__ __forceinline__ float4 bf16r4(float4 a) { return make_float4(bf16r(a.x), bf16r(a.y), bf16r(a.z), bf16r(a.w)); }
// One pair's term of the combine, in the order of SGLang's fused_post_expert_norm_weighted_sum.
__device__ __forceinline__ float norm_term(float x, float w, float r, float s, int wfirst) { return (wfirst ? x * w * r : x * r * w) * s; }
// silu(gate) * up as SGLang's silu_and_mul computes it on the BF16 GEMM outputs.
__device__ __forceinline__ float silu_mul(float gate, float up) {
  const float g = bf16r(gate);
  return g / (1.0f + expf(-g)) * bf16r(up);
}
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ u32 lds32(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }

// One code word q of a row (the 8 E2M1 codes lane c of a quad needs from a K group of 32) and its scale pair sc (the E4M3 scales of the
// group's two K16 slices, slice 0 in the low byte) -> r[0..3]: BF16x2 weights times 2^-14 at K 2c, 2c + 1 and 2c + 8, 2c + 9 of slice 0, then slice 1.
// Code bits sit in the word (repack_experts) so that each pair, masked with 0x81C081C0, has a code's sign, exponent and mantissa at BF16 bits
// 15, 8-7 and 6, which is the code times 2^-126; pairs 0, 1 and 2 are the word, the word shifted left by 3 and the word rotated left by 6,
// pair 3 the rotated word spread by one multiply. The scale converts exactly to F16, and shifting out 3 zero mantissa bits and adding 224
// to the exponent makes it the BF16 scale times 2^112; the products are exact.
__device__ __forceinline__ void dqf(u32 q, u16 sc, u32* r) {
  asm("{\n"
      ".reg .b32 s, slo, shi, t, r6;\n"
      ".reg .b16 lo, hi;\n"
      "cvt.rn.f16x2.e4m3x2 s, %5;\n"
      "shr.b32 s, s, 3;\n"
      "add.u32 s, s, 0x70007000;\n"
      "mov.b32 {lo, hi}, s;\n"
      "mov.b32 slo, {lo, lo};\n"
      "mov.b32 shi, {hi, hi};\n"
      "and.b32 t, %4, 0x81C081C0;\n"
      "mul.rn.bf16x2 %0, t, slo;\n"
      "shl.b32 t, %4, 3;\n"
      "and.b32 t, t, 0x81C081C0;\n"
      "mul.rn.bf16x2 %1, t, slo;\n"
      "shf.l.wrap.b32 r6, %4, %4, 6;\n"
      "and.b32 t, r6, 0x81C081C0;\n"
      "mul.rn.bf16x2 %2, t, shi;\n"
      "and.b32 t, r6, 0x001B001B;\n"
      "mul.lo.u32 t, t, 0x4108;\n"
      "and.b32 t, t, 0x81C081C0;\n"
      "mul.rn.bf16x2 %3, t, shi;\n"
      "}\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(q), "h"(sc));
}

__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Ring {
  int ws, wp, bs, bp;
  u64 tw, tb, st, stn, tc, ti, td, tp, ls, le, w0, b0;  // profiling: cycles waiting for weights and for tokens, stages, stages x tiles, cycles computing stages, cycles in items
  __device__ void next(int dw, int db) {
    if (++ws == dw) { ws = 0; wp ^= 1; }
    if (++bs == db) { bs = 0; bp ^= 1; }
  }
};

// One stage: W is a weight stage, B a token slot: K half h at h * hoff, 8 * NT rows of 128 bytes, 16-byte chunk c of row r at chunk c ^ (r & 7).
// Warp w computes rows (w & 3) * 32 .. + 31 of the stage's row tile w >> 2 as two m tiles of 16, whose rows g and g + 8 (hi = 0, 1)
// are the rows 16 hi + 8 m + g of the warp's 32: W13 rows alternate 8 gate rows and the same 8 up rows, so m tile 0 is gate rows, 1 up rows.
// Byte offsets of a consumer lane within a weight stage (codes and scales of its row 8 m + g; rows 16 hi further are 512 and 64 bytes on)
// and a token slot (ldmatrix row addresses of steps 0-1 and 2-3 per K half), computed once per warp so that the stage loop does not rebuild them.
struct Lane { u32 wq, ws, b[2][2]; };
__device__ __forceinline__ Lane lane_offsets(int warp, int lane, int hoff) {
  Lane L;
  const int row = (warp & 3) * 32 + (lane >> 2);
  L.wq = (warp >> 2) * 8192 + row * 32 + (lane & 3) * 8;
  L.ws = WS_SCALES + (warp >> 2) * 1024 + row * 4;
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int x = 0; x < 2; x++) L.b[h][x] = h * hoff + (lane & 7) * 128 + ((((lane >> 3) + 4 * x) ^ (lane & 7)) << 4);
  return L;
}

// Global byte offsets of the code words and the scale pairs of row tile i (0 or 1) of the stage (local expert e, 256-row tile rt, K chunk kc)
// of a matrix of nrt 256-row tiles per expert.
__device__ __forceinline__ size_t stage_codes(int e, int nrt, int rt, int i, int kc) { return ((size_t)((e * nrt + rt) * 2 + i) * 64 + 2 * kc) * 4096; }
__device__ __forceinline__ size_t stage_scales(int e, int nrt, int rt, int i, int kc) { return ((size_t)((e * nrt + rt) * 2 + i) * 64 + 2 * kc) * 512; }

__device__ __forceinline__ void ldsm4(u32 a, u32* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// The A fragments of K half h of a stage: a[m][s] for m tile m and k16 step s; step s = 2 G + sl is slice sl of the row's K group G.
__device__ __forceinline__ void dq_half(u32 W, const Lane& L, int h, u32 (&a)[2][4][4]) {
#pragma unroll
  for (int m = 0; m < 2; m++) {
    u32 r[2][2][4];  // [hi][G][pair]
#pragma unroll
    for (int hi = 0; hi < 2; hi++) {
      const uint2 w = lds64(W + L.wq + (16 * hi + 8 * m) * 32 + h * 4096);
      const u32 sp = lds32(W + L.ws + (16 * hi + 8 * m) * 4 + h * 512);
      dqf(w.x, (u16)(sp & 0xffff), r[hi][0]);
      dqf(w.y, (u16)(sp >> 16), r[hi][1]);
    }
#pragma unroll
    for (int G = 0; G < 2; G++)
#pragma unroll
      for (int sl = 0; sl < 2; sl++) {
        u32* f = a[m][2 * G + sl];
        f[0] = r[0][G][2 * sl]; f[1] = r[1][G][2 * sl]; f[2] = r[0][G][2 * sl + 1]; f[3] = r[1][G][2 * sl + 1];
      }
  }
}

template <int NT>
__device__ __forceinline__ void stage_compute(float (&acc)[2][NT][4], u32 W, u32 B, const Lane& L) {
#pragma unroll
  for (int h = 0; h < 2; h++) {
    u32 a[2][4][4];
    dq_half(W, L, h, a);
#pragma unroll
    for (int j = 0; j < NT; j++) {
      u32 b[8];
      ldsm4(B + L.b[h][0] + j * 1024, b);
      ldsm4(B + L.b[h][1] + j * 1024, b + 4);
#pragma unroll
      for (int s = 0; s < 4; s++) { mma(acc[0][j], a[0][s], b[2 * s], b[2 * s + 1]); mma(acc[1][j], a[1][s], b[2 * s], b[2 * s + 1]); }
    }
  }
}


// A work item: stages [k0, k1) of row tile rt of group gi in a phase (1: W13, 2: W2).
template <int NT>
__device__ __forceinline__ void run_item(const Params& P, const Smem& S, int phase, int gi, int rt, int k0, int k1,
                                         Ring& R, const Lane& L, int warp, int lane, int tid, u32 epoch, int fw) {
  float acc[2][NT][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) acc[m][j][r] = 0.f;
  if (PROF) R.ls = clk();
  int kc = k0;
#if U2NT
  if constexpr (NT <= U2NT) {
    while (kc + 1 < k1) {
      const int ws1 = R.ws + 1 == P.dw ? 0 : R.ws + 1, bs1 = R.bs + 1 == P.db ? 0 : R.bs + 1;
      const u32 wp1 = R.ws + 1 == P.dw ? R.wp ^ 1 : R.wp, bp1 = R.bs + 1 == P.db ? R.bp ^ 1 : R.bp;
      mbar_wait4(&S.fullW[R.ws], R.wp, &S.fullB[R.bs], R.bp, &S.fullW[ws1], wp1, &S.fullB[bs1], bp1);
      stage_compute<NT>(acc, su32(S.ringW) + R.ws * WSTAGE, su32(S.ringB) + R.bs * S.bslot, L);
      stage_compute<NT>(acc, su32(S.ringW) + ws1 * WSTAGE, su32(S.ringB) + bs1 * S.bslot, L);
      __syncwarp();
      if (lane == 0) { mbar_arrive(&S.emptyW[R.ws]); mbar_arrive(&S.emptyB[R.bs]); mbar_arrive(&S.emptyW[ws1]); mbar_arrive(&S.emptyB[bs1]); }
      R.next(P.dw, P.db);
      R.next(P.dw, P.db);
      kc += 2;
    }
  }
#endif
  while (kc < k1) {
    mbar_wait2(&S.fullW[R.ws], R.wp, &S.fullB[R.bs], R.bp);
    stage_compute<NT>(acc, su32(S.ringW) + R.ws * WSTAGE, su32(S.ringB) + R.bs * S.bslot, L);
    __syncwarp();
    if (lane == 0) { mbar_arrive(&S.emptyW[R.ws]); mbar_arrive(&S.emptyB[R.bs]); }
    R.next(P.dw, P.db);
    kc++;
  }
  if (PROF) R.le = clk();
  const int tb = S.gtb[gi];
  const bool split = !(k0 == 0 && k1 == NKC);
  const int g = lane >> 2, t = lane & 3;
  const int T = S.gT[gi];
  if (phase == 1) {
    if (split) {
      if (FFG(T, k1 - k0)) {
        // Partial sums of this chunk as (gate, up) pairs [token][intermediate column] in the chunk's own workspace slot; W2 token rows add the chunks.
        float* fp = P.wsf + 128 + ((size_t)(tb * 32 + rt) * 2 + (k0 ? 1 : 0)) * 2048;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int tok = 2 * t + (r & 1);
          if (tok < T) __stcg((float2*)(fp + (tok * 128 + 16 * warp + 8 * (r >> 1) + g) * 2), make_float2(acc[0][0][r], acc[1][0][r]));
        }
        return;
      }
      // Partial sums into the tile's workspace, laid out [warp][m][j][lane][4]; the fixup warp counts the stages and finishes the tile.
      float* wp = P.ws + (size_t)(tb * 32 + rt * NT) * 2048 + warp * 2 * NT * 128 + lane * 4;
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int j = 0; j < NT; j++)
          if (8 * j + 2 * t < T) red_v4(wp + (m * NT + j) * 128, acc[m][j]);  // lanes of padding token columns only add zeros
      return;
    }
    // silu(gate) * up as BF16 into the intermediate: [K chunk of 64 = 2 rt + (warp >> 2)][padded slot][64], 16-byte chunks swizzled by slot.
    const float sc = S.gsc13[gi];
    u16* ib = P.inter + ((size_t)(rt * 2 + (warp >> 2)) * P.ntcap * 8 + (size_t)tb * 8) * 64 + g;
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int tok = 8 * j + 2 * t + (r & 1);
        if (tok < T) {
          float gt = acc[0][j][r] * sc, up = acc[1][j][r] * sc;
          float v = silu_mul(gt, up);
          const int c = (2 * warp + (r >> 1)) & 7;
          ib[tok * 64 + ((c ^ (tok & 7)) << 3)] = f2bf(v);
        }
      }
    // The flag is set by warp 10 once all consumer warps have arrived on the item's doneQ (release at CTA scope, then st.release at GPU scope).
  } else {
    // y rows in FP32: stored by whole tiles, added by chunks of split tiles (y is zero between calls). acc[m][j][r] is row 16 (r >> 1) + 8 m + g of the warp's 32.
    const float sc = S.gsc2[gi];
    float* yb = (((epoch - 1) & 1) ? P.y2 : P.y) + (size_t)S.gslot0[gi] * HID + 256 * rt + 32 * warp + g;
#if NTMAX <= 4
    if (split) {
      const bool gb = g & 2, gc = g & 1;
      float* yv = yb - g + 4 * (2 * (g & 3) + (g >> 2));  // rows 4c..4c+3 of the warp's 32, c = 2 (g & 3) + (g >> 2)
#pragma unroll
      for (int j = 0; j < NT; j++)
#pragma unroll
        for (int s = 0; s < 2; s++) {
          // Lane g & 3 holds element g & 3 of quads (2q + (g >> 2)), q = 0..3; afterwards all 4 elements of quad q = g & 3.
          const float a0 = acc[0][j][s] * sc, a1 = acc[1][j][s] * sc, a2 = acc[0][j][2 + s] * sc, a3 = acc[1][j][2 + s] * sc;  // rows g, 8 + g, 16 + g, 24 + g
          const float r0 = __shfl_xor_sync(~0u, gb ? a0 : a2, 8), r1 = __shfl_xor_sync(~0u, gb ? a1 : a3, 8);
          const float k0 = gb ? a2 : a0, k1 = gb ? a3 : a1;
          const float u0 = __shfl_xor_sync(~0u, gc ? k0 : k1, 4), u1 = __shfl_xor_sync(~0u, gc ? r0 : r1, 4);
          const float kk = gc ? k1 : k0, rr = gc ? r1 : r0;
          const float A0 = gc ? u0 : kk, A1 = gc ? kk : u0, B0 = gc ? u1 : rr, B1 = gc ? rr : u1;
          const float v[4] = {gb ? B0 : A0, gb ? B1 : A1, gb ? A0 : B0, gb ? A1 : B1};
          if (8 * j + 2 * t + s < T) red_v4(yv + (size_t)(8 * j + 2 * t + s) * HID, v);
        }
      return;
    }
#endif
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int m = 0; m < 2; m++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int tok = 8 * j + 2 * t + (r & 1);
          if (tok < T) {
            float* yp = yb + (size_t)tok * HID + 8 * m + 16 * (r >> 1);
            const float v = acc[m][j][r] * sc;
            if (split) red_f32(yp, v); else *yp = v;
          }
        }
  }
}

// Epilogue of a split W13 tile once all its chunks are in the workspace, by one warp: reads and re-zeroes the workspace, writes the
// intermediate like the consumer epilogue does for warp w, and sets the tile's flag.
__device__ __forceinline__ void fixup(const Params& P, const Smem& S, int gi, int rt, int lane, u32 epoch) {
  const int T = S.gT[gi], NT = (T + 7) >> 3, tb = S.gtb[gi];
  const int g = lane >> 2, t = lane & 3;
  const float sc = S.gsc13[gi];
  float* wt = P.ws + (size_t)(tb * 32 + rt * NT) * 2048 + lane * 4;
  u16* ib = P.inter + ((size_t)rt * 2 * P.ntcap * 8 + (size_t)tb * 8) * 64 + g;
  const int ne = 8 * NT;
  for (int b = 0; b < ne; b += 8) {
    float4 gv[8], uv[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int ei = b + u, w = ei / NT, j = ei - w * NT;
      if (ei < ne && 8 * j + 2 * t < T) {  // entries of padding token columns stay zero
        float* p = wt + w * 2 * NT * 128 + j * 128;
        gv[u] = __ldcg((const float4*)p);
        uv[u] = __ldcg((const float4*)(p + NT * 128));
      }
    }
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int ei = b + u, w = ei / NT, j = ei - w * NT;
      if (ei < ne && 8 * j + 2 * t < T) {
        float* p = wt + w * 2 * NT * 128 + j * 128;
        __stcg((float4*)p, make_float4(0.f, 0.f, 0.f, 0.f));
        __stcg((float4*)(p + NT * 128), make_float4(0.f, 0.f, 0.f, 0.f));
        const float ga[4] = {gv[u].x, gv[u].y, gv[u].z, gv[u].w}, ua[4] = {uv[u].x, uv[u].y, uv[u].z, uv[u].w};
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int tok = 8 * j + 2 * t + (r & 1);
          if (tok < T) {
            float gt = ga[r] * sc, up = ua[r] * sc;
            float v = silu_mul(gt, up);
            const int c = (2 * w + (r >> 1)) & 7;
            ib[(size_t)(w >> 2) * P.ntcap * 8 * 64 + tok * 64 + ((c ^ (tok & 7)) << 3)] = f2bf(v);
          }
        }
      }
    }
  }
  __syncwarp();
  if (lane == 0) st_release(&P.flags[gi * 32 + rt], epoch);
}

// Work items, in order: W13 tiles (group-major, then row tile) in chunks of C1 stages; then W2 by group, then K chunk of C2 stages,
// then row tile, so a W2 item needs only the W13 tiles of its K chunk; the last items are split into chunks of CT stages.
struct Items {
  int i1, n2m, tot, s1, s2, sd;
};

__device__ __forceinline__ int ilog2(int v) { return 31 - __clz(v); }

__device__ __forceinline__ Items make_items(const Params& P, int ng) {
  // Shifts only (C1, C2, CT and NKC are powers of two): divisions here delay every warp's first item.
  const int tiles1 = ng * 32, tiles2 = ng * 16, n = gridDim.x;
  int l1 = ilog2(P.c1), l2 = ilog2(P.c2);
  while (l1 > 2 && (tiles1 << (5 - l1)) < P.n1 * n) l1--;
  while (l2 > 2 && (tiles2 << (5 - l2)) < 2 * n) l2--;
  const int lt = min(ilog2(P.ct), l2);
  Items I;
  I.s1 = 5 - l1; I.s2 = 5 - l2; I.sd = l2 - lt;
  const int n2 = tiles2 << I.s2;
  const int tc = min(n2, (P.tail * n + (1 << l2) - 1) >> l2);
  I.i1 = tiles1 << I.s1;
  I.n2m = n2 - tc;
  I.tot = I.i1 + I.n2m + (tc << I.sd);
  return I;
}

// Item i as {phase (0 past the end), group, row tile, k0 | k1 << 8}.
__device__ __forceinline__ int4 decode(const Items& I, int i) {
  if (i >= I.tot) return make_int4(0, 0, 0, 0);
  if (i < I.i1) {
    const int tile = i >> I.s1, len = NKC >> I.s1, k0 = (i & ((1 << I.s1) - 1)) * len;
    return make_int4(1, tile >> 5, tile & 31, k0 | ((k0 + len) << 8));
  }
  const int j = i - I.i1;
  int m = j, sub = 0, len = NKC >> I.s2;
  if (j >= I.n2m) { const int q = j - I.n2m; m = I.n2m + (q >> I.sd); sub = q & ((1 << I.sd) - 1); }
  const int gi = m >> (4 + I.s2), r = m & ((16 << I.s2) - 1);
  int k0 = (r >> 4) * len;
  if (j >= I.n2m) { len >>= I.sd; k0 += sub * len; }
  return make_int4(2, gi, r & 15, k0 | ((k0 + len) << 8));
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) moe_kernel(const Params P) {
  extern __shared__ __align__(128) unsigned char smem[];
  const Smem S = layout(smem, P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NP = P.bs * 8;
  const int lc = P.lcount;
  int* wcnt = (int*)S.ringW;  // [8 warps][lc], routing scratch, before the ring is used

  if (tid == 0) { stamp(P, 0); padd(P, 30, clk()); }
  u32 first = 0;
  if (tid == 10 * 32) first = atom_add(P.sync + SY_CTR, 1);  // the first work item, its latency hidden by routing; warp 10 passes it to warp 8 in misc[5]
  // x rows into L2 while routing runs: the first token stages otherwise queue behind every CTA's first weight stages.
  if (tid == 10 * 32) {
    if (blockIdx.x == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(P.nw), "r"(HID * 2) : "memory");  // for the combine
    for (int r = blockIdx.x; r < P.bs; r += gridDim.x) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(P.x + (size_t)r * HID), "r"(HID * 2) : "memory");
  }
  float s13 = 0.f, s2 = 0.f;  // warp 0: global scales of local experts 0-31 times GS_GAIN, loaded early for the same reason
  if (warp == 0 && lane < lc) { s13 = __ldg(P.gs13 + lane) * GS_GAIN; s2 = __ldg(P.gs2 + lane) * GS_GAIN; }
  u32 sn0 = 0, sn1 = 0, sb0 = 0, sb1 = 0, sg = 0;  // thread 0: the sync words, stored to shared memory after its routing-id loads issue
  if (tid == 0) {
    for (int i = 0; i < P.dw; i++) { mbar_init(&S.fullW[i], 1); mbar_init(&S.emptyW[i], NCW); }
    for (int i = 0; i < P.db; i++) mbar_init(&S.emptyB[i], NCW);
    for (int i = 0; i < P.db; i++) mbar_init(&S.fullB[i], 32);
    for (int i = 0; i < QD; i++) { mbar_init(&S.fullQ[i], 1); mbar_init(&S.emptyQ[i], NCW + 2); mbar_init(&S.doneQ[i], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    volatile u32* sv = P.sync;  // independent loads, one wait (the kernel boundary orders them after the previous call)
    sn0 = sv[SY_NS]; sn1 = sv[SY_NS + 1]; sb0 = sv[SY_NS + 2]; sb1 = sv[SY_NS + 3]; sg = sv[SY_GEN];
  }
  if (warp == 10) {
    // While warps 0-9 route, the L2 prefetch of the first weight stages of this CTA's first item, which routing would otherwise delay
    // by about 2 us of idle DRAM. Group g is then known from expert counts alone: groups are numbered by expert, ceil(count / TW) each.
    if (NP <= 512 && lc <= 32) {
      int* c10 = (int*)(S.ringW + 2048);  // the ring is unused until routing ends
      c10[lane] = 0;
      __syncwarp();
      for (int p = lane; p < NP; p += 32) { const int e = __ldg(P.ids + p) - P.lstart; if (e >= 0 && e < lc) atomicAdd(c10 + e, 1); }
      __syncwarp();
      const int c = lane < lc ? c10[lane] : 0, G = (c + P.twmax - 1) / P.twmax;
      int iG = G;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffffu, iG, o); if (lane >= o) iG += a; }
      const int ng = min(__shfl_sync(0xffffffffu, iG, 31), P.maxg);
      const u32 f = __shfl_sync(0xffffffffu, first, 0);
      if (ng > 0) {
        const int4 it = decode(make_items(P, ng), (int)f);
        const u32 own = __ballot_sync(0xffffffffu, G > 0 && iG - G <= it.y && it.y < iG);
        const int k0 = it.w & 255, ns = min((it.w >> 8) - k0, P.pfs);
        if (it.x == 1 && own && lane < ns) {
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const unsigned char* cs = P.w13p + stage_codes(__ffs(own) - 1, 32, it.z, i, k0 + lane);
            const unsigned char* ss = P.w13s + stage_scales(__ffs(own) - 1, 32, it.z, i, k0 + lane);
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(cs), "r"(8192) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ss), "r"(1024) : "memory");
          }
        }
      }
    }
    if (lane == 0) S.misc[5] = (int)first;
  } else {
    // Local expert of each pair, or -1; the pair-slot array holds it until the second routing pass.
    for (int p = tid; p < NP; p += 320) {
      int e = __ldg(P.ids + p) - P.lstart;
      S.pslot[p] = (e >= 0 && e < lc) ? (short)e : (short)-1;
    }
    for (int i = tid; i < 8 * lc; i += 320) wcnt[i] = 0;
  }
  if (tid == 0) {
    S.misc[0] = (int)sg;
    S.misc[6] = (int)((sg & 1) ? sn0 : sn1);  // y rows the previous call left in the other buffer
    S.misc[7] = (int)((sg & 1) ? sb0 : sb1);  // its tokens, whose counters of the other parity are reset in this call
  }
  // Routing barriers include warps 0-9 only; warp 10 joins at the end of routing.
  if (warp < 10) bar_route();
  if (tid == 0) stamp(P, 8);
  // Routing passes over warps 2..9, each over a contiguous range of pairs, so slots are deterministic.
  const int rw = warp < 10 ? warp - 2 : -1;
  const int chunk = (((NP + 7) / 8) + 31) & ~31;
  const int p0 = rw * chunk, p1 = min(NP, p0 + chunk);
  u32 ltmask;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(ltmask));
  if (rw >= 0) {
    for (int base = p0; base < p1; base += 32) {
      int p = base + lane;
      int e = p < p1 ? S.pslot[p] : -1;
      u32 m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (m & ltmask) == 0) wcnt[rw * lc + e] += __popc(m);
    }
  }
  if (warp < 10) bar_route();
  if (tid == 0) stamp(P, 9);
  for (int e = tid; e < lc; e += NTHR) {
    int s = 0;
    for (int w = 0; w < 8; w++) { int c = wcnt[w * lc + e]; wcnt[w * lc + e] = s; s += c; }
    S.cnt[e] = s;
  }
  if (warp < 10) bar_route();
  if (warp == 0) {
    // Slots by expert; groups of at most twmax tokens per expert, each with its first padded 8-row tile.
    int run = 0, runG = 0, runN = 0;
    for (int base = 0; base < lc; base += 32) {
      int e = base + lane;
      if (base && e < lc) { s13 = __ldg(P.gs13 + e) * GS_GAIN; s2 = __ldg(P.gs2 + e) * GS_GAIN; }
      int c = e < lc ? S.cnt[e] : 0;
      int G = (c + P.twmax - 1) / P.twmax;
      int q8 = G ? ((((c + G - 1) / G) + 7) & ~7) : 0;
      int nts = G ? (G - 1) * (q8 >> 3) + ((c - (G - 1) * q8 + 7) >> 3) : 0;
      int ic = c, iG = G, iN = nts;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int a = __shfl_up_sync(0xffffffffu, ic, o), b = __shfl_up_sync(0xffffffffu, iG, o), d = __shfl_up_sync(0xffffffffu, iN, o);
        if (lane >= o) { ic += a; iG += b; iN += d; }
      }
      if (e < lc) {
        const int es = run + ic - c, gb = runG + iG - G;
        int tb = runN + iN - nts;
        S.estart[e] = es; S.egb[e] = gb; S.eq8[e] = q8;
        for (int k = 0; k < G; k++) {
          const int gi = gb + k, T = min(q8, c - k * q8);
          if (gi < P.maxg) { S.ge[gi] = e; S.gslot0[gi] = es + k * q8; S.gT[gi] = T; S.gtb[gi] = tb; S.gsc13[gi] = s13; S.gsc2[gi] = s2; }
          tb += (T + 7) >> 3;
        }
      }
      run += __shfl_sync(0xffffffffu, ic, 31);
      runG += __shfl_sync(0xffffffffu, iG, 31);
      runN += __shfl_sync(0xffffffffu, iN, 31);
    }
    if (lane == 0) { S.misc[2] = min(runG, P.maxg); S.misc[3] = run; S.misc[4] = runN; }
  }
  if (warp < 10) bar_route();
  if (tid == 0) stamp(P, 10);
  if (rw >= 0) {
    for (int base = p0; base < p1; base += 32) {
      int p = base + lane;
      int e = p < p1 ? S.pslot[p] : -1;
      u32 m = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        int off = wcnt[rw * lc + e] + __popc(m & ltmask);
        int slot = S.estart[e] + off;
        int k = off / S.eq8[e];
        S.stok[slot] = (short)(p >> 3);
        S.sltp[slot] = (short)(S.gtb[S.egb[e] + k] * 8 + off - k * S.eq8[e]);
        S.pslot[p] = (short)slot;
      }
      __syncwarp();
      if (e >= 0 && (m & ltmask) == 0) wcnt[rw * lc + e] += __popc(m);
      __syncwarp();
    }
  }
  __syncthreads();
  if (tid == 0) stamp(P, 1);
  const u32 gen0 = (u32)S.misc[0];
  const u32 epoch = gen0 + 1;
  const int NG = S.misc[2], NS = S.misc[3];
  const int par = gen0 & 1;
  if (blockIdx.x == 0 && tid == 0) { P.sync[SY_NS + par] = (u32)NS; P.sync[SY_NS + 2 + par] = (u32)P.bs; }
  const Items I = make_items(P, NG);

  if (warp == 8) {
    if (lane == 0) {  // weight stages, and the work queue
      u64 pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      u64 wwait = 0;
      int slot = 0, ph = 0, qs = 0, qp = 0, nis = 0, npush = 0;
      u32 cur = (u32)S.misc[5];
      for (;;) {
        const int4 it = decode(I, (int)cur);
        if (P.nq && it.x && npush >= P.nq) {  // the item pushed nq items ago is finished
          int ps = qs - P.nq, pp = qp;
          if (ps < 0) { ps += QD; pp ^= 1; }
          mbar_wait(&S.emptyQ[ps], pp);
        }
        npush++;
        u32 nxt = 0;
        mbar_wait(&S.emptyQ[qs], qp ^ 1);
        S.q[qs] = it;
        mbar_arrive(&S.fullQ[qs]);
        if (++qs == QD) { qs = 0; qp ^= 1; }
        if (!it.x) break;
        const int gi = it.y, rt = it.z, k0 = it.w & 255, k1 = it.w >> 8;
        const int e = S.ge[gi];
        const int nrt = it.x == 1 ? 32 : 16;
        const unsigned char* wc = it.x == 1 ? P.w13p : P.w2p;
        const unsigned char* wsc = it.x == 1 ? P.w13s : P.w2s;
        // The next item is claimed once this one's first ATQ + 1 stages are issued: an mbarrier arrive after the atomic waits for its round trip.
        const int ka = min(k0 + ATQ, k1 - 1);
        for (int kc = k0; kc < k1; kc++) {
          u64 c0 = PROF ? clk() : 0;
          mbar_wait(&S.emptyW[slot], ph ^ 1);
          if (P.nif && nis >= P.nif) {  // the stage issued nif loads ago has landed
            int ps = slot - P.nif, pp = ph;
            if (ps < 0) { ps += P.dw; pp ^= 1; }
            mbar_wait(&S.fullW[ps], pp);
          }
          nis++;
          if (PROF) wwait += clk() - c0;
          mbar_expect(&S.fullW[slot], WSTAGE);
#pragma unroll
          for (int i = 0; i < 2; i++) {
            tma_load_hint(S.ringW + slot * WSTAGE + i * 8192, wc + stage_codes(e, nrt, rt, i, kc), 8192, &S.fullW[slot], pol);
            tma_load_hint(S.ringW + slot * WSTAGE + WS_SCALES + i * 1024, wsc + stage_scales(e, nrt, rt, i, kc), 1024, &S.fullW[slot], pol);
          }
          if (++slot == P.dw) { slot = 0; ph ^= 1; }
          if (kc == ka) nxt = atom_add1(P.sync + SY_CTR, threadIdx.x - 8 * 32 + 1);  // 1 (thread 256)
        }
        cur = nxt;
      }
      stamp(P, 6);
      padd(P, 24, wwait);
      // Arrival once this CTA takes no more items; nobody waits on it. The last one resets the counters and starts the next epoch.
      u32 old;
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(P.sync + SY_BAR) : "memory");
      if (old == gridDim.x - 1) {
        P.sync[SY_BAR] = 0; P.sync[SY_CTR] = 0;
        st_release(P.sync + SY_GEN, gen0 + 1);
      }
    }
  } else if (warp == 9) {
    // Token rows of each stage: W13 rows are copied from x by all lanes (cp.async, 16-byte chunks swizzled by row),
    // W2 rows are one bulk copy of 8 * NT rows of the intermediate once the W13 tile that wrote them has set its flag.
    int slot = 0, ph = 0, qs = 0, qp = 0;
    bool p2 = false;
    u64 ewait = 0, fwait = 0;
    for (;;) {
      mbar_wait(&S.fullQ[qs], qp);
      const int4 it = S.q[qs];
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.emptyQ[qs]);
      if (++qs == QD) { qs = 0; qp ^= 1; }
      if (!it.x) break;
      const int gi = it.y, k0 = it.w & 255, k1 = it.w >> 8;
      const int T = S.gT[gi];
      if (it.x == 1) {
        // Lane pair jr copies rows jr + 16 i, a lane the even or odd 16-byte chunks: the row addresses are computed once per item.
        const short* stp = S.stok + S.gslot0[gi];
        const int jr = lane >> 1, cc = lane & 1;
        const u16* xr[NTMAX > 4 ? 4 : (NTMAX + 1) / 2];
        constexpr int NR = NTMAX > 4 ? 4 : (NTMAX + 1) / 2;
#pragma unroll
        for (int i = 0; i < NR; i++) { const int j = jr + 16 * i; xr[i] = P.x + (size_t)(j < T ? stp[j] : 0) * HID + cc * 8; }
        for (int kc = k0; kc < k1; kc++) {
          u64 c0 = PROF ? clk() : 0;
          mbar_wait(&S.emptyB[slot], ph ^ 1);
          if (PROF) ewait += clk() - c0;
          const u32 dst = su32(S.ringB) + slot * S.bslot;
#pragma unroll
          for (int i = 0; i < NR; i++) {
            const int j = jr + 16 * i;
            if (j < T) {
              const u32 dr = dst + j * 128;
              const u16* xs = xr[i] + kc * 128;
#pragma unroll
              for (int u = 0; u < 8; u++) {
                const int c = 2 * u + cc;
                cp16(dr + (c >> 3) * S.hoff + (((c & 7) ^ (j & 7)) << 4), xs + u * 16);
              }
            }
          }
          cp_arrive(&S.fullB[slot]);
          if (++slot == P.db) { slot = 0; ph ^= 1; }
        }
      } else {
        if (FFG(T, NKC >> I.s1)) {
          // Token rows of a group of at most 2 tokens whose W13 tiles are split in two: silu(gate) * up of the sums of tile kc's two chunks,
          // once their flags are set. Loads run two stages ahead of the stores into the ring.
          {
            u64 c1 = PROF ? clk() : 0;
            for (int l = lane; l < 2 * (k1 - k0); l += 32) {
              const u32* f = &P.flags[P.maxg * 32 + (gi * 32 + k0) * 2 + l];
              while (ld_acquire(f) != epoch) __nanosleep(32);
            }
            __syncwarp();
            if (PROF) fwait += clk() - c1;
          }
          const float sc = S.gsc13[gi];
          const int n4 = T * 64;
          const float4* wt = (const float4*)(P.wsf + 128 + (size_t)S.gtb[gi] * 64 * 2048);
          float4 ra[2][4], rb[2][4], rc[2][4];
#define FF_LOAD(R, KC) _Pragma("unroll") for (int c = 0; c < 2; c++) _Pragma("unroll") for (int u = 0; u < 4; u++) { \
            const int idx = u * 32 + lane; R[c][u] = (KC) < k1 && idx < n4 ? __ldcg(wt + ((KC) * 2 + c) * 512 + idx) : make_float4(0.f, 0.f, 0.f, 0.f); }
#define FF_STORE(R) { \
            u64 c0 = PROF ? clk() : 0; \
            mbar_wait(&S.emptyB[slot], ph ^ 1); \
            if (PROF && lane == 0) ewait += clk() - c0; \
            unsigned char* dst = S.ringB + slot * S.bslot; \
            _Pragma("unroll") for (int u = 0; u < 4; u++) { \
              const int idx = u * 32 + lane; \
              if (idx < n4) { \
                const int tok = idx >> 6, col = (idx & 63) * 2; \
                const float g0 = (R[0][u].x + R[1][u].x) * sc, u0 = (R[0][u].y + R[1][u].y) * sc, g1 = (R[0][u].z + R[1][u].z) * sc, u1 = (R[0][u].w + R[1][u].w) * sc; \
                *(u32*)(dst + (col >> 6) * S.hoff + (tok * 64 + ((((col >> 3) & 7) ^ (tok & 7)) << 3) + (col & 7)) * 2) = f2bf2(silu_mul(g0, u0), silu_mul(g1, u1)); \
              } \
            } \
            FF_FENCE \
            mbar_arrive(&S.fullB[slot]); \
            if (++slot == P.db) { slot = 0; ph ^= 1; } }
          FF_LOAD(ra, k0) FF_LOAD(rb, k0 + 1)
          for (int kc = k0; kc < k1; kc += 3) {
            FF_LOAD(rc, kc + 2) FF_STORE(ra)
            if (kc + 1 >= k1) break;
            FF_LOAD(ra, kc + 3) FF_STORE(rb)
            if (kc + 2 >= k1) break;
            FF_LOAD(rb, kc + 4) FF_STORE(rc)
          }
#undef FF_LOAD
#undef FF_STORE
          p2 = false;  // generic-proxy writes into the ring: the next bulk copy into it needs the proxy fence again
          continue;
        }
        if (!p2) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncwarp(); p2 = true; }
        const u32 bytes = ((T + 7) >> 3) * 1024;  // per K half
        const size_t rowoff = (size_t)S.gtb[gi] * 8 * 64;
        // The flags of all the item's stages at once, a lane each (a poll is a round trip to L2, longer than a stage).
        {
          u64 c1 = PROF ? clk() : 0;
          if (k0 + lane < k1) {
            const u32* f = &P.flags[gi * 32 + k0 + lane];
            while (ld_acquire(f) != epoch) __nanosleep(32);
          }
          __syncwarp();
          if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
          if (PROF) fwait += clk() - c1;
        }
        for (int kc = k0; kc < k1; kc++) {
          u64 c0 = PROF ? clk() : 0;
          mbar_wait(&S.emptyB[slot], ph ^ 1);
          if (lane == 0) {
            if (PROF) ewait += clk() - c0;
            mbar_expect(&S.fullB[slot], 2 * bytes);
            tma_load(S.ringB + slot * S.bslot, P.inter + (size_t)(kc * 2) * P.ntcap * 8 * 64 + rowoff, bytes, &S.fullB[slot]);
            tma_load(S.ringB + slot * S.bslot + S.hoff, P.inter + (size_t)(kc * 2 + 1) * P.ntcap * 8 * 64 + rowoff, bytes, &S.fullB[slot]);
          } else {
            mbar_arrive(&S.fullB[slot]);
          }
          if (++slot == P.db) { slot = 0; ph ^= 1; }
        }
      }
    }
    if (lane == 0) { padd(P, 26, ewait); padd(P, 28, fwait); }
  } else if (warp == 10) {
    // Fixups: after the consumers finish each item, count a split W13 tile's stages; the chunk that completes it gets its epilogue here.
    int qs = 0, qp = 0;
    u64 nfix = 0, fwt = 0;
    if (blockIdx.x == 0)  // the other parity's token counters, used by the next call
      for (int t = lane; t < S.misc[7]; t += 32) P.tcnt[2 * t + (par ^ 1)] = 0;
    if (blockIdx.x == 0 && lane < 8) P.wsf[2 * lane + (par ^ 1)] = 0.f;
    for (;;) {
      mbar_wait(&S.fullQ[qs], qp);
      const int4 it = S.q[qs];
      if (!it.x) break;
      u64 c0 = PROF ? clk() : 0;
      mbar_wait(&S.doneQ[qs], qp);
      if (PROF) fwt += clk() - c0;
      const int gi = it.y, rt = it.z, k0 = it.w & 255, k1 = it.w >> 8;
      if (it.x == 1 && FFG(S.gT[gi], k1 - k0)) {
        if (lane == 0) st_release(&P.flags[P.maxg * 32 + (gi * 32 + rt) * 2 + (k0 ? 1 : 0)], epoch);  // the chunk's sums are stored once doneQ completed
      }
      else if (it.x == 1 && !(k0 == 0 && k1 == NKC)) {
        u32 last = 0;
        if (lane == 0) {
          u32* cntp = (u32*)P.wscnt + gi * 32 + rt;
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          const u32 old = atom_add(cntp, (u32)(k1 - k0));
          if (old + (u32)(k1 - k0) == (u32)NKC) {
            last = 1;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
          }
        }
        last = __shfl_sync(0xffffffffu, last, 0);
        __syncwarp();
        if (last) {
          fixup(P, S, gi, rt, lane, epoch);
          if (lane == 0) P.wscnt[gi * 32 + rt] = 0;  // read again only by the next call
          nfix++;
        }
      }
      else if (it.x == 1 && lane == 0) {
        st_release(&P.flags[gi * 32 + rt], epoch);  // a whole tile: its intermediate rows are stored once doneQ completed
      }
      else if (it.x == 2) {
        // The item's y values are stored: count its stages for each of its tokens; a token is final at 16 * NKC per local pair.
        const int T = S.gT[gi], s0 = S.gslot0[gi];
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        for (int j = lane; j < T; j += 32) red_u32(P.tcnt + 2 * S.stok[s0 + j] + par, (u32)(k1 - k0));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.emptyQ[qs]);
      if (++qs == QD) { qs = 0; qp ^= 1; }
    }
    if (lane == 0) { stamp(P, 12); padd(P, 20, nfix); padd(P, 22, fwt); }
  } else {
    Ring R = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const Lane L = lane_offsets(warp, lane, S.hoff);
    // Profiling trace of warp 0, after the 32 counters of every CTA: 64 items x {queued, start, first W, first B, loop end, end, info, queue entry seen} in cycles.
    u64* tr = (PROF && P.dbg && tid == 0) ? P.dbg + gridDim.x * 32 + (size_t)blockIdx.x * 512 : nullptr;
    int qs = 0, qp = 0, nitems = 0;
    for (;;) {
      u64 cq = PROF ? clk() : 0;
      mbar_wait(&S.fullQ[qs], qp);
      u64 cw = PROF ? clk() : 0;
      const int4 it = S.q[qs];
      const int iq = qs;
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.emptyQ[qs]);
      if (++qs == QD) { qs = 0; qp ^= 1; }
      if (!it.x) break;
      const int gi = it.y, rt = it.z, k0 = it.w & 255, k1 = it.w >> 8;
      const int nt = (S.gT[gi] + 7) >> 3, fw = nitems & 7;
      nitems++;
      u64 ci = PROF ? clk() : 0;
      switch (nt) {
#define CASE(N) case N: run_item<N>(P, S, it.x, gi, rt, k0, k1, R, L, warp, lane, tid, epoch, fw); break;
        CASE(1) CASE(2) CASE(3) CASE(4)
#if NTMAX >= 5
        CASE(5)
#endif
#if NTMAX >= 6
        CASE(6)
#endif
#if NTMAX >= 7
        CASE(7)
#endif
#if NTMAX >= 8
        CASE(8)
#endif
#if NTMAX >= 9
        CASE(9)
#endif
#if NTMAX >= 10
        CASE(10)
#endif
#if NTMAX >= 11
        CASE(11)
#endif
#if NTMAX >= 12
        CASE(12)
#endif
#undef CASE
        default: break;
      }
      if (PROF) {
        u64 ce = clk(); R.ti += ce - ci; R.td += ce - R.le; R.tp += R.ls - ci;
        if (tr && nitems <= 64) {
          u64* q = tr + (nitems - 1) * 8;
          q[0] = cq; q[1] = ci; q[2] = R.w0; q[3] = R.b0; q[4] = R.le; q[5] = ce; q[7] = cw;
          q[6] = (u64)it.x | ((u64)gi << 4) | ((u64)rt << 16) | ((u64)k0 << 24) | ((u64)k1 << 32) | ((u64)nt << 40);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.doneQ[iq]);
    }
    if (tid == 0) {
      stamp(P, 2);
      padd(P, 16, R.tw); padd(P, 17, R.tb); padd(P, 18, R.st); padd(P, 19, R.stn); padd(P, 21, nitems); padd(P, 23, R.tc); padd(P, 25, R.ti); padd(P, 27, R.td); padd(P, 29, R.tp);
    }
  }

  // Combine inputs that the GEMMs do not change, loaded before the barrier to hide their latency: norm weights and the first token's routing weights.
  const int f0 = (warp & 7) * 512 + lane * 4;
  // They stay raw until after the barrier: converting them here would wait for the loads before arriving.
  uint2 wraw[4], sraw = make_uint2(0, 0);
  float wv[16], tw0 = 0.f;
  if ((P.ck == 1 || (P.ck > 1 && blockIdx.x < P.bs * P.ck)) && tid < 256) {
#pragma unroll
    for (int q = 0; q < 4; q++) wraw[q] = __ldg((const uint2*)(P.nw + f0 + q * 128));
    if (P.ck == 1 && lane < 8 && blockIdx.x < P.bs) tw0 = __ldg(P.tw + blockIdx.x * 8 + lane);
  }
  // Split combine (ck > 1 CTAs per token, bs * ck <= CTAs): CTA (token stk, part sc) owns columns sc * HID / ck + [0, HID / ck), a float4 per thread.
  const int stk = blockIdx.x / P.ck, sc = blockIdx.x - stk * P.ck;
  const bool sact = P.ck > 1 && stk < P.bs;
  const int scol = sc * (HID / P.ck) + tid * 4;
  const bool sthr = sact && tid * 4 * P.ck < HID;
  float swv[4], stw = 0.f;
  if (sthr) sraw = __ldg((const uint2*)(P.nw + scol));
  if (sact && warp == 1 && lane < 8) stw = __ldg(P.tw + stk * 8 + lane);
  int* scl = (int*)(S.ringW + 1024);  // split combine: [0, 8) slots of the token's local pairs, [8] their count, [16, 24) their scales
  // No grid barrier: each token's combine waits for its own W2 stage count. The ring is free once all roles of this CTA are done.
  __syncthreads();
  if (sact && warp == 1) {
    // The ring is free now: the token's local pairs, compacted.
    const int sl = lane < 8 ? S.pslot[stk * 8 + lane] : -1;
    const u32 mask = __ballot_sync(0xffffffffu, sl >= 0);
    if (sl >= 0) { const int u = __popc(mask & ((1u << lane) - 1)); scl[u] = sl; scl[16 + u] = __float_as_int(stw); }
    if (lane == 0) scl[8] = __popc(mask);
  }
  __syncthreads();

  if (tid == 0) stamp(P, 4);
  float* const yc = par ? P.y2 : P.y;
  if (tid < 256) {
    // y rows the previous call left in the other buffer, zeroed for the next call by all CTAs (stores nobody waits for).
    float4* yo = (float4*)(par ? P.y : P.y2);
    const int n4 = S.misc[6] * (HID / 4);
    for (int i = blockIdx.x * 256 + tid; i < n4; i += gridDim.x * 256) __stcg(yo + i, make_float4(0.f, 0.f, 0.f, 0.f));
  }
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint2 a = wraw[q];
    wv[4 * q] = bf2f((u16)(a.x & 0xffff)); wv[4 * q + 1] = bf2f((u16)(a.x >> 16));
    wv[4 * q + 2] = bf2f((u16)(a.y & 0xffff)); wv[4 * q + 3] = bf2f((u16)(a.y >> 16));
  }
  swv[0] = bf2f((u16)(sraw.x & 0xffff)); swv[1] = bf2f((u16)(sraw.x >> 16));
  swv[2] = bf2f((u16)(sraw.y & 0xffff)); swv[3] = bf2f((u16)(sraw.y >> 16));
  float qv[16];  // the norm weights inside the mean of squares: w in the weight-first form, else 1
#pragma unroll
  for (int k = 0; k < 16; k++) qv[k] = P.wfirst ? wv[k] : 1.f;
  // Combine, a CTA per token, as SGLang's fused_post_expert_norm_weighted_sum: with x the BF16 expert output of a local pair,
  // out[t] = sum over t's local pairs in slot order of ((x * w) * rsqrt(mean((x * w)^2) + eps)) * weight (weight first) or ((x * rsqrt(mean(x^2) + eps)) * w) * weight,
  // each lane holding 4 groups of 4 columns 128 apart so that each warp load covers 512 contiguous bytes; y rows are re-zeroed for the next call.
  float* red = (float*)S.ringW;  // [pair][warp] partial sums of squares
  if (P.ck == 1 && tid < 256) {
    int* cl = (int*)(S.ringW + 256) + warp * 16;  // this warp's copy of the token's local pairs: slots, then weights
    for (int tok = blockIdx.x; tok < P.bs; tok += gridDim.x) {
      const int sl = lane < 8 ? S.pslot[tok * 8 + lane] : -1;
      const u32 mask = __ballot_sync(0xffffffffu, sl >= 0);
      const int np = __popc(mask);
      if (tid == 0 && tok == blockIdx.x) stamp(P, 13);
      u16* op = P.out + (size_t)tok * HID + f0;
      if (np == 0) {
#pragma unroll
        for (int q = 0; q < 4; q++) *(uint2*)(op + q * 128) = make_uint2(0, 0);
        continue;
      }
      if (sl >= 0) {
        const int u = __popc(mask & ((1u << lane) - 1));
        cl[u] = sl;
        cl[8 + u] = __float_as_int(tok == blockIdx.x ? tw0 : __ldg(P.tw + tok * 8 + lane));
      }
      __syncwarp();
      if (tid == 0)
        while (ld_acquire(P.tcnt + 2 * tok + par) != (u32)(np * 16 * NKC)) __nanosleep(32);
      bar_consumers();
      // The first 4 pairs stay in registers; more pairs (rare) are read again.
      float4 v[4][4];
      float part[8];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const float4* yp = (const float4*)(yc + (size_t)cl[u < np ? u : 0] * HID + f0);
#pragma unroll
        for (int q = 0; q < 4; q++) v[u][q] = bf16r4(__ldcg(yp + q * 32));
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float b0 = v[u][q].x * qv[4 * q], b1 = v[u][q].y * qv[4 * q + 1], b2 = v[u][q].z * qv[4 * q + 2], b3 = v[u][q].w * qv[4 * q + 3];
          a += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
        }
        part[u] = a;
      }
#pragma unroll
      for (int u = 4; u < 8; u++) {
        float a = 0.f;
        if (u < np) {
          const float4* yp = (const float4*)(yc + (size_t)cl[u] * HID + f0);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float4 w = bf16r4(__ldcg(yp + q * 32));
            const float b0 = w.x * qv[4 * q], b1 = w.y * qv[4 * q + 1], b2 = w.z * qv[4 * q + 2], b3 = w.w * qv[4 * q + 3];
            a += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
          }
        }
        part[u] = a;
      }
#pragma unroll
      for (int u = 0; u < 8; u++) {
        if (u < np) {
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) part[u] += __shfl_xor_sync(0xffffffffu, part[u], o);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < 8; u++) if (u < np) red[u * 8 + warp] = part[u];
      }
      bar_consumers();
      if (tid == 0 && tok == blockIdx.x) stamp(P, 14);
      float acc[16];
#pragma unroll
      for (int k = 0; k < 16; k++) acc[k] = 0.f;
#pragma unroll
      for (int u = 0; u < 8; u++) {
        if (u < np) {
          float q = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) q += red[u * 8 + w];
          const float r = rsqrtf(q * (1.f / HID) + P.eps), s = __int_as_float(cl[8 + u]);
          float4* yp = (float4*)(yc + (size_t)cl[u] * HID + f0);
#pragma unroll
          for (int qq = 0; qq < 4; qq++) {
            const float4 w = u < 4 ? v[u & 3][qq] : bf16r4(__ldcg(yp + qq * 32));
            acc[4 * qq] += norm_term(w.x, wv[4 * qq], r, s, P.wfirst); acc[4 * qq + 1] += norm_term(w.y, wv[4 * qq + 1], r, s, P.wfirst);
            acc[4 * qq + 2] += norm_term(w.z, wv[4 * qq + 2], r, s, P.wfirst); acc[4 * qq + 3] += norm_term(w.w, wv[4 * qq + 3], r, s, P.wfirst);
          }
        }
      }
#pragma unroll
      for (int q = 0; q < 4; q++)
        *(uint2*)(op + q * 128) = make_uint2(f2bf2(acc[4 * q], acc[4 * q + 1]), f2bf2(acc[4 * q + 2], acc[4 * q + 3]));
      bar_consumers();
      if (tid == 0 && tok == blockIdx.x) stamp(P, 15);
    }
  } else if (sact && tid < 256) {
    // Split combine: each of the token's ck CTAs computes the token's norms over all columns itself (y is in L2), which costs less than
    // exchanging partial sums between CTAs, then writes its HID / ck columns.
    const int np = scl[8];
    if (tid == 0) stamp(P, 13);
    if (tid == 0 && np > 0)
      while (ld_acquire(P.tcnt + 2 * stk + par) != (u32)(np * 16 * NKC)) __nanosleep(32);
    bar_consumers();
    u16* op = P.out + (size_t)stk * HID + scol;
    if (np == 0) {
      if (sthr) *(uint2*)op = make_uint2(0, 0);
    } else {
      float4 sv[8];
      float part[8];
#pragma unroll
      for (int u = 0; u < 8; u++) {
        part[u] = 0.f;
        if (u < 4 || u < np) {  // the first 4 pairs unconditionally (slot clamped) so that their loads issue together
          const float* yr = yc + (size_t)scl[u < np ? u : 0] * HID;
          if (sthr) sv[u] = bf16r4(__ldcg((const float4*)(yr + scol)));
          float a = 0.f;
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float4 w = bf16r4(__ldcg((const float4*)(yr + f0) + q * 32));
            const float b0 = w.x * qv[4 * q], b1 = w.y * qv[4 * q + 1], b2 = w.z * qv[4 * q + 2], b3 = w.w * qv[4 * q + 3];
            a += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
          }
          part[u] = a;
        }
      }
#pragma unroll
      for (int u = 0; u < 8; u++) {
        if (u < np) {
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) part[u] += __shfl_xor_sync(0xffffffffu, part[u], o);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < 8; u++) if (u < np) red[u * 8 + warp] = part[u];
      }
      bar_consumers();
      if (tid == 0) stamp(P, 14);
      if (sthr) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; u++) {
          if (u < np) {
            float q = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) q += red[u * 8 + w];
            const float r = rsqrtf(q * (1.f / HID) + P.eps), s = __int_as_float(scl[16 + u]);
            a0 += norm_term(sv[u].x, swv[0], r, s, P.wfirst); a1 += norm_term(sv[u].y, swv[1], r, s, P.wfirst);
            a2 += norm_term(sv[u].z, swv[2], r, s, P.wfirst); a3 += norm_term(sv[u].w, swv[3], r, s, P.wfirst);
          }
        }
        *(uint2*)op = make_uint2(f2bf2(a0, a1), f2bf2(a2, a3));
      }
    }
    if (tid == 0) stamp(P, 15);
  }
  __syncthreads();
  if (tid == 0) { stamp(P, 5); padd(P, 31, clk()); }
}
