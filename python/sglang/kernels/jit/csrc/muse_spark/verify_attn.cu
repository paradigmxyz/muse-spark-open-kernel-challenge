// Muse Spark target-verify attention: gated GQA attention of 8-token verify blocks (DFLASH) over the
// paged FP8 E4M3 KV cache (page size 1), for muse_spark_attn.py. Queries are E4M3 (from the fused
// QK-norm / KV-store kernel), the block's own keys and values are read back from the cache. As in FA3 the
// scores, the softmax, its normalizer and the output accumulators are FP32; P is rounded to FP16 for the
// P V product (FA3: E4M3) and V is widened from E4M3 to FP16 exactly.
//  * oh_verify: one CTA = (kv head, key split, request), 64 query rows (8 tokens x 8 query heads);
//    writes per-split partials that a Triton kernel merges and normalizes (muse_spark_attn.py).
//  * fv6_kernel (full-attention layers): one CTA = (equal key share, request, kv-head pair) with two
//    producer warpgroups gathering K / V rows and four consumer warpgroups; the last CTA of each
//    (request, kv-head pair) merges the splits and applies the output RMSNorm and sigmoid gate.
// sm_90a uses wgmma; other GPUs (tests only) the mma.sync forms of the same tiles.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace {

constexpr int MAX_CHUNK = 4096; // keys per split, at most
constexpr float NEG_BIG = -1e30f;
constexpr float RESCALE_TH = 8.0f;   // lazy rescale threshold (log2 units)
constexpr double LOG2E = 1.4426950408889634074;  // M_LOG2E

// The softmax scale in log2 units as the FA3 extension derives it from the same argument: the FP32
// scale times M_LOG2E in double, narrowed once (host side).
float softmax_scale_log2(double softmax_scale) { return (float)((double)(float)softmax_scale * LOG2E); }

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEV void cp_async16(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEV void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEV void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

DEV void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

DEV void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The instruction exp2f compiles to under --use_fast_math (the FA3 extension's build); inline, so this
// file needs no fast-math flag and keeps IEEE division and square root.
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

DEV uint32_t fp8x2_to_f16x2(uint32_t x16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x16 & 0xFFFF), __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

DEV void fp8x4_to_f16x4(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }"
      : "=r"(lo), "=r"(hi) : "r"(x));
}

DEV uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Row sums from the per-lane partial sums: the four lanes of a quad hold the columns of its two rows.
DEV void quad_sum(float (&L)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    L[i] += __shfl_xor_sync(0xffffffffu, L[i], 2);
    L[i] += __shfl_xor_sync(0xffffffffu, L[i], 1);
  }
}

// Swizzled byte offset of (row, byte) in a stage buffer of 128-byte rows.
DEV int swz(int row, int byte) { return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15); }

// oh_verify's arguments (page size 1), passed by value. The layout is kept as tuned: dropping the
// unused (zero) fields changes the kernel's parameter offsets and with them its compiled schedule.
struct Params {
  const __nv_bfloat16* qkv;  // unused
  const int* seqlens;        // FA3 cache_seqlens: cached tokens + the block
  const int64_t* cache_loc;  // unused
  const int* pt;             // page table [B, pt_stride] slots
  uint8_t* kc;
  uint8_t* vc;
  const float* kscale;       // unused
  const float* vscale;       // unused
  const float* invf;         // unused
  __nv_bfloat16* out;        // unused
  float* ws;                 // partial outputs [B * hkv, nsplit_grid, 64 rows, 64]
  float* ml;                 // running max (log2 units) and sum [B * hkv, nsplit_grid, 2, 64 rows]
  int* cnt;                  // unused
  float scale_log2;          // softmax_scale_log2(softmax scale)
  int pt_stride;
  int page;                  // unused (page size 1)
  int window;                // keys a token sees, 0 = all
  int chunk;                 // keys per split
  int nsplit_grid;
  int hq;
  int hkv;
  int max_len;               // unused
  unsigned long long* dbg;   // unused
  const uint8_t* q8;         // E4M3 queries [B * 8, hq * 64]
  int seq_sub;               // seqlens - seq_sub = cached tokens before the block
};

DEV void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// fp16 K / V buffers for verify, one [64 keys][64 dims] block per kv head (8 KB, 128-byte rows,
// 16-byte chunk c8 stored at c8 ^ (key & 7)): the 128B-swizzle layout wgmma reads directly.
DEV int hb_off(int h, int key, int c8) { return h * 8192 + key * 128 + ((c8 ^ (key & 7)) << 4); }

// Verify (L = 8) tile: this warp's 16 queries (kv head h, tokens 2mq, 2mq+1) against NKT x 8 keys,
// with K and V already converted to fp16 in shared memory (once per stage for all 8 warps).
// S = Q K^T and O += P V on m16n8k16 f16 tensor cores (sm_90 has no native fp8 mma.sync: an e4m3
// mma.sync is lowered to per-use conversions plus f16 MMAs, so converting once is much cheaper).
// MASK 0: none; 1: key < hi and window lower bound; 2: new-token tile (key row r valid iff r <= token).
// L: this lane's partial FP32 sums of the unrounded P of its two rows (the normalizer, as FA3 sums it).
template <int NKT, int MASK>
DEV void verify_tile(uint32_t kh32, uint32_t vh32, const uint32_t (&kofs)[2], const uint32_t (&vofs)[4],
                     int key0, int hi, int lowb0, const uint32_t (&qa)[4][4],
                     float (&O)[8][4], float (&L)[2], float& m0, float& m1, int h, int mq, float scale) {
  const int tig = threadIdx.x & 3;
  float c[NKT][4];
#pragma unroll
  for (int kt = 0; kt < NKT; ++kt) {
    c[kt][0] = c[kt][1] = c[kt][2] = c[kt][3] = 0.f;
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      uint32_t kb[4];  // chunks h*8 + 4dh + {0,1,2,3}: k16 steps 2dh (b0=kb0, b1=kb1) and 2dh+1
      ldsm_x4(kb, kh32 + kt * 1024 + kofs[dh]);
      mma_f16(c[kt], qa[2 * dh], kb[0], kb[1]);
      mma_f16(c[kt], qa[2 * dh + 1], kb[2], kb[3]);
    }
  }
  if (MASK == 1) {
    const int lb0 = lowb0 + 2 * mq, lb1 = lb0 + 1;
#pragma unroll
    for (int kt = 0; kt < NKT; ++kt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = key0 + kt * 8 + 2 * tig + e;
        if (!(key < hi && key >= lb0)) c[kt][e] = -INFINITY;
        if (!(key < hi && key >= lb1)) c[kt][2 + e] = -INFINITY;
      }
  } else if (MASK == 2) {
    const int j0 = 2 * mq, j1 = 2 * mq + 1;
#pragma unroll
    for (int kt = 0; kt < NKT; ++kt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int r = kt * 8 + 2 * tig + e;
        if (!(r <= j0)) c[kt][e] = -INFINITY;
        if (!(r <= j1)) c[kt][2 + e] = -INFINITY;
      }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int kt = 0; kt < NKT; ++kt) {
    mx0 = fmaxf(mx0, fmaxf(c[kt][0], c[kt][1]));
    mx1 = fmaxf(mx1, fmaxf(c[kt][2], c[kt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= scale;
  mx1 *= scale;
  const bool need = (mx0 > m0 + RESCALE_TH) || (mx1 > m1 + RESCALE_TH);
  if (__any_sync(0xffffffffu, need)) {
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
    m0 = n0;
    m1 = n1;
    L[0] *= a0;
    L[1] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      O[dn][0] *= a0;
      O[dn][1] *= a0;
      O[dn][2] *= a1;
      O[dn][3] *= a1;
    }
  }
  uint32_t pa[NKT / 2][4];
#pragma unroll
  for (int kt = 0; kt < NKT; ++kt) {
    const float p0 = ex2(fmaf(c[kt][0], scale, -m0)), p1 = ex2(fmaf(c[kt][1], scale, -m0));
    const float p2 = ex2(fmaf(c[kt][2], scale, -m1)), p3 = ex2(fmaf(c[kt][3], scale, -m1));
    L[0] += p0;
    L[0] += p1;
    L[1] += p2;
    L[1] += p3;
    pa[kt >> 1][(kt & 1) * 2 + 0] = pack_f16x2(p0, p1);
    pa[kt >> 1][(kt & 1) * 2 + 1] = pack_f16x2(p2, p3);
  }
#pragma unroll
  for (int kk = 0; kk < NKT / 2; ++kk) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      uint32_t vb[4];
      ldsm_x4_t(vb, vh32 + kk * 2048 + vofs[dp]);
      mma_f16(O[2 * dp], pa[kk], vb[0], vb[1]);
      mma_f16(O[2 * dp + 1], pa[kk], vb[2], vb[3]);
    }
  }
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define USE_WGMMA 1
#else
#define USE_WGMMA 0
#endif

#if USE_WGMMA
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Shared-memory matrix descriptor: 128B swizzle, stride byte offset 1024 (8 rows x 128 B).
DEV uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}

// D[64x64] (+)= A[64x16] (registers, fp16) * B[16x64] (smem descriptor, fp16); TNSP: B is MN-major.
template <int TNSP>
DEV void wg_m64n64k16(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1, %37;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(TNSP), "r"(scale_d));
}

DEV void wg_m64n64k32_e4m3(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}

// Verify tile over a full 64-key stage on Hopper warpgroup MMAs: each warpgroup (4 warps) is one
// kv head with its 64 queries; S = Q K^T reads K^T straight from the swizzled fp16 buffer
// (K-major), O += P V reads V as an MN-major operand. Same register layouts as the mma.sync tile.
template <int MASK>
DEV void verify_tile_wg(uint64_t dq, uint64_t dk, uint64_t dv, int key0, int hi, int lowb0, const uint32_t (&qa)[4][4],
                        float (&O)[8][4], float (&L)[2], float& m0, float& m1, int mq, float scale) {
  const int lane = threadIdx.x & 31;
  const int tig = lane & 3;
  float c[8][4];
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) wg_m64n64k32_e4m3(&c[0][0], dq + (uint64_t)(kk * 2), dk + (uint64_t)(kk * 2), kk);
  wg_commit();
  wg_wait0();
  if (MASK == 1) {
    const int lb0 = lowb0 + 2 * mq, lb1 = lb0 + 1;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int key = key0 + kt * 8 + 2 * tig + e;
        if (!(key < hi && key >= lb0)) c[kt][e] = -INFINITY;
        if (!(key < hi && key >= lb1)) c[kt][2 + e] = -INFINITY;
      }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    mx0 = fmaxf(mx0, fmaxf(c[kt][0], c[kt][1]));
    mx1 = fmaxf(mx1, fmaxf(c[kt][2], c[kt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= scale;
  mx1 *= scale;
  const bool need = (mx0 > m0 + RESCALE_TH) || (mx1 > m1 + RESCALE_TH);
  if (__any_sync(0xffffffffu, need)) {
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
    m0 = n0;
    m1 = n1;
    L[0] *= a0;
    L[1] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      O[dn][0] *= a0;
      O[dn][1] *= a0;
      O[dn][2] *= a1;
      O[dn][3] *= a1;
    }
  }
  uint32_t pa[4][4];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const float p0 = ex2(fmaf(c[kt][0], scale, -m0)), p1 = ex2(fmaf(c[kt][1], scale, -m0));
    const float p2 = ex2(fmaf(c[kt][2], scale, -m1)), p3 = ex2(fmaf(c[kt][3], scale, -m1));
    L[0] += p0;
    L[0] += p1;
    L[1] += p2;
    L[1] += p3;
    pa[kt >> 1][(kt & 1) * 2 + 0] = pack_f16x2(p0, p1);
    pa[kt >> 1][(kt & 1) * 2 + 1] = pack_f16x2(p2, p3);
  }
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wg_m64n64k16<1>(&O[0][0], pa[kk], dv + (uint64_t)((kk * 2048) >> 4), 1);
  wg_commit();
  wg_wait0();
}
#endif

DEV void sk_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
}  // namespace

// oh_verify: one KV head, one 128-thread warpgroup per CTA.
// Ring stages hold 64-byte K/V rows. Queries stay E4M3, P/V use FP16 and FP32 accumulation.
namespace {

constexpr int OH_STAGES = 4;      // cp.async ring stages of 64 keys
constexpr int OH_MIN_BLOCKS = 4;  // CTAs per SM the register budget is sized for

DEV int oh_swz(int row, int byte) {
  // Swizzle<2,4,3> XORs address bits 7:8 into 4:5. At a 64-byte
  // logical row pitch those source bits are row bits 1:2, not 0:1.
  return row * 64 + ((((byte >> 4) ^ ((row >> 1) & 3))) << 4) + (byte & 15);
}

#if USE_WGMMA
DEV uint64_t oh_desc(uint32_t address) {
  return (uint64_t)((address & 0x3ffff) >> 4) | ((uint64_t)1 << 16) |
         ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
#endif

template <int NKEYS, bool BOTH>
DEV void oh_expand(const uint8_t* ks, const uint8_t* vs, uint8_t* kh, uint8_t* vh, int tid) {
  constexpr int PER = NKEYS * 4;
#pragma unroll
  for (int it = 0; it < ((BOTH ? 2 : 1) * PER + 127) / 128; ++it) {
    const int index = tid + 128 * it;
    if (index < (BOTH ? 2 : 1) * PER) {
      const bool isv = !BOTH || index >= PER;
      const int local = BOTH && isv ? index - PER : index;
      const int key = local >> 2, chunk = local & 3;
      const uint4 raw = *reinterpret_cast<const uint4*>((isv ? vs : ks) + oh_swz(key, chunk * 16));
      uint4 lo, hi;
      fp8x4_to_f16x4(raw.x, lo.x, lo.y);
      fp8x4_to_f16x4(raw.y, lo.z, lo.w);
      fp8x4_to_f16x4(raw.z, hi.x, hi.y);
      fp8x4_to_f16x4(raw.w, hi.z, hi.w);
      uint8_t* dest = (isv ? vh : kh);
      *reinterpret_cast<uint4*>(dest + hb_off(0, key, chunk * 2)) = lo;
      *reinterpret_cast<uint4*>(dest + hb_off(0, key, chunk * 2 + 1)) = hi;
    }
  }
}

template <bool WIN>
__global__ void __launch_bounds__(128, OH_MIN_BLOCKS) oh_verify(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::);
#endif
  constexpr int NS = OH_STAGES, NT = 128, STAGE = 8192, NQ = 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int head = blockIdx.x, split = blockIdx.y, batch = blockIdx.z;
  const int group = batch * p.hkv + head;
  extern __shared__ __align__(128) uint8_t raw_smem[];
  uint8_t* stages = raw_smem + ((1024u - (smem_u32(raw_smem) & 1023u)) & 1023u);
  uint8_t* queries = stages + NS * STAGE;       // 64 x 64 E4M3, 64B swizzle (4KiB).
  constexpr int QSPACE = USE_WGMMA ? 4096 : 8192;
  uint8_t* vh = queries + QSPACE;               // SM89 also expands K into query scratch.
  uint8_t* newk = vh + 8192;                    // 16 x 64 E4M3, then V (2KiB).
  uint8_t* newv = newk + 1024;
  int* rows = reinterpret_cast<int*>(newv + 1024);

  // E4M3 queries from the QK-norm / KV-store kernel; the block's new keys and values are read back
  // from the cache. seqlens is FA3's cache_seqlens (cached tokens + the block).
  uint16_t qin[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int token = warp + (i / 8) * 4, which = i % 8;
    qin[i] = *reinterpret_cast<const uint16_t*>(p.q8 + (size_t)(batch * 8 + token) * (p.hq * 64) +
                                                (head * 8 + which) * 64 + lane * 2);
  }
  const int* table = p.pt + (size_t)batch * p.pt_stride;
  constexpr int RPT = MAX_CHUNK / NT;
  int page_rows[RPT];
  const int seq = max(p.seqlens[batch] - p.seq_sub, 0);
  const int start = WIN ? max(seq - p.window + 1, 0) : 0;
  const int nsplits = max((seq - start + p.chunk - 1) / p.chunk, 1);
  if (split >= nsplits) return;
  const int lo = start + split * p.chunk, hi = min(lo + p.chunk, seq);
  const int nkeys = max(hi - lo, 0);
  const bool last = split == nsplits - 1;
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int local = tid + i * NT, key = lo + local;
    page_rows[i] = 0;
    if (local < nkeys)
      page_rows[i] = __ldg(table + key);
  }
  uint16_t newin[4] = {0, 0, 0, 0};  // K, V of tokens warp and warp + 4 (this lane's two dims)
  if (last) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pos = seq + warp + j * 4;
      const int64_t row = (int64_t)table[pos];
      const int64_t src = row * (p.hkv * 64) + head * 64 + lane * 2;
      newin[2 * j] = *reinterpret_cast<const uint16_t*>(p.kc + src);
      newin[2 * j + 1] = *reinterpret_cast<const uint16_t*>(p.vc + src);
    }
  }
  const float scale = p.scale_log2;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int token = warp + (i / 8) * 4, which = i % 8;
    *reinterpret_cast<uint16_t*>(queries + oh_swz(token * 8 + which, lane * 2)) = qin[i];
  }
  // Fully define the unused rows, including V: zero probabilities must never multiply stale NaNs.
  if (tid < 32) {
    const int row = 8 + tid / 4, chunk = tid % 4;
    *reinterpret_cast<uint4*>(newk + oh_swz(row, chunk * 16)) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(newv + oh_swz(row, chunk * 16)) = make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int i = 0; i < RPT; ++i) {
    const int local = tid + i * NT;
    if (local < nkeys) rows[local] = page_rows[i];
  }
  __syncthreads();

  uint32_t qa[4][4], kofs[2], vofs[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int row = warp * 16 + g, dim = kk * 16 + tig * 2;
    qa[kk][0] = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(queries + oh_swz(row, dim)));
    qa[kk][1] = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(queries + oh_swz(row + 8, dim)));
    qa[kk][2] = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(queries + oh_swz(row, dim + 8)));
    qa[kk][3] = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(queries + oh_swz(row + 8, dim + 8)));
  }
#pragma unroll
  for (int dh = 0; dh < 2; ++dh)
    kofs[dh] = (lane & 7) * 128 + (((4 * dh + (lane >> 3)) ^ (lane & 7)) << 4);
#pragma unroll
  for (int dp = 0; dp < 4; ++dp)
    vofs[dp] = (((lane >> 3) & 1) * 8 + (lane & 7)) * 128 + (((2 * dp + (lane >> 4)) ^ (lane & 7)) << 4);

  const int nstages = (nkeys + 63) / 64;
  auto issue = [&](int st, int slot) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int local = tid + i * NT, key = local / 4, chunk = local % 4;
      const int index = st * 64 + key;
      const bool valid = index < nkeys;
      const int64_t row = valid ? rows[index] : 0;
      const int64_t src = row * (p.hkv * 64) + head * 64 + chunk * 16;
      const uint32_t dest = smem_u32(stages + slot * STAGE) + oh_swz(key, chunk * 16);
      cp_async16(dest, p.kc + src, valid);
      cp_async16(dest + 4096, p.vc + src, valid);
    }
  };
#pragma unroll
  for (int st = 0; st < NS - 1; ++st) {
    if (st < nstages) issue(st, st);
    cp_async_commit();
  }
  float O[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 4; ++j) O[i][j] = 0.f;
  float m0 = NEG_BIG, m1 = NEG_BIG, sums[2] = {0.f, 0.f};
  int read_slot = 0, write_slot = NS - 1;
#pragma unroll 1
  for (int st = 0; st < nstages; ++st) {
    cp_async_wait<NS - 2>();
    __syncthreads();
    if (st + NS - 1 < nstages) issue(st + NS - 1, write_slot);
    cp_async_commit();
    const uint8_t* sb = stages + read_slot * STAGE;
    read_slot = read_slot == NS - 1 ? 0 : read_slot + 1;
    write_slot = write_slot == NS - 1 ? 0 : write_slot + 1;
    const int key0 = lo + st * 64, lowb = seq - p.window + 1;
#if USE_WGMMA
    oh_expand<64, false>(sb, sb + 4096, queries, vh, tid);
    fence_async_smem();
    __syncthreads();
    const uint64_t dq = oh_desc(smem_u32(queries)), dk = oh_desc(smem_u32(sb));
    const uint64_t dv = wg_desc(smem_u32(vh));
    if (key0 + 64 <= hi && (!WIN || key0 >= lowb + 7))
      verify_tile_wg<0>(dq, dk, dv, key0, hi, lowb, qa, O, sums, m0, m1, warp, scale);
    else
      verify_tile_wg<1>(dq, dk, dv, key0, hi, WIN ? lowb : -MAX_CHUNK * 1024, qa, O, sums, m0, m1, warp, scale);
#else
    oh_expand<64, true>(sb, sb + 4096, queries, vh, tid);
    __syncthreads();
    if (key0 + 64 <= hi && (!WIN || key0 >= lowb + 7))
      verify_tile<8, 0>(smem_u32(queries), smem_u32(vh), kofs, vofs, key0, hi, lowb, qa, O, sums, m0, m1, 0, warp, scale);
    else
      verify_tile<8, 1>(smem_u32(queries), smem_u32(vh), kofs, vofs, key0, hi, WIN ? lowb : -MAX_CHUNK * 1024, qa, O, sums, m0, m1, 0, warp, scale);
#endif
  }
  cp_async_wait<0>();
  if (last) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      *reinterpret_cast<uint16_t*>(newk + oh_swz(warp + j * 4, lane * 2)) = newin[2 * j];
      *reinterpret_cast<uint16_t*>(newv + oh_swz(warp + j * 4, lane * 2)) = newin[2 * j + 1];
    }
  }
  __syncthreads();
  if (last) {
    oh_expand<16, true>(newk, newv, queries, vh, tid);
    __syncthreads();
    verify_tile<2, 2>(smem_u32(queries), smem_u32(vh), kofs, vofs, 0, 0, 0, qa, O, sums, m0, m1, 0, warp, scale);
  }
  const int q0 = warp * 16 + g, q1 = q0 + 8;
  float* workspace = p.ws + ((size_t)group * p.nsplit_grid + split) * NQ * 64;
  float* metadata = p.ml + ((size_t)group * p.nsplit_grid + split) * NQ * 2;
  quad_sum(sums);
  if (tig == 0) {
    metadata[q0] = m0; metadata[q1] = m1;
    metadata[NQ + q0] = sums[0]; metadata[NQ + q1] = sums[1];
  }
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    const int dim = dn * 8 + tig * 2;
    *reinterpret_cast<float2*>(workspace + q0 * 64 + dim) = make_float2(O[dn][0], O[dn][1]);
    *reinterpret_cast<float2*>(workspace + q1 * 64 + dim) = make_float2(O[dn][2], O[dn][3]);
  }
}

// Dynamic shared memory: alignment slack | ring | queries (sm_89: and K scratch) | V | new K, V | rows.
int oh_smem_bytes(int chunk, int major) {
  return 1024 + OH_STAGES * 8192 + (major == 9 ? 4096 : 8192) + 8192 + 2048 + chunk * 4;
}

int device_major() {
  int device = 0, major = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  return major;
}

template <bool WIN>
void oh_launch(Params p, int batch, cudaStream_t stream) {
  auto kernel = oh_verify<WIN>;
  const int bytes = oh_smem_bytes(p.chunk, device_major());
  static int configured = 0;
  if (configured < bytes) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    configured = bytes;
  }
  kernel<<<dim3(p.hkv, p.nsplit_grid, batch), 128, bytes, stream>>>(p);
}
}  // namespace

// One split-K verify-attention launch (oh_verify): writes the per-split partial outputs (ws) and the
// running max / sum (ml) that the Triton combine merges. softmax_scale: the layer's scale, as FA3 takes it.
// Page size 1 only.
void muse_verify_attn(torch::Tensor q8, torch::Tensor seqlens, torch::Tensor pt, torch::Tensor kc,
                      torch::Tensor vc, torch::Tensor ws, torch::Tensor ml,
                      double softmax_scale, int64_t B, int64_t hq, int64_t hkv, int64_t window, int64_t chunk,
                      int64_t nsplit_grid, int64_t seq_sub) {
  TORCH_CHECK(q8.is_cuda() && q8.is_contiguous() && q8.element_size() == 1, "q8: contiguous E4M3");
  TORCH_CHECK(q8.dim() == 2 && q8.size(0) == B * 8 && q8.size(1) == hq * 64, "q8: [B * 8, hq * 64]");
  TORCH_CHECK(seqlens.scalar_type() == at::kInt && seqlens.size(0) >= B, "seqlens: int32 [>= B]");
  TORCH_CHECK(pt.scalar_type() == at::kInt && pt.dim() == 2 && pt.stride(1) == 1 && pt.size(0) >= B,
              "page table: int32 [>= B, width], unit column stride");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.element_size() == 1 && vc.element_size() == 1,
              "kv cache: contiguous one-byte elements");
  TORCH_CHECK(kc.numel() % (hkv * 64) == 0 && kc.numel() == vc.numel(), "kv cache: [slots, hkv, 64]");
  TORCH_CHECK(hq == 8 * hkv && hkv % 2 == 0, "heads: hq = 8 * hkv, hkv even");
  TORCH_CHECK(chunk >= 64 && chunk <= MAX_CHUNK && chunk % 64 == 0, "chunk");
  TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.numel() >= B * hkv * nsplit_grid * 64 * 64, "ws size");
  TORCH_CHECK(ml.scalar_type() == at::kFloat && ml.numel() >= B * hkv * nsplit_grid * 2 * 64, "ml size");
  Params p{};
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.seqlens = seqlens.data_ptr<int>();
  p.pt = pt.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.ws = ws.data_ptr<float>();
  p.ml = ml.data_ptr<float>();
  p.scale_log2 = softmax_scale_log2(softmax_scale);
  p.pt_stride = (int)pt.stride(0);
  p.window = (int)window;
  p.chunk = (int)chunk;
  p.nsplit_grid = (int)nsplit_grid;
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.seq_sub = (int)seq_sub;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  if (window > 0) oh_launch<true>(p, (int)B, stream);
  else oh_launch<false>(p, (int)B, stream);
}

// Dynamic shared memory of a launch (bytes), for the caller's fit check.
int64_t muse_verify_attn_smem(int64_t chunk) { return oh_smem_bytes((int)chunk, device_major()); }

// ============================ fv6: full-attention verify ============================
// Two producer warpgroups gather the K / V rows of every other 64-key stage into an mbarrier ring; four
// consumer warpgroups (kv head h, stage parity par) run QK, softmax and PV. Measured on H200 (80K-token
// contexts, full layers): 1.18x / 1.26x / 1.30x faster than split-K kernels + combine at 8 / 16 / 32 requests.
// The output is o rounded to BF16 (FA3's output), then the RMSNorm and gate, as the stock order.
namespace {

DEV void fv6_mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEV void fv6_mbar_arrive(uint32_t bar) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; }" ::"r"(bar) : "memory");
}
DEV void fv6_mbar_wait(uint32_t bar, int parity) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nW6_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra W6_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n.reg .pred p;\nW6_%=:\n"
      "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra W6_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
#endif
}
DEV void fv6_fence() {
#if USE_WGMMA
  fence_async_smem();
#endif
}
DEV void fv6_wait_all() {
#if USE_WGMMA
  wg_wait0();
#endif
}
// Registers an in-flight WGMMA reads / writes: untouched until its wait (call after the wait).
DEV void fv6_keep(float (&x)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) asm volatile("" : "+f"(x[i][0]), "+f"(x[i][1]), "+f"(x[i][2]), "+f"(x[i][3])::"memory");
}
DEV void fv6_keep_u(uint32_t (&x)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(x[i][0]), "+r"(x[i][1]), "+r"(x[i][2]), "+r"(x[i][3])::"memory");
}

constexpr int FV6_STAGE = 16384;   // raw: K rows [64][128 B] | V rows [64][128 B] (128B swizzle, swz)
// Producer warpgroups (stage s by producer s % FV6_NP), threads per CTA, and the page-table prefetch
// distance in stages. The ring of prefetched rows is indexed statically (producer loop unrolled by PD):
// a shifted ring (r[i] = r[i + 1]) stalls every stage on the previous stage's page-table load.
constexpr int FV6_NP = 2, FV6_THREADS = 768, FV6_PD = 2;
// Register split after setmaxnreg (768 threads x 80 at launch): producer WGs / consumer WGs.
constexpr int FV6_PREG = 32, FV6_CREG = 104;
static_assert(FV6_NP * 128 * FV6_PREG + 512 * FV6_CREG <= FV6_THREADS * 80, "setmaxnreg pool");

#if USE_WGMMA
// D = A B (no accumulator input): output-only operands, so ptxas does not see S as an input of the QK WGMMA
// (with "+f" the softmax writes to S while PV(j-1) is in flight made it serialize the WGMMAs, C7513).
DEV void fv6_wg_qk0(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db));
}
#endif

// S (64 rows x 64 keys) = Q K^T for this warpgroup's head: rows 16 wq + g (+8), keys 8t + 2tig + e.
DEV void fv6_qk(float (&S)[8][4], uint32_t q8, uint32_t kraw, int h) {
#if USE_WGMMA
  const uint64_t dq = wg_desc(q8 + h * 64), dk = wg_desc(kraw + h * 64);
  wg_fence();
  fv6_wg_qk0(&S[0][0], dq, dk);
  wg_m64n64k32_e4m3(&S[0][0], dq + (uint64_t)2, dk + (uint64_t)2, 1);
  wg_commit();
#else
  const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wq = (threadIdx.x >> 5) & 3;
#pragma unroll
  for (int t = 0; t < 8; ++t) S[t][0] = S[t][1] = S[t][2] = S[t][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t a[4];
    const int r = 16 * wq + g, c = h * 64 + kk * 32 + 4 * tig;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a[0]) : "r"(q8 + swz(r, c)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a[1]) : "r"(q8 + swz(r + 8, c)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a[2]) : "r"(q8 + swz(r, c + 16)));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a[3]) : "r"(q8 + swz(r + 8, c + 16)));
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      uint32_t b0, b1;
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(b0) : "r"(kraw + swz(8 * t + g, c)));
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(b1) : "r"(kraw + swz(8 * t + g, c + 16)));
      mma_fp8(S[t], a, b0, b1);
    }
  }
#endif
}

// O += P V (V fp16 [64 keys][64 dims] at vb, hb_off layout with h = 0).
DEV void fv6_pv(float (&O)[8][4], const uint32_t (&pa)[4][4], uint32_t vb) {
#if USE_WGMMA
  const uint64_t dv = wg_desc(vb);
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wg_m64n64k16<1>(&O[0][0], pa[kk], dv + (uint64_t)((kk * 2048) >> 4), 1);
  wg_commit();
#else
  const int lane = threadIdx.x & 31, q = lane >> 3, r = lane & 7;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int tp = 0; tp < 4; ++tp) {
      uint32_t R[4];
      const int key = 16 * kk + (q & 1) * 8 + r;
      ldsm_x4_t(R, vb + hb_off(0, key, 2 * tp + (q >> 1)));
      mma_f16(O[2 * tp], pa[kk], R[0], R[1]);
      mma_f16(O[2 * tp + 1], pa[kk], R[2], R[3]);
    }
#endif
}


// Combine epilogue: o = a / Ls rounded to BF16 (FA3's output), RMSNorm over the 64 dims held by 16
// consecutive lanes with eps, * sigmoid(gate) -> BF16 (4 dims), as the Triton combine (muse_spark_attn.py).
DEV void sv6_finalize4(const float (&a)[4], float Ls, float eps, uint2 graw, __nv_bfloat16* dst) {
  const float f = 1.0f / Ls;
  float o[4];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    o[e] = __bfloat162float(__float2bfloat16(a[e] * f));
    ss += o[e] * o[e];
  }
  const unsigned m16 = 0xFFFFu << (threadIdx.x & 16);
  ss += __shfl_xor_sync(m16, ss, 1);
  ss += __shfl_xor_sync(m16, ss, 2);
  ss += __shfl_xor_sync(m16, ss, 4);
  ss += __shfl_xor_sync(m16, ss, 8);
  const float r = 1.0f / sqrtf(ss * (1.0f / 64.0f) + eps);
  const __nv_bfloat16* gv = reinterpret_cast<const __nv_bfloat16*>(&graw);
  __align__(8) __nv_bfloat16 y[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float gt = __bfloat162float(gv[e]);
    const float sg = 1.0f / (1.0f + __expf(-gt));
    y[e] = __float2bfloat16(o[e] * r * sg);
  }
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(y);
}

// fv6_kernel's arguments (page size 1); layout kept as tuned, as Params.
struct FV6P {
  const __nv_bfloat16* qkv;   // the projection (output gate source)
  const uint8_t* q8;          // E4M3 queries [B * 8, hq * 64]
  const int* seqlens;
  const int64_t* cache_loc;   // unused
  const int* pt;
  uint8_t* kc;
  uint8_t* vc;
  const float* kscale;        // unused
  const float* vscale;        // unused
  __nv_bfloat16* out;
  float* ws;
  float* ml;
  int* cnt;
  float scale_log2;           // softmax_scale_log2(softmax scale)
  int pt_stride;
  int page;                   // unused (page size 1)
  int nsplit;
  int hq;
  int hkv;
  int seq_sub;   // seqlens - seq_sub = cached tokens before the block
  float eps;     // output RMSNorm eps
};

// NR: ring slots (shared by both parities, stage n in slot n % NR); one fp16 V buffer per consumer,
// whose PV is waited at the end of each stage.
template <int NR>
__global__ void __launch_bounds__(FV6_THREADS, 1) fv6_kernel(FV6P p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::);
#endif
  extern __shared__ __align__(1024) uint8_t fv6_raw[];
  uint8_t* base = fv6_raw + ((1024u - (smem_u32(fv6_raw) & 1023u)) & 1023u);
  uint8_t* ring = base;                          // NR x 16 KB raw K | V rows
  uint8_t* vbuf = ring + NR * FV6_STAGE;         // [4 consumers][8 KB] fp16 V of one head (hb_off, h = 0)
  uint8_t* q8 = vbuf + 4 * 8192;                 // E4M3 queries [64 rows][128 B] swz (row = token * 8 + qh)
  uint8_t* newkt = q8 + 8192;                    // new-token K tile [64][128 B] swz, rows >= 8 zero
  uint8_t* newv = newkt + 8192;                  // new-token V E4M3 [8][128 B] swz
  uint64_t* bars = reinterpret_cast<uint64_t*>(newv + 1024);  // full[NR] empty[NR]
  __shared__ int s_flag;
  const uint32_t bar0 = smem_u32(bars);
  auto full_b = [&](int i) { return bar0 + 8u * i; };
  auto empty_b = [&](int i) { return bar0 + 8u * (NR + i); };

  const int split = blockIdx.x, b = blockIdx.y, hg = blockIdx.z;
  // warp index broadcast from lane 0: ptxas then knows it is warp-uniform, so the role branches and the
  // consumer loop (bounds derived from it) are not divergent paths (WGMMA would be serialized there).
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int HQ = p.hq, HKV = p.hkv;
  const int width = (2 * HQ + 2 * HKV) * 64;
  const int rowstride = HKV * 64;
  const int S_ = p.nsplit;
  const int seq = max(__ldg(p.seqlens + b) - p.seq_sub, 0);
  const int lo = (int)(((long long)seq * split) / S_);
  const int hi = (int)(((long long)seq * (split + 1)) / S_);
  const int nkeys = hi - lo;
  const int nst = (nkeys + 63) >> 6;
  const bool last = split == S_ - 1;

  if (tid == 0) {
    for (int i = 0; i < NR; ++i) { fv6_mbar_init(full_b(i), 128); fv6_mbar_init(empty_b(i), 8); }
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();  // barriers initialized

  if (warp >= 16) {
    // ===================================== producer =====================================
#if USE_WGMMA
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(FV6_PREG) : "memory");
#endif
    constexpr int PD = FV6_PD, NP = FV6_NP;
    const int pw = (warp - 16) >> 2;  // producer warpgroup: stages pw, pw + NP, ...
    const int pt_ = (tid - 512) & 127;
    const int ch = pt_ & 7, rg = pt_ >> 3;  // 16-byte chunk of the row; rows rg + 16 i of each stage
    const int* table = p.pt + (size_t)b * p.pt_stride;
    const uint8_t* kb = p.kc + hg * 128 + ch * 16;
    const uint8_t* vb = p.vc + hg * 128 + ch * 16;
    const uint32_t ring32 = smem_u32(ring);
    auto rows4 = [&](int s, int (&r)[4]) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = s * 64 + rg + 16 * i;
        r[i] = 0;
        if (s < nst && k < nkeys) {
          const int tk = lo + k;
          r[i] = __ldg(table + tk);
        }
      }
    };
    int rr[PD][4];
#pragma unroll
    for (int i = 0; i < PD; ++i) rows4(pw + NP * i, rr[i]);
#pragma unroll 1
    for (int s0 = pw; s0 < nst; s0 += NP * PD) {
#pragma unroll
      for (int u = 0; u < PD; ++u) {
        const int s = s0 + NP * u;
        if (s < nst) {
          const int slot = s % NR;
          if (s >= NR) fv6_mbar_wait(empty_b(slot), ((s / NR) - 1) & 1);
          const uint32_t sb = ring32 + slot * FV6_STAGE;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int k = rg + 16 * i;
            const bool ok = s * 64 + k < nkeys;
            const int64_t off = (int64_t)(ok ? rr[u][i] : 0) * rowstride;
            const uint32_t dst = sb + swz(k, ch * 16);
            cp_async16(dst, kb + off, ok);
            cp_async16(dst + 8192, vb + off, ok);
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(full_b(slot)) : "memory");
          rows4(s + NP * PD, rr[u]);  // same registers, PD of this producer's stages ahead
        }
      }
    }
    cp_async_wait<0>();
    return;
  }

  // ===================================== consumers =====================================
#if USE_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(FV6_CREG) : "memory");
#endif
  const int c = warp >> 2, h = c & 1, par = c >> 1, wq = warp & 3;
  const int tw = tid & 127;
  if (warp < 8) {
    // Warp w = block token w: its 16 E4M3 queries of this kv-head pair (QK-norm / KV-store kernel)
    // and, on the last split, the block's new K / V read back from the cache rows at position seq + w.
    const uint8_t* qr = p.q8 + (size_t)(b * 8 + warp) * (HQ * 64) + hg * 1024 + 2 * lane;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      *reinterpret_cast<uint16_t*>(q8 + swz(warp * 8 + (i & 7), (i >> 3) * 64 + 2 * lane)) =
          *reinterpret_cast<const uint16_t*>(qr + i * 64);
    if (last) {
      const int64_t row = (int64_t)p.pt[(size_t)b * p.pt_stride + seq + warp];
      const uint8_t* kr = p.kc + row * rowstride + hg * 128 + 2 * lane;
      const uint8_t* vr = p.vc + row * rowstride + hg * 128 + 2 * lane;
#pragma unroll
      for (int kv = 0; kv < 2; ++kv) {
        *reinterpret_cast<uint16_t*>(newkt + swz(warp, kv * 64 + 2 * lane)) = *reinterpret_cast<const uint16_t*>(kr + kv * 64);
        *reinterpret_cast<uint16_t*>(newv + swz(warp, kv * 64 + 2 * lane)) = *reinterpret_cast<const uint16_t*>(vr + kv * 64);
      }
    }
  } else {
    // zero rows 8..63 of the new-token K tile
    for (int i = tid - 256; i < 56 * 8; i += 256) reinterpret_cast<uint4*>(newkt + 1024)[i] = make_uint4(0, 0, 0, 0);
  }
  fv6_fence();
  sk_bar(1, 512);  // q8 / new-token tiles visible to all consumers

  const float scale = p.scale_log2;
  const uint32_t q8s = smem_u32(q8), ring32 = smem_u32(ring);
  uint8_t* myv = vbuf + c * 8192;
  const uint32_t myv32 = smem_u32(myv);
  // lacc: this lane's partial FP32 sums of the unrounded P of its two rows (the normalizer, as FA3 sums it).
  float O[8][4], S[8][4], lacc[2] = {0.f, 0.f};
  uint32_t pa[4][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) O[t][0] = O[t][1] = O[t][2] = O[t][3] = 0.f;
#pragma unroll
  for (int t = 0; t < 4; ++t) pa[t][0] = pa[t][1] = pa[t][2] = pa[t][3] = 0u;
  float m0 = NEG_BIG, m1 = NEG_BIG;

  auto make_p = [&]() {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      lacc[0] += S[t][0];
      lacc[0] += S[t][1];
      lacc[1] += S[t][2];
      lacc[1] += S[t][3];
      pa[t >> 1][(t & 1) * 2 + 0] = pack_f16x2(S[t][0], S[t][1]);
      pa[t >> 1][(t & 1) * 2 + 1] = pack_f16x2(S[t][2], S[t][3]);
    }
  };
  // mask 1: keys >= nvalid; mask 2: new-token tile (key k visible to token j iff k <= j, k < 8).
  auto softmax = [&](int mask, int nvalid, float& f0, float& f1) -> bool {
    if (mask == 1) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * t + 2 * tig + e >= nvalid) { S[t][e] = -INFINITY; S[t][2 + e] = -INFINITY; }
    } else if (mask == 2) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int k = 8 * t + 2 * tig + e;
          if (!(k < 8 && k <= 2 * wq)) S[t][e] = -INFINITY;
          if (!(k < 8 && k <= 2 * wq + 1)) S[t][2 + e] = -INFINITY;
        }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      mx0 = fmaxf(mx0, fmaxf(S[t][0], S[t][1]));
      mx1 = fmaxf(mx1, fmaxf(S[t][2], S[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    mx0 *= scale;
    mx1 *= scale;
    const bool need = __any_sync(0xffffffffu, (mx0 > m0 + RESCALE_TH) || (mx1 > m1 + RESCALE_TH));
    f0 = f1 = 1.f;
    if (need) {
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
      f0 = ex2(m0 - n0);
      f1 = ex2(m1 - n1);
      m0 = n0;
      m1 = n1;
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      S[t][0] = ex2(fmaf(S[t][0], scale, -m0));
      S[t][1] = ex2(fmaf(S[t][1], scale, -m0));
      S[t][2] = ex2(fmaf(S[t][2], scale, -m1));
      S[t][3] = ex2(fmaf(S[t][3], scale, -m1));
    }
    return need;
  };
  auto rescale = [&](float f0, float f1) {
    lacc[0] *= f0; lacc[1] *= f1;
#pragma unroll
    for (int t = 0; t < 8; ++t) { O[t][0] *= f0; O[t][1] *= f0; O[t][2] *= f1; O[t][3] *= f1; }
  };
  // this head's V of a raw stage (or the new-token rows) -> fp16 buffer (hb_off with h = 0)
  auto convert_v = [&](const uint8_t* rv, uint8_t* dst, int nrows) {
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int item = tw + 128 * jj, key = item >> 2, cq = item & 3;  // 16-byte chunk cq of the head's 64 B
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (key < nrows) raw = *reinterpret_cast<const uint4*>(rv + swz(key, h * 64 + cq * 16));
      uint4 lo4, hi4;
      fp8x4_to_f16x4(raw.x, lo4.x, lo4.y);
      fp8x4_to_f16x4(raw.y, lo4.z, lo4.w);
      fp8x4_to_f16x4(raw.z, hi4.x, hi4.y);
      fp8x4_to_f16x4(raw.w, hi4.z, hi4.w);
      *reinterpret_cast<uint4*>(dst + hb_off(0, key, 2 * cq)) = lo4;
      *reinterpret_cast<uint4*>(dst + hb_off(0, key, 2 * cq + 1)) = hi4;
    }
  };

#pragma unroll 1
  for (int n = par; n < nst; n += 2) {
    const int slot = n % NR;
    fv6_mbar_wait(full_b(slot), (n / NR) & 1);
    convert_v(ring + slot * FV6_STAGE + 8192, myv, 64);
    fv6_fence();
    sk_bar(2 + c, 128);
    fv6_qk(S, q8s, ring32 + slot * FV6_STAGE, h);
    fv6_wait_all();
    fv6_keep(S);
    __syncwarp();
    if (lane == 0) fv6_mbar_arrive(empty_b(slot));
    float f0, f1;
    const int nv = nkeys - 64 * n;
    const bool need = nv >= 64 ? softmax(0, 64, f0, f1) : softmax(1, nv, f0, f1);
    if (need) rescale(f0, f1);
    make_p();
    fv6_pv(O, pa, myv32);
    fv6_wait_all();
    fv6_keep(O);
    fv6_keep_u(pa);
    sk_bar(2 + c, 128);  // every warp's PV done with the single V buffer before the next conversion
  }
  if (last && par == 0) {
    // New-token tile: K rows 0-7 (both heads) in newkt, V of this head -> fp16 buffer 0 (rows >= 8 zero).
    sk_bar(2 + c, 128);  // every thread of this warpgroup is done with its V buffers
    convert_v(newv, myv, 8);
    fv6_fence();
    sk_bar(2 + c, 128);
    fv6_qk(S, q8s, smem_u32(newkt), h);
    fv6_wait_all();
    fv6_keep(S);
    float f0, f1;
    if (softmax(2, 8, f0, f1)) rescale(f0, f1);
    make_p();
    fv6_pv(O, pa, myv32);
    fv6_wait_all();
    fv6_keep(O);
    fv6_keep_u(pa);
  }
  // Partials of this (split, parity) -> global (rows r = 16 wq + g (+8) of head h; dims 8t + 2tig (+1)).
  const int kvh = hg * 2 + h;
  const int S2 = 2 * S_;
  const size_t unit = ((size_t)(b * HKV + kvh) * S2 + 2 * split + par);
  float* wsb = p.ws + unit * 64 * 64;
  float* mlb = p.ml + unit * 128;
  const int r0 = 16 * wq + g, r1 = r0 + 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    __stcg(reinterpret_cast<float2*>(wsb + r0 * 64 + 8 * t + 2 * tig), make_float2(O[t][0], O[t][1]));
    __stcg(reinterpret_cast<float2*>(wsb + r1 * 64 + 8 * t + 2 * tig), make_float2(O[t][2], O[t][3]));
  }
  quad_sum(lacc);
  if (tig == 0) {
    __stcg(mlb + r0, m0); __stcg(mlb + r1, m1);
    __stcg(mlb + 64 + r0, lacc[0]); __stcg(mlb + 64 + r1, lacc[1]);
  }
  sk_bar(1, 512);
  if (tid == 0) {
    __threadfence();
    const int grp = b * (HKV >> 1) + hg;
    const int prev = atomicAdd(p.cnt + grp, 1);
    const int fl = (prev == S_ - 1);
    if (fl) {
      p.cnt[grp] = 0;
      __threadfence();
    }
    s_flag = fl;
  }
  sk_bar(1, 512);
  if (!s_flag) return;
  // Combine: 128 (head, row) units x 16 dim-quads over 512 threads, 4 passes; 16 lanes share a row.
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int u = pass * 32 + (tid >> 4), fd = tid & 15;
    const int hh = u >> 6, r = u & 63;
    const size_t ub = (size_t)(b * HKV + hg * 2 + hh) * S2;
    const int token = r >> 3, qh = (hg * 2 + hh) * 8 + (r & 7);
    const __nv_bfloat16* trow = p.qkv + (size_t)(b * 8 + token) * width;
    const uint2 graw = __ldg(reinterpret_cast<const uint2*>(trow + (HQ + 2 * HKV) * 64 + qh * 64 + fd * 4));
    constexpr int MB = 8;
    float M = NEG_BIG, L = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s0 = 0; s0 < S2; s0 += MB) {
      float mv[MB], lv[MB];
      float4 o[MB];
#pragma unroll
      for (int k = 0; k < MB; ++k) {
        const int sp = s0 + k;
        if (sp < S2) {
          mv[k] = __ldcg(p.ml + (ub + sp) * 128 + r);
          lv[k] = __ldcg(p.ml + (ub + sp) * 128 + 64 + r);
          o[k] = __ldcg(reinterpret_cast<const float4*>(p.ws + ((ub + sp) * 64 + r) * 64 + fd * 4));
        } else {
          mv[k] = NEG_BIG; lv[k] = 0.f; o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      float mc = mv[0];
#pragma unroll
      for (int k = 1; k < MB; ++k) mc = fmaxf(mc, mv[k]);
      const float Mn = fmaxf(M, mc);
      const float sc = ex2(M - Mn);
      L *= sc; a[0] *= sc; a[1] *= sc; a[2] *= sc; a[3] *= sc;
#pragma unroll
      for (int k = 0; k < MB; ++k) {
        const float w = ex2(mv[k] - Mn);
        L += w * lv[k];
        a[0] += w * o[k].x; a[1] += w * o[k].y; a[2] += w * o[k].z; a[3] += w * o[k].w;
      }
      M = Mn;
    }
    __nv_bfloat16* dst = p.out + (size_t)(b * 8 + token) * HQ * 64 + qh * 64 + fd * 4;
    sv6_finalize4(a, L, p.eps, graw, dst);
  }
}

// Dynamic shared memory: alignment slack | ring | V buffers | queries | new K | new V | barriers.
constexpr int fv6_smem_bytes(int NR) { return 1024 + NR * FV6_STAGE + 4 * 8192 + 8192 + 8192 + 1024 + 16 * NR; }

template <int NR>
void fv6_launch(const FV6P& p, int B, cudaStream_t stream) {
  constexpr int smem = fv6_smem_bytes(NR);
  auto kern = fv6_kernel<NR>;
  static int configured = 0;
  if (!configured) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = 1;
  }
  kern<<<dim3(p.nsplit, B, p.hkv / 2), FV6_THREADS, smem, stream>>>(p);
}

// Variants by ring depth, selected by position (muse_spark_attn.py mirrors the names): 8 slots where the
// shared memory allows (sm_90), 2 otherwise (tests on smaller GPUs).
#define FV6_VARIANTS(X) X(FV6_RING8, 8) X(FV6_RING2, 2)
#define FV6_NAME(name, NR) name,
enum Fv6Variant : int64_t { FV6_VARIANTS(FV6_NAME) };
#undef FV6_NAME
}  // namespace

// Full-layer verify attention of B 8-token blocks (fv6): one launch, grid (nsplit, B, hkv / 2), writes the
// gated, normed BF16 output [B * 8, hq * 64] itself (in-kernel last-CTA combine, no combine kernel).
// ws / ml: float32 [B * hkv * nsplit * 2 * 4096] / [B * hkv * nsplit * 2 * 128]; cnt: int32 [>= B * hkv / 2],
// zero, reset by the kernel. softmax_scale: the layer's scale, as FA3 takes it. Page size 1.
void muse_verify_fv6(torch::Tensor q8, torch::Tensor qkv, torch::Tensor seqlens, torch::Tensor pt, torch::Tensor kc,
                     torch::Tensor vc, torch::Tensor out, torch::Tensor ws, torch::Tensor ml,
                     torch::Tensor cnt, double softmax_scale, double eps, int64_t B, int64_t hq, int64_t hkv,
                     int64_t nsplit, int64_t seq_sub, int64_t variant) {
  TORCH_CHECK(q8.is_cuda() && q8.is_contiguous() && q8.element_size() == 1, "q8: contiguous E4M3");
  TORCH_CHECK(q8.dim() == 2 && q8.size(0) == B * 8 && q8.size(1) == hq * 64, "q8: [B * 8, hq * 64]");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.is_contiguous() && qkv.size(0) == B * 8 &&
              qkv.size(1) == (2 * hq + 2 * hkv) * 64, "qkv: contiguous BF16 [B * 8, (2 hq + 2 hkv) * 64]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == B * 8 * hq * 64, "out");
  TORCH_CHECK(seqlens.scalar_type() == at::kInt && seqlens.size(0) >= B, "seqlens: int32 [>= B]");
  TORCH_CHECK(pt.scalar_type() == at::kInt && pt.dim() == 2 && pt.stride(1) == 1 && pt.size(0) >= B,
              "page table: int32 [>= B, width], unit column stride");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.element_size() == 1 && vc.element_size() == 1,
              "kv cache: contiguous one-byte elements");
  TORCH_CHECK(kc.numel() % (hkv * 64) == 0 && kc.numel() == vc.numel(), "kv cache: [slots, hkv, 64]");
  TORCH_CHECK(hq == 8 * hkv && hkv % 2 == 0, "heads: hq = 8 * hkv, hkv even");
  TORCH_CHECK(nsplit >= 1, "nsplit");
  TORCH_CHECK(ws.scalar_type() == at::kFloat && ws.numel() >= B * hkv * nsplit * 2 * 4096, "ws size");
  TORCH_CHECK(ml.scalar_type() == at::kFloat && ml.numel() >= B * hkv * nsplit * 2 * 128, "ml size");
  TORCH_CHECK(cnt.scalar_type() == at::kInt && cnt.numel() >= B * (hkv / 2), "cnt size");
  FV6P p{};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.seqlens = seqlens.data_ptr<int>();
  p.pt = pt.data_ptr<int>();
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = ws.data_ptr<float>();
  p.ml = ml.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.scale_log2 = softmax_scale_log2(softmax_scale);
  p.eps = (float)eps;
  p.pt_stride = (int)pt.stride(0);
  p.nsplit = (int)nsplit;
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  p.seq_sub = (int)seq_sub;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
#define FV6_GO(V, NR) \
  if (variant == V) { fv6_launch<NR>(p, (int)B, stream); return; }
  FV6_VARIANTS(FV6_GO)
#undef FV6_GO
  TORCH_CHECK(false, "fv6: unknown variant");
}

// Dynamic shared memory of a variant (bytes), for the caller's fit check.
int64_t muse_verify_fv6_smem(int64_t variant) {
#define FV6_SM(V, NR) if (variant == V) return fv6_smem_bytes(NR);
  FV6_VARIANTS(FV6_SM)
#undef FV6_SM
  return 1 << 30;
}
