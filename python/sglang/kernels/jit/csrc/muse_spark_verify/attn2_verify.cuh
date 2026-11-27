// Provenance. Adapted from the q_len 8 sm_90 attention kernels (ATT7_CUDA_SRC) of
// kernels/muse_decode_layer/candidates/claude_decoder_kl1zm_d64.py by team solumos, a
// file derived from keell0renz/muse-open-kernel-challenge@890809c
// kernels/muse_decode_layer.py, Copyright 2026 team keell0renz (Bohdan Agarkov), licensed
// under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// That file also carries portions Copyright vjeux (https://github.com/vjeux/okc-2026,
// commit f35a41e, Apache-2.0) and code submitted by alygg77 under the Apache License 2.0;
// those notices are retained here.
//
// Changes from that source (Apache-2.0 section 4(b) notice): only the q_len 8 sm_90 paths are
// kept (a per-request split-KV kernel and a "flat" kernel partitioning all requests' keys over
// the grid), experiment flags resolved, dead branches removed. Inputs are SGLang's: FA3's E4M3
// query, the FP8 paged KV cache already holding the block, cache_seqlens and page tables.
// Partial states merge by FP32 atomics at a fixed reference, out-of-range ones at finalize.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang {
namespace attn2 {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kTile = 64;
constexpr int kRowBytes = 128;
constexpr int kStageBytes = kTile * kRowBytes;
constexpr int kRows = 128;
constexpr int kVtBytes = 64 * 64;
constexpr int kMaxBatch = 64;
constexpr int kMaxCopies = 8;
constexpr int kConsumers = 256;
constexpr int kProducers = 128;
#ifndef ATTN2_FLAT_CTAS
#define ATTN2_FLAT_CTAS 2
#endif
#ifndef ATTN2_FLAT_UNROLL
#define ATTN2_FLAT_UNROLL 2
#endif
constexpr int kFlatCtas = ATTN2_FLAT_CTAS;
constexpr int kFlatBaseRegs = (65536 / (kFlatCtas * (256 + 128))) / 8 * 8 > 248 ? 248 : (65536 / (kFlatCtas * (256 + 128))) / 8 * 8;
constexpr int kProdRegs = kFlatCtas == 1 ? 40 : 32;
constexpr int kConsRegs = ((kFlatBaseRegs * 384 - kProdRegs * 128) / 256) / 8 * 8 > 248 ? 248 : ((kFlatBaseRegs * 384 - kProdRegs * 128) / 256) / 8 * 8;
constexpr int kSegKeys = 600;
constexpr float kExpLo = -96.f, kExpHi = 80.f;

constexpr int kCtlEpoch = 0;
constexpr int kCtlCount = 64;
constexpr int kCtlOut = 192;
constexpr int kCtlFlat = 320;
constexpr int kCtlFlatOut = 384;
constexpr int kCtlWords = 512;

struct Params {
  const uint8_t* q;
  const uint8_t* k_cache;
  const uint8_t* v_cache;
  const int* page_table;
  const int* seq_lens;
  const float* k_scale;
  const float* v_scale;
  const __nv_bfloat16* qkv;
  __nv_bfloat16* out;
  float* acc;
  float* lsum;
  float* slot_o;
  float* slot_l;
  float* slot_e;
  int* ctl;
  int B, page_stride, qkv_stride, window, n_splits, nc;
  unsigned ns_magic;
  float scale_log2;
#ifdef ATTN2_TREE
  // Row n sees the prefix and the block rows in amask[n] (itself + ancestors), at prefix + depth.
  const uint32_t* amask;
#endif
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void csync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void reg_fence(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ int atom_add_acq_rel(int* a, int x) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a), "r"(x) : "memory");
  return old;
}
__device__ __forceinline__ int ld_acquire(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(kFull, v, 1));
  return fmaxf(v, __shfl_xor_sync(kFull, v, 2));
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(kFull, v, 1);
  v += __shfl_xor_sync(kFull, v, 2);
  return v + __shfl_xor_sync(kFull, v, 4);
}
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __noinline__ void spin_fail() { __trap(); }
__device__ __forceinline__ void spin_until_at_least(const int* a, int target) {
  unsigned n = 0;
  while (ld_acquire(a) < target) {
    if (++n > (1u << 26)) spin_fail();
    __nanosleep(64);
  }
}

template <bool FLAT>
struct Smem {
  static constexpr int STAGES = FLAT ? 4 : 3;
  uint8_t k[STAGES * kStageBytes];
  uint8_t v[STAGES * kStageBytes];
  alignas(1024) uint8_t vt[4 * kVtBytes];
  alignas(1024) uint8_t q8[2 * 4096];
  uint64_t full[STAGES];
  uint64_t empty[STAGES];
  int idx[FLAT ? 1 : 2 * STAGES * kTile];
  float scl[2];
  int epoch;
  int outl;
  int cum[FLAT ? kMaxBatch + 1 : 1];
  int seg[FLAT ? kMaxBatch : 1][3];
  int nseg;
#ifdef ATTN2_TREE
  uint32_t am[8];
#endif
};
template <bool FLAT>
constexpr int smem_bytes() { return (int)sizeof(Smem<FLAT>) + 1024; }

template <bool FLAT>
__device__ __forceinline__ void stage_queries(const Params& p, Smem<FLAT>& S, int b, int tid) {
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int e = tid * 2 + u;
    const int hk = e >> 8, r = (e >> 2) & 63, c = e & 3;
    const int j = r >> 3, head = hk * 8 + (r & 7);
    cp_async16(smem_u32(S.q8 + hk * 4096 + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)),
               p.q + ((size_t)(b * 8 + j) * 16 + head) * 64 + c * 16);
  }
}

template <bool FLAT, class Refill>
__device__ __forceinline__ void attend(const Params& p, Smem<FLAT>& S, const int start_, const int end_, const int seq_,
                                       float (&o)[32], float (&lrow)[2], float (&mrow)[2], Refill&& refill) {
  constexpr int STAGES = Smem<FLAT>::STAGES;
  const int start = __shfl_sync(kFull, start_, 0), end = __shfl_sync(kFull, end_, 0);
  const int seq = __shfl_sync(kFull, seq_, 0), window = __shfl_sync(kFull, p.window, 0);
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(kFull, tid >> 5, 0);
  const int tig = lane & 3;
  const int hk = warp >> 2, wsub = warp & 3;
  const int ntiles = (end - start + kTile - 1) / kTile;
  const float ssc = p.scale_log2 * S.scl[0];
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  lrow[0] = 0.f;
  lrow[1] = 0.f;
  mrow[0] = -INFINITY;
  mrow[1] = -INFINITY;
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(o[e]);
  const int lo_all = window ? max(start, seq + 8 - window) : start;
  const int hi_all = min(end - 1, seq);
  uint32_t i_lo, i_span;
  {
    const int a = (lo_all - start + kTile - 1) / kTile;
    const int z = hi_all - (kTile - 1) - start;
    const int bz = z >= 0 ? z / kTile : -1;
    i_lo = __shfl_sync(kFull, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(kFull, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off = vkey * kRowBytes + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  const uint32_t qlo = __shfl_sync(kFull, (uint32_t)((smem_u32(S.q8) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo = __shfl_sync(kFull, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qd0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo;
  const uint64_t qd1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo + 2u);
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb = S.vt + hk * kVtBytes;
  const uintptr_t vtb_x = (uintptr_t)(S.vt + hk * kVtBytes) ^ (uintptr_t)(S.vt + (2 + hk) * kVtBytes);
  uint64_t vdesc = desc_sw64(smem_u32(S.vt + hk * kVtBytes));
  const uint64_t vdesc_x = vdesc ^ desc_sw64(smem_u32(S.vt + (2 + hk) * kVtBytes));
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st = 0;
  uint32_t ph = 0;

  constexpr int UNROLL = FLAT ? ATTN2_FLAT_UNROLL : 1;
#pragma unroll (UNROLL)
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (FLAT) {
      mbar_wait(&S.full[st], ph);
      if (i == 0) csync();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
    }
    float s[32];
    wgmma_fence();
    {
      const uint32_t kl = klo + (uint32_t)(st * (kStageBytes >> 4));
      const uint64_t kd0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd1 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      wgmma_qk(s, qd0, kd0, 0);
      wgmma_qk(s, qd1, kd1, 1);
    }
    wgmma_commit();
    if constexpr (!FLAT) refill(i);
    {
      const uint32_t vsrc = vsrc0 + st * kStageBytes;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (vld_off ^ (u ? 32u : 0u)), r0, r1, r2, r3);
        if constexpr (FLAT) {
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u)) = prmt(r0, r1, vsel0);
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u)) = prmt(r0, r1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + 1)) = prmt(r2, r3, vsel0);
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + 1)) = prmt(r2, r3, vsel1);
        } else {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        }
      }
    }
    if constexpr (FLAT) {
      fence_proxy_async();
      wgsync(hk);
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (FLAT) mbar_arrive(&S.empty[st]);
    const int t0 = start + i * kTile;
    if ((uint32_t)i - i_lo > i_span) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
#ifdef ATTN2_TREE
        const uint32_t am = S.am[2 * wsub + hf];
        const int pj = seq + __popc(am) - 1;
#else
        const int pj = seq + 2 * wsub + hf;
#endif
        const int vlo = window ? max(start, pj - window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
#ifdef ATTN2_TREE
            if (pos < vlo || pos >= end || (pos >= seq && !((am >> (pos - seq)) & 1u)))
              s[4 * nt + 2 * hf + e] = -INFINITY;
#else
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
#endif
          }
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mlo = fmaxf(mrow[0], quad_max(mlo) * ssc);
    mhi = fmaxf(mrow[1], quad_max(mhi) * ssc);
    if (__any_sync(kFull, mlo > mrow[0] || mhi > mrow[1])) {
      const float alo = mlo > mrow[0] ? ex2(mrow[0] - mlo) : 1.f;
      const float ahi = mhi > mrow[1] ? ex2(mrow[1] - mhi) : 1.f;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi;
      }
      lrow[0] *= alo;
      lrow[1] *= ahi;
      mrow[0] = mlo;
      mrow[1] = mhi;
    }
    const float dlo = mrow[0] == -INFINITY ? 0.f : mrow[0] - 8.f;
    const float dhi = mrow[1] == -INFINITY ? 0.f : mrow[1] - 8.f;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      float* sv = s + 16 * kk;
#pragma unroll
      for (int e = 0; e < 16; ++e) sv[e] = ex2(fmaf(sv[e], ssc, (e & 2) ? -dhi : -dlo));
      lrow[0] += ((sv[0] + sv[1]) + (sv[4] + sv[5])) + ((sv[8] + sv[9]) + (sv[12] + sv[13]));
      lrow[1] += ((sv[2] + sv[3]) + (sv[6] + sv[7])) + ((sv[10] + sv[11]) + (sv[14] + sv[15]));
      pa[kk][0] = e4m3x4(sv[0], sv[1], sv[4], sv[5]);
      pa[kk][1] = e4m3x4(sv[2], sv[3], sv[6], sv[7]);
      pa[kk][2] = e4m3x4(sv[8], sv[9], sv[12], sv[13]);
      pa[kk][3] = e4m3x4(sv[10], sv[11], sv[14], sv[15]);
      if (kk == 0) {
        if constexpr (!FLAT) {
          fence_proxy_async();
          wgsync(hk);
        }
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(o[e]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(pa[kk][e]);
      wgmma_fence();
      wgmma_pv(o, pa[kk], vdesc + 2 * kk);
      wgmma_commit();
    }
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(o[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) reg_fence(pa[e >> 2][e & 3]);
    if (++st == STAGES) { st = 0; ph ^= 1u; }
    vtb = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb) ^ vtb_x);
    vdesc ^= vdesc_x;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    lrow[r] += __shfl_xor_sync(kFull, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(kFull, lrow[r], 2);
  }
}

__device__ __forceinline__ void merge_piece(const Params& p, int* outl, const int b, const int copy, const int slot,
                                            const float (&o)[32], const float (&lrow)[2], const float (&mrow)[2]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3, hk = warp >> 2, wsub = warp & 3;
  const bool odd = tig & 1;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = (2 * wsub + r) * 16 + hk * 8 + g;
    const float m = mrow[r];
    const float e = m - 8.f;
    const bool live = m != -INFINITY;
    const bool in_range = e >= kExpLo && e <= kExpHi;
    const float f = (live && in_range) ? ex2(e) : 0.f;
    float* acc = p.acc + ((size_t)(b * p.nc + copy) * kRows + row) * 64;
#pragma unroll
    for (int t = 0; t < 8; t += 2) {
      const float a0 = o[4 * t + 2 * r] * f, a1 = o[4 * t + 2 * r + 1] * f;
      const float b0 = o[4 * (t + 1) + 2 * r] * f, b1 = o[4 * (t + 1) + 2 * r + 1] * f;
      const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
      const float x0 = __shfl_xor_sync(kFull, s0, 1), x1 = __shfl_xor_sync(kFull, s1, 1);
      if (f != 0.f)
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? x0 : a0, odd ? x1 : a1, odd ? b0 : x0,
               odd ? b1 : x1);
    }
    const float l = lrow[r];
    if (tig == 0 && f != 0.f) red_f32(p.lsum + (size_t)(b * p.nc + copy) * kRows + row, l * f);
    const bool outlier = live && !in_range;
    if (outlier) {
      float* so = p.slot_o + ((size_t)slot * kRows + row) * 64;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        *reinterpret_cast<float2*>(so + 8 * t + 2 * tig) = make_float2(o[4 * t + 2 * r], o[4 * t + 2 * r + 1]);
      if (tig == 0) p.slot_l[(size_t)slot * kRows + row] = l;
      *outl = 1;
    }
    if (tig == 0) p.slot_e[(size_t)slot * kRows + row] = outlier ? e : -INFINITY;
  }
}

__device__ __forceinline__ void finish_row(const Params& p, const int b, const int rr, const bool act, const int part,
                                           const bool outl, const int slot0, const int nslots) {
  const int j = rr >> 4, hh = rr & 15;
  const int tok = b * 8 + j;
  const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)tok * p.qkv_stride + 1280 + hh * 64 + part * 8)
                         : make_uint4(0, 0, 0, 0);
  float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float l = 0.f;
  if (act) {
    float4 xa[kMaxCopies], xb[kMaxCopies];
    float lc[kMaxCopies];
#pragma unroll
    for (int c = 0; c < kMaxCopies; ++c) {
      if (c < p.nc) {
        const float* a = p.acc + ((size_t)(b * p.nc + c) * kRows + rr) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(a));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(a) + 1);
        lc[c] = __ldcg(p.lsum + (size_t)(b * p.nc + c) * kRows + rr);
      }
    }
#pragma unroll
    for (int c = 0; c < kMaxCopies; ++c) {
      if (c < p.nc) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        l += lc[c];
        float* a = p.acc + ((size_t)(b * p.nc + c) * kRows + rr) * 64 + part * 8;
        *reinterpret_cast<float4*>(a) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(a) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.lsum[(size_t)(b * p.nc + c) * kRows + rr] = 0.f;
      }
    }
    if (outl) {
      float big = l > 0.f ? 0.f : -INFINITY;
      for (int k = 0; k < nslots; ++k) big = fmaxf(big, __ldcg(p.slot_e + (size_t)(slot0 + k) * kRows + rr));
      if (big != -INFINITY) {
        const float w0 = l > 0.f ? ex2(-big) : 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) y[e] *= w0;
        l *= w0;
#pragma unroll 4
        for (int k = 0; k < nslots; ++k) {
          const float ek = __ldcg(p.slot_e + (size_t)(slot0 + k) * kRows + rr);
          if (ek != -INFINITY) {
            const float w = ex2(ek - big);
            const float* so = p.slot_o + ((size_t)(slot0 + k) * kRows + rr) * 64 + part * 8;
            const float4 sa = __ldcg(reinterpret_cast<const float4*>(so));
            const float4 sb = __ldcg(reinterpret_cast<const float4*>(so) + 1);
            y[0] += w * sa.x; y[1] += w * sa.y; y[2] += w * sa.z; y[3] += w * sa.w;
            y[4] += w * sb.x; y[5] += w * sb.y; y[6] += w * sb.z; y[7] += w * sb.w;
            l += w * __ldcg(p.slot_l + (size_t)(slot0 + k) * kRows + rr);
          }
        }
      }
    }
  }
  const float inv = l > 0.f ? __fdividef(__ldg(p.v_scale), l) : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    y[e] = bf16_round(y[e] * inv);
    ss += y[e] * y[e];
  }
  ss = oct_sum(ss);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * sigm(gt.x), y[2 * e + 1] * rn * sigm(gt.y));
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  if (act) *reinterpret_cast<uint4*>(p.out + (size_t)tok * 1024 + hh * 64 + part * 8) = ov;
}

__global__ void __launch_bounds__(kConsumers, 2) split_kernel(const __grid_constant__ Params p) {
  constexpr int STAGES = Smem<false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<false>& S = *reinterpret_cast<Smem<false>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  pdl_wait();
  pdl_launch_dependents();
  const int split = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  const int total = __ldg(p.seq_lens + b), seq = total - 8;
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  const int n_keys = total - lo;
  const int ntl = ((n_keys + kTile - 1) / kTile) + p.n_splits - 1;
  const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) * kTile;
  const int start = lo + split * chunk;
  const int end = min(total, start + chunk);
  if (start >= end) return;
  const int ntiles = (end - start + kTile - 1) / kTile;
  const int* pt_row = p.page_table + (size_t)b * p.page_stride;
  const int cchunk = tid & 7, crow0 = tid >> 3;
  auto issue_idx = [&](int y) {
    const int prow = tid >> 1;
    if ((tid & 1) == 0 && prow < kTile && y < ntiles) {
      const int pos = start + y * kTile + prow;
      if (pos < end) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * kTile + prow]), pt_row + pos);
    }
  };
  auto issue_kv = [&](int x) {
    const int stx = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * kTile];
    const uint32_t kst = smem_u32(S.k + stx * kStageBytes), vst = smem_u32(S.v + stx * kStageBytes);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int r = crow0 + 32 * k;
      const uint32_t so = r * kRowBytes + ((cchunk ^ (r & 7)) << 4);
      if (start + x * kTile + r < end) {
        const uint32_t off = ((uint32_t)idxs[r] << 7) + (uint32_t)(cchunk * 16);
        cp_async16(kst + so, p.k_cache + off);
        cp_async16(vst + so, p.v_cache + off);
      } else {
        cp_async16_zero(kst + so, p.k_cache);
        cp_async16_zero(vst + so, p.v_cache);
      }
    }
  };
#pragma unroll
  for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  cp_commit();
  stage_queries<false>(p, S, b, tid);
  cp_commit();
  if (tid == 0) {
    S.scl[0] = __ldg(p.k_scale);
    S.scl[1] = __ldg(p.v_scale);
    S.epoch = __ldcg(p.ctl + kCtlEpoch + b);
    S.outl = 0;
  }
#ifdef ATTN2_TREE
  if (tid < 8) S.am[tid] = __ldg(p.amask + b * 8 + tid);
#endif
  cp_wait<1>();
  __syncthreads();
#pragma unroll
  for (int k = 0; k < STAGES - 1; ++k) {
    if (k < ntiles) issue_kv(k);
    issue_idx(k + STAGES - 1);
    cp_commit();
  }
  cp_wait<STAGES - 1>();
  fence_proxy_async();
  __syncthreads();
  float o[32], lrow[2], mrow[2];
  attend<false>(p, S, start, end, seq, o, lrow, mrow, [&](int i) {
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();
  });
  const int copy = split % p.nc;
  merge_piece(p, &S.outl, b, copy, b * p.n_splits + split, o, lrow, mrow);
  __syncthreads();
  const int ep = S.epoch;
  if (tid == 0) {
    if (S.outl) atomicAdd(p.ctl + kCtlOut + (ep & 1) * kMaxBatch + b, 1);
    int* cnt = p.ctl + kCtlCount + (ep & 1) * kMaxBatch + b;
    const int mine = end - start;
    const int old = atom_add_acq_rel(cnt, mine);
    if (old + mine == n_keys) {
      p.ctl[kCtlCount + ((ep & 1) ^ 1) * kMaxBatch + b] = 0;
      p.ctl[kCtlOut + ((ep & 1) ^ 1) * kMaxBatch + b] = 0;
      p.ctl[kCtlEpoch + b] = ep + 1;
    } else {
      spin_until_at_least(cnt, n_keys);
    }
  }
  __syncthreads();
  const bool outl = __ldcg(p.ctl + kCtlOut + (ep & 1) * kMaxBatch + b) != 0;
  const int nact = (n_keys + chunk - 1) / chunk;
  const int R = (kRows + nact - 1) / nact;
  const int r_lo = split * R, r_hi = min(kRows, r_lo + R);
  for (int rbase = r_lo; rbase < r_hi; rbase += kConsumers / 8) {
    const int rr = rbase + (tid >> 3);
    finish_row(p, b, rr < r_hi ? rr : r_lo, rr < r_hi, tid & 7, outl, b * p.n_splits, nact);
  }
}

__device__ __forceinline__ int vmap(const Smem<true>& S, int B, int v) {
  int lo_b = 0, hi_b = B - 1;
  while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b + 1) >> 1;
    if (S.cum[mid] + mid * kSegKeys <= v) lo_b = mid;
    else hi_b = mid - 1;
  }
  return min(v - lo_b * kSegKeys, S.cum[lo_b + 1]);
}
__device__ __forceinline__ void cta_range(const Smem<true>& S, int B, long long T, int G, int c, int& cs, int& ce) {
  cs = vmap(S, B, (int)((long long)c * T / G));
  ce = vmap(S, B, (int)((long long)(c + 1) * T / G));
}
__device__ __forceinline__ int req_lo(const Params& p, int total) {
  return p.window ? max(0, total - 8 + 1 - p.window) : 0;
}

__global__ void __launch_bounds__(kConsumers + kProducers, kFlatCtas) flat_kernel(const __grid_constant__ Params p) {
  constexpr int STAGES = Smem<true>::STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<true>& S = *reinterpret_cast<Smem<true>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  pdl_wait();
  pdl_launch_dependents();
  const int tid = threadIdx.x, c = blockIdx.x, G = gridDim.x, B = p.B;
  if (tid < 32) {
    int run = 0;
    for (int b0 = 0; b0 < B; b0 += 32) {
      const int b = b0 + tid;
      int n = 0;
      if (b < B) {
        const int total = __ldg(p.seq_lens + b);
        n = total - req_lo(p, total);
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, o);
        if (tid >= o) incl += t;
      }
      if (b < B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(kFull, incl, 31);
    }
    if (tid == 0) {
      S.cum[0] = 0;
      S.scl[0] = __ldg(p.k_scale);
      S.scl[1] = __ldg(p.v_scale);
      S.epoch = __ldcg(p.ctl + kCtlFlat);
    }
  }
  __syncthreads();
  const long long T = (long long)S.cum[B] + (long long)(B - 1) * kSegKeys;
  int cs, ce;
  cta_range(S, B, T, G, c, cs, ce);
  if (tid == 0) {
    int b = 0, n = 0;
    while (b < B && S.cum[b + 1] <= cs) ++b;
    for (; b < B && S.cum[b] < ce && n < kMaxBatch; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = cs < ce ? n : 0;
  }
  __syncthreads();
  const int nseg = S.nseg;
  auto segment = [&](int k, int& b, int& total, int& start, int& end) {
    b = S.seg[k][0];
    total = __ldg(p.seq_lens + b);
    const int lo = req_lo(p, total);
    start = S.seg[k][1] + lo;
    end = S.seg[k][2] + lo;
    if (tid == 0) {
      for (int st = 0; st < STAGES; ++st) {
        mbar_init(&S.full[st], kProducers);
        mbar_init(&S.empty[st], kConsumers);
      }
      mbar_fence_init();
      S.outl = 0;
    }
    __syncthreads();
  };
  if (tid >= kConsumers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProdRegs) : "memory");
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      int b, total, start, end;
      segment(k, b, total, start, end);
      const int ntiles = (end - start + kTile - 1) / kTile;
      const int q = tid - kConsumers, ch = q & 7, r0 = q >> 3;
      const int* pt_row = p.page_table + (size_t)b * p.page_stride;
      const uint32_t pcol = (uint32_t)(ch * 16);
      const uint32_t pso = r0 * kRowBytes + ((ch ^ (r0 & 7)) << 4);
      int pg[4], pgn[4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int pos = start + r0 + 16 * kk;
        pg[kk] = pos < end ? __ldg(pt_row + pos) : 0;
      }
#pragma unroll 1
      for (int x = 0; x < ntiles; ++x) {
        const int st = x % STAGES;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int pos = start + (x + 1) * kTile + r0 + 16 * kk;
          pgn[kk] = (x + 1 < ntiles && pos < end) ? __ldg(pt_row + pos) : 0;
        }
        if (x >= STAGES) mbar_wait(&S.empty[st], ((x / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * kStageBytes), vb = smem_u32(S.v + st * kStageBytes);
        if (start + x * kTile + kTile <= end) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint32_t off = ((uint32_t)pg[kk] << 7) + pcol;
            cp_async16(kb + pso + kk * (16 * kRowBytes), p.k_cache + off);
            cp_async16(vb + pso + kk * (16 * kRowBytes), p.v_cache + off);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const int pos = start + x * kTile + r0 + 16 * kk;
            const uint32_t so = pso + kk * (16 * kRowBytes);
            if (pos < end) {
              const uint32_t off = ((uint32_t)pg[kk] << 7) + pcol;
              cp_async16(kb + so, p.k_cache + off);
              cp_async16(vb + so, p.v_cache + off);
            } else {
              cp_async16_zero(kb + so, p.k_cache);
              cp_async16_zero(vb + so, p.v_cache);
            }
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) pg[kk] = pgn[kk];
      }
      cp_wait<0>();
      __syncthreads();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsRegs) : "memory");
#pragma unroll 1
  for (int k = 0; k < nseg; ++k) {
    int b, total, start, end;
    segment(k, b, total, start, end);
#ifdef ATTN2_TREE
    if (tid < 8) S.am[tid] = __ldg(p.amask + b * 8 + tid);
#endif
    stage_queries<true>(p, S, b, tid);
    cp_commit();
    cp_wait<0>();
    fence_proxy_async();
    csync();
    float o[32], lrow[2], mrow[2];
    attend<true>(p, S, start, end, total - 8, o, lrow, mrow, [](int) {});
    merge_piece(p, &S.outl, b, 0, b + c, o, lrow, mrow);
    csync();
    if (tid == 0 && S.outl) atomicAdd(p.ctl + kCtlFlatOut + (S.epoch & 1) * kMaxBatch + b, 1);
    __syncthreads();
  }
  const int ep = S.epoch;
  if (tid == 0) {
    int* arr = p.ctl + kCtlFlat + 1 + (ep & 1);
    const int old = atom_add_acq_rel(arr, 1);
    if (old + 1 == G) {
      p.ctl[kCtlFlat + 1 + ((ep & 1) ^ 1)] = 0;
      for (int b = 0; b < kMaxBatch; ++b) p.ctl[kCtlFlatOut + ((ep & 1) ^ 1) * kMaxBatch + b] = 0;
      p.ctl[kCtlFlat] = ep + 1;
    } else {
      spin_until_at_least(arr, G);
    }
  }
  csync();
  const int rows = B * kRows;
  const int R = (rows + G - 1) / G;
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  for (int rbase = r_lo; rbase < r_hi; rbase += kConsumers / 8) {
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int b = act ? r / kRows : 0, rr = act ? r % kRows : 0;
    const bool outl = act && __ldcg(p.ctl + kCtlFlatOut + (ep & 1) * kMaxBatch + b) != 0;
    int c_first = 0, n_pieces = 0;
    if (outl) {
      const long long vs = (long long)S.cum[b] + (long long)b * kSegKeys;
      const long long ve = (long long)S.cum[b + 1] + (long long)b * kSegKeys;
      const int c_lo = max(0, (int)(vs * G / T) - 1), c_hi = min(G - 1, (int)(ve * G / T) + 1);
      c_first = -1;
      for (int cc = c_lo; cc <= c_hi; ++cc) {
        int a0, a1;
        cta_range(S, B, T, G, cc, a0, a1);
        if (a0 < a1 && a0 < S.cum[b + 1] && a1 > S.cum[b]) {
          if (c_first < 0) c_first = cc;
          n_pieces = cc - c_first + 1;
        }
      }
      c_first = max(c_first, 0);
    }
    finish_row(p, b, rr, act, tid & 7, outl, b + c_first, n_pieces);
  }
}

}

void attn2_verify(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView pages,
                  tvm::ffi::TensorView seq, tvm::ffi::TensorView ks, tvm::ffi::TensorView vs,
                  tvm::ffi::TensorView qkv, tvm::ffi::TensorView out, tvm::ffi::TensorView acc,
                  tvm::ffi::TensorView lsum, tvm::ffi::TensorView slot_o, tvm::ffi::TensorView slot_l,
                  tvm::ffi::TensorView slot_e, tvm::ffi::TensorView ctl, int64_t batch, int64_t flat,
                  int64_t splits, int64_t nc, int64_t page_stride, int64_t qkv_stride, double scale_log2,
                  int64_t window, int64_t pdl
#ifdef ATTN2_TREE
                  , tvm::ffi::TensorView amask
#endif
                  ) {
  using namespace attn2;
  auto stream = host::LaunchKernel::resolve_device(q.device());
  static int nsm = 0, occ_split = 0, occ_flat = 0;
  if (nsm == 0) {
    int dev = 0;
    host::RuntimeDeviceCheck(cudaGetDevice(&dev));
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    host::RuntimeDeviceCheck(
        cudaFuncSetAttribute(split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<false>()));
    host::RuntimeDeviceCheck(
        cudaFuncSetAttribute(flat_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<true>()));
    host::RuntimeDeviceCheck(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_split, split_kernel, kConsumers, smem_bytes<false>()));
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_flat, flat_kernel,
                                                                           kConsumers + kProducers, smem_bytes<true>()));
  }
  Params p;
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k.data_ptr());
  p.v_cache = static_cast<const uint8_t*>(v.data_ptr());
  p.page_table = static_cast<const int*>(pages.data_ptr());
  p.seq_lens = static_cast<const int*>(seq.data_ptr());
  p.k_scale = static_cast<const float*>(ks.data_ptr());
  p.v_scale = static_cast<const float*>(vs.data_ptr());
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.acc = static_cast<float*>(acc.data_ptr());
  p.lsum = static_cast<float*>(lsum.data_ptr());
  p.slot_o = static_cast<float*>(slot_o.data_ptr());
  p.slot_l = static_cast<float*>(slot_l.data_ptr());
  p.slot_e = static_cast<float*>(slot_e.data_ptr());
  p.ctl = static_cast<int*>(ctl.data_ptr());
  p.B = int(batch);
  p.page_stride = int(page_stride);
  p.qkv_stride = int(qkv_stride);
  p.window = int(window);
  p.nc = int(nc);
  p.scale_log2 = float(scale_log2);
#ifdef ATTN2_TREE
  p.amask = static_cast<const uint32_t*>(amask.data_ptr());
#endif
  dim3 grid;
  int bytes, threads;
  void (*kernel)(const Params);
  if (flat) {
    grid = dim3(unsigned(std::min(occ_flat, kFlatCtas) * nsm));
    p.n_splits = int(grid.x);
    p.nc = 1;
    kernel = flat_kernel;
    bytes = smem_bytes<true>();
    threads = kConsumers + kProducers;
  } else {
    const int cap = std::max(1, std::min(occ_split, 2) * nsm / int(batch));
    p.n_splits = std::max(1, std::min(int(splits), cap));
    grid = dim3(unsigned(p.n_splits), unsigned(batch));
    kernel = split_kernel;
    bytes = smem_bytes<false>();
    threads = kConsumers;
  }
  p.ns_magic = p.n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)p.n_splits - 1) / (uint64_t)p.n_splits) : 0u;
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(unsigned(threads));
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = pdl ? 1 : 0;
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, p));
  host::RuntimeDeviceCheck(cudaGetLastError());
}

}
