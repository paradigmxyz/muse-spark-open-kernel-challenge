// Fused routed-experts kernel for NVFP4 weights and BF16 activations on SM90 (W4A16).
//
// One launch runs GEMM1 with SwiGLU, GEMM2, the post-expert RMSNorm and the weighted sum over
// the top-k slots for the local experts of one rank. The grid is one CTA per SM and ends in a
// software grid barrier, so the launch needs every SM: nothing else may hold SMs while it
// runs, and a waiting CTA that spins past 2^31 cycles gives up and marks counters[8] instead
// of hanging (the output is then wrong). Weights stay NVFP4 in a layout made by
// nvfp4_w4a16_moe_sm90.repack_experts: 256-row units of 16 stages of 256 K, 36,864 bytes per
// stage (codes in wgmma register-fragment order, then the E4M3 block scales). The dequant
// forms code * block scale exactly in BF16, which needs positive normal E4M3 block scales.
// Rounding points follow the Marlin path: gate, up and the GEMM2 output are rounded to BF16
// before SwiGLU and before the norm. Sums of squares are formed in the final pass from the
// finished rows in a fixed order, so results do not vary run to run.
//
// Work is split into jobs of up to 64 tokens of one expert. Each 256-row weight unit streams
// through a shared-memory ring in 16 stages of 256 K, fed by one weights producer thread
// (cp.async.bulk) and one x producer thread. Four consumer warpgroups of 64 rows each run
// register-A wgmma with the job's x stage read from shared memory through a descriptor; jobs of
// at most two n8 tiles run on mma.sync instead, because an RS wgmma group at N = 8 or 16 costs
// the consumers more than the stage takes to stream. Phase A (GEMM1 and SwiGLU) deals whole
// units to the CTAs in snake order, largest jobs first. Phase B (GEMM2) units are claimed at run
// time from a global counter, so the CTA that drains its ring first takes the next unit. Every
// unit runs whole on one CTA.
//
// Compiled for hidden 4096, intermediate 4096, top-8, at most 32 local experts and at most 512
// tokens per launch; the host wrapper splits larger batches.

#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::nvfp4_w4a16_moe {

constexpr int kH = 4096;
constexpr int kTopK = 8;
constexpr int kLocalMax = 32;
// Routes per launch: kEmax (512 tokens) keeps the routing tables in shared memory, kEmaxLarge
// (4,096 tokens) keeps them in a per-CTA workspace region. kEmaxLarge is the largest power of
// two whose row index still fits the short in pos.
constexpr int kEmax = 4096;
constexpr int kEmaxLarge = 32768;
constexpr int kUnitBytes = 36864;
// A spin that lasts this many cycles marks the launch failed instead of hanging the run.
constexpr long long kSpinLimit = 1ll << 31;

// Filled by the host wrapper (nvfp4_w4a16_moe_sm90.cuh), which also gives each workspace's size.
struct Params {
  const __nv_bfloat16* x;  // [M, kH] activations of this launch's tokens
  const int* topk_ids;     // [M, kTopK] global expert ids; the kernel subtracts lo
  const float* topk_w;     // [M, kTopK] routing weights
  const float* gs13;       // per local expert NVFP4 global scale of w13f
  const float* gs2;        // per local expert NVFP4 global scale of w2f
  const float* nw;         // [kH] post-expert RMSNorm weight
  // Per-route GEMM2 rows, summed over the top-k slots in the final pass: FP32 rows times the
  // post-expert norm weight at kEmax routes, BF16 rows before that weight at kEmaxLarge.
  float* ybuf;
  float* ss;                  // zeroed by every launch and read by none; see the setup in moe_main_kernel
  int* ctr;                   // grid barrier generation and counts, the claim counter and the failure flag (ctr[8])
  __nv_bfloat16* out;         // [M, kH]
  const unsigned char* w13f;  // repacked gate and up weights, layout from repack_experts
  const unsigned char* w2f;   // repacked down weights
  unsigned char* xa;          // x gathered per job in the wgmma stage layout (GEMM1 input)
  unsigned char* xb;          // SwiGLU output per job in the same layout (GEMM2 input)
  int* xready;                // per job: x rows gathered so far; the kernel clears it before it returns
  int* done_as;               // per job and phase A stage: warpgroup publishes of its SwiGLU output; cleared at the end
  int M;
  int lo;    // first global expert id of this rank
  int nloc;  // number of local experts
  float eps;
  // Read only by moe_main_kernel<true>.
  const __nv_bfloat16* xw;  // pre-expert RMSNorm weight [kH]
  float xeps;               // pre-expert RMSNorm eps
  // Read only by the kEmaxLarge kernels: each CTA's pos and eid tables, kEmaxLarge entries per CTA.
  short* route_pos;
  signed char* route_eid;
};

__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ bool mbar_try(uint64_t* bar, unsigned parity) {
  unsigned ok;
  asm volatile(
      "{\n.reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return ok != 0;
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, unsigned bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1], %2, [%3], %4;" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void named_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// x tiles in global memory (xa from the gather, xb from phase A's epilogue) are written with
// generic stores and read by other CTAs through cp.async.bulk, which is the async proxy (PTX
// ISA 8.6, 9.7.10.28.2). Proxy-preserved base causality (8.9.5) does not carry a generic write
// to an async-proxy read without a proxy fence on the path, so every writer fences its own
// stores before the release, and the issuing thread fences again after its acquire: the
// bidirectional fence acts within one thread (9.7.15.4), and the second one keeps the chain
// valid under the reading where only the issuer's own later async operations are ordered.
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned bmul2(unsigned a, unsigned s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&s));
  return *reinterpret_cast<const unsigned*>(&r);
}

// One A fragment (16 rows x 16 k) from one repacked word. The repack permutes each word's
// 32 bits so that register j's two E2M1 codes land on bf16 bits {15, 8, 7, 6} (sign,
// exponent, mantissa) after at most one shift or rotate; the code then reads as its value
// times 2^-126. sg and sg8 hold the row's block scale (positive normal E4M3, checked in
// prepare) as bf16 scale * 2^119 in both halves, so the product is value * scale * 2^-7,
// exact in bf16; the epilogue multiplies by the global scale * 2^7.
__device__ __forceinline__ void dequant(unsigned w, unsigned sg, unsigned sg8, unsigned (&a)[4]) {
  constexpr unsigned kM = 0x81C081C0u;
  const unsigned r0 = w & kM;
  const unsigned r1 = (w << 6) & kM;
  const unsigned r2 = __funnelshift_r(w, w, 6) & kM;
  const unsigned r3 = ((w >> 4) & 0x00400040u) | ((w << 4) & 0x81808180u);
  a[0] = bmul2(r0, sg);
  a[1] = bmul2(r1, sg8);
  a[2] = bmul2(r2, sg);
  a[3] = bmul2(r3, sg8);
}

__device__ __forceinline__ unsigned scale_word(unsigned scw, int byte) {
  return __byte_perm(scw, 0u, 0x4040u + 0x0101u * byte) * 16u + 0x77807780u;
}

__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float bf16_lo(unsigned w) {
  return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16_hi(unsigned w) {
  return __uint_as_float(w & 0xffff0000u);
}

__device__ __forceinline__ unsigned word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ int warp_scan(int v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) {
      v += u;
    }
  }
  return v;
}

__device__ __forceinline__ bool spin_failed(long long t0, int* ctr, int code) {
  if (clock64() - t0 < kSpinLimit) {
    return false;
  }
  atomicOr(ctr + 8, code);
  return true;
}

// Pair-row positions of the routing entries in two passes. position_count forms each warp's
// per-expert counts; once setup has turned wc into each warp's first pair row per expert,
// position_fill writes every entry's row. Both must split the entries over the warps the same
// way, or the positions would be wrong. Each lane loads NB entries before it processes any:
// in global memory (kEmaxLarge) one load per 32 entries would cost a round trip each.
template <int NWARPS, int NB>
__device__ __forceinline__ void position_count(const signed char* eid_s, int (*wc)[kLocalMax], int E) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int ch = ((E + NWARPS * 32 - 1) / (NWARPS * 32)) * 32;
  const int i0 = warp * ch;
  const int i1 = min(E, i0 + ch);
  wc[warp][lane] = 0;
  __syncwarp();
  for (int base = i0; base < i1; base += 32 * NB) {
    int ev[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int i = base + 32 * b + lane;
      ev[b] = i < i1 ? eid_s[i] : -1;
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int eid = ev[b];
      const unsigned peers = __match_any_sync(0xffffffffu, eid);
      if (eid >= 0 && lane == __ffs(peers) - 1) {
        wc[warp][eid] += __popc(peers);
      }
      __syncwarp();
    }
  }
}

template <int NWARPS, int NB>
__device__ __forceinline__ void position_fill(const signed char* eid_s, short* pos, int (*wc)[kLocalMax], int E) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int ch = ((E + NWARPS * 32 - 1) / (NWARPS * 32)) * 32;
  const int i0 = warp * ch;
  const int i1 = min(E, i0 + ch);
  for (int base = i0; base < i1; base += 32 * NB) {
    int ev[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int i = base + 32 * b + lane;
      ev[b] = i < i1 ? eid_s[i] : -1;
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int i = base + 32 * b + lane;
      const int eid = ev[b];
      const unsigned peers = __match_any_sync(0xffffffffu, eid);
      if (eid >= 0) {
        pos[i] = static_cast<short>(wc[warp][eid] + __popc(peers & ((1u << lane) - 1u)));
      } else if (i < i1) {
        pos[i] = -1;
      }
      __syncwarp();
      if (eid >= 0 && lane == __ffs(peers) - 1) {
        wc[warp][eid] += __popc(peers);
      }
      __syncwarp();
    }
  }
}

// out[t] = sum over local slots s of topk_w * rsqrt(ss / H + eps) * y, with y already times
// (1 + post_norm_w) and each route's sum of squares ss formed here from its finished ybuf
// row, so the result does not depend on the order in which CTAs finished the rows. One token
// per item; thread tid holds columns 8 tid .. 8 tid + 7. Pass 1 sums y^2 per local slot (warp
// shuffles, then the warps' partials through red), pass 2 re-reads the rows. ybuf is read only
// after the grid barrier. red alternates between two halves by item parity, so one barrier per
// item orders the next item's writes after this item's reads of the other half.
// Columns 8 tid .. 8 tid + 7 of route row q as FP32 y values.
__device__ __forceinline__ void load_y(const Params& p, int q, int tid, float4& a, float4& b) {
  const float4* src = reinterpret_cast<const float4*>(p.ybuf + static_cast<size_t>(q) * kH) + tid * 2;
  a = __ldcg(src);
  b = __ldcg(src + 1);
}

template <int THREADS>
__device__ __forceinline__ void
final_pass_ss(const Params& p, const short* pos, float* red, int bar_id, int cta, int G) {
  static_assert(THREADS * 8 == kH, "8 columns per thread");
  constexpr int kW = THREADS / 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv = 1.f / kH;
  int par = 0;
  for (int t = cta; t < p.M; t += G, par ^= 1) {
    float* rb = red + par * (kW + 1) * kTopK;
    int qs[kTopK];
    float ps[kTopK];
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      qs[s] = pos[t * kTopK + s];
      ps[s] = 0.f;
      if (qs[s] >= 0) {
        float4 a;
        float4 b;
        load_y(p, qs[s], tid, a, b);
        ps[s] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (qs[s] >= 0) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          ps[s] += __shfl_xor_sync(0xffffffffu, ps[s], d);
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        rb[warp * kTopK + s] = ps[s];
      }
    }
    named_sync(bar_id, THREADS);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = 0.f;
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (qs[s] >= 0) {
        float sv = 0.f;
#pragma unroll
        for (int w = 0; w < kW; ++w) {
          sv += rb[w * kTopK + s];
        }
        const float c = __ldg(p.topk_w + t * kTopK + s) * rsqrtf(sv * inv + p.eps);
        float4 a;
        float4 b;
        load_y(p, qs[s], tid, a, b);
        acc[0] += c * a.x;
        acc[1] += c * a.y;
        acc[2] += c * a.z;
        acc[3] += c * a.w;
        acc[4] += c * b.x;
        acc[5] += c * b.y;
        acc[6] += c * b.z;
        acc[7] += c * b.w;
      }
    }
    uint4 o;
    unsigned* ow = reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(t) * kH + tid * 8) = o;
  }
}

// Columns 8 tid .. 8 tid + 7 of a BF16 route row as FP32 y values, with the norm weight applied
// by the multiply epilogue_b uses for FP32 rows, so y is the same in both forms.
__device__ __forceinline__ void bf16_y(const uint4& r, const float (&nw)[8], float4& a, float4& b) {
  a = make_float4(
      __fmul_rn(bf16_lo(r.x), nw[0]),
      __fmul_rn(bf16_hi(r.x), nw[1]),
      __fmul_rn(bf16_lo(r.y), nw[2]),
      __fmul_rn(bf16_hi(r.y), nw[3]));
  b = make_float4(
      __fmul_rn(bf16_lo(r.z), nw[4]),
      __fmul_rn(bf16_hi(r.z), nw[5]),
      __fmul_rn(bf16_lo(r.w), nw[6]),
      __fmul_rn(bf16_hi(r.w), nw[7]));
}

// final_pass_ss over the BF16 rows of a kEmaxLarge launch, with the same arithmetic in the same
// order. A thread's 16 bytes of every local row of the token are loaded together and kept for
// pass 2, so a token waits on one ybuf round trip instead of two per local slot.
template <int THREADS>
__device__ __forceinline__ void
final_pass_bf16(const Params& p, const short* pos, float* red, int bar_id, int cta, int G) {
  static_assert(THREADS * 8 == kH, "8 columns per thread");
  float nw[8];
  {
    const float4 n0 = __ldg(reinterpret_cast<const float4*>(p.nw) + threadIdx.x * 2);
    const float4 n1 = __ldg(reinterpret_cast<const float4*>(p.nw) + threadIdx.x * 2 + 1);
    const float v[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      nw[i] = v[i];
    }
  }
  constexpr int kW = THREADS / 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float inv = 1.f / kH;
  const __nv_bfloat16* ybf = reinterpret_cast<const __nv_bfloat16*>(p.ybuf);
  // The next token's pos entries are loaded during this token, so its row loads do not wait
  // behind a pos round trip.
  int qn[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    qn[s] = cta < p.M ? pos[cta * kTopK + s] : -1;
  }
  int par = 0;
  for (int t = cta; t < p.M; t += G, par ^= 1) {
    float* rb = red + par * (kW + 1) * kTopK;
    int qs[kTopK];
    uint4 r[kTopK];
    float tw[kTopK];
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      qs[s] = qn[s];
      r[s] = make_uint4(0, 0, 0, 0);
      tw[s] = 0.f;
      if (qs[s] >= 0) {
        r[s] = __ldcg(reinterpret_cast<const uint4*>(ybf + static_cast<size_t>(qs[s]) * kH) + tid);
        tw[s] = __ldg(p.topk_w + t * kTopK + s);
      }
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      qn[s] = t + G < p.M ? pos[(t + G) * kTopK + s] : -1;
    }
    float ps[kTopK];
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      ps[s] = 0.f;
      if (qs[s] >= 0) {
        float4 a;
        float4 b;
        bf16_y(r[s], nw, a, b);
        ps[s] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (qs[s] >= 0) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          ps[s] += __shfl_xor_sync(0xffffffffu, ps[s], d);
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        rb[warp * kTopK + s] = ps[s];
      }
    }
    named_sync(bar_id, THREADS);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = 0.f;
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (qs[s] >= 0) {
        float sv = 0.f;
#pragma unroll
        for (int w = 0; w < kW; ++w) {
          sv += rb[w * kTopK + s];
        }
        const float c = tw[s] * rsqrtf(sv * inv + p.eps);
        float4 a;
        float4 b;
        bf16_y(r[s], nw, a, b);
        acc[0] += c * a.x;
        acc[1] += c * a.y;
        acc[2] += c * a.z;
        acc[3] += c * a.w;
        acc[4] += c * b.x;
        acc[5] += c * b.y;
        acc[6] += c * b.z;
        acc[7] += c * b.w;
      }
    }
    uint4 o;
    unsigned* ow = reinterpret_cast<unsigned*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(t) * kH + tid * 8) = o;
  }
}

// kNC consumer warps (four warpgroups), plus two warps that hold the producer threads.
constexpr int kNC = 16;
constexpr int kNTM = kNC * 32 + 64;
constexpr int kNWarpsM = kNTM / 32;
constexpr int kNSWMax = 5;
constexpr int kNSX = 3;
// 5 weight slots + 3 x 8 KB x slots, 4 + 3 x 16 KB, or 3 + 3 x 32 KB: the x slot size follows
// the launch's largest job (max n-tile count), the weights ring takes the rest.
constexpr int kRingBytes = kNSWMax * kUnitBytes + kNSX * 8192;
constexpr int kUAM = 512;
constexpr int kBarWg = 3;
constexpr int kBarGather = 7;
constexpr int kBarFin = 8;
constexpr int kBarFold = 9;
constexpr int kBqEmpty = -2;

// The routing tables of a kEmax launch; larger launches keep them in the workspace (Params::
// route_pos, route_eid), where they take 3 bytes per route and CTA.
template <int kRoutes>
struct RouteTables {};

template <>
struct RouteTables<kEmax> {
  short pos[kEmax];
  signed char eid[kEmax];
};

template <int kRoutes>
struct __align__(128) SmemMain {
  // Jobs: every route local and each expert with one partial job.
  static constexpr int kJmax = kLocalMax + kRoutes / 64;
  // Phase B claim slots per CTA: G (kBqMax - 1) claims must cover kJmax x 16 units, which the
  // host checks against the SM count (64 covers 96 jobs from 25 SMs, 128 covers 544 from 69).
  static constexpr int kBqMax = kRoutes <= kEmax ? 64 : 128;
  static constexpr int kRouteCapacity = kRoutes;

  unsigned char rings[kRingBytes];
  uint64_t wfull[kNSWMax];
  uint64_t wempty[kNSWMax];
  uint64_t xfull[kNSX];
  uint64_t xempty[kNSX];
  int cnt[kLocalMax];
  int off[kLocalMax];
  int job0[kLocalMax];
  int wc[kNWarpsM][kLocalMax];
  int job_e[kJmax];
  int job_q[kJmax];
  int job_n[kJmax];
  int job_ntt[kJmax];
  int job_xo[kJmax];
  RouteTables<kRoutes> rt;
  int njobs;
  int nsw;
  int xsz;
  int xoff;
  // Jobs by n-tile count, largest first: the order phase A deals and phase B claims units in.
  // own_n is the number of phase A units dealt to this CTA.
  int ord[kJmax];
  int own_n;
  // The i-th claimed phase B unit (index into S.ord order, 16 per job), -1 once the claims
  // are exhausted, kBqEmpty until the weights producer writes it.
  int bq[kBqMax];
};

// This CTA's routing tables: pos (a route's row among the launch's local routes, -1 if remote)
// and eid (its local expert). The workspace copies are written and read only by their own CTA,
// so __syncthreads orders them; they must be read with coherent loads, not __ldg.
template <class Smem>
__device__ __forceinline__ auto route_pos(const Params& p, Smem& S) {
  if constexpr (Smem::kRouteCapacity == kEmax) {
    return S.rt.pos;
  } else {
    return p.route_pos + static_cast<size_t>(blockIdx.x) * Smem::kRouteCapacity;
  }
}

template <class Smem>
__device__ __forceinline__ auto route_eid(const Params& p, Smem& S) {
  if constexpr (Smem::kRouteCapacity == kEmax) {
    return S.rt.eid;
  } else {
    return p.route_eid + static_cast<size_t>(blockIdx.x) * Smem::kRouteCapacity;
  }
}

// Ring positions shared by the consumers and the producers: slot and lap per ring, the lap
// parity being the mbarrier phase to wait for.
struct Ring {
  int ws;
  int wlap;
  int xs;
  int xlap;
  // Set once per launch, since the split of the ring between weights and x slots depends on
  // the launch's largest job: weights ring slots, x slot 0's shared address and the x slot
  // size in bytes.
  int nsw;
  unsigned xb;
  unsigned xsz;
};

// With the largest x slot (32 KB) setup's split of kRingBytes leaves 3 weight slots.
constexpr int kXszMax = 32768;
constexpr int kNswAtXszMax = 3;
static_assert((kRingBytes - kNSX * kXszMax) / kUnitBytes == kNswAtXszMax, "setup's ring split");
__device__ __forceinline__ void ring_next_w(Ring& r, int nsw) {
  if (++r.ws == nsw) {
    r.ws = 0;
    ++r.wlap;
  }
}

__device__ __forceinline__ void ring_next_x(Ring& r) {
  if (++r.xs == kNSX) {
    r.xs = 0;
    ++r.xlap;
  }
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, unsigned n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(n) : "memory");
}

// Every consumer thread releases the weights slot itself (and the x slot on the mma.sync path),
// so the empty barriers count kNC * 32 arrivals. The wgmma path releases its x slot once per
// warp, so that arrive counts for the warp's 32 threads.
__device__ __forceinline__ void x_release_warp(uint64_t* bar, int lane) {
  if (lane == 0) {
    mbar_arrive_n(bar, 32);
  }
}

__device__ __forceinline__ void mbar_wait_to(uint64_t* bar, unsigned parity, int* ctr, int code) {
  if (mbar_try(bar, parity)) {
    return;
  }
  const long long t0 = clock64();
  while (!mbar_try(bar, parity)) {
    if (spin_failed(t0, ctr, code)) {
      break;
    }
  }
}

__device__ __forceinline__ void spin_ge(const int* p, int target, int* ctr, int code) {
  if (ld_acquire(p) >= target) {
    return;
  }
  const long long t0 = clock64();
  while (ld_acquire(p) < target) {
    __nanosleep(64);
    if (spin_failed(t0, ctr, code)) {
      break;
    }
  }
}

// The claimed-unit queue S.bq: one writer (the weights producer), readers in the same CTA.
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}

__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}

template <class Smem>
__device__ __forceinline__ int bq_get(const Smem& S, int i, int* ctr) {
  int m = ld_acquire_cta(&S.bq[i]);
  if (m != kBqEmpty) {
    return m;
  }
  const long long t0 = clock64();
  while ((m = ld_acquire_cta(&S.bq[i])) == kBqEmpty) {
    __nanosleep(32);
    if (spin_failed(t0, ctr, 256)) {
      return -1;
    }
  }
  return m;
}

__device__ __forceinline__ void bulk_load_plain(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void wgmma_n8(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n16(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n24(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
      "{%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n32(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n40(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19}, "
      "{%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n48(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
      "%23}, "
      "{%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n56(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
      "%23, %24, %25, %26, %27}, "
      "{%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

__device__ __forceinline__ void wgmma_n64(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, "
      "%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
      "%23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

template <int NTT>
__device__ __forceinline__ void wgmma(float (&d)[32], const unsigned (&a)[4], uint64_t desc) {
  if constexpr (NTT == 1) {
    wgmma_n8(d, a, desc);
  }
  if constexpr (NTT == 2) {
    wgmma_n16(d, a, desc);
  }
  if constexpr (NTT == 3) {
    wgmma_n24(d, a, desc);
  }
  if constexpr (NTT == 4) {
    wgmma_n32(d, a, desc);
  }
  if constexpr (NTT == 5) {
    wgmma_n40(d, a, desc);
  }
  if constexpr (NTT == 6) {
    wgmma_n48(d, a, desc);
  }
  if constexpr (NTT == 7) {
    wgmma_n56(d, a, desc);
  }
  if constexpr (NTT == 8) {
    wgmma_n64(d, a, desc);
  }
}

// Pins the live accumulators so the compiler neither copies them across an async wgmma nor
// moves them to local memory.
template <int NTT>
__device__ __forceinline__ void acc_fence(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) {
    asm volatile("" : "+f"(d[i])::"memory");
  }
}

// A wgmma keeps reading its A registers until it retires, which the compiler cannot see; a
// group's fragments are pinned after the wait that retires it, so the next group's dequant
// lands in other registers instead of behind a full pipeline drain.
__device__ __forceinline__ void a_pin(unsigned (&a)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      asm volatile("" : "+r"(a[i][k])::"memory");
    }
  }
}

struct SegInfo {
  int j;
  int u;
  int st_b;
  int st_e;
};

// Phase A deals the units of all jobs, sorted by n-tile count with the largest first (S.ord,
// 32 units per job), to the CTAs in snake order: round r gives CTA c the unit r G + c (r even)
// or r G + G - 1 - c (r odd). Every unit runs whole on one CTA.
__device__ __forceinline__ int own_unit(int r, int cta, int G) {
  return r * G + ((r & 1) ? G - 1 - cta : cta);
}

// The global stage range [gb, ge) of this CTA's i-th phase A unit.
template <class Smem>
__device__ __forceinline__ void seg_at(const Smem& S, int i, int cta, int G, int& gb, int& ge) {
  const int k = own_unit(i, cta, G);
  gb = S.ord[k >> 5] * kUAM + (k & 31) * 16;
  ge = gb + 16;
}

__device__ __forceinline__ SegInfo seg_info(int gb, int ge) {
  SegInfo si;
  si.j = gb >> 9;
  si.u = (gb & 511) >> 4;
  si.st_b = gb & 15;
  si.st_e = ((ge - 1) & 15) + 1;
  return si;
}

__device__ __forceinline__ float silu_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Phase B reads the SwiGLU output through bulk copies (the async proxy), so every writer fences
// the proxy before the warpgroup barrier. One red.release after bar.sync then publishes all 128
// threads' stores by cumulativity.
__device__ __forceinline__ void publish_a(const Params& p, int target, int wg, int tid_wg) {
  fence_proxy_async_global();
  named_sync(kBarWg + wg, 128);
  if (tid_wg == 0) {
    red_release_add(p.done_as + target, 1);
  }
}

// The SwiGLU output goes straight into phase B's x layout (stage u / 2 of the job, 16-byte row
// per token and 8-feature chunk), then each warpgroup releases the stage's readiness counter.
template <int NTT, class Smem>
__device__ __forceinline__ void
epilogue_a(const Params& p, Smem& S, const float (&acc)[32], int j, int u, int wg, int w, int tid_wg) {
  const int lane = tid_wg & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int ntok = S.job_n[j];
  const float gsa = __ldg(p.gs13 + S.job_e[j]) * 128.f;
  const int rb = 16 * u + 4 * wg + w;
  const int st = u >> 1;
  // Feature kk of the stage sits at mma-k position 16 (4 c + s) + (j < 2 ? 2 t4k + j :
  // 8 + 2 t4k + j - 2) with kk = 64 c + 16 t4k + 4 s + j (the fat layout's k order).
  const int kk = 8 * (rb & 31) + g;
  const int step = 4 * (kk >> 6) + ((kk >> 2) & 3);
  const int chunk8 = 2 * step + ((kk & 3) >> 1);
  const int elem = 2 * ((kk >> 4) & 3) + (kk & 1);
  unsigned char* base = p.xb + static_cast<size_t>(S.job_xo[j]) * 65536 + static_cast<size_t>(st) * NTT * 4096 +
                        chunk8 * 128 + (2 * t4) * 16 + elem * 2;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) {
    const int tok = 8 * nt + 2 * t4;
    const float g0 = bf16r(acc[4 * nt] * gsa);
    const float g1 = bf16r(acc[4 * nt + 1] * gsa);
    const float u0 = bf16r(acc[4 * nt + 2] * gsa);
    const float u1 = bf16r(acc[4 * nt + 3] * gsa);
    const float h0 = g0 * silu_rcp(1.f + __expf(-g0)) * u0;
    const float h1 = g1 * silu_rcp(1.f + __expf(-g1)) * u1;
    __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(base + nt * 4096);
    if (tok < ntok) {
      d[0] = __float2bfloat16_rn(h0);
    }
    if (tok + 1 < ntok) {
      d[8] = __float2bfloat16_rn(h1);
    }
  }
  publish_a(p, j * 16 + st, wg, tid_wg);
}

template <int NTT, class Smem>
__device__ __forceinline__ void
epilogue_b(const Params& p, Smem& S, const float (&acc)[32], int j, int u, int wg, int w, int tid_wg) {
  const int lane = tid_wg & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int ntok = S.job_n[j];
  const int q0 = S.job_q[j];
  const float gsb = __ldg(p.gs2 + S.job_e[j]) * 128.f;
  const int rb = 16 * u + 4 * wg + w;
  const int col0 = rb * 16 + g;
  const int col1 = col0 + 8;
  if constexpr (Smem::kRouteCapacity == kEmax) {
    const float w0 = __ldg(p.nw + col0);
    const float w1 = __ldg(p.nw + col1);
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      const int tok = 8 * nt + 2 * t4;
      const float y00 = bf16r(acc[4 * nt] * gsb) * w0;
      const float y01 = bf16r(acc[4 * nt + 1] * gsb) * w0;
      const float y10 = bf16r(acc[4 * nt + 2] * gsb) * w1;
      const float y11 = bf16r(acc[4 * nt + 3] * gsb) * w1;
      float* dst = p.ybuf + static_cast<size_t>(q0 + tok) * kH;
      if (tok < ntok) {
        dst[col0] = y00;
        dst[col1] = y10;
      }
      if (tok + 1 < ntok) {
        dst[kH + col0] = y01;
        dst[kH + col1] = y11;
      }
    }
  } else {
    // Half the bytes of FP32 rows and the same values: the row is BF16 before the norm weight,
    // and the final pass forms the same FP32 product with it.
    __nv_bfloat16* rows = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      const int tok = 8 * nt + 2 * t4;
      __nv_bfloat16* dst = rows + static_cast<size_t>(q0 + tok) * kH;
      if (tok < ntok) {
        dst[col0] = __float2bfloat16_rn(acc[4 * nt] * gsb);
        dst[col1] = __float2bfloat16_rn(acc[4 * nt + 2] * gsb);
      }
      if (tok + 1 < ntok) {
        dst[kH + col0] = __float2bfloat16_rn(acc[4 * nt + 1] * gsb);
        dst[kH + col1] = __float2bfloat16_rn(acc[4 * nt + 3] * gsb);
      }
    }
  }
}

template <int NTT, class Smem>
__device__ __forceinline__ void
finish_segment(const Params& p, Smem& S, const float (&acc)[32], const SegInfo& si, int ph, int wg, int w, int tid_wg) {
  if (ph == 0) {
    epilogue_a<NTT>(p, S, acc, si.j, si.u, wg, w, tid_wg);
  } else {
    epilogue_b<NTT>(p, S, acc, si.j, si.u, wg, w, tid_wg);
  }
}

// One segment (stages st_b..st_e of one unit) on a consumer warpgroup: per stage the warp's
// 16 words and 32 scale bytes come out of the weights ring into registers, then 16 k16 steps
// of dequant and wgmma in groups of two, one group kept in flight.
template <int NTT, int PH, class Smem>
__device__ __forceinline__ void
run_segment_wgmma(const Params& p, Smem& S, const SegInfo& si, float (&acc)[32], Ring& rg, int& xrel, int G) {
  constexpr int ph = PH;
  constexpr int DEPTH = 2;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wg = warp >> 2;
  const int w = warp & 3;
  const int tid_wg = tid & 127;
  unsigned af[DEPTH][2][4];
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) {
    acc[i] = 0.f;
  }
  acc_fence<NTT>(acc);
  // x slot 0's descriptor is built once per segment; a stage adds its slot's offset in 16-byte
  // units (shared addresses stay below 2^18, so the 14-bit address field cannot carry).
  const unsigned xb0 = __shfl_sync(0xffffffffu, rg.xb, 0);
  const uint64_t dx0 =
      ((xb0 & 0x3ffffu) >> 4) | (static_cast<uint64_t>(128 >> 4) << 16) | (static_cast<uint64_t>(4096 >> 4) << 32);
  static_assert(DEPTH == 2, "written for two wgmma groups in flight");
  // Code group c (steps 4c to 4c + 3) sits in cb[c & 1]; scw[0] holds the scale bytes of
  // groups 0 and 1, scw[1] those of groups 2 and 3.
  const unsigned char* wbase = S.rings + (wg * 4 + w) * 2048 + lane * 16;
  const unsigned char* sbase = S.rings + 32768 + (wg * 4 + w) * 256 + lane * 8;
  uint4 cb[2];
  unsigned scw[2];
  int ws = rg.ws;
  int xs = rg.xs;
  const uint4* cp = reinterpret_cast<const uint4*>(wbase + ws * kUnitBytes);
  const unsigned* sp = reinterpret_cast<const unsigned*>(sbase + ws * kUnitBytes);
  if (si.st_b < si.st_e) {
    mbar_wait_to(&S.wfull[ws], rg.wlap & 1, p.ctr, 2);
    cb[0] = cp[0];
    scw[0] = sp[0];
    ring_next_w(rg, rg.nsw);
    mbar_wait_to(&S.xfull[xs], rg.xlap & 1, p.ctr, 8);
  }
#pragma unroll 1
  for (int st = si.st_b; st < si.st_e; ++st) {
    if (st > si.st_b) {
      ws = rg.ws;
      mbar_wait_to(&S.wfull[ws], rg.wlap & 1, p.ctr, 2);
      cp = reinterpret_cast<const uint4*>(wbase + ws * kUnitBytes);
      sp = reinterpret_cast<const unsigned*>(sbase + ws * kUnitBytes);
      cb[0] = cp[0];
      scw[0] = sp[0];
      ring_next_w(rg, rg.nsw);
      mbar_wait_to(&S.xfull[xs], rg.xlap & 1, p.ctr, 8);
    }
    const unsigned xszc = rg.xsz;
    const uint64_t d0 = dx0 + (__shfl_sync(0xffffffffu, static_cast<unsigned>(xs) * xszc, 0) >> 4);
#pragma unroll
    for (int s = 0; s < 16; s += 2) {
      const int c = s >> 2;
      const int b = (s >> 1) % DEPTH;
      if ((s & 3) == 0 && c < 3) {
        cb[(c + 1) & 1] = cp[(c + 1) * 32];
        if (c == 1) {
          scw[1] = sp[1];
        }
      }
      const unsigned sg = scale_word(scw[c >> 1], (2 * c) & 3);
      const unsigned sg8 = scale_word(scw[c >> 1], (2 * c + 1) & 3);
      dequant(word(cb[c & 1], s & 3), sg, sg8, af[b][0]);
      dequant(word(cb[c & 1], (s + 1) & 3), sg, sg8, af[b][1]);

      wg_fence();
      wgmma<NTT>(acc, af[b][0], d0 + s * 16);
      wgmma<NTT>(acc, af[b][1], d0 + (s + 1) * 16);
      wg_commit();
      wg_wait<DEPTH - 1>();
      a_pin(af[(b + 1) % DEPTH]);
      if (s == 0 && xrel >= 0) {
        x_release_warp(&S.xempty[xrel], lane);
        xrel = -1;
      }
      if (s == 10) {
        // Every generic read of this slot (groups 0 to 3, both scale words) is in
        // this thread's program order before the fence. The last one was issued
        // a whole group earlier (s == 8) so that the fence's MEMBAR does not find
        // it still in flight.
        fence_proxy_async();

        mbar_arrive(&S.wempty[ws]);
      }
    }
    xrel = xs;

    ring_next_x(rg);

    xs = rg.xs;
  }

  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < DEPTH; ++b) {
    a_pin(af[b]);
  }
  acc_fence<NTT>(acc);
  if (xrel >= 0) {
    x_release_warp(&S.xempty[xrel], lane);
    xrel = -1;
  }
  finish_segment<NTT>(p, S, acc, si, ph, wg, w, tid_wg);
}

__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

// The segment loop on mma.sync m16n8k16 for small N. A warp's wgmma m64 A fragment is the
// mma.sync A fragment of its 16 rows, and the m64nN accumulator per warp is NTT m16n8
// accumulators in the same order, so the ring layouts, the dequant and the
// epilogues are shared with the wgmma path. B comes from the x slot by ldmatrix: one x4 covers
// two k16 steps of one n8 tile (step s's two 8-k core matrices at 256 s and 256 s + 128).
// Each warp runs on its own, with no warpgroup-wide sync.
template <int NTT, int PH, class Smem>
__device__ __forceinline__ void run_segment_mma_sync(const Params& p, Smem& S, const SegInfo& si, Ring& rg, int G) {
  constexpr int ph = PH;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wg = warp >> 2;
  const int w = warp & 3;
  const int tid_wg = tid & 127;
  // Each n8 tile's 16-step mma.sync chain is split over two accumulators (even and odd k16
  // steps), halving the dependent chain per stage: a stage's compute was measured at 1.02 us
  // against about 0.66 us of issue for its four warps per scheduler.
  float acc[32];
  float acc2[4 * NTT];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    acc[i] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < (4 * NTT); ++i) {
    acc2[i] = 0.f;
  }
  const unsigned lrow = static_cast<unsigned>((lane >> 3) * 128 + (lane & 7) * 16);
  const unsigned xb0 = rg.xb + lrow;
#pragma unroll 1
  for (int st = si.st_b; st < si.st_e; ++st) {
    const int ws = rg.ws;
    mbar_wait_to(&S.wfull[ws], rg.wlap & 1, p.ctr, 2);
    const unsigned char* wslot = S.rings + ws * kUnitBytes;
    const uint4* cp = reinterpret_cast<const uint4*>(wslot + (wg * 4 + w) * 2048) + lane;
    uint4 cw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      cw[i] = cp[i * 32];
    }
    const uint2 sc = *reinterpret_cast<const uint2*>(wslot + 32768 + (wg * 4 + w) * 256 + lane * 8);
    ring_next_w(rg, rg.nsw);
    const int xs = rg.xs;
    mbar_wait_to(&S.xfull[xs], rg.xlap & 1, p.ctr, 8);
    const unsigned xbase = xb0 + static_cast<unsigned>(xs) * rg.xsz;
#pragma unroll
    for (int s = 0; s < 16; s += 2) {
      const int c = s >> 2;
      const unsigned scw = c < 2 ? sc.x : sc.y;
      const unsigned sg = scale_word(scw, (2 * c) & 3);
      const unsigned sg8 = scale_word(scw, (2 * c + 1) & 3);
      unsigned a0[4];
      unsigned a1[4];
      dequant(word(cw[c], s & 3), sg, sg8, a0);
      dequant(word(cw[c], (s + 1) & 3), sg, sg8, a1);
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        unsigned b[4];
        ldsm_x4(b, xbase + nt * 4096 + s * 256);
        float (&c4)[4] = *reinterpret_cast<float (*)[4]>(acc + 4 * nt);
        mma_bf16(c4, a0, b[0], b[1]);
        float (&d4)[4] = *reinterpret_cast<float (*)[4]>(acc2 + 4 * nt);
        mma_bf16(d4, a1, b[2], b[3]);
      }
      if (s == 0) {
        // As on the wgmma path: the weights slot's reads were issued before this point.
        fence_proxy_async();
        mbar_arrive(&S.wempty[ws]);
      }
    }
    // The x slot is refilled by the async proxy after these generic-proxy reads.
    fence_proxy_async();
    mbar_arrive(&S.xempty[xs]);
    ring_next_x(rg);
  }
#pragma unroll
  for (int i = 0; i < 4 * NTT; ++i) {
    acc[i] += acc2[i];
  }

  finish_segment<NTT>(p, S, acc, si, ph, wg, w, tid_wg);
}

// Segments run grouped by n-tile count, each group in its own loop: with several wgmma shapes
// inside one enclosing loop ptxas serializes every wgmma (C7512). The producers walk the same
// order. Jobs of at most 2 n8 tiles run on mma.sync: at N = 8 or 16 a register-A wgmma group
// costs the consumers more than the stage takes to stream.
template <int NTT, class Smem>
__device__ __forceinline__ void
run_group(const Params& p, Smem& S, float (&acc)[32], Ring& rg, int& xrel, int cta, int G) {
  const int ns = S.own_n;
#pragma unroll 1
  for (int i = 0; i < ns; ++i) {
    int gb;
    int ge;
    seg_at(S, i, cta, G, gb, ge);
    if (S.job_ntt[gb >> 9] != NTT) {
      continue;
    }
    SegInfo si = seg_info(gb, ge);
    if constexpr (NTT <= 2) {
      run_segment_mma_sync<NTT, 0>(p, S, si, rg, G);
    } else {
      run_segment_wgmma<NTT, 0>(p, S, si, acc, rg, xrel, G);
    }
  }
}

template <class Smem>
__device__ __forceinline__ void
consumer_phase_a(const Params& p, Smem& S, float (&acc)[32], Ring& rg, int& xrel, int cta, int G) {
  run_group<8>(p, S, acc, rg, xrel, cta, G);
  run_group<7>(p, S, acc, rg, xrel, cta, G);
  run_group<6>(p, S, acc, rg, xrel, cta, G);
  run_group<5>(p, S, acc, rg, xrel, cta, G);
  run_group<4>(p, S, acc, rg, xrel, cta, G);
  run_group<3>(p, S, acc, rg, xrel, cta, G);
  run_group<2>(p, S, acc, rg, xrel, cta, G);
  run_group<1>(p, S, acc, rg, xrel, cta, G);
}

// Phase B units are claimed at run time (the weights producer posts them to S.bq) and run in
// claim order. Claims rise through S.ord, whose n-tile counts never rise, so one loop per count,
// largest first, takes them all in order.
template <int NTT, class Smem>
__device__ __forceinline__ void
run_claimed_group(const Params& p, Smem& S, float (&acc)[32], Ring& rg, int& xrel, int& qi, int cta, int G) {
#pragma unroll 1
  while (qi < Smem::kBqMax) {
    const int m = bq_get(S, qi, p.ctr);
    if (m < 0) {
      return;
    }
    const int j = S.ord[m >> 4];
    if (S.job_ntt[j] != NTT) {
      return;
    }
    SegInfo si;
    si.j = j;
    si.u = m & 15;
    si.st_b = 0;
    si.st_e = 16;
    if constexpr (NTT <= 2) {
      run_segment_mma_sync<NTT, 1>(p, S, si, rg, G);
    } else {
      run_segment_wgmma<NTT, 1>(p, S, si, acc, rg, xrel, G);
    }
    ++qi;
  }
}

template <class Smem>
__device__ __forceinline__ void
consumer_phase_b(const Params& p, Smem& S, float (&acc)[32], Ring& rg, int& xrel, int cta, int G) {
  int qi = 0;
  run_claimed_group<8>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<7>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<6>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<5>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<4>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<3>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<2>(p, S, acc, rg, xrel, qi, cta, G);
  run_claimed_group<1>(p, S, acc, rg, xrel, qi, cta, G);
}

template <class Smem>
__device__ __forceinline__ void consumers(const Params& p, Smem& S, int cta, int G) {
  Ring rg = {0, 0, 0, 0, 0, 0u, 0u};
  rg.nsw = S.nsw;
  rg.xb = smem_u32(S.rings + S.xoff);
  rg.xsz = static_cast<unsigned>(S.xsz);
  int xrel = -1;
  float acc[32];
  consumer_phase_a(p, S, acc, rg, xrel, cta, G);
  consumer_phase_b(p, S, acc, rg, xrel, cta, G);
}

template <class Smem>
__device__ __forceinline__ void wproducer(const Params& p, Smem& S, int cta, int G, uint64_t pol) {
  Ring rg = {0, 0, 0, 0};
  const int ns = S.own_n;
  for (int n = 1; n <= 8; ++n) {
    const int ntt = 9 - n;
    for (int i = 0; i < ns; ++i) {
      int gb;
      int ge;
      seg_at(S, i, cta, G, gb, ge);
      const int j = gb >> 9;
      if (S.job_ntt[j] != ntt) {
        continue;
      }
      const int u = (gb & 511) >> 4;
      const int e = S.job_e[j];
      const unsigned char* base = p.w13f + static_cast<size_t>(e * 32 + u) * 16 * kUnitBytes;
      const int st_e = ((ge - 1) & 15) + 1;
      for (int st = gb & 15; st < st_e; ++st) {
        const int ws = rg.ws;
        if (rg.wlap > 0) {
          mbar_wait_to(&S.wempty[ws], (rg.wlap - 1) & 1, p.ctr, 16);
        }
        mbar_expect_tx(&S.wfull[ws], kUnitBytes);
        bulk_load(
            S.rings + ws * kUnitBytes, base + static_cast<size_t>(st) * kUnitBytes, kUnitBytes, &S.wfull[ws], pol);
        ring_next_w(rg, S.nsw);
      }
    }
  }
  // Claim only once a slot is free, so the claim lands as late as the ring allows: the
  // CTA that drains first takes the next unit. The counter is a plain atomic (exactly
  // one claimant per value); the units' inputs still come through done_as. CTA 0 zeroes
  // it after the grid barrier, which every claim precedes. The queue's last entry is
  // always the end marker, so a CTA stops after kBqMax - 1 claims and the others take
  // the remaining units.
  constexpr int kBqMax = Smem::kBqMax;
  int* claim = p.ctr + 10;
  const int units = S.njobs * 16;
  for (int i = 0; i < kBqMax; ++i) {
    if (rg.wlap > 0) {
      mbar_wait_to(&S.wempty[rg.ws], (rg.wlap - 1) & 1, p.ctr, 16);
    }
    int m = i < kBqMax - 1 ? atomicAdd(claim, 1) : units;
    if (m >= units) {
      m = -1;
    }
    st_release_cta(&S.bq[i], m);
    if (m < 0) {
      break;
    }
    const int j = S.ord[m >> 4];
    const unsigned char* base = p.w2f + static_cast<size_t>(S.job_e[j] * 16 + (m & 15)) * 16 * kUnitBytes;
    for (int st = 0; st < 16; ++st) {
      const int ws = rg.ws;
      if (st > 0 && rg.wlap > 0) {
        mbar_wait_to(&S.wempty[ws], (rg.wlap - 1) & 1, p.ctr, 16);
      }
      mbar_expect_tx(&S.wfull[ws], kUnitBytes);
      bulk_load(S.rings + ws * kUnitBytes, base + static_cast<size_t>(st) * kUnitBytes, kUnitBytes, &S.wfull[ws], pol);
      ring_next_w(rg, S.nsw);
    }
  }
}

// Phase A stages come from the gathered x rows once the job's rows are all in; phase B
// stages from the SwiGLU output once the stage's 8 warpgroup units have released it. Each
// acquire is followed by fence.proxy.async.global because the bulk copy reads, through the
// async proxy, rows that other threads wrote with generic stores.
template <class Smem>
__device__ __forceinline__ void xproducer(const Params& p, Smem& S, int cta, int G) {
  Ring rg = {0, 0, 0, 0};
  const int ns = S.own_n;
  for (int n = 1; n <= 8; ++n) {
    const int ntt = 9 - n;
    for (int i = 0; i < ns; ++i) {
      int gb;
      int ge;
      seg_at(S, i, cta, G, gb, ge);
      const int j = gb >> 9;
      if (S.job_ntt[j] != ntt) {
        continue;
      }
      const unsigned bytes = ntt * 4096;
      const unsigned char* base = p.xa + static_cast<size_t>(S.job_xo[j]) * 65536;
      spin_ge(p.xready + j, S.job_n[j], p.ctr, 32);
      fence_proxy_async_global();
      const int st_e = ((ge - 1) & 15) + 1;
      for (int st = gb & 15; st < st_e; ++st) {
        const int xs = rg.xs;
        if (rg.xlap > 0) {
          mbar_wait_to(&S.xempty[xs], (rg.xlap - 1) & 1, p.ctr, 64);
        }
        mbar_expect_tx(&S.xfull[xs], bytes);
        bulk_load_plain(S.rings + S.xoff + xs * S.xsz, base + static_cast<size_t>(st) * bytes, bytes, &S.xfull[xs]);
        ring_next_x(rg);
      }
    }
  }
  for (int i = 0; i < Smem::kBqMax; ++i) {
    const int m = bq_get(S, i, p.ctr);
    if (m < 0) {
      break;
    }
    const int j = S.ord[m >> 4];
    const unsigned bytes = S.job_ntt[j] * 4096;
    const unsigned char* base = p.xb + static_cast<size_t>(S.job_xo[j]) * 65536;
    for (int st = 0; st < 16; ++st) {
      const int xs = rg.xs;
      if (rg.xlap > 0) {
        mbar_wait_to(&S.xempty[xs], (rg.xlap - 1) & 1, p.ctr, 64);
      }
      spin_ge(p.done_as + j * 16 + st, 8, p.ctr, 128);
      fence_proxy_async_global();
      mbar_expect_tx(&S.xfull[xs], bytes);
      bulk_load_plain(S.rings + S.xoff + xs * S.xsz, base + static_cast<size_t>(st) * bytes, bytes, &S.xfull[xs]);
      ring_next_x(rg);
    }
  }
}

// The gather's store address for entry i at stage position q; a function so the fold variant
// can form it after the norm instead of holding 8 pointers across the reduction.
template <class Smem>
__device__ __forceinline__ unsigned char* gx_dst_e(const Params& p, const Smem& S, int e, int q, int gt) {
  const int r = q - S.off[e];
  const int jj = S.job0[e] + (r >> 6);
  const int n = r & 63;
  return p.xa + static_cast<size_t>(S.job_xo[jj]) * 65536 + ((4 * gt) >> 7) * S.job_ntt[jj] * 4096 + (n >> 3) * 4096 +
         (n & 7) * 16;
}

template <class Smem>
__device__ __forceinline__ unsigned char* gx_dst(const Params& p, const Smem& S, int i, int q, int gt) {
  return gx_dst_e(p, S, route_eid(p, S)[i], q, gt);
}

// The kEmaxLarge tables are in global memory, where a batch's eid loads beside its pos loads
// replace one dependent round trip per entry at the eid's first use. qe[k] holds pos << 8 |
// eid, or -1 for a remote route, so qe >> 8 is pos in both cases.
template <int kGB, class Smem>
__device__ __forceinline__ void gx_tables(const Params& p, const Smem& S, int ib, int G, int E, int (&qe)[kGB]) {
#pragma unroll
  for (int k = 0; k < kGB; ++k) {
    const int i = ib + k * G;
    const int q = i < E ? route_pos(p, S)[i] : -1;
    const int e = i < E ? route_eid(p, S)[i] : 0;
    qe[k] = q >= 0 ? q << 8 | e : -1;
  }
}

__device__ __forceinline__ uint4 gx_load(const Params& p, int i, int gt) {
  return __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(i >> 3) * kH) + gt);
}

// The fold variant keeps 2 x 8 x 4 warp partials past SmemMain, so SmemMain's layout and the
// plain kernel stay as they are.
template <int kRoutes>
inline constexpr int kFoldRedOffset = static_cast<int>((sizeof(SmemMain<kRoutes>) + 15) / 16 * 16);
template <int kRoutes>
inline constexpr int kFoldSmemBytes = kFoldRedOffset<kRoutes> + 2 * 8 * 4 * 4;
static_assert(kFoldSmemBytes<kEmax> <= 232448, "fold partials do not fit in shared memory");
static_assert(kFoldSmemBytes<kEmaxLarge> <= 232448, "fold partials do not fit in shared memory");

__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) {
  return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
         (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

// Scales the 8 columns 8 gt .. 8 gt + 7 that thread gt holds of each batch entry ib + k G by
// the pre-expert RMSNorm, in torch 2.14.1's CUDA order (vectorized_layer_norm_kernel with
// rms_norm, block (32, 4)) so the result equals F.rms_norm bit for bit: thread t of group
// gt / 128 forms, for entries r and r + 4 of the batch, the sum of squares torch's thread t
// forms (4-column vectors t + 128 m in order, one fused multiply-add per column), the warps
// reduce with the same shuffle-down tree, and the four warp sums combine as (w0 + w2) +
// (w1 + w3). It then loads each entry's 16 bytes (an L1 hit after the reduction read the row),
// scales them and sets dst, so the 8 entries are not held in registers across the barrier.
// Only threads gt < 512 call it; red alternates by batch so one barrier suffices.
template <int kGB, class Smem>
__device__ __forceinline__ void fold_norm(
    const Params& p,
    const Smem& S,
    float* red,
    uint4 (&v)[kGB],
    unsigned char* (&dst)[kGB],
    int ib,
    int G,
    int E,
    int gt,
    int lane) {
  static_assert(kGB == 8, "4 groups of 128 threads cover 8 entries in two rounds");
  constexpr bool kLarge = Smem::kRouteCapacity != kEmax;
  const int t = gt & 127;
  int qe[kGB];
  if constexpr (kLarge) {
    gx_tables(p, S, ib, G, E, qe);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int k = (gt >> 7) + 4 * h;
    const int i = ib + k * G;
    float s = 0.0f;
    if (i < E && route_pos(p, S)[i] >= 0) {
      const uint2* row = reinterpret_cast<const uint2*>(p.x + static_cast<size_t>(i >> 3) * kH);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const uint2 u = __ldg(row + t + 128 * m);
        const float a0 = bf16_lo(u.x);
        const float a1 = bf16_hi(u.x);
        const float a2 = bf16_lo(u.y);
        const float a3 = bf16_hi(u.y);
        s = __fmaf_rn(a0, a0, s);
        s = __fmaf_rn(a1, a1, s);
        s = __fmaf_rn(a2, a2, s);
        s = __fmaf_rn(a3, a3, s);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
    }
    if (lane == 0) {
      red[k * 4 + (t >> 5)] = s;
    }
  }
  named_sync(kBarFold, 512);
  // Loaded here, not once per CTA, so 4 registers are not held across the batch loop.
  const uint4 gw = __ldg(reinterpret_cast<const uint4*>(p.xw) + gt);
  const unsigned g4[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
  for (int k = 0; k < kGB; ++k) {
    const int i = ib + k * G;
    const int q = kLarge ? qe[k] >> 8 : i < E ? route_pos(p, S)[i] : -1;
    if (q < 0) {
      continue;
    }
    const float* w = red + k * 4;
    // Torch divides by float(N); scaling by 2^-12 rounds to the same value for every input.
    const float ms = __fmul_rn(__fadd_rn(__fadd_rn(w[0], w[2]), __fadd_rn(w[1], w[3])), 1.0f / kH);
    const float rs = rsqrtf(__fadd_rn(ms, p.xeps));
    const uint4 x = gx_load(p, i, gt);
    const unsigned w4[4] = {x.x, x.y, x.z, x.w};
    unsigned o4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float lo = __fmul_rn(bf16_lo(g4[j]), __fmul_rn(rs, bf16_lo(w4[j])));
      const float hi = __fmul_rn(bf16_hi(g4[j]), __fmul_rn(rs, bf16_hi(w4[j])));
      o4[j] = bf16_pair(lo, hi);
    }
    v[k] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
    dst[k] = kLarge ? gx_dst_e(p, S, qe[k] & 255, q, gt) : gx_dst(p, S, i, q, gt);
  }
}

// kFoldNorm: x is the un-normalized hidden state and the gather applies the pre-expert
// RMSNorm (Params::xw, xeps) to it; the plain kernel reads x as the expert input. kRoutes is
// the route capacity of one launch, kEmax or kEmaxLarge.
template <bool kFoldNorm, int kRoutes>
__global__ void __launch_bounds__(kNTM, 1) moe_main_kernel(const Params p) {
  using Smem = SmemMain<kRoutes>;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int G = gridDim.x;
  const int cta = blockIdx.x;
  const int E = p.M * kTopK;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int gen = *reinterpret_cast<volatile int*>(p.ctr + 3);
  const uint64_t pol = policy_evict_first();
  short* const pos = route_pos(p, S);
  signed char* const eid = route_eid(p, S);

  // Every thread issues its topk_ids loads before any store (E / 4 <= 1024 int4 over 576
  // threads at kEmax): one memory round trip instead of one per 128 entries in a single
  // routing warp, which measured 12 us of prologue at 128 tokens and 18 us at 256. Larger
  // capacities repeat the round with 8 int4 loads in flight per thread, 2 rounds at kEmaxLarge.
  constexpr int kLd = kRoutes == kEmax ? (kEmax / 4 + kNTM - 1) / kNTM : 8;
  constexpr int kRounds = (kRoutes / 4 + kLd * kNTM - 1) / (kLd * kNTM);
  constexpr int kPosBatch = kRoutes == kEmax ? 1 : 16;
#pragma unroll 1
  for (int round = 0; round < kRounds; ++round) {
    const int r0 = round * kLd * kNTM;
    int4 v[kLd];
#pragma unroll
    for (int k = 0; k < kLd; ++k) {
      const int i4 = r0 + tid + k * kNTM;
      v[k] = i4 < (E >> 2) ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(-1, -1, -1, -1);
    }
#pragma unroll
    for (int k = 0; k < kLd; ++k) {
      const int i4 = r0 + tid + k * kNTM;
      if (i4 < (E >> 2)) {
        const int ev[4] = {v[k].x - p.lo, v[k].y - p.lo, v[k].z - p.lo, v[k].w - p.lo};
        char4 c;
        c.x = static_cast<signed char>(ev[0] >= 0 && ev[0] < p.nloc ? ev[0] : -1);
        c.y = static_cast<signed char>(ev[1] >= 0 && ev[1] < p.nloc ? ev[1] : -1);
        c.z = static_cast<signed char>(ev[2] >= 0 && ev[2] < p.nloc ? ev[2] : -1);
        c.w = static_cast<signed char>(ev[3] >= 0 && ev[3] < p.nloc ? ev[3] : -1);
        *reinterpret_cast<char4*>(eid + 4 * i4) = c;
      }
    }
  }
  __syncthreads();
  position_count<kNWarpsM, kPosBatch>(eid, S.wc, E);
  __syncthreads();

  if (warp == kNWarpsM - 1) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < kNWarpsM; ++w) {
      c += S.wc[w][lane];
    }
    S.cnt[lane] = c;

    const int tot = lane < p.nloc ? S.cnt[lane] : 0;
    const int off = warp_scan(tot, lane) - tot;
    S.off[lane] = off;
    // Each warp's first pair row per expert, the base position_fill counts from.
    int run = off;
#pragma unroll
    for (int w = 0; w < kNWarpsM; ++w) {
      const int cw = S.wc[w][lane];
      S.wc[w][lane] = run;
      run += cw;
    }

    const int nj = (tot + 63) >> 6;
    const int jincl = warp_scan(nj, lane);
    const int j0 = jincl - nj;
    S.job0[lane] = j0;
    int xo_sum = 0;
    for (int k = 0; k < nj; ++k) {
      xo_sum += (min(64, tot - 64 * k) + 7) >> 3;
    }
    const int xo_incl = warp_scan(xo_sum, lane);
    int xo = xo_incl - xo_sum;
    for (int k = 0; k < nj; ++k) {
      const int j = j0 + k;
      const int n = min(64, tot - 64 * k);
      const int ntt = (n + 7) >> 3;
      S.job_e[j] = lane;
      S.job_q[j] = off + 64 * k;
      S.job_n[j] = n;
      S.job_ntt[j] = ntt;
      S.job_xo[j] = xo;
      xo += ntt;
    }
    // S.ord sorts the jobs by n-tile count, largest first, in one pass: an expert's jobs
    // are full (8 n-tiles) except possibly its last, so a job's rank is the 8-tile jobs
    // of lower experts, or all 8-tile jobs plus the partial jobs that are larger or come
    // from a lower expert with the same count. A counting sort takes eight dependent
    // rounds (measured at 2.5 us of routing at 128 tokens).
    const int tl = nj > 0 ? (min(64, tot - 64 * (nj - 1)) + 7) >> 3 : 0;
    const int n8 = tl == 8 ? nj : nj - (nj > 0 ? 1 : 0);
    const int n8_incl = warp_scan(n8, lane);
    const int all8 = __shfl_sync(0xffffffffu, n8_incl, 31);
    for (int k = 0; k < n8; ++k) {
      S.ord[n8_incl - n8 + k] = j0 + k;
    }
    int above = 0;
    unsigned same = 0;
#pragma unroll
    for (int t = 7; t >= 1; --t) {
      const unsigned b = __ballot_sync(0xffffffffu, tl == t);
      above += t > tl ? __popc(b) : 0;
      same = t == tl ? b : same;
    }
    if (tl > 0 && tl < 8) {
      S.ord[all8 + above + __popc(same & ((1u << lane) - 1u))] = j0 + nj - 1;
    }

    int mx = tot > 0 ? (min(64, tot) + 7) >> 3 : 0;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    }
    if (lane == 31) {
      S.njobs = jincl;
      const int xsz = mx <= 2 ? 8192 : mx <= 4 ? 16384 : 32768;
      S.xsz = xsz;
      S.nsw = (kRingBytes - kNSX * xsz) / kUnitBytes;
      S.xoff = S.nsw * kUnitBytes;
    }
  } else if (warp == kNWarpsM - 2) {
    if (lane == 0) {
      constexpr unsigned kRel = kNC * 32;
#pragma unroll
      for (int s = 0; s < kNSWMax; ++s) {
        mbar_init(&S.wfull[s], 1);
        mbar_init(&S.wempty[s], kRel);
      }
#pragma unroll
      for (int s = 0; s < kNSX; ++s) {
        mbar_init(&S.xfull[s], 1);
        mbar_init(&S.xempty[s], kRel);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  } else {
    const int ctid = cta * (kNC * 32) + tid;
    const int cstride = G * (kNC * 32);
    // Nothing reads p.ss since the final pass forms the sums of squares itself. Removing this
    // loop and the buffer makes ptxas keep gen in local memory (4 bytes of spills at the
    // 96-register cap), so the loop stays until a GPU run shows that costs nothing.
    float* ss_next = p.ss + ((gen + 1) & 1) * kEmax;
    for (int i = ctid; i < kEmax; i += cstride) {
      ss_next[i] = 0.f;
    }
    if (ctid == 0) {
      p.ctr[4 + ((gen + 1) & 1)] = 0;
    }
    if (tid < Smem::kBqMax) {
      S.bq[tid] = kBqEmpty;
    }
  }
  __syncthreads();
  position_fill<kNWarpsM, kPosBatch>(eid, pos, S.wc, E);

  if (tid == 0) {
    const int units = S.njobs * (kUAM / 16);
    int n = 0;
    while (own_unit(n, cta, G) < units) {
      ++n;
    }
    S.own_n = n;
  }
  // The weights producer needs only own_n and S.ord, so it starts streaming here while the
  // other warps gather x; they sync on their own named barrier.
  __syncthreads();
  if (warp == kNC) {
    if (lane == 0) {
      wproducer(p, S, cta, G, pol);
    }
  } else {
    const int gt = warp < kNC ? tid : tid - 32;
    constexpr int kNG = kNTM - 32;
    // Phase A's x: every token row of every job into the per-stage wgmma layout, this CTA
    // taking entries cta, cta + G, ...; one release per row.
    // Each thread issues the 16-byte loads of kGB entries before any of their stores. Row by
    // row, a row's loads would wait behind the previous row's stores (they may alias), one
    // HBM round trip per row. Thread gt < 512 moves 8 bf16 of a row, pairs 4 gt .. 4 gt + 3.
    // Pair q holds K = 2 q, 2 q + 1; its stage is q / 128 and its slab position follows the
    // fat layout's k order (epilogue_a has the same mapping).
    constexpr int kGB = 8;
    int fold_par = 0;
    for (int ib = cta; ib < E; ib += kGB * G) {
      uint4 v[kGB];
      unsigned char* dst[kGB];
      int qe[kGB];
      if constexpr (!kFoldNorm && kRoutes != kEmax) {
        gx_tables(p, S, ib, G, E, qe);
      }
#pragma unroll
      for (int k = 0; k < kGB; ++k) {
        const int i = ib + k * G;
        dst[k] = nullptr;
        if constexpr (kRoutes == kEmax) {
          const int q = i < E ? pos[i] : -1;
          if (!kFoldNorm && q >= 0 && gt < 512) {
            dst[k] = gx_dst(p, S, i, q, gt);
            v[k] = gx_load(p, i, gt);
          }
        } else if (!kFoldNorm && qe[k] >= 0 && gt < 512) {
          dst[k] = gx_dst_e(p, S, qe[k] & 255, qe[k] >> 8, gt);
          v[k] = gx_load(p, i, gt);
        }
      }
      if constexpr (kFoldNorm) {
        if (gt < 512) {
          float* red = reinterpret_cast<float*>(smem_raw + kFoldRedOffset<kRoutes>) + fold_par * 32;
          fold_norm<kGB>(p, S, red, v, dst, ib, G, E, gt, lane);
        }
        fold_par ^= 1;
      }
#pragma unroll
      for (int k = 0; k < kGB; ++k) {
        if (dst[k] != nullptr) {
          const unsigned w4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const int kk = ((4 * gt + h) & 127) * 2;
            const int step = 4 * (kk >> 6) + ((kk >> 2) & 3);
            const int chunk8 = 2 * step + ((kk & 3) >> 1);
            const int elem = 2 * ((kk >> 4) & 3);
            *reinterpret_cast<unsigned*>(dst[k] + chunk8 * 128 + elem * 2) = w4[h];
          }
        }
      }
    }
    fence_proxy_async_global();
    __threadfence();

    named_sync(kBarGather, kNG);
    // A release after the barrier: a fence before bar.sync followed by a relaxed atomic is a
    // release pattern only for the atomic thread's own earlier writes (PTX ISA 8.8), not for
    // the rows other threads stored; red.release after bar.sync covers them by cumulativity.
    for (int i = cta + gt * G; i < E; i += kNG * G) {
      if (pos[i] >= 0) {
        const int e = eid[i];
        red_release_add(p.xready + S.job0[e] + ((pos[i] - S.off[e]) >> 6), 1);
      }
    }

    if (warp < kNC) {
      consumers(p, S, cta, G);
    } else if (lane == 0) {
      xproducer(p, S, cta, G);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int* bc = p.ctr + 4 + (gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == G - 1) {
      atomicAdd(p.ctr + 3, 1);
    }
    if (ld_acquire(bc) < G) {
      const long long t0 = clock64();
      while (ld_acquire(bc) < G) {
        __nanosleep(64);
        if (spin_failed(t0, p.ctr, 4)) {
          break;
        }
      }
    }
  }
  __syncthreads();
  for (int i = cta * kNTM + tid; i < Smem::kJmax * 16; i += G * kNTM) {
    p.done_as[i] = 0;
  }
  for (int i = cta * kNTM + tid; i < Smem::kJmax; i += G * kNTM) {
    p.xready[i] = 0;
  }
  if (cta == 0 && tid == 0) {
    p.ctr[10] = 0;
  }
  if (warp < kNC) {
    // The rings are idle here: every bulk copy was waited on by a consumer before the
    // __syncthreads ahead of the grid barrier.
    float* const red = reinterpret_cast<float*>(S.rings);
    if constexpr (kRoutes == kEmax) {
      final_pass_ss<kNC * 32>(p, pos, red, kBarFin, cta, G);
    } else {
      final_pass_bf16<kNC * 32>(p, pos, red, kBarFin, cta, G);
    }
  }
}

}  // namespace sglang::nvfp4_w4a16_moe
