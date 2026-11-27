
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/gemm/wgmma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {
namespace device::muse_experts {
inline constexpr int kHidden = 4096;
inline constexpr int kLocalExperts = 32;
inline constexpr int kTopK = 8;
inline constexpr int kRowTiles = kHidden / 16;
inline constexpr int kUnits = kHidden / 64;
inline constexpr int kStages = kUnits / 2;
inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kCtasPerSlot = kRowTiles / kWarps;
inline constexpr int kTileStageBytes = 1152;
inline constexpr int kXStride = 128 + 8;
inline constexpr int kTokensPerTile = 8;
inline constexpr int kChunkTiles = 4;
inline constexpr float kDecodeScale = 1048576.0f;
__host__ __device__ constexpr int64_t scratch_words(int64_t num_tokens) {
  return kLocalExperts + kLocalExperts * num_tokens + kLocalExperts + 1 + kLocalExperts + 1;
}

inline constexpr int kLoadRing = 0;
inline constexpr int kLoadRingUnrolled = 1;
inline constexpr int kLoadRegisters = 2;

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}
SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
SGL_DEVICE void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
SGL_DEVICE void pdl_wait() {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
SGL_DEVICE void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
SGL_DEVICE int ld_acquire(const int32_t* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}
SGL_DEVICE uint4 ldg_stream16(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
SGL_DEVICE uint4 ldg_cached16(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__host__ __device__ constexpr int gcd_c(int a, int b) {
  return b ? gcd_c(b, a % b) : a;
}
template <int V>
using Const = std::integral_constant<int, V>;
template <int N, typename F>
SGL_DEVICE void unroll_c(F& f) {
  if constexpr (N > 0) {
    unroll_c<N - 1>(f);
    f(Const<N - 1>{});
  }
}

SGL_DEVICE uint32_t bf16_lo2(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}\n" : "=r"(r) : "r"(s));
  return r;
}
SGL_DEVICE uint32_t bf16_hi2(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}\n" : "=r"(r) : "r"(s));
  return r;
}
SGL_DEVICE void decode_codes(uint32_t q, uint32_t sl, uint32_t sh, uint32_t (&a)[4]) {
  a[0] = bf16x2_mul(q & 0x81C081C0u, sl);
  a[1] = bf16x2_mul((q << 6) & 0x81C081C0u, sh);
  a[2] = bf16x2_mul(__funnelshift_l(q, q, 28) & 0x81C081C0u, sl);
  a[3] = bf16x2_mul(((q << 2) & 0x80C080C0u) | ((q >> 6) & 0x01000100u), sh);
}
SGL_DEVICE void decode_k16(uint32_t q, uint32_t sw, int odd, uint32_t (&a)[4]) {
  const uint32_t t = odd ? __byte_perm(sw, 0u, 0x4341u) : (sw & 0x00FF00FFu);
  const uint32_t S = (t << 4) + 0x70007000u;
  decode_codes(q, bf16_lo2(S), bf16_hi2(S), a);
}
SGL_DEVICE void decode_k16p(uint32_t q, uint32_t sw, int odd, uint32_t (&a)[4]) {
  const uint32_t t = __byte_perm(sw, 0u, odd ? 0x4341u : 0x4240u);
  const uint32_t S = (t << 4) + 0x70007000u;
  decode_codes(q, bf16_lo2(S), bf16_hi2(S), a);
}

SGL_DEVICE bf16_t scale_round(float acc, float gsc) {
  return __float2bfloat16(__bfloat162float(__float2bfloat16(acc)) * gsc);
}

__host__ __device__ constexpr int gemm_smem_bytes(int role, int ring, int chunk_tiles, int load) {
  const int act = ring * chunk_tiles * kTokensPerTile * kXStride * 2;
  return load == kLoadRegisters ? act : kWarps * ring * (role == 1 ? 2 : 1) * kTileStageBytes + act;
}

__global__ void __launch_bounds__(256) route_kernel(
    const int32_t* __restrict__ ids,
    int32_t num_tokens,
    int32_t local_start,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ lists,
    int32_t* __restrict__ slot_expert,
    int32_t* __restrict__ n_touched,
    int32_t* __restrict__ slot_done,
    int32_t* __restrict__ x_ready) {
  pdl_trigger();
  __shared__ int cnt[kLocalExperts];
  const int tid = threadIdx.x;
  if (tid < kLocalExperts) {
    cnt[tid] = 0;
    slot_done[tid] = 0;
  }
  if (tid == 0) *x_ready = 0;
  __syncthreads();
  const int P = num_tokens * kTopK;
  for (int p = tid; p < P; p += blockDim.x) {
    const int e = ids[p] - local_start;
    if (e >= 0 && e < kLocalExperts) {
      const int pos = atomicAdd(&cnt[e], 1);
      lists[(size_t)e * num_tokens + pos] = p;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid];
    counts[tid] = c;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      if (cj > c || (cj == c && j < tid)) ++rank;
    }
    const unsigned touched = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) slot_expert[rank] = tid;
    if (tid == 0) *n_touched = __popc(touched);
  }
  pdl_wait();
}

template <int kRole, int kRing, int kChunk, bool kReplicas, int kLoad, bool kSkipHot>
SGL_DEVICE void gemm_body(
    const bf16_t* __restrict__ act,
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sq,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ slot_expert,
    const int32_t* __restrict__ n_touched,
    int32_t* __restrict__ slot_done,
    int M,
    bf16_t* __restrict__ out,
    const float* __restrict__ nw,
    float* __restrict__ ss,
    const int hot_min,
    const int32_t* __restrict__ x_ready,
    const int bid,
    const bool lead) {
  constexpr int T = (kRole == 1) ? 2 : 1;
  constexpr int NR_TOTAL = (kRole == 1) ? 2 * kRowTiles : kRowTiles;
  constexpr int TNMAX = kChunk * kTokensPerTile;
  constexpr int WS = T * kTileStageBytes;
  constexpr int D2R = kRing;
  constexpr bool RG = kLoad == kLoadRegisters;
  static_assert(kRole == 2 || !RG, "register-direct weights: gemm2 only");
  extern __shared__ __align__(16) uint8_t smem[];

  if constexpr (kRole == 1 && kSkipHot) {
    pdl_trigger();
    if (threadIdx.x == 0) {
      while (ld_acquire(x_ready) == 0)
        __nanosleep(128);
    }
    __syncthreads();
  } else if constexpr (kRole == 1) {
    pdl_wait();
    pdl_trigger();
  }
  constexpr bool CG = kRole == 2;
  constexpr bool L2_ROUTE = CG || kSkipHot;
  auto leave = [&]() {
    if (L2_ROUTE && lead) pdl_wait();
  };
  auto ldr = [&](const int32_t* p) { return L2_ROUTE ? __ldcg(p) : *p; };
  const int ntch = ldr(n_touched);
  const int cta_grp = bid / kCtasPerSlot;
  const int Rc = bid - cta_grp * kCtasPerSlot;
  int slot = cta_grp;
  int rep = 0, nrep = 1;
  if constexpr (kReplicas) {
    if (cta_grp < 4) {
      slot = 0;
      rep = cta_grp;
      nrep = 4;
    } else if (cta_grp < 10) {
      slot = 1 + (cta_grp - 4) / 2;
      rep = (cta_grp - 4) & 1;
      nrep = 2;
    } else {
      slot = cta_grp - 6;
    }
  }
  if constexpr (kSkipHot) {
    int nh = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      nh += s < ntch && ldr(counts + ldr(slot_expert + s)) > hot_min;
    slot += nh;
  }
  if (slot >= ntch) {
    leave();
    return;
  }
  const int e = ldr(slot_expert + slot);
  const int m = ldr(counts + e);
  const int c0_begin = rep * TNMAX, c0_end = m;
  const int32_t* list = lists + (size_t)e * M;
  auto ld_list = [&](int i) { return L2_ROUTE ? __ldcg(list + i) : list[i]; };
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const float gsc = global_scale[e] * kDecodeScale;
  const int R = Rc * kWarps + warp;
  const uint4* wbase[T];
  const uint4* sbase[T];
#pragma unroll
  for (int tt = 0; tt < T; ++tt) {
    const size_t rowtile = (size_t)e * NR_TOTAL + R + (tt == 1 ? kRowTiles : 0);
    wbase[tt] = wq + rowtile * kUnits * 32 + lane;
    sbase[tt] = sq + rowtile * (kUnits / 2) * 8 + g;
  }
  const int xcc = tid & 15;
  const int xr0 = tid >> 4;

  for (int c0 = c0_begin; c0 < c0_end; c0 += nrep * TNMAX) {
    const int mc = min(TNMAX, m - c0);
    const int nt = (mc + 7) >> 3;
    __syncthreads();

    auto run = [&](auto ntv_c) {
      constexpr int NTV = decltype(ntv_c)::value;
      constexpr int XSTAGE_B = TNMAX * kXStride * 2;
      uint8_t* wring = smem + warp * (D2R * WS);
      uint8_t* xs = smem + (RG ? 0 : kWarps * D2R * WS);
      const bf16_t* xp[NTV];
      bool xok[NTV];
#pragma unroll
      for (int i = 0; i < NTV; ++i) {
        const int r = xr0 + 8 * i;
        xok[i] = r < mc;
        const int p = xok[i] ? ld_list(c0 + r) : 0;
        xp[i] = act + (size_t)(kRole == 1 ? p / kTopK : p) * kHidden + xcc * 8;
      }
      const uint4* wp[T];
      const uint4* sp[T];
#pragma unroll
      for (int tt = 0; tt < T; ++tt) {
        wp[tt] = wbase[tt];
        sp[tt] = sbase[tt];
      }
      float acc[T][NTV][4];
#pragma unroll
      for (int tt = 0; tt < T; ++tt)
#pragma unroll
        for (int n = 0; n < NTV; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            acc[tt][n][i] = 0.f;

      int issued = 0;
      auto issue_x = [&](int ws) {
        uint8_t* xd = xs + ws * XSTAGE_B + xcc * 16;
#pragma unroll
        for (int i = 0; i < NTV; ++i) {
          if (xok[i]) cp_async16(xd + (xr0 + 8 * i) * (kXStride * 2), xp[i]);
          xp[i] += 128;
        }
      };
      auto issue_w = [&](int ws) {
        if constexpr (RG) return;
        uint8_t* dst = wring + ws * WS;
#pragma unroll
        for (int tt = 0; tt < T; ++tt) {
          cp_async16(dst + tt * kTileStageBytes + lane * 16, wp[tt]);
          cp_async16(dst + tt * kTileStageBytes + 512 + lane * 16, wp[tt] + 32);
          if (t4 == 0) cp_async16(dst + tt * kTileStageBytes + 1024 + g * 16, sp[tt]);
          wp[tt] += 64;
          sp[tt] += 8;
        }
      };
      auto issue = [&](int ws) {
        if (issued < kStages) {
          issue_x(ws);
          issue_w(ws);
        }
        cp_async_commit();
        ++issued;
      };
      auto wait_slot = [&]() {
        if (tid == 0) {
          while (ld_acquire(slot_done + slot) < kCtasPerSlot * nrep)
            __nanosleep(256);
        }
        __syncthreads();
      };
      uint32_t roff[NTV];
#pragma unroll
      for (int n = 0; n < NTV; ++n)
        roff[n] = (uint32_t)(((8 * n + (lane & 7)) * kXStride + 8 * (lane >> 3)) * 2);
      const uint32_t xs_u32 = smem_u32(xs);

      if constexpr (RG) {
        constexpr int RD = 2;
        constexpr int RS = 2 * RD;
        uint4 rw[RS][T][2], rsc[RS][T];
        int wst = 0;
        const uint32_t zdep = (uint32_t)M >> 31;
        auto load_w = [&](auto slc) {
          constexpr int SL = decltype(slc)::value;
          if (wst < kStages) {
#pragma unroll
            for (int tt = 0; tt < T; ++tt) {
              rw[SL][tt][0] = ldg_stream16(wp[tt]);
              rw[SL][tt][1] = ldg_stream16(wp[tt] + 32);
              rsc[SL][tt] = ldg_cached16(sp[tt]);
              wp[tt] += 64;
              sp[tt] += 8;
            }
          }
          ++wst;
        };
        unroll_c<RD>(load_w);
        if (CG && c0 == c0_begin) wait_slot();
#pragma unroll
        for (int s = 0; s < D2R - 1; ++s)
          issue(s);
        int rd = 0, wr = D2R - 1;
        constexpr int U0 = RS / gcd_c(RS, D2R) * D2R;
        constexpr bool XC = U0 <= 8 && U0 * T * NTV <= 16;
        constexpr int U = XC ? U0 : RS;
        auto stage_rg = [&](auto ic) {
          constexpr int I = decltype(ic)::value;
          constexpr int SL = I % RS;
          cp_async_wait<D2R - 2>();
          __syncthreads();
          issue(XC ? (I + D2R - 1) % D2R : wr);
          const uint32_t xb = xs_u32 + (uint32_t)((XC ? I % D2R : rd) * XSTAGE_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t b[NTV][4];
#pragma unroll
            for (int n = 0; n < NTV; ++n)
              ldmatrix_x4(b[n], xb + roff[n] + 64u * j);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int kl = 2 * j + h;
#pragma unroll
              for (int tt = 0; tt < T; ++tt) {
                uint32_t a[4];
                decode_k16p(word_of(rw[SL][tt][kl >> 2], kl & 3), word_of(rsc[SL][tt], kl >> 1), kl & 1, a);
                if constexpr (SL % RD == 0) {
                  if (j == 0 && h == 0 && tt == 0) {
                    const uint32_t dep = rw[SL][0][0].x & zdep;
#pragma unroll
                    for (int t2 = 0; t2 < T; ++t2) {
                      wp[t2] += dep;
                      sp[t2] += dep;
                    }
                    auto next = [&](auto ic2) { load_w(Const<(SL + RD + decltype(ic2)::value) % RS>{}); };
                    unroll_c<RD>(next);
                  }
                }
#pragma unroll
                for (int n = 0; n < NTV; ++n)
                  mma_bf16(acc[tt][n], a[0], a[1], a[2], a[3], b[n][2 * h], b[n][2 * h + 1]);
              }
            }
          }
          if constexpr (!XC) {
            wr = rd;
            rd = (rd + 1 == D2R) ? 0 : rd + 1;
          }
        };
        constexpr int FULL = kStages / U * U;
#pragma unroll 1
        for (int s0 = 0; s0 < FULL; s0 += U)
          unroll_c<U>(stage_rg);
        unroll_c<kStages - FULL>(stage_rg);
      } else {
        if (CG && c0 == c0_begin) {
#pragma unroll
          for (int s = 0; s < D2R - 1; ++s) {
            issue_w(s);
            cp_async_commit();
          }
          wait_slot();
#pragma unroll
          for (int s = 0; s < D2R - 1; ++s)
            issue_x(s);
          cp_async_commit();
          cp_async_wait<0>();
          issued = D2R - 1;
        } else {
#pragma unroll
          for (int s = 0; s < D2R - 1; ++s)
            issue(s);
        }
        auto stage = [&](int rd, int wr) {
          cp_async_wait<D2R - 2>();
          __syncthreads();
          issue(wr);
          const uint8_t* src = wring + rd * WS;
          uint4 wv[T][2], sv[T];
#pragma unroll
          for (int tt = 0; tt < T; ++tt) {
            wv[tt][0] = *reinterpret_cast<const uint4*>(src + tt * kTileStageBytes + lane * 16);
            wv[tt][1] = *reinterpret_cast<const uint4*>(src + tt * kTileStageBytes + 512 + lane * 16);
            sv[tt] = *reinterpret_cast<const uint4*>(src + tt * kTileStageBytes + 1024 + g * 16);
          }
          const uint32_t xb = xs_u32 + (uint32_t)(rd * XSTAGE_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t b[NTV][4];
#pragma unroll
            for (int n = 0; n < NTV; ++n)
              ldmatrix_x4(b[n], xb + roff[n] + 64u * j);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int kl = 2 * j + h;
#pragma unroll
              for (int tt = 0; tt < T; ++tt) {
                uint32_t a[4];
                if constexpr (kLoad == kLoadRingUnrolled) {
                  decode_k16p(word_of(wv[tt][kl >> 2], kl & 3), word_of(sv[tt], kl >> 1), kl & 1, a);
                } else {
                  decode_k16(word_of(wv[tt][kl >> 2], kl & 3), word_of(sv[tt], kl >> 1), kl & 1, a);
                }
#pragma unroll
                for (int n = 0; n < NTV; ++n)
                  mma_bf16(acc[tt][n], a[0], a[1], a[2], a[3], b[n][2 * h], b[n][2 * h + 1]);
              }
            }
          }
        };
        if constexpr (kLoad == kLoadRingUnrolled) {
          static_assert(D2R >= 2 && D2R <= 8, "the unrolled ring holds 2-8 slots");
          auto stage_c = [&](auto rdc) {
            constexpr int RDS = decltype(rdc)::value;
            stage(RDS, (RDS + D2R - 1) % D2R);
          };
          constexpr int FULL = kStages / D2R * D2R;
#pragma unroll 1
          for (int s0 = 0; s0 < FULL; s0 += D2R)
            unroll_c<D2R>(stage_c);
          unroll_c<kStages - FULL>(stage_c);
        } else {
          int rd = 0, wr = D2R - 1;
#pragma unroll 1
          for (int s = 0; s < kStages; ++s) {
            stage(rd, wr);
            wr = rd;
            rd = (rd + 1 == D2R) ? 0 : rd + 1;
          }
        }
      }

#pragma unroll
      for (int n = 0; n < NTV; ++n) {
        if constexpr (kRole == 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = g + ((i >> 1) << 3);
            const int tok = 8 * n + 2 * t4 + (i & 1);
            if (tok < mc) {
              const float gt = __bfloat162float(scale_round(acc[0][n][i], gsc));
              const float up = __bfloat162float(scale_round(acc[T - 1][n][i], gsc));
              const float hval = gt / (1.f + __expf(-gt)) * up;
              out[(size_t)ld_list(c0 + tok) * kHidden + R * 16 + row] = __float2bfloat16(hval);
            }
          }
        } else {
          float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = g + ((i >> 1) << 3);
            const int tok = 8 * n + 2 * t4 + (i & 1);
            const int nn = R * 16 + row;
            const bf16_t yb = scale_round(acc[0][n][i], gsc);
            float z = __bfloat162float(yb) * nw[nn];
            if (tok < mc) {
              out[(size_t)ld_list(c0 + tok) * kHidden + nn] = yb;
            } else {
              z = 0.f;
            }
            if (i & 1)
              sq1 += z * z;
            else
              sq0 += z * z;
          }
#pragma unroll
          for (int off = 4; off < 32; off <<= 1) {
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
          }
          const int tk = 8 * n + 2 * t4;
          if (g == 0) {
            if (tk < mc) ss[(size_t)ld_list(c0 + tk) * kRowTiles + R] = sq0;
            if (tk + 1 < mc) ss[(size_t)ld_list(c0 + tk + 1) * kRowTiles + R] = sq1;
          }
        }
      }
    };
    if constexpr (kChunk == 1) {
      run(Const<1>{});
    } else if constexpr (kChunk == 2) {
      if (nt == 1)
        run(Const<1>{});
      else
        run(Const<2>{});
    } else {
      static_assert(kChunk == kChunkTiles, "chunks of 1, 2 or 4 tiles");
      switch (nt) {
        case 1:
          run(Const<1>{});
          break;
        case 2:
          run(Const<2>{});
          break;
        case 3:
          run(Const<3>{});
          break;
        default:
          run(Const<kChunkTiles>{});
          break;
      }
    }
  }
  if constexpr (kRole == 1) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(slot_done + slot, 1);
    }
  }
  leave();
}

struct GemmArgs {
  const bf16_t* act;
  const uint4* wq;
  const uint4* sq;
  const float* global_scale;
  const int32_t* counts;
  const int32_t* lists;
  const int32_t* slot_expert;
  const int32_t* n_touched;
  int32_t* slot_done;
  int32_t num_tokens;
  bf16_t* out;
  const float* norm_weight;
  float* ss;
  int32_t hot_min;
  const int32_t* x_ready;
};

template <int kRole, int kRing, int kChunk, bool kReplicas, int kLoad, bool kSkipHot>
__global__ void __launch_bounds__(kThreads, 4) expert_gemm_kernel(const __grid_constant__ GemmArgs a) {
  gemm_body<kRole, kRing, kChunk, kReplicas, kLoad, kSkipHot>(
      a.act,
      a.wq,
      a.sq,
      a.global_scale,
      a.counts,
      a.lists,
      a.slot_expert,
      a.n_touched,
      a.slot_done,
      a.num_tokens,
      a.out,
      a.norm_weight,
      a.ss,
      a.hot_min,
      a.x_ready,
      static_cast<int>(blockIdx.x),
      blockIdx.x == 0);
}

template <int kRing, int kChunk, int kLoad>
__global__ void __launch_bounds__(kThreads, 4) expert_gemm2_persistent_kernel(const __grid_constant__ GemmArgs a) {
  const int nt = __ldcg(a.n_touched);
  const int n_items = min(kLocalExperts, a.num_tokens * kTopK) * kCtasPerSlot;
  for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
    if (it / kCtasPerSlot >= nt) break;
    gemm_body<2, kRing, kChunk, false, kLoad, false>(
        a.act,
        a.wq,
        a.sq,
        a.global_scale,
        a.counts,
        a.lists,
        a.slot_expert,
        a.n_touched,
        a.slot_done,
        a.num_tokens,
        a.out,
        a.norm_weight,
        a.ss,
        0,
        nullptr,
        it,
        it == 0);
  }
  if (blockIdx.x == 0) pdl_wait();
}

inline constexpr int kHotSlots = 4;
inline constexpr int kHotTiles = 16;
inline constexpr int kHotCtas1 = kRowTiles / 4;
inline constexpr int kHotCtas2 = kRowTiles / 8;
inline constexpr int kHotThreads = 256;
__host__ __device__ constexpr int hot_budget() {
  return 114688;
}
__host__ __device__ constexpr int hot_ntv(int nt) {
  return nt <= 4 ? nt : (nt <= 6 ? 6 : (nt <= 8 ? 8 : (nt <= 12 ? 12 : 16)));
}
__host__ __device__ constexpr int hot_slot_bytes(int ntv) {
  return ntv * 1024 + 4 * 2 * 576;
}
__host__ __device__ constexpr int hot_ring(int ntv) {
  return ((hot_budget() - 1024) / hot_slot_bytes(ntv)) >= 8 ? 8 : ((hot_budget() - 1024) / hot_slot_bytes(ntv)) & ~1;
}
__host__ __device__ constexpr int hot_bytes(int ntv) {
  return 1024 + hot_ring(ntv) * hot_slot_bytes(ntv);
}
__host__ __device__ constexpr int hot_smem_bytes() {
  int b = 0;
  for (int v = 1; v <= kHotTiles; ++v)
    b = hot_bytes(hot_ntv(v)) > b ? hot_bytes(hot_ntv(v)) : b;
  return b;
}

SGL_DEVICE void cp_async16_u32(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE void cp_async8_u32(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE uint64_t wg_desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(1) << 16) |
         (static_cast<uint64_t>(1024 >> 4) << 32) | (static_cast<uint64_t>(1) << 62);
}
SGL_DEVICE void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
template <int R>
SGL_DEVICE void wg_fence_regs(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}

struct HotArgs {
  const bf16_t* x;
  const uint4* w13;
  const uint8_t* s13;
  const float* g13;
  const uint4* w2;
  const uint8_t* s2;
  const float* g2;
  const int32_t* counts;
  const int32_t* lists;
  const int32_t* slot_expert;
  const int32_t* n_touched;
  int32_t* slot_done;
  int32_t* x_ready;
  int32_t num_tokens;
  bf16_t* inter;
  bf16_t* y;
  const float* norm_weight;
  float* ss;
  int32_t hot_min;
};

template <int kRole>
SGL_DEVICE void hot_unit(
    const bf16_t* __restrict__ act,
    const uint4* __restrict__ wq,
    const uint8_t* __restrict__ sqb,
    const float* __restrict__ global_scale,
    const HotArgs& a,
    bf16_t* __restrict__ out,
    const int slot,
    const int Rc) {
  constexpr int FG = 2;
  constexpr int NWG = 2, NT = kHotTiles, NTH = kHotThreads;
  constexpr int NR_TOTAL = kRole == 1 ? 2 * kRowTiles : kRowTiles;
  constexpr int TNMAX = NT * 8;
  constexpr bool CG = kRole == 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ int s_list[TNMAX];
  uint8_t* const smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int wg = warp >> 2, wq4 = warp & 3;
  if (slot >= __ldcg(a.n_touched)) return;
  const int e = __ldcg(a.slot_expert + slot);
  const int m = __ldcg(a.counts + e);
  if (m <= a.hot_min) return;
  const int32_t* const list = a.lists + (size_t)e * a.num_tokens;
  const float gsc = global_scale[e] * kDecodeScale;
  const int rt = kRole == 1 ? Rc * 4 + wq4 + (wg ? kRowTiles : 0) : Rc * 8 + wg * 4 + wq4;
  const size_t rowtile = (size_t)e * NR_TOTAL + rt;
  const uint4* const wb = wq + rowtile * (kUnits * 32) + lane;
  const uint8_t* const sb = sqb + rowtile * (kUnits / 2 * 128) + g * 16;
  const int xc = tid & 7, xr0 = tid >> 3;
  const uint32_t xd0 = (uint32_t)(xr0 * 128 + ((xc ^ (xr0 & 7)) << 4));
  const uint32_t sm_u = smem_u32(smem);
  bool first = true;
  for (int c0 = 0; c0 < m; c0 += TNMAX) {
    const int mc = min(TNMAX, m - c0);
    __syncthreads();
    for (int i = tid; i < mc; i += NTH)
      s_list[i] = __ldcg(list + c0 + i);
    __syncthreads();
    const int nt = (mc + 7) >> 3;

    auto run = [&](auto ntv_c) __attribute__((always_inline)) {
      constexpr int NTV = decltype(ntv_c)::value;
      constexpr int N = NTV * 8;
      constexpr int DW = hot_ring(NTV);
      constexpr int L = DW - FG;
      constexpr int XSL = NTV * 1024;
      constexpr int WSL = 576;
      constexpr int RS = 16 * NWG;
      constexpr int NR = (N + RS - 1) / RS;
      static_assert(DW >= 4 && DW % 2 == 0 && L >= FG && hot_bytes(NTV) <= hot_budget(), "hot ring geometry");
      const uint32_t xs_u = sm_u;
      const uint8_t* const wring = smem + DW * XSL + warp * (DW * WSL);
      const uint32_t wr_u = sm_u + (uint32_t)(DW * XSL + warp * (DW * WSL));
      uint32_t xo[NR];
      bool xok[NR];
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        const int r = xr0 + RS * i;
        xok[i] = r < mc;
        const int p = xok[i] ? s_list[r] : 0;
        xo[i] = (uint32_t)(kRole == 1 ? p / kTopK : p) * kHidden + xc * 8;
      }
      const uint4* wp = wb;
      const uint8_t* sp = sb;
      const bf16_t* ap = act;
      auto issue_w = [&](auto jc) __attribute__((always_inline)) {
        constexpr int J = decltype(jc)::value;
        constexpr uint32_t D = (uint32_t)((J % DW) * WSL);
        cp_async16_u32(wr_u + D + (uint32_t)(lane * 16), wp + J * 32);
        if (t4 == 0) cp_async8_u32(wr_u + D + (uint32_t)(512 + g * 8), sp + (J >> 1) * 128 + (J & 1) * 8);
      };
      auto issue_x = [&](auto jc) __attribute__((always_inline)) {
        constexpr int J = decltype(jc)::value;
        const uint32_t d = xs_u + (uint32_t)((J % DW) * XSL) + xd0;
#pragma unroll
        for (int i = 0; i < NR; ++i)
          if (xok[i]) cp_async16_u32(d + (uint32_t)(i * RS * 128), ap + (xo[i] + (uint32_t)(J * 64)));
      };
      float acc[N / 2];
#pragma unroll
      for (int i = 0; i < N / 2; ++i)
        acc[i] = 0.f;
      if (CG && first) {
        auto pw = [&](auto jc) __attribute__((always_inline)) { issue_w(jc); };
        unroll_c<L>(pw);
        cp_async_commit();
        if (tid == 0) {
          while (ld_acquire(a.slot_done + slot) < kHotCtas1)
            __nanosleep(256);
        }
        __syncthreads();
        auto px = [&](auto jc) __attribute__((always_inline)) { issue_x(jc); };
        unroll_c<L>(px);
        cp_async_commit();
        cp_async_wait<0>();
      } else {
        auto pwx = [&](auto jc) __attribute__((always_inline)) {
          issue_w(jc);
          issue_x(jc);
          cp_async_commit();
        };
        unroll_c<L>(pwx);
      }
      uint32_t ab0[4], ab1[4];
      auto step = [&](auto ic, const int t) __attribute__((always_inline)) {
        constexpr int I = decltype(ic)::value;
        if constexpr (I % 2 == 0) {
          cp_async_wait<L - FG>();
          fence_async_smem();
          __syncthreads();
          auto refill = [&](auto fc) __attribute__((always_inline)) {
            constexpr int F = decltype(fc)::value;
            if (t + F + L < kUnits) {
              issue_w(Const<I + F + L>{});
              issue_x(Const<I + F + L>{});
            }
            cp_async_commit();
          };
          unroll_c<FG>(refill);
        }
        const uint8_t* const wsrc = wring + I * WSL;
        const uint4 q = *reinterpret_cast<const uint4*>(wsrc + lane * 16);
        const uint2 sc = *reinterpret_cast<const uint2*>(wsrc + 512 + g * 8);
        const uint64_t d0 = wg_desc_sw128(xs_u + (uint32_t)(I * XSL));
        auto kstep = [&](auto kc, uint32_t (&ab)[4]) __attribute__((always_inline)) {
          constexpr int k = decltype(kc)::value;
          decode_k16p(word_of(q, k), k < 2 ? sc.x : sc.y, k & 1, ab);
          wgmma::fence();
          wgmma::mma_bf16_rs<N>(acc, ab, d0 + (uint64_t)(2 * k), 1);
          wgmma::commit();
          if constexpr (k == 3) {
            wgmma::wait<0>();
          } else {
            wgmma::wait<1>();
          }
        };
        kstep(Const<0>{}, ab0);
        kstep(Const<1>{}, ab1);
        kstep(Const<2>{}, ab0);
        kstep(Const<3>{}, ab1);
      };
      constexpr int FULL = kUnits / DW * DW;
      static_assert(FULL % 2 == 0 && (kUnits - FULL) % 2 == 0, "hot ring: even step groups");
#pragma unroll 1
      for (int t0 = 0; t0 < FULL; t0 += DW) {
        auto st_c = [&](auto ic) __attribute__((always_inline)) { step(ic, t0 + decltype(ic)::value); };
        unroll_c<DW>(st_c);
        wp += DW * 32;
        sp += DW / 2 * 128;
        ap += DW * 64;
      }
      {
        auto st_r = [&](auto ic) __attribute__((always_inline)) { step(ic, FULL + decltype(ic)::value); };
        unroll_c<kUnits - FULL>(st_r);
      }
      wgmma::wait<0>();
      wg_fence_regs(acc);
      if constexpr (kRole == 1) {
        const int fbase = (Rc * 4 + wq4) * 16;
        cp_async_wait<0>();
        __syncthreads();
        float* const xb = reinterpret_cast<float*>(smem);
        const int t128 = tid & 127;
        if (wg == 1) {
#pragma unroll
          for (int i = 0; i < N / 2; ++i)
            xb[i * 128 + t128] = acc[i];
        }
        __syncthreads();
        if (wg == 0) {
#pragma unroll
          for (int n = 0; n < NTV; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int row = g + ((i >> 1) << 3);
              const int tok = 8 * n + 2 * t4 + (i & 1);
              if (tok < mc) {
                const float gt = __bfloat162float(scale_round(acc[4 * n + i], gsc));
                const float up = __bfloat162float(scale_round(xb[(4 * n + i) * 128 + t128], gsc));
                const float hval = gt / (1.f + __expf(-gt)) * up;
                out[(size_t)s_list[tok] * kHidden + fbase + row] = __float2bfloat16(hval);
              }
            }
        }
      } else {
        const float nw0 = a.norm_weight[rt * 16 + g], nw1 = a.norm_weight[rt * 16 + g + 8];
#pragma unroll
        for (int n = 0; n < NTV; ++n) {
          float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = g + ((i >> 1) << 3);
            const int tok = 8 * n + 2 * t4 + (i & 1);
            const bf16_t yb = scale_round(acc[4 * n + i], gsc);
            float z = __bfloat162float(yb) * ((i >> 1) ? nw1 : nw0);
            if (tok < mc) {
              out[(size_t)s_list[tok] * kHidden + rt * 16 + row] = yb;
            } else {
              z = 0.f;
            }
            if (i & 1)
              sq1 += z * z;
            else
              sq0 += z * z;
          }
#pragma unroll
          for (int off = 4; off < 32; off <<= 1) {
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
          }
          const int tk = 8 * n + 2 * t4;
          if (g == 0) {
            if (tk < mc) a.ss[(size_t)s_list[tk] * kRowTiles + rt] = sq0;
            if (tk + 1 < mc) a.ss[(size_t)s_list[tk + 1] * kRowTiles + rt] = sq1;
          }
        }
      }
    };
    if (nt == 1) {
      run(Const<1>{});
    } else if (nt == 2) {
      run(Const<2>{});
    } else if (nt == 3) {
      run(Const<3>{});
    } else if (nt == 4) {
      run(Const<4>{});
    } else if (nt <= 6) {
      run(Const<6>{});
    } else if (nt <= 8) {
      run(Const<8>{});
    } else if (nt <= 12) {
      run(Const<12>{});
    } else {
      run(Const<16>{});
    }
    first = false;
  }
  if constexpr (kRole == 1) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(a.slot_done + slot, 1);
    }
  }
}

template <int kRange>
__global__ void __launch_bounds__(kHotThreads, 2) hot_experts_kernel(const __grid_constant__ HotArgs a) {
  pdl_wait();
  pdl_trigger();
  const int b = blockIdx.x;
  if (b == 0 && threadIdx.x == 0) {
    __threadfence();
    asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(a.x_ready), "r"(1) : "memory");
  }
  hot_unit<1>(a.x, a.w13, a.s13, a.g13, a, a.inter, b / kHotCtas1, b % kHotCtas1);
  if (b < kHotSlots * kHotCtas2) {
    __syncthreads();
    hot_unit<2>(a.inter, a.w2, a.s2, a.g2, a, a.y, b / kHotCtas2, b % kHotCtas2);
  }
}

__global__ void __launch_bounds__(256) finalize_kernel(
    const int32_t* __restrict__ ids,
    const float* __restrict__ tw,
    const bf16_t* __restrict__ y,
    const float* __restrict__ ss,
    const float* __restrict__ nw,
    int32_t local_start,
    float eps,
    bf16_t* __restrict__ out) {
  const int tok = blockIdx.x;
  const int n0 = threadIdx.x * 16;
  pdl_trigger();
  unsigned lm = 0;
  float twv[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const int e = ids[tok * kTopK + s] - local_start;
    if (e >= 0 && e < kLocalExperts) lm |= 1u << s;
    twv[s] = tw[tok * kTopK + s];
  }
  float nwv[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    nwv[j] = nw[n0 + j];
  pdl_wait();
  float ssv[kTopK];
  static_assert(kTopK * 32 == 256 && kRowTiles == 256, "one warp per slot, 8 partials per lane");
  __shared__ float s_ss[kTopK];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if ((lm >> warp) & 1u) {
    const float* part = ss + (size_t)(tok * kTopK + warp) * kRowTiles;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kRowTiles / 32; ++i)
      v += part[lane + 32 * i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_ss[warp] = v;
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < kTopK; ++s)
    ssv[s] = ((lm >> s) & 1u) ? s_ss[s] : 0.f;

  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    acc[j] = 0.f;
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const int p = tok * kTopK + s;
    if (!((lm >> s) & 1u)) continue;
    const float r = twv[s] * rsqrtf(ssv[s] * (1.f / kHidden) + eps);
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)p * kHidden + n0);
    const uint4 v0 = src[0], v1 = src[1];
    const bf16_t* a = reinterpret_cast<const bf16_t*>(&v0);
    const bf16_t* b = reinterpret_cast<const bf16_t*>(&v1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] += r * __bfloat162float(a[j]);
      acc[8 + j] += r * __bfloat162float(b[j]);
    }
  }
  uint4 o0, o1;
  bf16_t* oa = reinterpret_cast<bf16_t*>(&o0);
  bf16_t* ob = reinterpret_cast<bf16_t*>(&o1);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    oa[j] = __float2bfloat16(acc[j] * nwv[j]);
    ob[j] = __float2bfloat16(acc[8 + j] * nwv[8 + j]);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * kHidden + n0);
  dst[0] = o0;
  dst[1] = o1;
}

template <int R>
struct RangeConfig {
  static_assert(R >= 0 && R <= 3, "token range 0-3");
  static constexpr int kChunk = R == 0 ? 1 : (R == 1 ? 2 : kChunkTiles);
  static constexpr int kRing1 = R <= 1 ? 4 : 3;
  static constexpr int kLoad1 = (R == 0 || R == 3) ? kLoadRingUnrolled : kLoadRing;
  static constexpr int kRing2 = R == 0 ? 8 : (R == 1 ? 6 : 4);
  static constexpr int kLoad2 = R == 0 ? kLoadRegisters : (R == 1 ? kLoadRingUnrolled : kLoadRing);
  static constexpr bool kReplicas = R == 3;
  static constexpr bool kPersistent2 = R == 0;
  static constexpr int kMaxTokens = R == 0 ? 8 : (R == 1 ? 16 : (R == 2 ? 32 : 0x7fffffff));
  static constexpr int kMinTokens = R == 0 ? 1 : (R == 1 ? 9 : (R == 2 ? 17 : 33));
};

__constant__ uint8_t kCodeBit[8][4] = {
    {6, 7, 8, 15},
    {22, 23, 24, 31},
    {0, 1, 2, 9},
    {16, 17, 18, 25},
    {10, 11, 12, 19},
    {26, 27, 28, 3},
    {4, 5, 14, 13},
    {20, 21, 30, 29}};

SGL_DEVICE uint32_t encode_scale(uint32_t byte) {
  const uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
  if (e != 0) return ((e + 2u) << 3) | m;
  if (m == 0) return 0;
  const uint32_t h = 31u - __clz(m);
  return (h << 3) | ((m - (1u << h)) << (3u - h));
}

SGL_DEVICE uint32_t signed_code(const uint8_t* codes, const uint8_t* scales, int k_half, int k16, int row, int k) {
  const uint32_t sc = scales[(size_t)row * k16 + (k >> 4)];
  if ((sc & 0x7Fu) == 0) return 0;
  const uint32_t c = (codes[(size_t)row * k_half + (k >> 1)] >> ((k & 1) * 4)) & 15u;
  return (sc & 0x80u) ? (c ^ 8u) : c;
}

__global__ void repack_codes_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, uint32_t* __restrict__ out, int n, int k) {
  const int64_t words = (int64_t)n * k / 8;
  for (int64_t w = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; w < words; w += (int64_t)gridDim.x * blockDim.x) {
    const int i = (int)(w & 3), lane = (int)((w >> 2) & 31);
    const int64_t ru = w >> 7;
    const int u = (int)(ru % (k / 64)), R = (int)(ru / (k / 64));
    const int g = lane >> 2, t = lane & 3;
    uint32_t word = 0;
#pragma unroll
    for (int el = 0; el < 8; ++el) {
      const int row = 16 * R + g + ((el >> 1) & 1) * 8;
      const int col = 2 * t + (el & 1) + (el >> 2) * 8;
      const uint32_t c = signed_code(codes, scales, k / 2, k / 16, row, 64 * u + 16 * i + col);
#pragma unroll
      for (int b = 0; b < 4; ++b)
        word |= ((c >> b) & 1u) << kCodeBit[el][b];
    }
    out[w] = word;
  }
}

__global__ void repack_scales_kernel(const uint8_t* __restrict__ scales, uint8_t* __restrict__ out, int n, int k) {
  const int64_t bytes = (int64_t)n * k / 16;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < bytes; i += (int64_t)gridDim.x * blockDim.x) {
    const int b = (int)(i & 15), g = (int)((i >> 4) & 7);
    const int64_t ru = i >> 7;
    const int u2 = (int)(ru % (k / 128)), R = (int)(ru / (k / 128));
    const int row = 16 * R + g + 8 * ((b & 3) >> 1);
    const int blk = 8 * u2 + 2 * (b >> 2) + (b & 1);
    out[i] = (uint8_t)encode_scale(scales[(size_t)row * (k / 16) + blk]);
  }
}

}  // namespace device::muse_experts

namespace host::muse_experts {
template <typename K>
inline void set_smem(K kernel, int bytes) {
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

}  // namespace host::muse_experts

template <int kRange>
struct MuseSparkRoutedExpertsSm90 {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_global_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_global_scale,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView scratch,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView sum_squares,
      const tvm::ffi::TensorView out,
      int64_t local_start,
      double eps,
      int64_t hot_min) {
    using namespace host;
    namespace dm = device::muse_experts;
    using Cfg = dm::RangeConfig<kRange>;
    auto M = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_pairs"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    constexpr int64_t H = dm::kHidden, E = dm::kLocalExperts;
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, dm::kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({M, dm::kTopK}).with_dtype<float>().with_device(device_).verify(topk_weights);
    TensorMatcher({E, 2 * H / 16, H / 64, 32, 16}).with_dtype<uint8_t>().with_device(device_).verify(w13);
    TensorMatcher({E, 2 * H / 16, H / 128, 8, 16}).with_dtype<uint8_t>().with_device(device_).verify(w13_scale);
    TensorMatcher({E}).with_dtype<float>().with_device(device_).verify(w13_global_scale);
    TensorMatcher({E, H / 16, H / 64, 32, 16}).with_dtype<uint8_t>().with_device(device_).verify(w2);
    TensorMatcher({E, H / 16, H / 128, 8, 16}).with_dtype<uint8_t>().with_device(device_).verify(w2_scale);
    TensorMatcher({E}).with_dtype<float>().with_device(device_).verify(w2_global_scale);
    TensorMatcher({H}).with_dtype<float>().with_device(device_).verify(norm_weight);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(scratch);
    TensorMatcher({P, H}).with_dtype<bf16_t>().with_device(device_).verify(inter);
    TensorMatcher({P, H}).with_dtype<bf16_t>().with_device(device_).verify(y);
    TensorMatcher({-1}).with_dtype<float>().with_device(device_).verify(sum_squares);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);

    const int64_t m = M.unwrap();
    RuntimeCheck(m >= Cfg::kMinTokens && m <= Cfg::kMaxTokens, "token count outside the range of this module: ", m);
    RuntimeCheck(P.unwrap() == m * dm::kTopK, "inter / y must hold num_tokens * 8 rows");
    RuntimeCheck(scratch.numel() >= dm::scratch_words(m), "scratch too small");
    RuntimeCheck(sum_squares.numel() >= m * dm::kTopK * dm::kRowTiles, "sum_squares too small");
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
    RuntimeCheck(hot_min == 0 || (Cfg::kReplicas && hot_min >= 32), "the hot kernel needs range 3, hot_min >= 32");

    int32_t* counts = static_cast<int32_t*>(scratch.data_ptr());
    int32_t* lists = counts + E;
    int32_t* slot_expert = lists + E * m;
    int32_t* n_touched = slot_expert + E;
    int32_t* slot_done = n_touched + 1;
    int32_t* x_ready = slot_done + E;
    const auto dev = device_.unwrap();
    const int32_t mi = static_cast<int32_t>(m);
    const int32_t* ids = static_cast<const int32_t*>(topk_ids.data_ptr());
    float* ss = static_cast<float*>(sum_squares.data_ptr());
    const float* nw = static_cast<const float*>(norm_weight.data_ptr());

    LaunchKernel(1, 256, dev)(
        dm::route_kernel,
        ids,
        mi,
        static_cast<int32_t>(local_start),
        counts,
        lists,
        slot_expert,
        n_touched,
        slot_done,
        x_ready);

    const int slots = static_cast<int>(std::min<int64_t>(E, m * dm::kTopK));
    const unsigned grid = static_cast<unsigned>((slots + (Cfg::kReplicas ? 6 : 0)) * dm::kCtasPerSlot);
    const auto g1 = dm::GemmArgs{
        .act = static_cast<const bf16_t*>(x.data_ptr()),
        .wq = static_cast<const uint4*>(w13.data_ptr()),
        .sq = static_cast<const uint4*>(w13_scale.data_ptr()),
        .global_scale = static_cast<const float*>(w13_global_scale.data_ptr()),
        .counts = counts,
        .lists = lists,
        .slot_expert = slot_expert,
        .n_touched = n_touched,
        .slot_done = slot_done,
        .num_tokens = mi,
        .out = static_cast<bf16_t*>(inter.data_ptr()),
        .norm_weight = nullptr,
        .ss = nullptr,
        .hot_min = static_cast<int32_t>(hot_min),
        .x_ready = x_ready,
    };
    auto g2 = g1;
    g2.act = static_cast<const bf16_t*>(inter.data_ptr());
    g2.wq = static_cast<const uint4*>(w2.data_ptr());
    g2.sq = static_cast<const uint4*>(w2_scale.data_ptr());
    g2.global_scale = static_cast<const float*>(w2_global_scale.data_ptr());
    g2.out = static_cast<bf16_t*>(y.data_ptr());
    g2.norm_weight = nw;
    g2.ss = ss;
    constexpr int sm1 = dm::gemm_smem_bytes(1, Cfg::kRing1, Cfg::kChunk, Cfg::kLoad1);
    constexpr int sm2 = dm::gemm_smem_bytes(2, Cfg::kRing2, Cfg::kChunk, Cfg::kLoad2);
    auto cold_pair = [&](auto skip_c) {
      constexpr bool kSkip = decltype(skip_c)::value;
      const auto k1 = dm::expert_gemm_kernel<1, Cfg::kRing1, Cfg::kChunk, Cfg::kReplicas, Cfg::kLoad1, kSkip>;
      muse_experts::set_smem(k1, sm1);
      LaunchKernel(grid, dm::kThreads, dev, sm1).enable_pdl(true)(k1, g1);
      const auto k2 = dm::expert_gemm_kernel<2, Cfg::kRing2, Cfg::kChunk, Cfg::kReplicas, Cfg::kLoad2, kSkip>;
      muse_experts::set_smem(k2, sm2);
      LaunchKernel(grid, dm::kThreads, dev, sm2).enable_pdl(true)(k2, g2);
    };
    [[maybe_unused]] const auto h = dm::HotArgs{
        .x = g1.act,
        .w13 = g1.wq,
        .s13 = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .g13 = g1.global_scale,
        .w2 = g2.wq,
        .s2 = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .g2 = g2.global_scale,
        .counts = counts,
        .lists = lists,
        .slot_expert = slot_expert,
        .n_touched = n_touched,
        .slot_done = slot_done,
        .x_ready = x_ready,
        .num_tokens = mi,
        .inter = g1.out,
        .y = g2.out,
        .norm_weight = nw,
        .ss = ss,
        .hot_min = static_cast<int32_t>(hot_min),
    };
    if constexpr (Cfg::kPersistent2) {
      const auto k1 = dm::expert_gemm_kernel<1, Cfg::kRing1, Cfg::kChunk, Cfg::kReplicas, Cfg::kLoad1, false>;
      muse_experts::set_smem(k1, sm1);
      LaunchKernel(grid, dm::kThreads, dev, sm1).enable_pdl(true)(k1, g1);
      const auto k2 = dm::expert_gemm2_persistent_kernel<Cfg::kRing2, Cfg::kChunk, Cfg::kLoad2>;
      muse_experts::set_smem(k2, sm2);
      static const unsigned grid2 =
          runtime::get_blocks_per_sm(k2, dm::kThreads, sm2) * runtime::get_sm_count(dev.device_id);
      RuntimeCheck(grid2 >= static_cast<unsigned>(dm::kCtasPerSlot), "persistent gemm2 grid too small");
      LaunchKernel(grid2, dm::kThreads, dev, sm2).enable_pdl(true)(k2, g2);
    } else if constexpr (Cfg::kReplicas) {
      if (hot_min > 0) {
        const auto kh = dm::hot_experts_kernel<kRange>;
        constexpr int smh = dm::hot_smem_bytes();
        muse_experts::set_smem(kh, smh);
        LaunchKernel(dm::kHotSlots * dm::kHotCtas1, dm::kHotThreads, dev, smh).enable_pdl(true)(kh, h);
        cold_pair(std::true_type{});
      } else {
        cold_pair(std::false_type{});
      }
    } else {
      cold_pair(std::false_type{});
    }

    LaunchKernel(static_cast<unsigned>(m), 256, dev)
        .enable_pdl(true)(
            dm::finalize_kernel,
            ids,
            static_cast<const float*>(topk_weights.data_ptr()),
            static_cast<const bf16_t*>(y.data_ptr()),
            static_cast<const float*>(ss),
            nw,
            static_cast<int32_t>(local_start),
            static_cast<float>(eps),
            static_cast<bf16_t*>(out.data_ptr()));
  }
};

struct MuseSparkRoutedExpertsRepack {
  static void
  run(const tvm::ffi::TensorView codes,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView out_codes,
      const tvm::ffi::TensorView out_scales) {
    using namespace host;
    auto N = SymbolicSize{"n"};
    auto K2 = SymbolicSize{"k_half"};
    auto K16 = SymbolicSize{"k_blocks"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({N, K2}).with_dtype<uint8_t>().with_device(device_).verify(codes);
    TensorMatcher({N, K16}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(scales);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).verify(out_codes);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).verify(out_scales);
    const int64_t n = N.unwrap(), k = 2 * K2.unwrap();
    RuntimeCheck(n % 16 == 0 && k % 128 == 0 && K16.unwrap() * 16 == k, "n % 16, k % 128, one scale per 16 codes");
    RuntimeCheck(out_codes.numel() == n * k / 2 && out_scales.numel() == n * k / 16, "output sizes");
    const auto dev = device_.unwrap();
    const unsigned grid = 4 * runtime::get_sm_count(dev.device_id);
    LaunchKernel(grid, 256, dev)(
        device::muse_experts::repack_codes_kernel,
        static_cast<const uint8_t*>(codes.data_ptr()),
        static_cast<const uint8_t*>(scales.data_ptr()),
        static_cast<uint32_t*>(out_codes.data_ptr()),
        static_cast<int>(n),
        static_cast<int>(k));
    LaunchKernel(grid, 256, dev)(
        device::muse_experts::repack_scales_kernel,
        static_cast<const uint8_t*>(scales.data_ptr()),
        static_cast<uint8_t*>(out_scales.data_ptr()),
        static_cast<int>(n),
        static_cast<int>(k));
  }
};

}  // namespace sglang
