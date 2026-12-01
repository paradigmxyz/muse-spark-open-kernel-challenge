// SM90 EP decode MoE, NVFP4 Marlin-repacked experts: gate_up + SiLU-and-mul, then down (PDL). Slots of <= 32 routes
// of an expert stream its weights once; a CTA owns a (slot, column group) unit's full K (8 warps summed in order) and
// claims units from a self-resetting counter; a gate_up unit holds the gate and up halves of the same columns, so it
// applies SiLU-and-mul itself. FP32 accumulation: Marlin up to summation order, batch-invariant.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {
namespace fp4_moe_decode {

constexpr int kWarps = 8, kThreads = 256, kSteps = 32, kStages = 4;  // kSteps: k16 steps per warp (K = 4096)
constexpr int kMaxRoutes = 2048, kMaxExperts = 64, kRows = 32, kSlots = 128;
constexpr int kStageBytes = 2816, kPart = 4224;  // 4 x 512 weights + 4 x 64 scales + 2 x 256 x; 32 x (128 + 4)
constexpr int kWarpRing = kStages * kStageBytes, kRing = kWarps * kWarpRing, kSmem = kRing + kWarps * kPart * 4;

struct Params {
  const __nv_bfloat16* x;     // route r reads row r / x_div
  const int* ids;             // [routes] local expert or -1
  const uint4* q;             // [E][256][n4] Marlin words
  const uint8_t* s;           // [E][256][2 n4] processed FP8 scales
  const uint16_t* gs;         // [E] processed global scale (bf16)
  __nv_bfloat16* out;         // [routes][4096] act / expert outputs
  int* cnt;                   // [4] unit claims, zero at first, self-resetting
  int x_div, routes, experts, n4, halves;
};
struct Plan {  // slot a: routes order[start[a] ..][: rows[a]] of expert e[a]; <= 2048 / 32 + 64 slots
  int units, nxt[2], u0[kSlots + 1], first[kMaxExperts];
  uint16_t start[kSlots], order[kMaxRoutes];
  uint8_t e[kSlots], rows[kSlots];
};
struct Unit {
  int a, cg;  // slot, column group
};
struct Src {  // a lane's weights / scales at its warp's first k16 step, and x rows
  const uint4 *q, *q2;  // t-tiles below / from TL / 2 (gate_up: the gate / up half of the same columns)
  const uint8_t* s;
  const __nv_bfloat16* x[2];
};

__device__ __forceinline__ int groups_of(int rows) { return rows <= 8 ? 1 : (rows <= 16 ? 2 : 4); }
__device__ __forceinline__ void cp16(const void* s, const void* g) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(s));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" ::"r"(a), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// a * (bf16 lane H of b in both halves): ptxas folds the broadcast into HMUL2's operand swizzle (a PRMT was 13% of
// the k-loop's ALU-pipe work, which bounds this kernel once weights stream faster than ~2 TB/s).
template <int H>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  if constexpr (H == 0)
    asm("{.reg .b16 l, h;\n\t.reg .b32 s;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 s, {l, l};\n\tmul.rn.bf16x2 %0, %1, s;\n\t}"
        : "=r"(r)
        : "r"(a), "r"(b));
  else
    asm("{.reg .b16 l, h;\n\t.reg .b32 s;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 s, {h, h};\n\tmul.rn.bf16x2 %0, %1, s;\n\t}"
        : "=r"(r)
        : "r"(a), "r"(b));
  return r;
}
// Marlin's dequant<nv_bfloat162, kFE2M1f, true> (m 0x70007000, >> 6) and dequant_fp8_scales<.., kFE4M3fn>.
__device__ __forceinline__ uint32_t dq(uint32_t q, uint32_t m, int sh, int sg) {
  return ((q & 0x80008000u) >> sg) | ((q & m) >> sh);
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Each local expert's routes in ascending order (deterministic), in slots of <= 32; a slot's units are 256-column
// groups (<= 16 rows) or 128-column groups (gate_up: half of them gate, half the same columns' up).
__device__ __noinline__ void build_plan(const Params p, Plan* pl, uint16_t (*cnt)[kMaxExperts]) {
  constexpr int kPer = kMaxRoutes / kThreads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, chunks = (p.routes + 31) / 32;
  for (int i = tid; i < chunks * kMaxExperts; i += kThreads) (&cnt[0][0])[i] = 0;
  __syncthreads();
  int er[kPer], rk[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int r = j * kThreads + tid;
    er[j] = r < p.routes ? p.ids[r] : -1;
    const unsigned m = __match_any_sync(~0u, er[j]), lt = m & ((1u << lane) - 1u);
    rk[j] = __popc(lt);
    if (er[j] >= 0 && lt == 0) cnt[j * kWarps + warp][er[j]] = __popc(m);
  }
  __syncthreads();
  if (tid < p.experts) {  // per chunk: the expert's routes in earlier chunks; first = its route count for now
    int s = 0;
    for (int c = 0; c < chunks; ++c) {
      const int v = cnt[c][tid];
      cnt[c][tid] = s;
      s += v;
    }
    pl->first[tid] = s;
  }
  __syncthreads();
  if (warp == 0) {
    int ns = 0, nr = 0, nu = 0;
    for (int b = 0; b < p.experts; b += 32) {
      const int x = b + lane, n = x < p.experts ? pl->first[x] : 0, sl = (n + kRows - 1) / kRows;
      const int is = device::warp::inclusive_sum(sl, lane), ir = device::warp::inclusive_sum(n, lane);
      const int s0 = ns + is - sl, r0 = nr + ir - n;
      if (x < p.experts) pl->first[x] = r0;
      for (int k = 0; k < sl; ++k)
        pl->e[s0 + k] = x, pl->rows[s0 + k] = min(kRows, n - k * kRows), pl->start[s0 + k] = r0 + k * kRows;
      ns += __shfl_sync(~0u, is, 31);
      nr += __shfl_sync(~0u, ir, 31);
    }
    __syncwarp();
    for (int b = 0; b < ns; b += 32) {
      const int a = b + lane, units = a < ns ? p.halves * (pl->rows[a] <= 16 ? 16 : 32) : 0;
      const int incl = device::warp::inclusive_sum(units, lane);
      if (a < ns) pl->u0[a] = nu + incl - units;
      nu += __shfl_sync(~0u, incl, 31);
    }
    if (lane == 0) pl->units = pl->u0[ns] = nu;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    if (er[j] < 0) continue;
    pl->order[pl->first[er[j]] + cnt[j * kWarps + warp][er[j]] + rk[j]] = j * kThreads + tid;
  }
  __syncthreads();
}

__device__ __forceinline__ Unit locate(const Plan* pl, int u) {
  int a = 0;
  while (pl->u0[a + 1] <= u) ++a;
  return {a, u - pl->u0[a]};
}

template <int TL>
__device__ __forceinline__ Src make_src(const Params& p, const Plan* pl, Unit un) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, rows = pl->rows[un.a];
  const size_t k0 = static_cast<size_t>(pl->e[un.a]) * 256 + warp * kSteps;
  const bool gu = p.halves == 2;
  const int tw = gu ? TL / 2 : TL;  // t-tiles per weight half
  const uint4* q = p.q + k0 * p.n4 + un.cg * (tw * 32) + lane;
  Src src{q, q + (gu ? 2048 - TL / 2 * 32 : 0),
          p.s + k0 * p.n4 * 2 + un.cg * (tw * 64) + lane * 16 + (gu && lane >= 2 * TL ? 4096 - 32 * TL : 0)};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int row = (c * 32 + lane) >> 1, r = pl->order[pl->start[un.a] + (row < rows ? row : rows - 1)];
    src.x[c] = p.x + static_cast<size_t>(r / p.x_div) * 4096 + warp * kSteps * 16 + (lane & 1) * 8;
  }
  return src;
}

// Ring stage i of this warp: weights + scales (what & 1), x (what & 2).
template <int G, int TL>
__device__ __forceinline__ void issue(const Params& p, const Src& src, int i, int what) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int WB = TL * 512, SB = WB + TL * 64 + G * 256;
  const int lane = threadIdx.x & 31;
  unsigned char* st = smem + (threadIdx.x >> 5) * kWarpRing + (i % kStages) * SB;
  if (what & 1) {
#pragma unroll
    for (int t = 0; t < TL; ++t)
      cp16(st + t * 512 + lane * 16, (t < TL / 2 ? src.q : src.q2) + static_cast<size_t>(i) * p.n4 + t * 32);
    if (lane < TL * 4) cp16(st + WB + lane * 16, src.s + static_cast<size_t>(i) * p.n4 * 2);
  }
  if (what & 2) {
#pragma unroll
    for (int c = 0; c < (G > 2 ? 2 : 1); ++c)
      if (c * 32 + lane < G * 16) cp16(st + WB + TL * 64 + (c * 32 + lane) * 16, src.x[c] + i * 16);
  }
}

// The first kStages - 1 stages of a unit (what: 1 = weights only, uncommitted; 2 = x; 3 = all).
__device__ __noinline__ void prologue(const Params p, const Plan* pl, Unit un, int what) {
  const auto run = [&](auto g, auto tl) {
    const Src src = make_src<tl.value>(p, pl, un);
#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) {
      issue<g.value, tl.value>(p, src, i, what);
      if (what & 2) cp_commit();
    }
  };
  const int g = groups_of(pl->rows[un.a]);
  if (g == 1) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
  else if (g == 2) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
  else run(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
}

// One unit (prologue issued). Issues the next unit's prologue before the reduction; claims the unit after it
// (claim != null), published in *nxt at the reduction barrier.
template <int G, int TL>
__device__ __noinline__ void run_unit(const Params p, Plan* pl, Unit un, int next, int* claim, int* nxt) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int WB = TL * 512, SB = WB + TL * 64 + G * 256, COLS = TL * 64, STR = COLS + 4;
  static_assert(SB <= kStageBytes && 8 * G * STR <= kPart, "layout");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rows = pl->rows[un.a];
  const Src src = make_src<TL>(p, pl, un);
  const int claimed = (claim != nullptr && tid == 0) ? atomicAdd(claim, 1) : 0;  // published after the stream
  float acc[TL][4][G][4] = {};
#pragma unroll 1
  for (int i = 0; i < kSteps; ++i) {
    asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 2) : "memory");
    __syncwarp();
    if (i + kStages - 1 < kSteps) issue<G, TL>(p, src, i + kStages - 1, 3);
    cp_commit();
    const unsigned char* d = smem + warp * kWarpRing + (i % kStages) * SB;
    uint32_t xb[G][2];  // x tile [8 rows][16 k]: b0 = (row lane / 4, k 2 * (lane % 4)), b1 = k + 8
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const uint32_t* xa = reinterpret_cast<const uint32_t*>(d + WB + TL * 64 + g * 256 + (lane >> 2) * 32) + (lane & 3);
      xb[g][0] = xa[0];
      xb[g][1] = xa[4];
    }
#pragma unroll
    for (int t = 0; t < TL; ++t) {
      const uint4 q = *reinterpret_cast<const uint4*>(d + t * 512 + lane * 16);
      const uint2 sc = *reinterpret_cast<const uint2*>(d + WB + t * 64 + (lane >> 2) * 8);
      const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, M = 0x7F007F00u;
      const uint32_t fs[4] = {dq(sc.x << 8, M, 4, 1), dq(sc.x, M, 4, 1), dq(sc.y << 8, M, 4, 1), dq(sc.y, M, 4, 1)};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t F = 0x70007000u;
        const uint32_t af[4] = {
            hmul2<0>(dq(qw[j] << 12, F, 6, 0), fs[j]),
            hmul2<1>(dq(qw[j] << 4, F, 6, 0), fs[j]),
            hmul2<0>(dq(qw[j] << 8, F, 6, 0), fs[j]),
            hmul2<1>(dq(qw[j], F, 6, 0), fs[j])};
#pragma unroll
        for (int g = 0; g < G; ++g) mma(acc[t][j][g], af, xb[g][0], xb[g][1]);
      }
    }
  }
  __syncwarp();  // the ring is free: the next unit's first stages go in now
  if (next < pl->units) prologue(p, pl, locate(pl, next), 3);
  if (claim != nullptr && tid == 0) *nxt = static_cast<int>(gridDim.x) + claimed;
  float* part = reinterpret_cast<float*>(smem + kRing) + warp * kPart;
#pragma unroll
  for (int i = 0; i < TL * 16 * G; ++i) {  // acc[t][j][g][c]: rows g * 8 + .., columns t * 64 + j * 16 + ..
    const int t = i / (16 * G), j = i / (4 * G) % 4, g = i / 4 % G, c = i % 4;
    part[(g * 8 + 2 * (lane & 3) + (c & 1)) * STR + t * 64 + j * 16 + (lane >> 2) + 8 * (c >> 1)] = (&acc[0][0][0][0])[i];
  }
  __syncthreads();
  const uint16_t gb = p.gs[pl->e[un.a]];
  const __nv_bfloat16 gsc = *reinterpret_cast<const __nv_bfloat16*>(&gb);
  const float* P = reinterpret_cast<const float*>(smem + kRing);
  if (p.halves == 2) {  // SiLU-and-mul of the BF16 gate and up values of the unit's COLS / 2 columns
    for (int it = tid; it < rows * (COLS / 4); it += kThreads) {
      const int row = it / (COLS / 4), col = 2 * (it - row * (COLS / 4));
      float2 vg = make_float2(0.f, 0.f), vu = make_float2(0.f, 0.f);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float2 pg = *reinterpret_cast<const float2*>(P + w * kPart + row * STR + col);
        const float2 pu = *reinterpret_cast<const float2*>(P + w * kPart + row * STR + col + COLS / 2);
        vg.x += pg.x;
        vg.y += pg.y;
        vu.x += pu.x;
        vu.y += pu.y;
      }
      const size_t r = pl->order[pl->start[un.a] + row];
      const float2 g = __bfloat1622float2({__hmul(__float2bfloat16_rn(vg.x), gsc), __hmul(__float2bfloat16_rn(vg.y), gsc)});
      const float2 u = __bfloat1622float2({__hmul(__float2bfloat16_rn(vu.x), gsc), __hmul(__float2bfloat16_rn(vu.y), gsc)});
      *reinterpret_cast<__nv_bfloat162*>(p.out + r * 4096 + un.cg * (COLS / 2) + col) = {
          __float2bfloat16_rn(g.x / (1.0f + expf(-g.x)) * u.x), __float2bfloat16_rn(g.y / (1.0f + expf(-g.y)) * u.y)};
    }
  } else {
    for (int it = tid; it < rows * (COLS / 2); it += kThreads) {
      const int row = it / (COLS / 2), col = 2 * (it - row * (COLS / 2));
      float2 v = make_float2(0.f, 0.f);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float2 pv = *reinterpret_cast<const float2*>(P + w * kPart + row * STR + col);
        v.x += pv.x;
        v.y += pv.y;
      }
      const size_t r = pl->order[pl->start[un.a] + row];
      *reinterpret_cast<__nv_bfloat162*>(p.out + r * 4096 + un.cg * COLS + col) = {
          __hmul(__float2bfloat16_rn(v.x), gsc), __hmul(__float2bfloat16_rn(v.y), gsc)};
    }
  }
  __syncthreads();
}

template <bool kDown>
__global__ void __launch_bounds__(kThreads, 1) fp4_moe_decode_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ Plan pl;
  int* claim = p.cnt + (kDown ? 2 : 0);
  // The down launch plans and prefetches its first weights while the gate_up launch finishes.
  if constexpr (!kDown) asm volatile("griddepcontrol.wait;" ::: "memory");
  build_plan(p, &pl, reinterpret_cast<uint16_t(*)[kMaxExperts]>(smem));  // the ring is idle here
  int u = blockIdx.x;
  if (u < pl.units) prologue(p, &pl, locate(&pl, u), kDown ? 1 : 3);
  if constexpr (kDown) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" :::);
  if (u < pl.units) {
    if constexpr (kDown) prologue(p, &pl, locate(&pl, u), 2);
    if (threadIdx.x == 0) pl.nxt[0] = gridDim.x + atomicAdd(claim, 1);
    __syncthreads();
    for (int n = 0; u < pl.units; ++n) {
      const int next = pl.nxt[n & 1];
      const Unit un = locate(&pl, u);
      int *cl = next < pl.units ? claim : nullptr, *nx = &pl.nxt[(n + 1) & 1];
      const int g = groups_of(pl.rows[un.a]);
      if (g == 1) run_unit<1, 4>(p, &pl, un, next, cl, nx);
      else if (g == 2) run_unit<2, 4>(p, &pl, un, next, cl, nx);
      else run_unit<4, 2>(p, &pl, un, next, cl, nx);
      u = next;
    }
  }
  if (threadIdx.x == 0 && atomicAdd(claim + 1, 1) == static_cast<int>(gridDim.x) - 1) claim[0] = claim[1] = 0;
}

struct Fp4MoeDecode {
  // stage 0: gate_up + SiLU-and-mul (x = hidden [M, 4096] -> out = act [R, 4096]);
  // stage 1: down (x = act -> out = expert outputs [R, 4096]).
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView q, tvm::ffi::TensorView s,
                  tvm::ffi::TensorView gs, tvm::ffi::TensorView out, tvm::ffi::TensorView cnt, int64_t stage,
                  int64_t topk, int64_t grid) {
    using namespace host;
    const int64_t R = ids.numel(), E = q.size(0), n4 = stage == 0 ? 4096 : 2048;
    RuntimeCheck(R <= kMaxRoutes && E <= kMaxExperts && q.numel() == E * 256 * n4 * 4 && s.numel() == E * 256 * n4 * 2 &&
                     x.size(1) == 4096 && cnt.numel() >= 4,
                 "fp4_moe_decode: shapes");
    const Params p{static_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<const int*>(ids.data_ptr()),
                   static_cast<const uint4*>(q.data_ptr()), static_cast<const uint8_t*>(s.data_ptr()),
                   static_cast<const uint16_t*>(gs.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()),
                   static_cast<int*>(cnt.data_ptr()),
                   stage == 0 ? static_cast<int>(topk) : 1, static_cast<int>(R), static_cast<int>(E),
                   static_cast<int>(n4), stage == 0 ? 2 : 1};
    const auto kernel = stage == 0 ? fp4_moe_decode_kernel<false> : fp4_moe_decode_kernel<true>;
    static bool attr[2] = {false, false};
    if (!attr[stage]) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      attr[stage] = true;
    }
    LaunchKernel(dim3(static_cast<unsigned>(grid)), dim3(kThreads), x.device(), kSmem).enable_pdl(true)(kernel, p);
  }
};

}  // namespace fp4_moe_decode
}  // namespace sglang
